//! [`MoeKernels`] routed experts: the grouped GEMM over the dispatch tables.

use super::*;

impl MoeKernels {
    /// The grouped GEMM over the dispatch tables, stopping at the per-(token,
    /// k) contributions in [`MoeBuffers::partial`].
    ///
    /// `hidden_states` is `[max_tokens][hidden]`. Requires [`Self::route`] and
    /// [`Self::build_dispatch`] to have run on `buffers` for this step.
    ///
    /// Callers that want the summed `[max_tokens][hidden]` result want
    /// [`Self::grouped_forward`]. This entry point exists for the one caller
    /// that folds the sum into a kernel it was going to launch anyway — the
    /// sum is one fused multiply-add per element and the launch that performs
    /// it is 2.2 us of a 9.6 ms step, so whoever can absorb it should.
    pub fn grouped_forward_partial(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        gate: QuantTensor<'_>,
        up: QuantTensor<'_>,
        down: QuantTensor<'_>,
        hidden_states: &CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        buffers.require_routed("grouped_forward_partial")?;
        let g = self.geometry;
        check_stack("gate", gate, g.stack_elements())?;
        check_stack("up", up, g.stack_elements())?;
        check_stack("down", down, g.stack_elements())?;

        let top_k = g.experts_per_token as i32;
        let block_size = g.block_size as i32;
        let hidden = g.hidden as i32;
        let intermediate = g.intermediate as i32;
        // `dequant_tile_ct` takes the format as a template parameter, so the
        // kernel is chosen by format here instead of a code being passed to a
        // kernel that branches on it. Only the two shipped formats have tuned
        // instantiations; a community format -- or a gate/up pair whose halves
        // disagree, which has no diagonal instantiation -- goes to the
        // `*_community` kernels, which keep a runtime ladder in a body nothing
        // on the shipped path links against.
        let ffn_community =
            self.force_community || gate.quant != up.quant || gate.quant.is_community();
        let down_community = self.force_community || down.quant.is_community();
        let ffn_idx = if ffn_community {
            0
        } else {
            gate.quant.tuned_index()
        };
        let down_idx = if down_community {
            0
        } else {
            down.quant.tuned_index()
        };
        let shared = tile_shared_bytes();

        // One token is a GEMV, not a GEMM, and gets its own pair of kernels.
        // See `moe_expert_ffn_gemv` on why the tiled kernel's staging and
        // barriers are pure overhead at this shape.
        let gemv = g.max_tokens == 1;

        // The integer path needs both projections it fuses to be the *same*
        // format, and there is a kernel for each: Q6_K for blocks 0-38 and 40,
        // Q8_0 for block 39. A mixed pair has no kernel and takes the fp32
        // fallback, which no shipping file has ever produced.
        let mma_quant = match (gate.quant, up.quant) {
            (ExpertQuant::Q6K, ExpertQuant::Q6K) => Some(ExpertQuant::Q6K),
            (ExpertQuant::Q8_0, ExpertQuant::Q8_0) => Some(ExpertQuant::Q8_0),
            _ => None,
        };
        let use_mma = self.mma.is_some()
            && g.max_tokens >= MMA_MIN_TOKENS
            && mma_quant.is_some()
            && !self.exact_regime;

        // `1 < N <= MOE_NARROW_DECODE_MAX`: below the integer-tensor-core
        // threshold, where almost every dispatch bucket the batch touches
        // still holds exactly one live token. See `MOE_NARROW_DECODE_MAX`'s
        // own comment.
        // Community kernels write/read bucket order. Flat slot order is valid
        // only when both stages use the flat kernels; Q4_K_M mixes Q4_K
        // gate/up with Q6_K down and otherwise silently reads the wrong slots.
        let narrow = !gemv
            && !use_mma
            && !ffn_community
            && !down_community
            && (g.max_tokens <= MOE_NARROW_DECODE_MAX || self.exact_regime);

        // The community formats' own tensor-core kernels (`moe_kq`), on the
        // terms the tuned integer path runs on: a pass wide enough, and not
        // pinned to decode's arithmetic. Gate and up go together and hand
        // the down projection int8, so they take this path only when the
        // down stack has an integer kernel to receive it; the down
        // projection takes it for a community format, or to follow them.
        let kq_wide = self.kq.is_some()
            && self.mma.is_some()
            && g.max_tokens >= super::super::moe_kq::MIN_TOKENS
            && !self.exact_regime
            && !self.force_community;
        let kq_down_format = KqFormat::of(down.quant).filter(|_| kq_wide);
        let kq_ffn = KqFormat::of(gate.quant)
            .zip(KqFormat::of(up.quant))
            .filter(|_| {
                kq_wide
                    && ffn_community
                    && (kq_down_format.is_some() || down.quant == ExpertQuant::Q8_0)
            });
        let kq_down = kq_down_format.filter(|_| down_community || kq_ffn.is_some());
        let kq_shape = KqShape {
            top_k,
            block_size,
            hidden,
            intermediate,
            expert_blocks: g.expert_block_capacity() as u32,
        };

        // A narrow pass in a community format: fp32, through kernels that
        // read a row's scales once and its indices as words. They walk an
        // expert's rows once a slot, which is the right trade only while a
        // dispatch block holds a slot or two.
        let kq_narrow = self.kq.is_some()
            && !self.force_community
            && g.max_tokens < super::super::moe_kq::MIN_TOKENS;
        let ffn_gemv = KqFormat::of(gate.quant)
            .zip(KqFormat::of(up.quant))
            .filter(|&(fg, fu)| kq_narrow && ffn_community && fg.has_gemv() && fu.has_gemv());
        // The down projection takes them for a community format too, and
        // for Q6_K when it follows them at more than one token: the tuned
        // Q6_K kernel of that shape reads its input in slot order, which
        // these do not write.
        let down_gemv = KqFormat::of(down.quant).filter(|f| {
            kq_narrow
                && f.has_down_gemv()
                && (down_community || (ffn_gemv.is_some() && g.max_tokens > 1))
        });

        // Wide K-quant pass on Turing's fp16 tensor cores: dequantize weights
        // directly to fp16 in shared memory and contract against fp16
        // activations with zero per-block scaling in the inner loop.
        if let (Some((gate_format, up_format)), Some(down_format)) = (kq_ffn, kq_down) {
            let kq = self.kq.as_ref().expect("checked above");
            if kq.uses_fp16() && !buffers.xh.is_empty() && !buffers.ih.is_empty() {
                kq.f32_to_f16(
                    stream,
                    hidden_states,
                    &mut buffers.xh,
                    g.max_tokens * g.hidden,
                )?;
                let dispatch = KqDispatch {
                    sorted_token_ids: &buffers.sorted_token_ids,
                    expert_ids: &buffers.expert_ids,
                    valid_tokens: &buffers.valid_tokens,
                };
                kq.ffn_fp16(
                    stream,
                    gate_format,
                    up_format,
                    kq_shape,
                    gate.bytes,
                    up.bytes,
                    &buffers.xh,
                    &dispatch,
                    &mut buffers.ih,
                )?;
                Cuda::zero(stream, &mut buffers.partial)?;
                kq.down_fp16(
                    stream,
                    down_format,
                    kq_shape,
                    down.bytes,
                    &buffers.ih,
                    &buffers.topk_weights,
                    &dispatch,
                    &mut buffers.partial,
                )?;
                return Ok(());
            }
        }

        // Whether the table is one pair a block, laid by the quantizer.
        let flat =
            ffn_gemv.is_some() && self.lays_flat_table(buffers, [gate.quant, up.quant, down.quant]);

        if let Some((gate_format, up_format)) = ffn_gemv {
            let kq = self.kq.as_ref().expect("checked above");
            if flat {
                kq.quantize_flat(
                    stream,
                    kq_shape,
                    hidden_states,
                    buffers.kq_x.as_mut().expect("the rule checked it"),
                    &buffers.topk_ids,
                    &buffers.valid_tokens,
                    &mut buffers.sorted_token_ids,
                    &mut buffers.expert_ids,
                )?;
            }
            kq.ffn_gemv(
                stream,
                gate_format,
                up_format,
                kq_shape,
                gate.bytes,
                up.bytes,
                hidden_states,
                &KqDispatch {
                    sorted_token_ids: &buffers.sorted_token_ids,
                    expert_ids: &buffers.expert_ids,
                    valid_tokens: &buffers.valid_tokens,
                },
                &mut buffers.inter,
                buffers.kq_x.as_mut(),
                flat,
            )?;
        } else if let Some((gate_format, up_format)) = kq_ffn {
            let (kq, mma) = (
                self.kq.as_ref().expect("checked above"),
                self.mma.as_ref().expect("checked above"),
            );
            mma.quantize_rows(
                stream,
                hidden_states,
                &mut buffers.xq,
                &mut buffers.xq_scales,
                g.max_tokens,
                g.hidden,
            )
            .map_err(MoeError::Mma)?;
            if gate_format.has_minimum() || up_format.has_minimum() {
                kq.block_sums(
                    stream,
                    &buffers.xq,
                    &buffers.xq_scales,
                    &mut buffers.xq_sums,
                    g.max_tokens * g.hidden / 32,
                )?;
            }
            kq.ffn(
                stream,
                gate_format,
                up_format,
                kq_shape,
                gate.bytes,
                up.bytes,
                &buffers.xq,
                &buffers.xq_scales,
                &buffers.xq_sums,
                &KqDispatch {
                    sorted_token_ids: &buffers.sorted_token_ids,
                    expert_ids: &buffers.expert_ids,
                    valid_tokens: &buffers.valid_tokens,
                },
                &mut buffers.iq,
                &mut buffers.iq_scales,
                &mut buffers.iq_sums,
            )?;
        } else if ffn_community {
            let cfg = LaunchDims {
                grid_dim: (
                    (g.intermediate as u32).div_ceil(TILE_ROWS),
                    g.expert_block_capacity() as u32,
                    1,
                ),
                block_dim: (GEMM_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let gate_code = gate.quant.code();
            let up_code = up.quant.code();
            let mut builder = Cuda::launch(stream, &self.expert_ffn_community);
            builder
                .arg(gate.bytes)
                .arg(&gate_code)
                .arg(up.bytes)
                .arg(&up_code)
                .arg(hidden_states)
                .arg(&buffers.sorted_token_ids)
                .arg(&buffers.expert_ids)
                .arg(&buffers.valid_tokens)
                .arg(&top_k)
                .arg(&block_size)
                .arg(&hidden)
                .arg(&intermediate)
                .arg(&mut buffers.inter);
            // SAFETY: same bounds as the tuned launches -- the grid is
            // (intermediate, expert_block_capacity), every slot index is
            // gated on the device `valid_tokens`, and `inter` is
            // `expert_block_capacity * block_size * intermediate` floats.
            unsafe { builder.launch(cfg) }?;
        } else if gemv {
            let cfg = LaunchDims {
                grid_dim: (
                    (g.intermediate as u32).div_ceil(TILE_ROWS),
                    g.expert_block_capacity() as u32,
                    1,
                ),
                block_dim: (GEMM_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.expert_ffn_gemv[ffn_idx]);
            builder
                .arg(gate.bytes)
                .arg(up.bytes)
                .arg(hidden_states)
                .arg(&buffers.sorted_token_ids)
                .arg(&buffers.expert_ids)
                .arg(&buffers.valid_tokens)
                .arg(&top_k)
                .arg(&block_size)
                .arg(&hidden)
                .arg(&intermediate)
                .arg(&mut buffers.inter);
            // SAFETY: the same bounds as the tiled launch below, minus the
            // shared memory it does not use. The kernel reads slot 0 of its
            // dispatch block only, which is in range because
            // `sorted_token_ids` holds `expert_block_capacity * block_size`.
            unsafe { builder.launch(cfg) }?;
        } else if use_mma {
            let mma = self.mma.as_ref().expect("checked above");
            let rows = g.max_tokens;
            mma.quantize_rows(
                stream,
                hidden_states,
                &mut buffers.xq,
                &mut buffers.xq_scales,
                rows,
                g.hidden,
            )
            .map_err(MoeError::Mma)?;

            let q8 = mma_quant == Some(ExpertQuant::Q8_0);
            let cfg = LaunchDims {
                grid_dim: (
                    (g.intermediate as u32).div_ceil(MMA_ROWS),
                    g.expert_block_capacity() as u32,
                    1,
                ),
                block_dim: (MMA_WARPS * 32, 1, 1),
                shared_mem_bytes: if q8 {
                    mma_ffn_q8_shared_bytes()
                } else {
                    mma_shared_bytes(self.mma_m)
                },
            };
            let f = if q8 {
                &self.expert_ffn_mma_q8
            } else {
                &self.expert_ffn_mma
            };
            let mut builder = Cuda::launch(stream, f);
            builder
                .arg(gate.bytes)
                .arg(up.bytes)
                .arg(&buffers.xq)
                .arg(&buffers.xq_scales)
                .arg(&buffers.sorted_token_ids)
                .arg(&buffers.expert_ids)
                .arg(&buffers.valid_tokens)
                .arg(&top_k)
                .arg(&block_size)
                .arg(&hidden)
                .arg(&intermediate)
                .arg(&mut buffers.inter);
            // The Q6 wide kernels share one signature so setup can select
            // the producer-quantizing A/B without a hot-path branch. The Q8
            // exception remains its original independent implementation.
            if !q8 {
                builder.arg(&mut buffers.iq).arg(&mut buffers.iq_scales);
            }
            // SAFETY: as for the fp32 launch below, plus: `xq` is
            // `max_tokens * hidden` int8 and is indexed by `row * hidden + k`
            // with `row < max_tokens` (the dispatch tables cannot name a
            // larger token) and `k < hidden`; `xq_scales` is that divided by
            // 32 and indexed by `row * (hidden/32) + k/32`.
            unsafe { builder.launch(cfg) }?;
        } else {
            let ffn_cfg = LaunchDims {
                grid_dim: (
                    (g.intermediate as u32).div_ceil(TILE_ROWS),
                    g.expert_block_capacity() as u32,
                    1,
                ),
                block_dim: (GEMM_THREADS, 1, 1),
                shared_mem_bytes: shared,
            };
            // `narrow` takes the direct routed-pair kernel: one block per
            // live `(token, k)` pair, read straight out of `topk_ids`.
            if narrow {
                let direct_cfg = LaunchDims {
                    grid_dim: (
                        (g.intermediate as u32).div_ceil(TILE_ROWS),
                        g.max_flat_pairs() as u32,
                        1,
                    ),
                    block_dim: (GEMM_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                };
                let q6 = gate.quant == ExpertQuant::Q6K && up.quant == ExpertQuant::Q6K;
                let direct = if q6 {
                    &self.expert_ffn_flat_q6
                } else {
                    &self.expert_ffn_flat[ffn_idx]
                };
                let mut direct_builder = Cuda::launch(stream, direct);
                // Neither entry point takes a format: both are specialized.
                // The `q6` split exists because the two have different
                // bodies, not different signatures.
                direct_builder.arg(gate.bytes);
                direct_builder.arg(up.bytes);
                direct_builder
                    .arg(hidden_states)
                    .arg(&buffers.topk_ids)
                    .arg(&buffers.valid_tokens)
                    .arg(&top_k)
                    .arg(&hidden)
                    .arg(&intermediate)
                    .arg(&mut buffers.inter);
                // SAFETY: the grid is exactly `max_tokens * top_k`, and the
                // device scalar gates it to the live prefix.
                unsafe { direct_builder.launch(direct_cfg) }?;
            } else {
                let mut builder = Cuda::launch(stream, &self.expert_ffn[ffn_idx]);
                builder
                    .arg(gate.bytes)
                    .arg(up.bytes)
                    .arg(hidden_states)
                    .arg(&buffers.sorted_token_ids)
                    .arg(&buffers.expert_ids)
                    .arg(&buffers.valid_tokens)
                    .arg(&top_k)
                    .arg(&block_size)
                    .arg(&hidden)
                    .arg(&intermediate)
                    .arg(&mut buffers.inter);
                // SAFETY: grid.y is the dispatch-block capacity, exactly what
                // `expert_ids` holds and `block_size` times fewer than what
                // `sorted_token_ids` holds; `inter` is `sorted_capacity *
                // intermediate` floats, the range `(blk * block_size + m, r)`
                // covers. Shared memory covers the activation tile plus one
                // slot id per tile row. Weight indexing is bounded by the
                // element-count check above.
                unsafe { builder.launch(ffn_cfg) }?;
            }
        }

        // The flat direct down kernel names every live `(token, k)` pair by
        // `blockIdx.y` and overwrites its whole hidden row. The combine reads
        // exactly that live prefix, so no stale or padding row is observable
        // and clearing it first is redundant. Bucketed and tiled paths keep
        // the defensive clear: a dispatch bug there could drop a slot and
        // otherwise surface a plausible contribution from the previous step.
        // A table laid flat names every live pair by its block as well, and
        // the narrow kernels that read it write that pair's whole row.
        if !narrow && !(flat && down_gemv.is_some()) {
            Cuda::zero(stream, &mut buffers.partial)?;
        }

        // `&& !down_community` because the community branch below owns the
        // down projection at every width. Without it a one-token community
        // pass launches this *and* that one, and the second write wins.
        if gemv && !down_community {
            let cfg = LaunchDims {
                grid_dim: (
                    (g.hidden as u32).div_ceil(TILE_ROWS),
                    g.expert_block_capacity() as u32,
                    1,
                ),
                block_dim: (GEMM_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.expert_down_gemv[down_idx]);
            builder
                .arg(down.bytes)
                .arg(&buffers.inter)
                .arg(&buffers.topk_weights)
                .arg(&buffers.sorted_token_ids)
                .arg(&buffers.expert_ids)
                .arg(&buffers.valid_tokens)
                .arg(&top_k)
                .arg(&block_size)
                .arg(&hidden)
                .arg(&intermediate)
                .arg(&mut buffers.partial);
            // SAFETY: as above.
            unsafe { builder.launch(cfg) }?;
        }

        // The down projection takes the integer path on the same terms, but
        // gated on its *own* format: `ffn_down_exps` is Q8_0 where gate/up are
        // Q6_K, so the two halves of the block can legitimately disagree about
        // which arithmetic they use.
        let down_mma = !gemv
            && self.mma.is_some()
            && g.max_tokens >= MMA_MIN_TOKENS
            && down.quant == ExpertQuant::Q8_0
            && !self.exact_regime;

        // Whether the gate/up stage already left its output quantized, a
        // row a dispatch slot, in `iq`.
        let iq_staged =
            kq_ffn.is_some() || (self.fused_iq && use_mma && mma_quant == Some(ExpertQuant::Q6K));

        if let Some(format) = down_gemv {
            self.kq.as_ref().expect("checked above").down_gemv(
                stream,
                format,
                kq_shape,
                down.bytes,
                &buffers.inter,
                &buffers.topk_weights,
                &KqDispatch {
                    sorted_token_ids: &buffers.sorted_token_ids,
                    expert_ids: &buffers.expert_ids,
                    valid_tokens: &buffers.valid_tokens,
                },
                &mut buffers.partial,
                buffers.kq_inter.as_mut(),
            )?;
        } else if let Some(format) = kq_down {
            let (kq, mma) = (
                self.kq.as_ref().expect("checked above"),
                self.mma.as_ref().expect("checked above"),
            );
            if !iq_staged {
                mma.quantize_rows(
                    stream,
                    &buffers.inter,
                    &mut buffers.iq,
                    &mut buffers.iq_scales,
                    g.sorted_capacity(),
                    g.intermediate,
                )
                .map_err(MoeError::Mma)?;
            }
            // `moe_kq`'s gate/up kernel writes the sums with the quants;
            // nothing else does.
            if kq_ffn.is_none() && format.has_minimum() {
                kq.block_sums(
                    stream,
                    &buffers.iq,
                    &buffers.iq_scales,
                    &mut buffers.iq_sums,
                    g.sorted_capacity() * g.intermediate / 32,
                )?;
            }
            kq.down(
                stream,
                format,
                kq_shape,
                down.bytes,
                &buffers.iq,
                &buffers.iq_scales,
                &buffers.iq_sums,
                &buffers.topk_weights,
                &KqDispatch {
                    sorted_token_ids: &buffers.sorted_token_ids,
                    expert_ids: &buffers.expert_ids,
                    valid_tokens: &buffers.valid_tokens,
                },
                &mut buffers.partial,
            )?;
        } else if down_community {
            let cfg = LaunchDims {
                grid_dim: (
                    (g.hidden as u32).div_ceil(TILE_ROWS),
                    g.expert_block_capacity() as u32,
                    1,
                ),
                block_dim: (GEMM_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let down_code = down.quant.code();
            let mut builder = Cuda::launch(stream, &self.expert_down_community);
            builder
                .arg(down.bytes)
                .arg(&down_code)
                .arg(&buffers.inter)
                .arg(&buffers.topk_weights)
                .arg(&buffers.sorted_token_ids)
                .arg(&buffers.expert_ids)
                .arg(&buffers.valid_tokens)
                .arg(&top_k)
                .arg(&block_size)
                .arg(&hidden)
                .arg(&intermediate)
                .arg(&mut buffers.partial);
            // SAFETY: as the tuned down launches; `partial` is cleared above
            // whenever the path taken does not overwrite every live row.
            unsafe { builder.launch(cfg) }?;
        } else if gemv {
            // Launched above, alongside its gate/up half. Falls through to the
            // reduction the other two paths also reach.
        } else if down_mma {
            let mma = self.mma.as_ref().expect("checked above");
            // One row per dispatch slot. Padding slots hold whatever the last
            // step left in `inter` and are quantized along with the rest; the
            // kernel stages them as zero rather than reading them, so their
            // contents never reach an accumulator.
            if !iq_staged {
                mma.quantize_rows(
                    stream,
                    &buffers.inter,
                    &mut buffers.iq,
                    &mut buffers.iq_scales,
                    g.sorted_capacity(),
                    g.intermediate,
                )
                .map_err(MoeError::Mma)?;
            }

            let cfg = LaunchDims {
                grid_dim: (
                    (g.hidden as u32).div_ceil(MMA_ROWS),
                    g.expert_block_capacity() as u32,
                    1,
                ),
                block_dim: (MMA_WARPS * 32, 1, 1),
                shared_mem_bytes: mma_down_shared_bytes(self.mma_m),
            };
            let mut builder = Cuda::launch(stream, &self.expert_down_mma);
            builder
                .arg(down.bytes)
                .arg(&buffers.iq)
                .arg(&buffers.iq_scales)
                .arg(&buffers.topk_weights)
                .arg(&buffers.sorted_token_ids)
                .arg(&buffers.expert_ids)
                .arg(&buffers.valid_tokens)
                .arg(&top_k)
                .arg(&block_size)
                .arg(&hidden)
                .arg(&intermediate)
                .arg(&mut buffers.partial);
            // SAFETY: as for the fp32 launch below, plus: `iq` is
            // `sorted_capacity * intermediate` int8 and is indexed by
            // `slot * intermediate + k` with `slot < sorted_capacity` by
            // construction of the dispatch tables.
            unsafe { builder.launch(cfg) }?;
        } else {
            let down_cfg = LaunchDims {
                grid_dim: (
                    (g.hidden as u32).div_ceil(TILE_ROWS),
                    g.expert_block_capacity() as u32,
                    1,
                ),
                block_dim: (GEMM_THREADS, 1, 1),
                shared_mem_bytes: shared,
            };
            // `MMA_MIN_TOKENS` bounds `down_mma` the same way it bounds
            // `use_mma`, so `narrow` is also the correct down-path choice:
            // at N<=4 neither MMA condition can be true.
            if narrow {
                let direct_cfg = LaunchDims {
                    grid_dim: (
                        (g.hidden as u32).div_ceil(TILE_ROWS),
                        g.max_flat_pairs() as u32,
                        1,
                    ),
                    block_dim: (GEMM_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut direct_builder = Cuda::launch(stream, &self.expert_down_flat[down_idx]);
                direct_builder
                    .arg(down.bytes)
                    .arg(&buffers.inter)
                    .arg(&buffers.topk_weights)
                    .arg(&buffers.topk_ids)
                    .arg(&buffers.valid_tokens)
                    .arg(&top_k)
                    .arg(&hidden)
                    .arg(&intermediate)
                    .arg(&mut buffers.partial);
                // SAFETY: each block reads and writes one routed pair.
                unsafe { direct_builder.launch(direct_cfg) }?;
            } else {
                let mut builder = Cuda::launch(stream, &self.expert_down[down_idx]);
                builder
                    .arg(down.bytes)
                    .arg(&buffers.inter)
                    .arg(&buffers.topk_weights)
                    .arg(&buffers.sorted_token_ids)
                    .arg(&buffers.expert_ids)
                    .arg(&buffers.valid_tokens)
                    .arg(&top_k)
                    .arg(&block_size)
                    .arg(&hidden)
                    .arg(&intermediate)
                    .arg(&mut buffers.partial);
                // SAFETY: as above; `partial` is `max_flat_pairs * hidden`
                // floats and is indexed by `flat * hidden + h` with `flat <
                // valid_tokens * top_k <= max_flat_pairs`.
                unsafe { builder.launch(down_cfg) }?;
            }
        }

        Ok(())
    }
}
