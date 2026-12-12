//! [`MoeKernels`] shared expert, alone and fused under the routed grid.

use super::*;

impl MoeKernels {
    /// [`Self::grouped_forward_partial`] and [`Self::shared_expert`] in two
    /// launches instead of four, at decode width.
    ///
    /// The shared expert's blocks ride the routed expert's grid: one fused
    /// gate/up launch and one fused down launch, each block running either
    /// the routed body or the shared body the separate launches run, chosen
    /// by `blockIdx.y`. Every output -- `inter`, `partial`, `shared_inter`,
    /// `out` -- is bit-identical to the four-launch form, because each body
    /// is the same code on the same block shape; `moe_fused_shared_
    /// differential` asserts it.
    ///
    /// Returns `Ok(false)`, having launched nothing, when the pass is not
    /// one the fused entries cover: wider than `FUSED_SHARED_MAX_TOKENS`,
    /// a community format on either side, a gate/up pair whose halves
    /// disagree, or the community override. The caller then takes the two
    /// separate paths, which is what the fused path is a strict shortcut
    /// for.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_forward_partial_with_shared(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        gate: QuantTensor<'_>,
        up: QuantTensor<'_>,
        down: QuantTensor<'_>,
        shared_gate: QuantTensor<'_>,
        shared_up: QuantTensor<'_>,
        shared_down: QuantTensor<'_>,
        hidden_states: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<bool, MoeError> {
        buffers.require_routed("grouped_forward_partial_with_shared")?;
        let g = self.geometry;
        let covered = g.max_tokens >= 1
            && g.max_tokens <= FUSED_SHARED_MAX_TOKENS
            && !self.force_community
            && gate.quant == up.quant
            && !gate.quant.is_community()
            && !down.quant.is_community()
            && shared_gate.quant == shared_up.quant
            && !shared_gate.quant.is_community()
            && !shared_down.quant.is_community()
            // The shared gate/up body splits `hidden` over MOE_SHARED_WARPS
            // warps in TILE_K tiles, as `shared_expert` requires.
            && g.hidden.is_multiple_of(SHARED_WARPS as usize * TILE_K)
            // Two shared rows per block.
            && g.intermediate.is_multiple_of(2);
        if !covered {
            return Ok(false);
        }
        check_stack("gate", gate, g.stack_elements())?;
        check_stack("up", up, g.stack_elements())?;
        check_stack("down", down, g.stack_elements())?;
        let one_expert = g.intermediate * g.hidden;
        check_stack("shared gate", shared_gate, one_expert)?;
        check_stack("shared up", shared_up, one_expert)?;
        check_stack("shared down", shared_down, one_expert)?;

        let width = g.max_tokens - 1;
        let ffn_fn =
            &self.fused_ffn[width][gate.quant.tuned_index()][shared_gate.quant.tuned_index()];
        let down_fn =
            &self.fused_down[width][down.quant.tuned_index()][shared_down.quant.tuned_index()];
        let gemv = g.max_tokens == 1;
        let routed_y = if gemv {
            g.expert_block_capacity()
        } else {
            g.max_flat_pairs()
        } as u32;
        let top_k = g.experts_per_token as i32;
        let block_size = g.block_size as i32;
        let hidden = g.hidden as i32;
        let intermediate = g.intermediate as i32;

        // The one-token GEMV path keeps `grouped_forward_partial`'s
        // defensive clear of `partial` (see the comment there); the flat
        // path overwrites every live row and does not.
        if gemv {
            Cuda::zero(stream, &mut buffers.partial)?;
        }

        // Gate/up: the routed grid, then the shared rows two per block --
        // `rows_y` y-slices of `2 * grid.x` rows cover `intermediate` -- for
        // the one token tile the width admits (`TT == max_tokens`).
        let grid_x = (g.intermediate as u32).div_ceil(TILE_ROWS);
        let rows_y = (g.intermediate as u32).div_ceil(2 * grid_x);
        let ffn_cfg = LaunchDims {
            grid_dim: (grid_x, routed_y + rows_y, 1),
            block_dim: (GEMM_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let routed_y_i32 = routed_y as i32;
        let rows_y_i32 = rows_y as i32;
        let mut builder = Cuda::launch(stream, ffn_fn);
        builder.arg(gate.bytes).arg(up.bytes).arg(hidden_states);
        if gemv {
            builder
                .arg(&buffers.sorted_token_ids)
                .arg(&buffers.expert_ids)
                .arg(&buffers.valid_tokens)
                .arg(&top_k)
                .arg(&block_size);
        } else {
            builder
                .arg(&buffers.topk_ids)
                .arg(&buffers.valid_tokens)
                .arg(&top_k);
        }
        builder
            .arg(&hidden)
            .arg(&intermediate)
            .arg(&mut buffers.inter)
            .arg(shared_gate.bytes)
            .arg(shared_up.bytes)
            .arg(&mut buffers.shared_inter)
            .arg(&routed_y_i32)
            .arg(&rows_y_i32);
        // SAFETY: blocks below `routed_y` are exactly the separate routed
        // launch's grid with its own bounds (the GEMV reads slot 0 of a
        // dispatch block gated on `expert_ids`; the flat kernel names one
        // `(token, k)` pair per block gated on the device `valid_tokens`);
        // blocks at and above it index `intermediate` rows under a `live`
        // predicate and `shared_inter`'s `max_tokens * intermediate` floats
        // under the same scalar. Weight bounds are the element-count checks
        // above.
        unsafe { builder.launch(ffn_cfg) }?;

        // Down: one shared row per warp, one y-slice covers `hidden`.
        let down_cfg = LaunchDims {
            grid_dim: ((g.hidden as u32).div_ceil(TILE_ROWS), routed_y + 1, 1),
            block_dim: (GEMM_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, down_fn);
        builder
            .arg(down.bytes)
            .arg(&buffers.inter)
            .arg(&buffers.topk_weights);
        if gemv {
            builder
                .arg(&buffers.sorted_token_ids)
                .arg(&buffers.expert_ids)
                .arg(&buffers.valid_tokens)
                .arg(&top_k)
                .arg(&block_size);
        } else {
            builder
                .arg(&buffers.topk_ids)
                .arg(&buffers.valid_tokens)
                .arg(&top_k);
        }
        builder
            .arg(&hidden)
            .arg(&intermediate)
            .arg(&mut buffers.partial)
            .arg(shared_down.bytes)
            .arg(&buffers.shared_inter)
            .arg(&mut *out)
            .arg(&routed_y_i32);
        // SAFETY: as above for the routed blocks; the shared block writes
        // `out`'s `max_tokens * hidden` floats for `t < valid_tokens` only.
        unsafe { builder.launch(down_cfg) }?;
        Ok(true)
    }

    /// The routed half of the MoE block: grouped GEMM over the dispatch
    /// tables, then the fp32 weighted sum of each token's `top_k`
    /// contributions.
    ///
    /// `hidden_states` is `[max_tokens][hidden]`, `out` is the same shape.
    /// Requires [`Self::route`] and [`Self::build_dispatch`] to have run on
    /// `buffers` for this step.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_forward(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        gate: QuantTensor<'_>,
        up: QuantTensor<'_>,
        down: QuantTensor<'_>,
        hidden_states: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        buffers.require_routed("grouped_forward")?;
        self.grouped_forward_partial(stream, buffers, gate, up, down, hidden_states)?;
        let g = self.geometry;
        let top_k = g.experts_per_token as i32;
        let hidden = g.hidden as i32;
        let reduce_cfg = LaunchDims {
            grid_dim: (g.max_tokens as u32, (g.hidden as u32).div_ceil(THREADS), 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.reduce);
        builder
            .arg(&buffers.partial)
            .arg(&buffers.valid_tokens)
            .arg(&top_k)
            .arg(&hidden)
            .arg(out);
        // SAFETY: one block per token slot, gated on the device
        // `valid_tokens`; `out` is `max_tokens * hidden` floats.
        unsafe { builder.launch(reduce_cfg) }?;
        Ok(())
    }

    /// The shared expert on the integer tensor cores.
    ///
    /// Three `q8_0_proj_split` calls with a SwiGLU between the second and the
    /// third, against the fp32 kernel's two fused launches. The fusion is what
    /// is given up; the projection kernel it buys is the one already measured
    /// at 27 TOP/s on the dense projections, and the extra elementwise pass
    /// over `[max_tokens][intermediate]` is a rounding error beside it.
    ///
    /// Falls back to [`Self::shared_expert`] — the caller's job — when the
    /// weights are not Q8_0 or the batch is too short to amortize the
    /// quantization sweeps.
    pub fn shared_expert_mma(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        w: &SharedExpertInt8,
        hidden_states: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let mma = self.mma.as_ref().ok_or(MoeError::UnsupportedGeometry {
            geometry: Box::new(g),
            reason: "the integer tensor cores are unavailable on this device",
        })?;

        // `normed` again, not the routed path's leftovers: the two are the
        // same buffer today, but depending on that would make this correct by
        // coincidence. The sweep is microseconds.
        mma.quantize_rows(
            stream,
            hidden_states,
            &mut buffers.xq,
            &mut buffers.xq_scales,
            g.max_tokens,
            g.hidden,
        )
        .map_err(MoeError::Mma)?;

        for (wq, ws, dst) in [(&w.gate_q, &w.gate_s, 0usize), (&w.up_q, &w.up_s, 1usize)] {
            let target = if dst == 0 {
                &mut buffers.shared_gate_out
            } else {
                &mut buffers.shared_inter
            };
            mma.q8_0_proj_split_half(
                stream,
                wq,
                ws,
                &buffers.xq,
                &buffers.xq_scales,
                target,
                g.hidden,
                g.intermediate,
                g.max_tokens,
            )
            .map_err(MoeError::Mma)?;
        }

        let elems = g.max_tokens * g.intermediate;
        let n = elems as i64;
        let cfg = LaunchDims {
            grid_dim: ((elems as u32).div_ceil(THREADS), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.swiglu);
        builder
            .arg(&buffers.shared_gate_out)
            .arg(&buffers.shared_inter)
            .arg(&n)
            .arg(&mut buffers.shared_swiglu);
        // SAFETY: every buffer is `max_tokens * intermediate` floats and the
        // kernel bounds-checks its flat index against `n`.
        unsafe { builder.launch(cfg) }?;

        mma.quantize_rows(
            stream,
            &buffers.shared_swiglu,
            &mut buffers.siq,
            &mut buffers.siq_scales,
            g.max_tokens,
            g.intermediate,
        )
        .map_err(MoeError::Mma)?;

        mma.q8_0_proj_split_half(
            stream,
            &w.down_q,
            &w.down_s,
            &buffers.siq,
            &buffers.siq_scales,
            out,
            g.intermediate,
            g.hidden,
            g.max_tokens,
        )
        .map_err(MoeError::Mma)?;
        Ok(())
    }

    /// The shared expert, applied to every token unconditionally.
    ///
    /// Deliberately a separate entry point with no `buffers.sorted_*` in
    /// sight: the shared expert is always active, so paying for routing,
    /// sorting, or indirection on it would be pure overhead — 41 blocks'
    /// worth per token.
    ///
    /// The stacks here are single-expert: `[intermediate x hidden]` for gate
    /// and up, `[hidden x intermediate]` for down.
    #[allow(clippy::too_many_arguments)]
    pub fn shared_expert(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        gate: QuantTensor<'_>,
        up: QuantTensor<'_>,
        down: QuantTensor<'_>,
        hidden_states: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let one_expert = g.intermediate * g.hidden;
        check_stack("shared gate", gate, one_expert)?;
        check_stack("shared up", up, one_expert)?;
        check_stack("shared down", down, one_expert)?;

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

        // If either half is a community format, both take the plain path.
        // Splitting them would be correct but buys nothing: a file that
        // quantizes one of the shared expert's three tensors that way has
        // quantized all three, and keeping the branch whole means the shared
        // expert has one community shape to test rather than four.
        if ffn_community || down_community {
            let token_tiles = (g.max_tokens as u32).div_ceil(TILE_M as u32);
            let gate_code = gate.quant.code();
            let up_code = up.quant.code();
            let down_code = down.quant.code();
            let ffn_cfg = LaunchDims {
                grid_dim: ((g.intermediate as u32).div_ceil(TILE_ROWS), token_tiles, 1),
                block_dim: (GEMM_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.shared_ffn_community);
            builder
                .arg(gate.bytes)
                .arg(&gate_code)
                .arg(up.bytes)
                .arg(&up_code)
                .arg(hidden_states)
                .arg(&buffers.valid_tokens)
                .arg(&hidden)
                .arg(&intermediate)
                .arg(&mut buffers.shared_inter);
            // SAFETY: grid is (intermediate, token tiles); `shared_inter` is
            // `max_tokens * intermediate` floats and the token index is gated
            // on the device `valid_tokens`.
            unsafe { builder.launch(ffn_cfg) }?;

            let down_cfg = LaunchDims {
                grid_dim: ((g.hidden as u32).div_ceil(TILE_ROWS), token_tiles, 1),
                block_dim: (GEMM_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.shared_down_community);
            builder
                .arg(down.bytes)
                .arg(&down_code)
                .arg(&buffers.shared_inter)
                .arg(&buffers.valid_tokens)
                .arg(&hidden)
                .arg(&intermediate)
                .arg(out);
            // SAFETY: as above; `out` is `max_tokens * hidden` floats.
            unsafe { builder.launch(down_cfg) }?;
            return Ok(());
        }

        // One token is a GEMV; see `moe_shared_ffn_gemv`. Decode-width
        // batches (`1 < max_tokens <= SHARED_GEMV_MAX_TOKENS`) are the
        // same GEMV tiled over the token axis (`moe_shared_ffn_gemv_t*`),
        // not `moe_shared_ffn`: that kernel reduces the 2,048-term product
        // in one warp, the GEMV splits it across four and adds the
        // partials in shared memory, and the two trees disagree in the
        // last bits. Prefill above that bound keeps the original tile.
        let use_gemv = g.max_tokens <= SHARED_GEMV_MAX_TOKENS;
        if use_gemv && !g.hidden.is_multiple_of(SHARED_WARPS as usize * TILE_K) {
            return Err(MoeError::UnsupportedGeometry {
                geometry: Box::new(g),
                reason: "the shared-expert GEMV splits `hidden` over \
                         4 warps in 128-element tiles, so it must be a \
                         multiple of 512",
            });
        }

        if g.max_tokens == 1 {
            // One block per output row, its warps splitting the contraction.
            // See `moe_shared_ffn_gemv` for why the row-per-warp shape was
            // the wrong one at this geometry.
            let ffn_cfg = LaunchDims {
                grid_dim: (g.intermediate as u32, 1, 1),
                block_dim: (SHARED_WARPS * 32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.shared_ffn_gemv[ffn_idx]);
            builder
                .arg(gate.bytes)
                .arg(up.bytes)
                .arg(hidden_states)
                .arg(&buffers.valid_tokens)
                .arg(&hidden)
                .arg(&intermediate)
                .arg(&mut buffers.shared_inter);
            // SAFETY: `shared_inter` is `max_tokens * intermediate` floats and
            // this writes its first `intermediate`; the weight bounds are the
            // element-count checks above.
            unsafe { builder.launch(ffn_cfg) }?;

            let down_cfg = LaunchDims {
                grid_dim: ((g.hidden as u32).div_ceil(TILE_ROWS), 1, 1),
                block_dim: (GEMM_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.shared_down_gemv[down_idx]);
            builder
                .arg(down.bytes)
                .arg(&buffers.shared_inter)
                .arg(&buffers.valid_tokens)
                .arg(&hidden)
                .arg(&intermediate)
                .arg(out);
            // SAFETY: as above; `out` is `max_tokens * hidden` floats.
            unsafe { builder.launch(down_cfg) }?;
            return Ok(());
        }

        if use_gemv {
            let (slot, tile) = shared_gemv_tile_for(g.max_tokens);
            let gemv_tiles = (g.max_tokens as u32).div_ceil(tile);
            let ffn_cfg = LaunchDims {
                grid_dim: (g.intermediate as u32, gemv_tiles, 1),
                block_dim: (SHARED_WARPS * 32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.shared_ffn_gemv_tiled[slot][ffn_idx]);
            builder
                .arg(gate.bytes)
                .arg(up.bytes)
                .arg(hidden_states)
                .arg(&buffers.valid_tokens)
                .arg(&hidden)
                .arg(&intermediate)
                .arg(&mut buffers.shared_inter);
            // SAFETY: grid.x is `intermediate` and `shared_inter` is
            // `max_tokens * intermediate` floats; the token index is gated
            // on the device `valid_tokens`, and the ragged final tile
            // takes the zero-padded path so no lane reads `hidden_states`
            // past `nvalid`.
            unsafe { builder.launch(ffn_cfg) }?;

            let down_cfg = LaunchDims {
                grid_dim: ((g.hidden as u32).div_ceil(TILE_ROWS), gemv_tiles, 1),
                block_dim: (GEMM_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.shared_down_gemv_tiled[slot][down_idx]);
            builder
                .arg(down.bytes)
                .arg(&buffers.shared_inter)
                .arg(&buffers.valid_tokens)
                .arg(&hidden)
                .arg(&intermediate)
                .arg(out);
            // SAFETY: as above; `out` is `max_tokens * hidden` floats.
            unsafe { builder.launch(down_cfg) }?;
            return Ok(());
        }

        let shared = tile_shared_bytes();
        let token_tiles = (g.max_tokens as u32).div_ceil(TILE_M as u32);
        let ffn_cfg = LaunchDims {
            grid_dim: ((g.intermediate as u32).div_ceil(TILE_ROWS), token_tiles, 1),
            block_dim: (GEMM_THREADS, 1, 1),
            shared_mem_bytes: shared,
        };
        let mut builder = Cuda::launch(stream, &self.shared_ffn[ffn_idx]);
        builder
            .arg(gate.bytes)
            .arg(up.bytes)
            .arg(hidden_states)
            .arg(&buffers.valid_tokens)
            .arg(&hidden)
            .arg(&intermediate)
            .arg(&mut buffers.shared_inter);
        // SAFETY: grid is (intermediate, max_tokens) and `shared_inter` is
        // `max_tokens * intermediate` floats; the token index is gated on
        // the device `valid_tokens`.
        unsafe { builder.launch(ffn_cfg) }?;

        let down_cfg = LaunchDims {
            grid_dim: ((g.hidden as u32).div_ceil(TILE_ROWS), token_tiles, 1),
            block_dim: (GEMM_THREADS, 1, 1),
            shared_mem_bytes: shared,
        };
        let mut builder = Cuda::launch(stream, &self.shared_down[down_idx]);
        builder
            .arg(down.bytes)
            .arg(&buffers.shared_inter)
            .arg(&buffers.valid_tokens)
            .arg(&hidden)
            .arg(&intermediate)
            .arg(out);
        // SAFETY: as above; `out` is `max_tokens * hidden` floats.
        unsafe { builder.launch(down_cfg) }?;
        Ok(())
    }
}
