//! [`MoeKernels`] routed experts: the gate and up projections with their
//! activation, one function a kernel. Each leaves a row a dispatch slot in
//! [`MoeBuffers`].

use super::super::*;
use super::path::FfnPath;

impl MoeKernels {
    /// Launch the gate and up projections on the path chosen for them. `flat`
    /// is whether the dispatch table is one pair a block.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn routed_ffn(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        path: FfnPath,
        flat: bool,
        gate: QuantTensor<'_>,
        up: QuantTensor<'_>,
        hidden_states: &CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        match path {
            FfnPath::KqGemv(formats) => {
                self.ffn_kq_gemv(stream, buffers, formats, flat, gate, up, hidden_states)
            }
            FfnPath::Kq(formats) => self.ffn_kq(stream, buffers, formats, gate, up, hidden_states),
            FfnPath::Community => self.ffn_community(stream, buffers, gate, up, hidden_states),
            FfnPath::Gemv => self.ffn_gemv(stream, buffers, gate, up, hidden_states),
            FfnPath::Mma(quant) => self.ffn_mma(stream, buffers, quant, gate, up, hidden_states),
            FfnPath::Flat => self.ffn_flat(stream, buffers, gate, up, hidden_states),
            FfnPath::Tiled => self.ffn_tiled(stream, buffers, gate, up, hidden_states),
        }
    }

    /// A narrow pass in a community format: `moe_kq`'s fp32 kernels.
    #[allow(clippy::too_many_arguments)]
    fn ffn_kq_gemv(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        (gate_format, up_format): (KqFormat, KqFormat),
        flat: bool,
        gate: QuantTensor<'_>,
        up: QuantTensor<'_>,
        hidden_states: &CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        let kq_shape = self.kq_shape();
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
        Ok(())
    }

    /// A wide pass in a community format, on the tensor cores: int8 rows in,
    /// int8 rows out.
    fn ffn_kq(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        (gate_format, up_format): (KqFormat, KqFormat),
        gate: QuantTensor<'_>,
        up: QuantTensor<'_>,
        hidden_states: &CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let kq_shape = self.kq_shape();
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
        Ok(())
    }

    /// Any format at any width: the kernel that branches on it.
    fn ffn_community(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        gate: QuantTensor<'_>,
        up: QuantTensor<'_>,
        hidden_states: &CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let [top_k, block_size, hidden, intermediate] = self.launch_sizes();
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
        Ok(())
    }

    /// One token, in a tuned format.
    fn ffn_gemv(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        gate: QuantTensor<'_>,
        up: QuantTensor<'_>,
        hidden_states: &CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let [top_k, block_size, hidden, intermediate] = self.launch_sizes();
        let ffn_idx = gate.quant.tuned_index();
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
        Ok(())
    }

    /// A wide pass in a tuned format, on the tensor cores.
    fn ffn_mma(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        quant: ExpertQuant,
        gate: QuantTensor<'_>,
        up: QuantTensor<'_>,
        hidden_states: &CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let [top_k, block_size, hidden, intermediate] = self.launch_sizes();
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

        let q8 = quant == ExpertQuant::Q8_0;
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
        Ok(())
    }

    /// The direct routed-pair kernel: one block per live `(token, k)` pair,
    /// read straight out of `topk_ids`.
    fn ffn_flat(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        gate: QuantTensor<'_>,
        up: QuantTensor<'_>,
        hidden_states: &CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let [top_k, _, hidden, intermediate] = self.launch_sizes();
        let ffn_idx = gate.quant.tuned_index();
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
        Ok(())
    }

    /// The tiled fp32 GEMM in a tuned format.
    fn ffn_tiled(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        gate: QuantTensor<'_>,
        up: QuantTensor<'_>,
        hidden_states: &CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let [top_k, block_size, hidden, intermediate] = self.launch_sizes();
        let ffn_idx = gate.quant.tuned_index();
        let ffn_cfg = LaunchDims {
            grid_dim: (
                (g.intermediate as u32).div_ceil(TILE_ROWS),
                g.expert_block_capacity() as u32,
                1,
            ),
            block_dim: (GEMM_THREADS, 1, 1),
            shared_mem_bytes: tile_shared_bytes(),
        };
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
        Ok(())
    }
}
