//! [`MoeKernels`] routed experts: the down projection, one function a kernel.
//! Each writes a hidden row a live `(token, k)` pair to
//! [`MoeBuffers::partial`].

use super::super::*;
use super::path::DownPath;

impl MoeKernels {
    /// Launch the down projection on the path chosen for it.
    pub(super) fn routed_down(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        path: DownPath,
        down: QuantTensor<'_>,
    ) -> Result<(), MoeError> {
        match path {
            DownPath::KqGemv(format) => self.down_kq_gemv(stream, buffers, format, down),
            DownPath::Kq {
                format,
                staged,
                summed,
            } => self.down_kq(stream, buffers, format, staged, summed, down),
            DownPath::Community => self.down_community(stream, buffers, down),
            DownPath::Gemv => self.down_gemv(stream, buffers, down),
            DownPath::Mma { staged } => self.down_mma(stream, buffers, staged, down),
            DownPath::Flat => self.down_flat(stream, buffers, down),
            DownPath::Tiled => self.down_tiled(stream, buffers, down),
        }
    }

    /// A narrow pass through `moe_kq`'s fp32 kernels.
    fn down_kq_gemv(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        format: KqFormat,
        down: QuantTensor<'_>,
    ) -> Result<(), MoeError> {
        let kq_shape = self.kq_shape();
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
        Ok(())
    }

    /// A wide pass in a community format, on the tensor cores.
    fn down_kq(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        format: KqFormat,
        staged: bool,
        summed: bool,
        down: QuantTensor<'_>,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let kq_shape = self.kq_shape();
        let (kq, mma) = (
            self.kq.as_ref().expect("checked above"),
            self.mma.as_ref().expect("checked above"),
        );
        if !staged {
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
        if !summed && format.has_minimum() {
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
        Ok(())
    }

    /// Any format at any width: the kernel that branches on it.
    fn down_community(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        down: QuantTensor<'_>,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let [top_k, block_size, hidden, intermediate] = self.launch_sizes();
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
        Ok(())
    }

    /// One token, in a tuned format.
    fn down_gemv(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        down: QuantTensor<'_>,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let [top_k, block_size, hidden, intermediate] = self.launch_sizes();
        let down_idx = down.quant.tuned_index();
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
        // SAFETY: the bounds of the tiled launch below.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// A wide pass in Q8_0, on the tensor cores.
    fn down_mma(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        staged: bool,
        down: QuantTensor<'_>,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let [top_k, block_size, hidden, intermediate] = self.launch_sizes();
        let mma = self.mma.as_ref().expect("checked above");
        // One row per dispatch slot. Padding slots hold whatever the last
        // step left in `inter` and are quantized along with the rest; the
        // kernel stages them as zero rather than reading them, so their
        // contents never reach an accumulator.
        if !staged {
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
        Ok(())
    }

    /// The direct routed-pair kernel.
    fn down_flat(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        down: QuantTensor<'_>,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let [top_k, _, hidden, intermediate] = self.launch_sizes();
        let down_idx = down.quant.tuned_index();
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
        Ok(())
    }

    /// The tiled fp32 GEMM in a tuned format.
    fn down_tiled(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        down: QuantTensor<'_>,
    ) -> Result<(), MoeError> {
        let g = self.geometry;
        let [top_k, block_size, hidden, intermediate] = self.launch_sizes();
        let down_idx = down.quant.tuned_index();
        let down_cfg = LaunchDims {
            grid_dim: (
                (g.hidden as u32).div_ceil(TILE_ROWS),
                g.expert_block_capacity() as u32,
                1,
            ),
            block_dim: (GEMM_THREADS, 1, 1),
            shared_mem_bytes: tile_shared_bytes(),
        };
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
        // SAFETY: the grid is the dispatch-block capacity, what `expert_ids`
        // holds; `partial` is `max_flat_pairs * hidden`
        // floats and is indexed by `flat * hidden + h` with `flat <
        // valid_tokens * top_k <= max_flat_pairs`.
        unsafe { builder.launch(down_cfg) }?;
        Ok(())
    }
}
