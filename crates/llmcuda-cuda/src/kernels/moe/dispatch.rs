//! [`MoeKernels`] routing and the dispatch table.

use super::*;

impl MoeKernels {
    /// Routing and the dispatch table, in as few launches as the shape allows.
    ///
    /// At one token that is **one** launch: both kernels run as a single block
    /// and the second reads nothing from the first but eight expert ids. Above
    /// one token the dispatch genuinely needs a grid, so it stays two calls.
    ///
    /// `formats` are the routed stacks' formats, gate, up and down, as
    /// [`Self::expert_ffn`] and [`Self::expert_down`] will be given them: a
    /// narrow batch skips the dispatch table only when both stages will run
    /// the flat kernels, which is not a property of the width alone. A
    /// community format takes the bucketed kernels at every width, and with
    /// no table built they read whatever an earlier step left there.
    pub fn route_and_dispatch(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        logits: &CudaSlice<f32>,
        formats: [ExpertQuant; 3],
    ) -> Result<(), MoeError> {
        buffers.require_routed("route_and_dispatch")?;
        let g = self.geometry;
        if g.max_tokens != 1 {
            self.route(stream, buffers, logits)?;
            // At decode width the flat kernels consume `topk_ids` directly,
            // so sorting those same ids into expert buckets is dead work.
            if self.reads_flat_slots(formats) {
                return Ok(());
            }
            // The narrow integer community kernels take their table from
            // their own quantizer, laid in pair order.
            if self.lays_flat_table(buffers, formats) {
                return Ok(());
            }
            return self.build_dispatch(stream, buffers);
        }
        if g.num_experts > 32 * ROUTE_LANE_EXPERTS {
            return Err(MoeError::UnsupportedGeometry {
                geometry: Box::new(g),
                reason: "the routing warp holds 16 experts per lane, so at most \
                         512 experts",
            });
        }
        let num_experts = g.num_experts as i32;
        let top_k = g.experts_per_token as i32;
        let block_size = g.block_size as i32;
        let sorted_capacity = g.sorted_capacity() as i32;
        let expert_capacity = g.expert_block_capacity() as i32;
        // probs + one (float, int) reduction slot per thread + cumsum + one
        // scan total per warp.
        let shared = ((g.num_experts + THREADS as usize) * size_of::<f32>()
            + (THREADS as usize + g.num_experts + 1 + THREADS as usize / 32) * size_of::<i32>())
            as u32;

        let cfg = LaunchDims {
            grid_dim: (1, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: shared,
        };
        let mut builder = Cuda::launch(stream, &self.route_dispatch_t1);
        builder
            .arg(logits)
            .arg(&buffers.valid_tokens)
            .arg(&num_experts)
            .arg(&top_k)
            .arg(&block_size)
            .arg(&sorted_capacity)
            .arg(&expert_capacity)
            .arg(&mut buffers.topk_ids)
            .arg(&mut buffers.topk_weights)
            .arg(&mut buffers.sorted_token_ids)
            .arg(&mut buffers.expert_ids)
            .arg(&mut buffers.num_tokens_post_pad);
        // SAFETY: the union of the two kernels' own bounds, both checked in
        // their single-launch forms above and below; the shared request is
        // the sum of the two layouts, which the kernel splits at the same
        // offsets.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Softmax + top-k over all experts, entirely on the device.
    ///
    /// `logits` is `[max_tokens][num_experts]`; only the first
    /// `valid_tokens` rows are read.
    ///
    /// [`Self::route_and_dispatch`] is what the forward path calls; this is
    /// the batch half of it, and what the differential test drives directly.
    pub fn route(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
        logits: &CudaSlice<f32>,
    ) -> Result<(), MoeError> {
        buffers.require_routed("route")?;
        let g = self.geometry;
        // The top-k selection holds every expert in one warp's registers.
        if g.num_experts > 32 * ROUTE_LANE_EXPERTS {
            return Err(MoeError::UnsupportedGeometry {
                geometry: Box::new(g),
                reason: "the routing warp holds 16 experts per lane, so at most \
                         512 experts",
            });
        }
        let num_experts = g.num_experts as i32;
        let top_k = g.experts_per_token as i32;
        // probs[num_experts] + one (float, int) reduction slot per thread.
        let shared = ((g.num_experts + THREADS as usize) * size_of::<f32>()
            + THREADS as usize * size_of::<i32>()) as u32;

        let cfg = LaunchDims {
            grid_dim: (g.max_tokens as u32, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: shared,
        };
        let mut builder = Cuda::launch(stream, &self.route);
        builder
            .arg(logits)
            .arg(&buffers.valid_tokens)
            .arg(&num_experts)
            .arg(&top_k)
            .arg(&mut buffers.topk_ids)
            .arg(&mut buffers.topk_weights);
        // SAFETY: one block per token slot, bounded by the device
        // `valid_tokens`; `logits` holds `max_tokens * num_experts` floats
        // and both outputs `max_tokens * top_k`. Shared memory covers the
        // probability array plus one reduction slot per thread, which is
        // everything the kernel indexes.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Build the sorted-token indirection into the fixed-size buffers.
    ///
    /// Consumes [`Self::route`]'s `topk_ids` and writes `sorted_token_ids`,
    /// `expert_ids` and the device-side `num_tokens_post_pad`. Nothing is
    /// read back.
    ///
    /// Two launches, both at `num_experts` blocks — a fixed grid, from the
    /// geometry. The first counts each expert's selections and lays down the
    /// sentinel / INACTIVE fill; the second recomputes the shared prefix sum
    /// and scatters. The intermediate counts live in
    /// `MoeBuffers::expert_counts` on the device, so the pair is still one
    /// capturable sequence with no host round trip between the passes.
    pub fn build_dispatch(
        &self,
        stream: &Arc<CudaStream>,
        buffers: &mut MoeBuffers,
    ) -> Result<(), MoeError> {
        buffers.require_routed("build_dispatch")?;
        let g = self.geometry;
        let top_k = g.experts_per_token as i32;
        let num_experts = g.num_experts as i32;
        let block_size = g.block_size as i32;
        let sorted_capacity = g.sorted_capacity() as i32;
        let expert_capacity = g.expert_block_capacity() as i32;

        // One token is eight flat pairs, and one block can place them all —
        // see `moe_dispatch_t1`.
        if g.max_tokens == 1 {
            let cfg = LaunchDims {
                grid_dim: (1, 1, 1),
                block_dim: (THREADS, 1, 1),
                // cumsum + one scan total per warp.
                shared_mem_bytes: ((g.num_experts + 1 + THREADS as usize / 32) * size_of::<i32>())
                    as u32,
            };
            let mut builder = Cuda::launch(stream, &self.dispatch_t1);
            builder
                .arg(&buffers.topk_ids)
                .arg(&buffers.valid_tokens)
                .arg(&top_k)
                .arg(&num_experts)
                .arg(&block_size)
                .arg(&sorted_capacity)
                .arg(&expert_capacity)
                .arg(&mut buffers.sorted_token_ids)
                .arg(&mut buffers.expert_ids)
                .arg(&mut buffers.num_tokens_post_pad);
            // SAFETY: every write is bounded by `sorted_capacity` or
            // `expert_capacity`, which are this geometry's own buffer lengths;
            // `cumsum` holds `num_experts + 1` ints and the shared request
            // above is exactly that.
            unsafe { builder.launch(cfg) }?;
            return Ok(());
        }

        let cfg = LaunchDims {
            grid_dim: (g.num_experts as u32, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: (THREADS as usize * size_of::<i32>()) as u32,
        };
        let mut builder = Cuda::launch(stream, &self.align_count);
        builder
            .arg(&buffers.topk_ids)
            .arg(&buffers.valid_tokens)
            .arg(&top_k)
            .arg(&sorted_capacity)
            .arg(&expert_capacity)
            .arg(&mut buffers.sorted_token_ids)
            .arg(&mut buffers.expert_ids)
            .arg(&mut buffers.expert_counts);
        // SAFETY: one block per expert, so `blockIdx.x` is a valid expert id;
        // the shared array is one int per thread, exactly what the count
        // reduction indexes, and the two fills are bounded by the capacities
        // passed in.
        unsafe { builder.launch(cfg) }?;

        let scatter_shared = ((g.num_experts + 1 + THREADS as usize) * size_of::<i32>()) as u32;
        let scatter_cfg = LaunchDims {
            grid_dim: (g.num_experts as u32, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: scatter_shared,
        };
        let mut builder = Cuda::launch(stream, &self.align);
        builder
            .arg(&buffers.topk_ids)
            .arg(&buffers.valid_tokens)
            .arg(&buffers.expert_counts)
            .arg(&top_k)
            .arg(&num_experts)
            .arg(&block_size)
            .arg(&sorted_capacity)
            .arg(&expert_capacity)
            .arg(&mut buffers.sorted_token_ids)
            .arg(&mut buffers.expert_ids)
            .arg(&mut buffers.num_tokens_post_pad)
            .arg(&mut buffers.bucket_live);
        // SAFETY: one block per expert; the shared array is `num_experts + 1`
        // ints for the prefix sum plus one per thread for the placement scan,
        // and every global write is bounds-checked against the capacities
        // passed in. `bucket_live` is `expert_block_capacity` ints, the same
        // bound `expert_ids` writes under in the same loop.
        unsafe { builder.launch(scatter_cfg) }?;
        Ok(())
    }
}
