//! The sparse attention's indexer: which blocks a position reads.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::qwen4::Indexer;
use llmcuda_cuda::kernels::qwen4_attn;
use llmcuda_cuda::kernels::qwen4_step::{INDEX_POOL_MAX_POSITIONS, Qwen4SelectKernels};

use super::super::{Qwen4Error, err};
use super::model::Qwen4Model;
use super::pass::{Qwen4Pass, Waypoint};
use super::placements;
use super::state::Qwen4State;

impl Qwen4Pass {
    /// The indexer for one attention layer, from `self.mixed`: fold the
    /// pass's positions into the sequence's block keys, and when any query
    /// of the pass sees more blocks than it keeps, choose each query's
    /// blocks into `self.index_blocks`. Whether it chose.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn index(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        slot: usize,
        layer: usize,
        on: Waypoint<'_>,
        select: bool,
    ) -> Result<bool, Qwen4Error> {
        let (t, ix, n) = (self.rows, model.indexer, model.streams.hidden);
        let w = &model.indexers[slot];
        let (pooled, partial) = &mut state.index[slot];
        // An image sequence's block keys and queries are normalized here
        // and rotated to their own positions after.
        let pool_ix = match &state.images {
            Some(_) => Indexer { rope_dim: 0, ..ix },
            None => ix,
        };
        let index_staged = std::mem::take(&mut self.index_staged);
        // One rounding of the mixed residual to fp16 serves the keys here
        // and the queries below.
        let staged = match (&mut self.half, w.k_proj.half(), w.q_proj.half()) {
            (Some(half), Some(k), Some(_)) => {
                if !index_staged {
                    half.stage(stream, &self.mixed, t * n).map_err(err)?;
                }
                half.project(stream, k, &mut self.index_keys, n, ix.dim, t)
                    .map_err(err)?;
                true
            }
            _ => {
                self.gdn
                    .project(
                        stream,
                        w.k_proj.view()?,
                        &self.mixed,
                        &mut self.index_keys,
                        n,
                        ix.dim,
                        t,
                    )
                    .map_err(err)?;
                false
            }
        };
        on("indexer_k_raw", layer, &self.index_keys);
        match self.step.as_ref().filter(|_| t <= INDEX_POOL_MAX_POSITIONS) {
            Some(step) => step.index_pool(
                stream,
                pool_ix,
                &self.index_keys,
                partial,
                pooled,
                &w.k_norm,
                &state.slot_view,
                state.position,
                t,
            ),
            // A wide pass completes hundreds of blocks: a block of the grid
            // each. `LLMCUDA_QWEN4_POOL_SERIAL=1` walks them on one, for A/B.
            None if self.pool_serial => self.q4.index_pool(
                stream,
                pool_ix,
                &self.index_keys,
                partial,
                pooled,
                &w.k_norm,
                &state.slot_view,
                state.position,
                t,
            ),
            None => self.select.index_pool(
                stream,
                pool_ix,
                &self.index_keys,
                partial,
                pooled,
                &w.k_norm,
                &state.slot_view,
                state.position,
                t,
            ),
        }
        .map_err(err)?;
        if let Some(images) = state.images.as_ref().filter(|i| i.blocks > 0) {
            self.select
                .mrope_rotate(
                    stream,
                    ix,
                    pooled,
                    &images.d_blocks,
                    images.first_block,
                    images.blocks,
                    1,
                    placements::SECTIONS,
                )
                .map_err(err)?;
        }
        if !select || ix.is_dense(state.position + t - 1) {
            return Ok(false);
        }
        if state.max_seq > self.max_positions {
            return Err(err(format!(
                "this pass reserved score scratch for sequences of up to {} positions, not {}",
                self.max_positions, state.max_seq
            )));
        }
        match (&mut self.half, w.q_proj.half()) {
            (Some(half), Some(q)) if staged => half
                .project(stream, q, &mut self.index_queries, n, ix.heads * ix.dim, t)
                .map_err(err)?,
            _ => self
                .gdn
                .project(
                    stream,
                    w.q_proj.view()?,
                    &self.mixed,
                    &mut self.index_queries,
                    n,
                    ix.heads * ix.dim,
                    t,
                )
                .map_err(err)?,
        }
        self.select
            .index_query(
                stream,
                pool_ix,
                &mut self.index_queries,
                &w.q_norm,
                &state.slot_view,
                t,
            )
            .map_err(err)?;
        if let Some(images) = &state.images {
            self.select
                .mrope_rotate(
                    stream,
                    ix,
                    &mut self.index_queries,
                    &images.d_rows,
                    0,
                    t,
                    ix.heads,
                    placements::SECTIONS,
                )
                .map_err(err)?;
        }
        let stride = self.max_positions / ix.block;
        if !self.score_fp32
            && Qwen4SelectKernels::settles(ix, t)
            && Qwen4SelectKernels::half_serves(w.key_bound)
            && self.index_half.len() >= Qwen4SelectKernels::half_len(ix, stride)
        {
            self.select
                .index_select_settled(
                    stream,
                    ix,
                    &self.index_queries,
                    pooled,
                    &mut self.index_half,
                    &mut self.index_scores,
                    &mut self.index_blocks,
                    &state.slot_view,
                    state.position,
                    t,
                    stride,
                    w.key_bound,
                )
                .map_err(err)?;
        } else {
            self.select
                .index_select(
                    stream,
                    ix,
                    &self.index_queries,
                    pooled,
                    &mut self.index_scores,
                    &mut self.index_blocks,
                    &state.slot_view,
                    state.position,
                    t,
                    stride,
                )
                .map_err(err)?;
        }
        if t < qwen4_attn::MIN_ROWS && self.read.is_some() {
            // The one-launch read takes each row's shape, not its place in
            // a gathered run.
            let first = state.position;
            self.upload_read_shape(stream, ix, first..first + t)?;
            return Ok(true);
        }
        for (i, last) in self.index_last_host.iter_mut().enumerate() {
            *last = ix.rows_read(state.position + i) as i32 - 1;
        }
        Cuda::copy_from_host(stream, &self.index_last_host, &mut self.index_last, 0)
            .map_err(err)?;
        Ok(true)
    }

    /// What the query at each of `positions` reads, into the one-launch
    /// read's shapes: nothing its block list names and all of its cache
    /// while it reads densely, and its list's rows and the open block's
    /// after.
    pub(super) fn upload_read_shape(
        &mut self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        positions: impl Iterator<Item = usize>,
    ) -> Result<(), Qwen4Error> {
        self.read_shape_host.clear();
        for p in positions {
            self.read_shape_host.extend(if ix.is_dense(p) {
                [0, 0, p as i32 + 1]
            } else {
                [
                    (ix.blocks_read(p) * ix.block) as i32,
                    ix.tail_start(p) as i32,
                    ix.rows_read(p) as i32,
                ]
            });
        }
        let Some((_, shape)) = self.read.as_mut() else {
            return Err(err("the one-launch read was not reserved for this pass"));
        };
        if self.read_shape_host.len() > shape.len() {
            return Err(err("more rows than the one-launch read was reserved for"));
        }
        Cuda::copy_from_host(stream, &self.read_shape_host, shape, 0).map_err(err)
    }
}
