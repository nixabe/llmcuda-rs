//! The sparse-attention indexer: its queries and block keys, and the
//! selection of the blocks each query reads.

use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::{GqError, GqKernels, grid};
use crate::dev::{Cuda, CudaStream};
use crate::kernels::qwen4::Indexer;

impl GqKernels {
    /// Normalize and rotate a pass's indexer queries in place, as
    /// [`Qwen4Kernels::index_query`](crate::kernels::qwen4::Qwen4Kernels::index_query)
    /// does, a thread an element: `q` is `[positions][heads][ix.dim]`, row `r`
    /// at position `first_position[0] + r`.
    ///
    /// # Safety
    /// `q` covers `positions * ix.heads * ix.dim` floats, `weight` `ix.dim`,
    /// `first_position` one `i32`.
    pub unsafe fn index_query(
        &self,
        stream: &Arc<CudaStream>,
        ix: &Indexer,
        q: DeviceAddress,
        weight: DeviceAddress,
        first_position: DeviceAddress,
        positions: usize,
    ) -> Result<(), GqError> {
        check_indexer(ix)?;
        if positions == 0 {
            return Ok(());
        }
        let (d, rotated) = (ix.dim as i32, ix.rope_dim as i32);
        let mut l = Cuda::launch(stream, &self.index_query);
        l.arg(&q)
            .arg(&weight)
            .arg(&first_position)
            .arg(&d)
            .arg(&ix.eps)
            .arg(&rotated)
            .arg(&ix.theta);
        // SAFETY: seven arguments in the kernel's order; a block a row.
        unsafe { l.launch(grid(positions, ix.heads, 1, ix.dim, 0)) }?;
        Ok(())
    }

    /// Fold a pass's raw indexer keys into the sequence's block keys, as
    /// [`Qwen4Kernels::index_pool`](crate::kernels::qwen4::Qwen4Kernels::index_pool)
    /// does, a thread an element: `raw` is the pass's `[positions][ix.dim]`
    /// from `first_position[0]` on, `pooled` receives the key of every block
    /// the pass completes, `partial` carries the open block's sum.
    ///
    /// # Safety
    /// `raw` covers `positions * ix.dim` floats, `partial` and `weight`
    /// `ix.dim`, `pooled` every block the pass completes, `first_position`
    /// one `i32`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn index_pool(
        &self,
        stream: &Arc<CudaStream>,
        ix: &Indexer,
        raw: DeviceAddress,
        partial: DeviceAddress,
        pooled: DeviceAddress,
        weight: DeviceAddress,
        first_position: DeviceAddress,
        positions: usize,
    ) -> Result<(), GqError> {
        check_indexer(ix)?;
        if positions == 0 {
            return Ok(());
        }
        let (t, d, block, rotated) = (
            positions as i32,
            ix.dim as i32,
            ix.block as i32,
            ix.rope_dim as i32,
        );
        let mut l = Cuda::launch(stream, &self.index_pool);
        l.arg(&raw)
            .arg(&partial)
            .arg(&pooled)
            .arg(&weight)
            .arg(&first_position)
            .arg(&t)
            .arg(&d)
            .arg(&block)
            .arg(&ix.eps)
            .arg(&rotated)
            .arg(&ix.theta);
        // SAFETY: eleven arguments in the kernel's order; one block.
        unsafe { l.launch(grid(1, 1, 1, ix.dim, 0)) }?;
        Ok(())
    }

    /// Slices the blocks of a query that sees `blocks` are shortlisted in
    /// before its selection, or one for none. A slice's pass is over
    /// `blocks / slices` scores and the selection's over `slices * keep`:
    /// least together at the square root of `blocks / keep`, and the
    /// selection's candidates kept within what it holds in shared memory.
    pub fn index_lists(ix: &Indexer, blocks: usize) -> usize {
        let keep = ix.keep.max(1);
        let slices = ((blocks / keep) as f64).sqrt().round() as usize;
        let slices = slices.min(INDEX_MAX_LISTS).min(INDEX_SHARED_SCORES / keep);
        if slices < INDEX_MIN_LISTS { 1 } else { slices }
    }

    /// `i32`s of scratch [`Self::index_select`] shortlists in.
    pub fn index_lists_len(ix: &Indexer) -> usize {
        INDEX_LISTED_ROWS * INDEX_MAX_LISTS * ix.keep
    }

    /// Choose the blocks each query of a pass reads, as
    /// [`Qwen4Kernels::index_select`](crate::kernels::qwen4::Qwen4Kernels::index_select)
    /// chooses them: `out` is `[positions][ix.keep]`, row `r` the ascending
    /// block indices for the query at `first_position[0] + r`.
    ///
    /// A query's selection is one workgroup's passes over every score it
    /// sees. A pass of many queries fills the card with them; a pass of at
    /// most [`INDEX_LISTED_ROWS`] (a decode step is one) leaves it idle, so
    /// given `lists` and enough blocks, several workgroups first shortlist
    /// a slice of the blocks each ([`Self::index_lists`] of them), and the
    /// selection is made from the shortlists: the same blocks.
    ///
    /// # Safety
    /// `queries` covers `positions * ix.heads * ix.dim` floats, `pooled`
    /// every block the pass's last query sees, `scores` `positions` rows of
    /// `stride` (at least those blocks), `out` `positions * ix.keep` `i32`s,
    /// `first_position` one `i32`, the same position as `host_position`,
    /// which sizes the scoring launch. `lists`, if given, is scratch of
    /// [`Self::index_lists_len`] `i32`s.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn index_select(
        &self,
        stream: &Arc<CudaStream>,
        ix: &Indexer,
        queries: DeviceAddress,
        pooled: DeviceAddress,
        scores: DeviceAddress,
        out: DeviceAddress,
        first_position: DeviceAddress,
        host_position: usize,
        positions: usize,
        stride: usize,
        lists: Option<DeviceAddress>,
    ) -> Result<(), GqError> {
        check_indexer(ix)?;
        if ix.dim > INDEX_MAX_DIM {
            return Err(GqError::Shape(format!(
                "an indexer head of {} (at most {INDEX_MAX_DIM})",
                ix.dim
            )));
        }
        if positions == 0 {
            return Ok(());
        }
        // Every block the pass's last query sees; an earlier row past its
        // own visible blocks returns at once.
        let blocks = (host_position + positions) / ix.block;
        if blocks > stride {
            return Err(GqError::Shape(format!(
                "indexer scores of {stride} a row, the pass sees {blocks} blocks"
            )));
        }
        let slices = Self::index_lists(ix, blocks);
        let lists = lists.filter(|_| positions <= INDEX_LISTED_ROWS && slices > 1);
        let blocks = blocks.max(1);
        let (heads, d, block, keep, stride) = (
            ix.heads as i32,
            ix.dim as i32,
            ix.block as i32,
            ix.keep as i32,
            stride as i32,
        );
        if positions >= INDEX_TILE_MIN_POSITIONS {
            let rows = positions as i32;
            let mut l = Cuda::launch(stream, &self.index_score_tiled);
            l.arg(&queries)
                .arg(&pooled)
                .arg(&scores)
                .arg(&first_position)
                .arg(&heads)
                .arg(&d)
                .arg(&block)
                .arg(&keep)
                .arg(&stride)
                .arg(&rows);
            // SAFETY: ten arguments in the kernel's order; a tile of 32
            // queries by 64 blocks a workgroup.
            unsafe {
                l.launch(grid(
                    blocks.div_ceil(INDEX_TILE_BLOCKS),
                    positions.div_ceil(INDEX_TILE_ROWS),
                    1,
                    256,
                    0,
                ))
            }?;
        } else {
            let mut l = Cuda::launch(stream, &self.index_score);
            l.arg(&queries)
                .arg(&pooled)
                .arg(&scores)
                .arg(&first_position)
                .arg(&heads)
                .arg(&d)
                .arg(&block)
                .arg(&keep)
                .arg(&stride);
            // SAFETY: nine arguments in the kernel's order; a wave a block.
            unsafe { l.launch(grid(blocks.div_ceil(8), positions, 1, 256, 0)) }?;
        }
        let slices32 = slices as i32;
        if let Some(lists) = &lists {
            let mut l = Cuda::launch(stream, &self.index_shortlist);
            l.arg(&scores)
                .arg(lists)
                .arg(&first_position)
                .arg(&block)
                .arg(&keep)
                .arg(&stride);
            // SAFETY: six arguments in the kernel's order; a workgroup a
            // slice and query, each row's lists `slices * keep` of the
            // scratch.
            unsafe { l.launch(grid(slices, positions, 1, INDEX_PICK_THREADS, 0)) }?;
        }
        let mut l = match &lists {
            Some(lists) => {
                let mut l = Cuda::launch(stream, &self.index_pick_listed);
                l.arg(&scores).arg(lists);
                l
            }
            None => {
                let mut l = Cuda::launch(stream, &self.index_pick);
                l.arg(&scores);
                l
            }
        };
        l.arg(&out)
            .arg(&first_position)
            .arg(&block)
            .arg(&keep)
            .arg(&stride);
        if lists.is_some() {
            l.arg(&slices32);
        }
        // SAFETY: the kernel's arguments in its order, six or over the
        // lists eight; a block a query, of 32 waves: its passes over the
        // scores are what a selection waits on.
        unsafe { l.launch(grid(positions, 1, 1, INDEX_PICK_THREADS, 0)) }?;
        Ok(())
    }
}

/// `GQ_INDEX_MAX_DIM` of `gq.h`.
const INDEX_MAX_DIM: usize = 256;

/// `GQ_TILE_ROWS` and `GQ_TILE_BLOCKS` of `gq.h`: the tiled score's tile.
const INDEX_TILE_ROWS: usize = 32;
const INDEX_TILE_BLOCKS: usize = 64;

/// Threads of the selection's one workgroup a query.
const INDEX_PICK_THREADS: usize = 1024;

/// Most queries a pass has its selection shortlisted for: those scored a
/// wave a block, short of a tile.
pub const INDEX_LISTED_ROWS: usize = INDEX_TILE_MIN_POSITIONS - 1;

/// `GQ_INDEX_SHARED_SCORES` of `gq.h`: most candidates a selection holds
/// in shared memory.
const INDEX_SHARED_SCORES: usize = 8192;

/// Most slices a query's blocks are shortlisted in.
const INDEX_MAX_LISTS: usize = 16;

/// Fewest slices worth a launch of their own. Six, at 16,384 blocks, took
/// a decode step's selections from 0.83 ms to 0.58; three, at 4,096, from
/// 0.28 to 0.33. Four and five are not measured.
const INDEX_MIN_LISTS: usize = 5;

/// Fewest queries scored by the tile rather than a wave a pair: a tile
/// of fewer rows recomputes what a short pass does not need.
const INDEX_TILE_MIN_POSITIONS: usize = 16;

/// The indexer shapes the thread-an-element kernels take: a head of whole
/// waves, at most a block, and a rotated width that is even and within it.
fn check_indexer(ix: &Indexer) -> Result<(), GqError> {
    if ix.dim == 0 || !ix.dim.is_multiple_of(32) || ix.dim > 1024 {
        return Err(GqError::Shape(
            "an indexer head of 32 to 1,024, by 32".into(),
        ));
    }
    if !ix.rope_dim.is_multiple_of(2) || ix.rope_dim > ix.dim || ix.block == 0 {
        return Err(GqError::Shape("an indexer's rotated width or block".into()));
    }
    Ok(())
}
