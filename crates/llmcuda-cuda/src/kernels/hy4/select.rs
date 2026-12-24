//! The indexer: a pass's pool keys, and which pools its rows read.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::cache::OPEN_RING_ROWS;
use super::kernels::{Hy4Kernels, dims};
use super::layer::{IndexerInputs, IndexerWeights, LayerCaches, PassView};
use super::{Hy4Error, INDEX_DIM, INDEX_HEADS, PICKS, need};
use crate::backend::Cuda;

/// Threads of a selection block. Mirrors `HY_PICK_THREADS`.
const PICK_THREADS: u32 = 512;

/// Rows a scoring block takes, a warp each.
const SCORE_ROWS: usize = 8;

/// Pools a warp of the scoring walks: few enough that a narrow pass fills
/// the card, enough that a wide one does not turn its queries for nothing.
fn score_chunk(pools: usize, groups: usize) -> usize {
    (pools * groups)
        .div_ceil(288)
        .next_multiple_of(8)
        .clamp(64, 1024)
}

/// Entries a row of the scores takes for `pools` pools.
pub(super) const fn score_stride(pools: usize) -> usize {
    pools.next_multiple_of(8)
}

impl Hy4Kernels {
    /// Write the keys of the pools the pass completes, and its members to
    /// their sequences' rings. `raw` is `indexer_k`'s output,
    /// `[rows][128]`.
    pub fn update_pools(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        ix: &IndexerWeights,
        raw: &CudaSlice<f32>,
    ) -> Result<(), Hy4Error> {
        need("indexer keys", raw.len(), pass.rows * INDEX_DIM)?;
        need(
            "indexer weights",
            ix.tensors.len(),
            IndexerWeights::ELEMENTS,
        )?;
        if pass.rows == 0 {
            return Ok(());
        }
        // Two launches where a wide pass's members would land on ones its
        // first pool still reads.
        let kernels: &[_] = if pass.longest <= OPEN_RING_ROWS {
            &[&self.pools_and_ring]
        } else {
            &[&self.pools, &self.ring]
        };
        for kernel in kernels {
            let mut b = Cuda::launch(stream, kernel);
            b.arg(raw)
                .arg(ix.tensors)
                .arg(pass.sparse_turns)
                .arg(pass.table)
                .arg(&caches.slots)
                .arg(&ix.eps);
            // SAFETY: lengths checked; a block a row, and one a pool writes;
            // the slots' extents are the caller's contract.
            unsafe { b.launch(dims((pass.rows, 1, 1), INDEX_DIM as u32)) }?;
        }
        Ok(())
    }

    /// The pools every row reads besides its own, `[rows][511]` ascending,
    /// exactly the best of the scores, ties to the earlier. A row that sees
    /// no more than 511 has nothing written, and nothing runs when none sees
    /// more.
    ///
    /// `scores` is scratch: as many rows as it holds
    /// [`PassView::pools`] scores for are done at a time, a multiple of
    /// eight where it can be.
    pub fn select(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        x: &IndexerInputs,
        scores: &mut CudaSlice<f32>,
        picks: &mut CudaSlice<i32>,
    ) -> Result<(), Hy4Error> {
        if pass.pools <= PICKS || pass.rows == 0 {
            return Ok(());
        }
        need(
            "indexer queries",
            x.queries.len(),
            pass.rows * INDEX_HEADS * INDEX_DIM,
        )?;
        need(
            "indexer head weights",
            x.weights.len(),
            pass.rows * INDEX_HEADS,
        )?;
        need("indexer picks", picks.len(), pass.rows * PICKS)?;
        let stride = score_stride(pass.pools);
        need("indexer scores", scores.len(), stride)?;
        let fits = scores.len() / stride;
        let slice = if fits >= SCORE_ROWS {
            fits / SCORE_ROWS * SCORE_ROWS
        } else {
            fits
        };
        for from in (0..pass.rows).step_by(slice) {
            let rows = slice.min(pass.rows - from);
            let warps = rows.min(SCORE_ROWS);
            let groups = rows.div_ceil(warps);
            let chunk = score_chunk(pass.pools, groups);
            let (row0, end, chunk_i, stride_i) = (
                from as i32,
                (from + rows) as i32,
                chunk as i32,
                stride as i64,
            );
            let mut b = Cuda::launch(stream, &self.score);
            b.arg(x.queries)
                .arg(x.weights)
                .arg(pass.sparse_turns)
                .arg(pass.table)
                .arg(&caches.slots)
                .arg(&mut *scores)
                .arg(&row0)
                .arg(&end)
                .arg(&chunk_i)
                .arg(&stride_i);
            let grid = (groups, pass.pools.div_ceil(chunk), 1);
            // SAFETY: lengths checked; `rows` rows of `stride` fit the
            // scores, and a warp writes its own row's chunk.
            unsafe { b.launch(dims(grid, warps as u32 * 32)) }?;
            let mut b = Cuda::launch(stream, &self.pick);
            b.arg(&*scores)
                .arg(pass.table)
                .arg(&mut *picks)
                .arg(&row0)
                .arg(&stride_i);
            // SAFETY: a block a row, writing that row's picks.
            unsafe { b.launch(dims((rows, 1, 1), PICK_THREADS)) }?;
        }
        Ok(())
    }
}
