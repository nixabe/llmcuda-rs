//! The indexer: a pass's pool keys, and which pools its rows read.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::cache::OPEN_RING_ROWS;
use super::kernels::{Hy4Kernels, dims};
use super::layer::{IndexerInputs, IndexerWeights, LayerCaches, PassView};
use super::{Hy4Error, INDEX_DIM, INDEX_HEADS, PICKS, need};
use crate::backend::Cuda;

/// Threads of a selection block. Mirrors `HY_PICK_THREADS`.
const PICK_THREADS: u32 = 512;

/// Warps of a scoring block.
const SCORE_WARPS: usize = 4;

/// The scoring kernels' grid over `rows` rows and `pools` pools.
struct Grid {
    /// Two rows a warp.
    pairs: bool,
    warps: usize,
    groups: usize,
    /// Pools a warp walks: few enough that a narrow pass fills the card,
    /// enough that a wide one does not turn its queries for nothing.
    chunk: usize,
}

impl Grid {
    fn new(rows: usize, pools: usize) -> Self {
        let pairs = rows > 2 * SCORE_WARPS;
        let warps = SCORE_WARPS.min(rows);
        let groups = rows.div_ceil(warps << usize::from(pairs));
        let chunk = (pools * groups)
            .div_ceil(288)
            .min(pools.div_ceil(4))
            .next_multiple_of(16)
            .clamp(64, 4_096);
        Self {
            pairs,
            warps,
            groups,
            chunk,
        }
    }

    fn dims(&self, pools: usize) -> LaunchDims {
        dims(
            (self.groups, pools.div_ceil(self.chunk), 1),
            self.warps as u32 * 32,
        )
    }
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

    fn indexed(pass: &PassView, x: &IndexerInputs) -> Result<(), Hy4Error> {
        need(
            "indexer queries",
            x.queries.len(),
            pass.rows * INDEX_HEADS * INDEX_DIM,
        )?;
        need(
            "indexer head weights",
            x.weights.len(),
            pass.rows * INDEX_HEADS,
        )
    }

    /// Every score of the pass rows `run`, `[run][stride]`, `stride` being
    /// [`PassView::pools`] to the next multiple of eight. The scores of a
    /// row's own pool and later ones are not written, nor any of a row that
    /// sees no more than 511.
    pub fn score_pools(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        x: &IndexerInputs,
        run: Range<usize>,
        scores: &mut CudaSlice<f32>,
    ) -> Result<(), Hy4Error> {
        Self::indexed(pass, x)?;
        need("pass rows", pass.rows, run.end)?;
        let stride = score_stride(pass.pools);
        need("indexer scores", scores.len(), run.len() * stride)?;
        if run.is_empty() || pass.pools == 0 {
            return Ok(());
        }
        let grid = Grid::new(run.len(), pass.pools);
        let (row0, end) = (run.start as i32, run.end as i32);
        let (chunk, stride) = (grid.chunk as i32, stride as i64);
        let mut b = Cuda::launch(stream, &self.score[usize::from(grid.pairs)]);
        b.arg(x.queries)
            .arg(x.weights)
            .arg(pass.sparse_turns)
            .arg(pass.table)
            .arg(&caches.slots)
            .arg(scores)
            .arg(&row0)
            .arg(&end)
            .arg(&chunk)
            .arg(&stride);
        // SAFETY: lengths checked; a warp writes its own rows' chunk.
        unsafe { b.launch(grid.dims(pass.pools)) }?;
        Ok(())
    }

    /// The pools every row reads besides its own, `[rows][511]` ascending,
    /// exactly the best of the scores, ties to the earlier. A row that sees
    /// no more than 511 has nothing written, and nothing runs when none sees
    /// more.
    ///
    /// `scores` is scratch, for the scores of at least one row at
    /// [`PassView::pools`]; as many rows as fit are done at a time.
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
        Self::indexed(pass, x)?;
        need("indexer picks", picks.len(), pass.rows * PICKS)?;
        let stride = score_stride(pass.pools);
        need("indexer scores", scores.len(), stride)?;
        // Whole blocks of pairs, where they fit.
        let fits = scores.len() / stride;
        let whole = fits / (2 * SCORE_WARPS) * (2 * SCORE_WARPS);
        let slice = if whole > 0 { whole } else { fits };
        for from in (0..pass.rows).step_by(slice) {
            let run = from..pass.rows.min(from + slice);
            self.score_pools(stream, pass, caches, x, run.clone(), scores)?;
            let (row0, stride) = (from as i32, stride as i64);
            let mut b = Cuda::launch(stream, &self.pick);
            b.arg(&*scores)
                .arg(pass.table)
                .arg(&mut *picks)
                .arg(&row0)
                .arg(&stride);
            // SAFETY: a block a row, writing that row's picks.
            unsafe { b.launch(dims((run.len(), 1, 1), PICK_THREADS)) }?;
        }
        Ok(())
    }
}
