//! The sparse attention's indexer.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::error::{Qwen4Error, need};
use super::shape::{Indexer, MAX_BLOCK};
use super::streams::Qwen4Kernels;
use crate::dev::{Cuda, CudaSlice, CudaStream};

impl Qwen4Kernels {
    /// Fold a pass's raw indexer keys into the sequence's block keys.
    ///
    /// `raw` is `[positions][dim]`, the pass's positions from
    /// `first_position[0]` on. `pooled` receives the key of every block the
    /// pass completes, at its block index; `partial` (`[dim]`) carries the
    /// open block's sum between passes and must be zero for a new sequence.
    /// `host_position` is the same position on the host, which sizes the
    /// checks and the launch only.
    #[allow(clippy::too_many_arguments)]
    pub fn index_pool(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        raw: &CudaSlice<f32>,
        partial: &mut CudaSlice<f32>,
        pooled: &mut CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        first_position: &CudaSlice<i32>,
        host_position: usize,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        ix.check()?;
        let end = host_position + positions;
        need("indexer raw keys", positions * ix.dim, raw.len())?;
        need("indexer carry", ix.dim, partial.len())?;
        need("indexer norm weight", ix.dim, weight.len())?;
        need("indexer block keys", end / ix.block * ix.dim, pooled.len())?;
        need("indexer position", 1, first_position.len())?;
        if positions == 0 {
            return Ok(());
        }
        let threads = end / ix.block - host_position / ix.block + 1;
        if threads > MAX_BLOCK {
            return Err(Qwen4Error::UnsupportedShape {
                what: "blocks completed by one indexer pass",
                value: threads - 1,
            });
        }
        let (t, d, block, rotated) = (
            positions as i32,
            ix.dim as i32,
            ix.block as i32,
            ix.rope_dim as i32,
        );
        let mut builder = Cuda::launch(stream, &self.index_pool);
        builder
            .arg(raw)
            .arg(partial)
            .arg(pooled)
            .arg(weight)
            .arg(first_position)
            .arg(&t)
            .arg(&d)
            .arg(&block)
            .arg(&ix.eps)
            .arg(&rotated)
            .arg(&ix.theta);
        let cfg = LaunchDims {
            grid_dim: (1, 1, 1),
            block_dim: (threads as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: one thread per block the pass touches, each writing its
        // own block key inside `pooled` (checked above against the pass's
        // last complete block) and the last one the carry.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Normalize and rotate a pass's indexer queries in place:
    /// `[positions][heads][dim]`, row `r` at position `first_position[0] + r`.
    pub fn index_query(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        q: &mut CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        first_position: &CudaSlice<i32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        ix.check()?;
        need("indexer queries", positions * ix.heads * ix.dim, q.len())?;
        need("indexer norm weight", ix.dim, weight.len())?;
        need("indexer position", 1, first_position.len())?;
        if positions == 0 {
            return Ok(());
        }
        let (d, rotated) = (ix.dim as i32, ix.rope_dim as i32);
        let mut builder = Cuda::launch(stream, &self.index_query);
        builder
            .arg(q)
            .arg(weight)
            .arg(first_position)
            .arg(&d)
            .arg(&ix.eps)
            .arg(&rotated)
            .arg(&ix.theta);
        let cfg = LaunchDims {
            grid_dim: (positions as u32, ix.heads as u32, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: one block per position and head, each owning its row.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Choose the blocks each query of a pass reads: `out` is
    /// `[positions][keep]`, row `r` the ascending block indices for the
    /// query at `first_position[0] + r` — [`Indexer::blocks_read`] of them,
    /// the rest of the row untouched.
    ///
    /// `scores` is scratch, `[positions][stride]` with `stride` at least the
    /// blocks the pass's last query sees; `host_position` sizes that check.
    #[allow(clippy::too_many_arguments)]
    pub fn index_select(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        queries: &CudaSlice<f32>,
        pooled: &CudaSlice<f32>,
        scores: &mut CudaSlice<f32>,
        out: &mut CudaSlice<i32>,
        first_position: &CudaSlice<i32>,
        host_position: usize,
        positions: usize,
        stride: usize,
    ) -> Result<(), Qwen4Error> {
        ix.check()?;
        if positions == 0 {
            return Ok(());
        }
        let visible = ix.visible(host_position + positions - 1);
        need(
            "indexer queries",
            positions * ix.heads * ix.dim,
            queries.len(),
        )?;
        need("indexer block keys", visible * ix.dim, pooled.len())?;
        need("indexer score stride", visible, stride)?;
        need("indexer scores", positions * stride, scores.len())?;
        need("indexer selection", positions * ix.keep, out.len())?;
        need("indexer position", 1, first_position.len())?;
        let (heads, d, block, keep, stride) = (
            ix.heads as i32,
            ix.dim as i32,
            ix.block as i32,
            ix.keep as i32,
            stride as i32,
        );
        let mut builder = Cuda::launch(stream, &self.index_select);
        builder
            .arg(queries)
            .arg(pooled)
            .arg(scores)
            .arg(out)
            .arg(first_position)
            .arg(&heads)
            .arg(&d)
            .arg(&block)
            .arg(&keep)
            .arg(&stride);
        let cfg = LaunchDims {
            grid_dim: (positions as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: one block per query, 256 threads as the kernel's counters
        // are sized; every row's scores and selection lie inside the buffers
        // checked above.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Copy the cache rows one query reads into a dense run of `dst`:
    /// the members of the first `n_blocks` blocks of `blocks`, then
    /// `rows - n_blocks * block` positions from `tail_start` on.
    ///
    /// `src` and `dst` are rows of `row_words` 16-bit words, a cache half in
    /// whatever format it is kept.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<u16>,
        dst: &mut CudaSlice<u16>,
        blocks: &CudaSlice<i32>,
        row_words: usize,
        n_blocks: usize,
        block: usize,
        tail_start: usize,
        rows: usize,
    ) -> Result<(), Qwen4Error> {
        if rows == 0 {
            return Ok(());
        }
        if row_words == 0 || block == 0 || rows < n_blocks * block {
            return Err(Qwen4Error::UnsupportedShape {
                what: "gathered rows",
                value: rows,
            });
        }
        let tail = rows - n_blocks * block;
        need("gather blocks", n_blocks, blocks.len())?;
        need("gather source", (tail_start + tail) * row_words, src.len())?;
        need("gather destination", rows * row_words, dst.len())?;
        let (words, n, b, start) = (
            row_words as i32,
            n_blocks as i32,
            block as i32,
            tail_start as i32,
        );
        let mut builder = Cuda::launch(stream, &self.gather_rows);
        builder
            .arg(src)
            .arg(dst)
            .arg(blocks)
            .arg(&words)
            .arg(&n)
            .arg(&b)
            .arg(&start);
        let cfg = LaunchDims {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (row_words.clamp(32, 256) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: one block per gathered row. A selected block lies before
        // the tail, which the source was checked to hold; that the indices
        // are such blocks is the selection kernel's output contract.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}
