//! The selection for rows whose blocks have settled.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::super::qwen4::{Indexer, Qwen4Error};
use super::select::{
    BAND_CAP, BAND_RANKED, HALF_KEY_LIMIT, HALF_THREADS, MMA_MAX_SLICES, MMA_MIN_WALK, MMA_STEPS,
    PICK_SHARED_WORDS, PICK_THREADS, Qwen4SelectKernels, SCREEN_SHARED_WORDS, need,
};
use crate::backend::Cuda;

/// Fewest rows the tensor-core selection is for: a warp carries sixteen.
const SETTLED_MIN_ROWS: usize = 64;

/// Threads of a row's block in `q4s_index_pick_settled_narrow`, and the
/// keys each holds. Mirrors `Q4S_SETTLED_HELD_NARROW`.
const SETTLED_NARROW_THREADS: usize = 128;

const SETTLED_NARROW_HELD: usize = 64;

impl Qwen4SelectKernels {
    /// Whether [`Self::index_select_settled`] serves this indexer and a
    /// pass of `positions` rows: eight dimensions a tensor-core step, a
    /// head's steps in a lane's registers, and rows enough to fill them.
    pub fn settles(ix: Indexer, positions: usize) -> bool {
        Self::serves(ix)
            && ix.dim.is_multiple_of(8)
            && ix.dim <= 8 * MMA_STEPS
            && positions >= SETTLED_MIN_ROWS
    }

    /// Whether block keys of norm at most `key_bound` are inside what the
    /// binary16 operands are trusted for.
    pub fn half_serves(key_bound: f32) -> bool {
        key_bound.is_finite() && key_bound <= HALF_KEY_LIMIT
    }

    /// Words of binary16 block keys [`Self::index_select_settled`] needs
    /// for a sequence of `blocks` blocks.
    pub fn half_len(ix: Indexer, blocks: usize) -> usize {
        blocks * (ix.dim / 2)
    }

    /// [`Self::index_select`]'s selection for a wide pass, block for block,
    /// in a fraction of its arithmetic: the scores taken on the tensor
    /// cores from binary16 operands, and the fp32 sum only for the blocks
    /// whose rounded score is within the rounding's reach of the threshold.
    ///
    /// `key_bound` is at least every block key's Euclidean norm (a
    /// normalized key's is at most its norm weight's largest magnitude
    /// times `sqrt(dim)`); it sizes that reach. `scores` is left holding
    /// what the selection ran over, which is not the fp32 scores: zero and
    /// the largest float where the rounded score decided.
    #[allow(clippy::too_many_arguments)]
    pub fn index_select_settled(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        queries: &CudaSlice<f32>,
        pooled: &CudaSlice<f32>,
        half: &mut CudaSlice<u32>,
        scores: &mut CudaSlice<f32>,
        out: &mut CudaSlice<i32>,
        first_position: &CudaSlice<i32>,
        host_position: usize,
        positions: usize,
        stride: usize,
        key_bound: f32,
    ) -> Result<(), Qwen4Error> {
        if !Self::settles(ix, positions) || !Self::half_serves(key_bound) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "indexer geometry for the tensor-core selection",
                value: ix.dim,
            });
        }
        let visible = ix.visible(host_position + positions - 1);
        need(
            "indexer queries",
            positions * ix.heads * ix.dim,
            queries.len(),
        )?;
        need("indexer block keys", visible * ix.dim, pooled.len())?;
        need(
            "indexer binary16 block keys",
            Self::half_len(ix, visible),
            half.len(),
        )?;
        need("indexer score stride", visible, stride)?;
        need("indexer scores", positions * stride, scores.len())?;
        need("indexer selection", positions * ix.keep, out.len())?;
        need("indexer position", 1, first_position.len())?;
        let (heads, d, block, keep, stride, positions_i) = (
            ix.heads as i32,
            ix.dim as i32,
            ix.block as i32,
            ix.keep as i32,
            stride as i32,
            positions as i32,
        );
        if visible > ix.keep {
            let cfg = LaunchDims {
                grid_dim: (
                    Self::half_len(ix, visible).div_ceil(HALF_THREADS) as u32,
                    1,
                    1,
                ),
                block_dim: (HALF_THREADS as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.keys_half);
            builder
                .arg(pooled)
                .arg(&mut *half)
                .arg(first_position)
                .arg(&positions_i)
                .arg(&d)
                .arg(&block);
            // SAFETY: a thread rounds one pair of the block keys the pass's
            // last row sees, `visible` of them: inside `pooled` and `half`.
            unsafe { builder.launch(cfg) }?;

            // Key slices: enough that the card is full, few enough that a
            // block's walk repays loading its 64 rows' queries.
            let tiles = visible.div_ceil(32);
            let slices = (tiles / MMA_MIN_WALK).clamp(1, MMA_MAX_SLICES);
            let cfg = LaunchDims {
                grid_dim: (positions.div_ceil(64) as u32, slices as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: (32 * (ix.dim / 2 + 4) * size_of::<u32>()) as u32,
            };
            let mut builder = Cuda::launch(stream, &self.score_mma);
            builder
                .arg(queries)
                .arg(&*half)
                .arg(&*scores)
                .arg(first_position)
                .arg(&heads)
                .arg(&d)
                .arg(&block)
                .arg(&keep)
                .arg(&stride)
                .arg(&positions_i);
            // SAFETY: a warp reads sixteen rows of `queries` below
            // `positions` and the binary16 keys below the most blocks any
            // of them sees, which the launch above wrote; a lane writes a
            // row's score only below that row's own count, inside its
            // `stride` scores.
            unsafe { builder.launch(cfg) }?;
        }
        // A row a block of four warps while its threads can hold it.
        let narrow = !self.pick_wide && visible <= SETTLED_NARROW_THREADS * SETTLED_NARROW_HELD;
        let cfg = LaunchDims {
            grid_dim: (positions as u32, 1, 1),
            block_dim: (
                if narrow {
                    SETTLED_NARROW_THREADS
                } else {
                    PICK_THREADS
                } as u32,
                1,
                1,
            ),
            // Only a block of sixteen warps screens a row.
            shared_mem_bytes: ((PICK_SHARED_WORDS
                + 64
                + ix.heads * ix.dim
                + BAND_CAP
                + BAND_RANKED
                + if narrow { 0 } else { SCREEN_SHARED_WORDS })
                * size_of::<u32>()) as u32,
        };
        let mut builder = Cuda::launch(
            stream,
            if narrow {
                &self.pick_settled_narrow
            } else {
                &self.pick_settled
            },
        );
        builder
            .arg(&*scores)
            .arg(out)
            .arg(queries)
            .arg(pooled)
            .arg(first_position)
            .arg(&heads)
            .arg(&d)
            .arg(&block)
            .arg(&keep)
            .arg(&stride)
            .arg(&key_bound);
        // SAFETY: one block a row, of 512 threads or of 128 as its arrays
        // are sized for either, reading (and, where its threads cannot hold
        // them, rewriting) the row's visible scores, reading the
        // row's queries and the visible block keys, and writing its `keep`
        // slots.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}
