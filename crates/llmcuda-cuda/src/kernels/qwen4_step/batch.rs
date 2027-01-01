//! The indexer over one row of each of several sequences, and the greedy
//! choice of each row's token.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::super::extent::{elements, int, planes};
use super::super::lm_head::ARGMAX_BLOCKS;
use super::super::qwen4::{Indexer, Qwen4Error};
use super::select::{
    PICK_SHARED_WORDS, PICK_THREADS, Qwen4SelectKernels, SCORE_THREADS, SCREEN_SHARED_WORDS, need,
};
use super::step::INDEX_THREADS;
use crate::backend::Cuda;

/// Sequences one launch of the batched step's kernels carries: their
/// pointer-slot count. Mirrors `Q4S_SLOTS`, and
/// [`super::super::attention::STEP_SLOTS`].
pub const BATCH_SLOTS: usize = 8;

/// Threads of a `q4s_argmax_*` block. Mirrors `Q4S_ARGMAX_THREADS`.
const ARGMAX_THREADS: usize = 256;

/// The sizes of [`Qwen4SelectKernels::argmax_rows`]' two launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ArgmaxExtent {
    pub(super) rows: u32,
    pub(super) vocab: i32,
    /// Blocks a row, and so slots of its scratch written.
    pub(super) parts: u32,
    /// Elements of the logits, and of each scratch.
    pub(super) logits: usize,
    pub(super) scratch: usize,
}

impl ArgmaxExtent {
    /// Over `[rows][vocab]` logits, some of them.
    pub(super) fn of(rows: usize, vocab: usize) -> Result<Self, Qwen4Error> {
        const WHAT: &str = "logits to choose from";
        if rows == 0 || vocab == 0 {
            return Err(Qwen4Error::UnsupportedShape {
                what: WHAT,
                value: 0,
            });
        }
        Ok(Self {
            rows: planes("rows of logits to choose from", rows)?,
            vocab: int("vocabulary to choose from", vocab)?,
            parts: vocab.div_ceil(ARGMAX_THREADS).min(ARGMAX_BLOCKS) as u32,
            logits: elements(WHAT, &[rows, vocab])?,
            scratch: elements(WHAT, &[rows, ARGMAX_BLOCKS])?,
        })
    }
}

/// A batched step's device pointers, a sequence each, as the pointer slots
/// a launch carries: the unused slots repeat the first.
fn slots(src: &[u64]) -> [u64; BATCH_SLOTS] {
    let mut out = [src[0]; BATCH_SLOTS];
    out[..src.len()].copy_from_slice(src);
    out
}

/// The attention geometry [`Qwen4SelectKernels::read_batch_raw`] reads at.
#[derive(Debug, Clone, Copy)]
pub struct ReadGeometry {
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// `1 / sqrt(head_dim)`.
    pub scale: f32,
    /// Key slices a sequence's read is split into, a warp each.
    pub splits: usize,
}

impl Qwen4SelectKernels {
    /// [`Qwen4StepKernels::index_pool`](super::step::Qwen4StepKernels::index_pool) for one position of each of
    /// several sequences in one launch: row `s` of `raw` (`[sequences][dim]`)
    /// into sequence `s`'s carry and block keys, at its position.
    ///
    /// # Safety
    /// `partial`, `pooled` and `positions` are one device address a
    /// sequence, at most [`BATCH_SLOTS`]: a live carry of `dim` floats,
    /// block keys covering the block the position completes, and the
    /// sequence's position as one `i32`. The sequences are distinct.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn index_pool_batch_raw(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        raw: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        partial: &[u64],
        pooled: &[u64],
        positions: &[u64],
    ) -> Result<(), Qwen4Error> {
        let n = Self::batch(positions.len(), &[partial.len(), pooled.len()])?;
        need("indexer raw keys", n * ix.dim, raw.len())?;
        need("indexer norm weight", ix.dim, weight.len())?;
        let (d, block, rotated) = (ix.dim as i32, ix.block as i32, ix.rope_dim as i32);
        let cfg = LaunchDims {
            grid_dim: (n as u32, 1, 1),
            block_dim: (INDEX_THREADS as u32, 1, 1),
            shared_mem_bytes: size_of::<f32>() as u32,
        };
        let mut builder = Cuda::launch(stream, &self.pool_seqs);
        builder
            .arg(raw)
            .arg(weight)
            .arg(&d)
            .arg(&block)
            .arg(&ix.eps)
            .arg(&rotated)
            .arg(&ix.theta);
        let (a, b, c) = (slots(partial), slots(pooled), slots(positions));
        for slot in a.iter().chain(&b).chain(&c) {
            builder.arg(slot);
        }
        // SAFETY: a block a sequence, each writing its own sequence's carry
        // and at most one of its block keys, which the caller vouches for.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`Self::index_query`] for one row of each of several sequences in
    /// one launch: row `s` of `q` (`[sequences][heads][dim]`) rotated to
    /// sequence `s`'s position.
    ///
    /// # Safety
    /// `positions` is one device address a sequence, at most
    /// [`BATCH_SLOTS`], each a live `i32`.
    pub unsafe fn index_query_batch_raw(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        q: &mut CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        positions: &[u64],
    ) -> Result<(), Qwen4Error> {
        let n = Self::batch(positions.len(), &[])?;
        need("indexer queries", n * ix.heads * ix.dim, q.len())?;
        need("indexer norm weight", ix.dim, weight.len())?;
        let (d, rotated) = (ix.dim as i32, ix.rope_dim as i32);
        let cfg = LaunchDims {
            grid_dim: (n as u32, ix.heads as u32, 1),
            block_dim: (INDEX_THREADS as u32, 1, 1),
            shared_mem_bytes: size_of::<f32>() as u32,
        };
        let mut builder = Cuda::launch(stream, &self.query_seqs);
        builder
            .arg(q)
            .arg(weight)
            .arg(&d)
            .arg(&ix.eps)
            .arg(&rotated)
            .arg(&ix.theta);
        let positions = slots(positions);
        for slot in &positions {
            builder.arg(slot);
        }
        // SAFETY: a block a sequence and head, inside `q` as checked above.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`Self::index_select`] for one row of each of several sequences in
    /// two launches: row `s` of `queries` scored against sequence `s`'s
    /// block keys into row `s` of `scores`, and its best `keep` into row
    /// `s` of `out`. `most_visible` is the most blocks any of them sees.
    ///
    /// # Safety
    /// `pooled` and `positions` are one device address a sequence, at most
    /// [`BATCH_SLOTS`]: block keys covering every block the sequence's
    /// position sees, and that position as one `i32`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn index_select_batch_raw(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        queries: &CudaSlice<f32>,
        scores: &mut CudaSlice<f32>,
        out: &mut CudaSlice<i32>,
        stride: usize,
        most_visible: usize,
        pooled: &[u64],
        positions: &[u64],
    ) -> Result<(), Qwen4Error> {
        if !Self::serves(ix) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "indexer heads for the two-launch selection",
                value: ix.heads,
            });
        }
        let n = Self::batch(positions.len(), &[pooled.len()])?;
        need("indexer queries", n * ix.heads * ix.dim, queries.len())?;
        need("indexer score stride", most_visible, stride)?;
        need("indexer scores", n * stride, scores.len())?;
        need("indexer selection", n * ix.keep, out.len())?;
        let (heads, d, block, keep, stride) = (
            ix.heads as i32,
            ix.dim as i32,
            ix.block as i32,
            ix.keep as i32,
            stride as i32,
        );
        let (pooled, positions) = (slots(pooled), slots(positions));
        if most_visible > ix.keep {
            let stage_floats = SCORE_THREADS * 17;
            let cfg = LaunchDims {
                grid_dim: (most_visible.div_ceil(SCORE_THREADS) as u32, n as u32, 1),
                block_dim: (SCORE_THREADS as u32, 1, 1),
                shared_mem_bytes: ((ix.heads * ix.dim + stage_floats) * size_of::<f32>()) as u32,
            };
            let mut builder = Cuda::launch(stream, &self.score_seqs);
            builder
                .arg(queries)
                .arg(&*scores)
                .arg(&heads)
                .arg(&d)
                .arg(&block)
                .arg(&keep)
                .arg(&stride);
            for slot in pooled.iter().chain(&positions) {
                builder.arg(slot);
            }
            // SAFETY: a thread scores one block key of its plane's sequence,
            // below the blocks that sequence sees, into that sequence's row
            // of `scores`.
            unsafe { builder.launch(cfg) }?;
        }
        let cfg = LaunchDims {
            grid_dim: (n as u32, 1, 1),
            block_dim: (PICK_THREADS as u32, 1, 1),
            shared_mem_bytes: ((PICK_SHARED_WORDS + SCREEN_SHARED_WORDS) * size_of::<u32>()) as u32,
        };
        let mut builder = Cuda::launch(stream, &self.pick_seqs);
        builder
            .arg(&*scores)
            .arg(out)
            .arg(&block)
            .arg(&keep)
            .arg(&stride);
        for slot in &positions {
            builder.arg(slot);
        }
        // SAFETY: one block a sequence, 512 threads as its arrays are sized,
        // reading its row's visible scores and writing its `keep` slots.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Whether [`Self::read_batch_raw`] reads at this indexer and attention
    /// geometry: a block a power of two of positions, and the shape
    /// `attn_flash_decode_warp` takes.
    pub fn reads(ix: Indexer, g: ReadGeometry) -> bool {
        let gqa = g.q_heads / g.kv_heads.max(1);
        ix.block.is_power_of_two()
            && g.kv_heads > 0
            && g.q_heads == gqa * g.kv_heads
            && (2..=8).contains(&gqa)
            && g.head_dim.is_multiple_of(64)
            && g.head_dim / 32 <= 8
    }

    /// The split decode read of one query row of each of several sequences,
    /// in one launch, each over the rows of its own binary16 cache that its
    /// block list names: what gathering those rows
    /// ([`super::super::qwen4::Qwen4Kernels::gather_rows`]) and reading the run
    /// (`attn_flash_decode_warp`) leaves in a sequence's partials, with no
    /// run laid out. `acc`, `m` and `l` are `[sequences][splits][q_heads]`
    /// partials (`[head_dim]` each for `acc`), for
    /// `AttentionKernels::decode_combine_batch` to merge.
    ///
    /// `blocks` is `[sequences][keep]`, a sequence's selected blocks
    /// ascending; `shape` is `[sequences][3]`: the rows its list names, the
    /// cache row the rest of its run starts at, and the rows it reads. A
    /// sequence that reads densely names none and starts at zero.
    ///
    /// # Safety
    /// `k_caches` and `v_caches` are one device address a sequence, at most
    /// [`BATCH_SLOTS`]: that sequence's key and value caches, binary16,
    /// holding every row its `blocks` and `shape` name.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn read_batch_raw(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        g: ReadGeometry,
        q: &CudaSlice<f32>,
        acc: &mut CudaSlice<f32>,
        m: &mut CudaSlice<f32>,
        l: &mut CudaSlice<f32>,
        blocks: &CudaSlice<i32>,
        shape: &CudaSlice<i32>,
        k_caches: &[u64],
        v_caches: &[u64],
    ) -> Result<(), Qwen4Error> {
        if !Self::reads(ix, g) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "attention geometry for the batched read",
                value: g.head_dim,
            });
        }
        let n = Self::batch(k_caches.len(), &[v_caches.len()])?;
        let partials = n * g.splits * g.q_heads;
        need("batched read queries", n * g.q_heads * g.head_dim, q.len())?;
        need(
            "batched read partial sums",
            partials * g.head_dim,
            acc.len(),
        )?;
        need("batched read partial maxima", partials, m.len())?;
        need("batched read partial normalizers", partials, l.len())?;
        need("batched read block lists", n * ix.keep, blocks.len())?;
        need("batched read shapes", n * 3, shape.len())?;
        let (q_heads, kv_heads, head_dim, splits, shift, keep) = (
            g.q_heads as i32,
            g.kv_heads as i32,
            g.head_dim as i32,
            g.splits as i32,
            ix.block.trailing_zeros() as i32,
            ix.keep as i32,
        );
        let cfg = LaunchDims {
            grid_dim: (g.splits as u32, g.kv_heads as u32, n as u32),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.read_seqs);
        builder
            .arg(q)
            .arg(acc)
            .arg(m)
            .arg(l)
            .arg(&q_heads)
            .arg(&kv_heads)
            .arg(&head_dim)
            .arg(&g.scale)
            .arg(&splits)
            .arg(blocks)
            .arg(shape)
            .arg(&shift)
            .arg(&keep);
        let (k, v) = (slots(k_caches), slots(v_caches));
        for slot in k.iter().chain(&v) {
            builder.arg(slot);
        }
        // SAFETY: a warp a split, KV head and sequence, writing that
        // sequence's partials as sized above; the rows it reads are the
        // caller's to vouch for.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// `out[r] = argmax(logits[r])` for the first `rows` rows of
    /// `[rows][vocab]`, ties to the lower id, in two launches however many
    /// rows: what [`LmHeadKernels::argmax`](super::super::lm_head::LmHeadKernels::argmax)
    /// gives a row at a time in two launches each. A NaN is never chosen
    /// over a number, as on the host; a row of nothing above `-inf` gives 0.
    /// `values` and `indices` are scratch of [`ARGMAX_BLOCKS`] a row.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_rows(
        &self,
        stream: &Arc<CudaStream>,
        logits: &CudaSlice<f32>,
        rows: usize,
        vocab: usize,
        values: &mut CudaSlice<f32>,
        indices: &mut CudaSlice<i32>,
        out: &mut CudaSlice<i32>,
    ) -> Result<(), Qwen4Error> {
        let n = ArgmaxExtent::of(rows, vocab)?;
        need("logits to choose from", n.logits, logits.len())?;
        need("argmax values", n.scratch, values.len())?;
        need("argmax indices", n.scratch, indices.len())?;
        need("argmax choices", rows, out.len())?;
        let (slots, parts) = (ARGMAX_BLOCKS as i32, n.parts as i32);
        let cfg = |x: u32, y: u32| LaunchDims {
            grid_dim: (x, y, 1),
            block_dim: (ARGMAX_THREADS as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.argmax_parts);
        builder
            .arg(logits)
            .arg(&n.vocab)
            .arg(&slots)
            .arg(&mut *values)
            .arg(&mut *indices);
        // SAFETY: a plane a row, its threads striding that row's `vocab`
        // values, and `parts <= ARGMAX_BLOCKS` blocks a plane, each writing
        // its own slot; all inside the lengths checked above.
        unsafe { builder.launch(cfg(n.parts, n.rows)) }?;
        let mut builder = Cuda::launch(stream, &self.argmax_rows);
        builder
            .arg(&*values)
            .arg(&*indices)
            .arg(&parts)
            .arg(&slots)
            .arg(out);
        // SAFETY: a block a row, reading the `parts` slots the first launch
        // wrote for it and writing its choice.
        unsafe { builder.launch(cfg(n.rows, 1)) }?;
        Ok(())
    }

    /// The sequences a batched launch carries: `n`, when it is in range and
    /// every pointer list is as long.
    fn batch(n: usize, others: &[usize]) -> Result<usize, Qwen4Error> {
        if n == 0 || n > BATCH_SLOTS || others.iter().any(|&o| o != n) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "sequences in a batched launch",
                value: n,
            });
        }
        Ok(n)
    }
}
