//! `qwen4exp`'s narrow pass — a decode step, a batch of them, a prompt's
//! last rows — where it differs from the wide one: the stream mixer in two
//! launches, and the indexer's rotation across threads.
//!
//! [`super::qwen4`] has the operations one at a time, which is what a
//! differential test wants and what a wide pass can afford. A decode step
//! runs 81 mixers, and at one row each of them was seven launches whose
//! arithmetic the device finished faster than the host could issue them:
//! measured on the shipped file, the mixers were 4.2 ms of a 15.6 ms step's
//! kernel time and 570 of its 1,450 launches.
//!
//! - [`Qwen4StepKernels::mix_down`]: the bottleneck and the injection
//!   weights of every row, scaled, with the bottleneck's SiLU. One block per
//!   four output rows, its eight warps each taking an eighth of the 8,192
//!   inputs — the projection it replaces gave a row group one warp, which
//!   walked all of them serially.
//! - [`Qwen4StepKernels::mix_up`]: the gate projection, its sigmoid and the
//!   mean over streams, a warp per output channel over that channel's row of
//!   every stream. (A thread per channel, walking its rows alone, measured
//!   41 us a launch against this form's and the two launches it replaced.)
//! - [`Qwen4StepKernels::index_pool`] and
//!   [`Qwen4StepKernels::index_query`]: [`super::qwen4`]'s, with the rotary
//!   pairs — a double-precision power, sine and cosine each — split across a
//!   block's threads instead of walked by one.
//!
//! Both mixer kernels read a Q8_0 matrix in the split layout
//! ([`super::mma::MmaKernels::repack_q8_0_half`]): the quants contiguous,
//! one fp16 scale a 32-element block. A block's products are summed and the
//! scale applied to the sum, in fp32 throughout; the int8 reach the float
//! pipe through the mantissa of `2^23` rather than a conversion, which on
//! Turing issues at a quarter of the multiply-add rate.
//!
//! CUDA C++, compiled at load.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::qwen4::{Indexer, Qwen4Error, Streams};
use crate::backend::Cuda;

/// Output rows one block of `q4s_mix_down` owns. Mirrors `Q4S_ROWS`.
const DOWN_ROWS: usize = 4;
/// Warps of that block, each an equal slice of the inputs.
const DOWN_WARPS: usize = 8;
/// Warps of a `q4s_mix_up` block, a channel each.
const UP_WARPS: usize = 8;
/// Most streams `q4s_mix_up` carries a sum for. Mirrors `Q4S_UP_STREAMS`.
const UP_STREAMS: usize = 4;
/// Positions a mixer block contracts at once. Mirrors `Q4S_TOKENS`.
const MIX_TOKENS: usize = 4;
/// Threads the indexer kernels split a rotation across.
const INDEX_THREADS: usize = 128;

/// Most positions [`Qwen4StepKernels::index_pool`] takes: it walks the
/// blocks a pass completes one after another, which is the right shape for
/// the one a decode step completes and the wrong one for a prefill pass's
/// hundred.
pub const INDEX_POOL_MAX_POSITIONS: usize = 8;

const STEP_SRC: &str = concat!(
    "\n",
    include_str!("mix.cuh"),
    include_str!("index.cuh"),
    include_str!("score.cuh"),
);

/// A Q8_0 matrix in the split layout: quants `[rows][k]`, scales
/// `[rows][k / 32]`.
#[derive(Clone, Copy)]
pub struct SplitMatrix<'a> {
    pub quants: &'a CudaSlice<i8>,
    pub scales: &'a CudaSlice<u16>,
}

/// The compiled kernels.
pub struct Qwen4StepKernels {
    /// A block of up to four positions, of one, and of up to three.
    mix_down: [CudaFunction; 3],
    mix_up: CudaFunction,
    index_pool: CudaFunction,
    index_query: CudaFunction,
}

/// Threads of a `q4s_index_score` block, a block key each.
const SCORE_THREADS: usize = 128;
/// Threads of a `q4s_index_pick` block. Mirrors the kernel's arrays.
const PICK_THREADS: usize = 512;
/// Its shared words: two arrays of a 64-bit count a warp, and two of a
/// word a warp.
const PICK_SHARED_WORDS: usize = 2 * 16 * 2 + 2 * 16;
/// Threads of a `q4s_index_keys_half` block.
const HALF_THREADS: usize = 256;
/// Eight-wide steps of a head `q4s_index_score_mma` holds. Mirrors
/// `Q4S_MMA_STEPS`.
const MMA_STEPS: usize = 16;
/// Blocks a row of `q4s_index_pick_settled` lists. Mirrors `Q4S_BAND_CAP`.
const BAND_CAP: usize = 2048;
/// Blocks it ranks. Mirrors `Q4S_BAND_RANKED`.
const BAND_RANKED: usize = 384;
/// Fewest rows the tensor-core selection is for: a warp carries sixteen.
const SETTLED_MIN_ROWS: usize = 64;
/// Threads of a row's block in `q4s_index_pick_settled_narrow`, and the
/// keys each holds. Mirrors `Q4S_SETTLED_HELD_NARROW`.
const SETTLED_NARROW_THREADS: usize = 128;
const SETTLED_NARROW_HELD: usize = 64;
/// Key octets a warp of `q4s_index_score_mma` should walk at least, and the
/// most key slices its grid is cut into.
const MMA_MIN_WALK: usize = 32;
const MMA_MAX_SLICES: usize = 8;
/// The largest key norm bound the binary16 operands are trusted under: far
/// inside binary16's range.
const HALF_KEY_LIMIT: f32 = 1.0e3;

/// The indexer's selection at any width, in two launches: every visible
/// block scored across the card, then the best `keep` picked a row.
///
/// [`super::qwen4::Qwen4Kernels::index_select`] does both in one block a
/// row, which for one row is one block on one multiprocessor walking every
/// visible key: measured 741 us a call at 8,192 positions on an RTX 8000,
/// ten calls a decode step, and growing with the context. The scores are
/// summed in that kernel's order and the selection is the same.
pub struct Qwen4SelectKernels {
    /// One query row a block, and [`SCORE_ROWS`] of them.
    score: [CudaFunction; 2],
    pick: CudaFunction,
    /// A wide pass's selection: the block keys rounded to binary16, scored
    /// on the tensor cores, and picked with the fp32 score taken where the
    /// rounded one does not decide.
    keys_half: CudaFunction,
    score_mma: CudaFunction,
    pick_settled: CudaFunction,
    pick_settled_narrow: CudaFunction,
    /// `LLMCUDA_QWEN4_PICK_WIDE=1`: a row of the settled selection always a
    /// block of sixteen warps, for A/B.
    pick_wide: bool,
    query: CudaFunction,
    pool: CudaFunction,
    mrope: CudaFunction,
    mtp_input: CudaFunction,
}

/// Query rows a block of the wide scoring kernel carries. Mirrors
/// `q4s_index_score_r8`.
const SCORE_ROWS: usize = 8;
/// Most heads the scoring carries a sum for. Mirrors `Q4S_SCORE_HEADS`.
const SCORE_HEADS: usize = 4;

impl Qwen4SelectKernels {
    /// Compile the kernels.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, Qwen4Error> {
        let ptx = Cuda::compile(ctx, STEP_SRC, "qwen4_step").map_err(|_| {
            Qwen4Error::UnsupportedShape {
                what: "qwen4 selection kernels (compilation failed)",
                value: 0,
            }
        })?;
        let module = Cuda::load(ctx, &ptx)?;
        Ok(Self {
            score: [
                Cuda::kernel(&module, "q4s_index_score_r1")?,
                Cuda::kernel(&module, "q4s_index_score_r8")?,
            ],
            pick: Cuda::kernel(&module, "q4s_index_pick")?,
            keys_half: Cuda::kernel(&module, "q4s_index_keys_half")?,
            score_mma: Cuda::kernel(&module, "q4s_index_score_mma")?,
            pick_settled: Cuda::kernel(&module, "q4s_index_pick_settled")?,
            pick_settled_narrow: Cuda::kernel(&module, "q4s_index_pick_settled_narrow")?,
            pick_wide: std::env::var("LLMCUDA_QWEN4_PICK_WIDE").is_ok_and(|v| v == "1"),
            query: Cuda::kernel(&module, "q4s_index_query")?,
            pool: Cuda::kernel(&module, "q4s_index_pool_wide")?,
            mrope: Cuda::kernel(&module, "q4s_mrope_rotate")?,
            mtp_input: Cuda::kernel(&module, "q4s_mtp_input")?,
        })
    }

    /// Whether the kernels serve this indexer: a head's sum each in a
    /// register, and the row's queries in a block's shared memory.
    pub fn serves(ix: Indexer) -> bool {
        // A key's dimensions are loaded four to a 16-byte request.
        ix.heads <= SCORE_HEADS
            && ix.heads * ix.dim * SCORE_ROWS <= 8192
            && ix.block > 0
            && ix.dim.is_multiple_of(4)
    }

    /// [`super::qwen4::Qwen4Kernels::index_pool`] at any width, with the
    /// same contract and the same result: a block of the grid for each
    /// block of positions the pass completes, where that kernel walks them
    /// on one.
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
        if ix.block == 0 {
            return Err(Qwen4Error::UnsupportedShape {
                what: "positions in an indexer block",
                value: 0,
            });
        }
        let end = host_position + positions;
        need("indexer raw keys", positions * ix.dim, raw.len())?;
        need("indexer carry", ix.dim, partial.len())?;
        need("indexer norm weight", ix.dim, weight.len())?;
        need("indexer block keys", end / ix.block * ix.dim, pooled.len())?;
        need("indexer position", 1, first_position.len())?;
        if positions == 0 {
            return Ok(());
        }
        let (t, d, block, rotated) = (
            positions as i32,
            ix.dim as i32,
            ix.block as i32,
            ix.rope_dim as i32,
        );
        let cfg = LaunchDims {
            grid_dim: ((positions / ix.block + 1) as u32, 1, 1),
            block_dim: (INDEX_THREADS as u32, 1, 1),
            shared_mem_bytes: size_of::<f32>() as u32,
        };
        let mut builder = Cuda::launch(stream, &self.pool);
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
        // SAFETY: block `i` of the grid writes the key of the `i`-th block
        // the pass completes, inside `pooled` as checked above, and returns
        // past the last; block 0 alone writes the carry.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`super::qwen4::Qwen4Kernels::index_select`], with the same contract
    /// and the same result.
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
        if !Self::serves(ix) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "indexer heads for the two-launch selection",
                value: ix.heads,
            });
        }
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
        if visible > ix.keep {
            // A group of rows a block wherever the pass has a group to give.
            let (kernel, group) = if positions >= SCORE_ROWS {
                (&self.score[1], SCORE_ROWS)
            } else {
                (&self.score[0], 1)
            };
            let positions_i = positions as i32;
            let cfg = LaunchDims {
                grid_dim: (
                    visible.div_ceil(SCORE_THREADS) as u32,
                    positions.div_ceil(group) as u32,
                    1,
                ),
                block_dim: (SCORE_THREADS as u32, 1, 1),
                shared_mem_bytes: (group * ix.heads * ix.dim * size_of::<f32>()) as u32,
            };
            let mut builder = Cuda::launch(stream, kernel);
            builder
                .arg(queries)
                .arg(pooled)
                .arg(&*scores)
                .arg(first_position)
                .arg(&heads)
                .arg(&d)
                .arg(&block)
                .arg(&keep)
                .arg(&stride)
                .arg(&positions_i);
            // SAFETY: a thread scores one block key for a group of rows,
            // below the most blocks any of them sees, which is at most
            // `visible`: inside `pooled`; and writes a row's score only
            // below that row's own count, inside its `stride` scores.
            unsafe { builder.launch(cfg) }?;
        }
        let cfg = LaunchDims {
            grid_dim: (positions as u32, 1, 1),
            block_dim: (PICK_THREADS as u32, 1, 1),
            shared_mem_bytes: (PICK_SHARED_WORDS * size_of::<u32>()) as u32,
        };
        let mut builder = Cuda::launch(stream, &self.pick);
        builder
            .arg(&*scores)
            .arg(out)
            .arg(first_position)
            .arg(&block)
            .arg(&keep)
            .arg(&stride);
        // SAFETY: one block a row, 512 threads as its arrays are sized,
        // reading the row's visible scores and writing its `keep` slots.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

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
            // warp's walk repays loading its sixteen rows' queries.
            let octets = visible.div_ceil(8);
            let slices = (octets / (4 * MMA_MIN_WALK)).clamp(1, MMA_MAX_SLICES);
            let cfg = LaunchDims {
                grid_dim: (positions.div_ceil(16) as u32, slices as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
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
            shared_mem_bytes: ((PICK_SHARED_WORDS
                + 64
                + ix.heads * ix.dim
                + BAND_CAP
                + BAND_RANKED)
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

    /// [`super::qwen4::Qwen4Kernels::index_query`], with the same contract
    /// and the same result: the rotary pairs of a row dealt across a block's
    /// threads. That kernel gives each row and head one thread for its 32
    /// double-precision rotations, 5.5 ms a launch for a 2,048-row pass.
    pub fn index_query(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        q: &mut CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        first_position: &CudaSlice<i32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        launch_index_query(
            &self.query,
            stream,
            ix,
            q,
            weight,
            first_position,
            positions,
        )
    }
}

impl Qwen4SelectKernels {
    /// Rotate `rows` rows of `x`, from row `first_row`, each `vectors`
    /// vectors of `ix.dim` floats, to an image sequence's positions:
    /// `triples` holds a `(t, h, w)` a row, and `sections` are the model's
    /// rotary sections. The rows must be normalized and not yet rotated —
    /// the indexer's own kernels given `rope_dim` zero leave them so. The
    /// arithmetic is `llmcuda_kernels::mrope::apply_imrope`'s, which for a
    /// text row is the rotation those kernels make.
    ///
    /// Indexer queries are `vectors` = `ix.heads` a row; block keys one.
    #[allow(clippy::too_many_arguments)]
    pub fn mrope_rotate(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        x: &mut CudaSlice<f32>,
        triples: &CudaSlice<i32>,
        first_row: usize,
        rows: usize,
        vectors: usize,
        sections: [u32; 3],
    ) -> Result<(), Qwen4Error> {
        let pairs = (sections[0] + sections[1] + sections[2]) as usize;
        if ix.rope_dim != 2 * pairs || ix.rope_dim > ix.dim {
            return Err(Qwen4Error::UnsupportedShape {
                what: "indexer rotary dims for these sections",
                value: ix.rope_dim,
            });
        }
        need(
            "rotated rows",
            (first_row + rows) * vectors * ix.dim,
            x.len(),
        )?;
        need("rotary triples", 3 * rows, triples.len())?;
        if rows == 0 || vectors == 0 {
            return Ok(());
        }
        let (first_row, d, rotated) = (first_row as i32, ix.dim as i32, ix.rope_dim as i32);
        let (s1, s2) = (sections[1] as i32, sections[2] as i32);
        let cfg = LaunchDims {
            grid_dim: (rows as u32, vectors as u32, 1),
            block_dim: (pairs.next_power_of_two().min(INDEX_THREADS) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.mrope);
        builder
            .arg(x)
            .arg(triples)
            .arg(&first_row)
            .arg(&d)
            .arg(&rotated)
            .arg(&ix.theta)
            .arg(&s1)
            .arg(&s2);
        // SAFETY: one block a row and vector, inside `x` by the check above,
        // each reading its row's triple, inside `triples`.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// The MTP block's input before its projection, `positions` rows:
    /// `llmcuda_kernels::qwen4::mtp_input` for each. `e` is the rows' token
    /// embeddings, `[positions][hidden]`; `h` the trunk's residual each
    /// reads, `[positions][streams][hidden]`; `enorm` `[hidden]` and
    /// `hnorm` `[streams][hidden]` the gains. Writes
    /// `[positions][streams][2 * hidden]` into `out`. Compiled with the
    /// selection kernels because every pass has those.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_input(
        &self,
        stream: &Arc<CudaStream>,
        e: &CudaSlice<f32>,
        h: &CudaSlice<f32>,
        enorm: &CudaSlice<f32>,
        hnorm: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        positions: usize,
        hidden: usize,
        streams: usize,
        eps: f32,
    ) -> Result<(), Qwen4Error> {
        let wide = hidden * streams;
        need("mtp embeddings", positions * hidden, e.len())?;
        need("mtp residual", positions * wide, h.len())?;
        need("mtp enorm", hidden, enorm.len())?;
        need("mtp hnorm", wide, hnorm.len())?;
        need("mtp input", positions * 2 * wide, out.len())?;
        if positions == 0 || hidden == 0 || streams == 0 {
            return Ok(());
        }
        let (n, s) = (hidden as i32, streams as i32);
        let cfg = LaunchDims {
            grid_dim: ((positions * streams) as u32, 1, 1),
            block_dim: (hidden.next_multiple_of(32).min(1024) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.mtp_input);
        builder
            .arg(e)
            .arg(h)
            .arg(enorm)
            .arg(hnorm)
            .arg(out)
            .arg(&n)
            .arg(&s)
            .arg(&eps);
        // SAFETY: one block a (position, stream) row of `out`, reading its
        // position's row of `e` and of `h` and the gains, every extent
        // checked above; the block is whole warps, as the reduction needs.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}

fn launch_index_query(
    kernel: &CudaFunction,
    stream: &Arc<CudaStream>,
    ix: Indexer,
    q: &mut CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    first_position: &CudaSlice<i32>,
    positions: usize,
) -> Result<(), Qwen4Error> {
    need("indexer queries", positions * ix.heads * ix.dim, q.len())?;
    need("indexer norm weight", ix.dim, weight.len())?;
    need("indexer position", 1, first_position.len())?;
    if positions == 0 {
        return Ok(());
    }
    let (d, rotated) = (ix.dim as i32, ix.rope_dim as i32);
    let cfg = LaunchDims {
        grid_dim: (positions as u32, ix.heads as u32, 1),
        block_dim: (INDEX_THREADS as u32, 1, 1),
        shared_mem_bytes: size_of::<f32>() as u32,
    };
    let mut builder = Cuda::launch(stream, kernel);
    builder
        .arg(q)
        .arg(weight)
        .arg(first_position)
        .arg(&d)
        .arg(&ix.eps)
        .arg(&rotated)
        .arg(&ix.theta);
    // SAFETY: one block per position and head, each owning its row.
    unsafe { builder.launch(cfg) }?;
    Ok(())
}

fn need(what: &'static str, needed: usize, got: usize) -> Result<(), Qwen4Error> {
    if got >= needed {
        Ok(())
    } else {
        Err(Qwen4Error::TooShort { what, needed, got })
    }
}

impl Qwen4StepKernels {
    /// Compile the kernels.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, Qwen4Error> {
        let ptx = Cuda::compile(ctx, STEP_SRC, "qwen4_step").map_err(|_| {
            Qwen4Error::UnsupportedShape {
                what: "qwen4 step kernels (compilation failed)",
                value: 0,
            }
        })?;
        let module = Cuda::load(ctx, &ptx)?;
        Ok(Self {
            mix_down: [
                Cuda::kernel(&module, "q4s_mix_down")?,
                Cuda::kernel(&module, "q4s_mix_down_t1")?,
                Cuda::kernel(&module, "q4s_mix_down_t3")?,
            ],
            mix_up: Cuda::kernel(&module, "q4s_mix_up")?,
            index_pool: Cuda::kernel(&module, "q4s_index_pool")?,
            index_query: Cuda::kernel(&module, "q4s_index_query")?,
        })
    }

    /// Whether the mixer kernels serve a residual of this shape: the wide
    /// input in whole 32-element blocks dealt equally to eight warps, and a
    /// bottleneck a warp's lanes share out in whole words with one scale a
    /// lane.
    pub fn serves(g: Streams) -> bool {
        g.wide().is_multiple_of(32 * DOWN_WARPS)
            && g.rank.is_multiple_of(128)
            && g.rank > 0
            && g.rank <= 1024
            && g.streams <= UP_STREAMS
    }

    /// The bottleneck and the injection weights of `positions` rows of
    /// `normalized` (`[positions][wide]`): `bottleneck` is
    /// `[positions][rank]` with its SiLU applied, `inject` is
    /// `[positions][streams]`; both carry the mixer's `1 / streams`.
    ///
    /// `down` is `[rank][wide]`. `inject_rows` is `[streams][wide]`, or
    /// `None` for the head's mixer, which then writes no `inject`.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_down(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        down: SplitMatrix<'_>,
        inject_rows: Option<SplitMatrix<'_>>,
        normalized: &CudaSlice<f32>,
        bottleneck: &mut CudaSlice<f32>,
        inject: &mut CudaSlice<f32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        if !Self::serves(g) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "mixer width for the fused step",
                value: g.wide(),
            });
        }
        let (wide, kblocks) = (g.wide(), g.wide() / 32);
        let streams = if inject_rows.is_some() { g.streams } else { 0 };
        need("mix down quants", g.rank * wide, down.quants.len())?;
        need("mix down scales", g.rank * kblocks, down.scales.len())?;
        need("mix down input", positions * wide, normalized.len())?;
        need("mix down bottleneck", positions * g.rank, bottleneck.len())?;
        if let Some(rows) = inject_rows {
            need("mix inject quants", streams * wide, rows.quants.len())?;
            need("mix inject scales", streams * kblocks, rows.scales.len())?;
            need("mix inject out", positions * streams, inject.len())?;
        }
        if positions == 0 {
            return Ok(());
        }
        // Never dereferenced when `streams` is zero: the kernel indexes the
        // injection rows only for output rows past `rank`.
        let rows = inject_rows.unwrap_or(down);
        let (wide_i, rank, streams_i) = (wide as i32, g.rank as i32, streams as i32);
        let positions_i = positions as i32;
        let inv = 1.0 / g.streams as f32;
        let (kernel, group) = if positions == 1 {
            (&self.mix_down[1], 1)
        } else if positions <= 3 {
            (&self.mix_down[2], 3)
        } else {
            (&self.mix_down[0], MIX_TOKENS)
        };
        let cfg = LaunchDims {
            grid_dim: (
                (g.rank + streams).div_ceil(DOWN_ROWS) as u32,
                positions.div_ceil(group) as u32,
                1,
            ),
            block_dim: ((DOWN_WARPS * 32) as u32, 1, 1),
            shared_mem_bytes: (DOWN_WARPS * DOWN_ROWS * group * size_of::<f32>()) as u32,
        };
        let mut builder = Cuda::launch(stream, kernel);
        builder
            .arg(down.quants)
            .arg(down.scales)
            .arg(rows.quants)
            .arg(rows.scales)
            .arg(normalized)
            .arg(bottleneck)
            .arg(inject)
            .arg(&wide_i)
            .arg(&rank)
            .arg(&streams_i)
            .arg(&inv)
            .arg(&positions_i);
        // SAFETY: a block owns four output rows of up to four positions and
        // reads those positions' `wide` inputs against the rows' quants and
        // scales, all inside the lengths checked above; rows past
        // `rank + streams` and positions past `positions` are neither read
        // nor written.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// The mixer's output, `[positions][hidden]`: the mean over streams of
    /// `normalized * sigmoid(up . bottleneck)`.
    ///
    /// `up` is `[wide][rank]`; `bottleneck` is [`Self::mix_down`]'s.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_up(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        up: SplitMatrix<'_>,
        bottleneck: &CudaSlice<f32>,
        normalized: &CudaSlice<f32>,
        mixed: &mut CudaSlice<f32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        if !Self::serves(g) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "mixer width for the fused step",
                value: g.wide(),
            });
        }
        let wide = g.wide();
        need("mix up quants", wide * g.rank, up.quants.len())?;
        need("mix up scales", wide * g.rank / 32, up.scales.len())?;
        need("mix up bottleneck", positions * g.rank, bottleneck.len())?;
        need("mix up input", positions * wide, normalized.len())?;
        need("mix up mixed", positions * g.hidden, mixed.len())?;
        if positions == 0 {
            return Ok(());
        }
        let (hidden, streams, rank) = (g.hidden as i32, g.streams as i32, g.rank as i32);
        let positions_i = positions as i32;
        let inv = 1.0 / g.streams as f32;
        let cfg = LaunchDims {
            grid_dim: (
                g.hidden.div_ceil(UP_WARPS) as u32,
                positions.div_ceil(MIX_TOKENS) as u32,
                1,
            ),
            block_dim: ((UP_WARPS * 32) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.mix_up);
        builder
            .arg(up.quants)
            .arg(up.scales)
            .arg(bottleneck)
            .arg(normalized)
            .arg(mixed)
            .arg(&hidden)
            .arg(&streams)
            .arg(&rank)
            .arg(&inv)
            .arg(&positions_i);
        // SAFETY: a warp owns one channel of one position: `streams` rows
        // of `up`, one element of each stream of `normalized`, one of
        // `mixed`, all inside the lengths checked above.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`super::qwen4::Qwen4Kernels::index_pool`] for a pass of at most
    /// [`INDEX_POOL_MAX_POSITIONS`] positions, with the same contract.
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
        if positions > INDEX_POOL_MAX_POSITIONS || ix.block == 0 {
            return Err(Qwen4Error::UnsupportedShape {
                what: "positions in a step's indexer pass",
                value: positions,
            });
        }
        let end = host_position + positions;
        need("indexer raw keys", positions * ix.dim, raw.len())?;
        need("indexer carry", ix.dim, partial.len())?;
        need("indexer norm weight", ix.dim, weight.len())?;
        need("indexer block keys", end / ix.block * ix.dim, pooled.len())?;
        need("indexer position", 1, first_position.len())?;
        if positions == 0 {
            return Ok(());
        }
        let (t, d, block, rotated) = (
            positions as i32,
            ix.dim as i32,
            ix.block as i32,
            ix.rope_dim as i32,
        );
        let cfg = LaunchDims {
            grid_dim: (1, 1, 1),
            block_dim: (INDEX_THREADS as u32, 1, 1),
            shared_mem_bytes: size_of::<f32>() as u32,
        };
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
        // SAFETY: one block; it writes the keys of the blocks the pass
        // completes, inside `pooled` as checked above, and the carry.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`super::qwen4::Qwen4Kernels::index_query`], with the same contract.
    pub fn index_query(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        q: &mut CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        first_position: &CudaSlice<i32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        launch_index_query(
            &self.index_query,
            stream,
            ix,
            q,
            weight,
            first_position,
            positions,
        )
    }
}
