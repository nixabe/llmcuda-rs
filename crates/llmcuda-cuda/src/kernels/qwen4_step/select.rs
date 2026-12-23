//! Which blocks a position reads.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::super::qwen4::{Indexer, Qwen4Error, Streams};
use super::step::{INDEX_THREADS, STEP_SRC};
use crate::backend::Cuda;

/// Threads of a `q4s_index_score` block, a block key each.
pub(super) const SCORE_THREADS: usize = 128;

/// Threads of a `q4s_index_pick` block. Mirrors the kernel's arrays.
pub(super) const PICK_THREADS: usize = 512;

/// Its shared words: two arrays of a 64-bit count a warp, and two of a
/// word a warp.
pub(super) const PICK_SHARED_WORDS: usize = 2 * 16 * 2 + 2 * 16;

/// Words a row too long for its threads' registers stages what is left of
/// it in: `Q4S_SCREEN_CAP` scores and a sixteen-bit block number each.
pub(super) const SCREEN_SHARED_WORDS: usize = 5632 * 3 / 2;

/// Threads of a `q4s_index_keys_half` block.
pub(super) const HALF_THREADS: usize = 256;

/// Eight-wide steps of a head `q4s_index_score_mma` holds. Mirrors
/// `Q4S_MMA_STEPS`.
pub(super) const MMA_STEPS: usize = 16;

/// Blocks a row of `q4s_index_pick_settled` lists. Mirrors `Q4S_BAND_CAP`.
pub(super) const BAND_CAP: usize = 2048;

/// Blocks it ranks. Mirrors `Q4S_BAND_RANKED`.
pub(super) const BAND_RANKED: usize = 384;

/// Key octets a warp of `q4s_index_score_mma` should walk at least, and the
/// most key slices its grid is cut into.
pub(super) const MMA_MIN_WALK: usize = 32;

pub(super) const MMA_MAX_SLICES: usize = 8;

/// The largest key norm bound the binary16 operands are trusted under: far
/// inside binary16's range.
pub(super) const HALF_KEY_LIMIT: f32 = 1.0e3;

/// The indexer's selection at any width, in two launches: every visible
/// block scored across the card, then the best `keep` picked a row.
///
/// [`super::super::qwen4::Qwen4Kernels::index_select`] does both in one block a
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
    pub(super) keys_half: CudaFunction,
    pub(super) score_mma: CudaFunction,
    pub(super) pick_settled: CudaFunction,
    pub(super) pick_settled_narrow: CudaFunction,
    /// `LLMCUDA_QWEN4_PICK_WIDE=1`: a row of the settled selection always a
    /// block of sixteen warps, for A/B.
    pub(super) pick_wide: bool,
    query: CudaFunction,
    pool: CudaFunction,
    mrope: CudaFunction,
    mtp_input: CudaFunction,
    /// A batched step's per-sequence kernels, a sequence a plane of the
    /// grid: the indexer's pool, query rotation, scoring and pick, and the
    /// attention read over the rows a sequence's block list names.
    pub(super) pool_seqs: CudaFunction,
    pub(super) query_seqs: CudaFunction,
    pub(super) score_seqs: CudaFunction,
    pub(super) pick_seqs: CudaFunction,
    pub(super) read_seqs: CudaFunction,
    combine_norm_f16: CudaFunction,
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
            pool_seqs: Cuda::kernel(&module, "q4s_index_pool_seqs")?,
            query_seqs: Cuda::kernel(&module, "q4s_index_query_seqs")?,
            score_seqs: Cuda::kernel(&module, "q4s_index_score_seqs")?,
            pick_seqs: Cuda::kernel(&module, "q4s_index_pick_seqs")?,
            read_seqs: Cuda::kernel(&module, "q4s_decode_rows_seqs")?,
            mrope: Cuda::kernel(&module, "q4s_mrope_rotate")?,
            mtp_input: Cuda::kernel(&module, "q4s_mtp_input")?,
            combine_norm_f16: Cuda::kernel(&module, "q4s_combine_norm_f16")?,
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

    /// Fused [`super::super::qwen4::Qwen4Kernels::combine_norm`] that also writes the
    /// normalized rows as fp16 into `out_half` (e.g. `HalfStage`'s staged
    /// activation buffer), avoiding a separate `hg_to_half` pass over
    /// `[positions, streams * hidden]`.
    #[allow(clippy::too_many_arguments)]
    pub fn combine_norm_f16(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        residual: &mut CudaSlice<f32>,
        output: &CudaSlice<f32>,
        inject: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        out_half: &mut CudaSlice<u16>,
        positions: usize,
        eps: f32,
    ) -> Result<(), Qwen4Error> {
        let rows = positions * g.streams;
        let elems = positions * g.wide();
        need("combine_norm_f16 residual", elems, residual.len())?;
        need(
            "combine_norm_f16 output",
            positions * g.hidden,
            output.len(),
        )?;
        need(
            "combine_norm_f16 inject",
            positions * g.bottleneck_row(),
            inject.len(),
        )?;
        need("combine_norm_f16 weight", g.wide(), weight.len())?;
        need("combine_norm_f16 out", elems, out.len())?;
        need("combine_norm_f16 out_half", elems, out_half.len())?;
        let block = if g.hidden.is_multiple_of(4) && g.hidden <= 4096 {
            (g.hidden / 4).next_multiple_of(32).clamp(32, 1024)
        } else {
            g.hidden.next_multiple_of(32).clamp(32, 1024)
        };
        let cfg = LaunchDims {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: (block.div_ceil(32) * size_of::<f32>()) as u32,
        };
        let width = g.hidden as i32;
        let streams = g.streams as i32;
        let stride = g.bottleneck_row() as i32;
        let offset = g.rank as i32;
        let mut builder = Cuda::launch(stream, &self.combine_norm_f16);
        builder
            .arg(residual)
            .arg(output)
            .arg(inject)
            .arg(weight)
            .arg(out)
            .arg(out_half)
            .arg(&width)
            .arg(&streams)
            .arg(&stride)
            .arg(&offset)
            .arg(&eps);
        // SAFETY: every buffer covers `positions` rows of its geometry, as
        // checked above; `out` and `out_half` do not alias `residual`.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`super::super::qwen4::Qwen4Kernels::index_pool`] at any width, with the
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

    /// [`super::super::qwen4::Qwen4Kernels::index_select`], with the same contract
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
            let stage_floats = if group == 1 { SCORE_THREADS * 17 } else { 0 };
            let cfg = LaunchDims {
                grid_dim: (
                    visible.div_ceil(SCORE_THREADS) as u32,
                    positions.div_ceil(group) as u32,
                    1,
                ),
                block_dim: (SCORE_THREADS as u32, 1, 1),
                shared_mem_bytes: ((group * ix.heads * ix.dim + stage_floats) * size_of::<f32>())
                    as u32,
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
            shared_mem_bytes: ((PICK_SHARED_WORDS + SCREEN_SHARED_WORDS) * size_of::<u32>()) as u32,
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

    /// [`super::super::qwen4::Qwen4Kernels::index_query`], with the same contract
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

pub(super) fn launch_index_query(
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

pub(super) fn need(what: &'static str, needed: usize, got: usize) -> Result<(), Qwen4Error> {
    if got >= needed {
        Ok(())
    } else {
        Err(Qwen4Error::TooShort { what, needed, got })
    }
}
