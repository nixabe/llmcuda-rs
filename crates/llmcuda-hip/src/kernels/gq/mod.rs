//! Products over ggml-format weights read in the file's own layout, and the
//! routed-expert and gated-attention kernels around them (`native/gq.h`).
//!
//! This set has no CUDA counterpart: the CUDA engine repacks its weights at
//! load into the few formats its kernels read, and a quant built from
//! importance-matrix codebooks (IQ2_S, IQ3_XXS, IQ3_S) is not among them.
//! Here the integer vector dots are llama.cpp's (`native/gq_vecdot.h`), so
//! every format a GGUF of this family ships is read as it is stored.
//!
//! # What a launch may touch
//!
//! Every pointer argument is a [`Span`]: a stretch of a device buffer,
//! borrowed from it. A launcher works out from its shape arguments how far
//! each kernel reads or writes from every pointer and refuses a span that
//! is shorter ([`GqError::TooShort`]), so no call here is `unsafe`: the
//! extents a caller used to promise are checked.
//!
//! Two things a check of extents cannot see, and both are between kernels
//! of this set rather than between a caller and it:
//!
//! - Indices one kernel leaves for another on the device — the router's
//!   expert ids, the sort's chunks, the indexer's block ids — are read as
//!   they were written. [`Chunks`] ties the sort's three buffers to the
//!   products that read them.
//! - A launch is queued when a call returns, not finished. A buffer
//!   outlives the launches made on it because freeing one waits for the
//!   device (`HipBuffer`'s `Drop`), as for every launcher in this crate.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::marker::PhantomData;
use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress, Element, LaunchDims};

use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError};

mod attention;
mod dense;
mod gdn;
mod index;
mod mixer;
mod moe;
mod muse;
mod muse_vision;

pub use attention::SparseRows;
pub use dense::Activations;
pub use index::INDEX_LISTED_ROWS;
pub use mixer::Injection;
pub use moe::Chunks;
pub use muse::{
    GqMuse, MUSE_HEAD, MUSE_MAX_GROUP, MUSE_PART_FLOATS, MUSE_Q8_HEAD_BYTES, MuseAttn, MuseRows,
    Spans, muse_cache_row_bytes, muse_source, top_k_scratch,
};
pub use muse_vision::{Bias, GqMuseVision, VISION_HEAD, muse_vision_source};

/// Values a q8_1 activation block quantizes.
pub const Q8_1_BLOCK: usize = 32;
/// Bytes of one q8_1 block: a binary16 scale and sum, then 32 int8.
pub const Q8_1_BYTES: usize = 36;
/// Most pairs a chunk of the wave-matrix expert products: the width
/// [`GqKernels::sort`] is asked for ahead of [`GqKernels::experts_mma`].
pub const MMA_CHUNK: usize = 64;

/// Bytes one position's row of a q8_0 attention cache takes, `kv_heads`
/// heads of `head_dim`: the codes, then a binary16 scale a run of 32
/// (`KvCacheType::Q8_0`'s layout).
pub const fn q8_cache_row_bytes(kv_heads: usize, head_dim: usize) -> usize {
    kv_heads * head_dim + kv_heads * head_dim / 16
}
/// Weight rows a block of the wave-matrix expert products, and the most
/// rows of a dense matrix whose activations are read as fp32
/// ([`Activations::F32`]).
pub const MMA_ROWS: usize = 128;
/// Tokens a wave of the dense wave-matrix product contracts:
/// `GQ_MMA_TOKENS` in `native/gq_mma.h`. With [`MMA_NT`] this is sixteen
/// accumulators, which is what a wave's registers hold beside its operands.
const MMA_TOKENS: usize = 64;
/// Sixteen-row weight operands a wave of the dense product holds:
/// `GQ_MMA_NT`.
const MMA_NT: usize = 4;
/// Token tiles a block of the dense product: waves that share one decoding
/// of their weight rows, `GQ_MMA_TW`. Decoding is most of what a low-bit
/// product costs, so a block decodes a row once for `MMA_TW * MMA_TOKENS`
/// tokens. Each output's sum runs over `k` in the same order at any shape,
/// so the products' bits do not change with it.
const MMA_TW: usize = 8;
/// Row tiles a block of the dense product, `GQ_MMA_RW`: two waves read a
/// token's activations beside each other.
const MMA_RW: usize = 2;

/// Columns an instance of the dense product handles at once: one for
/// decode, and for a pass on the vector dots the narrowest that holds its
/// columns, eight at a time past eight. An instance contracts every column
/// it was built for, so a window of two rows on the instance of eight paid
/// for eight: 19.2 ms against 12.6 on its own, a step being 8.7
/// (`bench_qwen4 --windows`, RX 9070).
const WIDTHS: [usize; 5] = [1, 2, 3, 4, 8];

/// Pairs an instance of the expert product takes of one expert at once.
const EXPERT_WIDTHS: [usize; 2] = [1, 8];

/// The dense instance a product of `ncols` columns launches.
fn fit_width(ncols: usize) -> usize {
    WIDTHS
        .into_iter()
        .find(|&w| w >= ncols)
        .unwrap_or(WIDTHS[WIDTHS.len() - 1])
}

/// Rows of a dense product a block of the `f32`/`f16`/`bf16` kernel covers.
const FLOAT_ROWS_PER_BLOCK: usize = 4;

/// A weight format, by ggml's type id (`general` GGUF type codes), with
/// the facts of its block layout the launches need. This crate does not
/// depend on the GGUF parser, so the table is its own; the engine passes
/// the id the file carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Format(pub u32);

impl Format {
    /// `(name, values a block, bytes a block, read by the integer dots)`.
    fn facts(self) -> Option<(&'static str, usize, usize, bool)> {
        Some(match self.0 {
            0 => ("f32", 1, 4, false),
            1 => ("f16", 1, 2, false),
            30 => ("bf16", 1, 2, false),
            2 => ("q4_0", 32, 18, true),
            3 => ("q4_1", 32, 20, true),
            6 => ("q5_0", 32, 22, true),
            7 => ("q5_1", 32, 24, true),
            8 => ("q8_0", 32, 34, true),
            10 => ("q2_K", 256, 84, true),
            11 => ("q3_K", 256, 110, true),
            12 => ("q4_K", 256, 144, true),
            13 => ("q5_K", 256, 176, true),
            14 => ("q6_K", 256, 210, true),
            16 => ("iq2_xxs", 256, 66, true),
            17 => ("iq2_xs", 256, 74, true),
            18 => ("iq3_xxs", 256, 98, true),
            19 => ("iq1_s", 256, 50, true),
            20 => ("iq4_nl", 32, 18, true),
            21 => ("iq3_s", 256, 110, true),
            22 => ("iq2_s", 256, 82, true),
            23 => ("iq4_xs", 256, 136, true),
            29 => ("iq1_m", 256, 56, true),
            42 => ("q2_0", 64, 18, true),
            _ => return None,
        })
    }

    /// Whether this set reads the format at all.
    pub fn is_supported(self) -> bool {
        self.facts().is_some()
    }

    /// ggml's name for it.
    pub fn name(self) -> String {
        self.facts()
            .map_or_else(|| format!("ggml type {}", self.0), |f| f.0.to_owned())
    }

    /// Values a block.
    pub fn block_size(self) -> usize {
        self.facts().map_or(0, |f| f.1)
    }

    /// Bytes a block.
    pub fn type_size(self) -> usize {
        self.facts().map_or(0, |f| f.2)
    }

    fn quantized(self) -> Option<u32> {
        self.facts().filter(|f| f.3).map(|_| self.0)
    }

    /// Whether the wave-matrix products (`gq_mma.h`) decode this format:
    /// every quantized one.
    pub fn has_mma(self) -> bool {
        self.quantized().is_some()
    }

    /// Whether the set has llama.cpp's vector dot (`gq_vecdot.h`) for this
    /// format, which its narrow and its expert products are made of. The
    /// IQ1 pair and Q2_0 are read by the wide product alone.
    fn has_vec_dot(self) -> bool {
        self.quantized()
            .is_some_and(|code| !matches!(code, 19 | 29 | 42))
    }

    fn float(self) -> Option<&'static str> {
        self.facts().filter(|f| !f.3).map(|f| f.0)
    }
}

/// Which formats' dense products the wide vector-dot product
/// (`gq_wide.h`) computes. It and the narrow ones add a row's floats in
/// different orders, so a model's choice is part of its numerics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WideFormats {
    /// The ones it is faster in at one column: Q4_K, Q5_K, IQ3_XXS and
    /// IQ3_S. And those with no other product: the IQ1 pair and Q2_0.
    Usual,
    /// Every one it reads, so that a row's bits do not depend on the width
    /// of its pass whatever mix of formats a file is in.
    All,
}

/// The source of the set: the shared definitions, then an instance a
/// (format, width) asked for.
pub fn source(dense: &[Format], experts: &[Format], wide: WideFormats) -> String {
    let mut src = String::new();
    src.push_str(include_str!("../native/gq_common.h"));
    src.push_str(include_str!("../native/iq2s_grid.h"));
    src.push_str(include_str!("../native/iq_grids.h"));
    src.push_str(include_str!("../native/gq_vecdot.h"));
    src.push_str(include_str!("../native/gq.h"));
    src.push_str(include_str!("../native/gq_moe.h"));
    src.push_str(include_str!("../native/gq_attention.h"));
    src.push_str(include_str!("../native/gq_gdn.h"));
    src.push_str(include_str!("../native/gq_index.h"));
    src.push_str(include_str!("../native/gq_mixer.h"));
    src.push_str(include_str!("../native/wmma.h"));
    let _ = writeln!(
        src,
        "#define GQ_MMA_TW {MMA_TW}\n#define GQ_MMA_RW {MMA_RW}\n\
         #define GQ_MMA_NT {MMA_NT}\n#define GQ_MMA_TOKENS {MMA_TOKENS}"
    );
    src.push_str(include_str!("../native/gq_codes.h"));
    src.push_str(include_str!("../native/gq_mma.h"));
    src.push_str(include_str!("../native/gq_wide.h"));
    let mut seen = Vec::new();
    for &ty in dense {
        if let Some(code) = ty.quantized()
            && !seen.contains(&code)
        {
            seen.push(code);
            for nc in WIDTHS {
                if ty.has_vec_dot() {
                    let _ = writeln!(src, "GQ_DENSE({code}, {nc})");
                }
                if let Some(rows) = wide_rows(wide, code, nc) {
                    let _ = writeln!(src, "GQ_WIDE({code}, {nc}, {rows})");
                }
            }
            if dense_waves(code, 1) > 1 {
                for g in ROW_GROUPS {
                    let _ = writeln!(src, "GQ_ROWS({code}, {g})");
                }
            }
            if ty.has_mma() {
                let _ = writeln!(src, "GQ_MMA({code})");
            }
        }
    }
    let mut seen = Vec::new();
    for &ty in experts {
        if let Some(code) = ty.quantized()
            && !seen.contains(&code)
        {
            seen.push(code);
            for nc in EXPERT_WIDTHS {
                let _ = writeln!(src, "GQ_MOE({code}, {nc})");
            }
            if ty.has_mma() {
                let _ = writeln!(src, "GQ_MMA_MOE({code})");
            }
            if let Some(lanes) = expert_block_lanes(code) {
                for g in EXPERT_ROW_GROUPS.into_iter().filter(|&g| g >= lanes) {
                    let _ = writeln!(src, "GQ_MOE_ROWS({code}, {g})");
                }
            }
        }
    }
    src
}

/// What a call refuses.
#[derive(Debug)]
pub enum GqError {
    /// The driver's.
    Driver(DriverError),
    /// A format the set was not built for, or does not read at all.
    Format(String),
    /// A shape the kernels cannot take.
    Shape(String),
    /// A span shorter than the launch reads or writes from it.
    TooShort {
        /// The argument.
        what: &'static str,
        /// Bytes the launch touches from the span's start.
        needed: usize,
        /// Bytes the span covers.
        got: usize,
    },
}

impl std::fmt::Display for GqError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "{e}"),
            Self::Format(s) | Self::Shape(s) => f.write_str(s),
            Self::TooShort { what, needed, got } => {
                write!(f, "{what} must cover {needed} bytes, covers {got}")
            }
        }
    }
}

impl std::error::Error for GqError {}

impl From<DriverError> for GqError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

/// The rotary positions of a pass of a sequence with images in it: a
/// `(t, h, w)` for each row (or, for
/// [`GqKernels::index_pool`](GqKernels::index_pool), each block it
/// completes), `i32`s, and the model's sections, which say which rotary
/// pair reads which of the three (`llmcuda_kernels::mrope::apply_imrope`).
/// A launch given none rotates row `r` to its first position plus `r`.
#[derive(Clone, Copy, Debug)]
pub struct Mrope<'a> {
    pub triples: Span<'a>,
    pub sections: [u32; 3],
}

impl Mrope<'_> {
    /// The kernels' three trailing arguments for `rows` triples: the
    /// buffer, or null for none, and the two sections that bound `h`
    /// and `w`.
    fn args(
        mrope: Option<Self>,
        what: &'static str,
        rows: usize,
    ) -> Result<(DeviceAddress, i32, i32), GqError> {
        match mrope {
            Some(m) => Ok((
                m.triples.ints(what, 3 * rows)?,
                m.sections[1] as i32,
                m.sections[2] as i32,
            )),
            None => Ok((DeviceAddress::from_raw(0), 0, 0)),
        }
    }
}

/// A stretch of a device buffer a launch reads or writes: where it starts
/// and how many bytes of the buffer follow, borrowed from the buffer so
/// that the buffer is alive when the launch is made.
#[derive(Clone, Copy, Debug)]
pub struct Span<'a> {
    at: DeviceAddress,
    bytes: usize,
    buffer: PhantomData<&'a ()>,
}

impl<'a> Span<'a> {
    /// All of `buffer`.
    pub fn of<T: Element>(buffer: &'a CudaSlice<T>, stream: &Arc<CudaStream>) -> Self {
        Self {
            at: Cuda::address(buffer, stream),
            bytes: Cuda::buffer_len(buffer) * size_of::<T>(),
            buffer: PhantomData,
        }
    }

    /// What follows the span's first `count` elements of `T`: nothing, if it
    /// holds no more than those.
    #[must_use]
    pub fn skip<T: Element>(self, count: usize) -> Self {
        let bytes = count.saturating_mul(size_of::<T>()).min(self.bytes);
        Self {
            at: self.at.byte_add(bytes),
            bytes: self.bytes - bytes,
            buffer: PhantomData,
        }
    }

    /// Where the span starts.
    pub fn address(self) -> DeviceAddress {
        self.at
    }

    /// Bytes the span covers.
    pub fn bytes(self) -> usize {
        self.bytes
    }

    /// The span's address, for a launch that touches `count` elements of
    /// `T` from it.
    fn hold<T>(self, what: &'static str, count: usize) -> Result<DeviceAddress, GqError> {
        let needed = count.saturating_mul(size_of::<T>());
        if needed > self.bytes {
            return Err(GqError::TooShort {
                what,
                needed,
                got: self.bytes,
            });
        }
        Ok(self.at)
    }

    /// [`Self::hold`] for `count` floats.
    fn floats(self, what: &'static str, count: usize) -> Result<DeviceAddress, GqError> {
        self.hold::<f32>(what, count)
    }

    /// [`Self::hold`] for `count` `i32`s.
    fn ints(self, what: &'static str, count: usize) -> Result<DeviceAddress, GqError> {
        self.hold::<i32>(what, count)
    }
}

/// The floats `columns` columns of `rows` values take, a column every
/// `stride`: the last is not padded to the stride.
fn strided(columns: usize, stride: usize, rows: usize) -> usize {
    match columns {
        0 => 0,
        n => (n - 1).saturating_mul(stride).saturating_add(rows),
    }
}

/// A weight matrix as the products read it: `rows` rows of `cols` values in
/// format `ty`, row after row.
#[derive(Clone, Copy, Debug)]
pub struct Matrix<'a> {
    /// Row 0 on, or for a stack of experts its first matrix on.
    pub at: Span<'a>,
    /// The storage format.
    pub ty: Format,
    /// Output rows.
    pub rows: usize,
    /// Values a row: the contraction length.
    pub cols: usize,
}

impl Matrix<'_> {
    /// Bytes of one row; none for a format the set does not read.
    pub fn row_bytes(&self) -> usize {
        match self.ty.block_size() {
            0 => 0,
            block => self.cols / block * self.ty.type_size(),
        }
    }

    /// The matrix's address, once its span is known to cover its rows.
    fn whole(&self) -> Result<DeviceAddress, GqError> {
        self.at
            .hold::<u8>("a weight matrix", self.rows * self.row_bytes())
    }
}

/// The set, compiled for a model's formats.
pub struct GqKernels {
    quantize: CudaFunction,
    mix_in: CudaFunction,
    mtp_input: CudaFunction,
    mix_bottleneck_q8: CudaFunction,
    route: CudaFunction,
    route_256: CudaFunction,
    sort: CudaFunction,
    sort_count: CudaFunction,
    sort_plan: CudaFunction,
    sort_place: CudaFunction,
    combine: CudaFunction,
    cache_admit: CudaFunction,
    cache_fill: CudaFunction,
    qk_prep: CudaFunction,
    attn_part_256: CudaFunction,
    attn_part_256_q8: CudaFunction,
    attn_merge: CudaFunction,
    gdn_conv: CudaFunction,
    gdn_gates: CudaFunction,
    gdn_norm_gate: CudaFunction,
    swiglu: CudaFunction,
    swiglu_rows: CudaFunction,
    to_half: CudaFunction,
    index_query: CudaFunction,
    index_pool: CudaFunction,
    index_score: CudaFunction,
    index_score_tiled: CudaFunction,
    index_pick: CudaFunction,
    index_shortlist: CudaFunction,
    index_pick_listed: CudaFunction,
    dense: HashMap<(u32, usize), CudaFunction>,
    /// The wide vector-dot products, by format and columns.
    wide: HashMap<(u32, usize), CudaFunction>,
    wide_formats: WideFormats,
    rows: HashMap<(u32, usize), CudaFunction>,
    gate_up: HashMap<(u32, usize), CudaFunction>,
    down: HashMap<(u32, usize), CudaFunction>,
    down_rows: HashMap<(u32, usize), CudaFunction>,
    float: HashMap<(&'static str, usize), CudaFunction>,
    float_row: HashMap<&'static str, CudaFunction>,
    mma_dense: HashMap<u32, CudaFunction>,
    /// The same over fp32 activations ([`Activations::F32`]).
    mma_dense_f32: HashMap<u32, CudaFunction>,
    mma_gate_up: HashMap<u32, CudaFunction>,
    mma_down: HashMap<u32, CudaFunction>,
}

fn grid(x: usize, y: usize, z: usize, threads: usize, shared: usize) -> LaunchDims {
    LaunchDims {
        grid_dim: (x as u32, y as u32, z as u32),
        block_dim: (threads as u32, 1, 1),
        shared_mem_bytes: shared as u32,
    }
}

/// Lanes a row takes in the short-row products (`gq_mv_rows`).
const ROW_GROUPS: [usize; 2] = [16, 32];

/// Lanes one block of a format occupies in a vector dot: `qi / vdr` of
/// gq.h's traits, for the formats whose single-column product runs eight
/// waves (the only ones with a short-row product).
fn block_lanes(code: u32) -> usize {
    match code {
        2 | 3 | 6 | 7 | 20 => 2,
        8 => 4,
        10 | 11 | 23 => 8,
        12..=14 => 16,
        _ => 32,
    }
}

/// Lanes a row takes in the short-row expert product (`gq_moe_down_rows`).
const EXPERT_ROW_GROUPS: [usize; 2] = [8, 16];

/// Lanes one block of an expert stack's format occupies in a vector dot
/// (`qi / vdr` of gq.h's traits), for the formats the short-row expert
/// product is built for: the low-bit ones qwen4exp's stacks come in.
fn expert_block_lanes(code: u32) -> Option<usize> {
    match code {
        18 | 21 | 22 => Some(8),
        _ => None,
    }
}

/// Rows a wave of the wide vector-dot product (`gq_wide.h`) holds at `nc`
/// columns, for the formats that have one: each width's best over the steps
/// of `muse-glimmer` UD-IQ3_M on an RX 9070, where one more or fewer costs
/// one to four per cent. The bits do not depend on it.
fn wide_rows(wide: WideFormats, code: u32, nc: usize) -> Option<usize> {
    let (one, two, few) = match code {
        12 | 13 => (2, 2, 4),
        18 | 21 => (3, 2, 4),
        // Over the steps of the GSQ-RCO IQ3_XXS file.
        19 | 29 | 42 => (3, 3, 3),
        8 | 10 | 11 | 16 | 17 | 22 | 23 if wide == WideFormats::All => (3, 3, 3),
        _ => return None,
    };
    Some(match nc {
        1 => one,
        2 => two,
        3 | 4 => few,
        _ => 4,
    })
}

/// Waves a block of it, which share a codebook in shared memory.
const WIDE_WAVES: usize = 8;

/// Waves a block of the dense product, as `gq_waves` in `gq.h` picks them.
fn dense_waves(code: u32, nc: usize) -> usize {
    if nc != 1 {
        return 1;
    }
    match code {
        2 | 3 | 6 | 7 | 8 | 10 | 12 | 13 | 14 | 20 | 23 => 8,
        _ => 1,
    }
}

impl GqKernels {
    /// Compile the set for dense weights in `dense` formats and expert
    /// stacks in `experts` formats. Float formats need not be listed.
    pub fn new(
        ctx: &Arc<CudaContext>,
        dense: &[Format],
        experts: &[Format],
    ) -> Result<Self, GqError> {
        Self::with_wide(ctx, dense, experts, WideFormats::Usual)
    }

    /// [`Self::new`], with the wide product's formats chosen.
    pub fn with_wide(
        ctx: &Arc<CudaContext>,
        dense: &[Format],
        experts: &[Format],
        wide: WideFormats,
    ) -> Result<Self, GqError> {
        for &ty in dense.iter().chain(experts) {
            if ty.quantized().is_none() && ty.float().is_none() {
                return Err(GqError::Format(format!(
                    "the ggml-format products do not read {}",
                    ty.name()
                )));
            }
        }
        if let Some(ty) = experts
            .iter()
            .find(|ty| ty.quantized().is_some() && !ty.has_vec_dot())
        {
            return Err(GqError::Format(format!(
                "the expert products do not read {}",
                ty.name()
            )));
        }
        let src = source(dense, experts, wide);
        let image = Cuda::compile(ctx, &src, "ggml-format products")
            .map_err(|why| GqError::Driver(DriverError::Kernels(why)))?;
        let module = Cuda::load(ctx, &image)?;
        let k = |name: &str| Cuda::kernel(&module, name);
        let mut out = Self {
            quantize: k("gq_quantize_q8_1")?,
            mix_in: k("gq_mix_in")?,
            mtp_input: k("gq_mtp_input")?,
            mix_bottleneck_q8: k("gq_mix_bottleneck_q8")?,
            route: k("gq_moe_route")?,
            route_256: k("gq_moe_route_256")?,
            sort: k("gq_moe_sort")?,
            sort_count: k("gq_moe_sort_count")?,
            sort_plan: k("gq_moe_sort_plan")?,
            sort_place: k("gq_moe_sort_place")?,
            combine: k("gq_moe_combine")?,
            cache_admit: k("gq_cache_admit")?,
            cache_fill: k("gq_cache_fill")?,
            qk_prep: k("gq_qk_prep")?,
            attn_part_256: k("gq_attn_part_256")?,
            attn_part_256_q8: k("gq_attn_part_256_q8")?,
            attn_merge: k("gq_attn_merge")?,
            gdn_conv: k("gq_gdn_conv")?,
            gdn_gates: k("gq_gdn_gates")?,
            gdn_norm_gate: k("gq_gdn_norm_gate")?,
            swiglu: k("gq_swiglu")?,
            swiglu_rows: k("gq_swiglu_rows")?,
            to_half: k("gq_to_half")?,
            index_query: k("gq_index_query")?,
            index_pool: k("gq_index_pool")?,
            index_score: k("gq_index_score")?,
            index_score_tiled: k("gq_index_score_tiled")?,
            index_pick: k("gq_index_pick")?,
            index_shortlist: k("gq_index_shortlist")?,
            index_pick_listed: k("gq_index_pick_listed")?,
            dense: HashMap::new(),
            wide_formats: wide,
            wide: HashMap::new(),
            rows: HashMap::new(),
            gate_up: HashMap::new(),
            down: HashMap::new(),
            down_rows: HashMap::new(),
            float: HashMap::new(),
            float_row: HashMap::new(),
            mma_dense: HashMap::new(),
            mma_dense_f32: HashMap::new(),
            mma_gate_up: HashMap::new(),
            mma_down: HashMap::new(),
        };
        for name in ["f32", "f16", "bf16"] {
            out.float_row
                .insert(name, k(&format!("gq_fmv_row_{name}"))?);
            for nc in WIDTHS {
                out.float
                    .insert((name, nc), k(&format!("gq_fmv_{name}_{nc}"))?);
            }
        }
        for &ty in dense {
            if let Some(code) = ty.quantized() {
                for nc in WIDTHS {
                    if ty.has_vec_dot() {
                        out.dense
                            .insert((code, nc), k(&format!("gq_mv_{code}_{nc}"))?);
                    }
                    if wide_rows(wide, code, nc).is_some() {
                        out.wide
                            .insert((code, nc), k(&format!("gq_mvw_{code}_{nc}"))?);
                    }
                }
                if dense_waves(code, 1) > 1 {
                    for g in ROW_GROUPS {
                        out.rows
                            .insert((code, g), k(&format!("gq_mvr_{code}_{g}"))?);
                    }
                }
                if ty.has_mma() {
                    out.mma_dense
                        .insert(code, k(&format!("gq_mma_dense_{code}"))?);
                    out.mma_dense_f32
                        .insert(code, k(&format!("gq_mma_dense_f32_{code}"))?);
                }
            }
        }
        for &ty in experts {
            if let Some(code) = ty.quantized() {
                for nc in EXPERT_WIDTHS {
                    out.gate_up
                        .insert((code, nc), k(&format!("gq_moe_gate_up_{code}_{nc}"))?);
                    out.down
                        .insert((code, nc), k(&format!("gq_moe_down_{code}_{nc}"))?);
                }
                if let Some(lanes) = expert_block_lanes(code) {
                    for g in EXPERT_ROW_GROUPS.into_iter().filter(|&g| g >= lanes) {
                        out.down_rows
                            .insert((code, g), k(&format!("gq_moe_down_rows_{code}_{g}"))?);
                    }
                }
                if ty.has_mma() {
                    out.mma_gate_up
                        .insert(code, k(&format!("gq_mma_gate_up_{code}"))?);
                    out.mma_down
                        .insert(code, k(&format!("gq_mma_down_{code}"))?);
                }
            }
        }
        Ok(out)
    }
}
