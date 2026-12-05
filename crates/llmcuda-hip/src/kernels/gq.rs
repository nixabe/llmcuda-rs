//! Products over ggml-format weights read in the file's own layout, and the
//! routed-expert and gated-attention kernels around them (`native/gq.h`).
//!
//! This set has no CUDA counterpart: the CUDA engine repacks its weights at
//! load into the few formats its kernels read, and a quant built from
//! importance-matrix codebooks (IQ2_S, IQ3_XXS, IQ3_S) is not among them.
//! Here the integer vector dots are llama.cpp's (`native/gq_vecdot.h`), so
//! every format a GGUF of this family ships is read as it is stored.
//!
//! Every pointer argument is a [`DeviceAddress`]: a model's tensors live in
//! slabs, and a call addresses into one. Shapes are checked here; what the
//! addresses reach is the caller's contract, as each `unsafe fn` says.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, LaunchDims, PushArg};

use crate::dev::{Cuda, CudaContext, CudaFunction, CudaStream, DriverError};
use crate::kernels::qwen4::Indexer;

/// Values a q8_1 activation block quantizes.
pub const Q8_1_BLOCK: usize = 32;
/// Bytes of one q8_1 block: a binary16 scale and sum, then 32 int8.
pub const Q8_1_BYTES: usize = 36;
/// Pairs a chunk of the wave-matrix expert products: the width
/// [`GqKernels::sort`] is asked for ahead of [`GqKernels::experts_mma`].
pub const MMA_CHUNK: usize = 16;

/// Bytes one position's row of a q8_0 attention cache takes, `kv_heads`
/// heads of `head_dim`: the codes, then a binary16 scale a run of 32
/// (`KvCacheType::Q8_0`'s layout).
pub const fn q8_cache_row_bytes(kv_heads: usize, head_dim: usize) -> usize {
    kv_heads * head_dim + kv_heads * head_dim / 16
}
/// Weight rows a block of the wave-matrix products.
const MMA_ROWS: usize = 128;
/// Tokens a block of the dense wave-matrix product.
const MMA_TOKENS: usize = 64;

/// Columns an instance of the dense or expert product handles at once.
/// One for decode; eight for everything wider, a launch covering the
/// columns in groups of eight.
const WIDTHS: [usize; 2] = [1, 8];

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
            20 => ("iq4_nl", 32, 18, true),
            21 => ("iq3_s", 256, 110, true),
            22 => ("iq2_s", 256, 82, true),
            23 => ("iq4_xs", 256, 136, true),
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
    /// every quantized one but the IQ1 pair.
    pub fn has_mma(self) -> bool {
        self.quantized()
            .is_some_and(|code| !matches!(code, 19 | 29))
    }

    fn float(self) -> Option<&'static str> {
        self.facts().filter(|f| !f.3).map(|f| f.0)
    }
}

/// The source of the set: the shared definitions, then an instance a
/// (format, width) asked for.
pub fn source(dense: &[Format], experts: &[Format]) -> String {
    let mut src = String::new();
    src.push_str(include_str!("native/gq_common.h"));
    src.push_str(include_str!("native/iq2s_grid.h"));
    src.push_str(include_str!("native/iq_grids.h"));
    src.push_str(include_str!("native/gq_vecdot.h"));
    src.push_str(include_str!("native/gq.h"));
    src.push_str(include_str!("native/wmma.h"));
    src.push_str(include_str!("native/gq_mma.h"));
    let mut seen = Vec::new();
    for &ty in dense {
        if let Some(code) = ty.quantized()
            && !seen.contains(&code)
        {
            seen.push(code);
            for nc in WIDTHS {
                let _ = writeln!(src, "GQ_DENSE({code}, {nc})");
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
            for nc in WIDTHS {
                let _ = writeln!(src, "GQ_MOE({code}, {nc})");
            }
            if ty.has_mma() {
                let _ = writeln!(src, "GQ_MMA_MOE({code})");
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
}

impl std::fmt::Display for GqError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "{e}"),
            Self::Format(s) | Self::Shape(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for GqError {}

impl From<DriverError> for GqError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

/// A weight matrix as the products read it: `rows` rows of `cols` values in
/// format `ty`, row after row.
#[derive(Clone, Copy, Debug)]
pub struct Matrix {
    /// Where row 0 starts.
    pub at: DeviceAddress,
    /// The storage format.
    pub ty: Format,
    /// Output rows.
    pub rows: usize,
    /// Values a row: the contraction length.
    pub cols: usize,
}

impl Matrix {
    /// Bytes of one row.
    pub fn row_bytes(&self) -> usize {
        self.cols / self.ty.block_size() * self.ty.type_size()
    }
}

/// The set, compiled for a model's formats.
pub struct GqKernels {
    quantize: CudaFunction,
    route: CudaFunction,
    route_256: CudaFunction,
    sort: CudaFunction,
    combine: CudaFunction,
    qk_prep: CudaFunction,
    attn_part_256: CudaFunction,
    attn_part_256_q8: CudaFunction,
    attn_merge: CudaFunction,
    gdn_conv: CudaFunction,
    gdn_gates: CudaFunction,
    gdn_norm_gate: CudaFunction,
    swiglu: CudaFunction,
    index_query: CudaFunction,
    index_pool: CudaFunction,
    index_score: CudaFunction,
    index_score_tiled: CudaFunction,
    index_pick: CudaFunction,
    index_shortlist: CudaFunction,
    index_pick_listed: CudaFunction,
    dense: HashMap<(u32, usize), CudaFunction>,
    rows: HashMap<(u32, usize), CudaFunction>,
    gate_up: HashMap<(u32, usize), CudaFunction>,
    down: HashMap<(u32, usize), CudaFunction>,
    float: HashMap<(&'static str, usize), CudaFunction>,
    float_row: HashMap<&'static str, CudaFunction>,
    mma_dense: HashMap<u32, CudaFunction>,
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

/// Waves a block of the dense product, as `gq_waves` in `gq.h` picks them.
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
        for &ty in dense.iter().chain(experts) {
            if ty.quantized().is_none() && ty.float().is_none() {
                return Err(GqError::Format(format!(
                    "the ggml-format products do not read {}",
                    ty.name()
                )));
            }
        }
        let src = source(dense, experts);
        let image = Cuda::compile(ctx, &src, "ggml-format products")
            .map_err(|why| GqError::Driver(DriverError::Kernels(why)))?;
        let module = Cuda::load(ctx, &image)?;
        let k = |name: &str| Cuda::kernel(&module, name);
        let mut out = Self {
            quantize: k("gq_quantize_q8_1")?,
            route: k("gq_moe_route")?,
            route_256: k("gq_moe_route_256")?,
            sort: k("gq_moe_sort")?,
            combine: k("gq_moe_combine")?,
            qk_prep: k("gq_qk_prep")?,
            attn_part_256: k("gq_attn_part_256")?,
            attn_part_256_q8: k("gq_attn_part_256_q8")?,
            attn_merge: k("gq_attn_merge")?,
            gdn_conv: k("gq_gdn_conv")?,
            gdn_gates: k("gq_gdn_gates")?,
            gdn_norm_gate: k("gq_gdn_norm_gate")?,
            swiglu: k("gq_swiglu")?,
            index_query: k("gq_index_query")?,
            index_pool: k("gq_index_pool")?,
            index_score: k("gq_index_score")?,
            index_score_tiled: k("gq_index_score_tiled")?,
            index_pick: k("gq_index_pick")?,
            index_shortlist: k("gq_index_shortlist")?,
            index_pick_listed: k("gq_index_pick_listed")?,
            dense: HashMap::new(),
            rows: HashMap::new(),
            gate_up: HashMap::new(),
            down: HashMap::new(),
            float: HashMap::new(),
            float_row: HashMap::new(),
            mma_dense: HashMap::new(),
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
                    out.dense
                        .insert((code, nc), k(&format!("gq_mv_{code}_{nc}"))?);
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
                }
            }
        }
        for &ty in experts {
            if let Some(code) = ty.quantized() {
                for nc in WIDTHS {
                    out.gate_up
                        .insert((code, nc), k(&format!("gq_moe_gate_up_{code}_{nc}"))?);
                    out.down
                        .insert((code, nc), k(&format!("gq_moe_down_{code}_{nc}"))?);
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

    /// q8_1 blocks a column of `k` values takes.
    pub fn q8_blocks(k: usize) -> usize {
        k / Q8_1_BLOCK
    }

    /// Quantize `ncols` columns of `k` fp32 values, a column every `ldx`
    /// values from `x`, into q8_1 at `y`, a column every `k / 32` blocks.
    ///
    /// # Safety
    /// `x` covers `(ncols - 1) * ldx + k` floats and `y` `ncols * k / 32`
    /// blocks of [`Q8_1_BYTES`].
    pub unsafe fn quantize(
        &self,
        stream: &Arc<CudaStream>,
        x: DeviceAddress,
        ldx: usize,
        k: usize,
        ncols: usize,
        y: DeviceAddress,
    ) -> Result<(), GqError> {
        if !k.is_multiple_of(Q8_1_BLOCK) {
            return Err(GqError::Shape(format!(
                "quantize: {k} values is not a whole number of q8_1 blocks"
            )));
        }
        if ncols == 0 {
            return Ok(());
        }
        let blocks = ncols * k / Q8_1_BLOCK;
        let (k32, ldx64, nc) = (k as i32, ldx as i64, ncols as i32);
        let mut l = Cuda::launch(stream, &self.quantize);
        l.arg(&x).arg(&y).arg(&k32).arg(&ldx64).arg(&nc);
        // SAFETY: five arguments in the kernel's order; extents are the
        // caller's.
        unsafe { l.launch(grid(blocks.div_ceil(8), 1, 1, 256, 0)) }?;
        Ok(())
    }

    /// `dst[c][r] (+)= sum_k w[r][k] x[c][k]` for the `ncols` columns of a
    /// quantized `w`, with `y` the columns' q8_1 (from [`Self::quantize`],
    /// a column every `w.cols / 32` blocks). `dst` holds a column every
    /// `dst_stride` floats. `add` accumulates.
    ///
    /// # Safety
    /// `w` covers its rows, `y` `ncols` columns, `dst` `(ncols - 1) *
    /// dst_stride + w.rows` floats.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul_q8(
        &self,
        stream: &Arc<CudaStream>,
        w: &Matrix,
        y: DeviceAddress,
        ncols: usize,
        dst: DeviceAddress,
        dst_stride: usize,
        add: bool,
    ) -> Result<(), GqError> {
        let code = w
            .ty
            .quantized()
            .ok_or_else(|| GqError::Format(format!("{} is not a quantized format", w.ty.name())))?;
        let qk = w.ty.block_size();
        if !w.cols.is_multiple_of(qk) || !w.cols.is_multiple_of(Q8_1_BLOCK) {
            return Err(GqError::Shape(format!(
                "{} rows of {} values are not whole blocks",
                w.ty.name(),
                w.cols
            )));
        }
        if ncols == 0 || w.rows == 0 {
            return Ok(());
        }
        let nc = if ncols == 1 { 1 } else { 8 };
        // One column against rows too short for a block of waves: a group of
        // lanes a row, several rows a block.
        let waves = dense_waves(code, nc);
        let lanes = (w.cols / qk) * block_lanes(code);
        if nc == 1 && waves > 1 && lanes < 32 * waves {
            let g = if lanes <= 16 { 16 } else { 32 };
            if let Some(f) = self.rows.get(&(code, g)) {
                let (row_bytes, nrows, kblocks, add32) = (
                    w.row_bytes() as i64,
                    w.rows as i32,
                    (w.cols / qk) as i32,
                    i32::from(add),
                );
                let mut l = Cuda::launch(stream, f);
                l.arg(&w.at)
                    .arg(&row_bytes)
                    .arg(&y)
                    .arg(&dst)
                    .arg(&nrows)
                    .arg(&kblocks)
                    .arg(&add32);
                // SAFETY: seven arguments in the kernel's order; extents are
                // the caller's.
                unsafe { l.launch(grid(w.rows.div_ceil(256 / g), 1, 1, 256, 0)) }?;
                return Ok(());
            }
        }
        let f = self.dense.get(&(code, nc)).ok_or_else(|| {
            GqError::Format(format!(
                "the set was not built for dense {} weights",
                w.ty.name()
            ))
        })?;
        let (row_bytes, y_stride) = (w.row_bytes() as i64, (w.cols / Q8_1_BLOCK) as i64);
        let (ncols32, ds, nrows, kblocks, add32) = (
            ncols as i32,
            dst_stride as i64,
            w.rows as i32,
            (w.cols / qk) as i32,
            i32::from(add),
        );
        let mut l = Cuda::launch(stream, f);
        l.arg(&w.at)
            .arg(&row_bytes)
            .arg(&y)
            .arg(&y_stride)
            .arg(&ncols32)
            .arg(&dst)
            .arg(&ds)
            .arg(&nrows)
            .arg(&kblocks)
            .arg(&add32);
        let threads = 32 * dense_waves(code, nc);
        // SAFETY: ten arguments in the kernel's order; extents are the
        // caller's.
        unsafe { l.launch(grid(w.rows, ncols.div_ceil(nc), 1, threads, 0)) }?;
        Ok(())
    }

    /// As [`Self::matmul_q8`] for a float weight, with fp32 activations
    /// `x`, a column every `ldx` floats.
    ///
    /// # Safety
    /// As [`Self::matmul_q8`], `x` covering `(ncols - 1) * ldx + w.cols`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul_float(
        &self,
        stream: &Arc<CudaStream>,
        w: &Matrix,
        x: DeviceAddress,
        ldx: usize,
        ncols: usize,
        dst: DeviceAddress,
        dst_stride: usize,
        add: bool,
    ) -> Result<(), GqError> {
        let name =
            w.ty.float()
                .ok_or_else(|| GqError::Format(format!("{} is not a float format", w.ty.name())))?;
        if ncols == 0 || w.rows == 0 {
            return Ok(());
        }
        // One column: a block a row with sixteen-byte loads, when the rows
        // are whole sixteen-byte pieces and the column is aligned to them.
        let es = if name == "f32" { 4 } else { 2 };
        if ncols == 1
            && (w.cols * es).is_multiple_of(16)
            && w.at.raw().is_multiple_of(16)
            && x.raw().is_multiple_of(16)
        {
            let (k32, add32) = (w.cols as i32, i32::from(add));
            let mut l = Cuda::launch(stream, &self.float_row[name]);
            l.arg(&w.at).arg(&x).arg(&dst).arg(&k32).arg(&add32);
            // SAFETY: five arguments in the kernel's order; extents are the
            // caller's, the alignment checked above.
            unsafe { l.launch(grid(w.rows, 1, 1, 256, 0)) }?;
            return Ok(());
        }
        let nc = if ncols == 1 { 1 } else { 8 };
        let f = &self.float[&(name, nc)];
        let (ldx64, ncols32, ds, nrows, k32, add32) = (
            ldx as i64,
            ncols as i32,
            dst_stride as i64,
            w.rows as i32,
            w.cols as i32,
            i32::from(add),
        );
        let mut l = Cuda::launch(stream, f);
        l.arg(&w.at)
            .arg(&x)
            .arg(&ldx64)
            .arg(&ncols32)
            .arg(&dst)
            .arg(&ds)
            .arg(&nrows)
            .arg(&k32)
            .arg(&add32);
        // SAFETY: nine arguments in the kernel's order; extents are the
        // caller's.
        unsafe {
            l.launch(grid(
                w.rows.div_ceil(FLOAT_ROWS_PER_BLOCK),
                ncols.div_ceil(nc),
                1,
                32 * FLOAT_ROWS_PER_BLOCK,
                0,
            ))
        }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    /// Route `tokens` tokens: softmax over `experts` logits a token, the
    /// `k` most probable, renormalized. Writes `ids` and `weights`, `[tokens][k]`.
    ///
    /// # Safety
    /// `logits` covers `tokens * experts` floats; `ids` and `weights` hold
    /// `tokens * k`.
    pub unsafe fn route(
        &self,
        stream: &Arc<CudaStream>,
        logits: DeviceAddress,
        tokens: usize,
        experts: usize,
        k: usize,
        ids: DeviceAddress,
        weights: DeviceAddress,
    ) -> Result<(), GqError> {
        if experts > 1024 || k == 0 || k > experts {
            return Err(GqError::Shape(format!(
                "route: top-{k} of {experts} experts (at most 1,024)"
            )));
        }
        if tokens == 0 {
            return Ok(());
        }
        let (t, e, k32) = (tokens as i32, experts as i32, k as i32);
        let f = if experts <= 256 {
            &self.route_256
        } else {
            &self.route
        };
        let mut l = Cuda::launch(stream, f);
        l.arg(&logits)
            .arg(&t)
            .arg(&e)
            .arg(&k32)
            .arg(&ids)
            .arg(&weights);
        // SAFETY: six arguments in the kernel's order.
        unsafe { l.launch(grid(tokens.div_ceil(4), 1, 1, 128, 0)) }?;
        Ok(())
    }

    /// Chunks a sort of `pairs` pairs over `experts` experts can produce at
    /// `width`: what the chunk buffer is sized for.
    pub fn max_chunks(pairs: usize, experts: usize, width: usize) -> usize {
        pairs.div_ceil(width) + experts.min(pairs)
    }

    /// The width a pass of `tokens` tokens groups expert pairs by.
    pub fn moe_width(tokens: usize) -> usize {
        if tokens == 1 { 1 } else { 8 }
    }

    /// Group the `pairs` (token, slot) pairs of `ids` by expert into
    /// `sorted` (`pairs` ints), `chunks` (three ints a chunk, at most
    /// [`Self::max_chunks`]) and `nchunks` (one int).
    ///
    /// # Safety
    /// The buffers are as sized above; `ids` holds `pairs` ids each below
    /// `experts`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sort(
        &self,
        stream: &Arc<CudaStream>,
        ids: DeviceAddress,
        pairs: usize,
        experts: usize,
        width: usize,
        sorted: DeviceAddress,
        chunks: DeviceAddress,
        nchunks: DeviceAddress,
    ) -> Result<(), GqError> {
        let shared = (pairs + 3 * experts) * 4;
        if shared > 64 * 1024 {
            return Err(GqError::Shape(format!(
                "sort: {pairs} pairs over {experts} experts need {shared} bytes of shared memory"
            )));
        }
        let (p, e, w) = (pairs as i32, experts as i32, width as i32);
        let mut l = Cuda::launch(stream, &self.sort);
        l.arg(&ids)
            .arg(&p)
            .arg(&e)
            .arg(&w)
            .arg(&sorted)
            .arg(&chunks)
            .arg(&nchunks);
        // SAFETY: seven arguments in the kernel's order.
        unsafe { l.launch(grid(1, 1, 1, 256, shared)) }?;
        Ok(())
    }

    /// One expert product over the sorted pairs: with `gate` given,
    /// `dst[pair] = silu(gate_e y) * (up_e y)` reading each pair's token's
    /// activations (`per_token` pairs a token); without, `dst[pair] =
    /// up_e y[pair]`, each pair its own activations. `up` is the stack
    /// (`experts` matrices of `rows x cols`, one after another) and `y` the
    /// q8_1 activations, a row every `cols / 32` blocks. `max_chunks` is
    /// the grid's bound (from [`Self::max_chunks`]); the launch reads the
    /// live count from `nchunks`.
    ///
    /// # Safety
    /// Each stack covers `experts` matrices; `y` every row a pair reads;
    /// `dst` `pairs * rows` floats; the sort buffers as [`Self::sort`] left
    /// them.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts(
        &self,
        stream: &Arc<CudaStream>,
        gate: Option<&Matrix>,
        up: &Matrix,
        y: DeviceAddress,
        per_token: usize,
        width: usize,
        sorted: DeviceAddress,
        chunks: DeviceAddress,
        nchunks: DeviceAddress,
        max_chunks: usize,
        dst: DeviceAddress,
    ) -> Result<(), GqError> {
        let code = up.ty.quantized().ok_or_else(|| {
            GqError::Format(format!("{} is not a quantized format", up.ty.name()))
        })?;
        if let Some(g) = gate
            && (g.ty != up.ty || g.rows != up.rows || g.cols != up.cols)
        {
            return Err(GqError::Shape(
                "experts: the gate and up stacks differ in format or shape".into(),
            ));
        }
        let table = if gate.is_some() {
            &self.gate_up
        } else {
            &self.down
        };
        let f = table.get(&(code, width)).ok_or_else(|| {
            GqError::Format(format!(
                "the set was not built for {} expert stacks at width {width}",
                up.ty.name()
            ))
        })?;
        let qk = up.ty.block_size();
        let row_bytes = up.row_bytes();
        let expert_bytes = (row_bytes * up.rows) as i64;
        let (rb, ys, pt, nrows, kblocks) = (
            row_bytes as i64,
            (up.cols / Q8_1_BLOCK) as i64,
            per_token as i32,
            up.rows as i32,
            (up.cols / qk) as i32,
        );
        // The kernel's first stack is the one under `silu`.
        let (first, second) = match gate {
            Some(g) => (g.at, up.at),
            None => (up.at, up.at),
        };
        let mut l = Cuda::launch(stream, f);
        l.arg(&first)
            .arg(&second)
            .arg(&expert_bytes)
            .arg(&rb)
            .arg(&y)
            .arg(&ys)
            .arg(&pt)
            .arg(&chunks)
            .arg(&nchunks)
            .arg(&sorted)
            .arg(&dst)
            .arg(&nrows)
            .arg(&kblocks);
        // SAFETY: thirteen arguments in the kernel's order.
        unsafe { l.launch(grid(up.rows, max_chunks, 1, 32, 0)) }?;
        Ok(())
    }

    /// Whether `w` has a wave-matrix product in this set.
    pub fn has_mma(&self, w: &Matrix) -> bool {
        w.ty.quantized()
            .is_some_and(|code| self.mma_dense.contains_key(&code))
    }

    /// Whether expert stacks of `w`'s format have wave-matrix products in
    /// this set.
    pub fn has_mma_experts(&self, w: &Matrix) -> bool {
        w.ty.quantized()
            .is_some_and(|code| self.mma_down.contains_key(&code))
    }

    /// `dst[c][r] (+)= sum_k x[c][k] w[r][k]` on the wave matrix multiply:
    /// `ncols` columns of fp32 activations, one every `ldx` floats, rounded
    /// to binary16 with each weight; `dst` a column every `dst_stride`.
    /// For passes of more than a few columns ([`Self::matmul_q8`] for the
    /// rest).
    ///
    /// # Safety
    /// `x` covers `ncols` columns of `w.cols`, `dst` `ncols` columns of
    /// `w.rows`; `w.at` is a whole matrix of `w.ty`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul_mma(
        &self,
        stream: &Arc<CudaStream>,
        w: &Matrix,
        x: DeviceAddress,
        ldx: usize,
        ncols: usize,
        dst: DeviceAddress,
        dst_stride: usize,
        add: bool,
    ) -> Result<(), GqError> {
        let code = w.ty.quantized().unwrap_or(u32::MAX);
        let f = self.mma_dense.get(&code).ok_or_else(|| {
            GqError::Format(format!(
                "the set has no wave-matrix product for {} weights",
                w.ty.name()
            ))
        })?;
        if !w.cols.is_multiple_of(w.ty.block_size()) || !w.cols.is_multiple_of(16) {
            return Err(GqError::Shape(format!(
                "{} rows of {} values are not whole blocks",
                w.ty.name(),
                w.cols
            )));
        }
        if ncols == 0 || w.rows == 0 {
            return Ok(());
        }
        let (rb, ldx, ldd, m, n, k, add) = (
            w.row_bytes() as i64,
            ldx as i64,
            dst_stride as i64,
            ncols as i32,
            w.rows as i32,
            w.cols as i32,
            i32::from(add),
        );
        let mut l = Cuda::launch(stream, f);
        l.arg(&w.at)
            .arg(&rb)
            .arg(&x)
            .arg(&ldx)
            .arg(&dst)
            .arg(&ldd)
            .arg(&m)
            .arg(&n)
            .arg(&k)
            .arg(&add);
        // SAFETY: ten arguments in the kernel's order; four waves a block.
        unsafe {
            l.launch(grid(
                w.rows.div_ceil(MMA_ROWS),
                ncols.div_ceil(MMA_TOKENS),
                1,
                128,
                0,
            ))
        }?;
        Ok(())
    }

    /// [`Self::experts`] on the wave matrix multiply, over chunks sorted at
    /// width [`MMA_CHUNK`]: pair `p`'s activations are fp32 row
    /// `p / per_token` of `x`, one every `ldx` floats.
    ///
    /// # Safety
    /// As [`Self::experts`], with `x` fp32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts_mma(
        &self,
        stream: &Arc<CudaStream>,
        gate: Option<&Matrix>,
        up: &Matrix,
        x: DeviceAddress,
        ldx: usize,
        per_token: usize,
        sorted: DeviceAddress,
        chunks: DeviceAddress,
        nchunks: DeviceAddress,
        max_chunks: usize,
        dst: DeviceAddress,
    ) -> Result<(), GqError> {
        let code = up.ty.quantized().unwrap_or(u32::MAX);
        if let Some(g) = gate
            && (g.ty != up.ty || g.rows != up.rows || g.cols != up.cols)
        {
            return Err(GqError::Shape(
                "experts: the gate and up stacks differ in format or shape".into(),
            ));
        }
        let table = if gate.is_some() {
            &self.mma_gate_up
        } else {
            &self.mma_down
        };
        let f = table.get(&code).ok_or_else(|| {
            GqError::Format(format!(
                "the set has no wave-matrix product for {} expert stacks",
                up.ty.name()
            ))
        })?;
        let row_bytes = up.row_bytes();
        let expert_bytes = (row_bytes * up.rows) as i64;
        let (rb, ldx, pt, n, k) = (
            row_bytes as i64,
            ldx as i64,
            per_token as i32,
            up.rows as i32,
            up.cols as i32,
        );
        let (first, second) = match gate {
            Some(g) => (g.at, up.at),
            None => (up.at, up.at),
        };
        let mut l = Cuda::launch(stream, f);
        l.arg(&first)
            .arg(&second)
            .arg(&expert_bytes)
            .arg(&rb)
            .arg(&x)
            .arg(&ldx)
            .arg(&pt)
            .arg(&chunks)
            .arg(&nchunks)
            .arg(&sorted)
            .arg(&dst)
            .arg(&n)
            .arg(&k);
        // SAFETY: thirteen arguments in the kernel's order.
        unsafe { l.launch(grid(up.rows.div_ceil(MMA_ROWS), max_chunks, 1, 128, 0)) }?;
        Ok(())
    }

    /// `out[t] = sum_s weights[t][s] expert[t * k + s] + sigmoid(gate[t])
    /// shared[t]`, `n` wide; `shared` and `gate` may be absent.
    ///
    /// # Safety
    /// `expert` covers `tokens * k * n`, `weights` `tokens * k`, `shared`
    /// and `out` `tokens * n`, `gate` `tokens`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn combine(
        &self,
        stream: &Arc<CudaStream>,
        expert: DeviceAddress,
        weights: DeviceAddress,
        shared: Option<DeviceAddress>,
        gate: Option<DeviceAddress>,
        out: DeviceAddress,
        tokens: usize,
        n: usize,
        k: usize,
    ) -> Result<(), GqError> {
        let null = DeviceAddress::from_raw(0);
        let (shared, gate) = (shared.unwrap_or(null), gate.unwrap_or(null));
        let (t, n32, k32) = (tokens as i32, n as i32, k as i32);
        let mut l = Cuda::launch(stream, &self.combine);
        l.arg(&expert)
            .arg(&weights)
            .arg(&shared)
            .arg(&gate)
            .arg(&out)
            .arg(&t)
            .arg(&n32)
            .arg(&k32);
        // SAFETY: eight arguments in the kernel's order.
        unsafe { l.launch(grid((tokens * n).div_ceil(256), 1, 1, 256, 0)) }?;
        Ok(())
    }

    /// Normalize and rotate `tokens` positions' query and key heads, and
    /// write keys and values to the cache at `slot0`, binary16 or with `q8`
    /// q8_0 ([`q8_cache_row_bytes`] a position). See `gq_qk_prep`.
    ///
    /// # Safety
    /// `qfull` covers `tokens * q_heads * 2 * head_dim`, `kraw` and `vraw`
    /// `tokens * kv_heads * head_dim`, the norms `head_dim`, `q` `tokens *
    /// q_heads * head_dim` and the caches `slot0 + tokens` rows.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qk_prep(
        &self,
        stream: &Arc<CudaStream>,
        qfull: DeviceAddress,
        kraw: DeviceAddress,
        vraw: DeviceAddress,
        q_norm: DeviceAddress,
        k_norm: DeviceAddress,
        q: DeviceAddress,
        k_cache: DeviceAddress,
        v_cache: DeviceAddress,
        tokens: usize,
        (q_heads, kv_heads, head_dim): (usize, usize, usize),
        rope_dim: usize,
        theta: f32,
        eps: f32,
        pos0: usize,
        slot0: usize,
        q8: bool,
    ) -> Result<(), GqError> {
        if head_dim > 1024 || head_dim % 32 != 0 || rope_dim > head_dim || rope_dim % 2 != 0 {
            return Err(GqError::Shape(format!(
                "qk_prep: head_dim {head_dim}, rope_dim {rope_dim}"
            )));
        }
        if tokens == 0 {
            return Ok(());
        }
        let (qh, kvh, d, rd, p0, s0, q8) = (
            q_heads as i32,
            kv_heads as i32,
            head_dim as i32,
            rope_dim as i32,
            pos0 as i32,
            slot0 as i32,
            i32::from(q8),
        );
        let mut l = Cuda::launch(stream, &self.qk_prep);
        l.arg(&qfull)
            .arg(&kraw)
            .arg(&vraw)
            .arg(&q_norm)
            .arg(&k_norm)
            .arg(&q)
            .arg(&k_cache)
            .arg(&v_cache)
            .arg(&qh)
            .arg(&kvh)
            .arg(&d)
            .arg(&rd)
            .arg(&theta)
            .arg(&eps)
            .arg(&p0)
            .arg(&s0)
            .arg(&q8);
        // SAFETY: seventeen arguments in the kernel's order.
        unsafe { l.launch(grid(tokens, q_heads + kv_heads, 1, head_dim, 0)) }?;
        Ok(())
    }

    /// Splits [`Self::attention`] divides a query's rows into, given the
    /// most rows any query of the pass reads.
    pub fn attention_splits(tokens: usize, max_rows: usize) -> usize {
        // Enough blocks to fill the card's 64 compute units a few times
        // over, never a split under 64 rows.
        let want = (256 / tokens.max(1)).max(1);
        want.min(max_rows.div_ceil(64)).clamp(1, 64)
    }

    /// Gated attention of `tokens` query positions at `pos0..` over the
    /// cache, head_dim 256: dense (every row up to the query's own) or,
    /// with `blocks`, sparse over `keep` chosen blocks of `block` rows and
    /// the open block. `out = attention * sigmoid(gate)`, `[tokens][q_heads][256]`.
    /// `part_o` and `part_ml` are scratch of `tokens * q_heads * splits * 256`
    /// and `tokens * q_heads * splits * 2` floats.
    ///
    /// The caches are binary16, or with `q8` q8_0 as [`Self::qk_prep`]
    /// writes them.
    ///
    /// # Safety
    /// The caches hold every row a query reads; `blocks` `tokens * keep`
    /// block ids; the rest as sized above.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attention(
        &self,
        stream: &Arc<CudaStream>,
        q: DeviceAddress,
        qfull: DeviceAddress,
        k_cache: DeviceAddress,
        v_cache: DeviceAddress,
        sparse: Option<(DeviceAddress, usize, usize)>,
        part_o: DeviceAddress,
        part_ml: DeviceAddress,
        out: DeviceAddress,
        tokens: usize,
        (q_heads, kv_heads, head_dim): (usize, usize, usize),
        pos0: usize,
        splits: usize,
        q8: bool,
    ) -> Result<(), GqError> {
        if head_dim != 256 || q_heads % kv_heads != 0 || q_heads / kv_heads > 32 {
            return Err(GqError::Shape(format!(
                "attention: {q_heads} query heads over {kv_heads} of {head_dim}"
            )));
        }
        if tokens == 0 {
            return Ok(());
        }
        let group = q_heads / kv_heads;
        let (blocks, keep, block, is_sparse) = match sparse {
            Some((b, keep, block)) => (b, keep as i32, block as i32, 1i32),
            None => (DeviceAddress::from_raw(0), 0, 1, 0),
        };
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let (qh, kvh, p0, sp) = (q_heads as i32, kv_heads as i32, pos0 as i32, splits as i32);
        let part = if q8 {
            &self.attn_part_256_q8
        } else {
            &self.attn_part_256
        };
        let mut l = Cuda::launch(stream, part);
        l.arg(&q)
            .arg(&k_cache)
            .arg(&v_cache)
            .arg(&blocks)
            .arg(&is_sparse)
            .arg(&keep)
            .arg(&block)
            .arg(&part_o)
            .arg(&part_ml)
            .arg(&qh)
            .arg(&kvh)
            .arg(&p0)
            .arg(&sp)
            .arg(&scale);
        // SAFETY: fourteen arguments in the kernel's order.
        unsafe { l.launch(grid(tokens, kv_heads, splits, 32 * group, 0)) }?;
        drop(l);
        let d = head_dim as i32;
        let mut l = Cuda::launch(stream, &self.attn_merge);
        l.arg(&part_o)
            .arg(&part_ml)
            .arg(&qfull)
            .arg(&out)
            .arg(&qh)
            .arg(&d)
            .arg(&sp);
        // SAFETY: seven arguments in the kernel's order.
        unsafe { l.launch(grid(tokens, q_heads, 1, head_dim, 0)) }?;
        Ok(())
    }

    /// The Gated DeltaNet's causal convolution and SiLU over a pass of `t`
    /// positions of `qkvz` (`[t][stride]`, the `q`, `k` and `v` channels
    /// first), split into `q`, `k` (`[t][key_dim]`) and `v`
    /// (`[t][value_dim]`). `weight` is `[channels][kernel]`; `state`,
    /// `[channels][kernel - 1]`, is the sequence's carried inputs and is
    /// advanced.
    ///
    /// # Safety
    /// Every buffer covers the extent named.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_conv(
        &self,
        stream: &Arc<CudaStream>,
        qkvz: DeviceAddress,
        stride: usize,
        (key_dim, value_dim): (usize, usize),
        weight: DeviceAddress,
        state: DeviceAddress,
        (q, k, v): (DeviceAddress, DeviceAddress, DeviceAddress),
        t: usize,
        kernel: usize,
    ) -> Result<(), GqError> {
        if !(1..=8).contains(&kernel) {
            return Err(GqError::Shape(format!(
                "gdn_conv: a kernel of {kernel} taps"
            )));
        }
        if t == 0 {
            return Ok(());
        }
        let channels = 2 * key_dim + value_dim;
        let (st, kd, vd, t32, k32) = (
            stride as i64,
            key_dim as i32,
            value_dim as i32,
            t as i32,
            kernel as i32,
        );
        let mut l = Cuda::launch(stream, &self.gdn_conv);
        l.arg(&qkvz)
            .arg(&st)
            .arg(&kd)
            .arg(&vd)
            .arg(&weight)
            .arg(&state)
            .arg(&q)
            .arg(&k)
            .arg(&v)
            .arg(&t32)
            .arg(&k32);
        // SAFETY: eleven arguments in the kernel's order.
        unsafe { l.launch(grid(channels.div_ceil(64), 1, 1, 64, 0)) }?;
        Ok(())
    }

    /// `beta` and `log_decay`, `[t][value_heads]` each, from `ba`
    /// (`[t][2 * value_heads]`, beta logits then alpha), `dt` and `a`.
    ///
    /// # Safety
    /// Every buffer covers the extent named.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_gates(
        &self,
        stream: &Arc<CudaStream>,
        ba: DeviceAddress,
        dt: DeviceAddress,
        a: DeviceAddress,
        beta: DeviceAddress,
        log_decay: DeviceAddress,
        t: usize,
        value_heads: usize,
    ) -> Result<(), GqError> {
        if t == 0 {
            return Ok(());
        }
        let (t32, vh) = (t as i32, value_heads as i32);
        let mut l = Cuda::launch(stream, &self.gdn_gates);
        l.arg(&ba)
            .arg(&dt)
            .arg(&a)
            .arg(&beta)
            .arg(&log_decay)
            .arg(&t32)
            .arg(&vh);
        // SAFETY: seven arguments in the kernel's order.
        unsafe { l.launch(grid((t * value_heads).div_ceil(256), 1, 1, 256, 0)) }?;
        Ok(())
    }

    /// `gated = rms(out) * norm * sigmoid(z)` per (position, value head),
    /// `z` at column `z_offset` of `qkvz`'s rows of `stride`.
    ///
    /// # Safety
    /// `out` and `gated` cover `t * value_heads * head_dim`, `qkvz` `t` rows.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_norm_gate(
        &self,
        stream: &Arc<CudaStream>,
        out: DeviceAddress,
        qkvz: DeviceAddress,
        stride: usize,
        z_offset: usize,
        norm: DeviceAddress,
        gated: DeviceAddress,
        t: usize,
        (value_heads, head_dim): (usize, usize),
        eps: f32,
    ) -> Result<(), GqError> {
        if head_dim > 1024 || !head_dim.is_multiple_of(32) {
            return Err(GqError::Shape(format!(
                "gdn_norm_gate: head_dim {head_dim}"
            )));
        }
        if t == 0 {
            return Ok(());
        }
        let (st, zo, vh, d) = (
            stride as i64,
            z_offset as i32,
            value_heads as i32,
            head_dim as i32,
        );
        let mut l = Cuda::launch(stream, &self.gdn_norm_gate);
        l.arg(&out)
            .arg(&qkvz)
            .arg(&st)
            .arg(&zo)
            .arg(&norm)
            .arg(&gated)
            .arg(&vh)
            .arg(&d)
            .arg(&eps);
        // SAFETY: nine arguments in the kernel's order.
        unsafe { l.launch(grid(t, value_heads, 1, head_dim, 0)) }?;
        Ok(())
    }

    /// `out = silu(gate) * up` over `n` values.
    ///
    /// # Safety
    /// Each buffer covers `n` floats.
    pub unsafe fn swiglu(
        &self,
        stream: &Arc<CudaStream>,
        gate: DeviceAddress,
        up: DeviceAddress,
        out: DeviceAddress,
        n: usize,
    ) -> Result<(), GqError> {
        if n == 0 {
            return Ok(());
        }
        let n64 = n as i64;
        let mut l = Cuda::launch(stream, &self.swiglu);
        l.arg(&gate).arg(&up).arg(&out).arg(&n64);
        // SAFETY: four arguments in the kernel's order.
        unsafe { l.launch(grid(n.div_ceil(256), 1, 1, 256, 0)) }?;
        Ok(())
    }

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
