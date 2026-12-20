//! Launchers for the `muse-glimmer` kernels (Muse Glimmer 1.5).
//!
//! The model's contractions at prefill width run on [`super::hgemm`], or on
//! the vendor library over the binary16 a Q4_K or IQ4_XS matrix becomes
//! here ([`MuseKernels::half`]); what is here besides is everything between
//! them, the decode-width products over either format ([`MuseWeight`]),
//! and attention. The CPU references are `llmcuda_kernels::muse`,
//! `llmcuda_kernels::norm` and `llmcuda_kernels::quant`; each method names
//! what it computes. Shapes are row-major `[rows][width]` unless said
//! otherwise.
//!
//! Key and value caches are binary16 `[slot][kv_heads][128]`, position `p`
//! in slot `p & mask`: a ring for a sliding layer, `mask` -1 for a linear
//! cache. They are reached through a table of device addresses,
//! `[layer][max_segments][2]` (key, value), so one launch serves rows of
//! several sequences.
//!
//! CUDA only: nothing here goes through `crate::dev`'s other backends.

use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};
use std::sync::Arc;

use super::inkling::{InklingError, cfg, need};

/// Threads of a row kernel. Mirrors `MUSE_THREADS`.
const ROW_THREADS: u32 = 1024;
/// Widest row a row kernel holds in registers. Mirrors `MUSE_THREADS *
/// MUSE_PER_THREAD`.
pub const MAX_ROW: usize = 1024 * 8;
/// The head dimension every attention kernel here is built for.
pub const HEAD_DIM: usize = 128;
/// Query heads a KV head serves in the decode attention: one MMA tile.
pub const DECODE_GROUP: usize = 16;
/// Most rows one decode GEMV launch contracts.
pub const GEMV_MAX_ROWS: usize = 8;
/// Output rows a warp of the GEMV takes, by rows of activations: what
/// `gemv.cuh` instantiates.
const GEMV_TILES: [usize; GEMV_MAX_ROWS] = [4, 8, 8, 8, 8, 8, 8, 8];
/// Every count of output rows the GEMV takes is a multiple of this.
pub const GEMV_ROWS: usize = 8;
/// Warps a block of the GEMV. Mirrors `MUSE_IWARPS`.
const GEMV_WARPS: usize = 4;

/// Values a part of [`MuseKernels::top_k`] takes. Mirrors `MUSE_TOPK_PART`.
const TOP_K_PART: usize = 2048;
/// Most candidates [`MuseKernels::top_k`] picks a row.
pub const MAX_TOP_K: usize = 64;

/// Floats (and as many indices) of the scratch [`MuseKernels::top_k`]
/// takes for `rows` rows of `n` values and `k` candidates.
pub const fn top_k_scratch(rows: usize, n: usize, k: usize) -> usize {
    rows * n.div_ceil(TOP_K_PART) * k
}

/// Most rows of activations [`MuseKernels::mma`] takes.
pub const MMA_MAX_ROWS: usize = 16;
/// Warps a block of the tensor-core product, eight output rows each: its
/// two forms (`mma.cuh`).
const MMA_WARPS: [usize; 2] = [4, 8];
/// Past this many rows, a matrix of at least [`MMA_WIDE_OUTPUTS`] outputs
/// takes the wide block.
const MMA_WIDE_ROWS: usize = 4;
/// Outputs from which a matrix fills the card in wide blocks.
const MMA_WIDE_OUTPUTS: usize = 8192;
/// Bytes of shared memory the product stages a row of activations in.
/// Mirrors `muse_mma_stage_bytes`.
const MMA_STAGE_ROW: usize = 3 * 288 + 64;

/// Activations as [`MuseKernels::gemv`] reads them: 22-bit integers in
/// three byte planes, and each block of 32's scale and scaled sum.
pub struct Act22 {
    hi: CudaSlice<u8>,
    mid: CudaSlice<u8>,
    lo: CudaSlice<u8>,
    d: CudaSlice<f32>,
    sum: CudaSlice<f32>,
    elements: usize,
}

impl Act22 {
    /// Room for `elements` activations, a multiple of 32.
    pub fn new(stream: &Arc<CudaStream>, elements: usize) -> Result<Self, InklingError> {
        let blocks = elements.div_ceil(32);
        let n = blocks * 32;
        Ok(Self {
            hi: Cuda::alloc_zeros::<u8>(stream, n.max(1))?,
            mid: Cuda::alloc_zeros::<u8>(stream, n.max(1))?,
            lo: Cuda::alloc_zeros::<u8>(stream, n.max(1))?,
            d: Cuda::alloc_zeros::<f32>(stream, blocks.max(1))?,
            sum: Cuda::alloc_zeros::<f32>(stream, blocks.max(1))?,
            elements: n,
        })
    }

    /// The first `elements` activations, from the device: what a test
    /// compares with `llmcuda_kernels::muse::quantize22`.
    pub fn download(
        &self,
        stream: &Arc<CudaStream>,
        elements: usize,
    ) -> Result<Act22Host, InklingError> {
        need("planes", self.elements, elements)?;
        let blocks = elements.div_ceil(32);
        let mut hi = vec![0u8; elements];
        let mut mid = vec![0u8; elements];
        let mut lo = vec![0u8; elements];
        let mut d = vec![0.0f32; blocks];
        let mut sum = vec![0.0f32; blocks];
        Cuda::copy_to_host(stream, &self.hi, 0, &mut hi)?;
        Cuda::copy_to_host(stream, &self.mid, 0, &mut mid)?;
        Cuda::copy_to_host(stream, &self.lo, 0, &mut lo)?;
        Cuda::copy_to_host(stream, &self.d, 0, &mut d)?;
        Cuda::copy_to_host(stream, &self.sum, 0, &mut sum)?;
        Ok(Act22Host {
            hi: hi.into_iter().map(|b| b as i8).collect(),
            mid,
            lo,
            d,
            sum,
        })
    }
}

/// [`Act22`] on the host, as [`Act22::download`] returns it.
#[derive(Debug, Clone, PartialEq)]
pub struct Act22Host {
    pub hi: Vec<i8>,
    pub mid: Vec<u8>,
    pub lo: Vec<u8>,
    pub d: Vec<f32>,
    pub sum: Vec<f32>,
}
/// Query rows a prefill attention block covers. Mirrors `MP_QT`.
const PREFILL_ROWS: usize = 16;
/// Query heads a prefill attention block covers. Mirrors `MP_HPB`.
const PREFILL_HEADS: usize = 8;
/// Most runs a prefill attention block's keys are cut into.
pub const PREFILL_MAX_RUNS: usize = 4;
/// Floats one run leaves a row and head. Mirrors `MA_D + 2`.
const PREFILL_PART_FLOATS: usize = HEAD_DIM + 2;

/// Floats of prefill attention workspace for pieces of up to `rows` rows:
/// [`PREFILL_MAX_RUNS`] runs' parts.
pub const fn prefill_workspace(rows: usize, q_heads: usize) -> usize {
    PREFILL_MAX_RUNS * rows * q_heads * PREFILL_PART_FLOATS
}

/// Splits a decode attention block runs. Mirrors `MD_WARPS`.
const DECODE_WARPS: usize = 4;
/// Most splits a row's keys are cut into. Mirrors `MD_MAX_SPLITS`.
pub const DECODE_MAX_SPLITS: usize = 1024;
/// Floats one split leaves for its sixteen heads. Mirrors
/// `MD_SPLIT_FLOATS`.
const DECODE_SPLIT_FLOATS: usize = 16 * (HEAD_DIM + 2);

const SRC: &str = concat!(
    "\n",
    include_str!("ops.cuh"),
    include_str!("attn.cuh"),
    include_str!("../iq4.cuh"),
    include_str!("gemv.cuh"),
    include_str!("half.cuh"),
    include_str!("mma.cuh")
);

/// Keys one split of the decode attention takes at `visible` keys: a
/// function of the row's own depth only. Mirrors `muse_decode_chunk`.
pub const fn decode_chunk(visible: usize) -> usize {
    let c = visible.div_ceil(DECODE_MAX_SPLITS).next_multiple_of(64);
    if c < 64 { 64 } else { c }
}

/// Splits the decode attention cuts `visible` keys into.
pub const fn decode_splits(visible: usize) -> usize {
    visible.div_ceil(decode_chunk(visible))
}

/// Floats of decode attention workspace for `rows` rows of at most
/// `max_splits` splits: a part of four splits, merged on the way out.
pub const fn decode_workspace(rows: usize, kv_heads: usize, max_splits: usize) -> usize {
    rows * kv_heads * max_splits.div_ceil(DECODE_WARPS) * DECODE_SPLIT_FLOATS
}

/// Where the fused attention projection's output keeps each part: a row of
/// `stride` floats with queries at `q`, keys at `k`, values at `v`.
#[derive(Debug, Clone, Copy)]
pub struct QkvLayout {
    /// Floats a row.
    pub stride: usize,
    /// First query float.
    pub q: usize,
    /// First key float.
    pub k: usize,
    /// First value float.
    pub v: usize,
}

/// A head-norm, rotation and cache-append launch's geometry.
#[derive(Debug, Clone, Copy)]
pub struct QkShape {
    /// Query heads.
    pub q_heads: usize,
    /// KV heads.
    pub kv_heads: usize,
    /// Rotate (a sliding layer) or not.
    pub rope: bool,
    /// Rotary base.
    pub base: f32,
    /// Head-norm epsilon.
    pub eps: f32,
    /// Slot mask of the layer's caches: ring rows - 1, or -1.
    pub mask: i32,
}

/// Attention geometry shared by the prefill and decode launches.
#[derive(Debug, Clone, Copy)]
pub struct AttnShape {
    /// Query heads.
    pub q_heads: usize,
    /// KV heads.
    pub kv_heads: usize,
    /// Sliding window in keys, 0 for none.
    pub window: usize,
    /// Slot mask of the caches: ring rows - 1, or -1.
    pub mask: i32,
    /// Score scale.
    pub scale: f32,
}

impl AttnShape {
    fn check(&self) -> Result<(), InklingError> {
        if self.kv_heads == 0
            || !self.q_heads.is_multiple_of(self.kv_heads)
            || !self.q_heads.is_multiple_of(PREFILL_HEADS)
            || !(self.q_heads / self.kv_heads).is_multiple_of(PREFILL_HEADS)
        {
            return Err(InklingError::Shape(
                "query heads in whole groups of eight a KV head",
            ));
        }
        Ok(())
    }
}

/// The output gate the attention epilogue applies: `sigmoid` of the fused
/// projection's gate part, `[rows][stride]` floats from `offset`.
pub struct Gate<'a> {
    /// The projection output.
    pub buf: &'a CudaSlice<f32>,
    /// Floats a row.
    pub stride: usize,
    /// First gate float of a row.
    pub offset: usize,
}

/// A matrix the decode and verify products and [`MuseKernels::half`] take,
/// by format. A bare byte slice is a Q4_K matrix.
#[derive(Debug, Clone, Copy)]
pub enum MuseWeight<'a> {
    /// Q4_K `[rows][k]`, the file's layout (144 bytes per 256 weights).
    Q4K(&'a CudaSlice<u8>),
    /// IQ4_XS `[rows][k]` (136 bytes per 256 weights) with each
    /// sub-block's indices in sequence order
    /// ([`super::hgemm::iq4xs_sequential`]).
    Iq4Xs(&'a CudaSlice<u8>),
}

impl<'a> From<&'a CudaSlice<u8>> for MuseWeight<'a> {
    fn from(bytes: &'a CudaSlice<u8>) -> Self {
        Self::Q4K(bytes)
    }
}

impl<'a> MuseWeight<'a> {
    fn parts(self) -> (&'a CudaSlice<u8>, usize, usize) {
        match self {
            Self::Q4K(b) => (b, 0, 144),
            Self::Iq4Xs(b) => (b, 1, super::hgemm::IQ4_XS_BYTES),
        }
    }
}

/// The `muse-glimmer` kernel set.
pub struct MuseKernels {
    embed: CudaFunction,
    norm: CudaFunction,
    post: CudaFunction,
    qk: CudaFunction,
    swiglu: CudaFunction,
    cap: CudaFunction,
    argmax: CudaFunction,
    top_k: [CudaFunction; 2],
    quant22: CudaFunction,
    /// By format (Q4_K, IQ4_XS), then by rows of activations.
    gemv: [[(CudaFunction, usize); GEMV_MAX_ROWS]; 2],
    /// The tensor-core product: by format (Q4_K, IQ4_XS), by block (four
    /// warps, eight), then by tiles of eight rows (`[mt - 1]`, up to `8 mt`
    /// rows of activations).
    mma: [[[CudaFunction; 2]; 2]; 2],
    attn_prefill: CudaFunction,
    attn_prefill_combine: CudaFunction,
    attn_decode: CudaFunction,
    attn_combine: CudaFunction,
    /// By format (Q4_K, IQ4_XS).
    half: [CudaFunction; 2],
    /// The card's multiprocessors, which set how many runs a prefill
    /// attention launch is cut into.
    sms: usize,
}

fn opt_out<'a, T>(o: &'a Option<&mut CudaSlice<T>>, null: &'a u64) -> OptArg<'a, T> {
    match o {
        Some(s) => OptArg::Buf(s),
        None => OptArg::Null(null),
    }
}

enum OptArg<'a, T> {
    Buf(&'a CudaSlice<T>),
    Null(&'a u64),
}

/// The GEMV's planes as a producer's five arguments, or five nulls.
fn push_planes<'a>(
    l: &mut crate::backend::CudaLaunch<'a>,
    q: &'a Option<&mut Act22>,
    null: &'a u64,
) {
    match q {
        Some(a) => {
            l.arg(&a.hi).arg(&a.mid).arg(&a.lo).arg(&a.d).arg(&a.sum);
        }
        None => {
            for _ in 0..5 {
                l.arg(null);
            }
        }
    }
}

/// Room in `q` for `elements` activations of rows `k` wide: `k` a multiple
/// of 32, so a warp of a producer is a block of the planes.
fn need_planes(q: &Option<&mut Act22>, elements: usize, k: usize) -> Result<(), InklingError> {
    if let Some(a) = q {
        if !k.is_multiple_of(32) {
            return Err(InklingError::Shape("planes for rows a multiple of 32 wide"));
        }
        need("planes", a.elements, elements)?;
    }
    Ok(())
}

fn push<'a, T>(l: &mut crate::backend::CudaLaunch<'a>, a: OptArg<'a, T>) {
    match a {
        OptArg::Buf(b) => {
            l.arg(b);
        }
        OptArg::Null(n) => {
            l.arg(n);
        }
    }
}

impl MuseKernels {
    /// Compile and load.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, InklingError> {
        let m = Cuda::load(
            ctx,
            &Cuda::compile(ctx, crate::dev::source("muse", SRC), "muse")
                .map_err(|_| InklingError::Shape("the muse kernels failed to compile"))?,
        )?;
        let k = |name: &str| Cuda::kernel(&m, name);
        Ok(Self {
            embed: k("muse_embed")?,
            norm: k("muse_norm")?,
            post: k("muse_post")?,
            qk: k("muse_qk")?,
            swiglu: k("muse_swiglu")?,
            cap: k("muse_cap")?,
            argmax: k("muse_argmax")?,
            top_k: [k("muse_top_k_part")?, k("muse_top_k_merge")?],
            quant22: k("muse_quant22")?,
            gemv: {
                let tile = |f: &str, r: usize| -> Result<(CudaFunction, usize), InklingError> {
                    let rpw = GEMV_TILES[r - 1];
                    // One row stages its activations (`gemv.cuh`).
                    let tag = if r == 1 { "_staged" } else { "" };
                    Ok((k(&format!("muse_gemv_{f}_r{r}_w{rpw}{tag}"))?, rpw))
                };
                let set = |f: &str| -> Result<[(CudaFunction, usize); GEMV_MAX_ROWS], InklingError> {
                    Ok([
                        tile(f, 1)?,
                        tile(f, 2)?,
                        tile(f, 3)?,
                        tile(f, 4)?,
                        tile(f, 5)?,
                        tile(f, 6)?,
                        tile(f, 7)?,
                        tile(f, 8)?,
                    ])
                };
                [set("q4k")?, set("iq4")?]
            },
            mma: {
                // The stage is dynamic: asking for the carveout up front is
                // what lets the scheduler place a block an SM past the
                // default ceiling's count (four at one row, against seven).
                let f = |q: &str, mt: usize, w: usize| -> Result<CudaFunction, InklingError> {
                    let f = k(&format!("muse_mma_{q}_m{mt}_w{w}"))?;
                    Cuda::reserve_dynamic_shared_memory(&f, (8 * mt * MMA_STAGE_ROW) as u32)?;
                    Ok(f)
                };
                let [narrow, wide] = MMA_WARPS;
                let set = |q: &str| -> Result<[[CudaFunction; 2]; 2], InklingError> {
                    Ok([
                        [f(q, 1, narrow)?, f(q, 2, narrow)?],
                        [f(q, 1, wide)?, f(q, 2, wide)?],
                    ])
                };
                [set("q4k")?, set("iq4")?]
            },
            attn_prefill: k("muse_attn_prefill")?,
            attn_prefill_combine: k("muse_attn_prefill_combine")?,
            attn_decode: k("muse_attn_decode")?,
            attn_combine: k("muse_attn_combine")?,
            half: [k("muse_q4k_half")?, k("muse_iq4xs_half")?],
            sms: ctx
                .attribute(
                    cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                )
                .map_or(1, |n| n.max(1) as usize),
        })
    }

    /// `h[r] = rms_norm(dequantize(table[tokens[r]]), eps)` with no weight:
    /// the embedding lookup and its norm. `table` is Q4_K `[vocab][n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn embed(
        &self,
        stream: &Arc<CudaStream>,
        table: &CudaSlice<u8>,
        tokens: &CudaSlice<i32>,
        h: &mut CudaSlice<f32>,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), InklingError> {
        if !n.is_multiple_of(256) || n > MAX_ROW {
            return Err(InklingError::Shape("an embedding row of whole Q4_K blocks"));
        }
        need("embed tokens", tokens.len(), rows)?;
        need("embed h", h.len(), rows * n)?;
        if rows == 0 {
            return Ok(());
        }
        let (n_i, eps_f) = (n as i32, eps);
        let mut l = Cuda::launch(stream, &self.embed);
        l.arg(table).arg(tokens).arg(&mut *h).arg(&n_i).arg(&eps_f);
        // SAFETY: a block a row below `rows`; it reads the table row of its
        // token, which the caller keeps inside the vocabulary (the table's
        // length is the vocabulary's rows), and writes its row of `h`.
        unsafe { l.launch(cfg((rows, 1, 1), ROW_THREADS, 0)) }?;
        Ok(())
    }

    /// `rms_norm(x, w, eps)` a row, into `out16` (binary16) and/or `out32`.
    #[allow(clippy::too_many_arguments)]
    pub fn norm(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out16: Option<&mut CudaSlice<u16>>,
        out32: Option<&mut CudaSlice<f32>>,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), InklingError> {
        if n > MAX_ROW {
            return Err(InklingError::Shape("a row the norm holds in registers"));
        }
        need("norm x", x.len(), rows * n)?;
        need("norm w", w.len(), n)?;
        if let Some(o) = &out16 {
            need("norm out16", o.len(), rows * n)?;
        }
        if let Some(o) = &out32 {
            need("norm out32", o.len(), rows * n)?;
        }
        if rows == 0 {
            return Ok(());
        }
        let null = 0u64;
        let (n_i, eps_f) = (n as i32, eps);
        let mut l = Cuda::launch(stream, &self.norm);
        l.arg(x).arg(w);
        push(&mut l, opt_out(&out16, &null));
        push(&mut l, opt_out(&out32, &null));
        l.arg(&n_i).arg(&eps_f);
        // SAFETY: a block a row below `rows`, inside the lengths checked
        // above; a null output is skipped by the kernel.
        unsafe { l.launch(cfg((rows, 1, 1), ROW_THREADS, 0)) }?;
        Ok(())
    }

    /// The residual add of a branch with its own norm, then the next
    /// pre-norm: `h += rms_norm(o, w_post, eps_post)`, and with `next`
    /// `(w, eps)`, `rms_norm(h, w, eps)` into `out16` and/or `out32`.
    #[allow(clippy::too_many_arguments)]
    pub fn post(
        &self,
        stream: &Arc<CudaStream>,
        h: &mut CudaSlice<f32>,
        o: &CudaSlice<f32>,
        w_post: &CudaSlice<f32>,
        eps_post: f32,
        next: Option<(&CudaSlice<f32>, f32)>,
        out16: Option<&mut CudaSlice<u16>>,
        out32: Option<&mut CudaSlice<f32>>,
        rows: usize,
        n: usize,
    ) -> Result<(), InklingError> {
        if n > MAX_ROW {
            return Err(InklingError::Shape("a row the norm holds in registers"));
        }
        need("post h", h.len(), rows * n)?;
        need("post o", o.len(), rows * n)?;
        need("post w", w_post.len(), n)?;
        if let Some((w, _)) = next {
            need("post next w", w.len(), n)?;
        }
        if let Some(b) = &out16 {
            need("post out16", b.len(), rows * n)?;
        }
        if let Some(b) = &out32 {
            need("post out32", b.len(), rows * n)?;
        }
        if rows == 0 {
            return Ok(());
        }
        let null = 0u64;
        let n_i = n as i32;
        let eps_next = next.map_or(0.0, |(_, e)| e);
        let mut l = Cuda::launch(stream, &self.post);
        l.arg(&mut *h).arg(o).arg(w_post);
        match next {
            Some((w, _)) => l.arg(w),
            None => l.arg(&null),
        };
        push(&mut l, opt_out(&out16, &null));
        push(&mut l, opt_out(&out32, &null));
        l.arg(&n_i).arg(&eps_post).arg(&eps_next);
        // SAFETY: a block a row below `rows`, inside the lengths checked
        // above; null pointers are skipped by the kernel.
        unsafe { l.launch(cfg((rows, 1, 1), ROW_THREADS, 0)) }?;
        Ok(())
    }

    /// Head norms, the rotation on a sliding layer, and the cache append.
    ///
    /// Rows lie in `segments` runs: `seg` is `[segments][2]` (first row,
    /// first position). A row's queries go to `q16` `[rows][q_heads][128]`;
    /// its key and value to slot `position & mask` of its segment's caches
    /// in `kv` (`[layer][max_segments][2]` addresses).
    ///
    /// # Safety
    /// Every address `kv` holds for `layer` and the first `segments`
    /// segments must be a live cache of at least `(max position & mask) + 1`
    /// slots of `kv_heads * 128` binary16, and the positions in `seg` must
    /// be non-negative.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qk(
        &self,
        stream: &Arc<CudaStream>,
        qkv: &CudaSlice<f32>,
        layout: QkvLayout,
        q_norm: &CudaSlice<f32>,
        k_norm: &CudaSlice<f32>,
        q16: &mut CudaSlice<u16>,
        kv: &CudaSlice<u64>,
        layer: usize,
        max_segments: usize,
        seg: &CudaSlice<i32>,
        segments: usize,
        rows: usize,
        shape: QkShape,
    ) -> Result<(), InklingError> {
        need("qk qkv", qkv.len(), rows * layout.stride)?;
        need("qk q16", q16.len(), rows * shape.q_heads * HEAD_DIM)?;
        need("qk norms", q_norm.len().min(k_norm.len()), HEAD_DIM)?;
        need("qk kv", kv.len(), (layer + 1) * max_segments * 2)?;
        need("qk seg", seg.len(), 2 * segments)?;
        if segments == 0 || segments > max_segments {
            return Err(InklingError::Shape("between one segment and the table's"));
        }
        if rows == 0 {
            return Ok(());
        }
        let args = [
            layout.stride as i32,
            layout.q as i32,
            layout.k as i32,
            layout.v as i32,
        ];
        let (layer_i, ms_i, seg_i) = (layer as i32, max_segments as i32, segments as i32);
        let (qh, kh, rope) = (
            shape.q_heads as i32,
            shape.kv_heads as i32,
            i32::from(shape.rope),
        );
        let mut l = Cuda::launch(stream, &self.qk);
        l.arg(qkv)
            .arg(&args[0])
            .arg(&args[1])
            .arg(&args[2])
            .arg(&args[3])
            .arg(q_norm)
            .arg(k_norm)
            .arg(&mut *q16)
            .arg(kv)
            .arg(&layer_i)
            .arg(&ms_i)
            .arg(seg)
            .arg(&seg_i)
            .arg(&qh)
            .arg(&kh)
            .arg(&rope)
            .arg(&shape.base)
            .arg(&shape.eps)
            .arg(&shape.mask);
        // SAFETY: a block a row below `rows`; it reads its row of `qkv` and
        // writes its queries, both checked above, and its key and value to
        // the caches the caller vouches for.
        unsafe { l.launch(cfg((rows, 1, 1), ROW_THREADS, 0)) }?;
        Ok(())
    }

    /// `silu(gu[:, :n]) * gu[:, n:]` a row, `gu` `[rows][2 n]`, as binary16,
    /// fp32 and/or the GEMV's planes (`n` then a multiple of 32).
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu(
        &self,
        stream: &Arc<CudaStream>,
        gu: &CudaSlice<f32>,
        out16: Option<&mut CudaSlice<u16>>,
        out32: Option<&mut CudaSlice<f32>>,
        planes: Option<&mut Act22>,
        rows: usize,
        n: usize,
    ) -> Result<(), InklingError> {
        need("swiglu gu", gu.len(), rows * 2 * n)?;
        need_planes(&planes, rows * n, n)?;
        if let Some(o) = &out16 {
            need("swiglu out16", o.len(), rows * n)?;
        }
        if let Some(o) = &out32 {
            need("swiglu out32", o.len(), rows * n)?;
        }
        if rows == 0 {
            return Ok(());
        }
        let null = 0u64;
        let (rows_i, n_i) = (rows as i32, n as i32);
        let mut l = Cuda::launch(stream, &self.swiglu);
        l.arg(gu);
        push(&mut l, opt_out(&out16, &null));
        push(&mut l, opt_out(&out32, &null));
        push_planes(&mut l, &planes, &null);
        l.arg(&rows_i).arg(&n_i);
        // SAFETY: a thread an element below `rows * n`, inside the lengths
        // checked above.
        unsafe { l.launch(cfg(((rows * n).div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// The logit transform in place over `n` values: `cap * tanh(scale x /
    /// cap)`, or `scale x` with `cap` 0.
    pub fn cap(
        &self,
        stream: &Arc<CudaStream>,
        x: &mut CudaSlice<f32>,
        n: usize,
        scale: f32,
        cap: f32,
    ) -> Result<(), InklingError> {
        need("cap x", x.len(), n)?;
        if n == 0 {
            return Ok(());
        }
        let n_i = n as i64;
        let mut l = Cuda::launch(stream, &self.cap);
        l.arg(&mut *x).arg(&n_i).arg(&scale).arg(&cap);
        // SAFETY: a thread an element below `n`, checked above.
        unsafe { l.launch(cfg((n.div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// Each row's largest value's index, the lowest among equals.
    pub fn argmax(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        rows: usize,
        n: usize,
        out: &mut CudaSlice<i32>,
    ) -> Result<(), InklingError> {
        need("argmax x", x.len(), rows * n)?;
        need("argmax out", out.len(), rows)?;
        if rows == 0 {
            return Ok(());
        }
        let n_i = n as i32;
        let mut l = Cuda::launch(stream, &self.argmax);
        l.arg(x).arg(&n_i).arg(&mut *out);
        // SAFETY: a block a row below `rows`, inside the lengths checked
        // above.
        unsafe { l.launch(cfg((rows, 1, 1), ROW_THREADS, 0)) }?;
        Ok(())
    }

    /// The `k` largest of each of `rows` rows of `n` values, largest first
    /// and the lowest index first among equals — `ids` and `values`
    /// `[rows][k]`, as `llmcuda_kernels::dflash2::top_k` — through scratch
    /// of [`top_k_scratch`] floats and indices.
    #[allow(clippy::too_many_arguments)]
    pub fn top_k(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        rows: usize,
        n: usize,
        k: usize,
        scratch_values: &mut CudaSlice<f32>,
        scratch_ids: &mut CudaSlice<i32>,
        ids: &mut CudaSlice<i32>,
        values: &mut CudaSlice<f32>,
    ) -> Result<(), InklingError> {
        if k == 0 || k > MAX_TOP_K || k > n || n > i32::MAX as usize {
            return Err(InklingError::Shape(
                "between one candidate and the most this kernel picks",
            ));
        }
        need("top_k x", x.len(), rows * n)?;
        need(
            "top_k scratch",
            scratch_values.len(),
            top_k_scratch(rows, n, k),
        )?;
        need(
            "top_k scratch ids",
            scratch_ids.len(),
            top_k_scratch(rows, n, k),
        )?;
        need("top_k ids", ids.len(), rows * k)?;
        need("top_k values", values.len(), rows * k)?;
        if rows == 0 {
            return Ok(());
        }
        let parts = n.div_ceil(TOP_K_PART);
        let (n_i, k_i, parts_i) = (n as i32, k as i32, parts as i32);
        let mut l = Cuda::launch(stream, &self.top_k[0]);
        l.arg(x)
            .arg(&n_i)
            .arg(&k_i)
            .arg(&mut *scratch_values)
            .arg(&mut *scratch_ids);
        // SAFETY: a block a part of a row below `rows`; it reads its part
        // and writes its `k` candidates, inside the lengths checked above.
        unsafe { l.launch(cfg((parts, rows, 1), 256, 0)) }?;
        let mut l = Cuda::launch(stream, &self.top_k[1]);
        l.arg(&*scratch_values)
            .arg(&*scratch_ids)
            .arg(&parts_i)
            .arg(&k_i)
            .arg(&mut *ids)
            .arg(&mut *values);
        // SAFETY: a block a row below `rows`; it reads the row's candidates
        // and writes its `k` picks, inside the lengths checked above.
        unsafe { l.launch(cfg((rows, 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// Rows `row0 .. row0 + n_rows` of a matrix `w` `[..][k]` as binary16
    /// `out` `[n_rows][k]`: the values the tensor-core GEMM (`hgemm`)
    /// stages them as, for a library GEMM to contract. `k` is a multiple
    /// of 256.
    #[allow(clippy::too_many_arguments)]
    pub fn half<'a>(
        &self,
        stream: &Arc<CudaStream>,
        w: impl Into<MuseWeight<'a>>,
        row0: usize,
        out: &mut CudaSlice<u16>,
        n_rows: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        let (w, format, block) = w.into().parts();
        if !k.is_multiple_of(256) {
            return Err(InklingError::Shape("a row of whole superblocks"));
        }
        need("half w", w.len(), (row0 + n_rows) * k / 256 * block)?;
        need("half out", out.len(), n_rows * k)?;
        let subblocks = n_rows * k / 32;
        if subblocks == 0 {
            return Ok(());
        }
        let (row0_i, sub_i, k_i) = (row0 as i64, subblocks as i64, k as i32);
        let mut l = Cuda::launch(stream, &self.half[format]);
        l.arg(w).arg(&mut *out).arg(&row0_i).arg(&sub_i).arg(&k_i);
        // SAFETY: a thread a sub-block below `subblocks`, each reading its
        // superblock of rows `row0 ..` and writing its 32 outputs, inside the
        // lengths checked above.
        unsafe { l.launch(cfg((subblocks.div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// `x` `[rows][k]` into the GEMV's planes. The producers that feed a
    /// GEMV write them themselves; this is for activations from anywhere
    /// else.
    pub fn quantize(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        planes: &mut Act22,
        rows: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        need("quantize x", x.len(), rows * k)?;
        let q = Some(planes);
        need_planes(&q, rows * k, k)?;
        if rows == 0 || k == 0 {
            return Ok(());
        }
        let null = 0u64;
        let k_i = k as i32;
        let mut l = Cuda::launch(stream, &self.quant22);
        l.arg(x);
        push_planes(&mut l, &q, &null);
        l.arg(&k_i);
        // SAFETY: a warp a block of 32 of a row below `rows`, inside the
        // lengths checked above.
        unsafe { l.launch(cfg(((k / 32).div_ceil(8), rows, 1), 256, 0)) }?;
        Ok(())
    }

    /// `y[r][n] = sum_k x[r][k] w[n][k]` for `rows` (at most eight) rows of
    /// activations, as `planes` holds them (a producer's, or
    /// [`Self::quantize`]'s), and a matrix `w` `[n_rows][k]`, contracted on
    /// integer dot products (`gemv.cuh`). A row's result does not depend on
    /// the rows beside it. `n_rows` is a multiple of [`GEMV_ROWS`], and `k`
    /// of 512 (a trip's two superblocks).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv<'a>(
        &self,
        stream: &Arc<CudaStream>,
        w: impl Into<MuseWeight<'a>>,
        planes: &Act22,
        y: &mut CudaSlice<f32>,
        rows: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        let (w, format, block) = w.into().parts();
        if rows > GEMV_MAX_ROWS || !k.is_multiple_of(512) || !n_rows.is_multiple_of(GEMV_ROWS) {
            return Err(InklingError::Shape(
                "at most eight rows against pairs of superblocks, a multiple of eight of them",
            ));
        }
        need("gemv w", w.len(), n_rows * (k / 256) * block)?;
        need("gemv planes", planes.elements, rows * k)?;
        need("gemv y", y.len(), rows * n_rows)?;
        if rows == 0 || n_rows == 0 {
            return Ok(());
        }
        let (n_i, k_i) = (n_rows as i32, k as i32);
        let (f, rpw) = &self.gemv[format][rows - 1];
        let mut l = Cuda::launch(stream, f);
        l.arg(w)
            .arg(&planes.hi)
            .arg(&planes.mid)
            .arg(&planes.lo)
            .arg(&planes.d)
            .arg(&planes.sum)
            .arg(&mut *y)
            .arg(&n_i)
            .arg(&k_i);
        // SAFETY: a warp `rpw` output rows below `n_rows`, a multiple of it;
        // it reads those rows of `w` and every activation row, and writes
        // their columns of `y`, inside the lengths checked above.
        unsafe {
            l.launch(cfg(
                (n_rows.div_ceil(rpw * GEMV_WARPS), 1, 1),
                32 * GEMV_WARPS as u32,
                0,
            ))
        }?;
        Ok(())
    }

    /// `y[r][n] = sum_k x[r][k] w[n][k]` for `rows` (at most
    /// [`MMA_MAX_ROWS`]) rows of activations in `planes` and a matrix `w`
    /// `[n_rows][k]`, on integer tensor cores (`mma.cuh`):
    /// `llmcuda_kernels::muse::q4k_planes_product`, or
    /// `iq4xs_planes_product`, bit for bit, so a row's result does not
    /// depend on the rows beside it. `n_rows` is a multiple of eight and `k`
    /// of 256.
    #[allow(clippy::too_many_arguments)]
    pub fn mma<'a>(
        &self,
        stream: &Arc<CudaStream>,
        w: impl Into<MuseWeight<'a>>,
        planes: &Act22,
        y: &mut CudaSlice<f32>,
        rows: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        let (w, format, block) = w.into().parts();
        if rows > MMA_MAX_ROWS || !k.is_multiple_of(256) || !n_rows.is_multiple_of(8) {
            return Err(InklingError::Shape(
                "at most sixteen rows against whole superblocks, a multiple of eight of them",
            ));
        }
        need("mma w", w.len(), n_rows * (k / 256) * block)?;
        need("mma planes", planes.elements, rows * k)?;
        need("mma y", y.len(), rows * n_rows)?;
        if rows == 0 || n_rows == 0 {
            return Ok(());
        }
        let (rows_i, n_i, k_i) = (rows as i32, n_rows as i32, k as i32);
        // A function of the shape, never of the rows' contents.
        let form = usize::from(rows > MMA_WIDE_ROWS && n_rows >= MMA_WIDE_OUTPUTS);
        let warps = MMA_WARPS[form];
        let mut l = Cuda::launch(stream, &self.mma[format][form][rows.div_ceil(8) - 1]);
        l.arg(w)
            .arg(&planes.hi)
            .arg(&planes.mid)
            .arg(&planes.lo)
            .arg(&planes.d)
            .arg(&planes.sum)
            .arg(&mut *y)
            .arg(&rows_i)
            .arg(&n_i)
            .arg(&k_i);
        // SAFETY: a warp eight output rows, clamped to `n_rows` for reads
        // and bounded for writes; it reads activation rows below `rows`
        // only, into a stage of `rows` rows, and every length is checked
        // above.
        unsafe {
            l.launch(cfg(
                (n_rows.div_ceil(8 * warps), 1, 1),
                32 * warps as u32,
                (rows * MMA_STAGE_ROW) as u32,
            ))
        }?;
        Ok(())
    }

    /// Runs a prefill attention launch of `rows` rows at `first` cuts each
    /// block's keys into: what balances the card's waves, against what the
    /// merge costs. A function of the shape and the card only, so a piece
    /// gives the same bits wherever it is cut the same way.
    pub fn prefill_runs(&self, rows: usize, first: usize, shape: AttnShape) -> usize {
        let blocks = rows.div_ceil(PREFILL_ROWS) * (shape.q_heads / PREFILL_HEADS).max(1);
        let mean = first + rows / 2;
        let keys = if shape.window > 0 {
            mean.min(shape.window)
        } else {
            mean
        };
        let tiles = keys / 32 + 1;
        // In tiles a block works through: whole waves of one block an SM,
        // and the merge, whose traffic is about a tile of a wave for every
        // 32 rows a run.
        let cost = |runs: usize| {
            let waves = (blocks * runs).div_ceil(self.sms);
            let merge = if runs > 1 { runs * rows / 32 } else { 0 };
            waves * (tiles.div_ceil(runs) + 2) + merge
        };
        (1..=PREFILL_MAX_RUNS).min_by_key(|&r| cost(r)).unwrap_or(1)
    }

    /// Prefill attention for one sequence's `rows` rows at positions
    /// `first ..`, whose keys and values are already in the caches `k` and
    /// `v`. `q` is binary16 `[rows][q_heads][128]`; the output, `[rows]
    /// [q_heads * 128]`, is multiplied by `sigmoid` of `gate` when given.
    /// With `runs`, a workspace of [`prefill_workspace`] floats for at
    /// least `rows` and a count up to [`PREFILL_MAX_RUNS`] (what
    /// [`Self::prefill_runs`] picks), the keys are cut into that many runs,
    /// merged by a second launch.
    ///
    /// # Safety
    /// `k` and `v` must be live caches of `kv_heads * 128` binary16 a slot
    /// holding every slot `p & shape.mask` for `p` in `0 ..= first + rows -
    /// 1` the window reaches.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_prefill(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<u16>,
        k: DeviceAddress,
        v: DeviceAddress,
        gate: Option<Gate<'_>>,
        out16: Option<&mut CudaSlice<u16>>,
        out32: Option<&mut CudaSlice<f32>>,
        runs: Option<(&mut CudaSlice<f32>, usize)>,
        rows: usize,
        first: usize,
        shape: AttnShape,
    ) -> Result<(), InklingError> {
        shape.check()?;
        let width = shape.q_heads * HEAD_DIM;
        need("attn q", q.len(), rows * width)?;
        let (mut ws, runs) = match runs {
            Some((w, r)) => {
                if r == 0 || r > PREFILL_MAX_RUNS {
                    return Err(InklingError::Shape("between one run and the most"));
                }
                need(
                    "attn prefill ws",
                    w.len(),
                    prefill_workspace(rows, shape.q_heads),
                )?;
                (Some(w), r)
            }
            None => (None, 1),
        };
        if let Some(g) = &gate {
            need(
                "attn gate",
                g.buf.len(),
                (rows.max(1) - 1) * g.stride + g.offset + width,
            )?;
        }
        if let Some(o) = &out16 {
            need("attn out16", o.len(), rows * width)?;
        }
        if let Some(o) = &out32 {
            need("attn out32", o.len(), rows * width)?;
        }
        if rows == 0 {
            return Ok(());
        }
        let null = 0u64;
        let gate_addr = gate
            .as_ref()
            .map(|g| Cuda::address(g.buf, stream).byte_add(4 * g.offset));
        let gate_stride = gate.as_ref().map_or(0, |g| g.stride as i32);
        let ints = [
            rows as i32,
            first as i32,
            shape.q_heads as i32,
            shape.kv_heads as i32,
            shape.window as i32,
        ];
        let mut l = Cuda::launch(stream, &self.attn_prefill);
        l.arg(q).arg(&k).arg(&v);
        match &gate_addr {
            Some(a) => l.arg(a),
            None => l.arg(&null),
        };
        l.arg(&gate_stride);
        if runs > 1 {
            l.arg(&null).arg(&null);
            match &mut ws {
                Some(w) => l.arg(&mut **w),
                None => l.arg(&null),
            };
        } else {
            push(&mut l, opt_out(&out16, &null));
            push(&mut l, opt_out(&out32, &null));
            l.arg(&null);
        }
        l.arg(&ints[0])
            .arg(&ints[1])
            .arg(&ints[2])
            .arg(&ints[3])
            .arg(&ints[4])
            .arg(&shape.mask)
            .arg(&shape.scale);
        let grid = (
            rows.div_ceil(PREFILL_ROWS),
            shape.q_heads / PREFILL_HEADS,
            runs,
        );
        // SAFETY: a block a (16-row tile, eight heads, run of keys); it reads
        // its rows' queries and gates and writes their outputs, or its run's
        // part of `ws`, inside the lengths checked above, and reads cache
        // slots the caller vouches for.
        unsafe { l.launch(cfg(grid, 256, 0)) }?;
        if runs > 1 {
            let (runs_i, rows_i, heads_i) = (runs as i32, rows as i32, shape.q_heads as i32);
            let mut c = Cuda::launch(stream, &self.attn_prefill_combine);
            match &ws {
                Some(w) => c.arg(&**w),
                None => c.arg(&null),
            };
            c.arg(&runs_i);
            match &gate_addr {
                Some(a) => c.arg(a),
                None => c.arg(&null),
            };
            c.arg(&gate_stride);
            push(&mut c, opt_out(&out16, &null));
            push(&mut c, opt_out(&out32, &null));
            c.arg(&rows_i).arg(&heads_i);
            // SAFETY: a block a row and two heads, reading their parts of
            // `ws`, written above, and writing their output columns.
            unsafe { c.launch(cfg((rows, shape.q_heads / 2, 1), 256, 0)) }?;
        }
        Ok(())
    }

    /// Decode attention: row `r` is the query at `positions[r]` of the
    /// sequence whose caches are segment `r` of `kv` for `layer`, its key
    /// and value already appended. `ws` holds
    /// [`decode_workspace`]`(rows, kv_heads, max_splits)` floats, where
    /// `max_splits` is at least [`decode_splits`] of every row's visible
    /// keys. The output is that of [`Self::attn_prefill`], and with
    /// `planes` also the GEMV's planes of it.
    ///
    /// # Safety
    /// As [`Self::qk`] for the table, and `positions` (on the device) must
    /// hold the positions the host computed `max_splits` from.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_decode(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<u16>,
        kv: &CudaSlice<u64>,
        layer: usize,
        max_segments: usize,
        positions: &CudaSlice<i32>,
        ws: &mut CudaSlice<f32>,
        max_splits: usize,
        gate: Option<Gate<'_>>,
        out16: Option<&mut CudaSlice<u16>>,
        out32: Option<&mut CudaSlice<f32>>,
        planes: Option<&mut Act22>,
        rows: usize,
        shape: AttnShape,
    ) -> Result<(), InklingError> {
        shape.check()?;
        if shape.q_heads / shape.kv_heads != DECODE_GROUP {
            return Err(InklingError::Shape("sixteen query heads a KV head"));
        }
        if max_splits == 0 || max_splits > DECODE_MAX_SPLITS {
            return Err(InklingError::Shape("between one split and the most"));
        }
        let width = shape.q_heads * HEAD_DIM;
        need("attn q", q.len(), rows * width)?;
        need("attn kv", kv.len(), (layer + 1) * max_segments * 2)?;
        need("attn positions", positions.len(), rows)?;
        need(
            "attn ws",
            ws.len(),
            decode_workspace(rows, shape.kv_heads, max_splits),
        )?;
        if let Some(g) = &gate {
            need(
                "attn gate",
                g.buf.len(),
                (rows.max(1) - 1) * g.stride + g.offset + width,
            )?;
        }
        if let Some(o) = &out16 {
            need("attn out16", o.len(), rows * width)?;
        }
        if let Some(o) = &out32 {
            need("attn out32", o.len(), rows * width)?;
        }
        need_planes(&planes, rows * width, width)?;
        if rows == 0 {
            return Ok(());
        }
        if rows > max_segments {
            return Err(InklingError::Shape("a segment a decode row"));
        }
        let null = 0u64;
        let ints = [
            layer as i32,
            max_segments as i32,
            max_splits as i32,
            shape.q_heads as i32,
            shape.kv_heads as i32,
            shape.window as i32,
        ];
        let mut l = Cuda::launch(stream, &self.attn_decode);
        l.arg(q)
            .arg(kv)
            .arg(&ints[0])
            .arg(&ints[1])
            .arg(positions)
            .arg(&mut *ws)
            .arg(&ints[2])
            .arg(&ints[3])
            .arg(&ints[4])
            .arg(&ints[5])
            .arg(&shape.mask)
            .arg(&shape.scale);
        // Rows innermost: one sequence's rows of a verify pass read the
        // same keys, and blocks launched side by side share them in L2.
        let grid = (rows, max_splits.div_ceil(DECODE_WARPS), shape.kv_heads);
        // SAFETY: a warp a (row, split, KV head); a split past its row's
        // count exits. It reads its row's queries and cache slots up to
        // its position, and writes its own slice of `ws`, checked above.
        unsafe { l.launch(cfg(grid, 32 * DECODE_WARPS as u32, 0)) }?;

        let gate_addr = gate
            .as_ref()
            .map(|g| Cuda::address(g.buf, stream).byte_add(4 * g.offset));
        let gate_stride = gate.as_ref().map_or(0, |g| g.stride as i32);
        let mut c = Cuda::launch(stream, &self.attn_combine);
        c.arg(&*ws).arg(positions).arg(&ints[2]);
        match &gate_addr {
            Some(a) => c.arg(a),
            None => c.arg(&null),
        };
        c.arg(&gate_stride);
        push(&mut c, opt_out(&out16, &null));
        push(&mut c, opt_out(&out32, &null));
        push_planes(&mut c, &planes, &null);
        c.arg(&ints[3]).arg(&ints[4]).arg(&ints[5]);
        // SAFETY: a block a (head, row) and a thread a dimension; it reads
        // the splits its row wrote and writes its row's output, inside the
        // lengths checked above.
        unsafe { c.launch(cfg((shape.q_heads, rows, 1), HEAD_DIM as u32, 0)) }?;
        Ok(())
    }
}
