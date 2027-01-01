//! The kernels over rows: norms, rotation, the feed-forward's gate, the head's picks.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::products::{GEMV_MAX_ROWS, GEMV_TILES, MMA_WARPS};
use super::shape::{
    Act22, MMA_STAGE_ROW, MuseWeight, QkShape, QkvLayout, need_planes, opt_out, push, push_planes,
};
use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream};

/// Threads of a row kernel. Mirrors `MUSE_THREADS`.
const ROW_THREADS: u32 = 1024;

/// Widest row a row kernel holds in registers. Mirrors `MUSE_THREADS *
/// MUSE_PER_THREAD`.
pub const MAX_ROW: usize = 1024 * 8;

/// The head dimension every attention kernel here is built for.
pub const HEAD_DIM: usize = 128;

/// Values a part of [`MuseKernels::top_k`] takes. Mirrors `MUSE_TOPK_PART`.
const TOP_K_PART: usize = 2048;

/// Most candidates [`MuseKernels::top_k`] picks a row.
pub const MAX_TOP_K: usize = 64;

/// Floats (and as many indices) of the scratch [`MuseKernels::top_k`]
/// takes for `rows` rows of `n` values and `k` candidates.
pub const fn top_k_scratch(rows: usize, n: usize, k: usize) -> usize {
    rows * n.div_ceil(TOP_K_PART) * k
}

const SRC: &str = concat!(
    "\n",
    include_str!("planes.cuh"),
    include_str!("ops.cuh"),
    include_str!("attn.cuh"),
    include_str!("../iq4.cuh"),
    include_str!("gemv.cuh"),
    include_str!("gemv_entries.cuh"),
    include_str!("half.cuh"),
    include_str!("mma.cuh")
);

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
    pub(super) gemv: [[(CudaFunction, usize); GEMV_MAX_ROWS]; 2],
    /// By format: one row of activations over an odd count of superblocks.
    pub(super) gemv_odd: [CudaFunction; 2],
    /// One row against IQ4_XS with more blocks to a processor
    /// (`GEMV_ONE_IQ4`).
    pub(super) gemv_whole: CudaFunction,
    /// The tensor-core product: by format (Q4_K, IQ4_XS), by block (four
    /// warps, eight), then by tiles of eight rows (`[mt - 1]`, up to `8 mt`
    /// rows of activations).
    pub(super) mma: [[[CudaFunction; 2]; 2]; 2],
    pub(super) attn_prefill: CudaFunction,
    pub(super) attn_prefill_combine: CudaFunction,
    pub(super) attn_decode: CudaFunction,
    pub(super) attn_combine: CudaFunction,
    /// By format (Q4_K, IQ4_XS).
    half: [CudaFunction; 2],
    /// The card's multiprocessors, which set how many runs a prefill
    /// attention launch is cut into.
    pub(super) sms: usize,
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
            gemv_odd: [k("muse_gemv_q4k_r1_w4")?, k("muse_gemv_iq4_r1_w4")?],
            gemv_whole: k("muse_gemv_iq4_r1_w4_staged_whole")?,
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
}
