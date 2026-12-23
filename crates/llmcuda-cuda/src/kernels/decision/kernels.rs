//! The kernels, and the encoder's layers.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::format::{Attention, DecisionKernelError, DevicePtr, Gemm, Scratch, shape};
use crate::backend::Cuda;

/// The NVRTC translation unit.
pub const DECISION_SRC: &str = concat!("\n", include_str!("decision.cuh"),);

/// The compiled head kernels.
pub struct DecisionKernels {
    layer_norm: CudaFunction,
    gemm_128: CudaFunction,
    gemm_64: CudaFunction,
    splitk_reduce: CudaFunction,
    attention_32: CudaFunction,
    attention_64: CudaFunction,
    attention_128: CudaFunction,
    attention_combine: CudaFunction,
    pub(super) span_mean: CudaFunction,
    pub(super) lexical: CudaFunction,
    pub(super) add_owner_rows: CudaFunction,
    pub(super) question_fields: CudaFunction,
    pub(super) features: CudaFunction,
    pub(super) final_scores: CudaFunction,
    sm_count: usize,
}

pub(super) const ROW_THREADS: u32 = 256;

const ATTN_QUERIES: usize = 16;

const ATTN_KEYS: usize = 32;

pub(super) fn grid_1d(n: usize, threads: u32) -> u32 {
    n.div_ceil(threads as usize) as u32
}

pub(super) fn i32_of(v: usize, what: &str) -> Result<i32, DecisionKernelError> {
    i32::try_from(v).map_err(|_| shape(format!("{what} = {v} exceeds i32")))
}

impl DecisionKernels {
    /// Compile the head's kernels for `ctx`.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, DecisionKernelError> {
        let ptx = Cuda::compile(ctx, DECISION_SRC, "decision_head")
            .map_err(DecisionKernelError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let f = |name: &str| Cuda::kernel(&module, name);
        let rust = super::super::load_rust_kernels(ctx)?;
        let r = |name: &str| Cuda::kernel(&rust, name);
        let sm_count = Cuda::describe(ctx)?.compute_units.max(1) as usize;
        Ok(Self {
            layer_norm: r("dec_layer_norm")?,
            gemm_128: f("dec_gemm_128")?,
            gemm_64: f("dec_gemm_64")?,
            splitk_reduce: f("dec_splitk_reduce")?,
            attention_32: f("dec_attention_32")?,
            attention_64: f("dec_attention_64")?,
            attention_128: f("dec_attention_128")?,
            attention_combine: r("dec_attention_combine")?,
            span_mean: r("dec_span_mean")?,
            lexical: r("dec_lexical")?,
            add_owner_rows: r("dec_add_owner_rows")?,
            question_fields: r("dec_question_fields")?,
            features: r("dec_features")?,
            final_scores: r("dec_final_scores")?,
            sm_count,
        })
    }

    /// Streaming multiprocessors on this device; sizes the key and K splits.
    pub fn sm_count(&self) -> usize {
        self.sm_count
    }

    /// Scratch elements [`Self::attention`] needs to split `nq` queries over
    /// `splits` key ranges.
    pub const fn attention_scratch(
        nq: usize,
        heads: usize,
        head_dim: usize,
        splits: usize,
    ) -> usize {
        splits * nq * heads * (head_dim + 2)
    }

    /// Row LayerNorm statistics, and optionally the normed rows.
    ///
    /// Writes `(mean, rstd)` per row to `stats` if non-zero and
    /// `(x - mean) * rstd * weight + bias` to `y` if non-zero (`weight` and
    /// `bias` are read only then).
    ///
    /// # Safety
    /// Every non-zero pointer must address a live device allocation covering
    /// the rows and columns named.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn layer_norm(
        &self,
        stream: &Arc<CudaStream>,
        x: DevicePtr,
        ldx: usize,
        rows: usize,
        cols: usize,
        eps: f32,
        weight: DevicePtr,
        bias: DevicePtr,
        stats: DevicePtr,
        y: DevicePtr,
        ldy: usize,
    ) -> Result<(), DecisionKernelError> {
        if rows == 0 {
            return Ok(());
        }
        let (rows_i, cols_i) = (i32_of(rows, "rows")?, i32_of(cols, "cols")?);
        let (ldx, ldy) = (ldx as i64, ldy as i64);
        // SAFETY: the caller guarantees the pointers cover the shape.
        unsafe {
            Cuda::launch(stream, &self.layer_norm)
                .arg(&x)
                .arg(&ldx)
                .arg(&rows_i)
                .arg(&cols_i)
                .arg(&eps)
                .arg(&weight)
                .arg(&bias)
                .arg(&stats)
                .arg(&y)
                .arg(&ldy)
                .launch(LaunchDims {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (ROW_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Run one [`Gemm`], splitting K across blocks into `scratch` when the
    /// output alone would leave most of the device idle.
    ///
    /// # Safety
    /// Every pointer in `g` and `scratch` must address live device memory
    /// covering the shape; `y` must not alias `x`, `w` or `scratch`.
    pub unsafe fn gemm(
        &self,
        stream: &Arc<CudaStream>,
        g: &Gemm,
        scratch: Scratch,
    ) -> Result<(), DecisionKernelError> {
        if g.m == 0 || g.n == 0 {
            return Ok(());
        }
        if !g.k.is_multiple_of(4) || !g.ldx.is_multiple_of(4) || !g.ldw.is_multiple_of(4) {
            return Err(shape(format!(
                "gemm K {} / ldx {} / ldw {} must be multiples of 4",
                g.k, g.ldx, g.ldw
            )));
        }
        if !g.x.is_multiple_of(16) || !g.w.is_multiple_of(16) {
            return Err(shape("gemm operands must be 16-byte aligned".into()));
        }
        let large = g.m >= 512;
        let (bm, bn, bk) = if large { (128, 128, 8) } else { (64, 64, 16) };
        let tiles = g.m.div_ceil(bm) * g.n.div_ceil(bn);
        // Split K only when the output tiles cannot fill the device and the
        // reduction is long enough for each split to stay a real loop.
        let mut splits = 1;
        if tiles < self.sm_count && g.k >= 512 {
            let want = (2 * self.sm_count).div_ceil(tiles).min(g.k / 256).min(16);
            let fit = scratch.capacity / (g.m * g.n);
            splits = want.min(fit).max(1);
        }
        let kchunk = g.k.div_ceil(splits).next_multiple_of(bk);
        let splits = g.k.div_ceil(kchunk).max(1);
        let flags = i32::from(g.gelu) | (i32::from(g.accumulate) << 1);
        let (m, n, k) = (
            i32_of(g.m, "gemm M")?,
            i32_of(g.n, "gemm N")?,
            i32_of(g.k, "gemm K")?,
        );
        let kchunk_i = i32_of(kchunk, "gemm K chunk")?;
        let (ln_stats, ln_g, ln_b) = g.norm.map_or((0, 0, 0), |r| (r.stats, r.weight, r.bias));
        let (ldx, ldw) = (g.ldx as i64, g.ldw as i64);
        let partial = splits > 1;
        let (y, ldy, bias, launch_flags) = if partial {
            (scratch.ptr, g.n as i64, 0u64, 4i32)
        } else {
            (g.y, g.ldy as i64, g.bias, flags)
        };
        let func = if large { &self.gemm_128 } else { &self.gemm_64 };
        let cfg = LaunchDims {
            grid_dim: (
                g.n.div_ceil(bn) as u32,
                g.m.div_ceil(bm) as u32,
                splits as u32,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the caller guarantees the operands cover the shape; the
        // split partials need `splits * M * N <= scratch.capacity`, which
        // `fit` enforces.
        unsafe {
            Cuda::launch(stream, func)
                .arg(&g.x)
                .arg(&ldx)
                .arg(&g.w)
                .arg(&ldw)
                .arg(&bias)
                .arg(&y)
                .arg(&ldy)
                .arg(&m)
                .arg(&n)
                .arg(&k)
                .arg(&kchunk_i)
                .arg(&ln_stats)
                .arg(&ln_g)
                .arg(&ln_b)
                .arg(&launch_flags)
                .launch(cfg)?;
        }
        if partial {
            let total = g.m * g.n;
            let splits_i = splits as i32;
            let ldy = g.ldy as i64;
            // SAFETY: as above; the partials were just written.
            unsafe {
                Cuda::launch(stream, &self.splitk_reduce)
                    .arg(&scratch.ptr)
                    .arg(&splits_i)
                    .arg(&m)
                    .arg(&n)
                    .arg(&g.bias)
                    .arg(&g.y)
                    .arg(&ldy)
                    .arg(&flags)
                    .launch(LaunchDims {
                        grid_dim: (grid_1d(total, 256).min(4096), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// Unmasked multi-head attention, split over keys into `scratch` when the
    /// query tiles alone would leave the device idle.
    ///
    /// # Safety
    /// Every pointer in `a` and `scratch` must address live device memory
    /// covering the shape; `o` must not alias the inputs.
    pub unsafe fn attention(
        &self,
        stream: &Arc<CudaStream>,
        a: &Attention,
        scratch: Scratch,
    ) -> Result<(), DecisionKernelError> {
        if a.nq == 0 {
            return Ok(());
        }
        if a.nk == 0 {
            return Err(shape("attention over zero keys".into()));
        }
        let func = match a.head_dim {
            32 => &self.attention_32,
            64 => &self.attention_64,
            128 => &self.attention_128,
            d => {
                return Err(shape(format!(
                    "attention head dim {d} (want 32, 64 or 128)"
                )));
            }
        };
        if [a.ldq, a.ldk, a.ldv].iter().any(|ld| !ld.is_multiple_of(4))
            || [a.q, a.k, a.v].iter().any(|p| !p.is_multiple_of(16))
        {
            return Err(shape("attention operands must be float4-aligned".into()));
        }
        let qtiles = a.nq.div_ceil(ATTN_QUERIES);
        let blocks = qtiles * a.heads;
        let fit = scratch.capacity / Self::attention_scratch(a.nq, a.heads, a.head_dim, 1);
        let want = (4 * self.sm_count)
            .div_ceil(blocks)
            .min(a.nk.div_ceil(ATTN_KEYS))
            .min(fit)
            .max(1);
        let chunk = a.nk.div_ceil(want).next_multiple_of(ATTN_KEYS);
        let splits = a.nk.div_ceil(chunk);
        let part = if splits > 1 { scratch.ptr } else { 0u64 };
        let (nq, nk, heads, chunk_i) = (
            i32_of(a.nq, "attention queries")?,
            i32_of(a.nk, "attention keys")?,
            i32_of(a.heads, "attention heads")?,
            i32_of(chunk, "attention chunk")?,
        );
        let scale = 1.0 / (a.head_dim as f32).sqrt();
        let (ldq, ldk, ldv, ldo) = (a.ldq as i64, a.ldk as i64, a.ldv as i64, a.ldo as i64);
        // SAFETY: the caller guarantees the operands; `fit` bounds the
        // partials by the scratch capacity.
        unsafe {
            Cuda::launch(stream, func)
                .arg(&a.q)
                .arg(&ldq)
                .arg(&a.k)
                .arg(&ldk)
                .arg(&a.v)
                .arg(&ldv)
                .arg(&a.o)
                .arg(&ldo)
                .arg(&part)
                .arg(&nq)
                .arg(&nk)
                .arg(&heads)
                .arg(&chunk_i)
                .arg(&scale)
                .launch(LaunchDims {
                    grid_dim: (qtiles as u32, a.heads as u32, splits as u32),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        if splits > 1 {
            let (splits_i, dh) = (splits as i32, a.head_dim as i32);
            // SAFETY: the partials were just written for this shape.
            unsafe {
                Cuda::launch(stream, &self.attention_combine)
                    .arg(&scratch.ptr)
                    .arg(&splits_i)
                    .arg(&nq)
                    .arg(&heads)
                    .arg(&dh)
                    .arg(&a.o)
                    .arg(&ldo)
                    .launch(LaunchDims {
                        grid_dim: (a.nq as u32, a.heads as u32, 1),
                        block_dim: (a.head_dim as u32, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }
}
