//! The vision tower's f16 GEMMs on this backend: one kernel on the wave
//! matrix multiply, launched three ways.
//!
//! The shared launcher ([`super::vision`]) names its contractions through
//! this module. On CUDA they go to the vendor library; here there is none,
//! and `native/vision_gemm.h` is a binary16 GEMM over strided operands that
//! each of the three is a choice of strides for. Every shape is validated
//! by the launcher before it reaches a call below.

use std::sync::Arc;

use half::f16;
use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, LaunchDims, PushArg};

use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError};

/// What a GEMM launch refuses: the driver's error, under a name of its own
/// so the launcher can tell it from the driver errors of its other kernels.
#[derive(Debug)]
pub struct GemmError(pub DriverError);

/// The source of an attention in one kernel, which this backend has for no
/// size of head: it runs the three steps.
pub(super) fn fused_attention(_head_dim: usize) -> Option<(String, usize)> {
    None
}

/// The GEMM entry points, bound to one stream.
pub(super) struct VisionGemm {
    stream: Arc<CudaStream>,
    /// `b` contracted along its stored rows.
    rows: CudaFunction,
    /// `b` contracted across them.
    cols: CudaFunction,
}

/// Output rows and columns one block covers.
const TILE: usize = 32;

/// One launch of the kernel: `c[z][m][n] = alpha * sum_k a[z][m][k] *
/// b[z][n][k] + beta * c[z][m][n] + bias[n]`, strides in elements.
struct Call {
    a: DeviceAddress,
    b: DeviceAddress,
    c: DeviceAddress,
    bias: DeviceAddress,
    m: usize,
    n: usize,
    k: usize,
    batch: usize,
    a_row: usize,
    a_batch: usize,
    b_row: usize,
    b_col: usize,
    b_batch: usize,
    c_row: usize,
    c_batch: usize,
    alpha: f32,
    beta: f32,
}

impl VisionGemm {
    pub(super) fn new(ctx: &Arc<CudaContext>, stream: Arc<CudaStream>) -> Result<Self, GemmError> {
        let image = Cuda::compile(ctx, super::VISION_GEMM_SRC, "vision gemm")
            .map_err(|why| GemmError(DriverError::Kernels(why)))?;
        let module = Cuda::load(ctx, &image).map_err(GemmError)?;
        Ok(Self {
            rows: Cuda::kernel(&module, "vis_gemm_rows").map_err(GemmError)?,
            cols: Cuda::kernel(&module, "vis_gemm_cols").map_err(GemmError)?,
            stream,
        })
    }

    /// # Safety
    /// Every element the strides and counts of `call` reach is inside the
    /// buffer its address came from, and `c` overlaps neither operand.
    unsafe fn launch(&self, kernel: &CudaFunction, call: &Call) -> Result<(), GemmError> {
        let (m, n, k) = (call.m as i32, call.n as i32, call.k as i32);
        let strides = [
            call.a_row as i64,
            call.a_batch as i64,
            call.b_row as i64,
            call.b_col as i64,
            call.b_batch as i64,
            call.c_row as i64,
            call.c_batch as i64,
        ];
        let mut launch = Cuda::launch(&self.stream, kernel);
        launch
            .arg(&call.a)
            .arg(&call.b)
            .arg(&call.c)
            .arg(&call.bias)
            .arg(&m)
            .arg(&n)
            .arg(&k);
        for stride in &strides {
            launch.arg(stride);
        }
        launch.arg(&call.alpha).arg(&call.beta);
        let dims = LaunchDims {
            grid_dim: (
                call.n.div_ceil(TILE) as u32,
                call.m.div_ceil(TILE) as u32,
                call.batch as u32,
            ),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: sixteen arguments in the kernel's order and types; what
        // they address is the caller's contract.
        unsafe { launch.launch(dims) }.map_err(GemmError)
    }

    /// `y = beta * y + x * w^T + bias` over `tokens` rows.
    ///
    /// # Safety
    /// `w` covers `out_dim * in_dim`, `x` at least `tokens * in_dim`, `y`
    /// at least `tokens * out_dim`, and a bias `out_dim`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn proj(
        &self,
        x: &CudaSlice<f16>,
        w: &CudaSlice<f16>,
        bias: Option<&CudaSlice<f16>>,
        y: &mut CudaSlice<f16>,
        tokens: usize,
        in_dim: usize,
        out_dim: usize,
        beta: f32,
    ) -> Result<(), GemmError> {
        let call = Call {
            a: Cuda::address(x, &self.stream),
            b: Cuda::address(w, &self.stream),
            c: Cuda::address(y, &self.stream),
            bias: bias.map_or(DeviceAddress::from_raw(0), |b| {
                Cuda::address(b, &self.stream)
            }),
            m: tokens,
            n: out_dim,
            k: in_dim,
            batch: 1,
            a_row: in_dim,
            a_batch: 0,
            b_row: in_dim,
            b_col: 1,
            b_batch: 0,
            c_row: out_dim,
            c_batch: 0,
            alpha: 1.0,
            beta,
        };
        // SAFETY: the caller's contract.
        unsafe { self.launch(&self.rows, &call) }
    }

    /// `scores[h][q][k] = scale * Q[q] . K[k]` for `heads` heads, a head's
    /// slice of a token's row `head_dim` after the one before.
    ///
    /// # Safety
    /// `buf` covers `(tokens - 1) * row_len + max(q_offset, k_offset) +
    /// heads * head_dim` and `scores` `heads * tokens * tokens`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn attn_scores(
        &self,
        buf: &CudaSlice<f16>,
        q_offset: usize,
        k_offset: usize,
        scores: &mut CudaSlice<f16>,
        tokens: usize,
        row_len: usize,
        head_dim: usize,
        heads: usize,
        scale: f32,
    ) -> Result<(), GemmError> {
        let base = Cuda::address(buf, &self.stream);
        let call = Call {
            a: base.element::<f16>(q_offset),
            b: base.element::<f16>(k_offset),
            c: Cuda::address(scores, &self.stream),
            bias: DeviceAddress::from_raw(0),
            m: tokens,
            n: tokens,
            k: head_dim,
            batch: heads,
            a_row: row_len,
            a_batch: head_dim,
            b_row: row_len,
            b_col: 1,
            b_batch: head_dim,
            c_row: tokens,
            c_batch: tokens * tokens,
            alpha: scale,
            beta: 0.0,
        };
        // SAFETY: the caller's contract.
        unsafe { self.launch(&self.rows, &call) }
    }

    /// `out[q] = sum_k probs[h][q][k] * V[k]` for `heads` heads. The
    /// contraction runs down the value rows, across the axis they are
    /// stored along, so this is the gathering entry point.
    ///
    /// # Safety
    /// `probs` covers `heads * tokens * tokens`, `v` `(tokens - 1) *
    /// v_row_len + v_offset + heads * head_dim` and `out` `(tokens - 1) *
    /// out_row_len + out_offset + heads * head_dim`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn attn_output(
        &self,
        probs: &CudaSlice<f16>,
        v: &CudaSlice<f16>,
        v_offset: usize,
        out: &mut CudaSlice<f16>,
        out_offset: usize,
        tokens: usize,
        v_row_len: usize,
        out_row_len: usize,
        head_dim: usize,
        heads: usize,
    ) -> Result<(), GemmError> {
        let call = Call {
            a: Cuda::address(probs, &self.stream),
            b: Cuda::address(v, &self.stream).element::<f16>(v_offset),
            c: Cuda::address(out, &self.stream).element::<f16>(out_offset),
            bias: DeviceAddress::from_raw(0),
            m: tokens,
            n: head_dim,
            k: tokens,
            batch: heads,
            a_row: tokens,
            a_batch: tokens * tokens,
            b_row: 1,
            b_col: v_row_len,
            b_batch: head_dim,
            c_row: out_row_len,
            c_batch: head_dim,
            alpha: 1.0,
            beta: 0.0,
        };
        // SAFETY: the caller's contract.
        unsafe { self.launch(&self.cols, &call) }
    }
}
