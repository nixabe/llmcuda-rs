//! The vision tower's f16 GEMMs on this backend: cuBLASLt, and the kernel
//! for its attention.
//!
//! [`super::vision`] is compiled for more than one backend and names its
//! three contractions through this module; `super::vision` has why they go
//! to the vendor library here. Every shape is validated there before it
//! reaches a call below.

use std::sync::Arc;

use cudarc::cublaslt::{CudaBlasLT, Matmul, MatmulConfig};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, CudaView, CudaViewMut};
use half::f16;

/// What cuBLASLt refuses.
pub(super) type GemmError = cudarc::cublaslt::result::CublasError;

/// The source of [`super::vision_attention`]'s one kernel for heads of
/// `head_dim`, and the query rows of a block of it; `None` where there is no
/// such kernel. The sizes are those of the encoders there are.
pub(super) fn fused_attention(head_dim: usize) -> Option<(String, usize)> {
    // Output of 32 rows fits in a warp's registers up to 96 dimensions.
    let groups = match head_dim {
        64 | 72 | 96 => 2,
        128 => 1,
        _ => return None,
    };
    let source = include_str!("vision_attention.cuh");
    let source = format!("#define VA_D {head_dim}\n#define VA_G {groups}\n{source}");
    Some((source, 8 * 16 * groups))
}

/// A cuBLASLt handle bound to one stream.
pub(super) struct VisionGemm {
    blas: CudaBlasLT,
}

impl VisionGemm {
    pub(super) fn new(_ctx: &Arc<CudaContext>, stream: Arc<CudaStream>) -> Result<Self, GemmError> {
        Ok(Self {
            blas: CudaBlasLT::new(stream)?,
        })
    }

    /// `y = beta * y + x * w^T + bias` over `tokens` rows.
    ///
    /// Row-major views map onto cuBLASLt's column-major world as
    /// `C(out x n) = A^T(out x in) . B(in x n)` with A = w and B = x, both
    /// at their natural leading dimensions.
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
        let cfg = MatmulConfig {
            transa: true,
            transb: false,
            transc: false,
            m: out_dim as u64,
            n: tokens as u64,
            k: in_dim as u64,
            alpha: 1.0,
            lda: in_dim as i64,
            ldb: in_dim as i64,
            beta,
            ldc: out_dim as i64,
            stride_a: None,
            stride_b: None,
            stride_c: None,
            stride_bias: None,
            batch_size: None,
        };
        // SAFETY: the caller's contract.
        unsafe { self.blas.matmul(cfg, w, x, y, bias, None) }
    }

    /// `scores[h][q][k] = scale * Q[q] . K[k]` for `heads` heads.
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
        let cfg = MatmulConfig {
            // C(k_tokens x q_tokens) per head = K^T-of-memory transposed .
            // Q-memory: both operands are the (head_dim x tokens)
            // column-major views their row-major memory naturally is.
            transa: true,
            transb: false,
            transc: false,
            m: tokens as u64,
            n: tokens as u64,
            k: head_dim as u64,
            alpha: scale,
            lda: row_len as i64,
            ldb: row_len as i64,
            beta: 0.0,
            ldc: tokens as i64,
            stride_a: Some(head_dim as i64),
            stride_b: Some(head_dim as i64),
            stride_c: Some((tokens * tokens) as i64),
            stride_bias: None,
            batch_size: Some(heads as i32),
        };
        let q_view = slice_from(buf, q_offset);
        let k_view = slice_from(buf, k_offset);
        // SAFETY: the caller's contract.
        unsafe { self.blas.matmul(cfg, &k_view, &q_view, scores, None, None) }
    }

    /// `out[q] = sum_k probs[h][q][k] * V[k]` for `heads` heads.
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
        let cfg = MatmulConfig {
            // C(head_dim x q_tokens) per head = V-memory (head_dim x k) .
            // probs^T-memory (k x q).
            transa: false,
            transb: false,
            transc: false,
            m: head_dim as u64,
            n: tokens as u64,
            k: tokens as u64,
            alpha: 1.0,
            lda: v_row_len as i64,
            ldb: tokens as i64,
            beta: 0.0,
            ldc: out_row_len as i64,
            stride_a: Some(head_dim as i64),
            stride_b: Some((tokens * tokens) as i64),
            stride_c: Some(head_dim as i64),
            stride_bias: None,
            batch_size: Some(heads as i32),
        };
        let v_view = slice_from(v, v_offset);
        let probs_view = slice_from(probs, 0);
        let mut out_view = slice_from_mut(out, out_offset);
        // SAFETY: the caller's contract.
        unsafe {
            self.blas
                .matmul(cfg, &v_view, &probs_view, &mut out_view, None, None)
        }
    }
}

/// A shared sub-view of a device buffer starting at `offset` elements.
fn slice_from(s: &CudaSlice<f16>, offset: usize) -> CudaView<'_, f16> {
    s.slice(offset..)
}

/// An exclusive sub-view of a device buffer starting at `offset` elements.
fn slice_from_mut(s: &mut CudaSlice<f16>, offset: usize) -> CudaViewMut<'_, f16> {
    s.slice_mut(offset..)
}
