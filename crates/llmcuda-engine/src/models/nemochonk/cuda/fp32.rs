//! The router's product for a wide pass: fp32 by fp32, through the vendor
//! library.
//!
//! The router's logits pick experts, so its weights are taken as the file has
//! them rather than rounded to binary16 for the tensor cores.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, DType, Gemm, GemmOperand, GemmSpec};
use llmcuda_cuda::Cuda;

use super::{Res, err};

/// Rows a pass is padded to a multiple of: one plan each.
const PAD: usize = 64;
const WORKSPACE_BYTES: usize = 4 << 20;

/// Contracts `[t][k]` rows with one shape of matrix, `[rows][k]`.
pub(super) struct Fp32Gemm {
    library: <Cuda as Gemm>::GemmLibrary,
    /// By padded width, from [`PAD`] up.
    plans: Vec<<Cuda as Gemm>::GemmPlan>,
    rows: usize,
    k: usize,
    /// Such a matrix, of those that are kept in bf16.
    widened: CudaSlice<f32>,
}

impl Fp32Gemm {
    /// Plans for every pass of up to `width` rows, made here so that a pass
    /// makes none.
    pub(super) fn new(stream: &Arc<CudaStream>, width: usize, rows: usize, k: usize) -> Res<Self> {
        let library = Cuda::gemm_library(stream, WORKSPACE_BYTES).map_err(err)?;
        let plans = (1..=width.div_ceil(PAD))
            .map(|i| {
                // Row-major `[rows][k]` is column-major k x rows, so the
                // weight is the transposed left operand and `out` comes out
                // `[t][rows]`.
                let spec = GemmSpec {
                    m: rows,
                    n: i * PAD,
                    k,
                    a: GemmOperand::dense(DType::F32, true, k),
                    b: GemmOperand::dense(DType::F32, false, k),
                    c_dtype: DType::F32,
                    c_leading_dim: rows,
                    alpha: 1.0,
                    beta: 0.0,
                };
                Cuda::gemm_plan(&library, &spec).map_err(err)
            })
            .collect::<Res<_>>()?;
        Ok(Self {
            library,
            plans,
            rows,
            k,
            widened: Cuda::alloc_zeros(stream, rows * k).map_err(err)?,
        })
    }

    /// Rows a buffer needs for a pass of `rows`: the padded rows are
    /// computed too.
    pub(super) fn padded(rows: usize) -> usize {
        rows.next_multiple_of(PAD)
    }

    pub(super) fn takes(&self, rows: usize, k: usize) -> bool {
        (self.rows, self.k) == (rows, k)
    }

    /// Room for a matrix, for [`Self::gemm`] to take.
    pub(super) fn widened(&mut self) -> &mut CudaSlice<f32> {
        &mut self.widened
    }

    /// `out[t] = x[t] w^T` for `t` rows, with the matrix in
    /// [`Self::widened`] if there is no `w`.
    pub(super) fn gemm(
        &mut self,
        stream: &Arc<CudaStream>,
        w: Option<&CudaSlice<f32>>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        t: usize,
    ) -> Res<()> {
        let w = w.unwrap_or(&self.widened);
        let padded = Self::padded(t);
        let short = w.len() < self.rows * self.k
            || x.len() < padded * self.k
            || out.len() < padded * self.rows;
        let plan = self.plans.get(t.div_ceil(PAD).wrapping_sub(1));
        let (Some(plan), false) = (plan, short) else {
            return Err(err(format!("an fp32 product of {t} rows was not planned")));
        };
        let (a, b, c) = (
            Cuda::address(w, stream),
            Cuda::address(x, stream),
            Cuda::address(&*out, stream),
        );
        // SAFETY: the plan is for `[rows][k]` by `[padded][k]` into
        // `[padded][rows]`, dense, which the three buffers hold as checked
        // above; they are borrowed to here, and freed only after the stream
        // drains.
        unsafe { Cuda::gemm(&mut self.library, plan, stream, a, b, c) }.map_err(err)
    }
}
