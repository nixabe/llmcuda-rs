//! A wide prefill piece's projections through the vendor library GEMM.
//!
//! `hgemm` turns each weight tile into binary16 inside its own tensor-core
//! loop. cuBLASLt contracts binary16 weights faster than that loop does, by
//! more than turning a whole matrix into binary16 first costs
//! (`docs/BENCHMARKS.md`, WHY). So a piece of at least [`MIN_ROWS`] rows has
//! each weight turned into binary16 in one scratch — by the model, whose
//! format it is, to the values `hgemm` stages, bit for bit — and contracted
//! there: fp16 operands, fp32 sums and output, as `hgemm`'s.
//!
//! The scratch holds the largest matrix, or a part of it for one that goes
//! through in several stacks of its rows. Every plan is made ahead, for
//! every width a piece is padded to — a multiple of [`PAD`] rows, the rows
//! past the piece computed and never read — so nothing is planned or
//! allocated while a pass runs. The library chooses its summation order by
//! shape, so a row's sums depend on the width it is padded to; a prompt cut
//! into the same pieces gives the same bits.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, DType, Gemm, GemmOperand, GemmSpec};
use llmcuda_cuda::Cuda;

/// Its errors are the driver's and the library's, or a shape that was not
/// planned, all for the log.
type Res<T> = Result<T, String>;

fn err(e: impl core::fmt::Display) -> String {
    e.to_string()
}

/// Rows a piece is padded to a multiple of.
const PAD: usize = 64;
/// Fewest rows a piece takes the library for; a narrower one stays with
/// `hgemm`.
pub(crate) const MIN_ROWS: usize = 512;
/// Scratch offered to the library.
const WORKSPACE_BYTES: usize = 4 << 20;

/// A projection: rows of the matrix one call contracts, its contraction,
/// and the output's row stride.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Shape {
    rows: usize,
    k: usize,
    ldc: usize,
}

type Plan = <Cuda as Gemm>::GemmPlan;

/// The library, its binary16 scratch, and its plans.
pub(crate) struct LibraryGemm {
    lt: <Cuda as Gemm>::GemmLibrary,
    w16: CudaSlice<u16>,
    plans: HashMap<(Shape, usize), Plan>,
    width: usize,
}

impl LibraryGemm {
    /// For pieces of up to `width` rows through `projections`, each `(rows,
    /// k, parts)`: a matrix `[rows][k]` contracted as `parts` equal
    /// stacks of rows. `None` when no piece is wide enough to take it.
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        width: usize,
        projections: &[(usize, usize, usize)],
    ) -> Res<Option<Self>> {
        if width < MIN_ROWS {
            return Ok(None);
        }
        let lt = Cuda::gemm_library(stream, WORKSPACE_BYTES).map_err(err)?;
        let mut widths: Vec<usize> = (MIN_ROWS.next_multiple_of(PAD)..=width)
            .step_by(PAD)
            .collect();
        if !width.is_multiple_of(PAD) {
            widths.push(width);
        }
        let mut plans = HashMap::new();
        let mut scratch = 0;
        for &(rows, k, parts) in projections {
            if !rows.is_multiple_of(parts) {
                return Err(err(format!("{rows} rows in {parts} equal parts")));
            }
            let shape = Shape {
                rows: rows / parts,
                k,
                ldc: rows,
            };
            scratch = scratch.max(shape.rows * k);
            for &t in &widths {
                if plans.contains_key(&(shape, t)) {
                    continue;
                }
                // The binary16 weight `[rows][k]` row-major is a
                // column-major k x rows matrix: transposed, the left
                // operand. The activations `[t][k]` are k x t the same
                // way, and the rows x t product in column-major order is
                // `out[t][..rows]`, rows `ldc` apart.
                let spec = GemmSpec {
                    m: shape.rows,
                    n: t,
                    k,
                    a: GemmOperand::dense(DType::F16, true, k),
                    b: GemmOperand::dense(DType::F16, false, k),
                    c_dtype: DType::F32,
                    c_leading_dim: rows,
                    alpha: 1.0,
                    beta: 0.0,
                };
                plans.insert((shape, t), Cuda::gemm_plan(&lt, &spec).map_err(err)?);
            }
        }
        let w16 = Cuda::alloc_zeros::<u16>(stream, scratch).map_err(err)?;
        Ok(Some(Self {
            lt,
            w16,
            plans,
            width,
        }))
    }

    /// Device bytes [`Self::new`] takes for these.
    pub(crate) fn bytes(width: usize, projections: &[(usize, usize, usize)]) -> usize {
        let of = |&(rows, k, parts): &(usize, usize, usize)| 2 * rows / parts * k;
        match projections.iter().map(of).max() {
            Some(scratch) if width >= MIN_ROWS => scratch + WORKSPACE_BYTES,
            _ => 0,
        }
    }

    /// `out[t][..rows] = x[t] w^T` for a piece of `n` rows (at least
    /// [`MIN_ROWS`]), `w` `[rows][k]` in `parts` stacks, as planned.
    /// `half` submits the turning of some of `w`'s rows into binary16, one
    /// after another from the start of the slice it is given. The rows past
    /// `n` up to the padded width are computed too, from whatever `x` holds
    /// there: `x` and `out` must reach them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project(
        &mut self,
        stream: &Arc<CudaStream>,
        mut half: impl FnMut(Range<usize>, &mut CudaSlice<u16>) -> Res<()>,
        parts: usize,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        n: usize,
        rows: usize,
        k: usize,
    ) -> Res<()> {
        let t = n.next_multiple_of(PAD).min(self.width);
        if n < MIN_ROWS || n > self.width || x.len() < t * k || out.len() < t * rows {
            return Err(err(format!(
                "a library projection of {n} rows padded to {t}: x {} out {}",
                x.len(),
                out.len()
            )));
        }
        let shape = Shape {
            rows: rows / parts,
            k,
            ldc: rows,
        };
        let Self { lt, w16, plans, .. } = self;
        let plan = plans
            .get(&(shape, t))
            .ok_or_else(|| err(format!("no plan for {shape:?} at {t} rows")))?;
        for part in 0..parts {
            half(part * shape.rows..(part + 1) * shape.rows, w16)?;
            let a = Cuda::address(&*w16, stream);
            let b = Cuda::address(x, stream);
            let c = Cuda::address(&*out, stream).element::<f32>(part * shape.rows);
            // SAFETY: `w16` holds `shape.rows * k` binary16 (it was made for
            // the largest), `x` at least `t * k` and `out` `t * rows` from
            // its start (checked above), so the part's columns from
            // `part * shape.rows` stay inside it at row stride `rows`. The
            // plan was made for exactly these three layouts. All three are
            // borrowed until this returns and free only after the stream
            // drains.
            unsafe { Cuda::gemm(lt, plan, stream, a, b, c) }.map_err(err)?;
        }
        Ok(())
    }
}
