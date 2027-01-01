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
/// Fewest rows of a pass that is worth cutting into runs.
pub(crate) const RUNS_FROM: usize = 2 * MIN_ROWS;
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

/// A matrix `[rows][k]` for the library: kept in binary16, or turned into it
/// for this product by a launch that writes some of its rows, one after
/// another, from the start of the slice it is given.
pub(crate) enum Halves<'a, F> {
    Kept(&'a CudaSlice<u16>),
    Made(F),
}

/// The library, its binary16 scratch, and its plans.
pub(crate) struct LibraryGemm {
    lt: <Cuda as Gemm>::GemmLibrary,
    w16: CudaSlice<u16>,
    plans: HashMap<(Shape, usize), Plan>,
    /// Whole matrices by runs of a pass's rows, to binary16: rows, columns
    /// and the run's own.
    runs: HashMap<[usize; 3], Plan>,
    width: usize,
}

/// Rows a buffer needs for a pass of `rows`: the padded ones are computed
/// too.
pub(crate) fn padded(rows: usize) -> usize {
    rows.next_multiple_of(PAD)
}

/// [`padded`] of a pass whose rows two cards divide. What a card does of its
/// own is padded from where those begin, which for the second is the middle: of
/// so many rows either half is whole tiles.
pub(crate) fn padded_halves(rows: usize) -> usize {
    rows.next_multiple_of(2 * PAD)
}

/// Rows of the runs a pass of `n` is cut into, and how many are no fewer
/// than [`MIN_ROWS`] each but for the last, which may have some less.
fn run_rows(n: usize) -> usize {
    let runs = (n / MIN_ROWS).max(1);
    n.div_ceil(runs).next_multiple_of(PAD)
}

/// The runs of a pass of `n` rows, which are the same for every such pass.
pub(crate) fn runs_of(n: usize) -> impl DoubleEndedIterator<Item = Range<usize>> {
    let each = run_rows(n);
    let runs = (0..n.div_ceil(each)).map(move |i| i * each);
    runs.map(move |from| from..n.min(from + each))
}

/// The most rows of a run of a pass of up to `width`, or none where no pass
/// is long enough for two.
pub(crate) fn most_run_rows(width: usize) -> usize {
    match width >= RUNS_FROM {
        true => 3 * MIN_ROWS / 2,
        false => 0,
    }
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
            runs: HashMap::new(),
            width,
        }))
    }

    /// Plan [`Self::project_runs`] for whole matrices of these rows and
    /// columns, of those [`Self::new`] was given.
    pub(crate) fn plan_runs(&mut self, projections: &[(usize, usize)]) -> Res<()> {
        for &(rows, k) in projections {
            for t in (PAD..=most_run_rows(self.width)).step_by(PAD) {
                let spec = GemmSpec {
                    m: rows,
                    n: t,
                    k,
                    a: GemmOperand::dense(DType::F16, true, k),
                    b: GemmOperand::dense(DType::F16, false, k),
                    c_dtype: DType::F16,
                    c_leading_dim: rows,
                    alpha: 1.0,
                    beta: 0.0,
                };
                let plan = Cuda::gemm_plan(&self.lt, &spec).map_err(err)?;
                self.runs.insert([rows, k, t], plan);
            }
        }
        Ok(())
    }

    /// As [`Self::project`] of a whole matrix, to binary16 and a run of the
    /// pass's rows at a time: `done` is told of each once it is submitted.
    /// `each` are those of [`runs_of`] the pass's rows, in any order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project_runs(
        &mut self,
        stream: &Arc<CudaStream>,
        w: Halves<'_, impl FnOnce(Range<usize>, &mut CudaSlice<u16>) -> Res<()>>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        each: impl IntoIterator<Item = Range<usize>>,
        (rows, k): (usize, usize),
        mut done: impl FnMut(&CudaSlice<u16>, Range<usize>) -> Res<()>,
    ) -> Res<()> {
        let Self { lt, w16, runs, .. } = self;
        let w = match w {
            Halves::Kept(w) if w.len() < rows * k => return Err("a part of a matrix".into()),
            Halves::Kept(w) => w,
            Halves::Made(half) => {
                half(0..rows, w16)?;
                &*w16
            }
        };
        for run in each {
            let (from, t) = (run.start, run.len().next_multiple_of(PAD));
            if x.len() < (from + t) * k || out.len() < (from + t) * rows {
                return Err(format!(
                    "rows {run:?} padded to {t}: x {} out {}",
                    x.len(),
                    out.len()
                ));
            }
            let plan = runs.get(&[rows, k, t]);
            let plan = plan.ok_or_else(|| format!("no plan for {rows} by {k} at {t} rows"))?;
            let a = Cuda::address(w, stream);
            let b = Cuda::address(x, stream).element::<u16>(from * k);
            let c = Cuda::address(&*out, stream).element::<u16>(from * rows);
            // SAFETY: as `project`'s, of the run's rows, which were checked
            // above to be in both buffers with their padding.
            unsafe { Cuda::gemm(lt, plan, stream, a, b, c) }.map_err(err)?;
            done(out, run)?;
        }
        Ok(())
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
    /// [`MIN_ROWS`]), `w` `[rows][k]` in `parts` stacks, as planned. The rows
    /// past `n` up to the padded width are computed too, from whatever `x`
    /// holds there: `x` and `out` must reach them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project(
        &mut self,
        stream: &Arc<CudaStream>,
        mut w: Halves<'_, impl FnMut(Range<usize>, &mut CudaSlice<u16>) -> Res<()>>,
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
            let some = part * shape.rows..(part + 1) * shape.rows;
            let a = match &mut w {
                Halves::Kept(w) if w.len() < rows * k => return Err("a part of a matrix".into()),
                Halves::Kept(w) => Cuda::address(*w, stream).element::<u16>(some.start * k),
                Halves::Made(half) => {
                    half(some, w16)?;
                    Cuda::address(&*w16, stream)
                }
            };
            let b = Cuda::address(x, stream);
            let c = Cuda::address(&*out, stream).element::<f32>(part * shape.rows);
            // SAFETY: `w16` holds `shape.rows * k` binary16 (it was made for
            // the largest), as a kept matrix does from this part on, `x` at
            // least `t * k` and `out` `t * rows` from its start (checked
            // above), so the part's columns from
            // `part * shape.rows` stay inside it at row stride `rows`. The
            // plan was made for exactly these three layouts. All three are
            // borrowed until this returns and free only after the stream
            // drains.
            unsafe { Cuda::gemm(lt, plan, stream, a, b, c) }.map_err(err)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever the widest pass is, two cards that divide it or a shorter one
    /// have room for what each does of its own rows, tiles and all, and for as
    /// many rows of each. They cut it in the middle or at the next eight rows.
    #[test]
    fn either_half_of_a_pass_has_room_for_whole_tiles() {
        for width in 1..=2200 {
            let room = padded_halves(width);
            assert!(room >= padded(width));
            for rows in 1..=width {
                let middle = rows.div_ceil(2);
                assert!(2 * middle <= room, "{rows} rows of {width}");
                for cut in [middle, middle.next_multiple_of(8).min(rows)] {
                    let ends = [padded(cut), cut + padded(rows - cut)];
                    assert!(
                        ends.iter().all(|&end| end <= room),
                        "{rows} rows of {width} cut at {cut}"
                    );
                }
            }
        }
        // The server's own: no byte more than it takes.
        assert_eq!(padded_halves(2048), 2048);
    }
}
