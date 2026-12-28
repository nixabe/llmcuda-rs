//! A matrix in the format its products read, and the products.

use core::mem::ManuallyDrop;
use core::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, Collective, Element};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::comm::{RUNS_AHEAD, WireIn, WireOut};
use llmcuda_cuda::kernels::hgemm::{HalfWeight, LowBit};
use llmcuda_cuda::kernels::muse::{Act22, MuseWeight};
use llmcuda_cuda::kernels::nemo::{
    GEMV_MAX_ROWS, NemoWeight, STACK_RUNS, StackRun, StackWeight, TAKEN_RUNS, TakenRun, WiredRun,
};
use smallvec::SmallVec;

use super::fp32::Fp32Gemm;
use super::joint::Joint;
use super::lent::own;
use super::model::NemoModel;
use super::plan::Kept;
use super::scratch::{Layout, Part, Scratch};
use super::{Res, err};
use crate::device::cuda::library::{self, LibraryGemm};

/// A matrix's elements on the device.
pub(super) enum Format {
    /// A codebook format, sorted by field ([`LowBit::planes`]).
    LowBit(LowBit, CudaSlice<u8>),
    /// Q8_0, its codes apart from its binary16 scales.
    Q8_0(CudaSlice<i8>, CudaSlice<u16>),
    /// Q4_K as the file stores it.
    Q4K(CudaSlice<u8>),
    /// IQ4_XS, its indices in sequence order.
    Iq4Xs(CudaSlice<u8>),
    /// bf16, and the power of two that takes it into binary16.
    Bf16(CudaSlice<u8>, i32),
    F32(CudaSlice<f32>),
    /// F32 in the file, but bf16 in every value, and kept as that: half the
    /// bytes to read, and the same products.
    F32As16(CudaSlice<u8>),
}

/// The elements of a matrix of a block format, as the kernels that contract
/// with it alone take them.
#[derive(Clone, Copy)]
enum Blocks<'a> {
    Nemo(NemoWeight<'a>),
    Muse(MuseWeight<'a>),
}

impl Format {
    fn blocks<'a>(&'a self, model: &'a NemoModel) -> Option<Blocks<'a>> {
        Some(match self {
            Self::LowBit(format, bytes) => Blocks::Nemo(NemoWeight::LowBit {
                format: *format,
                bytes,
                codebooks: &model.codebooks,
            }),
            Self::Q8_0(q, scales) => Blocks::Nemo(NemoWeight::Q8_0 { q, scales }),
            Self::Q4K(bytes) => Blocks::Muse(MuseWeight::Q4K(bytes)),
            Self::Iq4Xs(bytes) => Blocks::Muse(MuseWeight::Iq4Xs(bytes)),
            Self::Bf16(..) | Self::F32(_) | Self::F32As16(_) => return None,
        })
    }

    /// The same for a stack, which takes them all.
    pub(super) fn in_stack<'a>(&'a self, model: &'a NemoModel) -> StackWeight<'a> {
        match self {
            Self::Q4K(bytes) => StackWeight::Q4K(bytes),
            Self::Iq4Xs(bytes) => StackWeight::Iq4Xs(bytes),
            Self::Bf16(bytes, _) | Self::F32As16(bytes) => StackWeight::Bf16(bytes),
            Self::F32(values) => StackWeight::F32(values),
            Self::LowBit(..) | Self::Q8_0(..) => match self.blocks(model) {
                Some(Blocks::Nemo(w)) => StackWeight::Nemo(w),
                _ => unreachable!("both are `nemo`'s"),
            },
        }
    }
}

/// A matrix `[rows][k]`.
pub(super) struct Matrix {
    pub(super) format: Format,
    pub(super) rows: usize,
    pub(super) k: usize,
}

impl Matrix {
    /// Whether a wide pass contracts with it in fp32, not binary16.
    pub(super) fn in_fp32(&self) -> bool {
        matches!(self.format, Format::F32(_) | Format::F32As16(_))
    }

    /// Whether a narrow pass meets it with activations in their planes, and
    /// so any card's rows of it alone.
    pub(super) fn is_blocks(&self) -> bool {
        !self.in_fp32() && !matches!(self.format, Format::Bf16(..))
    }

    /// The first of its rows that stay with this card in a pass that another
    /// has the rest of.
    pub(super) fn own(&self) -> usize {
        match self.is_blocks() {
            true => own(self.rows),
            false => self.rows,
        }
    }
}

/// A pass's rows as its products read them: `half` for a wide pass or
/// `planes` for a narrow one, and `full` for the bf16 and fp32 matrices.
pub(super) struct Input {
    pub(super) half: Part<u16>,
    pub(super) full: Part<f32>,
    pub(super) planes: Act22,
}

/// [`Input`] before its planes are allocated: they are a narrow pass's, a
/// few rows, and not worth sharing.
pub(super) struct InputPlan {
    half: Part<u16>,
    full: Part<f32>,
    planes: usize,
}

impl InputPlan {
    /// Room for `rows` rows of `k`, a multiple of 32, in binary16, and
    /// for `floats` of them in fp32: none where no bf16 or fp32 matrix
    /// reads them and the planes are written directly.
    pub(super) fn new(to: &mut Layout, rows: usize, floats: usize, k: usize) -> Self {
        Self {
            half: to.part(rows * k),
            full: to.part(floats * k),
            planes: rows.min(GEMV_MAX_ROWS) * k,
        }
    }

    pub(super) fn make(self, stream: &Arc<CudaStream>) -> Res<Input> {
        Ok(Input {
            half: self.half,
            full: self.full,
            planes: Act22::new(stream, self.planes).map_err(err)?,
        })
    }
}

impl Input {
    /// `planes` from `full`, for a narrow pass.
    pub(super) fn quantize(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        scratch: &Scratch,
        rows: usize,
        k: usize,
    ) -> Res<()> {
        let full = scratch.get(stream, &self.full);
        model
            .nemo_kernels
            .quantize(stream, &full, &mut self.planes, rows, k)
            .map_err(err)
    }
}

/// Most weights that a wide product has in binary16 at a time.
const HALVES: usize = 9216 * 3072;
/// Narrowest side of a matrix that goes through the library: below it are
/// the bf16 matrices, whose products are over before a conversion would be.
const LEAST_SIDE: usize = 768;

/// How a matrix goes through the library: rows, columns, and the stacks of
/// rows it is converted in; `None` for one that does not.
pub(super) fn by_library((rows, k): (usize, usize)) -> Option<(usize, usize, usize)> {
    let parts = (rows * k).div_ceil(HALVES).next_power_of_two();
    (rows.min(k) >= LEAST_SIDE).then_some((rows, k, parts))
}

/// Contracts a pass's rows with matrices, on the products its width takes.
pub(super) struct Products<'a> {
    pub(super) stream: &'a Arc<CudaStream>,
    pub(super) model: &'a NemoModel,
    pub(super) scratch: &'a Scratch,
    pub(super) fp32: &'a mut Fp32Gemm,
    pub(super) library: &'a mut Option<LibraryGemm>,
    /// The pass's, for what a product works in: the partial sums of one split
    /// along its contraction, and this card's part of one that is summed.
    pub(super) parts: &'a Kept,
    pub(super) rows: usize,
    /// The products another card has the rest of, with the first
    /// [`Self::run_all`].
    pub(super) shared: Option<WireIn>,
    /// The other card, where two have half of every layer each.
    pub(super) joint: Option<&'a Joint>,
    /// Of a wide pass's rows the first to contract with, of which there are
    /// `rows` then.
    pub(super) from: usize,
}

/// `out[r] = x[r] w^T` for `rows` rows of a narrow pass, in planes, and a
/// matrix of blocks.
pub(super) fn narrow(
    stream: &Arc<CudaStream>,
    model: &NemoModel,
    w: &Matrix,
    x: &Act22,
    out: &mut CudaSlice<f32>,
    rows: usize,
) -> Res<()> {
    let (n, k) = (w.rows, w.k);
    let done = match w.format.blocks(model) {
        Some(Blocks::Nemo(w)) => model.nemo_kernels.gemv(stream, w, x, out, rows, n, k),
        Some(Blocks::Muse(w)) => model.muse_kernels.gemv(stream, w, x, out, rows, n, k),
        None => return Err(err("a matrix that is not of blocks")),
    };
    done.map_err(err)
}

/// Rows `some` of a matrix of `n` by `k` in binary16, for the library.
fn to_half(
    stream: &Arc<CudaStream>,
    model: &NemoModel,
    blocks: Blocks<'_>,
    some: Range<usize>,
    to: &mut CudaSlice<u16>,
    (n, k): (usize, usize),
) -> Result<(), String> {
    let done = match blocks {
        Blocks::Nemo(w) => model.nemo_kernels.half(stream, w, some, to, n, k),
        Blocks::Muse(w) => {
            let (from, rows) = (some.start, some.len());
            model.muse_kernels.half(stream, w, from, to, rows, k)
        }
    };
    done.map_err(|e| e.to_string())
}

/// Whether a pass of `rows` contracts on the GEMVs.
pub(super) fn is_narrow(rows: usize) -> bool {
    rows <= GEMV_MAX_ROWS
}

impl<'a> Products<'a> {
    /// Of a pass of `rows` on one card, in the pass's memory.
    pub(super) fn new(
        stream: &'a Arc<CudaStream>,
        model: &'a NemoModel,
        scratch: &'a Scratch,
        fp32: &'a mut Fp32Gemm,
        library: &'a mut Option<LibraryGemm>,
        parts: &'a Kept,
        rows: usize,
    ) -> Self {
        Self {
            stream,
            model,
            scratch,
            fp32,
            library,
            parts,
            rows,
            shared: None,
            joint: None,
            from: 0,
        }
    }
}

impl Products<'_> {
    /// The same on another of the card's streams.
    pub(super) fn on<'b>(&'b mut self, stream: &'b Arc<CudaStream>) -> Products<'b> {
        Products {
            stream,
            fp32: &mut *self.fp32,
            library: &mut *self.library,
            ..*self
        }
    }

    /// The buffer a part of the scratch names.
    pub(super) fn get<T: Element>(&self, part: &Part<T>) -> ManuallyDrop<CudaSlice<T>> {
        self.scratch.get(self.stream, part)
    }

    /// `out[r] = x[r] w^T` for the pass's rows.
    pub(super) fn run(&mut self, w: &Matrix, x: &Input, out: &Part<f32>) -> Res<()> {
        let mut out = self.get(&out.past(self.from * w.rows));
        if w.in_fp32() {
            let full = self.get(&x.full.past(self.from * w.k));
            return self.float(w, &full, &mut out);
        }
        if is_narrow(self.rows) {
            self.narrow(w, x, &mut out)
        } else {
            let half = self.get(&x.half.past(self.from * w.k));
            if self.rows >= library::MIN_ROWS && self.halve(w, &half, &mut out)? {
                return Ok(());
            }
            self.wide(w, &half, &mut out)
        }
    }

    /// [`Self::run`] for the last product of a block, with [`Self::sum`]. A
    /// long pass is summed on the way, a run of rows at a time: one goes to
    /// the other card while the next is computed.
    pub(super) fn run_to_sum(&mut self, w: &Matrix, x: &Input, out: &Part<f32>) -> Res<()> {
        if !self.sum_by_runs(w, x, out)? {
            self.run(w, x, out)?;
            self.sum(out, w.rows)?;
        }
        Ok(())
    }

    /// Whether the pass and the matrix are for it, and it is done.
    ///
    /// No more runs than may be sent ahead: this card takes the first when
    /// the last is sent, and is given nothing more before the other has sent
    /// its own.
    fn sum_by_runs(&mut self, w: &Matrix, x: &Input, out: &Part<f32>) -> Res<bool> {
        let rows = self.rows;
        let runs: SmallVec<[Range<usize>; 8]> = library::runs_of(rows).collect();
        let few = rows >= library::RUNS_FROM && runs.len() <= RUNS_AHEAD as usize;
        let Some(joint) = self.joint.filter(|_| few) else {
            return Ok(false);
        };
        let shape = by_library((w.rows, w.k)).filter(|&(.., parts)| parts == 1);
        let (model, stream, n) = (self.model, self.stream, w.rows);
        let (Some(library), Some(blocks), Some(_)) =
            (&mut *self.library, w.format.blocks(model), shape)
        else {
            return Ok(false);
        };
        let get = |part| self.scratch.get(stream, part);
        let (half, mut parts) = (get(&x.half), get(&self.parts.summed));
        let mut out = self.scratch.get(stream, out);
        let comm = &joint.comm;
        library
            .project_runs(
                stream,
                |some, to| to_half(stream, model, blocks, some, to, (n, w.k)),
                &half,
                &mut parts,
                runs.iter().cloned(),
                (n, w.k),
                |parts, some| {
                    let done = comm.send_run(parts, some.start * n, some.len() * n);
                    done.map_err(|e| e.to_string())
                },
            )
            .map_err(err)?;
        for some in runs {
            let at = some.start * n;
            comm.take_run(&parts, at, &mut out, at, some.len() * n)
                .map_err(err)?;
        }
        Ok(true)
    }

    /// Add to a wide pass's rows `out` `[rows][n]` what the other card has
    /// made of its half of the layer, if there is one: both have the sum
    /// then, to the bit. A narrow pass's are added up by what reads them.
    pub(super) fn sum(&self, out: &Part<f32>, n: usize) -> Res<()> {
        match self.joint.filter(|_| !is_narrow(self.rows)) {
            // The products come of binary16 activations and weights.
            Some(joint) => {
                let (mut out, len) = (self.get(out), self.rows * n);
                joint.comm.all_reduce_sum_half(&mut out, 0, len)
            }
            None => Ok(()),
        }
        .map_err(err)
    }

    /// The rows of a wide pass that are this card's to attend with, where
    /// another has the caches too: half of them, the second card's the
    /// second. Of a few rows both do all.
    pub(super) fn own_rows(&self) -> Range<usize> {
        const FEW: usize = 64;
        let half = self.rows.div_ceil(2);
        match self.joint {
            Some(joint) if self.rows > FEW => match joint.comm.rank() {
                0 => 0..half,
                _ => half..self.rows,
            },
            _ => 0..self.rows,
        }
    }

    /// The rows of a wide pass that are this card's to do for both, and those
    /// it has from the other, where another works on the pass and as many
    /// rows of `bytes` each can be sent at once. Of either as many as whole
    /// sixteens of bytes need, which may be one more than there are.
    pub(super) fn rows_to_send(&self, bytes: usize) -> Option<[Range<usize>; 2]> {
        const FEW: usize = 256;
        let rows = self.rows;
        let joint = self.joint.filter(|_| rows > FEW)?;
        let half = rows.div_ceil(2).next_multiple_of(8);
        let parts = [0..half, half..rows.next_multiple_of(2)];
        let room = size_of::<u16>() * joint.comm.run_room();
        (half * bytes <= room).then(|| {
            let [first, second] = parts;
            match joint.comm.rank() {
                0 => [first, second],
                _ => [second, first],
            }
        })
    }

    /// [`Self::run`] for every matrix that reads `x`, at most
    /// [`STACK_RUNS`] of them: one launch for a narrow pass.
    pub(super) fn run_all(&mut self, x: &Input, all: &[(&Matrix, &Part<f32>)]) -> Res<()> {
        if !is_narrow(self.rows) {
            return all.iter().try_for_each(|(w, out)| self.run(w, x, out));
        }
        if let Some(rest) = self.shared.take() {
            return self.run_shared(x, all, rest, WireOut::NONE);
        }
        let Some((first, _)) = all.first() else {
            return Ok(());
        };
        let (stream, model, k) = (self.stream, self.model, first.k);
        if all.iter().any(|(w, _)| w.k != k) {
            return Err(err("matrices of one input"));
        }
        let mut outs: SmallVec<[_; STACK_RUNS]> = all.iter().map(|(_, o)| self.get(o)).collect();
        let mut runs: SmallVec<[_; STACK_RUNS]> = all
            .iter()
            .zip(&mut outs)
            .map(|((w, _), out)| StackRun {
                w: w.format.in_stack(model),
                out,
                rows: w.rows,
            })
            .collect();
        let full = self.get(&x.full);
        model
            .nemo_kernels
            .stack(stream, &x.planes, &full, &mut runs, self.rows, k)
            .map_err(err)
    }

    fn narrow(&self, w: &Matrix, x: &Input, out: &mut CudaSlice<f32>) -> Res<()> {
        let Format::Bf16(bytes, _) = &w.format else {
            return narrow(self.stream, self.model, w, &x.planes, out, self.rows);
        };
        let full = self.get(&x.full);
        let (r, n, k) = (self.rows, w.rows, w.k);
        self.model
            .nemo_kernels
            .gemv_bf16(self.stream, bytes, &full, out, r, n, k)
            .map_err(err)
    }

    /// The products of a narrow pass that another card has the rest of, whose
    /// rows come from there with `rest`, those of one matrix behind
    /// another's. This card's go to it too if it has to have them, `to`.
    pub(super) fn run_shared(
        &self,
        x: &Input,
        all: &[(&Matrix, &Part<f32>)],
        rest: WireIn,
        to: WireOut,
    ) -> Res<()> {
        let (stream, model, k) = (self.stream, self.model, all[0].0.k);
        let mut runs: SmallVec<[WiredRun<'_>; STACK_RUNS]> = SmallVec::new();
        let mut taken: SmallVec<[TakenRun; TAKEN_RUNS]> = SmallVec::new();
        let (mut left, mut at) = (0, 0);
        for &(w, out) in all {
            let (own, out) = (w.own(), self.get(out));
            if w.k != k || out.len() < self.rows * w.rows {
                return Err(err("matrices of one input, and room for their products"));
            }
            let out = Cuda::address(&*out, stream).raw();
            runs.push(WiredRun {
                w: w.format.in_stack(model),
                rows: w.rows,
                some: own,
                out,
                apart: w.rows,
                to: if to == WireOut::NONE {
                    to
                } else {
                    to.past(left)
                },
            });
            left += self.rows * own;
            if own < w.rows {
                taken.push(TakenRun {
                    from: rest.past(at),
                    rows: w.rows - own,
                    out: out + (own * size_of::<f32>()) as u64,
                    apart: w.rows,
                });
                at += self.rows * (w.rows - own);
            }
        }
        let full = self.get(&x.full);
        // SAFETY: every output has a pass's rows, checked above, and nothing
        // else uses the scratch it is in; the other card leaves the rows this
        // one does not contract with, in this order.
        unsafe {
            (model.nemo_kernels).stack_wired(
                stream,
                &x.planes,
                Some(&full),
                &runs,
                &taken,
                self.rows,
                k,
            )
        }
        .map_err(err)
    }

    /// The product through the library, the matrix turned into binary16 on
    /// the way, if it is one of its and the pass has it: whether it was.
    fn halve(&mut self, w: &Matrix, x: &CudaSlice<u16>, out: &mut CudaSlice<f32>) -> Res<bool> {
        let (stream, model) = (self.stream, self.model);
        let (Some(library), Some(blocks), Some((n, k, parts))) = (
            &mut *self.library,
            w.format.blocks(model),
            by_library((w.rows, w.k)),
        ) else {
            return Ok(false);
        };
        let half = |some: Range<usize>, to: &mut CudaSlice<u16>| {
            to_half(stream, model, blocks, some, to, (n, k))
        };
        let done = library.project(stream, half, parts, x, out, self.rows, n, k);
        done.map(|()| true).map_err(err)
    }

    fn wide(&mut self, w: &Matrix, x: &CudaSlice<u16>, out: &mut CudaSlice<f32>) -> Res<()> {
        let weight = match &w.format {
            Format::LowBit(format, bytes) => HalfWeight::LowBit {
                format: *format,
                bytes,
                codebooks: &self.model.codebooks,
            },
            Format::Q8_0(q, scales) => HalfWeight::Q8_0 { q, scales },
            Format::Q4K(bytes) => HalfWeight::Q4K { bytes },
            Format::Iq4Xs(bytes) => HalfWeight::Iq4Xs { bytes },
            Format::Bf16(bytes, exponent) => HalfWeight::Bf16 {
                bytes,
                exponent: *exponent,
            },
            Format::F32(_) | Format::F32As16(_) => unreachable!("taken by `run`"),
        };
        let (r, n, k) = (self.rows, w.rows, w.k);
        let mut workspace = self.get(&self.parts.workspace);
        self.model
            .hgemm
            .gemm(
                self.stream,
                weight,
                x,
                out,
                Some(&mut workspace),
                r,
                n,
                k,
                n,
                false,
            )
            .map_err(err)
    }

    /// An fp32 matrix, on the library where the pass and the matrix are
    /// wide enough for it to matter.
    fn float(&mut self, w: &Matrix, x: &CudaSlice<f32>, out: &mut CudaSlice<f32>) -> Res<()> {
        let (stream, k, rows) = (self.stream, &self.model.nemo_kernels, self.rows);
        let library = !is_narrow(rows) && self.fp32.takes(w.rows, w.k);
        let done = match &w.format {
            Format::F32(values) if library => {
                return self.fp32.gemm(stream, Some(values), x, out, rows);
            }
            Format::F32As16(bytes) if library => {
                let widened = self.fp32.widened();
                k.widen(stream, bytes, widened, w.rows * w.k).map_err(err)?;
                return self.fp32.gemm(stream, None, x, out, rows);
            }
            Format::F32(values) => k.gemv_f32(stream, values, x, out, rows, w.rows, w.k),
            Format::F32As16(bytes) => k.gemv_bf16(stream, bytes, x, out, rows, w.rows, w.k),
            _ => unreachable!("`run` asked"),
        };
        done.map_err(err)
    }
}
