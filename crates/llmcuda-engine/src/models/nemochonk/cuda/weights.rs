//! A matrix in the format its products read, and the products.

use core::mem::ManuallyDrop;
use core::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Element;
use llmcuda_cuda::kernels::hgemm::{HalfWeight, LowBit};
use llmcuda_cuda::kernels::muse::{Act22, MuseWeight};
use llmcuda_cuda::kernels::nemo::{GEMV_MAX_ROWS, NemoWeight, STACK_RUNS, StackRun, StackWeight};
use smallvec::SmallVec;

use super::fp32::Fp32Gemm;
use super::model::NemoModel;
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
            Self::Bf16(..) | Self::F32(_) => return None,
        })
    }

    /// The same for a stack, which takes them all.
    fn in_stack<'a>(&'a self, model: &'a NemoModel) -> StackWeight<'a> {
        match self {
            Self::Q4K(bytes) => StackWeight::Q4K(bytes),
            Self::Iq4Xs(bytes) => StackWeight::Iq4Xs(bytes),
            Self::Bf16(bytes, _) => StackWeight::Bf16(bytes),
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
        matches!(self.format, Format::F32(_))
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
    /// The partial sums of a product split along its contraction.
    pub(super) workspace: &'a Part<f32>,
    pub(super) rows: usize,
}

/// Whether a pass of `rows` contracts on the GEMVs.
pub(super) fn is_narrow(rows: usize) -> bool {
    rows <= GEMV_MAX_ROWS
}

impl Products<'_> {
    /// The buffer a part of the scratch names.
    pub(super) fn get<T: Element>(&self, part: &Part<T>) -> ManuallyDrop<CudaSlice<T>> {
        self.scratch.get(self.stream, part)
    }

    /// `out[r] = x[r] w^T` for the pass's rows.
    pub(super) fn run(&mut self, w: &Matrix, x: &Input, out: &Part<f32>) -> Res<()> {
        let mut out = self.get(out);
        if let Format::F32(values) = &w.format {
            let full = self.get(&x.full);
            return self.float(values, w, &full, &mut out);
        }
        if is_narrow(self.rows) {
            self.narrow(w, x, &mut out)
        } else {
            let half = self.get(&x.half);
            if self.rows >= library::MIN_ROWS && self.halve(w, &half, &mut out)? {
                return Ok(());
            }
            self.wide(w, &half, &mut out)
        }
    }

    /// [`Self::run`] for every matrix that reads `x`, at most
    /// [`STACK_RUNS`] of them: one launch for a narrow pass.
    pub(super) fn run_all(&mut self, x: &Input, all: &[(&Matrix, &Part<f32>)]) -> Res<()> {
        if !is_narrow(self.rows) {
            return all.iter().try_for_each(|(w, out)| self.run(w, x, out));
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
        let (stream, model) = (self.stream, self.model);
        let nemo = &model.nemo_kernels;
        let (r, n, k) = (self.rows, w.rows, w.k);
        match w.format.blocks(model) {
            Some(Blocks::Nemo(w)) => nemo.gemv(stream, w, &x.planes, out, r, n, k).map_err(err),
            Some(Blocks::Muse(w)) => {
                let muse = &model.muse_kernels;
                muse.gemv(stream, w, &x.planes, out, r, n, k).map_err(err)
            }
            None => {
                let Format::Bf16(bytes, _) = &w.format else {
                    unreachable!("fp32 is taken by `run`")
                };
                let full = self.get(&x.full);
                nemo.gemv_bf16(stream, bytes, &full, out, r, n, k)
                    .map_err(err)
            }
        }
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
            let done = match blocks {
                Blocks::Nemo(w) => model.nemo_kernels.half(stream, w, some, to, n, k),
                Blocks::Muse(w) => {
                    let (from, rows) = (some.start, some.len());
                    model.muse_kernels.half(stream, w, from, to, rows, k)
                }
            };
            done.map_err(|e| e.to_string())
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
            Format::F32(_) => unreachable!("taken by `run`"),
        };
        let (r, n, k) = (self.rows, w.rows, w.k);
        let mut workspace = self.get(self.workspace);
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
    fn float(
        &mut self,
        values: &CudaSlice<f32>,
        w: &Matrix,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Res<()> {
        if !is_narrow(self.rows) && self.fp32.takes(w.rows, w.k) {
            return self.fp32.gemm(self.stream, values, x, out, self.rows);
        }
        self.model
            .nemo_kernels
            .gemv_f32(self.stream, values, x, out, self.rows, w.rows, w.k)
            .map_err(err)
    }
}
