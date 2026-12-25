//! A matrix in the format its products read, and the products.

use core::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Element;
use llmcuda_cuda::kernels::hgemm::{HalfWeight, LowBit};
use llmcuda_cuda::kernels::muse::{Act22, MuseWeight};
use llmcuda_cuda::kernels::nemo::{GEMV_MAX_ROWS, NemoWeight};

use super::fp32::Fp32Gemm;
use super::model::NemoModel;
use super::scratch::{Layout, Part, Scratch};
use super::{Res, err};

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

/// A matrix `[rows][k]`.
pub(super) struct Matrix {
    pub(super) format: Format,
    pub(super) rows: usize,
    pub(super) k: usize,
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

/// Contracts a pass's rows with matrices, on the products its width takes.
pub(super) struct Products<'a> {
    pub(super) stream: &'a Arc<CudaStream>,
    pub(super) model: &'a NemoModel,
    pub(super) scratch: &'a Scratch,
    pub(super) fp32: &'a mut Fp32Gemm,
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
            self.wide(w, &half, &mut out)
        }
    }

    fn narrow(&self, w: &Matrix, x: &Input, out: &mut CudaSlice<f32>) -> Res<()> {
        let (stream, nemo) = (self.stream, &self.model.nemo_kernels);
        let (r, n, k) = (self.rows, w.rows, w.k);
        let low = match &w.format {
            Format::LowBit(format, bytes) => NemoWeight::LowBit {
                format: *format,
                bytes,
                codebooks: &self.model.codebooks,
            },
            Format::Q8_0(q, scales) => NemoWeight::Q8_0 { q, scales },
            Format::Q4K(bytes) | Format::Iq4Xs(bytes) => {
                let weight = if matches!(w.format, Format::Q4K(_)) {
                    MuseWeight::Q4K(bytes)
                } else {
                    MuseWeight::Iq4Xs(bytes)
                };
                let muse = &self.model.muse_kernels;
                return muse
                    .gemv(stream, weight, &x.planes, out, r, n, k)
                    .map_err(err);
            }
            Format::Bf16(bytes, _) => {
                let full = self.get(&x.full);
                return nemo
                    .gemv_bf16(stream, bytes, &full, out, r, n, k)
                    .map_err(err);
            }
            Format::F32(_) => unreachable!("taken by `run`"),
        };
        nemo.gemv(stream, low, &x.planes, out, r, n, k).map_err(err)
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
