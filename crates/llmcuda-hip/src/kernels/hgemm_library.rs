//! The library path of the fp16 GEMM, on a backend that has no library.
//!
//! The shared launcher ([`super::hgemm`]) keeps one optional path through a
//! vendor GEMM, behind `HgemmKernels::enable_library`. This backend does not
//! answer `llmcuda_backend::Gemm` — the vendor BLAS is not part of the
//! driver — so here that path cannot be opened: enabling it is an error and
//! the type that would carry it has no values.

use std::sync::Arc;

use super::hgemm::HgemmError;
use crate::dev::{CudaFunction, CudaSlice, CudaStream};

/// What the library refuses. Nothing: there is no library to refuse.
pub(super) type LibraryError = core::convert::Infallible;

/// The library path's state. Uninhabited.
pub(super) enum Library {}

impl Library {
    pub(super) fn open(_stream: &Arc<CudaStream>, _chunk: usize) -> Result<Self, HgemmError> {
        Err(HgemmError::Unsupported(
            "this backend has no library GEMM to route contractions through",
        ))
    }

    pub(super) fn resident_bytes(&self) -> usize {
        match *self {}
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm(
        &mut self,
        _q8_to_half_w: &CudaFunction,
        _stream: &Arc<CudaStream>,
        _q: &CudaSlice<i8>,
        _scales: &CudaSlice<u16>,
        _x: &CudaSlice<u16>,
        _out: &mut CudaSlice<f32>,
        _tokens: usize,
        _n_rows: usize,
        _k: usize,
    ) -> Result<(), HgemmError> {
        match *self {}
    }
}
