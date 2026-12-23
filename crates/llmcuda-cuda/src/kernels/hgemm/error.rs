//! What building or launching it can fail with.

use super::super::hgemm_library::LibraryError;
use super::tiles::HGEMM_BK;
use crate::dev::DriverError;

/// Errors from the weight-only GEMM.
#[derive(Debug)]
pub enum HgemmError {
    /// NVRTC rejected the source.
    Compile(String),
    /// A launch or allocation failed.
    Driver(DriverError),
    /// `k` is not a multiple of [`HGEMM_BK`].
    RaggedContraction { k: usize },
    /// A buffer is shorter than the shape it is launched with.
    Length {
        what: &'static str,
        need: usize,
        got: usize,
    },
    /// `ldo` is narrower than the output rows it must hold, or misaligned.
    Stride { ldo: usize, n: usize },
    /// cuBLASLt refused a call of the library path ([`HgemmKernels::enable_library`](super::kernels::HgemmKernels::enable_library)).
    Library(LibraryError),
    /// A weight format this launch has no kernel for.
    Unsupported(&'static str),
}

impl core::fmt::Display for HgemmError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Compile(e) => write!(f, "fp16 GEMM compile: {e}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Library(e) => write!(f, "cuBLASLt: {e:?}"),
            Self::RaggedContraction { k } => {
                write!(f, "contraction {k} is not a multiple of {HGEMM_BK}")
            }
            Self::Length { what, need, got } => {
                write!(f, "{what}: need {need} elements, buffer has {got}")
            }
            Self::Stride { ldo, n } => write!(f, "output stride {ldo} for {n} columns"),
            Self::Unsupported(what) => write!(f, "{what}"),
        }
    }
}

impl core::error::Error for HgemmError {}

impl From<DriverError> for HgemmError {
    fn from(value: DriverError) -> Self {
        Self::Driver(value)
    }
}

pub(crate) fn need(what: &'static str, got: usize, need: usize) -> Result<(), HgemmError> {
    if got < need {
        return Err(HgemmError::Length { what, need, got });
    }
    Ok(())
}
