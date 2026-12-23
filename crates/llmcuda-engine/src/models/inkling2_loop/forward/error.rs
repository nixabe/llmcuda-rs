//! What loading or running the model can fail with.

use super::super::device::DeviceError;
use super::super::device::kernels::hgemm::HgemmError;
use super::super::device::kernels::inkling::InklingError;
use super::super::device::kernels::k2_route::K2RouteError;
use super::super::device::kernels::layer_ops::LayerOpsError;
use super::super::device::kernels::q8_repack::Q8RepackError;

/// Why loading or running the model failed.
#[derive(Debug)]
pub struct InklingRunError(pub String);

impl core::fmt::Display for InklingRunError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

impl core::error::Error for InklingRunError {}

macro_rules! run_error_from {
    ($($ty:ty),*) => {$(
        impl From<$ty> for InklingRunError {
            fn from(e: $ty) -> Self {
                Self(e.to_string())
            }
        }
    )*};
}

run_error_from!(
    DeviceError,
    InklingError,
    HgemmError,
    LayerOpsError,
    Q8RepackError,
    K2RouteError
);

pub(super) fn bad(what: impl Into<String>) -> InklingRunError {
    InklingRunError(what.into())
}

pub(super) type Res<T = ()> = Result<T, InklingRunError>;
