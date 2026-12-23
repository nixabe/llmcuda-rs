//! What building or launching them can fail with.

use crate::dev::DriverError;

/// Something went wrong loading or launching a Qwen4 kernel.
#[derive(Debug)]
pub enum Qwen4Error {
    /// The driver failed.
    Driver(DriverError),
    /// A geometry the kernels cannot service.
    UnsupportedShape { what: &'static str, value: usize },
    /// A buffer is shorter than the declared geometry requires.
    TooShort {
        what: &'static str,
        needed: usize,
        got: usize,
    },
}

impl std::fmt::Display for Qwen4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::UnsupportedShape { what, value } => write!(f, "unsupported {what}: {value}"),
            Self::TooShort { what, needed, got } => {
                write!(
                    f,
                    "{what} must hold at least {needed} elements, holds {got}"
                )
            }
        }
    }
}

impl std::error::Error for Qwen4Error {}

impl From<DriverError> for Qwen4Error {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

pub(super) fn need(what: &'static str, needed: usize, got: usize) -> Result<(), Qwen4Error> {
    if got >= needed {
        Ok(())
    } else {
        Err(Qwen4Error::TooShort { what, needed, got })
    }
}
