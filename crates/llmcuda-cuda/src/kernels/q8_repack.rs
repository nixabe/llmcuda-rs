//! Q8_0 as the file stores it, split into the two arrays the GEMMs read.
//!
//! Apart from [`super::mma`], whose integer tensor-core kernels are one
//! backend's, because every Q8_0 weight any backend loads goes through this
//! and it is one kernel of the engine's own.

use crate::dev::{Cuda, CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DriverError};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use std::sync::Arc;

/// Something went wrong loading or launching the repack.
#[derive(Debug)]
pub enum Q8RepackError {
    /// The driver failed.
    Driver(DriverError),
    /// The element count is not whole 32-element blocks.
    Ragged { elements: usize },
    /// A buffer is not the length the element count implies.
    BufferShape {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
}

impl std::fmt::Display for Q8RepackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "driver: {e}"),
            Self::Ragged { elements } => {
                write!(f, "{elements} elements is not whole Q8_0 blocks of 32")
            }
            Self::BufferShape {
                what,
                expected,
                actual,
            } => write!(
                f,
                "{what} holds {actual} elements, the shape implies {expected}"
            ),
        }
    }
}

impl std::error::Error for Q8RepackError {}

impl From<DriverError> for Q8RepackError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

fn expect_len(what: &'static str, actual: usize, expected: usize) -> Result<(), Q8RepackError> {
    if actual == expected {
        Ok(())
    } else {
        Err(Q8RepackError::BufferShape {
            what,
            expected,
            actual,
        })
    }
}

/// The loaded repack kernel.
pub struct Q8Repack {
    repack_h: CudaFunction,
}

impl Q8Repack {
    /// Load for the context's device.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, Q8RepackError> {
        Self::from_module(&super::load_rust_kernels(ctx)?)
    }

    /// The repack of an already loaded module of the engine's Rust kernels.
    pub(crate) fn from_module(rust: &Arc<CudaModule>) -> Result<Self, Q8RepackError> {
        Ok(Self {
            repack_h: Cuda::kernel(rust, "mma_repack_q8_0_h")?,
        })
    }

    /// Split a Q8_0 tensor into aligned quants and its scales, on device, with
    /// the scales left at the width the file stores them in.
    ///
    /// `src` is the GGUF byte stream, `q` is `[elements]` int8 and `scales` is
    /// `[elements / 32]` raw IEEE-half bits — the two bytes at the head of
    /// each Q8_0 block, moved rather than converted, so this is the identity
    /// on the value. Widening the scale to fp32 would cost 1.125 bytes an
    /// element against Q8_0's own 1.0625 and buy no precision, which is 5.9%
    /// of every read of a weight that is only ever read once per pass.
    ///
    /// Run once at load.
    pub fn repack_q8_0_half(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<u8>,
        q: &mut CudaSlice<i8>,
        scales: &mut CudaSlice<u16>,
        elements: usize,
    ) -> Result<(), Q8RepackError> {
        if !elements.is_multiple_of(32) {
            return Err(Q8RepackError::Ragged { elements });
        }
        let blocks = elements / 32;
        expect_len("repack src", src.len(), blocks * 34)?;
        expect_len("repack q", q.len(), elements)?;
        expect_len("repack scales", scales.len(), blocks)?;
        if blocks == 0 {
            return Ok(());
        }

        const WARPS: u32 = 4;
        let cfg = LaunchDims {
            grid_dim: (blocks.div_ceil(WARPS as usize) as u32, 1, 1),
            block_dim: (32, WARPS, 1),
            shared_mem_bytes: 0,
        };
        let n = blocks as i64;
        let mut builder = Cuda::launch(stream, &self.repack_h);
        builder.arg(src).arg(&mut *q).arg(&mut *scales).arg(&n);
        // SAFETY: one warp per 32-element block over a grid covering every
        // block and returning above it; all three buffers were checked against
        // the block count.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}
