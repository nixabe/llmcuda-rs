//! The formats and shapes a launch is told.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DriverError};
use llmcuda_backend::Backend;

use super::super::moe::ExpertQuant;
use crate::backend::Cuda;

/// Bytes per staged row record. Mirrors `KQ_REC`.
pub(super) const REC: usize = 20;

/// A format these kernels read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KqFormat {
    /// Q4_K.
    Q4K,
    /// Q5_K.
    Q5K,
    /// Q6_K, in the device's padded layout.
    Q6K,
    /// IQ4_XS.
    Iq4Xs,
}

impl KqFormat {
    /// The format of a routed stack, when these kernels read it.
    pub fn of(quant: ExpertQuant) -> Option<Self> {
        match quant {
            ExpertQuant::Q4K => Some(Self::Q4K),
            ExpertQuant::Q5K => Some(Self::Q5K),
            ExpertQuant::Q6K => Some(Self::Q6K),
            ExpertQuant::Iq4Xs => Some(Self::Iq4Xs),
            ExpertQuant::Q8_0 | ExpertQuant::Q4_0 => None,
        }
    }

    /// Whether the format has a per-sub-block minimum, and so whether its
    /// contraction reads the activations' block sums.
    pub fn has_minimum(self) -> bool {
        matches!(self, Self::Q4K | Self::Q5K)
    }

    pub(super) fn index(self) -> usize {
        self as usize
    }

    /// Whether the narrow fp32 gate and up kernel reads this format.
    pub fn has_gemv(self) -> bool {
        GEMV_FORMATS.contains(&self)
    }

    /// Whether the narrow fp32 down kernel reads this format: the gate and
    /// up kernel's, and Q6_K.
    pub fn has_down_gemv(self) -> bool {
        DOWN_GEMV_FORMATS.contains(&self)
    }

    pub(super) fn gemv_index(self) -> usize {
        DOWN_GEMV_FORMATS
            .iter()
            .position(|&f| f == self)
            .expect("a format the narrow kernels read")
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Q4K => "q4k",
            Self::Q5K => "q5k",
            Self::Q6K => "q6k",
            Self::Iq4Xs => "iq4xs",
        }
    }
}

/// The formats the narrow gate and up kernel reads. Q6_K is not among them:
/// no shipped file pairs it with a narrow pass that [`super::super::moe`]'s tuned
/// kernels do not take.
pub(super) const GEMV_FORMATS: [KqFormat; 3] = [KqFormat::Q4K, KqFormat::Q5K, KqFormat::Iq4Xs];

/// The formats the narrow down kernel reads, the gate and up kernel's
/// first. Q6_K is here for a step of two sequences or more whose gate and
/// up are a community format: the tuned Q6_K down kernel of one token does
/// not take that, and the general one measured 119 us a layer at three
/// sequences.
pub(super) const DOWN_GEMV_FORMATS: [KqFormat; 4] =
    [KqFormat::Q4K, KqFormat::Q5K, KqFormat::Iq4Xs, KqFormat::Q6K];

/// One launch's shape: the routed geometry the kernels index by.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KqShape {
    pub top_k: i32,
    pub block_size: i32,
    pub hidden: i32,
    pub intermediate: i32,
    /// Dispatch blocks the tables hold: the grid's second axis.
    pub expert_blocks: u32,
    /// Experts a stack holds.
    pub experts: i32,
}

/// The dispatch tables a launch reads.
pub(crate) struct KqDispatch<'a> {
    pub sorted_token_ids: &'a CudaSlice<i32>,
    pub expert_ids: &'a CudaSlice<i32>,
    pub valid_tokens: &'a CudaSlice<i32>,
}

/// Rows of activations as 22-bit integers for the integer narrow kernels:
/// a signed high byte and two unsigned ones under it an element, and a
/// scale and a sum a block of 32. Written by `kq_quant16`.
pub(crate) struct KqActivations {
    pub(super) hi: CudaSlice<i8>,
    pub(super) mid: CudaSlice<u8>,
    pub(super) lo: CudaSlice<u8>,
    pub(super) d: CudaSlice<f32>,
    pub(super) fsum: CudaSlice<f32>,
    pub(super) rows: usize,
    pub(super) k: usize,
}

impl KqActivations {
    /// Room for `rows` rows of `k` elements, `k` a multiple of 256.
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        rows: usize,
        k: usize,
    ) -> Result<Self, DriverError> {
        Ok(Self {
            hi: Cuda::alloc_zeros::<i8>(stream, rows * k)?,
            mid: Cuda::alloc_zeros::<u8>(stream, rows * k)?,
            lo: Cuda::alloc_zeros::<u8>(stream, rows * k)?,
            d: Cuda::alloc_zeros::<f32>(stream, rows * k / 32)?,
            fsum: Cuda::alloc_zeros::<f32>(stream, rows * k / 32)?,
            rows,
            k,
        })
    }

    /// Elements a row.
    pub(crate) fn width(&self) -> usize {
        self.k
    }

    /// Device bytes held.
    pub(crate) fn bytes(&self) -> usize {
        self.hi.len()
            + self.mid.len()
            + self.lo.len()
            + (self.d.len() + self.fsum.len()) * size_of::<f32>()
    }
}
