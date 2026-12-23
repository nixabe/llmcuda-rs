//! Which rows go to which expert.

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::super::moe::MoeError;
use super::kernels::K2_ROUTED_TILE;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// Fixed device dispatch workspace for selected projections. Natural token
/// capacity plus at most one padded run per expert bounds every write.
pub struct K2Dispatch {
    pub(super) counts: CudaSlice<i32>,
    pub(super) starts: CudaSlice<i32>,
    pub(crate) direct: CudaSlice<i32>,
    pub(crate) sorted: CudaSlice<i32>,
    pub(crate) owners: CudaSlice<i32>,
    pub(crate) tokens: usize,
    pub(crate) topk: usize,
    pub(crate) experts: usize,
    pub(crate) tile: usize,
}

impl K2Dispatch {
    /// Allocate once for a fixed projection shape, never during inference.
    pub fn new(
        stream: &Arc<CudaStream>,
        tokens: usize,
        topk: usize,
        experts: usize,
    ) -> Result<Self, MoeError> {
        Self::with_tile(stream, tokens, topk, experts, 8)
    }
    /// Fixed 64-slot runs for tensor-core batching.
    pub fn new_gemm(
        stream: &Arc<CudaStream>,
        tokens: usize,
        topk: usize,
        experts: usize,
    ) -> Result<Self, MoeError> {
        Self::with_tile(stream, tokens, topk, experts, K2_ROUTED_TILE)
    }
    fn with_tile(
        stream: &Arc<CudaStream>,
        tokens: usize,
        topk: usize,
        experts: usize,
        tile: usize,
    ) -> Result<Self, MoeError> {
        if tokens == 0 || experts == 0 || experts > 128 || topk == 0 || topk > experts {
            return Err(MoeError::WrongElementCount {
                which: "K2 dispatch geometry",
                expected: 128,
                found: experts,
            });
        }
        let capacity = (tokens * topk).div_ceil(tile) + experts;
        Ok(Self {
            counts: Cuda::alloc_zeros::<i32>(stream, experts * 128)?,
            starts: Cuda::alloc_zeros::<i32>(stream, experts)?,
            direct: Cuda::alloc_zeros::<i32>(stream, tokens * topk)?,
            sorted: Cuda::alloc_zeros::<i32>(stream, capacity * tile)?,
            owners: Cuda::alloc_zeros::<i32>(stream, capacity)?,
            tokens,
            topk,
            experts,
            tile,
        })
    }
}
