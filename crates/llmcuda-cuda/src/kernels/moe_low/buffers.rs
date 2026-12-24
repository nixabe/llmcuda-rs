//! What a pass writes between its launches.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;

use super::{LowError, LowShape, NARROW_TOKENS, PASS_TOKENS};
use crate::backend::Cuda;

/// Rows of activations as 22-bit integers in planes, `[3][rows][width]`
/// bytes, with a scale and a sum a block of 32 (`MlActs`, `narrow.cuh`).
pub(super) struct Planes {
    pub q: CudaSlice<u8>,
    pub d: CudaSlice<f32>,
    pub rows: i32,
}

impl Planes {
    fn new(stream: &Arc<CudaStream>, rows: usize, width: usize) -> Result<Self, LowError> {
        Ok(Self {
            q: Cuda::alloc_zeros(stream, 3 * rows * width)?,
            d: Cuda::alloc_zeros(stream, 2 * rows * width / 32)?,
            rows: rows as i32,
        })
    }

    fn bytes(&self) -> usize {
        self.q.len() + self.d.len() * size_of::<f32>()
    }
}

/// The tensor-core path's: binary16 input and activations, the dispatch
/// table, and an output row a (token, expert) pair.
pub(super) struct Wide {
    /// Tokens a launch takes.
    pub tokens: usize,
    pub x: CudaSlice<u16>,
    pub inter: CudaSlice<u16>,
    pub partial: CudaSlice<f32>,
    pub sorted: CudaSlice<i32>,
    pub expert_of: CudaSlice<i32>,
}

/// Every buffer a forward writes besides its output, allocated once for a
/// widest pass.
pub struct LowBuffers {
    pub(super) shape: LowShape,
    pub(super) max_tokens: usize,
    pub(super) x: Planes,
    pub(super) inter: Planes,
    pub(super) wide: Option<Wide>,
}

/// Pairs a dispatch block holds. Mirrors `ML_M`.
pub(super) const BLOCK_PAIRS: usize = 64;

/// Dispatch blocks `pairs` pairs can need: every expert they reach leaves
/// one part-filled.
pub(super) fn block_capacity(shape: &LowShape, pairs: usize) -> usize {
    let reached = pairs.min(shape.num_experts);
    (pairs + reached * (BLOCK_PAIRS - 1)).div_ceil(BLOCK_PAIRS)
}

impl LowBuffers {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        shape: LowShape,
        max_tokens: usize,
    ) -> Result<Self, LowError> {
        if max_tokens == 0 {
            return Err(LowError::Shape(shape, "a pass has at least one token"));
        }
        let narrow = max_tokens.min(NARROW_TOKENS);
        let wide = if max_tokens > NARROW_TOKENS {
            let tokens = max_tokens.min(PASS_TOKENS);
            let pairs = tokens * shape.top_k;
            let blocks = block_capacity(&shape, pairs);
            if blocks > 65_535 {
                return Err(LowError::Shape(
                    shape,
                    "a pass's dispatch blocks pass the grid",
                ));
            }
            Some(Wide {
                tokens,
                x: Cuda::alloc_zeros(stream, tokens * shape.hidden)?,
                inter: Cuda::alloc_zeros(stream, pairs * shape.intermediate)?,
                partial: Cuda::alloc_zeros(stream, pairs * shape.output)?,
                sorted: Cuda::alloc_zeros(stream, blocks * BLOCK_PAIRS)?,
                expert_of: Cuda::alloc_zeros(stream, blocks)?,
            })
        } else {
            None
        };
        Ok(Self {
            shape,
            max_tokens,
            x: Planes::new(stream, narrow, shape.hidden)?,
            inter: Planes::new(stream, narrow * shape.top_k, shape.intermediate)?,
            wide,
        })
    }

    /// Widest pass these hold.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        let wide = self.wide.as_ref().map_or(0, |w| {
            (w.x.len() + w.inter.len()) * size_of::<u16>()
                + w.partial.len() * size_of::<f32>()
                + (w.sorted.len() + w.expert_of.len()) * size_of::<i32>()
        });
        self.x.bytes() + self.inter.bytes() + wide
    }
}
