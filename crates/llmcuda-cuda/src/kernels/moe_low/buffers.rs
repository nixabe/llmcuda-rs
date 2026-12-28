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

    /// What [`Self::bytes`] of [`Self::new`] would be.
    const fn bytes_for(rows: usize, width: usize) -> usize {
        3 * rows * width + 2 * rows * width / 32 * size_of::<f32>()
    }
}

/// Rows `[..][width]` that another module's launch quantizes for
/// [`LowExperts::forward_quantized`](super::LowExperts::forward_quantized).
pub struct Quantized<'a> {
    pub x: &'a CudaSlice<f32>,
    pub width: usize,
    /// Rows there is room for.
    pub rows: usize,
    /// Where they go: the high, middle and low bytes `[rows][width]`, and a
    /// scale and a sum a block of 32.
    pub(in crate::kernels) planes: [u64; 5],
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
    /// The narrow path's down projections, an output row a pair.
    pub(super) weighted: CudaSlice<f32>,
    /// Pairs of a token whose 16 rows of `weighted` are written, a count a
    /// token and 16 rows; zero between launches.
    pub(super) done: CudaSlice<i32>,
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

/// What a widest pass comes to: how many tokens each path takes at once,
/// and of the wide one the pairs and dispatch blocks.
struct Plan {
    narrow: usize,
    wide: Option<WidePlan>,
}

struct WidePlan {
    tokens: usize,
    pairs: usize,
    blocks: usize,
}

impl Plan {
    fn new(shape: &LowShape, max_tokens: usize) -> Result<Self, LowError> {
        shape.check()?;
        if max_tokens == 0 {
            return Err(LowError::Shape(*shape, "a pass has at least one token"));
        }
        let wide = (max_tokens > NARROW_TOKENS).then(|| {
            let tokens = max_tokens.min(PASS_TOKENS);
            let pairs = tokens * shape.top_k;
            WidePlan {
                tokens,
                pairs,
                blocks: block_capacity(shape, pairs),
            }
        });
        if wide.as_ref().is_some_and(|w| w.blocks > 65_535) {
            return Err(LowError::Shape(
                *shape,
                "a pass's dispatch blocks pass the grid",
            ));
        }
        Ok(Self {
            narrow: max_tokens.min(NARROW_TOKENS),
            wide,
        })
    }
}

impl LowBuffers {
    /// For passes of up to `max_tokens` tokens over experts of `shape`, or
    /// narrower inside ([`LowShape::has_room_for`]).
    pub fn new(
        stream: &Arc<CudaStream>,
        shape: LowShape,
        max_tokens: usize,
    ) -> Result<Self, LowError> {
        let plan = Plan::new(&shape, max_tokens)?;
        let wide = match plan.wide {
            Some(w) => Some(Wide {
                tokens: w.tokens,
                x: Cuda::alloc_zeros(stream, w.tokens * shape.hidden)?,
                inter: Cuda::alloc_zeros(stream, w.pairs * shape.intermediate)?,
                partial: Cuda::alloc_zeros(stream, w.pairs * shape.output)?,
                sorted: Cuda::alloc_zeros(stream, w.blocks * BLOCK_PAIRS)?,
                expert_of: Cuda::alloc_zeros(stream, w.blocks)?,
            }),
            None => None,
        };
        Ok(Self {
            shape,
            max_tokens,
            x: Planes::new(stream, plan.narrow, shape.hidden)?,
            inter: Planes::new(stream, plan.narrow * shape.top_k, shape.intermediate)?,
            weighted: Cuda::alloc_zeros(stream, plan.narrow * shape.top_k * shape.output)?,
            done: Cuda::alloc_zeros(stream, plan.narrow * shape.output / 16)?,
            wide,
        })
    }

    /// Device bytes the buffers for passes of up to `max_tokens` of `shape`
    /// would hold: [`Self::bytes`] of them, without a device. What an
    /// allocator rounds each up by is not in it.
    pub fn bytes_for(shape: &LowShape, max_tokens: usize) -> Result<usize, LowError> {
        let plan = Plan::new(shape, max_tokens)?;
        let wide = plan.wide.map_or(0, |w| {
            (w.tokens * shape.hidden + w.pairs * shape.intermediate) * size_of::<u16>()
                + w.pairs * shape.output * size_of::<f32>()
                + w.blocks * (BLOCK_PAIRS + 1) * size_of::<i32>()
        });
        Ok(Planes::bytes_for(plan.narrow, shape.hidden)
            + Planes::bytes_for(plan.narrow * shape.top_k, shape.intermediate)
            + plan.narrow * shape.top_k * shape.output * size_of::<f32>()
            + plan.narrow * shape.output / 16 * size_of::<i32>()
            + wide)
    }

    /// The narrow path's input, for a launch that quantizes `x` beside other
    /// work.
    pub fn quantized<'a>(&self, stream: &Arc<CudaStream>, x: &'a CudaSlice<f32>) -> Quantized<'a> {
        let (width, rows) = (self.shape.hidden, self.x.rows as usize);
        let q = Cuda::address(&self.x.q, stream).raw();
        let d = Cuda::address(&self.x.d, stream).raw();
        let (plane, sums) = (
            (rows * width) as u64,
            (rows * width / 32 * size_of::<f32>()) as u64,
        );
        Quantized {
            x,
            width,
            rows,
            planes: [q, q + plane, q + 2 * plane, d, d + sums],
        }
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
        self.x.bytes()
            + self.inter.bytes()
            + self.weighted.len() * size_of::<f32>()
            + self.done.len() * size_of::<i32>()
            + wide
    }
}
