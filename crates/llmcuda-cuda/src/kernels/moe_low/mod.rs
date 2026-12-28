//! Routed experts in the low-bit ggml formats: IQ2_XXS, IQ2_S, IQ3_XXS,
//! IQ3_S, IQ4_XS, Q4_K, Q6_K and MXFP4, each of a layer's stacks in a format
//! of its own.
//!
//! [`LowExperts`] is one model's experts at one shape: gate, up and down
//! under a clamped SwiGLU, or up and down under a squared ReLU, clamped or
//! not, and nothing of the block around them. The caller routes; it hands over expert ids and
//! weights, and gets each token's weighted sum.
//!
//! ```text
//! let experts = LowExperts::new(&ctx, &stream, shape, activation, &layer_formats)?;
//! let mut buffers = experts.buffers(&stream, max_tokens)?;
//! // At load, for each stack:
//! let bytes = shape.layout(LowMatrix::Up, format, ff_total, ff_start).pack(gguf_bytes)?;
//! let up = Cuda::upload(&stream, &bytes)?;
//! // A layer:
//! experts.forward(&stream, &mut buffers, &x, &ids, &weights, &stacks, &mut out, tokens)?;
//! ```
//!
//! # A share of the width
//!
//! For tensor parallelism a card holds, of every expert, some rows of gate
//! and up and the same columns of down. [`LowShape::intermediate`] is that
//! part; [`LowShape::layout`] cuts it out of a file's stack. The cards'
//! outputs sum to the whole layer's.
//!
//! # Bytes on the device
//!
//! A stack is as many bytes on the device as in the file, but not in the
//! file's order: [`StackLayout`] sets 32 rows of an expert side by side and
//! rearranges the bits of their superblocks. Every upload goes through it, a
//! whole stack or an expert at a time.
//!
//! # Two paths
//!
//! | Tokens | Kernels | Activations |
//! | --- | --- | --- |
//! | up to [`NARROW_TOKENS`] | an expert for up to four of the rows that share it, `dp4a` | integers of 22 bits a block of 32 |
//! | more | an expert's pairs together, `mma.m16n8k8` | binary16 |
//!
//! The narrow path is [`super::moe_kq`]'s integer form and as accurate: its
//! sums are exact, and an activation is rounded at 2^-21 of its block's
//! largest. Its output for a token is the same bits whatever else is in the
//! batch, whichever rows its experts are read with. The wide path is
//! `moe_kq`'s binary16 form: weights, input and the activation's output are
//! rounded to eleven bits.
//!
//! # Launch shapes
//!
//! Every grid is a function of `tokens` alone, never of the routing, and no
//! table is read back or sized by it: at a fixed width a step can be
//! captured as a graph. A forward allocates nothing.

mod buffers;
pub mod codebooks;
mod format;
mod kernels;
mod pack;
mod source;

use std::fmt;

use cudarc::driver::DriverError;

pub use buffers::{LowBuffers, Quantized};
pub use format::{LowFormat, StackLayout};
pub use kernels::{LowExperts, LowStacks};

/// Widest pass on the integer kernels.
pub const NARROW_TOKENS: usize = 16;

/// Widest pass on the tensor-core kernels; a longer one is run in equal
/// parts. It bounds [`LowBuffers`], which holds an activation row and an
/// output row a (token, expert) pair: at twice the width a pass reads the
/// weights half as often a token, and the buffers are twice the size.
pub const PASS_TOKENS: usize = 2048;

/// The experts one card holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LowShape {
    /// Width of the input.
    pub hidden: usize,
    /// Rows of gate and up, and columns of down, held here.
    pub intermediate: usize,
    /// Width of the output.
    pub output: usize,
    /// Experts a stack holds, at most 1,024.
    pub num_experts: usize,
    /// Experts a token takes.
    pub top_k: usize,
}

/// One of an expert's matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LowMatrix {
    /// `[ff][hidden]`, through the SiLU.
    Gate,
    /// `[ff][hidden]`.
    Up,
    /// `[output][ff]`.
    Down,
}

impl LowShape {
    /// Whether buffers for passes over experts of this shape do for `other`'s:
    /// of as many experts and of the same width outside, and no wider inside.
    pub fn has_room_for(&self, other: &Self) -> bool {
        let narrowed = Self {
            intermediate: other.intermediate,
            ..*self
        };
        narrowed == *other && other.intermediate <= self.intermediate
    }

    /// How this card's part of a file's stack is laid out: `ff_total` is the
    /// file's intermediate width and `ff_start` where this card's
    /// [`Self::intermediate`] of it begins, a multiple of 256.
    pub fn layout(
        &self,
        matrix: LowMatrix,
        format: LowFormat,
        ff_total: usize,
        ff_start: usize,
    ) -> StackLayout {
        let ff = ff_start..ff_start + self.intermediate;
        match matrix {
            LowMatrix::Gate | LowMatrix::Up => StackLayout {
                keep_rows: ff,
                ..StackLayout::whole(format, ff_total, self.hidden)
            },
            LowMatrix::Down => StackLayout {
                keep_cols: ff,
                ..StackLayout::whole(format, self.output, ff_total)
            },
        }
    }

    pub(crate) fn check(&self) -> Result<(), LowError> {
        let bad = |reason| Err(LowError::Shape(*self, reason));
        let widths = [self.hidden, self.intermediate, self.output];
        if widths.iter().any(|&w| w == 0 || !w.is_multiple_of(256)) {
            return bad("every width must be a multiple of 256");
        }
        if self.num_experts == 0 || self.num_experts > 1024 {
            return bad("at most 1,024 experts, one a thread of the dispatch block");
        }
        if self.top_k == 0 || self.top_k * NARROW_TOKENS > 65_535 {
            return bad("top_k must be non-zero and fit the grid");
        }
        Ok(())
    }
}

/// What an expert does between its projections.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LowActivation {
    /// `silu(min(gate, limit)) * clamp(up, -limit, limit)`, as llama.cpp's
    /// `ggml_compute_forward_swiglu_clamp_f32`; a limit of 0 clamps nothing.
    SwigluClamp {
        /// The bound.
        limit: f32,
    },
    /// `relu(up)^2`, without a gate. Past [`NARROW_TOKENS`] tokens it is
    /// carried as binary16 over 256, so an `up` over 4,094 saturates.
    ReluSquared,
    /// `relu(limit * tanh(up / limit))^2`, without a gate: llama.cpp's
    /// `build_relu_clamp` (`src/llama-graph.cpp`) before the square.
    TanhReluSquared {
        /// The bound, positive.
        limit: f32,
    },
}

/// The formats of one layer's stacks. `gate` is `None` under the squared
/// ReLUs and only there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LowFormats {
    /// Of the gate stack.
    pub gate: Option<LowFormat>,
    /// Of the up stack.
    pub up: LowFormat,
    /// Of the down stack.
    pub down: LowFormat,
}

/// Why a construction, a cut or a launch was refused.
#[derive(Debug)]
pub enum LowError {
    /// A shape the kernels do not take.
    Shape(LowShape, &'static str),
    /// A layer's formats do not go with the activation, or were not among
    /// those compiled.
    Formats(LowFormats),
    /// A cut that is not whole superblocks and blocks of 32 rows inside the
    /// matrix.
    Layout(Box<StackLayout>),
    /// Bytes that are not whole experts of the layout.
    StackBytes {
        /// Bytes an expert, or the stack, has.
        expected: usize,
        /// Bytes given.
        found: usize,
    },
    /// A buffer too short for the pass.
    Buffer {
        /// Which.
        name: &'static str,
        /// Elements needed.
        expected: usize,
        /// Elements it has.
        found: usize,
    },
    /// The kernels did not compile.
    Compile(String),
    /// The driver refused.
    Driver(DriverError),
}

impl fmt::Display for LowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(shape, reason) => write!(f, "unsupported expert shape {shape:?}: {reason}"),
            Self::Formats(formats) => write!(f, "no kernels for a layer of {formats:?}"),
            Self::Layout(layout) => write!(f, "an expert stack cannot be cut as {layout:?}"),
            Self::StackBytes { expected, found } => {
                write!(f, "expert stack bytes: expected {expected}, found {found}")
            }
            Self::Buffer {
                name,
                expected,
                found,
            } => write!(
                f,
                "{name} holds {found} elements, the pass needs {expected}"
            ),
            Self::Compile(log) => write!(f, "low-bit expert kernels: {log}"),
            Self::Driver(e) => write!(f, "low-bit expert kernels: {e}"),
        }
    }
}

impl std::error::Error for LowError {}

impl From<DriverError> for LowError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}
