//! What a Hy4.1 layer runs besides its attention and its routed experts: the
//! residual streams, the n-gram embedding, routing, and the dense Q8_0
//! products of a pass of a few rows.
//!
//! The references are `llmcuda_kernels::hy4`; `tests/hy4_trunk_differential.rs`
//! holds these to them.
//!
//! # Fewer, larger launches
//!
//! A decoded token goes through 42 layers of two blocks. Matrices that read
//! the same activations share a launch ([`TrunkKernels::gemv`]), and what lies
//! between two blocks — the output's norm, the write to the streams, the
//! next gate, the read, the next norm — is one launch, or two that spread
//! over the card in a pass of a few rows ([`TrunkKernels::turn`]).
//!
//! # The same bits on every card
//!
//! Under tensor parallelism the streams are computed on each card alike, so
//! what these kernels give must not depend on the card: every sum is taken
//! in one fixed order, and none runs over atomics.

mod best;
mod dense;
mod engram;
mod image;
mod route;
mod streams;

use std::sync::Arc;

use llmcuda_backend::{Backend, LaunchDims};

use crate::backend::Cuda;
use crate::comm::Comm;
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, DriverError};

pub use best::{Best, BestScratch};
pub use dense::{Dense, Floats, GEMV_MAX_ROWS, Input, MAX_RUNS, Run};
pub use engram::EngramOperands;
pub use route::Join;
pub use streams::{Gate, Output, Read, SPREAD_ROWS, TurnScratch, Write};

const SRC: &str = concat!(
    "\n",
    include_str!("common.cuh"),
    include_str!("dense.cuh"),
    include_str!("streams.cuh"),
    include_str!("turn.cuh"),
    include_str!("engram.cuh"),
    include_str!("route.cuh"),
    include_str!("staged.cuh"),
    include_str!("best.cuh"),
    include_str!("image.cuh")
);

/// The one kernel that sums over the cards on its way, behind
/// [`Comm::joint_source`](crate::comm::Comm::joint_source).
const JOINT: &str = concat!(
    "\n#define H4_JOINT\n",
    include_str!("common.cuh"),
    include_str!("turn.cuh")
);

/// Residual streams the kernels are built for. Mirrors `H4_STREAMS`.
pub const STREAMS: usize = 4;

/// Threads of a kernel that takes a position a block. Mirrors `H4_THREADS`.
const ROW_THREADS: u32 = 1024;

/// Widest hidden state such a block holds in registers. Mirrors `H4_THREADS
/// * H4_PER_THREAD`.
pub const MAX_HIDDEN: usize = 4096;

/// Something a launch could not do.
#[derive(Debug)]
pub enum TrunkError {
    /// The driver refused a load or a launch.
    Driver(DriverError),
    /// The kernels did not compile.
    Compile(String),
    /// A buffer is shorter than the launch shape reads or writes.
    Length {
        /// Which operand.
        what: &'static str,
        /// Elements required.
        need: usize,
        /// Elements supplied.
        got: usize,
    },
    /// A shape the kernels are not built for.
    Shape(&'static str),
}

impl core::fmt::Display for TrunkError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "driver: {e}"),
            Self::Compile(log) => write!(f, "the Hy4 trunk kernels did not compile: {log}"),
            Self::Length { what, need, got } => {
                write!(f, "{what}: {got} elements, the launch needs {need}")
            }
            Self::Shape(s) => write!(f, "unsupported shape: {s}"),
        }
    }
}

impl core::error::Error for TrunkError {}

impl From<DriverError> for TrunkError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

type Res<T> = Result<T, TrunkError>;

fn need(what: &'static str, need: usize, got: usize) -> Res<()> {
    if got < need {
        return Err(TrunkError::Length { what, need, got });
    }
    Ok(())
}

/// A grid of `x` by `y` blocks of `threads`.
fn grid(x: usize, y: usize, threads: u32) -> LaunchDims {
    LaunchDims {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// A grid-stride launch over `n` elements.
fn elementwise(n: usize) -> LaunchDims {
    grid(n.div_ceil(256).clamp(1, 2048), 1, 256)
}

/// The compiled kernels.
pub struct TrunkKernels {
    /// By rows of activations a tile, from one.
    gemv: [CudaFunction; 6],
    /// One row, made of what came before in the same launch.
    gemv_normed: CudaFunction,
    gemv_joined: CudaFunction,
    /// Up to one, two, four and eight a tile.
    gemv_f32: [CudaFunction; 4],
    gemv_bf16: [CudaFunction; 4],
    embed: CudaFunction,
    dense_half: CudaFunction,
    norm: CudaFunction,
    to_half: CudaFunction,
    place: CudaFunction,
    norm_half: CudaFunction,
    turn: CudaFunction,
    turn_spread: CudaFunction,
    /// The same for an output in parts.
    turn_joint: Option<CudaFunction>,
    engram_rows: CudaFunction,
    engram_add: CudaFunction,
    route: CudaFunction,
    route_few: CudaFunction,
    gate: CudaFunction,
    join: CudaFunction,
    /// Over the slices of a row, then over their bests.
    best: [CudaFunction; 2],
    /// What a null pointer argument is passed as.
    null: u64,
}

impl TrunkKernels {
    /// Compile and load, for a card that shares its layers with the others
    /// of `comm` or has them whole.
    pub fn joined(ctx: &Arc<CudaContext>, comm: &Comm) -> Res<Self> {
        let mut kernels = Self::new(ctx)?;
        if let Some(source) = comm.joint_source() {
            let image = Cuda::compile(ctx, &(source + JOINT), "hy4_trunk_joint");
            let module = Cuda::load(ctx, &image.map_err(TrunkError::Compile)?)?;
            kernels.turn_joint = Some(Cuda::kernel(&module, "h4_turn_joint")?);
        }
        Ok(kernels)
    }

    /// Compile and load, for a card by itself.
    pub fn new(ctx: &Arc<CudaContext>) -> Res<Self> {
        let image = Cuda::compile(ctx, SRC, "hy4_trunk").map_err(TrunkError::Compile)?;
        let module = Cuda::load(ctx, &image)?;
        let k = |name: &str| Cuda::kernel(&module, name);
        Ok(Self {
            gemv: [
                k("h4_gemv_t1")?,
                k("h4_gemv_t2")?,
                k("h4_gemv_t3")?,
                k("h4_gemv_t4")?,
                k("h4_gemv_t5")?,
                k("h4_gemv_t6")?,
            ],
            gemv_normed: k("h4_gemv_normed")?,
            gemv_joined: k("h4_gemv_joined")?,
            gemv_f32: [
                k("h4_gemv_f32_t1")?,
                k("h4_gemv_f32_t2")?,
                k("h4_gemv_f32_t4")?,
                k("h4_gemv_f32_t8")?,
            ],
            gemv_bf16: [
                k("h4_gemv_bf16_t1")?,
                k("h4_gemv_bf16_t2")?,
                k("h4_gemv_bf16_t4")?,
                k("h4_gemv_bf16_t8")?,
            ],
            embed: k("h4_embed")?,
            dense_half: k("h4_dense_half")?,
            norm: k("h4_norm")?,
            to_half: k("h4_to_half")?,
            place: k("h4_place")?,
            norm_half: k("h4_norm_half")?,
            turn: k("h4_turn")?,
            turn_spread: k("h4_turn_spread")?,
            turn_joint: None,
            engram_rows: k("h4_engram_rows")?,
            engram_add: k("h4_engram_add")?,
            route: k("h4_route")?,
            route_few: k("h4_route_few")?,
            gate: k("h4_gate")?,
            join: k("h4_join")?,
            best: [k("h4_best_slices")?, k("h4_best")?],
            null: 0,
        })
    }
}

/// Where a kernel writes a row of activations: in fp32, in binary16 for the
/// tensor-core products, or both.
pub struct Activations<'a> {
    pub full: Option<&'a mut CudaSlice<f32>>,
    pub half: Option<&'a mut CudaSlice<u16>>,
}

impl Activations<'_> {
    fn need(&self, what: &'static str, n: usize) -> Res<()> {
        if let Some(b) = &self.full {
            need(what, n, b.len())?;
        }
        if let Some(b) = &self.half {
            need(what, n, b.len())?;
        }
        Ok(())
    }
}
