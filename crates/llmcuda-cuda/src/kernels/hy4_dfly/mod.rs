//! DFly2.1, Hy4.1-flash's block drafter: what a draft runs besides the dense
//! products, the norms and the per-head projections it shares with the
//! target ([`hy4_trunk`](super::hy4_trunk), [`hy4`](super::hy4)).
//!
//! The reference is `llmcuda_kernels::hy4::dfly`;
//! `tests/hy4_dfly_differential.rs` holds these to it.
//!
//! A draft is one small block, up to [`BLOCK`] rows, whose five layers read
//! what one row of the target read. So:
//!
//! - [`DflyKernels::gather`] puts the target's rows of every layer end to
//!   end in binary16, once: the caches' format and the indexer's picks end
//!   there;
//! - a layer appends the block's own rows behind them
//!   ([`DraftKeys::own_rows`], with the target's own kernel), and
//!   [`DflyKernels::attend`] reads both, a block of rows at a time and not a
//!   row, as the target's attention does;
//! - the tokens are chosen one after another ([`DflyKernels::low`],
//!   [`DflyKernels::pick`], [`DflyKernels::next`]) without the host, which
//!   reads them all once at the end.
//!
//! CUDA C++, compiled at load.

mod attend;
mod chain;
mod rows;

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction};
use llmcuda_backend::{Backend, LaunchDims};

use super::hy4::{Hy4Error, PICKS, POOL};
use crate::backend::Cuda;

pub use attend::{AttendScratch, DraftKeys, Source};
pub use chain::{Corrected, Correction, Drafted, PickScratch, QuantRows};
pub use rows::{Opening, Turned};

const SRC: &str = concat!(
    include_str!("../hy4/prelude.cuh"),
    include_str!("attend.cuh"),
    include_str!("rows.cuh"),
    include_str!("chain.cuh"),
);

/// Most rows of a block.
pub const BLOCK: usize = 8;
/// Most rows of the target's cache a draft reads: a sparse layer's budget.
pub const HISTORY: usize = (PICKS + 1) * POOL;
/// Rows a layer's keys have room for. Mirrors `DF_KEYS`.
pub const KEYS: usize = HISTORY + BLOCK;
/// Width of the correction's bottleneck. Mirrors `DF_RANK`.
pub const RANK: usize = 128;
/// Widest hidden state. Mirrors `DF_THREADS * DF_HELD`.
pub const MAX_HIDDEN: usize = 4096;

/// Threads of a kernel that takes a row a block. Mirrors `DF_THREADS`.
const ROW_THREADS: u32 = 1024;

/// The compiled kernels of one device.
pub struct DflyKernels {
    /// By [`RowFormat`](super::hy4::RowFormat): binary16, q8_0.
    gather: [CudaFunction; 2],
    score: CudaFunction,
    weigh: CudaFunction,
    read: CudaFunction,
    open: CudaFunction,
    fuse: CudaFunction,
    add: CudaFunction,
    low: CudaFunction,
    pick_parts: CudaFunction,
    pick: CudaFunction,
    next: CudaFunction,
    /// What a null pointer argument is passed as.
    null: u64,
}

impl DflyKernels {
    /// Compile and load the kernels.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, Hy4Error> {
        let image =
            Cuda::compile(ctx, SRC, "hy4_dfly").map_err(|e| Hy4Error::Compile(e.to_string()))?;
        let module = Cuda::load(ctx, &image)?;
        let kernel = |name: &str| Cuda::kernel(&module, name);
        Ok(Self {
            gather: [kernel("dfly_gather_half")?, kernel("dfly_gather_q8")?],
            score: kernel("dfly_score")?,
            weigh: kernel("dfly_weigh")?,
            read: kernel("dfly_read")?,
            open: kernel("dfly_open")?,
            fuse: kernel("dfly_fuse")?,
            add: kernel("dfly_add")?,
            low: kernel("dfly_low")?,
            pick_parts: kernel("dfly_pick_parts")?,
            pick: kernel("dfly_pick")?,
            next: kernel("dfly_next")?,
            null: 0,
        })
    }
}

fn need(what: &'static str, got: usize, needed: usize) -> Result<(), Hy4Error> {
    if got >= needed {
        Ok(())
    } else {
        Err(Hy4Error::TooShort { what, needed, got })
    }
}

/// A grid of `x` by `y` blocks of `threads`.
fn grid(x: usize, y: usize, threads: u32) -> LaunchDims {
    LaunchDims {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}
