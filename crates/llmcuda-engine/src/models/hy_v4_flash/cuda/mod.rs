//! `hy_v4_flash` on CUDA, on one card or split over several.
//!
//! The kernels are `llmcuda_cuda::kernels::{hy4, hy4_trunk, moe_low}`, whose
//! modules have what each computes; llama.cpp's graph is the reference for
//! the whole (`src/models/hy-v4-flash.cpp` at 79513e8).
//!
//! **A pass** ([`HyModel::forward`]) is any number of consecutive positions
//! of each of up to [`MAX_SEQUENCES`] sequences. A narrow one, a decode
//! step, runs its dense products on a GEMV whose result for a row does not
//! depend on the rows beside it; a wide one runs them on the tensor cores,
//! in binary16.
//!
//! **On several cards** ([`llmcuda_cuda::comm::Team`]) each has a thread
//! that submits its part of the pass (`forward`). What a card holds is its
//! [`Share`]. Splitting by layer divides the weights and the caches, and the
//! cards take turns: a prompt's pieces follow one another through them, but
//! a decoded token waits for each. Splitting by tensor divides the weights
//! and the work of every layer, and leaves the caches whole on every card:
//! each query head reads all of a cache row.
//!
//! **Not on a card**: the token embedding and the n-gram table, of which a
//! pass reads a few rows (`host`), and the rows of the images it has still
//! to read ([`HyImages`]), which the first card's tower makes
//! ([`HyVision`]).

pub mod dfly;
mod divided;
mod engram;
mod extent;
mod forward;
mod found;
mod host;
mod images;
mod kernels;
mod loader;
mod model;
mod scratch;
mod share;
mod state;
mod steps;
mod vision;
mod weights;

use cudarc::driver::DriverError;
use llmcuda_cuda::comm::{CommError, TeamError};
use llmcuda_cuda::kernels::{hy4, hy4_trunk, moe_low};
use llmcuda_model::config::{FfnConfig, MoeConfig};
use llmcuda_model::{Hy4Config, ModelConfig};

pub(super) use dfly::planned_bytes as drafter_bytes;
pub use forward::{Seen, Tap};
pub use images::HyImages;
pub use model::HyModel;
pub(super) use model::joined_by;
pub(super) use scratch::scratch_bytes;
pub use share::Share;
pub use state::{HyCheckpoint, HyState};
pub(super) use state::{cache_bytes, checkpoint_bytes};
pub use vision::HyVision;

/// Most sequences one pass advances.
pub const MAX_SEQUENCES: usize = 8;

/// What went wrong, in words.
#[derive(Debug)]
pub struct HyError(pub String);

impl core::fmt::Display for HyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "hy_v4_flash: {}", self.0)
    }
}

impl core::error::Error for HyError {}

impl From<DriverError> for HyError {
    fn from(e: DriverError) -> Self {
        Self(e.to_string())
    }
}

impl From<CommError> for HyError {
    fn from(e: CommError) -> Self {
        Self(e.to_string())
    }
}

impl From<TeamError<HyError>> for HyError {
    fn from(e: TeamError<HyError>) -> Self {
        Self(e.to_string())
    }
}

pub(crate) type Res<T> = Result<T, HyError>;

pub(crate) fn err(e: impl core::fmt::Display) -> HyError {
    HyError(e.to_string())
}

/// What a model's buffers are made for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Rows of the widest pass.
    pub pass_rows: usize,
    /// Positions of the longest sequence.
    pub positions: usize,
}

fn moe(config: &ModelConfig) -> Res<MoeConfig> {
    match config.ffn {
        FfnConfig::Moe(moe) => Ok(moe),
        _ => Err(err("the model has no routed experts")),
    }
}

/// The routed experts a card with `share` holds.
fn experts_shape(config: &ModelConfig, hy: &Hy4Config, share: &Share) -> Res<moe_low::LowShape> {
    let moe = moe(config)?;
    Ok(moe_low::LowShape {
        hidden: hy.latent as usize,
        intermediate: share.ff(moe.expert_intermediate as usize).len(),
        output: hy.latent as usize,
        num_experts: moe.num_experts as usize,
        top_k: moe.experts_per_token as usize,
    })
}

/// Whether the kernels are built for this model's sizes: the attention's
/// are constants of theirs.
fn check(config: &ModelConfig, hy: &Hy4Config) -> Res<()> {
    let built = [
        ("streams", hy.streams, hy4_trunk::STREAMS),
        ("latent", hy.kv_rank, hy4::LATENT),
        ("rotated key", config.attention.rope_dim, hy4::ROPE),
        ("query head", config.attention.head_dim, hy4::QUERY),
        ("value head", hy.value_dim, hy4::VALUE),
        ("window", hy.sliding_window, hy4::WINDOW),
        ("pool", hy.pool, hy4::POOL),
        ("picked pools", hy.picked_pools(), hy4::PICKS),
        ("indexer heads", hy.indexer_heads, hy4::INDEX_HEADS),
        ("indexer head", hy.indexer_dim, hy4::INDEX_DIM),
    ];
    for (what, has, built) in built {
        if has as usize != built {
            return Err(err(format!(
                "{what} of {has}, where the kernels have {built}"
            )));
        }
    }
    let bases = [hy.rope_base_bits, hy.sliding_rope_base_bits].map(f32::from_bits);
    if bases != [1e7, 1e4] {
        return Err(err(format!("rotary bases {bases:?}")));
    }
    Ok(())
}
