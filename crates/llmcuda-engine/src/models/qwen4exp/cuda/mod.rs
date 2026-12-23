//! `qwen4exp` (Qwen4-35B-A3B) on the CUDA backend.
//!
//! Qwen4 runs Qwen3.6's layers — the same Gated DeltaNet, gated attention and
//! routed MoE blocks, launched here through the same [`crate::models::qwen35moe::block`] code —
//! inside a different residual: `streams` copies of the hidden state, read by
//! a mixer before each block and written by a per-stream combine after it,
//! with an n-gram hash embedding (Engram) added at one layer and no norms
//! anywhere. See `llmcuda_kernels::qwen4`, the CPU reference this is held to,
//! for the arithmetic and its source in llama.cpp.
//!
//! # Three pieces
//!
//! - [`Qwen4Model`]: one device's weights. Loaded once, shared by every
//!   shape.
//! - [`Qwen4Pass`]: the kernels and scratch for a fixed number of positions.
//!   A prefill chunk and a decode step are passes of different widths over
//!   the same model and the same state.
//! - [`Qwen4State`]: one sequence — recurrent state, key/value caches, the
//!   n-gram window and its convolution history.
//!
//! # Where the n-gram table lives
//!
//! The table is a third of the file (10.7 GiB at IQ4_NL) and a position
//! reads sixteen 72-byte rows of it. [`EngramPlacement`] says where those
//! rows come from: device memory, host memory, or the file's mapping. On a
//! host whose disk is slow a mapped row that is not in the page cache costs
//! a seek, sixteen times a token; [`Qwen4Model::preload_engram`] reads the
//! whole table into the page cache ahead of the first pass.
//!
//! # Sparse attention
//!
//! An attention layer reads every earlier position only while the sequence
//! has no more complete blocks than its indexer keeps (2,048 positions and
//! the open block, for the shipped file). Past that each query reads the
//! blocks the indexer scores highest for it, and the open block. The
//! sequence carries one indexer key a block and layer; a pass folds its
//! positions into those, and when any of its queries has more blocks than it
//! keeps, selects per query and attends over gathered rows
//! (`GatedAttentionBlock::forward_sparse`) — a launch a row, where the dense
//! read is one tile.
//!
//! # What is not here
//!
//! The shared prefix tree's snapshots (the runtime keeps its own
//! checkpoints, `checkpoint.rs`), a quantized KV cache, a replacement
//! n-gram table and host-resident experts: those are the HIP forward's.

mod batch;
#[path = "../checkpoint.rs"]
mod checkpoint;
mod dflash2;
mod engram;
mod images;
mod index;
mod layers;
mod loader;
mod model;
mod mtp;
#[path = "../mtp_state.rs"]
mod mtp_state;
mod pass;
#[cfg(test)]
mod piece_tests;
#[path = "../placements.rs"]
mod placements;
#[path = "../serve/mod.rs"]
pub(crate) mod serve;
mod state;
mod streams;
#[path = "../tower.rs"]
mod tower;
mod widths;

pub use checkpoint::Qwen4Checkpoint;
pub use dflash2::{Dflash2, Dflash2Context};
pub use model::Qwen4Model;
use model::{Matrix, MixerWeights};
use pass::NO_LAYER;
pub use pass::{Qwen4Pass, Waypoint};
pub use state::Qwen4State;
pub(crate) use widths::{GROUP_MIN_ROWS, serving_widths};
pub use widths::{
    MAX_BATCHED_DECODES, MIN_PARTIAL_ROWS, SERVING_GROUP_PASSES, SERVING_PASS_ROWS, next_piece,
};

pub use super::EngramPlacement;
use super::{Qwen4Error, err};
use crate::device::cuda as device;
use crate::models::qwen35moe::vision::cuda as vision;
