//! Launchers for the `muse-glimmer` kernels (Muse Glimmer 1.5).
//!
//! The model's contractions at prefill width run on [`super::hgemm`], or on
//! the vendor library over the binary16 a Q4_K or IQ4_XS matrix becomes
//! here ([`MuseKernels::half`]); what is here besides is everything between
//! them, the decode-width products over either format ([`MuseWeight`]),
//! and attention. The CPU references are `llmcuda_kernels::muse`,
//! `llmcuda_kernels::norm` and `llmcuda_kernels::quant`; each method names
//! what it computes. Shapes are row-major `[rows][width]` unless said
//! otherwise.
//!
//! Key and value caches are binary16 `[slot][kv_heads][128]`, position `p`
//! in slot `p & mask`: a ring for a sliding layer, `mask` -1 for a linear
//! cache. They are reached through a table of device addresses,
//! `[layer][max_segments][2]` (key, value), so one launch serves rows of
//! several sequences.
//!
//! CUDA only: nothing here goes through `crate::dev`'s other backends.

mod attention;
mod blocks;
mod kernels;
mod products;
mod shape;

pub use attention::{
    DECODE_GROUP, DECODE_MAX_SPLITS, PREFILL_MAX_RUNS, decode_chunk, decode_splits,
    decode_splits_within, decode_workspace, prefill_workspace,
};
pub use kernels::{HEAD_DIM, MAX_ROW, MAX_TOP_K, MuseKernels, top_k_scratch};
pub use products::{GEMV_MAX_ROWS, GEMV_ROWS, MMA_MAX_ROWS};
pub use shape::{Act22, Act22Host, AttnShape, Gate, MuseWeight, QkShape, QkvLayout};
pub(super) use shape::{need_planes, push_planes};
