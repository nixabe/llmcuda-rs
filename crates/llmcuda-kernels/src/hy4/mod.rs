//! Hy4.1-flash (`hy_v4_flash`), as scalar references: the arithmetic its
//! device kernels are held to.
//!
//! Attention is here, and described below. The residual streams and their
//! gates are [`streams`], the n-gram embedding [`engram`], routing and the
//! routed experts [`experts`], and the drafter published with the model
//! [`dfly`]. Everything is fp32 over plain slices, one
//! position at a time, and each function names what of llama.cpp's graph it
//! follows.
//!
//! # Attention
//!
//! One multi-head latent geometry serves every layer. A position leaves one
//! cache row, [`KEY`] wide — its normalized [`LATENT`] followed by a rotated
//! [`ROPE`]-wide key — and every query head reads that same row, for its key
//! and, from the latent alone, for its value. The per-head parts are two
//! small matrices: `k_b` carries a head's query into the latent before the
//! products, `v_b` carries what it read back out of it after them.
//!
//! What a position sees is the only difference between the two layer kinds:
//!
//! - a **window** layer reads the last [`WINDOW`] positions
//!   ([`window_keys`]);
//! - a **sparse** layer reads its own pool of [`POOL`] consecutive positions,
//!   up to itself, and the [`PICKS`] complete pools before it that an indexer
//!   scores best ([`sparse_keys`], [`best_pools`]).
//!
//! Many consecutive rows read almost the same window, and then it is less
//! work to take each cache row out of the latent once a head
//! ([`unfold_row`], [`attend_unfolded`]). The two forms are one function.
//!
//! The softmax of both carries one learned logit a head whose value is zero,
//! the sink.
//!
//! Ported from llama.cpp at 79513e8: `llama_model_hy_v4_flash::graph::
//! build_attention`, `build_pool_select` and `build_indexer_rope`
//! (`src/models/hy-v4-flash.cpp`), `llama_kv_cache::set_input_kpool`
//! (`src/llama-kv-cache.cpp`), and the sinks and the indexer's score as
//! `ggml_compute_forward_soft_max_f32` and
//! `ggml_compute_forward_lightning_indexer` compute them
//! (`ggml/src/ggml-cpu/ops.cpp`).
//!
//! A position here is an index in its sequence, from zero: what the pools
//! are cut by and what the caches are addressed by. The rotary position is
//! [`MropePos`](crate::mrope::MropePos), which differs from it once the
//! sequence holds an image.

mod attend;
pub mod dfly;
pub mod engram;
pub mod experts;
mod indexer;
mod latent;
mod layer;
mod rope;
pub mod streams;
#[cfg(test)]
mod tests;
mod unfold;

pub use attend::{attend, sparse_keys, window_keys};
pub use indexer::{
    Indexer, best_pools, index_query, index_weights, pool_key, pool_keys, score_pools,
};
pub use latent::{absorbed_query, latent_row, project_heads};
pub use layer::{LayerInputs, LayerWeights, layer_attention, layer_picks};
pub use rope::{Turn, rotate, rotate_tail, turn};
pub use unfold::{Unfolded, attend_unfolded, turned_query, unfold_row};

/// Width of the part of a query head that is not rotated, `k_b`'s input.
pub const NOPE: usize = 192;
/// Width of the rotated part of a query, a key, an indexer query and a pool
/// key.
pub const ROPE: usize = 64;
/// A query head as `q_b` leaves it: [`NOPE`] then [`ROPE`].
pub const QUERY: usize = NOPE + ROPE;
/// Width of the latent keys and values are both read from.
pub const LATENT: usize = 512;
/// Width of a cache row, and of a query once `k_b` has taken it there.
pub const KEY: usize = LATENT + ROPE;
/// Width of a value head after `v_b`.
pub const VALUE: usize = 256;
/// Positions of rotary time a window layer reads, the query's own included.
pub const WINDOW: usize = 512;
/// Consecutive positions a pool holds.
pub const POOL: usize = 4;
/// Most complete pools a sparse layer reads besides the query's own: a
/// budget of 2,048 positions, less one pool.
pub const PICKS: usize = 511;
/// Query heads of the indexer.
pub const INDEX_HEADS: usize = 16;
/// Width of an indexer head and of a pool's key.
pub const INDEX_DIM: usize = 128;
/// Rotary base of the sparse layers and their indexer.
pub const SPARSE_BASE: f32 = 1.0e7;
/// Rotary base of the window layers.
pub const WINDOW_BASE: f32 = 1.0e4;
/// What a score is multiplied by before the softmax: `1 / sqrt(256)`.
pub const SCORE_SCALE: f32 = 0.0625;

/// `x / sqrt(mean(x^2) + eps)`: ggml's `rms_norm`, which has no weight.
pub(crate) fn rms_unit(x: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    x.iter().map(|v| v * scale).collect()
}

/// `a . b`, in sixteen running fp32 sums.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sums = [0.0f32; 16];
    let (a, a_rest) = a.as_chunks::<16>();
    let (b, b_rest) = b.as_chunks::<16>();
    for (a, b) in a.iter().zip(b) {
        for i in 0..16 {
            sums[i] += a[i] * b[i];
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}
