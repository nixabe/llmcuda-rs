//! A layer's attention put together, from the outputs of its projections to
//! the input of its output gate.

use std::ops::Range;

use super::attend::{attend, sparse_keys, window_keys};
use super::indexer::{Indexer, best_pools, index_query, index_weights, pool_keys, score_pools};
use super::latent::{absorbed_query, latent_row, project_heads};
use super::rope::turn;
use super::{INDEX_DIM, INDEX_HEADS, KEY, PICKS, POOL, QUERY, SPARSE_BASE, VALUE, WINDOW_BASE};
use crate::mrope::MropePos;

/// What of a layer's weights its attention needs, dequantized.
#[derive(Clone, Copy)]
pub struct LayerWeights<'a> {
    pub heads: usize,
    /// `[heads][LATENT][NOPE]`
    pub k_b: &'a [f32],
    /// `[heads][VALUE][LATENT]`
    pub v_b: &'a [f32],
    /// `[heads]`
    pub sinks: &'a [f32],
    /// `[LATENT]`
    pub kv_norm: &'a [f32],
    pub eps: f32,
    /// A sparse layer's indexer; `None` makes it a window layer.
    pub indexer: Option<Indexer<'a>>,
}

/// The outputs of a layer's projections for every position of a sequence,
/// from its first.
#[derive(Clone, Copy)]
pub struct LayerInputs<'a> {
    pub positions: &'a [MropePos],
    /// `[positions][heads][QUERY]`, `q_b`'s output.
    pub q: &'a [f32],
    /// `[positions][KEY]`, `kv_a`'s output.
    pub kv: &'a [f32],
    /// `[positions][INDEX_DIM]`, `indexer_k`'s output; empty on a window
    /// layer, as are the next two.
    pub index_k: &'a [f32],
    /// `[positions][INDEX_HEADS][INDEX_DIM]`, `indexer_q_b`'s output.
    pub index_q: &'a [f32],
    /// `[positions][INDEX_HEADS]`, `indexer_proj`'s output.
    pub index_w: &'a [f32],
}

/// The pools the queries at `rows` read besides their own, ascending.
pub fn layer_picks(ix: &Indexer, x: &LayerInputs, rows: Range<usize>) -> Vec<Vec<u32>> {
    let pools = pool_keys(ix, x.index_k, x.positions);
    over_rows(rows, |p| {
        let q = index_query(
            &x.index_q[p * INDEX_HEADS * INDEX_DIM..][..INDEX_HEADS * INDEX_DIM],
            &turn(x.positions[p], SPARSE_BASE),
        );
        let w = index_weights(&x.index_w[p * INDEX_HEADS..][..INDEX_HEADS]);
        best_pools(&score_pools(&q, &w, &pools, p / POOL), PICKS)
    })
}

/// The attention of the queries at `rows`: `[rows][heads * VALUE]`, what
/// the output gate multiplies.
pub fn layer_attention(w: &LayerWeights, x: &LayerInputs, rows: Range<usize>) -> Vec<f32> {
    let base = if w.indexer.is_some() {
        SPARSE_BASE
    } else {
        WINDOW_BASE
    };
    let cache: Vec<f32> = over_rows(0..x.positions.len(), |p| {
        latent_row(
            &x.kv[p * KEY..][..KEY],
            w.kv_norm,
            w.eps,
            &turn(x.positions[p], base),
        )
    })
    .concat();
    let picks = w.indexer.map(|ix| layer_picks(&ix, x, rows.clone()));
    let first = rows.start;
    let out = over_rows(rows, |p| {
        let q = &x.q[p * w.heads * QUERY..][..w.heads * QUERY];
        let q = absorbed_query(q, w.k_b, w.heads, &turn(x.positions[p], base));
        let keys = match &picks {
            Some(picks) => sparse_keys(p, &picks[p - first]),
            None => window_keys(x.positions, p).collect(),
        };
        project_heads(w.v_b, &attend(&q, &cache, &keys, w.sinks), w.heads)
    });
    debug_assert!(out.iter().all(|row| row.len() == w.heads * VALUE));
    out.concat()
}

/// `f` of every row, in order, dealt to the host's threads.
fn over_rows<T: Send>(rows: Range<usize>, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = rows.len().div_ceil(threads).max(1);
    let f = &f;
    std::thread::scope(|scope| {
        let parts: Vec<_> = rows
            .clone()
            .step_by(share)
            .map(|from| {
                let part = from..rows.end.min(from + share);
                scope.spawn(move || part.map(f).collect::<Vec<T>>())
            })
            .collect();
        parts
            .into_iter()
            .flat_map(|part| part.join().expect("a reference row does not panic"))
            .collect()
    })
}
