//! The pooled indexer of a sparse layer: which pools a query reads.

use super::rope::{Turn, rotate_tail, turn};
use super::{INDEX_DIM, INDEX_HEADS, POOL, SPARSE_BASE, dot};
use crate::mrope::MropePos;
use crate::norm::rms_norm;

/// A sparse layer's indexer weights on the key side.
#[derive(Clone, Copy)]
pub struct Indexer<'a> {
    /// `[INDEX_DIM]`, the norm of a position's key.
    pub k_norm: &'a [f32],
    /// `[INDEX_DIM][INDEX_DIM]`, a row an output channel.
    pub value: &'a [f32],
    /// `[INDEX_DIM][INDEX_DIM]`, a row an output channel.
    pub gate: &'a [f32],
    /// `[POOL][INDEX_DIM]`, added to a member's gate by its place in the
    /// pool.
    pub ape: &'a [f32],
    /// `[INDEX_DIM]`, the norm of a pool's key.
    pub comp_norm: &'a [f32],
    pub eps: f32,
}

impl Indexer<'_> {
    /// The value and the gate of one position, `[INDEX_DIM]` each, from
    /// `indexer_k`'s output.
    pub fn member(&self, raw: &[f32]) -> (Vec<f32>, Vec<f32>) {
        assert_eq!(raw.len(), INDEX_DIM);
        let key = rms_norm(raw, self.k_norm, self.eps);
        let through = |w: &[f32]| {
            w.as_chunks::<INDEX_DIM>()
                .0
                .iter()
                .map(|r| dot(r, &key))
                .collect()
        };
        (through(self.value), through(self.gate))
    }
}

/// The key of one complete pool from its members' `indexer_k` outputs,
/// `[POOL][INDEX_DIM]`: a channel at a time, the softmax over the members of
/// their gates weighs their values; the sum is normalized and its last half
/// rotated at the first member's position.
pub fn pool_key(ix: &Indexer, raw: &[f32], first: &Turn) -> Vec<f32> {
    assert_eq!(raw.len(), POOL * INDEX_DIM, "a pool is complete");
    let members: Vec<_> = raw
        .as_chunks::<INDEX_DIM>()
        .0
        .iter()
        .map(|r| ix.member(r))
        .collect();
    let pooled: Vec<f32> = (0..INDEX_DIM)
        .map(|c| {
            let gate = |m: usize| members[m].1[c] + ix.ape[m * INDEX_DIM + c];
            let top = (0..POOL).map(gate).fold(f32::NEG_INFINITY, f32::max);
            let weight = |m: usize| (gate(m) - top).exp();
            let total: f32 = (0..POOL).map(weight).sum();
            (0..POOL).map(|m| weight(m) / total * members[m].0[c]).sum()
        })
        .collect();
    let mut key = rms_norm(&pooled, ix.comp_norm, ix.eps);
    rotate_tail(&mut key, first);
    key
}

/// The keys of every complete pool of a sequence, `[pools][INDEX_DIM]`.
///
/// `raw` is `[positions][INDEX_DIM]`; members of a pool are consecutive in
/// the sequence whatever their rotary positions, so an image is cut like
/// text.
pub fn pool_keys(ix: &Indexer, raw: &[f32], positions: &[MropePos]) -> Vec<f32> {
    assert_eq!(raw.len(), positions.len() * INDEX_DIM);
    raw.as_chunks::<{ POOL * INDEX_DIM }>()
        .0
        .iter()
        .zip(positions.as_chunks::<POOL>().0.iter())
        .flat_map(|(raw, at)| pool_key(ix, raw, &turn(at[0], SPARSE_BASE)))
        .collect()
}

/// One position's indexer queries, `[INDEX_HEADS][INDEX_DIM]`, from
/// `indexer_q_b`'s output: each head's last half rotated.
pub fn index_query(raw: &[f32], at: &Turn) -> Vec<f32> {
    assert_eq!(raw.len(), INDEX_HEADS * INDEX_DIM);
    let mut q = raw.to_vec();
    for head in q.as_chunks_mut::<INDEX_DIM>().0.iter_mut() {
        rotate_tail(head, at);
    }
    q
}

/// One position's head weights, from `indexer_proj`'s output: divided by
/// `sqrt(INDEX_DIM * INDEX_HEADS)`.
pub fn index_weights(raw: &[f32]) -> Vec<f32> {
    let scale = 1.0 / ((INDEX_DIM * INDEX_HEADS) as f32).sqrt();
    raw.iter().map(|w| w * scale).collect()
}

/// A query's score of each of the first `visible` pools: the weighted sum
/// over the heads of the positive parts of their products.
pub fn score_pools(q: &[f32], weights: &[f32], pools: &[f32], visible: usize) -> Vec<f32> {
    assert_eq!(q.len(), INDEX_HEADS * INDEX_DIM);
    assert_eq!(weights.len(), INDEX_HEADS);
    pools
        .as_chunks::<INDEX_DIM>()
        .0
        .iter()
        .take(visible)
        .map(|pool| {
            q.as_chunks::<INDEX_DIM>()
                .0
                .iter()
                .zip(weights)
                .map(|(q, w)| dot(q, pool).max(0.0) * w)
                .sum()
        })
        .collect()
}

/// The `keep` best scores' indices, ascending; every index when there are no
/// more than `keep`. Of equal scores the earlier pools are kept.
///
/// `ggml_top_k` leaves ties open; a rule makes the choice a function of the
/// scores.
pub fn best_pools(scores: &[f32], keep: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    if scores.len() > keep {
        order.sort_by(|&a, &b| {
            scores[b as usize]
                .total_cmp(&scores[a as usize])
                .then(a.cmp(&b))
        });
        order.truncate(keep);
        order.sort_unstable();
    }
    order
}
