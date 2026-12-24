//! The softmax read of the latent cache.

use std::ops::RangeInclusive;

use super::{KEY, LATENT, POOL, SCORE_SCALE, WINDOW, dot};
use crate::mrope::MropePos;

/// The positions a window layer's query at position `p` reads: those whose
/// rotary time is less than [`WINDOW`] before its own.
///
/// For text that is the last [`WINDOW`] positions. The tokens of an image
/// share one time (`llama_hparams::is_masked_swa` over the cells' first
/// position plane), so a window over an image holds more.
pub fn window_keys(positions: &[MropePos], p: usize) -> RangeInclusive<usize> {
    let now = positions[p].t as usize;
    let from = positions[..=p].partition_point(|at| at.t as usize + WINDOW <= now);
    from..=p
}

/// The positions a sparse layer's query at position `p` reads: the members
/// of the pools in `picks`, then its own pool's up to itself.
pub fn sparse_keys(p: usize, picks: &[u32]) -> Vec<usize> {
    let own = p / POOL;
    let mut keys: Vec<usize> = picks
        .iter()
        .flat_map(|&pool| {
            assert!((pool as usize) < own, "a pick is a pool before the query's");
            let first = pool as usize * POOL;
            first..first + POOL
        })
        .collect();
    keys.extend(own * POOL..=p);
    keys
}

/// One position's heads over the rows of the cache it sees.
///
/// - `q`: `[heads][KEY]`, from [`absorbed_query`](super::absorbed_query)
/// - `cache`: `[positions][KEY]`, position `j` at row `j`
/// - `keys`: the positions seen
/// - `sinks`: `[heads]`, a logit beside the scaled scores, with a value of
///   zero
/// - returns `[heads][LATENT]`
///
/// Two-pass softmax: the maximum over the scores and the sink, then the
/// weights.
pub fn attend(q: &[f32], cache: &[f32], keys: &[usize], sinks: &[f32]) -> Vec<f32> {
    assert_eq!(q.len(), sinks.len() * KEY);
    let row = |j: usize| &cache[j * KEY..][..KEY];
    let mut out = vec![0.0f32; sinks.len() * LATENT];
    let mut scores = vec![0.0f32; keys.len()];
    let heads = q.as_chunks::<KEY>().0.iter().zip(sinks);
    for ((q, &sink), out) in heads.zip(out.as_chunks_mut::<LATENT>().0.iter_mut()) {
        let mut top = sink;
        for (score, &j) in scores.iter_mut().zip(keys) {
            *score = dot(q, row(j)) * SCORE_SCALE;
            top = top.max(*score);
        }
        let mut total = f64::from(sink - top).exp();
        for (&score, &j) in scores.iter().zip(keys) {
            let weight = f64::from(score - top).exp();
            total += weight;
            let weight = weight as f32;
            for (o, &v) in out.iter_mut().zip(&row(j)[..LATENT]) {
                *o += weight * v;
            }
        }
        for o in out {
            *o = (f64::from(*o) / total) as f32;
        }
    }
    out
}
