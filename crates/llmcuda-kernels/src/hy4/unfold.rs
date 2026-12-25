//! The multi-head form the latent one stands for: each head's own keys and
//! values, for a pass whose rows share most of what they read.

use super::rope::{Turn, rotate_tail};
use super::{KEY, LATENT, NOPE, QUERY, SCORE_SCALE, VALUE, dot, project_heads};

/// What the heads see of one cache row.
pub struct Unfolded {
    /// `[heads][QUERY]`: `k_b`'s transpose applied to the latent, then the
    /// row's rotated part, every head's alike.
    pub keys: Vec<f32>,
    /// `[heads][VALUE]`: `v_b` applied to the latent.
    pub values: Vec<f32>,
}

/// A cache row, `[KEY]`, taken out of the latent by `k_b`,
/// `[heads][LATENT][NOPE]`, and `v_b`, `[heads][VALUE][LATENT]`.
pub fn unfold_row(row: &[f32], k_b: &[f32], v_b: &[f32], heads: usize) -> Unfolded {
    assert_eq!(row.len(), KEY);
    assert_eq!(k_b.len(), heads * LATENT * NOPE);
    let (latent, tail) = row.split_at(LATENT);
    let mut keys = Vec::with_capacity(heads * QUERY);
    for k_b in k_b.as_chunks::<{ LATENT * NOPE }>().0 {
        let mut key = [0.0f32; NOPE];
        for (w, l) in k_b.as_chunks::<NOPE>().0.iter().zip(latent) {
            key.iter_mut().zip(w).for_each(|(k, w)| *k += w * l);
        }
        keys.extend_from_slice(&key);
        keys.extend_from_slice(tail);
    }
    let values = project_heads(v_b, &latent.repeat(heads), heads);
    Unfolded { keys, values }
}

/// One position's queries as they meet unfolded keys: `[heads][QUERY]`,
/// `q_b`'s output with its last part rotated.
pub fn turned_query(q: &[f32], turn: &Turn) -> Vec<f32> {
    let mut q = q.to_vec();
    for head in q.as_chunks_mut::<QUERY>().0.iter_mut() {
        rotate_tail(head, turn);
    }
    q
}

/// [`attend`](super::attend) and `v_b` after it: one position's heads over
/// the unfolded rows it sees, `[heads][VALUE]`.
pub fn attend_unfolded<'a>(
    q: &[f32],
    seen: impl Iterator<Item = &'a Unfolded> + Clone,
    sinks: &[f32],
) -> Vec<f32> {
    assert_eq!(q.len(), sinks.len() * QUERY);
    let mut out = vec![0.0f32; sinks.len() * VALUE];
    let heads = q.as_chunks::<QUERY>().0.iter().zip(sinks);
    for (h, ((q, &sink), out)) in heads.zip(out.as_chunks_mut::<VALUE>().0).enumerate() {
        let scores: Vec<f32> = seen
            .clone()
            .map(|x| dot(q, &x.keys[h * QUERY..][..QUERY]) * SCORE_SCALE)
            .collect();
        let top = scores.iter().fold(sink, |top, &s| top.max(s));
        let mut total = f64::from(sink - top).exp();
        for (x, &score) in seen.clone().zip(&scores) {
            let weight = f64::from(score - top).exp();
            total += weight;
            let value = &x.values[h * VALUE..][..VALUE];
            for (o, &v) in out.iter_mut().zip(value) {
                *o += weight as f32 * v;
            }
        }
        for o in out {
            *o = (f64::from(*o) / total) as f32;
        }
    }
    out
}
