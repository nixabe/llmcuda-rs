//! Cache rows, queries, and the per-head projections on either side of the
//! products.

use super::rope::{Turn, rotate, rotate_tail};
use super::{KEY, LATENT, NOPE, QUERY, dot};
use crate::norm::rms_norm;

/// Each head's own matrix times its own vector.
///
/// - `w`: `[heads][output][input]`
/// - `x`: `[heads][input]`
/// - returns `[heads][output]`
pub fn project_heads(w: &[f32], x: &[f32], heads: usize) -> Vec<f32> {
    assert!(heads > 0 && x.len().is_multiple_of(heads));
    let input = x.len() / heads;
    assert!(w.len().is_multiple_of(heads * input));
    let output = w.len() / (heads * input);
    let mut out = Vec::with_capacity(heads * output);
    for (w, x) in w.chunks_exact(output * input).zip(x.chunks_exact(input)) {
        out.extend(w.chunks_exact(input).map(|row| dot(row, x)));
    }
    out
}

/// The cache row of one position from `kv_a`'s output, [`KEY`] wide: the
/// latent RMS-normalized, the key part rotated.
pub fn latent_row(kv: &[f32], norm: &[f32], eps: f32, turn: &Turn) -> Vec<f32> {
    assert_eq!(kv.len(), KEY);
    let mut row = rms_norm(&kv[..LATENT], norm, eps);
    row.extend_from_slice(&kv[LATENT..]);
    rotate_tail(&mut row, turn);
    row
}

/// One position's queries as they meet the cache rows.
///
/// - `q`: `[heads][QUERY]`, `q_b`'s output
/// - `k_b`: `[heads][LATENT][NOPE]`
/// - returns `[heads][KEY]`: `k_b` applied to the unrotated part, then the
///   rotated part
pub fn absorbed_query(q: &[f32], k_b: &[f32], heads: usize, turn: &Turn) -> Vec<f32> {
    assert_eq!(q.len(), heads * QUERY);
    let front: Vec<f32> = q
        .as_chunks::<QUERY>()
        .0
        .iter()
        .flat_map(|head| &head[..NOPE])
        .copied()
        .collect();
    let latent = project_heads(k_b, &front, heads);
    let mut out = Vec::with_capacity(heads * KEY);
    for (latent, head) in latent
        .as_chunks::<LATENT>()
        .0
        .iter()
        .zip(q.as_chunks::<QUERY>().0.iter())
    {
        let mut tail = head[NOPE..].to_vec();
        rotate(&mut tail, turn);
        out.extend_from_slice(latent);
        out.extend(tail);
    }
    out
}
