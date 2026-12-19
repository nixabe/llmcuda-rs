//! `muse-glimmer` (Muse Glimmer 1.5) reference arithmetic: what its layer
//! does that no other model here does.
//!
//! The block, from llama.cpp's `llama_model_muse_glimmer::graph`
//! (`src/models/muse-glimmer.cpp` at 79513e8):
//!
//! ```text
//!   h0    = rms_norm(embed(token), eps)                     embedding norm, no weight
//!   xn    = rms_norm(h, attn_norm, eps)
//!   q,k,v = xn Wq, xn Wk, xn Wv;  g = xn Wgate
//!   q,k   = rms_norm per head (q_norm, k_norm, eps)
//!   q,k   = rope_norm(q,k, pos)                             sliding layers only
//!   a     = softmax(q k^T / sqrt(d)) v                      window on sliding layers
//!   o     = (a * sigmoid(g)) Wo
//!   h     = h + rms_norm(o, post_attention_norm, 1e-8)
//!   f     = (silu(rms_norm(h, ffn_norm, eps) Wg) * (.. Wu)) Wd
//!   h     = h + rms_norm(f, post_ffw_norm, 1e-8)
//!   logits = cap * tanh(scale * (rms_norm(h, output_norm, eps) Wout) / cap)
//! ```
//!
//! Everything else — RMS norm, SiLU, the sigmoid gate, a dequantized row —
//! is [`crate::norm`] and [`crate::quant`]'s.

use crate::norm::{rms_norm, sigmoid};

/// The angle of rotary pair `pair` of a `dims`-wide head at `position`,
/// reduced to `[-pi, pi]`, in exact arithmetic: `position * base^(-2 pair /
/// dims)` in double precision.
///
/// llama.cpp and the published PyTorch code form the angle in fp32, whose
/// rounding at position 500,000 is a few hundredths of a radian on the
/// fastest pairs. A sliding layer reads only the last 2,048 positions, so
/// what it must reproduce is the *difference* of two angles, and the
/// absolute rounding is noise on that difference. The device kernels form
/// the angle as this function does.
pub fn rope_angle(position: usize, pair: usize, dims: usize, base: f32) -> f64 {
    let freq = f64::from(base).powf(-2.0 * pair as f64 / dims as f64);
    let theta = position as f64 * freq;
    theta - (theta / std::f64::consts::TAU).round() * std::f64::consts::TAU
}

/// Rotate one head by `position`, `LLAMA_ROPE_TYPE_NORM`: dimensions
/// `2i` and `2i + 1` are a pair (ggml's `rotate_pairs` with stride 1).
pub fn rope_norm(head: &mut [f32], position: usize, base: f32) {
    let dims = head.len();
    assert!(dims.is_multiple_of(2), "rope_norm: an odd head");
    for pair in 0..dims / 2 {
        let (s, c) = rope_angle(position, pair, dims, base).sin_cos();
        let (s, c) = (s as f32, c as f32);
        let (x0, x1) = (head[2 * pair], head[2 * pair + 1]);
        head[2 * pair] = x0 * c - x1 * s;
        head[2 * pair + 1] = x0 * s + x1 * c;
    }
}

/// RMS-normalize each `dims`-wide head of `x` in place with one shared
/// weight: the QK norm.
pub fn head_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    let dims = weight.len();
    for head in x.chunks_exact_mut(dims) {
        let normed = rms_norm(head, weight, eps);
        head.copy_from_slice(&normed);
    }
}

/// RMS norm without a weight: the embedding norm.
pub fn rms_norm_plain(x: &[f32], eps: f32) -> Vec<f32> {
    rms_norm(x, &vec![1.0; x.len()], eps)
}

/// `h + rms_norm(o, weight, eps)`: the residual add after the attention and
/// after the MLP, whose norm sits on the branch, not the stream.
pub fn post_norm_residual(h: &[f32], o: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    rms_norm(o, weight, eps)
        .iter()
        .zip(h)
        .map(|(n, x)| x + n)
        .collect()
}

/// `a * sigmoid(g)`, elementwise: the attention output gate.
pub fn output_gate(a: &[f32], g: &[f32]) -> Vec<f32> {
    a.iter().zip(g).map(|(&a, &g)| a * sigmoid(g)).collect()
}

/// The logit transform: `cap * tanh(scale * x / cap)`, or `scale * x`
/// without a cap. llama.cpp multiplies by `scale`, then by `1 / cap`, takes
/// the tanh and multiplies by `cap`, each rounded; so does this.
pub fn cap_logits(x: &mut [f32], scale: f32, cap: f32) {
    for v in x {
        *v *= scale;
        if cap > 0.0 {
            *v = (*v * (1.0 / cap)).tanh() * cap;
        }
    }
}

/// Grouped-query attention of query rows at positions `first..first +
/// rows` over a cache of every position up to the last row, with an
/// optional window: a row at position `p` reads position `j` when `j <= p`
/// and, with a window `w`, `p - j < w`.
///
/// - `q`: `[rows][q_heads][dims]`
/// - `k`, `v`: `[positions][kv_heads][dims]`, position `j` at row `j`
/// - returns `[rows][q_heads][dims]`
///
/// Query head `h` reads KV head `h / (q_heads / kv_heads)`. Two-pass
/// softmax in fp32, scores scaled by `scale`.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    first: usize,
    rows: usize,
    q_heads: usize,
    kv_heads: usize,
    dims: usize,
    window: Option<usize>,
    scale: f32,
) -> Vec<f32> {
    assert_eq!(q.len(), rows * q_heads * dims);
    let positions = first + rows;
    assert!(k.len() >= positions * kv_heads * dims);
    assert!(v.len() >= positions * kv_heads * dims);
    let group = q_heads / kv_heads;
    let mut out = vec![0.0f32; q.len()];
    for r in 0..rows {
        let p = first + r;
        let lo = window.map_or(0, |w| (p + 1).saturating_sub(w));
        for h in 0..q_heads {
            let kv = h / group;
            let qr = &q[(r * q_heads + h) * dims..][..dims];
            let scores: Vec<f32> = (lo..=p)
                .map(|j| {
                    let kr = &k[(j * kv_heads + kv) * dims..][..dims];
                    qr.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = weights.iter().sum();
            let o = &mut out[(r * q_heads + h) * dims..][..dims];
            for (j, w) in (lo..=p).zip(&weights) {
                let vr = &v[(j * kv_heads + kv) * dims..][..dims];
                for (o, x) in o.iter_mut().zip(vr) {
                    *o += w / sum * x;
                }
            }
        }
    }
    out
}

/// `out[r][n] = sum_k x[r][k] * w[n][k]`: `w` row-major `[n][k]`, as a
/// dequantized GGUF matrix is.
pub fn matmul(x: &[f32], w: &[f32], rows: usize, n: usize, k: usize) -> Vec<f32> {
    assert_eq!(x.len(), rows * k);
    assert_eq!(w.len(), n * k);
    let mut out = vec![0.0f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * k..][..k];
        for (o, wr) in out[r * n..][..n].iter_mut().zip(w.chunks_exact(k)) {
            *o = xr.iter().zip(wr).map(|(a, b)| a * b).sum();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Xorshift64Star;

    #[test]
    fn rope_norm_rotates_adjacent_pairs_and_keeps_norms() {
        let mut rng = Xorshift64Star::new(7);
        let head = rng.vec_f32(128, -1.0, 1.0);
        let mut rotated = head.clone();
        rope_norm(&mut rotated, 1234, 500_000.0);
        for pair in 0..64 {
            let before = head[2 * pair].hypot(head[2 * pair + 1]);
            let after = rotated[2 * pair].hypot(rotated[2 * pair + 1]);
            assert!((before - after).abs() < 1e-5);
        }
        // Pair 0 turns by the position itself.
        let (s, c) = (1234f64).sin_cos();
        let expect = head[0] * c as f32 - head[1] * s as f32;
        assert!((rotated[0] - expect).abs() < 1e-5);
        // Position zero is the identity.
        let mut same = head.clone();
        rope_norm(&mut same, 0, 500_000.0);
        assert_eq!(same, head);
    }

    /// What a sliding layer must reproduce: the rotation between two
    /// positions depends on their distance only, deep in a sequence too.
    #[test]
    fn rotated_scores_depend_on_distance_alone() {
        let mut rng = Xorshift64Star::new(11);
        let q = rng.vec_f32(128, -1.0, 1.0);
        let k = rng.vec_f32(128, -1.0, 1.0);
        let score = |pq: usize, pk: usize| {
            let (mut a, mut b) = (q.clone(), k.clone());
            rope_norm(&mut a, pq, 500_000.0);
            rope_norm(&mut b, pk, 500_000.0);
            a.iter().zip(&b).map(|(x, y)| x * y).sum::<f32>()
        };
        let near = score(1000, 900);
        let deep = score(600_100, 600_000);
        assert!((near - deep).abs() < 1e-4, "{near} vs {deep}");
    }

    #[test]
    fn a_window_reads_its_last_positions_only() {
        let mut rng = Xorshift64Star::new(3);
        let (heads, kv, d) = (4, 2, 8);
        let positions = 10;
        let k = rng.vec_f32(positions * kv * d, -1.0, 1.0);
        let v = rng.vec_f32(positions * kv * d, -1.0, 1.0);
        let q = rng.vec_f32(heads * d, -1.0, 1.0);
        // Row at position 9, window 3: positions 7, 8, 9 only. Zero the
        // others' values and the answer must not move.
        let full = attention(&q, &k, &v, 9, 1, heads, kv, d, Some(3), 0.5);
        let mut v2 = v.clone();
        v2[..7 * kv * d].fill(0.0);
        let masked = attention(&q, &k, &v2, 9, 1, heads, kv, d, Some(3), 0.5);
        assert_eq!(full, masked);
        // And with no window it does.
        let wide = attention(&q, &k, &v2, 9, 1, heads, kv, d, None, 0.5);
        assert_ne!(wide, attention(&q, &k, &v, 9, 1, heads, kv, d, None, 0.5));
    }

    #[test]
    fn the_cap_bounds_the_logits() {
        let mut x = vec![-1e4, -10.0, 0.0, 10.0, 1e4];
        cap_logits(&mut x, 0.5, 20.0);
        assert!(x.iter().all(|v| v.abs() <= 20.0));
        assert_eq!(x[2], 0.0);
        assert!((x[3] - 20.0 * (0.25f32).tanh()).abs() < 1e-5);
    }
}
