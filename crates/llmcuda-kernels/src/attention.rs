//! Causal grouped-query attention reference: a plain two-pass softmax form
//! and an online-softmax streaming form, cross-checked against each other.
//!
//! Sized for Qwen3.6's Gated Attention layers: 16 query heads, 2 KV heads
//! (GQA ratio 8, see `AttentionConfig::gqa_ratio` in `llmcuda-model`), head
//! dimension 256. This is the oracle the sm_75 flash-attention kernel
//! (`llmcuda_cuda::kernels::attention`) gets checked
//! against, so the two forms here are kept algorithmically independent: the
//! naive form materializes the full score matrix, the streaming form never
//! does, and they must still agree.

/// Plain causal softmax attention for one (query head, batch) pair.
///
/// `q`: `[seq_len, head_dim]`, `k`/`v`: `[seq_len, head_dim]` — already the
/// key/value head selected for this query head via GQA broadcast (see
/// [`kv_head_for_query_head`]). Returns `[seq_len, head_dim]`.
///
/// Computes, for each query position `t`: attend only to keys `<= t`
/// (causal mask), `softmax(q_t . k_i / sqrt(head_dim))` weighting of `v_i`.
pub fn causal_attention_naive(q: &[Vec<f32>], k: &[Vec<f32>], v: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let seq_len = q.len();
    assert_eq!(k.len(), seq_len);
    assert_eq!(v.len(), seq_len);
    assert!(seq_len > 0, "causal_attention_naive: empty sequence");
    let head_dim = q[0].len();
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let mut out = vec![vec![0.0f32; head_dim]; seq_len];

    for t in 0..seq_len {
        // Pass 1: raw scores over the causal window [0, t].
        let mut scores = vec![0.0f32; t + 1];
        for (i, score) in scores.iter_mut().enumerate() {
            let dot: f32 = q[t].iter().zip(k[i].iter()).map(|(&a, &b)| a * b).sum();
            *score = dot * scale;
        }

        // Pass 2: numerically stable softmax over that window.
        let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0f32;
        for score in &mut scores {
            *score = (*score - max_score).exp();
            sum_exp += *score;
        }
        for score in &mut scores {
            *score /= sum_exp;
        }

        // Weighted sum of values.
        for (i, weight) in scores.iter().enumerate() {
            for d in 0..head_dim {
                out[t][d] += weight * v[i][d];
            }
        }
    }

    out
}

/// Online-softmax ("flash attention") streaming form of the same
/// computation: keys/values are visited once, in order, maintaining a
/// running max, running normalizer, and running weighted-value accumulator
/// that get rescaled as the running max increases (Milakov & Gimelshein's
/// online softmax, as used by every flash-attention kernel). Never
/// materializes the full score row.
pub fn causal_attention_streaming(q: &[Vec<f32>], k: &[Vec<f32>], v: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let seq_len = q.len();
    assert_eq!(k.len(), seq_len);
    assert_eq!(v.len(), seq_len);
    assert!(seq_len > 0, "causal_attention_streaming: empty sequence");
    q.iter()
        .enumerate()
        .map(|(t, row)| attention_decode(row, &k[..=t], &v[..=t]))
        .collect()
}

/// Online softmax for one query over its visible key/value window.
/// This is the same ordered contraction as `causal_attention_streaming`,
/// without computing the preceding query rows during decode validation.
pub fn attention_decode(q: &[f32], k: &[Vec<f32>], v: &[Vec<f32>]) -> Vec<f32> {
    assert!(!q.is_empty() && !k.is_empty());
    assert_eq!(k.len(), v.len());
    let head_dim = q.len();
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut running_max = f32::NEG_INFINITY;
    let mut running_sum = 0.0f32;
    let mut acc = vec![0.0f32; head_dim];
    for (key, value) in k.iter().zip(v) {
        assert_eq!(key.len(), head_dim);
        assert_eq!(value.len(), head_dim);
        let dot: f32 = q.iter().zip(key).map(|(&a, &b)| a * b).sum();
        let score = dot * scale;
        let new_max = running_max.max(score);
        let correction = if running_max == f32::NEG_INFINITY {
            0.0
        } else {
            (running_max - new_max).exp()
        };
        let weight = (score - new_max).exp();
        running_sum = running_sum * correction + weight;
        for d in 0..head_dim {
            acc[d] = acc[d] * correction + weight * value[d];
        }
        running_max = new_max;
    }
    for value in &mut acc {
        *value /= running_sum;
    }
    acc
}

/// Maps a query head index to its key/value head under grouped-query
/// attention: query heads are partitioned into `kv_heads` contiguous
/// groups, all sharing one KV head, matching `AttentionConfig::gqa_ratio`
/// (`q_heads / kv_heads`) in `llmcuda-model`.
pub const fn kv_head_for_query_head(query_head: u32, q_heads: u32, kv_heads: u32) -> u32 {
    let group_size = q_heads / kv_heads;
    query_head / group_size
}

#[cfg(test)]
mod tests;
