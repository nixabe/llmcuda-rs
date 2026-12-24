//! `nemochonk` (NemoChonk Nano 95B A7B) reference arithmetic, in fp32, one
//! operation at a time.
//!
//! A layer, from llama.cpp's `llama_model_nemochonk::graph`
//! (`src/models/nemochonk.cpp` at 0fd7adf8e), over three residual streams:
//!
//! ```text
//!   x        = rms_norm(hc_attn_read . streams, attn_norm)
//!   routed   = rms_norm(hc_moe_read . streams, ffn_pre_exp_norm)     expert layers
//!   u        = recurrent(x) or attention(x)
//!   streams  = hc_attn_mix streams + hc_attn_write u
//!   x        = rms_norm(hc_ffn_read . streams, ffn_norm)
//!   u        = act(x Wup) Wdown                                       dense layers
//!   u        = act(x Wup) Wdown + rms_norm(experts(routed Wld), ffn_routed_norm) Wlu
//!   streams  = hc_ffn_mix streams + hc_ffn_write u
//! ```
//!
//! The experts read the streams as they were *before* the layer's mixer,
//! and the shared expert as they are after it. Eight layers have no
//! feed-forward block and end after the first write.
//!
//! What a layer does that no other model here does is a function each:
//! the streams ([`stream_read`], [`stream_write`]), the activation
//! ([`activation`]), the router ([`route`]), the recurrence of several
//! updates a token ([`delta_product`]) and the attention's pick of single
//! positions ([`indexer_score`], [`sparse_selection`]). [`forward`] puts
//! them together.

pub mod forward;

use crate::gdn::recurrent::l2_normalize;

/// The input a block reads: one weight a stream, `[streams][n]` to `[n]`.
pub fn stream_read(streams: &[f32], read: &[f32]) -> Vec<f32> {
    let n = streams.len() / read.len();
    assert_eq!(streams.len(), n * read.len());
    (0..n)
        .map(|i| {
            read.iter()
                .enumerate()
                .map(|(s, w)| w * streams[s * n + i])
                .sum()
        })
        .collect()
}

/// What a block writes: every stream becomes a mix of all of them, row `s`
/// of `mix` its weights, plus the block's output at the stream's own weight.
pub fn stream_write(streams: &mut [f32], mix: &[f32], write: &[f32], output: &[f32]) {
    let (count, n) = (write.len(), output.len());
    assert_eq!((streams.len(), mix.len()), (count * n, count * count));
    let before = streams.to_vec();
    for s in 0..count {
        for i in 0..n {
            let mixed: f32 = (0..count)
                .map(|from| mix[s * count + from] * before[from * n + i])
                .sum();
            streams[s * n + i] = mixed + write[s] * output[i];
        }
    }
}

/// The feed-forward activation: `relu(limit * tanh(x / limit))^2`.
/// `build_relu_clamp`, then the square, in llama.cpp's
/// `src/llama-graph.cpp`.
pub fn activation(x: f32, limit: f32) -> f32 {
    let y = ((x * (1.0 / limit)).tanh() * limit).max(0.0);
    y * y
}

/// `(x - mean) / sqrt(variance + eps) * weight + bias`, as `ggml_norm`.
pub fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let variance = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let scale = 1.0 / (variance + eps).sqrt();
    x.iter()
        .zip(weight.iter().zip(bias))
        .map(|(v, (w, b))| (v - mean) * scale * w + b)
        .collect()
}

/// The experts a token runs through, best first, and the factor on each.
#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    pub experts: Vec<u32>,
    pub weights: Vec<f32>,
}

/// Pick `used` experts by the sigmoids of their logits plus a bias — or,
/// with `bias_on_logits`, by the logits plus the bias — and weigh each by
/// its *unbiased* sigmoid, normalized over the picked and times `scale`.
///
/// llama.cpp's `build_moe_ffn` with `exp_probs_b` and `norm_w`; it bounds
/// the sum from below at binary16's least normal. Ties go to the lower
/// index.
pub fn route(logits: &[f32], bias: &[f32], used: usize, scale: f32, bias_on_logits: bool) -> Route {
    let probs: Vec<f32> = logits.iter().map(|&x| crate::norm::sigmoid(x)).collect();
    let picked_by = if bias_on_logits { logits } else { &probs };
    let keys: Vec<f32> = picked_by.iter().zip(bias).map(|(p, b)| p + b).collect();
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    order.sort_by(|&a, &b| {
        keys[b as usize]
            .total_cmp(&keys[a as usize])
            .then(a.cmp(&b))
    });
    order.truncate(used);
    let sum: f32 = order.iter().map(|&e| probs[e as usize]).sum();
    let sum = sum.max(6.103_515_6e-5);
    Route {
        weights: order
            .iter()
            .map(|&e| probs[e as usize] / sum * scale)
            .collect(),
        experts: order,
    }
}

/// One token's inputs to one recurrent head. Keys and queries as the
/// convolution leaves them: the updates normalize them.
#[derive(Debug, Clone, Copy)]
pub struct DeltaInput<'a> {
    /// `[key_dim]`.
    pub q: &'a [f32],
    /// `[steps][key_dim]`.
    pub k: &'a [f32],
    /// `[steps][value_dim]`.
    pub v: &'a [f32],
    /// One update rate a step, in `0..1`.
    pub beta: &'a [f32],
    /// The natural log of the state's decay.
    pub log_decay: f32,
}

/// One token through one head of the recurrence: the state decays once,
/// every step corrects it toward `S k = v` along its own key, and the query
/// reads it after the last. Returns `[value_dim]`; `state` is
/// `[value_dim][key_dim]`.
///
/// `build_gdp` runs this on `ggml_gated_delta_net_ext`, a token as `steps`
/// tokens of it: the decay is zero but on the first and the query zero but
/// on the last, and the output of the others is dropped. The scale on the
/// output is that op's, `1 / sqrt(key_dim)`. Its values are padded with
/// zeros to a square state, whose padding stays zero.
pub fn delta_product(state: &mut [f32], x: DeltaInput<'_>, eps: f32) -> Vec<f32> {
    let steps = x.beta.len();
    let (kd, vd) = (x.q.len(), x.v.len() / steps);
    assert_eq!((state.len(), x.k.len()), (kd * vd, steps * kd));
    let decay = x.log_decay.exp();
    for s in state.iter_mut() {
        *s *= decay;
    }
    for step in 0..steps {
        let k = l2_normalize(&x.k[step * kd..][..kd], eps);
        for (row, v) in state.chunks_mut(kd).zip(&x.v[step * vd..][..vd]) {
            let predicted: f32 = row.iter().zip(&k).map(|(s, k)| s * k).sum();
            let delta = (v - predicted) * x.beta[step];
            for (s, k) in row.iter_mut().zip(&k) {
                *s += delta * k;
            }
        }
    }
    let q = l2_normalize(x.q, eps);
    let scale = 1.0 / (kd as f32).sqrt();
    state
        .chunks(kd)
        .map(|row| row.iter().zip(&q).map(|(s, q)| s * q).sum::<f32>() * scale)
        .collect()
}

/// How well one position's key answers a query: each head's rectified
/// product at that head's weight. `q` is `[heads][dim]` and `k` `[dim]`.
///
/// `ggml_compute_forward_lightning_indexer` (`ggml/src/ggml-cpu/ops.cpp`),
/// whose weights come scaled already.
pub fn indexer_score(q: &[f32], k: &[f32], weights: &[f32]) -> f32 {
    q.chunks(k.len())
        .zip(weights)
        .map(|(q, w)| q.iter().zip(k).map(|(q, k)| q * k).sum::<f32>().max(0.0) * w)
        .sum()
}

/// The positions a query reads, ascending: the `budget` with the best
/// `scores`, or every one when there are no more. `scores` holds the
/// query's own position last. Ties go to the earlier position.
///
/// llama.cpp picks with `ggml_top_k` over the whole cache, positions past
/// the query at minus infinity, and only once the cache holds more than
/// `budget`: the same set, but among equal scores.
pub fn sparse_selection(scores: &[f32], budget: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    if scores.len() > budget {
        order.sort_by(|&a, &b| {
            scores[b as usize]
                .total_cmp(&scores[a as usize])
                .then(a.cmp(&b))
        });
        order.truncate(budget);
        order.sort_unstable();
    }
    order
}

#[cfg(test)]
mod tests;
