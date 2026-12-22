//! CPU reference for `qwen4exp` (Qwen4-35B-A3B): the whole forward pass, in
//! fp32, one operation at a time.
//!
//! Qwen4 keeps Qwen3.6's layers — three Gated DeltaNet blocks, then one gated
//! attention block, each followed by a routed MoE — and changes what is
//! around them. Transcribed from `llama_model_qwen4exp::graph` in llama.cpp's
//! `src/models/qwen4exp.cpp` (59b716523):
//!
//! - **Streams.** The residual is `streams` copies of the hidden state side
//!   by side. Before each block a mixer ([`stream_mix`]) reads them into one
//!   hidden-wide input and a weight per stream; after it the block's output
//!   is added to every stream at that stream's weight ([`stream_combine`]).
//!   There is no layer norm anywhere and no output norm: the mixer normalizes,
//!   and one more mixer feeds the LM head.
//! - **Engram.** At one layer every position adds an embedding of the
//!   n-grams ending at it, gathered from a hash table ([`engram`]).
//! - **Sparse attention.** An attention layer reads the positions an indexer
//!   picks: the best blocks of `sparse_block` consecutive positions, and the
//!   incomplete block the position itself is in ([`sparse_selection`]). While
//!   a sequence has no more blocks than the budget allows, that is every
//!   earlier position and the layer is Qwen3.6's dense one.
//! - **Sigmoid gate.** The DeltaNet output gate is `sigmoid(z)`, not
//!   `silu(z)`.
//!
//! The reference runs a prompt from position zero in one piece. It is the
//! oracle for the device path, and is itself held to llama.cpp's own tensors
//! by `crates/llmcuda-engine/tests/qwen4_reference.rs`.
//!
//! It is not llama.cpp's arithmetic. ggml contracts a quantized weight with
//! activations it first quantizes to int8 (Q8_0 or Q8_K by weight format, on
//! the CPU backend and the CUDA one alike); every product here is fp32
//! against the dequantized weight. A projection therefore agrees with
//! llama.cpp's to about one part in a hundred, and that test compares a layer
//! at a time from llama.cpp's own layer inputs for that reason.

use std::sync::Arc;

use llmcuda_model::{EngramConfig, ModelConfig};

pub use crate::inkling::{Weights, project};
use crate::mrope::{MropePos, apply_imrope};
use crate::norm::{sigmoid, silu, softplus};

/// What the graph needs that [`ModelConfig`] does not carry: the constants a
/// file states under its architecture prefix.
#[derive(Debug, Clone)]
pub struct Hparams {
    /// The geometry.
    pub config: ModelConfig,
    /// `attention.layer_norm_rms_epsilon`.
    pub eps: f32,
    /// `rope.freq_base`.
    pub rope_base: f32,
    /// `rope.dimension_sections`, without its dead fourth entry.
    pub rope_sections: [u32; 3],
}

impl Hparams {
    fn n(&self) -> usize {
        self.config.hidden_size as usize
    }

    fn streams(&self) -> usize {
        self.config
            .get::<llmcuda_model::Qwen4Config>()
            .expect("a qwen4exp config")
            .streams as usize
    }
}

/// Sees each named node as it is computed: the name llama.cpp gives it, the
/// layer (`usize::MAX` for a node outside the layers), and the values.
pub type Tap<'a> = &'a mut dyn FnMut(&str, usize, &[f32]);

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `x / sqrt(mean(x^2) + eps) * weight`, as `ggml_rms_norm` then `ggml_mul`.
fn rms(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * scale * w).collect()
}

/// [`rms`] over each `n`-wide stream of a `streams * n` residual row, with a
/// gain per stream and channel.
fn grouped_rms(x: &[f32], weight: &[f32], n: usize, eps: f32) -> Vec<f32> {
    x.chunks(n)
        .zip(weight.chunks(n))
        .flat_map(|(x, w)| rms(x, w, eps))
        .collect()
}

/// One position's mixer output.
#[derive(Debug, Clone, PartialEq)]
pub struct Mixed {
    /// Every stream normalized, `streams * n` wide (`hc_norm`).
    pub normalized: Vec<f32>,
    /// The gate logits, one per stream and channel (`hc_gate`).
    pub gate: Vec<f32>,
    /// The block input, hidden-wide.
    pub input: Vec<f32>,
    /// One raw weight per stream for [`stream_combine`]; empty for the head
    /// mixer, which feeds nothing back.
    pub inject: Vec<f32>,
}

/// Read one position's `streams * n` residual into a block input.
///
/// `build_hc_mix`: normalize each stream (`norm`, gains folded to `1 + w` by
/// the converter), project all of them through `down` to a bottleneck scaled
/// by `1 / streams`, and after a SiLU through `up` to one gate per stream and
/// channel; the input is the mean over streams of `normalized * sigmoid(gate)`.
/// `down`'s rows past the bottleneck, when it has them, are the per-stream
/// injection weights, scaled by the same `1 / streams`.
pub fn stream_mix(
    residual: &[f32],
    norm: &[f32],
    down: &[f32],
    up: &[f32],
    n: usize,
    eps: f32,
) -> Mixed {
    let wide = residual.len();
    let streams = wide / n;
    let rank = up.len() / wide;
    let xn = grouped_rms(residual, norm, n, eps);
    let inv = 1.0 / streams as f32;
    let mut lo = project(down, wide, &xn);
    for v in &mut lo {
        *v *= inv;
    }
    let inject = lo.split_off(rank);
    for v in &mut lo {
        *v = silu(*v);
    }
    let gate = project(up, rank, &lo);
    let mut input = vec![0.0f32; n];
    for s in 0..streams {
        for j in 0..n {
            input[j] += xn[s * n + j] * sigmoid(gate[s * n + j]);
        }
    }
    for v in &mut input {
        *v *= inv;
    }
    Mixed {
        normalized: xn,
        gate,
        input,
        inject,
    }
}

/// Add a block's output to every stream of one position's residual.
///
/// `build_hc_combine`: stream `s` gains `output * 2 * sigmoid(inject[s])`, so
/// a zero injection is a plain residual add.
pub fn stream_combine(residual: &mut [f32], output: &[f32], inject: &[f32]) {
    let n = output.len();
    for (stream, &w) in residual.chunks_mut(n).zip(inject) {
        let w = 2.0 * sigmoid(w);
        for (r, o) in stream.iter_mut().zip(output) {
            *r += o * w;
        }
    }
}

/// The table rows every position of `tokens` gathers, `heads` per position.
///
/// A sequence run from position zero: a position before the start reads as
/// the end-of-sequence token, as `llm_graph_input_qwen4exp_ple::set_input`
/// has it.
pub fn engram_rows(e: &EngramConfig, tokens: &[u32]) -> Vec<u32> {
    let heads = e.heads() as usize;
    let n = e.ngram as usize;
    let mut rows = vec![0u32; tokens.len() * heads];
    let mut window = vec![None; n];
    for (p, out) in rows.chunks_mut(heads).enumerate() {
        for (s, w) in window.iter_mut().enumerate() {
            *w = p.checked_sub(s).map(|i| tokens[i]);
        }
        e.rows(&window, out);
    }
    rows
}

/// The n-gram embedding's weights at its layer.
pub struct EngramWeights<'a> {
    /// `ple_key`: `[streams * n][embedding]`.
    pub key: &'a [f32],
    /// `ple_value`: `[n][embedding]`.
    pub value: &'a [f32],
    /// `ple_norm_key`, `ple_norm_query`, `ple_norm_conv`: `[streams * n]` each.
    pub norm_key: &'a [f32],
    pub norm_query: &'a [f32],
    pub norm_conv: &'a [f32],
    /// `ple_conv1d`: `[streams * n][conv_kernel]`, oldest tap first.
    pub conv: &'a [f32],
}

/// Add the n-gram embedding to a sequence's residual, in place.
///
/// `build_ple`. `embeddings` is `[positions][embedding]`, each position's
/// gathered rows in head order; `residual` is `[positions][streams * n]`.
/// Per position: a key per stream and one value are projected from the
/// embedding; each stream's gate is `sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`
/// with `s` the dot product of its normalized key and its normalized residual
/// over `sqrt(n)`; the stream gains `value * gate`, plus the SiLU of a causal
/// depthwise convolution of the normalized gated values over positions, whose
/// taps are `ngram` positions apart. Positions before the start are zero.
///
/// Returns `(gate, gated, conv_out)` for the tap.
pub fn engram(
    e: &EngramConfig,
    w: &EngramWeights<'_>,
    embeddings: &[f32],
    residual: &mut [f32],
    n: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let emb = e.embedding_dim() as usize;
    let positions = embeddings.len() / emb;
    let wide = residual.len() / positions;
    let streams = wide / n;
    let key = project(w.key, emb, embeddings);
    let value = project(w.value, emb, embeddings);

    let mut gates = vec![0.0f32; positions * streams];
    let mut gated = vec![0.0f32; positions * wide];
    let mut normalized = vec![0.0f32; positions * wide];
    for p in 0..positions {
        let key = grouped_rms(&key[p * wide..][..wide], w.norm_key, n, eps);
        let query = grouped_rms(&residual[p * wide..][..wide], w.norm_query, n, eps);
        for s in 0..streams {
            let d = dot(&key[s * n..][..n], &query[s * n..][..n]) / (n as f32).sqrt();
            let sign = if d > 0.0 {
                1.0
            } else if d < 0.0 {
                -1.0
            } else {
                0.0
            };
            let gate = sigmoid(sign * d.abs().max(1e-6).sqrt());
            gates[p * streams + s] = gate;
            for j in 0..n {
                gated[p * wide + s * n + j] = value[p * n + j] * gate;
            }
        }
        normalized[p * wide..][..wide].copy_from_slice(&grouped_rms(
            &gated[p * wide..][..wide],
            w.norm_conv,
            n,
            eps,
        ));
    }

    let kernel = e.conv_kernel as usize;
    let dilation = e.ngram as usize;
    let mut conv_out = vec![0.0f32; positions * wide];
    for p in 0..positions {
        for k in 0..kernel {
            // Tap `k` reads `(kernel - 1 - k) * dilation` positions back.
            let Some(src) = p.checked_sub((kernel - 1 - k) * dilation) else {
                continue;
            };
            for c in 0..wide {
                conv_out[p * wide + c] += w.conv[c * kernel + k] * normalized[src * wide + c];
            }
        }
    }
    for v in &mut conv_out {
        *v = silu(*v);
    }
    for ((r, g), c) in residual.iter_mut().zip(&gated).zip(&conv_out) {
        *r += g + c;
    }
    (gates, gated, conv_out)
}

/// The positions an attention layer's query at `rank` reads, ascending.
///
/// `sinfo`-free restatement of `llama_memory_hybrid_idx_context::
/// set_input_kpool` and `build_qsa_sel` for one sequence in order: the
/// sequence's first `(rank + 1) / block` complete blocks are visible; the
/// `budget / block` best of them by `score` are read whole, and so are the
/// `(rank + 1) % block` positions of the incomplete block ending at `rank`.
/// `score(b)` is asked only when there are more visible blocks than the
/// budget keeps; ties go to the earlier block.
pub fn sparse_selection(
    rank: usize,
    block: usize,
    budget: usize,
    mut score: impl FnMut(usize) -> f32,
) -> Vec<usize> {
    let visible = (rank + 1) / block;
    let keep = budget / block;
    let mut blocks: Vec<usize> = (0..visible).collect();
    if visible > keep {
        let scores: Vec<f32> = blocks.iter().map(|&b| score(b)).collect();
        blocks.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        blocks.truncate(keep);
        blocks.sort_unstable();
    }
    let mut out: Vec<usize> = blocks
        .into_iter()
        .flat_map(|b| b * block..(b + 1) * block)
        .collect();
    out.extend(visible * block..=rank);
    out
}

struct Run<'a> {
    h: &'a Hparams,
    w: &'a dyn Weights,
    tokens: usize,
}

impl Run<'_> {
    fn need(&self, name: &str) -> Arc<Vec<f32>> {
        self.w
            .tensor(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"))
    }

    fn blk(&self, layer: usize, suffix: &str) -> Arc<Vec<f32>> {
        self.need(&format!("blk.{layer}.{suffix}"))
    }

    /// Mix every position; the inputs and the injection weights, row-major.
    fn mix(
        &self,
        layer: usize,
        residual: &[f32],
        norm: &[f32],
        down: &[f32],
        up: &[f32],
        tap: Tap<'_>,
    ) -> (Vec<f32>, Vec<f32>) {
        let n = self.h.n();
        let wide = n * self.h.streams();
        let mut inputs = Vec::with_capacity(self.tokens * n);
        let mut injects = Vec::new();
        let mut normalized = Vec::with_capacity(residual.len());
        let mut gates = Vec::with_capacity(residual.len());
        for row in residual.chunks(wide) {
            let m = stream_mix(row, norm, down, up, n, self.h.eps);
            inputs.extend(m.input);
            injects.extend(m.inject);
            normalized.extend(m.normalized);
            gates.extend(m.gate);
        }
        tap("hc_norm", layer, &normalized);
        if !injects.is_empty() {
            tap("hc_inject", layer, &injects);
        }
        tap("hc_gate", layer, &gates);
        tap("hc_mixed", layer, &inputs);
        (inputs, injects)
    }

    fn combine(&self, residual: &mut [f32], output: &[f32], inject: &[f32]) {
        let n = self.h.n();
        let streams = self.h.streams();
        for ((row, out), inject) in residual
            .chunks_mut(n * streams)
            .zip(output.chunks(n))
            .zip(inject.chunks(streams))
        {
            stream_combine(row, out, inject);
        }
    }

    /// `build_layer_attn_linear`: the gated delta rule over the sequence from
    /// a zero state.
    fn delta_net(&self, layer: usize, x: &[f32], tap: Tap<'_>) -> Vec<f32> {
        let n = self.h.n();
        let g = self.h.config.gdn;
        let (d, vh, kh) = (
            g.head_dim as usize,
            g.value_heads as usize,
            g.qk_heads as usize,
        );
        let (key_dim, value_dim) = (kh * d, vh * d);
        let channels = 2 * key_dim + value_dim;
        let kernel = g.conv_kernel as usize;
        let t = self.tokens;

        let qkvz = project(&self.blk(layer, "attn_qkv_gate.weight"), n, x);
        tap("linear_attn_qkvz", layer, &qkvz);
        let stride = channels + value_dim;
        let qkv: Vec<f32> = qkvz
            .chunks(stride)
            .flat_map(|r| r[..channels].iter().copied())
            .collect();

        let ba = project(&self.blk(layer, "ssm_beta_alpha.weight"), n, x);
        tap("beta_alpha", layer, &ba);
        let dt = self.blk(layer, "ssm_dt.bias");
        let a = self.blk(layer, "ssm_a");

        let (conv, _) = crate::conv::causal_depthwise_conv1d(
            &qkv,
            &self.blk(layer, "ssm_conv1d.weight"),
            &vec![0.0f32; channels * (kernel - 1)],
            t,
            channels,
            kernel,
        );
        let conv: Vec<f32> = conv.into_iter().map(silu).collect();
        tap("conv_output_silu", layer, &conv);

        let norm = self.blk(layer, "ssm_norm.weight");
        let mut gated = vec![0.0f32; t * value_dim];
        let head = |offset: usize, h: usize| -> Vec<Vec<f32>> {
            (0..t)
                .map(|p| conv[p * channels + offset + h * d..][..d].to_vec())
                .collect()
        };
        for v in 0..vh {
            // Value heads share query/key heads by modulo: llama.cpp's op
            // tiles the key heads, it does not stretch them.
            let q = head(0, v % kh);
            let k = head(key_dim, v % kh);
            let val = head(2 * key_dim, v);
            let beta: Vec<f32> = (0..t).map(|p| sigmoid(ba[p * 2 * vh + v])).collect();
            let decay: Vec<f32> = (0..t)
                .map(|p| softplus(ba[p * 2 * vh + vh + v] + dt[v]) * a[v])
                .collect();
            let (out, _) = crate::gdn::recurrent_forward(d, &q, &k, &val, &decay, &beta, None);
            for p in 0..t {
                let z = &qkvz[p * stride + channels + v * d..][..d];
                let normed = rms(&out[p], &norm, self.h.eps);
                for j in 0..d {
                    gated[p * value_dim + v * d + j] = normed[j] * sigmoid(z[j]);
                }
            }
        }
        let out = project(&self.blk(layer, "ssm_out.weight"), value_dim, &gated);
        tap("linear_attn_out", layer, &out);
        out
    }

    fn rope(&self, v: &[f32], position: usize) -> Vec<f32> {
        apply_imrope(
            v,
            MropePos::text(position as u32),
            self.h.config.attention.rope_dim,
            self.h.rope_sections,
            self.h.rope_base,
        )
    }

    /// `build_qsa_sel`: what each position reads.
    fn selection(&self, layer: usize, x: &[f32], tap: Tap<'_>) -> Vec<Vec<usize>> {
        let n = self.h.n();
        let q4 = self
            .h
            .config
            .get::<llmcuda_model::Qwen4Config>()
            .copied()
            .expect("a qwen4exp config");
        let (heads, d) = (q4.indexer_heads as usize, q4.indexer_head_dim as usize);
        let (block, budget) = (q4.sparse_block as usize, q4.sparse_budget as usize);
        let t = self.tokens;

        let raw = project(&self.blk(layer, "indexer.k_proj.weight"), n, x);
        tap("indexer_k_raw", layer, &raw);
        // A block's key: the mean of its members' raw keys, normalized, then
        // rotated to its first member's position.
        let k_norm = self.blk(layer, "indexer.k_norm.weight");
        let pooled: Vec<Vec<f32>> = (0..t / block)
            .map(|b| {
                let mut mean = vec![0.0f32; d];
                for m in 0..block {
                    for (acc, v) in mean.iter_mut().zip(&raw[(b * block + m) * d..][..d]) {
                        *acc += v;
                    }
                }
                for v in &mut mean {
                    *v /= block as f32;
                }
                self.rope(&rms(&mean, &k_norm, self.h.eps), b * block)
            })
            .collect();

        let q = project(&self.blk(layer, "indexer.q_proj.weight"), n, x);
        let q_norm = self.blk(layer, "indexer.q_norm.weight");
        let scale = 1.0 / (d as f32).sqrt();
        (0..t)
            .map(|p| {
                let queries: Vec<Vec<f32>> = (0..heads)
                    .map(|h| {
                        self.rope(
                            &rms(&q[p * heads * d + h * d..][..d], &q_norm, self.h.eps),
                            p,
                        )
                    })
                    .collect();
                // The rectified head scores, summed unweighted.
                sparse_selection(p, block, budget, |b| {
                    queries
                        .iter()
                        .map(|q| dot(q, &pooled[b]).max(0.0) * scale)
                        .sum()
                })
            })
            .collect()
    }

    /// `build_layer_attn`: gated attention over the selected positions.
    fn attention(&self, layer: usize, x: &[f32], tap: Tap<'_>) -> Vec<f32> {
        let n = self.h.n();
        let a = self.h.config.attention;
        let (d, qh, kvh) = (a.head_dim as usize, a.q_heads as usize, a.kv_heads as usize);
        let t = self.tokens;
        let selected = self.selection(layer, x, tap);

        // `attn_q` holds each head's query and then its output gate.
        let full = project(&self.blk(layer, "attn_q.weight"), n, x);
        let q_norm = self.blk(layer, "attn_q_norm.weight");
        let k_norm = self.blk(layer, "attn_k_norm.weight");
        let k_raw = project(&self.blk(layer, "attn_k.weight"), n, x);
        let v = project(&self.blk(layer, "attn_v.weight"), n, x);
        // llama.cpp names the raw projections and the rotated tensors alike.
        tap("Kcur", layer, &k_raw);
        tap("Vcur", layer, &v);
        let mut q = vec![0.0f32; t * qh * d];
        let mut k = vec![0.0f32; t * kvh * d];
        for p in 0..t {
            for h in 0..qh {
                let raw = &full[(p * qh + h) * 2 * d..][..d];
                q[(p * qh + h) * d..][..d]
                    .copy_from_slice(&self.rope(&rms(raw, &q_norm, self.h.eps), p));
            }
            for h in 0..kvh {
                let raw = &k_raw[(p * kvh + h) * d..][..d];
                k[(p * kvh + h) * d..][..d]
                    .copy_from_slice(&self.rope(&rms(raw, &k_norm, self.h.eps), p));
            }
        }
        tap("Qcur", layer, &q);
        tap("Kcur", layer, &k);
        tap("Vcur", layer, &v);

        let scale = 1.0 / (d as f32).sqrt();
        let group = qh / kvh;
        let mut gated = vec![0.0f32; t * qh * d];
        let mut pregate = vec![0.0f32; t * qh * d];
        for p in 0..t {
            for h in 0..qh {
                let kv = h / group;
                let query = &q[(p * qh + h) * d..][..d];
                let scores: Vec<f32> = selected[p]
                    .iter()
                    .map(|&s| dot(query, &k[(s * kvh + kv) * d..][..d]) * scale)
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = weights.iter().sum();
                let out = &mut pregate[(p * qh + h) * d..][..d];
                for (&s, w) in selected[p].iter().zip(&weights) {
                    let w = w / sum;
                    for (o, x) in out.iter_mut().zip(&v[(s * kvh + kv) * d..][..d]) {
                        *o += w * x;
                    }
                }
                let gate = &full[(p * qh + h) * 2 * d + d..][..d];
                for j in 0..d {
                    gated[(p * qh + h) * d + j] = out[j] * sigmoid(gate[j]);
                }
            }
        }
        tap("attn_pregate", layer, &pregate);
        tap("attn_gated", layer, &gated);
        let out = project(&self.blk(layer, "attn_output.weight"), qh * d, &gated);
        tap("attn_output", layer, &out);
        out
    }

    /// `build_layer_ffn`: the routed experts and the gated shared one.
    fn ffn(&self, layer: usize, x: &[f32], tap: Tap<'_>) -> Vec<f32> {
        let n = self.h.n();
        let m = self.h.config.moe().expect("qwen4exp is routed");
        let (experts, used, ff) = (
            m.num_experts as usize,
            m.experts_per_token as usize,
            m.expert_intermediate as usize,
        );
        let name = |s: &str| format!("blk.{layer}.{s}");
        let logits = project(&self.blk(layer, "ffn_gate_inp.weight"), n, x);
        let swiglu = |gate: &[f32], up: &[f32]| -> Vec<f32> {
            gate.iter().zip(up).map(|(g, u)| silu(*g) * u).collect()
        };
        let mut moe = vec![0.0f32; self.tokens * n];
        for p in 0..self.tokens {
            let x = &x[p * n..][..n];
            let route = crate::moe::route_token(&logits[p * experts..][..experts], used);
            for (&e, &weight) in route.expert_ids.iter().zip(&route.weights) {
                let e = e as usize;
                let gate = self.w.part(&name("ffn_gate_exps.weight"), e, n * ff);
                let up = self.w.part(&name("ffn_up_exps.weight"), e, n * ff);
                let down = self.w.part(&name("ffn_down_exps.weight"), e, ff * n);
                let hidden = swiglu(&project(&gate, n, x), &project(&up, n, x));
                for (o, y) in moe[p * n..][..n]
                    .iter_mut()
                    .zip(project(&down, ff, &hidden))
                {
                    *o += y * weight;
                }
            }
        }
        tap("ffn_moe_out", layer, &moe);

        let hidden = swiglu(
            &project(&self.blk(layer, "ffn_gate_shexp.weight"), n, x),
            &project(&self.blk(layer, "ffn_up_shexp.weight"), n, x),
        );
        let shared = project(&self.blk(layer, "ffn_down_shexp.weight"), ff, &hidden);
        let gate = project(&self.blk(layer, "ffn_gate_inp_shexp.weight"), n, x);
        for p in 0..self.tokens {
            let g = sigmoid(gate[p]);
            for (o, s) in moe[p * n..][..n].iter_mut().zip(&shared[p * n..][..n]) {
                *o += s * g;
            }
        }
        tap("ffn_out", layer, &moe);
        moe
    }
}

const NO_LAYER: usize = usize::MAX;

/// The residual a sequence enters layer 0 with: `streams` copies of each
/// token's embedding, `[positions][streams * n]`.
pub fn embed(h: &Hparams, w: &dyn Weights, tokens: &[u32], tap: Tap<'_>) -> Vec<f32> {
    let n = h.n();
    let mut embeddings = Vec::with_capacity(tokens.len() * n);
    for &t in tokens {
        embeddings.extend_from_slice(&w.part("token_embd.weight", t as usize, n));
    }
    tap("model.input_embed", NO_LAYER, &embeddings);
    embeddings
        .chunks(n)
        .flat_map(|e| e.iter().copied().cycle().take(n * h.streams()))
        .collect()
}

/// Run one layer over the whole sequence, from position zero and a zero
/// state, advancing `residual` in place.
///
/// `tokens` is the sequence, which the n-gram layer hashes. `tap` sees the
/// nodes llama.cpp names, in graph order. A layer names its two mixers alike,
/// so `hc_norm`, `hc_inject`, `hc_gate`, `hc_mixed` and `hc_combine` arrive
/// twice: the mixer's, then the feed-forward's. `Kcur` and `Vcur` also arrive
/// twice, raw and then as attention reads them.
pub fn layer(
    h: &Hparams,
    w: &dyn Weights,
    layer: usize,
    tokens: &[u32],
    residual: &mut [f32],
    tap: Tap<'_>,
) {
    let n = h.n();
    let q4 = h
        .config
        .get::<llmcuda_model::Qwen4Config>()
        .copied()
        .expect("a qwen4exp config");
    let run = Run {
        h,
        w,
        tokens: tokens.len(),
    };
    if let Some(e) = q4.engram.filter(|e| e.layer as usize == layer) {
        let row = e.row_dim as usize;
        let mut emb = Vec::with_capacity(tokens.len() * e.embedding_dim() as usize);
        for r in engram_rows(&e, tokens) {
            emb.extend_from_slice(&w.part("per_layer_token_embd.weight", r as usize, row));
        }
        tap("ple_embd", NO_LAYER, &emb);
        let weights = EngramWeights {
            key: &run.blk(layer, "ple_key.weight"),
            value: &run.blk(layer, "ple_value.weight"),
            norm_key: &run.blk(layer, "ple_norm_key.weight"),
            norm_query: &run.blk(layer, "ple_norm_query.weight"),
            norm_conv: &run.blk(layer, "ple_norm_conv.weight"),
            conv: &run.blk(layer, "ple_conv1d.weight"),
        };
        let (gate, gated, conv) = engram(&e, &weights, &emb, residual, n, h.eps);
        tap("ple_gate", layer, &gate);
        tap("ple_gated_value", layer, &gated);
        tap("ple_conv_out", layer, &conv);
    }

    let (input, inject) = run.mix(
        layer,
        residual,
        &run.blk(layer, "hc_attn_norm.weight"),
        &run.blk(layer, "hc_attn_down_inject.weight"),
        &run.blk(layer, "hc_attn_up.weight"),
        tap,
    );
    let out = match h.config.layer_kind(layer as u32) {
        llmcuda_model::LayerKind::GatedDeltaNet => run.delta_net(layer, &input, tap),
        llmcuda_model::LayerKind::GatedAttention => run.attention(layer, &input, tap),
    };
    run.combine(residual, &out, &inject);
    tap("hc_combine", layer, residual);

    let (input, inject) = run.mix(
        layer,
        residual,
        &run.blk(layer, "hc_ffn_norm.weight"),
        &run.blk(layer, "hc_ffn_down_inject.weight"),
        &run.blk(layer, "hc_ffn_up.weight"),
        tap,
    );
    let out = run.ffn(layer, &input, tap);
    run.combine(residual, &out, &inject);
    tap("hc_combine", layer, residual);
    tap("l_last", layer, residual);
}

/// The hidden states the LM head reads, `[positions][n]`: the final mixer
/// over the last layer's residual, llama.cpp's `result_norm`.
pub fn head_input(h: &Hparams, w: &dyn Weights, residual: &[f32], tap: Tap<'_>) -> Vec<f32> {
    let run = Run {
        h,
        w,
        tokens: residual.len() / (h.n() * h.streams()),
    };
    let (hidden, _) = run.mix(
        NO_LAYER,
        residual,
        &run.need("output_hc_norm.weight"),
        &run.need("output_hc_down.weight"),
        &run.need("output_hc_up.weight"),
        tap,
    );
    tap("result_norm", NO_LAYER, &hidden);
    hidden
}

/// Run `tokens` from position zero and return the hidden states the LM head
/// reads: [`embed`], every [`layer`], then [`head_input`].
pub fn hidden_states(h: &Hparams, w: &dyn Weights, tokens: &[u32], tap: Tap<'_>) -> Vec<f32> {
    let mut residual = embed(h, w, tokens, tap);
    for l in 0..h.config.num_layers as usize {
        layer(h, w, l, tokens, &mut residual, tap);
    }
    head_input(h, w, &residual, tap)
}

/// Logits of one hidden state over the vocabulary.
pub fn logits(h: &Hparams, w: &dyn Weights, hidden: &[f32]) -> Vec<f32> {
    project(
        &w.tensor("output.weight")
            .expect("missing tensor output.weight"),
        h.n(),
        hidden,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zero_gate_mixer_returns_half_the_mean_of_the_normalized_streams() {
        let n = 2;
        // Two streams, unit gains, zero projections: every gate is
        // sigmoid(0), and no injection rows beyond the one-wide bottleneck.
        let residual = [3.0f32, 4.0, 0.0, 2.0];
        let m = stream_mix(&residual, &[1.0; 4], &[0.0; 4], &[0.0; 4], n, 0.0);
        let rms0 = (12.5f32).sqrt();
        let rms1 = (2.0f32).sqrt();
        assert!((m.input[0] - 0.5 * 0.5 * (3.0 / rms0)).abs() < 1e-6);
        assert!((m.input[1] - 0.5 * 0.5 * (4.0 / rms0 + 2.0 / rms1)).abs() < 1e-6);
        assert!(m.inject.is_empty());
    }

    #[test]
    fn the_mixer_splits_bottleneck_rows_from_injection_rows() {
        let n = 1;
        // Two streams of width one; `down` has one bottleneck row and two
        // injection rows. With eps 0 each stream normalizes to +-1.
        let down = [0.0, 0.0, 2.0, 0.0, 0.0, -4.0];
        let m = stream_mix(&[5.0, 7.0], &[1.0, 1.0], &down, &[0.0, 0.0], n, 0.0);
        assert_eq!(m.inject, vec![1.0, -2.0]);
    }

    #[test]
    fn a_zero_injection_is_a_plain_residual_add() {
        let mut residual = vec![1.0f32, 2.0, 3.0, 4.0];
        stream_combine(&mut residual, &[10.0, 20.0], &[0.0, 0.0]);
        assert_eq!(residual, vec![11.0, 22.0, 13.0, 24.0]);
    }

    #[test]
    fn a_short_sequence_reads_every_earlier_position() {
        for rank in 0..40 {
            let got = sparse_selection(rank, 4, 2048, |_| panic!("no block is scored"));
            assert_eq!(got, (0..=rank).collect::<Vec<_>>());
        }
    }

    #[test]
    fn past_the_budget_the_best_blocks_and_the_tail_are_read() {
        // Budget of two blocks of four; position 14 sees blocks 0..3 whole
        // and a tail of 12, 13, 14.
        let scores = [0.5f32, 2.0, 0.5];
        let got = sparse_selection(14, 4, 8, |b| scores[b]);
        // Block 1 wins; blocks 0 and 2 tie and the earlier one is kept.
        assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14]);
        // A position that completes a block has no tail, and sees that block.
        let got = sparse_selection(15, 4, 8, |b| [0.0, 0.0, 1.0, 3.0][b]);
        assert_eq!(got, vec![8, 9, 10, 11, 12, 13, 14, 15]);
    }

    fn engram_config() -> EngramConfig {
        let mut multipliers = [0u64; llmcuda_model::qwen4::ENGRAM_MAX_NGRAM];
        multipliers[..3].copy_from_slice(&[7, 11, 13]);
        let mut head_offsets = [0u32; llmcuda_model::qwen4::ENGRAM_MAX_HEADS];
        let mut head_rows = [0u32; llmcuda_model::qwen4::ENGRAM_MAX_HEADS];
        head_offsets[..2].copy_from_slice(&[0, 100]);
        head_rows[..2].copy_from_slice(&[97, 89]);
        EngramConfig {
            layer: 1,
            ngram: 3,
            heads_per_ngram: 1,
            conv_kernel: 2,
            eos_token: 5,
            image_token: 5,
            row_dim: 2,
            table_rows: 200,
            multipliers,
            head_offsets,
            head_rows,
        }
    }

    #[test]
    fn the_hash_pads_with_end_of_sequence_and_resets_after_one() {
        let e = engram_config();
        let rows = engram_rows(&e, &[9, 5, 8, 3]);
        let bigram = |a: u64, b: u64| ((a * 7) ^ (b * 11)) % 97;
        let trigram = |a: u64, b: u64, c: u64| ((a * 7) ^ (b * 11) ^ (c * 13)) % 89 + 100;
        // Position 0 has no predecessors: both read as end-of-sequence.
        assert_eq!(rows[0..2], [bigram(9, 5) as u32, trigram(9, 5, 5) as u32]);
        // Position 1 is itself end-of-sequence, which does not cut its own window.
        assert_eq!(rows[2..4], [bigram(5, 9) as u32, trigram(5, 9, 5) as u32]);
        // Position 2 sees the end-of-sequence at 1 and nothing before it.
        assert_eq!(rows[4..6], [bigram(8, 5) as u32, trigram(8, 5, 5) as u32]);
        // Position 3: the cut is two back, so the bigram is whole.
        assert_eq!(rows[6..8], [bigram(3, 8) as u32, trigram(3, 8, 5) as u32]);
    }

    #[test]
    fn the_engram_convolution_is_causal_and_dilated_by_the_ngram() {
        let e = engram_config();
        let n = 1;
        // One stream of width one, embedding of four (two heads of two).
        // The key is zero, so every gate is sigmoid(0) = 0.5; the value is
        // the first embedding element.
        let key = [0.0f32; 4];
        let value = [1.0f32, 0.0, 0.0, 0.0];
        let w = EngramWeights {
            key: &key,
            value: &value,
            norm_key: &[1.0],
            norm_query: &[1.0],
            norm_conv: &[1.0],
            // Only the older tap, three positions back.
            conv: &[1.0, 0.0],
        };
        let positions = 5;
        let mut emb = vec![0.0f32; positions * 4];
        for p in 0..positions {
            emb[p * 4] = if p == 1 { -2.0 } else { 2.0 };
        }
        let mut residual = vec![1.0f32; positions];
        let (gate, gated, conv) = engram(&e, &w, &emb, &mut residual, n, 0.0);
        assert!(gate.iter().all(|&g| g == 0.5));
        assert_eq!(gated, vec![1.0, -1.0, 1.0, 1.0, 1.0]);
        // Normalized gated values are their signs; positions 0..3 have no
        // tap three back and convolve to silu(0) = 0.
        assert_eq!(&conv[..3], &[0.0, 0.0, 0.0]);
        assert!((conv[3] - silu(1.0)).abs() < 1e-6);
        assert!((conv[4] - silu(-1.0)).abs() < 1e-6);
        assert!((residual[4] - (1.0 + 1.0 + silu(-1.0))).abs() < 1e-6);
    }
}

/// The MTP block's input before its projection, for one position: for each
/// stream, the token embedding RMS-normalized with `enorm`, then that
/// stream's part of the trunk's residual `h` (`[streams][hidden]`), which
/// is RMS-normalized whole with `hnorm`. `[streams][2 * hidden]`.
///
/// llama.cpp `src/models/qwen4exp.cpp`, `graph_mtp`: `h_norm` is
/// `build_norm` over the `n_embd * hc` of `h`, `e_norm` the embedding's
/// repeated a stream, and the two are concatenated a stream for
/// `nextn.eh_proj`.
pub fn mtp_input(embedding: &[f32], h: &[f32], enorm: &[f32], hnorm: &[f32], eps: f32) -> Vec<f32> {
    let hidden = embedding.len();
    let e = crate::norm::rms_norm(embedding, enorm, eps);
    let h = crate::norm::rms_norm(h, hnorm, eps);
    h.chunks(hidden)
        .flat_map(|stream| e.iter().chain(stream).copied())
        .collect()
}

#[cfg(test)]
mod mtp_tests {
    use super::mtp_input;

    #[test]
    fn the_mtp_input_is_the_embedding_then_each_stream_of_the_residual() {
        // Unit gains and values whose RMS is one: nothing is rescaled.
        let e = [1.0f32, -1.0];
        let h = [1.0f32, 1.0, -1.0, -1.0, 1.0, -1.0];
        let out = mtp_input(&e, &h, &[1.0; 2], &[1.0; 6], 0.0);
        assert_eq!(
            out,
            [
                1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0
            ]
        );
        // The residual is normalized over all its streams at once: a
        // stream of zeros beside one of twos has RMS sqrt(2).
        let out = mtp_input(&[2.0], &[0.0, 2.0], &[1.0], &[1.0, 3.0], 0.0);
        let r = 2.0f32 / 2.0f32.sqrt();
        assert_eq!(out, [1.0, 0.0, 1.0, 3.0 * r]);
    }
}
