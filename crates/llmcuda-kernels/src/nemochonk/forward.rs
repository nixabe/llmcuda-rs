//! The whole forward pass, a layer at a time, from position zero in one
//! piece.
//!
//! It is the oracle for the device path and is itself held to llama.cpp's
//! tensors by `crates/llmcuda-engine/tests/nemochonk_reference.rs`. It is
//! not llama.cpp's arithmetic: ggml contracts a quantized weight with
//! activations it first rounds to int8, and every product here is fp32
//! against the dequantized weight.

use std::sync::Arc;

use llmcuda_model::{ModelConfig, NemoConfig, NemoFfn};

use super::{
    DeltaInput, activation, delta_product, indexer_score, layer_norm, route, sparse_selection,
    stream_read, stream_write,
};
pub use crate::inkling::{Weights, project};
use crate::norm::{rms_norm, sigmoid, silu, softplus};

/// Sees each named node as it is computed: the name llama.cpp gives it,
/// the layer, and the values. The streams arrive as `[positions][streams]
/// [n]`; llama.cpp holds them as `[positions][n][streams]`.
pub type Tap<'a> = &'a mut dyn FnMut(&str, usize, &[f32]);

/// The layer a tap is given for a node outside the layers.
pub const NO_LAYER: usize = usize::MAX;

struct Run<'a> {
    c: &'a ModelConfig,
    nemo: &'a NemoConfig,
    w: &'a dyn Weights,
    /// Hidden width.
    n: usize,
    /// Positions.
    t: usize,
}

fn nemo(c: &ModelConfig) -> &NemoConfig {
    c.get().expect("a nemochonk configuration")
}

/// The streams a sequence enters layer 0 with: every one the token's
/// embedding, `[positions][streams][n]`.
pub fn embed(c: &ModelConfig, w: &dyn Weights, tokens: &[u32]) -> Vec<f32> {
    let n = c.hidden_size as usize;
    let streams = nemo(c).streams as usize;
    tokens
        .iter()
        .flat_map(|&t| w.part("token_embd.weight", t as usize, n).repeat(streams))
        .collect()
}

/// Run one layer over the whole sequence, from position zero and a zero
/// state, advancing `streams` in place.
pub fn layer(c: &ModelConfig, w: &dyn Weights, l: usize, streams: &mut [f32], tap: Tap<'_>) {
    let nemo = nemo(c);
    let n = c.hidden_size as usize;
    let wide = n * nemo.streams as usize;
    let run = Run {
        c,
        nemo,
        w,
        n,
        t: streams.len() / wide,
    };
    let kind = nemo.ffn(l as u32);
    let x = run.read(l, streams, "hc_attn_read", "attn_norm");
    tap("attn_norm", l, &x);
    let routed =
        (kind == NemoFfn::Moe).then(|| run.read(l, streams, "hc_moe_read", "ffn_pre_exp_norm"));
    let out = if nemo.is_attention(l as u32) {
        run.attention(l, &x, tap)
    } else {
        run.recurrent(l, &x, tap)
    };
    run.write(l, streams, "hc_attn_mix", "hc_attn_write", &out);
    if kind != NemoFfn::None {
        let x = run.read(l, streams, "hc_ffn_read", "ffn_norm");
        let out = match &routed {
            Some(routed) => run.experts(l, &x, routed, tap),
            None => run.mlp(l, &x, "ffn_up", "ffn_down"),
        };
        run.write(l, streams, "hc_ffn_mix", "hc_ffn_write", &out);
    }
    tap("l_out", l, streams);
}

/// The hidden states the LM head reads, `[positions][n]`.
pub fn head_input(c: &ModelConfig, w: &dyn Weights, streams: &[f32]) -> Vec<f32> {
    let n = c.hidden_size as usize;
    let read = need(w, "hc_head_read.weight");
    let norm = need(w, "output_norm.weight");
    let eps = nemo(c).rms_eps();
    streams
        .chunks(n * read.len())
        .flat_map(|s| rms_norm(&stream_read(s, &read), &norm, eps))
        .collect()
}

/// [`embed`], every [`layer`], then [`head_input`].
pub fn hidden_states(c: &ModelConfig, w: &dyn Weights, tokens: &[u32], tap: Tap<'_>) -> Vec<f32> {
    let mut streams = embed(c, w, tokens);
    for l in 0..c.num_layers as usize {
        layer(c, w, l, &mut streams, tap);
    }
    head_input(c, w, &streams)
}

/// The MTP block in the file `w`, from position zero: a row `[n]` a position
/// of the trunk's hidden state there, `trunk`, and of the embedding of the
/// token after it, `embedded`. Gives the hidden states a head reads, whose
/// logits are of the token after that one.
///
/// The block is one layer over one stream, whose router and routed experts
/// read the stream before its attention (llama.cpp's `build_mtp`).
pub fn mtp_hidden_states(
    c: &ModelConfig,
    w: &dyn Weights,
    embedded: &[f32],
    trunk: &[f32],
    tap: Tap<'_>,
) -> Vec<f32> {
    let (nemo, n, l) = (nemo(c), c.hidden_size as usize, c.num_layers as usize);
    let t = embedded.len() / n;
    let run = Run { c, nemo, w, n, t };
    let normed = |x: &[f32], name: &str| -> Vec<f32> {
        let norm = run.weight(l, name);
        let rows = x.chunks(n);
        rows.flat_map(|x| rms_norm(x, &norm, nemo.rms_eps()))
            .collect()
    };
    let (e, h) = (
        normed(embedded, "nextn.enorm"),
        normed(trunk, "nextn.hnorm"),
    );
    let pairs: Vec<f32> = e
        .chunks(n)
        .zip(h.chunks(n))
        .flat_map(|(e, h)| [e, h].concat())
        .collect();
    let mut x = run.through(l, "nextn.eh_proj", &pairs, 2 * n);
    let add = |x: &mut [f32], y: Vec<f32>| x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
    let routed = normed(&x, "ffn_pre_exp_norm");
    let mixed = run.attention(l, &normed(&x, "attn_norm"), tap);
    add(&mut x, mixed);
    let out = run.experts(l, &normed(&x, "ffn_norm"), &routed, tap);
    add(&mut x, out);
    normed(&x, "nextn.shared_head_norm")
}

/// Logits of hidden states over the vocabulary.
pub fn logits(c: &ModelConfig, w: &dyn Weights, hidden: &[f32]) -> Vec<f32> {
    project(&need(w, "output.weight"), c.hidden_size as usize, hidden)
}

fn need(w: &dyn Weights, name: &str) -> Arc<Vec<f32>> {
    w.tensor(name)
        .unwrap_or_else(|| panic!("missing tensor {name}"))
}

impl Run<'_> {
    fn blk(&self, l: usize, name: &str) -> Arc<Vec<f32>> {
        need(self.w, &format!("blk.{l}.{name}"))
    }

    fn weight(&self, l: usize, name: &str) -> Arc<Vec<f32>> {
        self.blk(l, &format!("{name}.weight"))
    }

    /// `x W^T` for a matrix of the layer.
    fn through(&self, l: usize, name: &str, x: &[f32], width: usize) -> Vec<f32> {
        project(&self.weight(l, name), width, x)
    }

    fn read(&self, l: usize, streams: &[f32], read: &str, norm: &str) -> Vec<f32> {
        let (read, norm) = (self.weight(l, read), self.weight(l, norm));
        streams
            .chunks(self.n * read.len())
            .flat_map(|s| rms_norm(&stream_read(s, &read), &norm, self.nemo.rms_eps()))
            .collect()
    }

    fn write(&self, l: usize, streams: &mut [f32], mix: &str, write: &str, out: &[f32]) {
        let (mix, write) = (self.weight(l, mix), self.weight(l, write));
        for (s, out) in streams
            .chunks_mut(self.n * write.len())
            .zip(out.chunks(self.n))
        {
            stream_write(s, &mix, &write, out);
        }
    }

    /// `build_gdp`.
    fn recurrent(&self, l: usize, x: &[f32], tap: Tap<'_>) -> Vec<f32> {
        let g = self.c.gdn;
        let (h, d) = (g.qk_heads as usize, g.head_dim as usize);
        let (v, r) = (self.nemo.value_dim as usize, NemoConfig::STEPS as usize);
        let (n, t) = (self.n, self.t);
        let channels = self.nemo.conv_channels(&g) as usize;
        let taps = g.conv_kernel as usize;

        let q = self.through(l, "attn_q", x, n);
        let k = self.through(l, "attn_k", x, n);
        let val = self.through(l, "attn_v", x, n);
        let qkv: Vec<f32> = (0..t)
            .flat_map(|p| {
                let row = |m: &[f32], w: usize| m[p * w..][..w].to_vec();
                [row(&q, h * d), row(&k, r * h * d), row(&val, r * h * v)].concat()
            })
            .collect();
        let (mixed, _) = crate::conv::causal_depthwise_conv1d(
            &qkv,
            &self.weight(l, "ssm_conv1d"),
            &vec![0.0; channels * (taps - 1)],
            t,
            channels,
            taps,
        );
        let mixed: Vec<f32> = mixed.into_iter().map(silu).collect();

        let beta: Vec<f32> = self
            .through(l, "ssm_beta", x, n)
            .into_iter()
            .map(sigmoid)
            .collect();
        let (alpha, dt) = (
            self.through(l, "ssm_alpha", x, n),
            self.blk(l, "ssm_dt.bias"),
        );
        let a = self.weight(l, "ssm_a");
        let floor = self.nemo.decay_min();
        let mut out = vec![0.0f32; t * h * v];
        for head in 0..h {
            let mut state = vec![0.0f32; v * d];
            for p in 0..t {
                let row = &mixed[p * channels..][..channels];
                let steps = |at: usize, width: usize| -> Vec<f32> {
                    (0..r)
                        .flat_map(|s| row[at + (s * h + head) * width..][..width].to_vec())
                        .collect()
                };
                let mut log_decay = softplus(alpha[p * h + head] + dt[head]) * a[head];
                if floor < 0.0 {
                    log_decay = log_decay.clamp(floor, 0.0);
                }
                let read = delta_product(
                    &mut state,
                    DeltaInput {
                        q: &row[head * d..][..d],
                        k: &steps(h * d, d),
                        v: &steps((1 + r) * h * d, v),
                        beta: &(0..r)
                            .map(|s| beta[(p * r + s) * h + head])
                            .collect::<Vec<_>>(),
                        log_decay,
                    },
                    NemoConfig::QK_NORM_EPS,
                );
                out[(p * h + head) * v..][..v].copy_from_slice(&read);
            }
        }
        tap("attn_output", l, &out);

        let (gate, norm) = (
            self.through(l, "attn_gate", x, n),
            self.weight(l, "ssm_norm"),
        );
        let gated: Vec<f32> = out.iter().zip(&gate).map(|(o, g)| o * silu(*g)).collect();
        let normed: Vec<f32> = gated
            .chunks(v)
            .zip(norm.chunks(v).cycle())
            .flat_map(|(o, w)| rms_norm(o, w, self.nemo.rms_eps()))
            .collect();
        self.through(l, "attn_output", &normed, h * v)
    }

    /// `build_indexer_top_k`: what each position reads.
    fn selection(&self, l: usize, x: &[f32], tap: Tap<'_>) -> Vec<Vec<u32>> {
        let (n, t) = (self.n, self.t);
        let (h, d) = (
            self.nemo.indexer_heads as usize,
            self.nemo.indexer_head_dim as usize,
        );
        let budget = self.nemo.sparse_budget as usize;
        if t <= budget {
            return (0..t as u32).map(|p| (0..=p).collect()).collect();
        }
        let eps = self.nemo.layer_norm_eps();
        let normed = |x: &[f32], width: usize, name: &str| -> Vec<f32> {
            let (w, b) = (self.weight(l, name), self.blk(l, &format!("{name}.bias")));
            x.chunks(width)
                .flat_map(|x| layer_norm(x, &w, &b, eps))
                .collect()
        };
        let k = normed(
            &self.through(l, "indexer.attn_k", x, n),
            d,
            "indexer.k_norm",
        );
        let q = self.through(l, "indexer.attn_q_b", &normed(x, n, "indexer.q_norm"), n);
        let scale = 1.0 / ((d * h) as f32).sqrt();
        let weights: Vec<f32> = self
            .through(l, "indexer.proj", x, n)
            .into_iter()
            .map(|w| w * scale)
            .collect();
        tap("indexer_keys", l, &k);
        (0..t)
            .map(|p| {
                let (q, w) = (&q[p * h * d..][..h * d], &weights[p * h..][..h]);
                let scores: Vec<f32> = k[..(p + 1) * d]
                    .chunks(d)
                    .map(|k| indexer_score(q, k, w))
                    .collect();
                sparse_selection(&scores, budget)
            })
            .collect()
    }

    /// `build_mqa`: many query heads over one key and value head, no
    /// position encoding.
    fn attention(&self, l: usize, x: &[f32], tap: Tap<'_>) -> Vec<f32> {
        let a = self.c.attention;
        let (h, d) = (a.q_heads as usize, a.head_dim as usize);
        let selected = self.selection(l, x, tap);
        let q = self.through(l, "attn_q", x, self.n);
        let k = self.through(l, "attn_k", x, self.n);
        let v = self.through(l, "attn_v", x, self.n);
        let scale = 1.0 / (d as f32).sqrt();
        let mut out = vec![0.0f32; self.t * h * d];
        for (i, (out, q)) in out.chunks_mut(d).zip(q.chunks(d)).enumerate() {
            let read = &selected[i / h];
            let scores: Vec<f32> = read
                .iter()
                .map(|&j| {
                    let k = &k[j as usize * d..][..d];
                    q.iter().zip(k).map(|(q, k)| q * k).sum::<f32>() * scale
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = weights.iter().sum();
            for (&j, w) in read.iter().zip(&weights) {
                for (o, v) in out.iter_mut().zip(&v[j as usize * d..][..d]) {
                    *o += w / sum * v;
                }
            }
        }
        tap("kqv_out", l, &out);
        self.through(l, "attn_output", &out, h * d)
    }

    /// An ungated block between two matrices.
    fn mlp(&self, l: usize, x: &[f32], up: &str, down: &str) -> Vec<f32> {
        let mut inner = self.through(l, up, x, self.n);
        let width = inner.len() / self.t;
        for v in &mut inner {
            *v = activation(*v, NemoConfig::RELU_LIMIT);
        }
        self.through(l, down, &inner, width)
    }

    /// `build_moe`: the shared expert over `x`, the routed ones over
    /// `routed`.
    fn experts(&self, l: usize, x: &[f32], routed: &[f32], tap: Tap<'_>) -> Vec<f32> {
        let moe = self.c.moe().expect("a routed layer");
        let (latent, f) = (self.nemo.latent as usize, moe.expert_intermediate as usize);
        let logits = self.through(l, "ffn_gate_inp", routed, self.n);
        let narrow = self.through(l, "ffn_latent_down", routed, self.n);
        let bias = self.blk(l, "exp_probs_b.bias");
        let mut picked = Vec::new();
        let mut sum = vec![0.0f32; self.t * latent];
        for (p, sum) in sum.chunks_mut(latent).enumerate() {
            let r = route(
                &logits[p * bias.len()..][..bias.len()],
                &bias,
                moe.experts_per_token as usize,
                self.nemo.route_scale(),
                self.nemo.bias_on_logits,
            );
            let x = &narrow[p * latent..][..latent];
            for (&e, weight) in r.experts.iter().zip(&r.weights) {
                let part = |name: &str| {
                    let name = format!("blk.{l}.{name}.weight");
                    self.w.part(&name, e as usize, latent * f)
                };
                let mut inner = project(&part("ffn_up_exps"), latent, x);
                for v in &mut inner {
                    *v = activation(*v, NemoConfig::RELU_LIMIT);
                }
                let out = project(&part("ffn_down_exps"), f, &inner);
                for (s, o) in sum.iter_mut().zip(out) {
                    *s += o * weight;
                }
            }
            picked.extend(r.experts.iter().map(|&e| e as f32));
        }
        tap("ffn_moe_topk", l, &picked);
        tap("ffn_moe_out", l, &sum);
        let norm = self.weight(l, "ffn_routed_norm");
        let normed: Vec<f32> = sum
            .chunks(latent)
            .flat_map(|s| rms_norm(s, &norm, self.nemo.rms_eps()))
            .collect();
        let wide = self.through(l, "ffn_latent_up", &normed, latent);
        self.mlp(l, x, "ffn_up_shexp", "ffn_down_shexp")
            .iter()
            .zip(&wide)
            .map(|(s, r)| s + r)
            .collect()
    }
}
