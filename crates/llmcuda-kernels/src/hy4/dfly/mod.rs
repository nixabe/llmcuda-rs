//! DFly2.1, Hy4.1-flash's block drafter, as a scalar reference.
//!
//! What it is is described in [`llmcuda_model::dfly`]. A pass goes:
//!
//! 1. [`fuse`]: the block's embeddings, the first three with what the target
//!    left added to them;
//! 2. [`Layer::forward`], a layer after another: latent attention, whose
//!    keys and values are [`history`], the paired target layer's cache rows,
//!    and then the block's own up to the row that reads; and a SwiGLU;
//! 3. [`draft`]: a token a row, each chosen with the one before it in hand.
//!
//! The attention is the target's sparse layer's ([`absorbed_query`],
//! [`attend`]) but for where its keys come from.
//!
//! `tools/oracle/dfly.py` computes the same pass from the publisher's file in
//! fp64, with a key and a value a head as vLLM and SGLang have them, and
//! `tests/dfly_golden.rs` holds this to it.

mod weights;

pub use weights::{Matrix, Weights};

use super::{
    KEY, LATENT, QUERY, SPARSE_BASE, VALUE, absorbed_query, attend, dot, latent_row, project_heads,
    sparse_keys, turn,
};
use crate::mrope::MropePos;
use crate::norm::{rms_norm, sigmoid, silu};

/// `w x`, for a matrix of rows `x` long.
fn times(w: &[f32], x: &[f32]) -> Vec<f32> {
    assert!(w.len().is_multiple_of(x.len()), "a matrix of whole rows");
    w.chunks_exact(x.len()).map(|row| dot(row, x)).collect()
}

/// `down (silu(gate x) * up x)`.
fn swiglu(gate: &[f32], up: &[f32], down: &[f32], x: &[f32]) -> Vec<f32> {
    let inner: Vec<f32> = times(gate, x)
        .into_iter()
        .zip(times(up, x))
        .map(|(g, u)| silu(g) * u)
        .collect();
    times(down, &inner)
}

/// What puts the target's hidden state into the block.
#[derive(Clone, Copy)]
pub struct Fusion<'a> {
    /// `[n]`, the norms of the last token's embedding and of the state.
    pub embed_norm: &'a [f32],
    pub hidden_norm: &'a [f32],
    /// `[n][2n]`, over the embedding and then the state.
    pub project: &'a [f32],
    /// `[3][n]`, one a row.
    pub gates: &'a [f32],
}

/// A block's input, `[rows][n]`: the last token's embedding, then the mask's,
/// with the joined embedding and state added to the first three by a gate a
/// channel.
///
/// `hidden` is the target's hidden state of the token before the last one,
/// behind its final norm: what its head made the last token from.
pub fn fuse(
    last: &[f32],
    mask: &[f32],
    hidden: &[f32],
    rows: usize,
    w: &Fusion,
    eps: f32,
) -> Vec<f32> {
    let n = last.len();
    let mut joined = rms_norm(last, w.embed_norm, eps);
    joined.extend(rms_norm(hidden, w.hidden_norm, eps));
    let fused = times(w.project, &joined);
    let mut block = Vec::with_capacity(rows * n);
    for row in 0..rows {
        block.extend_from_slice(if row == 0 { last } else { mask });
    }
    for (row, gate) in block.chunks_exact_mut(n).zip(w.gates.chunks_exact(n)) {
        for ((x, f), g) in row.iter_mut().zip(&fused).zip(gate) {
            *x += f * g;
        }
    }
    block
}

/// The target's cache rows a layer reads, `[reads][KEY]`: those its paired
/// layer's row at position `source` read — the pools of `picks` and its own
/// pool up to itself — in that order.
///
/// `source` is the last token the target has consumed, the one before the
/// block's first.
pub fn history(cache: &[f32], source: usize, picks: &[u32]) -> Vec<f32> {
    let keys = sparse_keys(source, picks);
    let rows = keys.iter().flat_map(|&j| &cache[j * KEY..][..KEY]);
    rows.copied().collect()
}

/// One layer's weights.
#[derive(Clone, Copy)]
pub struct Layer<'a> {
    pub heads: usize,
    /// `[n]`
    pub attn_norm: &'a [f32],
    /// `[q_rank][n]`, `[q_rank]`, `[heads * QUERY][q_rank]`
    pub q_a: &'a [f32],
    pub q_a_norm: &'a [f32],
    pub q_b: &'a [f32],
    /// `[KEY][n]`, `[LATENT]`
    pub kv_a: &'a [f32],
    pub kv_norm: &'a [f32],
    /// `[heads][LATENT][NOPE]`, `[heads][VALUE][LATENT]`
    pub k_b: &'a [f32],
    pub v_b: &'a [f32],
    /// `[heads]`
    pub sinks: &'a [f32],
    /// `[heads * VALUE][n]`, `[n][heads * VALUE]`
    pub gate: &'a [f32],
    pub out: &'a [f32],
    /// `[n]`, the norm of what attention adds.
    pub post_norm: &'a [f32],
    /// `[n]`, then `[ffn][n]` twice and `[n][ffn]`
    pub ffn_norm: &'a [f32],
    pub ffn_gate: &'a [f32],
    pub ffn_up: &'a [f32],
    pub ffn_down: &'a [f32],
}

impl Layer<'_> {
    /// The block's own cache rows, `[rows][KEY]`, from its normed input.
    fn block_rows(&self, normed: &[Vec<f32>], positions: &[MropePos], eps: f32) -> Vec<f32> {
        let rows = normed.iter().zip(positions).flat_map(|(x, &at)| {
            latent_row(
                &times(self.kv_a, x),
                self.kv_norm,
                eps,
                &turn(at, SPARSE_BASE),
            )
        });
        rows.collect()
    }

    /// What attention adds to each row of the block `x`, `[rows][n]`, at
    /// `positions`; `history` is `[reads][KEY]`.
    pub fn attention(
        &self,
        x: &[f32],
        history: &[f32],
        positions: &[MropePos],
        eps: f32,
    ) -> Vec<f32> {
        let n = self.attn_norm.len();
        let normed: Vec<Vec<f32>> = x
            .chunks_exact(n)
            .map(|row| rms_norm(row, self.attn_norm, eps))
            .collect();
        assert_eq!(normed.len(), positions.len(), "a position a row");
        let mut cache = history.to_vec();
        cache.extend(self.block_rows(&normed, positions, eps));
        let reads = history.len() / KEY;
        over_rows(normed.len(), |i| {
            let x = &normed[i];
            let q = rms_norm(&times(self.q_a, x), self.q_a_norm, eps);
            let q = times(self.q_b, &q);
            debug_assert_eq!(q.len(), self.heads * QUERY);
            let q = absorbed_query(&q, self.k_b, self.heads, &turn(positions[i], SPARSE_BASE));
            let keys: Vec<usize> = (0..reads + i + 1).collect();
            let read = attend(&q, &cache, &keys, self.sinks);
            debug_assert_eq!(read.len(), self.heads * LATENT);
            let mut read = project_heads(self.v_b, &read, self.heads);
            debug_assert_eq!(read.len(), self.heads * VALUE);
            for (r, g) in read.iter_mut().zip(times(self.gate, x)) {
                *r *= sigmoid(g);
            }
            rms_norm(&times(self.out, &read), self.post_norm, eps)
        })
        .concat()
    }

    /// What the feed-forward block adds to each row.
    pub fn feed_forward(&self, x: &[f32], eps: f32) -> Vec<f32> {
        let n = self.ffn_norm.len();
        over_rows(x.len() / n, |i| {
            let x = rms_norm(&x[i * n..][..n], self.ffn_norm, eps);
            swiglu(self.ffn_gate, self.ffn_up, self.ffn_down, &x)
        })
        .concat()
    }

    /// The layer: both blocks' outputs added to the rows `x`, in place.
    pub fn forward(&self, x: &mut [f32], history: &[f32], positions: &[MropePos], eps: f32) {
        let add = |x: &mut [f32], y: Vec<f32>| x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
        let read = self.attention(x, history, positions, eps);
        add(x, read);
        let made = self.feed_forward(x, eps);
        add(x, made);
    }
}

/// The correction of the target's logits, of low rank.
#[derive(Clone, Copy)]
pub struct Correction<'a> {
    /// `[n]`, the norms of a row and of the embedding of the token before it.
    pub hidden_norm: &'a [f32],
    pub embed_norm: &'a [f32],
    /// `[ffn][2n]` twice, over the row and then the embedding; `[rank][ffn]`
    pub gate: &'a [f32],
    pub up: &'a [f32],
    pub down: &'a [f32],
    /// `[vocab][rank]`
    pub out: &'a [f32],
    /// `[slots]`, one a proposed token.
    pub scale: &'a [f32],
}

impl Correction<'_> {
    /// Its bottleneck for row `slot`, `[rank]`.
    pub fn low(&self, hidden: &[f32], before: &[f32], slot: usize, eps: f32) -> Vec<f32> {
        let mut x = rms_norm(hidden, self.hidden_norm, eps);
        x.extend(rms_norm(before, self.embed_norm, eps));
        let mut low = swiglu(self.gate, self.up, self.down, &x);
        low.iter_mut().for_each(|v| *v *= self.scale[slot]);
        low
    }
}

/// The head that says how likely the target is to agree.
#[derive(Clone, Copy)]
pub struct Confidence<'a> {
    /// `[n + rank]`, over a row and the correction's bottleneck.
    pub weight: &'a [f32],
    pub bias: f32,
}

impl Confidence<'_> {
    pub fn of(&self, hidden: &[f32], low: &[f32]) -> f32 {
        let (h, l) = self.weight.split_at(hidden.len());
        sigmoid(dot(h, hidden) + dot(l, low) + self.bias)
    }
}

/// A token a row proposes.
#[derive(Debug, Clone, PartialEq)]
pub struct Proposed {
    pub token: u32,
    /// Its logits, corrected.
    pub logits: Vec<f32>,
    /// The correction's bottleneck.
    pub low: Vec<f32>,
    /// The probability that the target agrees, given it did so far.
    pub confidence: f32,
}

/// The tokens the rows `hidden`, `[rows][n]` behind the drafter's final norm,
/// propose after the token `last`, greedily: the first of equal logits.
///
/// `embed` gives a token's embedding and `head` the target's logits of a
/// row, as many as the correction has.
pub fn draft(
    hidden: &[f32],
    last: u32,
    correction: &Correction,
    confidence: &Confidence,
    eps: f32,
    embed: &dyn Fn(u32) -> Vec<f32>,
    head: &dyn Fn(&[f32]) -> Vec<f32>,
) -> Vec<Proposed> {
    let n = correction.hidden_norm.len();
    let mut before = last;
    let rows = hidden.chunks_exact(n).enumerate();
    rows.map(|(slot, row)| {
        let low = correction.low(row, &embed(before), slot, eps);
        let mut logits = head(row);
        let deltas = times(correction.out, &low);
        assert_eq!(logits.len(), deltas.len(), "one vocabulary");
        logits.iter_mut().zip(deltas).for_each(|(l, d)| *l += d);
        let mut best = 0;
        for (token, &logit) in logits.iter().enumerate() {
            if logit > logits[best] {
                best = token;
            }
        }
        before = best as u32;
        Proposed {
            token: before,
            confidence: confidence.of(row, &low),
            logits,
            low,
        }
    })
    .collect()
}

/// `f` of every row, in order, a thread each: a block is a few rows.
fn over_rows<T: Send>(rows: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let f = &f;
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..rows).map(|row| scope.spawn(move || f(row))).collect();
        let done = threads.into_iter();
        done.map(|t| t.join().expect("a reference row does not panic"))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Xorshift64Star;

    /// A row of a shorter block is the same row of a longer one, and no row
    /// reads one after it: a caller may ask for fewer tokens than the block
    /// was trained with and lose none of the first.
    #[test]
    fn a_shorter_block_is_the_beginning_of_a_longer_one() {
        let (n, heads, q_rank, ffn) = (32, 2, 16, 48);
        let mut rng = Xorshift64Star::new(41);
        let mut m = |len: usize| rng.vec_f32(len, -0.2, 0.2);
        let (q_a, q_b) = (m(q_rank * n), m(heads * QUERY * q_rank));
        let (kv_a, k_b) = (m(KEY * n), m(heads * LATENT * super::super::NOPE));
        let (v_b, sinks) = (m(heads * VALUE * LATENT), m(heads));
        let (gate, out) = (m(heads * VALUE * n), m(n * heads * VALUE));
        let (ffn_gate, ffn_up, ffn_down) = (m(ffn * n), m(ffn * n), m(n * ffn));
        let ones = vec![1.0f32; LATENT];
        let w = Layer {
            heads,
            attn_norm: &ones[..n],
            q_a: &q_a,
            q_a_norm: &ones[..q_rank],
            q_b: &q_b,
            kv_a: &kv_a,
            kv_norm: &ones,
            k_b: &k_b,
            v_b: &v_b,
            sinks: &sinks,
            gate: &gate,
            out: &out,
            post_norm: &ones[..n],
            ffn_norm: &ones[..n],
            ffn_gate: &ffn_gate,
            ffn_up: &ffn_up,
            ffn_down: &ffn_down,
        };
        let block = m(4 * n);
        let kept = m(9 * KEY);
        let positions: Vec<_> = (9..13).map(MropePos::text).collect();
        let run = |rows: usize, block: &[f32]| {
            let mut x = block[..rows * n].to_vec();
            w.forward(&mut x, &kept, &positions[..rows], 1e-5);
            x
        };
        let whole = run(4, &block);
        assert_eq!(run(2, &block), whole[..2 * n]);
        let mut other = block.clone();
        other[2 * n] += 1.0;
        let moved = run(4, &other);
        assert_eq!(moved[..2 * n], whole[..2 * n]);
        assert_ne!(moved[3 * n..], whole[3 * n..], "a later row reads it");
    }

    /// The fused state reaches the first three rows, each by its own gate.
    #[test]
    fn a_state_is_added_to_three_rows() {
        let ones = [1.0f32; 2];
        // Takes the state's two channels as they are.
        let project = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let gates = [1.0, 1.0, 0.5, 0.5, 0.0, 2.0];
        let w = Fusion {
            embed_norm: &ones,
            hidden_norm: &ones,
            project: &project,
            gates: &gates,
        };
        let block = fuse(&[10.0, 10.0], &[20.0, 20.0], &[3.0, 3.0], 4, &w, 0.0);
        let near = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5);
        assert!(near(
            &block,
            &[11.0, 11.0, 20.5, 20.5, 20.0, 22.0, 20.0, 20.0]
        ));
    }

    /// A token is chosen with the one before it: the correction alone moves
    /// the second choice.
    #[test]
    fn a_token_depends_on_the_one_before() {
        // One channel; the correction's bottleneck is the token before.
        let w = Correction {
            hidden_norm: &[1.0],
            embed_norm: &[1.0],
            gate: &[0.0, 50.0],
            up: &[0.0, 1.0],
            down: &[1.0],
            out: &[0.0, 1.0, 0.0],
            scale: &[0.0, 1.0],
        };
        let confidence = Confidence {
            weight: &[0.0, 1.0],
            bias: 0.0,
        };
        // Token 2 is the head's; only after token 2 is 1 worth more.
        let embed = |t: u32| vec![if t == 2 { 1.0 } else { -1.0 }];
        let head = |_: &[f32]| vec![0.0, 0.0, 1.0];
        let got = draft(&[1.0, 1.0], 0, &w, &confidence, 0.0, &embed, &head);
        let tokens: Vec<u32> = got.iter().map(|p| p.token).collect();
        assert_eq!(tokens, [2, 1]);
        assert_eq!(got[0].confidence, 0.5, "the first slot's scale is zero");
        assert!(got[1].confidence > 0.99);
    }
}
