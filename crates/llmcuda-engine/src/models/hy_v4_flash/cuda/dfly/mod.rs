//! DFly2.1 on CUDA: Hy4.1-flash's published drafter, over what the target's
//! last pass left on the card.
//!
//! [`llmcuda_model::dfly`] has what the drafter is. It keeps no cache of its
//! own. A draft goes on from one row of the target, the last it consumed,
//! and needs of it, besides the caches it is in, the pools its indexer
//! picked at the five layers the drafter reads and its hidden state behind
//! the final norm. A pass overwrites both, so `Kept` copies those of its
//! last [`BLOCK`] rows: after a verification the source is whichever row was
//! accepted last.
//!
//! A draft of `k` tokens is a block of `k` rows ([`Drafter::draft`]), run
//! with the target's own products on up to eight rows: a row's bits do not
//! depend on the rows beside it, so neither do the first tokens of a block
//! on how many follow.
//!
//! **On several cards.** Under a layer split the drafter is where the head
//! is, and every target layer it reads must be there with it. Under a tensor
//! split each card has the target's caches and hidden states whole. The
//! cards search their own part of the vocabulary, and each computes some of
//! the heads and channels, as of the target's. [`Drafter::load`] takes the
//! [`Share`], so that it can also be the layers on each card alike; that
//! was slower for every number of tokens (`docs/BENCHMARKS.md`, WHY NOT).

mod draft;
mod kept;
mod load;

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, DeviceAddress};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hy4::{self, HeadStack, Hy4Kernels, RowFormat};
use llmcuda_cuda::kernels::hy4_dfly::{
    AttendScratch, BLOCK, DflyKernels, DraftKeys, Drafted, KEYS, PickScratch, QuantRows, RANK,
};
use llmcuda_cuda::kernels::hy4_trunk::{Dense, TrunkKernels};
use llmcuda_cuda::kernels::lm_head::LmHeadKernels;
use llmcuda_gguf::{GgufFile, TensorInfo};
use llmcuda_model::{DflyConfig, ModelConfig};

pub(super) use kept::Drafting;

use super::loader::COLUMNS;
use super::share::Share;
use super::{Res, err};

/// One layer's weights on one card.
struct Layer {
    attn_norm: CudaSlice<f32>,
    q_a: Dense,
    q_a_norm: CudaSlice<f32>,
    q_b: Dense,
    kv_a: Dense,
    kv_norm: CudaSlice<f32>,
    k_b: HeadStack,
    v_b: HeadStack,
    sinks: CudaSlice<f32>,
    gate: Dense,
    out: Dense,
    post_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    /// Its channels' gate rows, then their up rows.
    gate_up: Dense,
    down: Dense,
}

/// What puts the target's state into the block.
struct Fusion {
    embed_norm: CudaSlice<f32>,
    hidden_norm: CudaSlice<f32>,
    project: Dense,
    gates: CudaSlice<f32>,
}

/// The correction of the logits and the confidence.
struct Chain {
    hidden_norm: CudaSlice<f32>,
    embed_norm: CudaSlice<f32>,
    /// The gate's rows and then the up's, their columns over the row and
    /// those over the token's embedding apart.
    of_row: Dense,
    of_token: Dense,
    down: CudaSlice<f32>,
    /// This card's tokens' rows.
    out: QuantRows,
    /// The first of them.
    first: usize,
    scale: CudaSlice<f32>,
    confidence: CudaSlice<f32>,
    bias: f32,
}

/// The target's row a draft goes on from, copied from its pass.
struct Kept {
    /// `[layers][BLOCK][511]`
    picks: CudaSlice<i32>,
    /// `[BLOCK][hidden]`
    hidden: CudaSlice<f32>,
}

/// What a draft works in, for [`BLOCK`] rows.
struct Scratch {
    /// `[layers]`: where the sequence's caches are, and whose they are.
    latents: CudaSlice<u64>,
    resident: u64,
    positions: CudaSlice<i32>,
    table: CudaSlice<i32>,
    turns: CudaSlice<f32>,
    /// The other base's rotations, which nothing reads.
    unread: CudaSlice<f32>,
    x: CudaSlice<f32>,
    input: CudaSlice<f32>,
    out: CudaSlice<f32>,
    joined: CudaSlice<f32>,
    q_a: CudaSlice<f32>,
    q_r: CudaSlice<f32>,
    kv: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    /// The queries, and a feed-forward block's gate and up rows.
    wide: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    /// The input of a block's last product.
    y: CudaSlice<f32>,
    attend: AttendScratch,
    keys: DraftKeys,
    logits: CudaSlice<f32>,
    of_rows: CudaSlice<f32>,
    of_token: CudaSlice<f32>,
    before: CudaSlice<f32>,
    pick: PickScratch,
}

/// The target's kernels and head, on the card a draft runs on.
pub struct Target<'a> {
    pub trunk: &'a TrunkKernels,
    pub attention: &'a Hy4Kernels,
    pub head: &'a LmHeadKernels,
    /// This card's tokens' rows, bf16.
    pub output: &'a CudaSlice<u8>,
}

/// One draft.
pub struct Job<'a> {
    /// Tokens wanted, at most [`DflyConfig::max_draft_tokens`].
    pub tokens: usize,
    /// The last token, which the target has not consumed.
    pub last: u32,
    /// The position of the one before it, the target's last row.
    pub source: usize,
    /// The last token's rotary time, which is one more than that unless the
    /// sequence has an image.
    pub time: i32,
    /// Which of the kept rows that is.
    pub kept: usize,
    /// Tells the sequence's caches from every other's.
    pub sequence: u64,
    /// The sequence's latent caches at the layers the drafter reads.
    pub latents: &'a [DeviceAddress],
    pub format: RowFormat,
}

/// The drafter on one card. Lives on its card's thread.
pub struct Drafter {
    config: DflyConfig,
    /// Its heads and channels: every one, or this card's.
    share: Share,
    kernels: DflyKernels,
    layers: Vec<Layer>,
    fusion: Fusion,
    output_norm: CudaSlice<f32>,
    chain: Chain,
    /// The target's token embeddings, raw Q8_0 blocks.
    table: CudaSlice<u8>,
    kept: Kept,
    s: Scratch,
}

fn zeros<T: llmcuda_backend::Element>(stream: &Arc<CudaStream>, len: usize) -> Res<CudaSlice<T>> {
    Cuda::alloc_zeros::<T>(stream, len.max(1)).map_err(err)
}

/// Floats a row of the buffers takes on a card with `share`.
struct Widths {
    hidden: usize,
    heads: usize,
    wide: usize,
    joined: usize,
}

impl Widths {
    fn new(c: &DflyConfig, share: &Share) -> Self {
        let heads = share.heads(c.heads as usize).len() * hy4::VALUE;
        let ff = share.ff(c.ffn_size as usize).len();
        Self {
            hidden: c.hidden_size as usize,
            heads,
            wide: heads.max(2 * ff),
            joined: heads.max(ff).next_multiple_of(COLUMNS),
        }
    }
}

impl Scratch {
    /// For a card that has `share` of the layers and searches `vocab`
    /// tokens, one of `cards` that do.
    fn new(
        stream: &Arc<CudaStream>,
        c: &DflyConfig,
        share: &Share,
        vocab: usize,
        cards: usize,
    ) -> Res<Self> {
        let w = Widths::new(c, share);
        let rows = |width: usize| zeros::<f32>(stream, BLOCK * width);
        let layers = c.num_layers as usize;
        Ok(Self {
            latents: zeros(stream, layers)?,
            resident: 0,
            positions: zeros(stream, BLOCK * 3)?,
            table: zeros(stream, BLOCK * 4)?,
            turns: rows(hy4::ROPE)?,
            unread: rows(hy4::ROPE)?,
            x: rows(w.hidden)?,
            input: rows(w.hidden)?,
            out: rows(w.hidden)?,
            joined: zeros(stream, 2 * w.hidden)?,
            q_a: rows(c.q_rank as usize)?,
            q_r: rows(c.q_rank as usize)?,
            kv: rows(hy4::ROW)?,
            gate: rows(w.heads)?,
            wide: rows(w.wide)?,
            attended: rows(w.heads)?,
            y: rows(w.joined)?,
            attend: AttendScratch::new(stream, w.heads / hy4::VALUE).map_err(err)?,
            keys: DraftKeys::new(stream, layers).map_err(err)?,
            logits: rows(vocab)?,
            of_rows: rows(2 * c.correction_ffn as usize)?,
            of_token: zeros(stream, 2 * c.correction_ffn as usize)?,
            before: zeros(stream, w.hidden)?,
            pick: PickScratch::new(stream, cards).map_err(err)?,
        })
    }
}

impl Drafter {
    /// The target layers it reads, counted from zero.
    pub fn target_layers(&self) -> &[u32] {
        &self.config.target_layers
    }

    /// Keep what the last rows of a pass of `rows` picked at the target's
    /// layer `layer`, if the drafter reads it: `picks` is `[rows][511]`.
    pub fn keep_picks(
        &mut self,
        stream: &Arc<CudaStream>,
        layer: usize,
        picks: &CudaSlice<i32>,
        rows: usize,
    ) -> Res<()> {
        let layers = &self.config.target_layers;
        let Some(pair) = layers.iter().position(|&l| l as usize == layer) else {
            return Ok(());
        };
        let kept = rows.min(BLOCK);
        let (from, to) = ((rows - kept) * hy4::PICKS, pair * BLOCK * hy4::PICKS);
        let len = kept * hy4::PICKS;
        Cuda::copy(stream, picks, from, &mut self.kept.picks, to, len).map_err(err)
    }

    /// Keep the hidden states of the last rows of a pass of `rows`, as the
    /// head reads them: `hidden` is `[rows][n]`.
    pub fn keep_hidden(
        &mut self,
        stream: &Arc<CudaStream>,
        hidden: &CudaSlice<f32>,
        rows: usize,
    ) -> Res<()> {
        let (kept, n) = (rows.min(BLOCK), self.config.hidden_size as usize);
        let from = (rows - kept) * n;
        Cuda::copy(stream, hidden, from, &mut self.kept.hidden, 0, kept * n).map_err(err)
    }

    /// The tokens of the last draft, `[tokens][2]` of [`Drafted::from_raw`],
    /// once the stream gets there.
    pub fn drafted(&self) -> &CudaSlice<i32> {
        &self.s.pick.drafted
    }

    /// Read them. Waits.
    pub fn read(&self, stream: &Arc<CudaStream>, out: &mut [Drafted]) -> Res<()> {
        let mut raw = [0i32; 2 * BLOCK];
        let raw = &mut raw[..2 * out.len()];
        Cuda::copy_to_host(stream, self.drafted(), 0, raw).map_err(err)?;
        for (out, raw) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
            *out = Drafted::from_raw(*raw);
        }
        Ok(())
    }

    /// The last draft's rows behind the final norm, `[BLOCK][n]`, for a test
    /// to look at.
    pub fn states(&self) -> &CudaSlice<f32> {
        &self.s.input
    }

    /// Device bytes of the weights, the target's embeddings included.
    pub fn weight_bytes(&self) -> usize {
        let layer = |l: &Layer| {
            let dense = [
                &l.q_a, &l.q_b, &l.kv_a, &l.gate, &l.out, &l.gate_up, &l.down,
            ];
            let small = [
                &l.attn_norm,
                &l.q_a_norm,
                &l.kv_norm,
                &l.sinks,
                &l.post_norm,
                &l.ffn_norm,
            ];
            dense.iter().map(|d| d.bytes()).sum::<usize>()
                + small.iter().map(|s| 4 * s.len()).sum::<usize>()
                + l.k_b.bytes()
                + l.v_b.bytes()
        };
        let (f, c) = (&self.fusion, &self.chain);
        let small = [
            &f.embed_norm,
            &f.hidden_norm,
            &f.gates,
            &self.output_norm,
            &c.hidden_norm,
            &c.embed_norm,
            &c.down,
            &c.scale,
            &c.confidence,
        ];
        self.layers.iter().map(layer).sum::<usize>()
            + small.iter().map(|s| 4 * s.len()).sum::<usize>()
            + [&f.project, &c.of_row, &c.of_token]
                .iter()
                .map(|d| d.bytes())
                .sum::<usize>()
            + c.out.bytes()
            + self.table.len()
    }
}

/// Device bytes of the drafter `file` on a card with the head, one of `parts`
/// that share the model, the target's embeddings included: what a server
/// plans for. As much as [`Drafter::load`] uploads and works in, but for
/// buffers of a few rows.
pub(crate) fn planned_bytes(file: &GgufFile, config: &ModelConfig, parts: usize) -> Res<usize> {
    let c = DflyConfig::from_gguf(file, config).map_err(err)?;
    let share = Share {
        layers: 0..0,
        part: 0,
        parts,
    };
    // Norms, the key projection and what is outside the layers are whole.
    let divided = [
        "attn_q_b",
        "attn_k_b",
        "attn_v_b",
        "attn_gate",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    ];
    let of = |t: &TensorInfo| {
        let name = t.name.strip_prefix("blk.").and_then(|n| n.split_once('.'));
        let name = name.and_then(|(_, n)| n.strip_suffix(".weight"));
        let cut = name.is_some_and(|n| divided.contains(&n)) || t.name == "corr.output.weight";
        (t.n_bytes as usize).div_ceil(if cut { parts } else { 1 })
    };
    let weights: usize = file.tensors().iter().map(of).sum();
    let table = c.vocab_size as usize * (c.hidden_size as usize / 32 * 34);
    let queries = BLOCK * share.heads(c.heads as usize).len();
    let keys = c.num_layers as usize * KEYS * hy4::ROW * 2;
    let scores = queries * (KEYS * 6 + hy4::LATENT * 4);
    let logits = BLOCK * share.vocab(c.vocab_size as usize).len() * 4;
    Ok(weights + table + keys + scores + logits)
}

/// Whether the kernels are built for this drafter's sizes.
fn check(c: &DflyConfig) -> Res<()> {
    let block = c.block_size as usize <= BLOCK;
    let ffn = (c.correction_ffn as usize).is_multiple_of(128);
    let hidden = (c.hidden_size as usize).is_multiple_of(COLUMNS);
    if c.correction_rank as usize != RANK || !block || !ffn || !hidden {
        return Err(err(format!(
            "a drafter of blocks of {}, a correction of {} by {} over {} channels",
            c.block_size, c.correction_rank, c.correction_ffn, c.hidden_size
        )));
    }
    Ok(())
}
