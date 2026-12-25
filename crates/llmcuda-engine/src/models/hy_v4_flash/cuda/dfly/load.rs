//! The drafter's file and the target's embeddings, to one card.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hy4::{self, HeadStack};
use llmcuda_cuda::kernels::hy4_dfly::{BLOCK, DflyKernels, QuantRows, RANK};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::dfly::FUSED_ROWS;
use llmcuda_model::{DflyConfig, Hy4Config, ModelConfig};

use super::super::loader::Loader;
use super::super::share::Share;
use super::super::{Res, err};
use super::{Chain, Drafter, Fusion, Kept, Layer, Scratch, check, zeros};

/// Bytes of a Q8_0 row of `n`.
const fn q8_row(n: usize) -> usize {
    n / 32 * 34
}

impl Drafter {
    /// Load the drafter `file` to draft for the target `config`, whose
    /// embeddings are the raw Q8_0 rows `embeddings`.
    ///
    /// `share` is what this card computes of the layers, `vocab` the tokens
    /// it has the target's logits of, one of `cards` parts.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        config: &ModelConfig,
        embeddings: &[u8],
        share: Share,
        vocab: Range<usize>,
        cards: usize,
    ) -> Res<Self> {
        let hy = config
            .get::<Hy4Config>()
            .ok_or_else(|| err("a drafter of another target"))?;
        let c = DflyConfig::from_gguf(file, config).map_err(err)?;
        check(&c)?;
        let loader = Loader {
            stream,
            file,
            config,
            hy,
            share: &share,
        };
        let n = c.hidden_size as usize;
        if embeddings.len() != c.vocab_size as usize * q8_row(n) {
            return Err(err("the target's embeddings are not a Q8_0 row a token"));
        }
        let layers = (0..c.num_layers).map(|i| layer(&loader, &c, i));
        let layers = layers.collect::<Res<_>>()?;
        let norm = |name: &str| loader.floats(name, &[n]);
        let picks = c.num_layers as usize * BLOCK * hy4::PICKS;
        let made = Self {
            kernels: DflyKernels::new(stream.context()).map_err(err)?,
            layers,
            fusion: Fusion {
                embed_norm: norm("fusion.enorm.weight")?,
                hidden_norm: norm("fusion.hnorm.weight")?,
                project: loader.dense("fusion.eh_proj.weight", n, 2 * n)?,
                gates: loader.floats("fusion.gates.weight", &[n, FUSED_ROWS])?,
            },
            output_norm: norm("output_norm.weight")?,
            chain: chain(&loader, &c, vocab.clone())?,
            table: Cuda::upload(stream, embeddings).map_err(err)?,
            kept: Kept {
                picks: zeros(stream, picks)?,
                hidden: zeros(stream, BLOCK * n)?,
            },
            s: Scratch::new(stream, &c, &share, vocab.len(), cards)?,
            config: c,
            share,
        };
        Cuda::synchronize(stream).map_err(err)?;
        Ok(made)
    }
}

fn layer(l: &Loader<'_>, c: &DflyConfig, i: u32) -> Res<Layer> {
    let name = |suffix: &str| format!("blk.{i}.{suffix}.weight");
    let (n, rank) = (c.hidden_size as usize, c.q_rank as usize);
    let total = c.heads as usize;
    let heads = l.share.heads(total);
    let of_heads = |width: usize| heads.start * width..heads.end * width;
    let stack = |suffix: &str, output: usize, input: usize| -> Res<HeadStack> {
        let bytes = l.tensor(&name(suffix), GgmlType::Q8_0, &[input, output, total])?;
        let kept = &bytes[of_heads(output * q8_row(input))];
        HeadStack::upload(l.stream, kept, heads.len(), output, input).map_err(err)
    };
    // A run of a matrix's rows, or of its columns.
    let rows = |suffix: &str, all: usize, columns: usize, keep: Range<usize>| {
        l.part(&name(suffix), [all, columns], keep, 0..columns)
    };
    let columns = |suffix: &str, all: usize, keep: Range<usize>| {
        l.joined(&[l.part(&name(suffix), [n, all], 0..n, keep)?])
    };
    let sinks = l.host_floats(&name("attn_sinks"), &[total])?;
    let (ffn, ff) = (c.ffn_size as usize, l.share.ff(c.ffn_size as usize));
    let of_values = of_heads(hy4::VALUE);
    Ok(Layer {
        attn_norm: l.floats(&name("attn_norm"), &[n])?,
        q_a: l.dense(&name("attn_q_a"), rank, n)?,
        q_a_norm: l.floats(&name("attn_q_a_norm"), &[rank])?,
        q_b: l.stacked(&[rows(
            "attn_q_b",
            total * hy4::QUERY,
            rank,
            of_heads(hy4::QUERY),
        )?])?,
        kv_a: l.dense(&name("attn_kv_a_mqa"), hy4::ROW, n)?,
        kv_norm: l.floats(&name("attn_kv_a_norm"), &[hy4::LATENT])?,
        k_b: stack("attn_k_b", hy4::LATENT, hy4::NOPE)?,
        v_b: stack("attn_v_b", hy4::VALUE, hy4::LATENT)?,
        sinks: Cuda::upload(l.stream, &sinks[heads.clone()]).map_err(err)?,
        gate: l.stacked(&[rows("attn_gate", total * hy4::VALUE, n, of_values.clone())?])?,
        out: columns("attn_output", total * hy4::VALUE, of_values)?,
        post_norm: l.floats(&name("post_attention_norm"), &[n])?,
        ffn_norm: l.floats(&name("ffn_norm"), &[n])?,
        gate_up: l.stacked(&[
            rows("ffn_gate", ffn, n, ff.clone())?,
            rows("ffn_up", ffn, n, ff.clone())?,
        ])?,
        down: columns("ffn_down", ffn, ff)?,
    })
}

fn chain(l: &Loader<'_>, c: &DflyConfig, vocab: Range<usize>) -> Res<Chain> {
    let (n, ffn) = (c.hidden_size as usize, c.correction_ffn as usize);
    let half = |columns: Range<usize>| {
        let part = |name| l.part(name, [ffn, 2 * n], 0..ffn, columns.clone());
        l.stacked(&[part("corr.ffn_gate.weight")?, part("corr.ffn_up.weight")?])
    };
    let total = c.vocab_size as usize;
    let out = l.tensor("corr.output.weight", GgmlType::Q8_0, &[RANK, total])?;
    let own = &out[vocab.start * q8_row(RANK)..vocab.end * q8_row(RANK)];
    let down = l.tensor("corr.ffn_down.weight", GgmlType::Q8_0, &[ffn, RANK])?;
    Ok(Chain {
        hidden_norm: l.floats("corr.hidden_norm.weight", &[n])?,
        embed_norm: l.floats("corr.embed_norm.weight", &[n])?,
        of_row: half(0..n)?,
        of_token: half(n..2 * n)?,
        down: Cuda::upload(l.stream, &q8_floats(down)).map_err(err)?,
        out: QuantRows::upload(l.stream, own).map_err(err)?,
        first: vocab.start,
        scale: l.floats("corr.slot_scale.weight", &[c.max_draft_tokens() as usize])?,
        confidence: l.floats("confidence.weight", &[n + RANK])?,
        bias: l.host_floats("confidence.bias", &[1])?[0],
    })
}

/// What Q8_0 blocks stand for.
fn q8_floats(bytes: &[u8]) -> Vec<f32> {
    let blocks = bytes.as_chunks::<34>().0.iter();
    let values = blocks.flat_map(|block| {
        let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
        block[2..].iter().map(move |&q| f32::from(q as i8) * scale)
    });
    values.collect()
}
