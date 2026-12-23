//! The drafter's weights and scratch.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::DSparkConfig;

use super::super::device::kernels::attention::{AttentionKernels, AttnDecodeScratch};
use super::super::device::kernels::dspark::DSparkKernels;
use super::super::device::kernels::q8_repack::Q8Repack;
use super::super::device::{Buffer, Context, Device, Stream};
use super::super::{InklingModel, Loader, Matrix, Res, bad};

pub(super) struct Layer {
    pub(super) attn_norm: Buffer<f32>,
    pub(super) wq: Matrix,
    pub(super) wk: Matrix,
    pub(super) wv: Matrix,
    pub(super) wo: Matrix,
    pub(super) wk_ctx: Matrix,
    pub(super) wv_ctx: Matrix,
    pub(super) q_norm: Buffer<f32>,
    pub(super) k_norm: Buffer<f32>,
    pub(super) k_ctx_norm: Buffer<f32>,
    pub(super) ctx_norm: Buffer<f32>,
    pub(super) ffn_norm: Buffer<f32>,
    pub(super) gate: Matrix,
    pub(super) up: Matrix,
    pub(super) down: Matrix,
}

/// The drafter on one device: weights, kernels and step scratch, shared by
/// every sequence.
pub struct DSpark {
    pub(super) config: DSparkConfig,
    pub(super) kernels: DSparkKernels,
    pub(super) attn: AttentionKernels,
    pub(super) dec: AttnDecodeScratch,
    pub(super) layers: Vec<Layer>,
    pub(super) tok_norm: Buffer<f32>,
    pub(super) output_norm: Buffer<f32>,
    /// `[block - 1][n]`: the input of masked slot `k + 1` is row `k`.
    pub(super) mask_embd: Buffer<f32>,
    /// `[layers + 1][taps]`: a mix a layer, then the Markov head's.
    pub(super) mixes: Buffer<f32>,
    pub(super) markov_ctx_norm: Buffer<f32>,
    /// bf16, `[vocab][rank]`.
    pub(super) w1: Buffer<u16>,
    pub(super) w2: Matrix,
    pub(super) w2_bias: Buffer<f32>,
    pub(super) joint: Matrix,
    pub(super) joint_bias: Buffer<f32>,
    bytes: usize,
    /// Positions of the full-attention layers a context keeps, when
    /// bounded.
    pub(super) full_keep: Option<usize>,

    /// Rows one injection takes at most.
    pub(super) max_rows: usize,
    pub(super) mixed: Buffer<f32>,
    pub(super) ctx_normed: Buffer<f32>,
    pub(super) ctx_k: Buffer<f32>,
    pub(super) ctx_k_normed: Buffer<f32>,
    pub(super) ctx_k_roped: Buffer<f32>,
    pub(super) ctx_v: Buffer<f32>,
    /// Every GEMM's input, rounded to binary16.
    pub(super) half: Buffer<u16>,

    pub(super) d_id: Buffer<i32>,
    pub(super) anchor: Buffer<f32>,
    pub(super) host_embd: Vec<f32>,
    pub(super) x: Buffer<f32>,
    pub(super) normed: Buffer<f32>,
    pub(super) q: Buffer<f32>,
    pub(super) q_normed: Buffer<f32>,
    pub(super) q_roped: Buffer<f32>,
    pub(super) k: Buffer<f32>,
    pub(super) k_normed: Buffer<f32>,
    pub(super) k_roped: Buffer<f32>,
    pub(super) v: Buffer<f32>,
    pub(super) attn_out: Buffer<f32>,
    pub(super) proj: Buffer<f32>,
    pub(super) gate: Buffer<f32>,
    pub(super) up: Buffer<f32>,
    pub(super) act: Buffer<f32>,
    pub(super) logits: Buffer<f32>,
    pub(super) state: Buffer<f32>,
    pub(super) joint_in: Buffer<f32>,
    pub(super) projected: Buffer<f32>,
    pub(super) markov: Buffer<f32>,
    pub(super) bias: Buffer<f32>,
    /// The committed token, then the token drafted at each slot.
    pub(super) picks: Buffer<i32>,
    /// Device scalars: the block's position, then each layer's write row
    /// and deepest key.
    pub(super) positions: Buffer<i32>,
    pub(super) host_positions: Vec<i32>,
    pub(super) host_picks: Vec<i32>,
}

impl DSpark {
    /// Upload the drafter in `file` for `model`. `max_rows` bounds one
    /// [`Self::inject`]; `full_keep` bounds the positions a full-attention
    /// layer's cache keeps (see the module docs), `None` for all of them.
    pub fn load(
        ctx: &Arc<Context>,
        stream: &Arc<Stream>,
        file: &GgufFile,
        model: &InklingModel,
        max_rows: usize,
        full_keep: Option<usize>,
    ) -> Res<Self> {
        let config =
            DSparkConfig::from_gguf(file, &model.config).map_err(|e| bad(e.to_string()))?;
        if model.feature_taps != config.target_layers {
            return Err(bad(
                "the target was not set up to keep the hidden states this drafter reads",
            ));
        }
        let n = config.hidden_size as usize;
        let (heads, kv_heads, dim) = (
            config.num_q_heads as usize,
            config.num_kv_heads as usize,
            config.head_dim as usize,
        );
        let (qd, kv, ffn) = (
            config.q_dim() as usize,
            config.kv_dim() as usize,
            config.ffn_size as usize,
        );
        let block = config.block_size as usize;
        let rank = config.markov_rank as usize;
        let vocab = config.vocab_size as usize;
        let taps = config.target_layers.len();
        let max_rows = max_rows.max(1);

        let mut l = Loader {
            stream,
            file,
            mma: Q8Repack::new(ctx)?,
            bytes: 0,
            repack: Vec::new(),
            iq2s_grid: None,
        };
        let mut layers = Vec::with_capacity(config.num_layers as usize);
        let mut mixes = Vec::with_capacity((config.num_layers as usize + 1) * taps);
        for i in 0..config.num_layers {
            let name = |what: &str| format!("blk.{i}.{what}.weight");
            mixes.extend(l.host_floats(&name("ctx_mix"), taps)?);
            layers.push(Layer {
                attn_norm: l.floats(&name("attn_norm"), n)?,
                wq: l.matrix(&name("attn_q"), qd, n)?,
                wk: l.matrix(&name("attn_k"), kv, n)?,
                wv: l.matrix(&name("attn_v"), kv, n)?,
                wo: l.matrix(&name("attn_output"), n, qd)?,
                wk_ctx: l.matrix(&name("attn_k_ctx"), kv, n)?,
                wv_ctx: l.matrix(&name("attn_v_ctx"), kv, n)?,
                q_norm: l.floats(&name("attn_q_norm"), dim)?,
                k_norm: l.floats(&name("attn_k_norm"), dim)?,
                k_ctx_norm: l.floats(&name("attn_k_ctx_norm"), dim)?,
                ctx_norm: l.floats(&name("ctx_norm"), n)?,
                ffn_norm: l.floats(&name("ffn_norm"), n)?,
                gate: l.matrix(&name("ffn_gate"), ffn, n)?,
                up: l.matrix(&name("ffn_up"), ffn, n)?,
                down: l.matrix(&name("ffn_down"), n, ffn)?,
            });
        }
        mixes.extend(l.host_floats("markov_ctx_mix.weight", taps)?);
        let w1 = {
            let (ty, bytes, elements) = l.info("markov_w1.weight")?;
            if ty != GgmlType::Bf16 || elements != vocab * rank {
                return Err(bad("markov_w1.weight: expected bf16 [vocab][rank]"));
            }
            let words: Vec<u16> = bytes.as_chunks::<2>().0[..elements]
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            // Read a row a drafted token, so where the backend can serve it
            // from host memory it stays there: 98 MiB off a card at
            // Inkling-2-Mini's vocabulary and rank. Counted as
            // loaded either way.
            l.bytes += elements * 2;
            Device::upload_host_resident(stream, &words)?
        };
        let mask_rows = {
            let (_, _, elements) = l.info("mask_embd.weight")?;
            if elements < (block - 1) * n || !elements.is_multiple_of(n) {
                return Err(bad("mask_embd.weight: fewer rows than the block masks"));
            }
            elements / n
        };
        let f = |len: usize| Device::alloc_zeros::<f32>(stream, len);
        let widest = n.max(qd).max(ffn);
        let half_len = (max_rows * n).max(block * widest).max(2 * rank + 2 * n);
        let attn =
            AttentionKernels::new(ctx, heads, kv_heads, dim).map_err(|e| bad(e.to_string()))?;
        Ok(Self {
            kernels: DSparkKernels::new(ctx)?,
            attn,
            dec: AttnDecodeScratch::new(stream, heads, dim).map_err(|e| bad(e.to_string()))?,
            tok_norm: l.floats("token_embd_norm.weight", n)?,
            output_norm: l.floats("output_norm.weight", n)?,
            mask_embd: l.floats("mask_embd.weight", mask_rows * n)?,
            mixes: {
                l.bytes += mixes.len() * 4;
                Device::upload(stream, &mixes)?
            },
            markov_ctx_norm: l.floats("markov_ctx_norm.weight", n)?,
            w1,
            w2: l.matrix("markov_w2.weight", vocab, rank)?,
            w2_bias: match l.optional_floats("markov_w2.bias", vocab)? {
                Some(bias) => bias,
                None => f(vocab)?,
            },
            joint: l.matrix("joint_proj.weight", 3 * rank, 2 * rank + 2 * n)?,
            joint_bias: l.floats("joint_proj.bias", 3 * rank)?,
            layers,
            bytes: l.bytes,
            full_keep,
            max_rows,
            mixed: f(max_rows * n)?,
            ctx_normed: f(max_rows * n)?,
            ctx_k: f(max_rows * kv)?,
            ctx_k_normed: f(max_rows * kv)?,
            ctx_k_roped: f(max_rows * kv)?,
            ctx_v: f(max_rows * kv)?,
            half: Device::alloc_zeros::<u16>(stream, half_len)?,
            d_id: Device::alloc_zeros::<i32>(stream, 1)?,
            anchor: f(n)?,
            host_embd: Vec::with_capacity(n),
            x: f(block * n)?,
            normed: f(block * n)?,
            q: f(block * qd)?,
            q_normed: f(block * qd)?,
            q_roped: f(block * qd)?,
            k: f(block * kv)?,
            k_normed: f(block * kv)?,
            k_roped: f(block * kv)?,
            v: f(block * kv)?,
            attn_out: f(block * qd)?,
            proj: f(block * n)?,
            gate: f(block * ffn)?,
            up: f(block * ffn)?,
            act: f(block * ffn)?,
            logits: f((block - 1) * vocab)?,
            state: f(rank)?,
            joint_in: f(2 * rank + 2 * n)?,
            projected: f(3 * rank)?,
            markov: f(rank)?,
            bias: f(vocab)?,
            picks: Device::alloc_zeros::<i32>(stream, block)?,
            positions: Device::alloc_zeros::<i32>(stream, 1 + 2 * config.num_layers as usize)?,
            host_positions: vec![0; 1 + 2 * config.num_layers as usize],
            host_picks: vec![0; block],
            config,
        })
    }

    /// The drafter's shape.
    pub fn config(&self) -> &DSparkConfig {
        &self.config
    }

    /// Device bytes of weights.
    pub fn weight_bytes(&self) -> usize {
        self.bytes
    }
}
