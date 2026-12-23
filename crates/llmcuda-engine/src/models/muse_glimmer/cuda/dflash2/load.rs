//! The drafter's weights and scratch.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::attention::{AttentionKernels, AttnDecodeScratch};
use llmcuda_cuda::kernels::dflash2::Dflash2Kernels;
use llmcuda_cuda::kernels::hgemm::{HalfWeight, bf16_half_exponent};
use llmcuda_cuda::kernels::layer_ops::LayerOpsKernels;
use llmcuda_cuda::kernels::muse::{Act22, MMA_MAX_ROWS, top_k_scratch};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::quant::{BLOCK_Q4_K_BYTES, BlockQ4K, dequantize_q4_k};
use llmcuda_model::Dflash2Config;

use super::super::{MuseModel, Res, err, f32_tensor, q4k_stack};
use super::context::MAX_RUNS;

/// A bf16 matrix as the file stores it, and the power of two the GEMM
/// stages it at ([`bf16_half_exponent`]).
pub(super) struct Bf16 {
    pub(super) bytes: CudaSlice<u8>,
    exponent: i32,
}

impl Bf16 {
    fn load(
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Res<Self> {
        let info = file
            .tensor(name)
            .ok_or_else(|| err(format!("the drafter has no {name}")))?;
        let bytes = file
            .tensor_bytes(name)
            .ok_or_else(|| err(format!("the drafter's {name} has no data")))?;
        if info.ggml_type != GgmlType::Bf16 || bytes.len() != rows * cols * 2 {
            return Err(err(format!(
                "the drafter's {name} is {:?} {:?}, not bf16 [{cols}, {rows}]",
                info.ggml_type, info.dims
            )));
        }
        Ok(Self {
            exponent: bf16_half_exponent(bytes),
            bytes: Cuda::upload(stream, bytes).map_err(err)?,
        })
    }

    pub(super) fn weight(&self) -> HalfWeight<'_> {
        HalfWeight::Bf16 {
            bytes: &self.bytes,
            exponent: self.exponent,
        }
    }
}

pub(super) struct Layer {
    pub(super) attn_norm: CudaSlice<f32>,
    pub(super) ffn_norm: CudaSlice<f32>,
    pub(super) q_norm: CudaSlice<f32>,
    pub(super) k_norm: CudaSlice<f32>,
    /// `[side][tap][hidden]`.
    pub(super) attn_conv_base: CudaSlice<f32>,
    pub(super) ffn_conv_base: CudaSlice<f32>,
    pub(super) attn_conv_proj: Bf16,
    pub(super) ffn_conv_proj: Bf16,
    /// Q4_K, the file's layout.
    pub(super) wq: CudaSlice<u8>,
    pub(super) wk: CudaSlice<u8>,
    pub(super) wv: CudaSlice<u8>,
    pub(super) wo: CudaSlice<u8>,
    /// `ffn_gate` then `ffn_up`, stacked: the trunk's `swiglu` layout.
    pub(super) gate_up: CudaSlice<u8>,
    pub(super) down: CudaSlice<u8>,
}

/// The drafter on one device: weights, kernels and step scratch, shared by
/// every sequence.
pub struct MuseDflash2 {
    pub(super) config: Dflash2Config,
    /// The drafter's file: the selector's two tables are read from its
    /// mapping, a row a candidate.
    pub(super) file: Arc<GgufFile>,
    /// The trunk's file: the committed token's embedding is read from its
    /// mapping.
    pub(super) target: Arc<GgufFile>,
    pub(super) attn: AttentionKernels,
    pub(super) dec: AttnDecodeScratch,
    pub(super) ops: LayerOpsKernels,
    pub(super) glue: Dflash2Kernels,
    pub(super) layers: Vec<Layer>,
    /// `fc` cut a tap, Q4_K `[hidden][hidden]` each, in the order the trunk
    /// runs the tapped layers, with the trunk layer after which each is
    /// taken: the one before the tapped layer, whose output is its input.
    pub(super) fc: Vec<(usize, CudaSlice<u8>)>,
    pub(super) enc_norm: CudaSlice<f32>,
    pub(super) output_norm: CudaSlice<f32>,
    /// `[rank][hidden]`.
    pub(super) selector_hidden: Bf16,
    /// The mask token's embedding, raw.
    pub(super) mask_embd: CudaSlice<f32>,
    pub(super) bytes: usize,
    /// Rows one tap or injection takes at most.
    pub(super) max_rows: usize,

    // The context side, `max_rows` wide.
    pub(super) h16: CudaSlice<u16>,
    pub(super) features: CudaSlice<f32>,
    pub(super) g16: CudaSlice<u16>,
    pub(super) ctx_k: CudaSlice<f32>,
    pub(super) ctx_k_normed: CudaSlice<f32>,
    pub(super) ctx_k_roped: CudaSlice<f32>,
    pub(super) ctx_v: CudaSlice<f32>,
    pub(super) hg_ws: CudaSlice<f32>,

    // A block.
    pub(super) host_embd: Vec<f32>,
    pub(super) x: CudaSlice<f32>,
    pub(super) normed: CudaSlice<f32>,
    pub(super) normed16: CudaSlice<u16>,
    pub(super) conv_in: CudaSlice<f32>,
    pub(super) conv_out: CudaSlice<f32>,
    pub(super) dynamic: CudaSlice<f32>,
    pub(super) act: Act22,
    pub(super) q: CudaSlice<f32>,
    pub(super) q_normed: CudaSlice<f32>,
    pub(super) q_roped: CudaSlice<f32>,
    pub(super) k: CudaSlice<f32>,
    pub(super) k_normed: CudaSlice<f32>,
    pub(super) k_roped: CudaSlice<f32>,
    pub(super) v: CudaSlice<f32>,
    pub(super) attn_out: CudaSlice<f32>,
    pub(super) proj: CudaSlice<f32>,
    pub(super) gu: CudaSlice<f32>,
    pub(super) logits: CudaSlice<f32>,
    pub(super) selector_gate: CudaSlice<f32>,
    pub(super) top_ids: CudaSlice<i32>,
    pub(super) top_values: CudaSlice<f32>,
    pub(super) top_scratch_values: CudaSlice<f32>,
    pub(super) top_scratch_ids: CudaSlice<i32>,
    /// Device scalars: the block's position, its write row, then each
    /// row's deepest key from where its window starts.
    pub(super) positions: CudaSlice<i32>,
    pub(super) host_positions: Vec<i32>,
    pub(super) host_ids: Vec<i32>,
    pub(super) host_values: Vec<f32>,
    pub(super) host_gate: Vec<f32>,
    pub(super) host_candidates: Vec<u32>,
    pub(super) picked: Vec<u32>,
}

/// A token's row of a raw Q4_K embedding table, `n` wide, into `out`.
pub(super) fn embedding_row(table: &[u8], n: usize, token: u32, out: &mut Vec<f32>) -> Res<()> {
    let row = n / 256 * BLOCK_Q4_K_BYTES;
    let bytes = table
        .get(token as usize * row..(token as usize + 1) * row)
        .ok_or_else(|| err("a token outside the embedding table"))?;
    out.clear();
    for block in bytes.as_chunks::<BLOCK_Q4_K_BYTES>().0 {
        let block = BlockQ4K::from_bytes(block).map_err(err)?;
        out.extend_from_slice(&dequantize_q4_k(&block));
    }
    Ok(())
}

/// A token's row of a selector table, bf16 `[vocab][rank]`, into `into`.
pub(super) fn selector_row(table: &[u8], token: u32, into: &mut [f32]) {
    let rank = into.len();
    let bytes = &table[token as usize * rank * 2..][..rank * 2];
    for (v, b) in into.iter_mut().zip(bytes.as_chunks::<2>().0) {
        *v = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
    }
}

impl MuseDflash2 {
    /// Upload the drafter in `file` for `model`, whose weights are
    /// `target`'s. `max_rows` bounds one [`Self::tap`] and
    /// [`Self::inject_many`]: the widest pass.
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Arc<GgufFile>,
        target: &Arc<GgufFile>,
        model: &MuseModel,
        max_rows: usize,
    ) -> Res<Self> {
        let config = Dflash2Config::from_gguf(file, model.config()).map_err(err)?;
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
        let (block, rank, top_k) = (
            config.block_size as usize,
            config.selector_rank as usize,
            config.selector_top_k as usize,
        );
        let conv = config.conv_dim() as usize;
        let vocab = config.vocab_size as usize;
        let max_rows = max_rows.max(1);
        if config.causal {
            return Err(err("this path runs the block that sees itself whole"));
        }
        if n != model.hidden || vocab != model.vocab {
            return Err(err(
                "the drafter's width and vocabulary must be the trunk's",
            ));
        }
        if !(2..=MMA_MAX_ROWS).contains(&block) {
            return Err(err(format!(
                "a block of {block}; the products here take at most {MMA_MAX_ROWS} rows"
            )));
        }
        if !n.is_multiple_of(256) || !qd.is_multiple_of(256) || !ffn.is_multiple_of(256) {
            return Err(err("the drafter's widths are not whole Q4_K superblocks"));
        }

        let mut bytes = 0usize;
        let mut layers = Vec::with_capacity(config.num_layers as usize);
        for i in 0..config.num_layers {
            let name = |what: &str| format!("blk.{i}.{what}.weight");
            let q4k = |parts: &[(&str, usize)], k: usize| q4k_stack(stream, file, parts, k);
            let layer = Layer {
                attn_norm: f32_tensor(stream, file, &name("attn_norm"), n)?,
                ffn_norm: f32_tensor(stream, file, &name("ffn_norm"), n)?,
                q_norm: f32_tensor(stream, file, &name("attn_q_norm"), dim)?,
                k_norm: f32_tensor(stream, file, &name("attn_k_norm"), dim)?,
                attn_conv_base: f32_tensor(
                    stream,
                    file,
                    &format!("blk.{i}.attn_conv_base"),
                    4 * n,
                )?,
                ffn_conv_base: f32_tensor(stream, file, &format!("blk.{i}.ffn_conv_base"), 4 * n)?,
                attn_conv_proj: Bf16::load(stream, file, &name("attn_conv_proj"), conv, n)?,
                ffn_conv_proj: Bf16::load(stream, file, &name("ffn_conv_proj"), conv, n)?,
                wq: q4k(&[(&name("attn_q"), qd)], n)?,
                wk: q4k(&[(&name("attn_k"), kv)], n)?,
                wv: q4k(&[(&name("attn_v"), kv)], n)?,
                wo: q4k(&[(&name("attn_output"), n)], qd)?,
                gate_up: q4k(&[(&name("ffn_gate"), ffn), (&name("ffn_up"), ffn)], n)?,
                down: q4k(&[(&name("ffn_down"), n)], ffn)?,
            };
            bytes += layer.wq.len()
                + layer.wk.len()
                + layer.wv.len()
                + layer.wo.len()
                + layer.gate_up.len()
                + layer.down.len()
                + layer.attn_conv_proj.bytes.len()
                + layer.ffn_conv_proj.bytes.len()
                + (2 * n + 2 * dim + 8 * n) * 4;
            layers.push(layer);
        }
        let selector_hidden = Bf16::load(stream, file, "selector_hidden.weight", rank, n)?;
        bytes += selector_hidden.bytes.len();

        // The shared projection, cut into its taps' columns: a row of it is
        // every tap's `n` values side by side, in whole superblocks.
        let fc = {
            let taps = config.target_layers.len();
            let name = "fc.weight";
            let info = file
                .tensor(name)
                .ok_or_else(|| err("the drafter has no fc.weight"))?;
            let raw = file
                .tensor_bytes(name)
                .ok_or_else(|| err("the drafter's fc.weight has no data"))?;
            let tap_bytes = n / 256 * BLOCK_Q4_K_BYTES;
            let row_bytes = taps * tap_bytes;
            if info.ggml_type != GgmlType::Q4K || raw.len() != n * row_bytes {
                return Err(err(format!(
                    "the drafter's fc.weight is {:?} {:?}, not Q4_K [{}, {n}]",
                    info.ggml_type,
                    info.dims,
                    taps * n
                )));
            }
            let mut order: Vec<usize> = (0..taps).collect();
            order.sort_by_key(|&k| config.target_layers[k]);
            let mut cut = Vec::with_capacity(taps);
            let mut slice = Vec::with_capacity(n * tap_bytes);
            for &k in &order {
                let tapped = config.target_layers[k] as usize;
                if tapped == 0 {
                    return Err(err("a tap of the first layer's input, the embedding"));
                }
                slice.clear();
                for row in 0..n {
                    slice.extend_from_slice(&raw[row * row_bytes + k * tap_bytes..][..tap_bytes]);
                }
                cut.push((tapped - 1, Cuda::upload(stream, &slice).map_err(err)?));
            }
            bytes += raw.len();
            cut
        };

        // The selector's tables stay in the file's mapping: a step reads a
        // few dozen of their rows.
        for name in ["selector_predecessor.weight", "selector_successor.weight"] {
            let info = file
                .tensor(name)
                .ok_or_else(|| err(format!("the drafter has no {name}")))?;
            if info.ggml_type != GgmlType::Bf16 || info.dims != [rank as u64, vocab as u64] {
                return Err(err(format!(
                    "the drafter's {name} is {:?} {:?}, not bf16 [{rank}, {vocab}]",
                    info.ggml_type, info.dims
                )));
            }
            if let Some(table) = file.tensor_bytes(name) {
                file.prefetch([table]);
            }
        }

        // The mask token's embedding, from the trunk's table, raw.
        let embd = target
            .tensor_bytes("token_embd.weight")
            .ok_or_else(|| err("the trunk's token embedding is missing"))?;
        let mut host_embd = Vec::with_capacity(n);
        embedding_row(embd, n, config.mask_token, &mut host_embd)?;
        let mask_embd = Cuda::upload(stream, &host_embd).map_err(err)?;

        let f = |len: usize| Cuda::alloc_zeros::<f32>(stream, len.max(1)).map_err(err);
        let h = |len: usize| Cuda::alloc_zeros::<u16>(stream, len.max(1)).map_err(err);
        let hg = &model.hgemm;
        let wide = max_rows.max(block);
        let ws = [(n, n), (kv, n), (conv, n), (rank, n)]
            .into_iter()
            .map(|(rows, k)| hg.workspace_elems(wide, rows, k))
            .max()
            .unwrap_or(0);
        let positions = 2 * MAX_RUNS + block;
        Ok(Self {
            file: Arc::clone(file),
            target: Arc::clone(target),
            attn: AttentionKernels::new(ctx, heads, kv_heads, dim).map_err(err)?,
            dec: AttnDecodeScratch::new(stream, heads, dim).map_err(err)?,
            ops: LayerOpsKernels::new(ctx).map_err(err)?,
            glue: Dflash2Kernels::new(ctx).map_err(err)?,
            layers,
            fc,
            enc_norm: f32_tensor(stream, file, "enc.output_norm.weight", n)?,
            output_norm: f32_tensor(stream, file, "output_norm.weight", n)?,
            selector_hidden,
            mask_embd,
            bytes,
            max_rows,
            h16: h(max_rows * n)?,
            features: f(max_rows * n)?,
            g16: h(max_rows * n)?,
            ctx_k: f(max_rows * kv)?,
            ctx_k_normed: f(max_rows * kv)?,
            ctx_k_roped: f(max_rows * kv)?,
            ctx_v: f(max_rows * kv)?,
            hg_ws: f(ws)?,
            host_embd,
            x: f(block * n)?,
            normed: f(block * n)?,
            normed16: h(block * n)?,
            conv_in: f(block * n)?,
            conv_out: f(block * n)?,
            dynamic: f(block * conv)?,
            act: Act22::new(stream, block * n.max(qd).max(ffn)).map_err(err)?,
            q: f(block * qd)?,
            q_normed: f(block * qd)?,
            q_roped: f(block * qd)?,
            k: f(block * kv)?,
            k_normed: f(block * kv)?,
            k_roped: f(block * kv)?,
            v: f(block * kv)?,
            attn_out: f(block * qd)?,
            proj: f(block * n)?,
            gu: f(block * 2 * ffn)?,
            logits: f((block - 1) * vocab)?,
            selector_gate: f((block - 1) * rank)?,
            top_ids: Cuda::alloc_zeros::<i32>(stream, (block - 1) * top_k).map_err(err)?,
            top_values: f((block - 1) * top_k)?,
            top_scratch_values: f(top_k_scratch(block - 1, vocab, top_k))?,
            top_scratch_ids: Cuda::alloc_zeros::<i32>(
                stream,
                top_k_scratch(block - 1, vocab, top_k),
            )
            .map_err(err)?,
            positions: Cuda::alloc_zeros::<i32>(stream, positions).map_err(err)?,
            host_positions: vec![0; positions],
            host_ids: vec![0; (block - 1) * top_k],
            host_values: vec![0.0; (block - 1) * top_k],
            host_gate: vec![0.0; (block - 1) * rank],
            host_candidates: Vec::with_capacity((block - 1) * top_k),
            picked: Vec::with_capacity(block),
            config,
        })
    }

    /// The drafter's shape.
    pub fn config(&self) -> &Dflash2Config {
        &self.config
    }

    /// Most tokens one block drafts.
    pub fn max_drafts(&self) -> usize {
        self.config.max_draft_tokens() as usize
    }

    /// Positions before a draft's that its block reads: a prompt's earlier
    /// positions need not be tapped.
    pub fn window(&self) -> usize {
        self.config.sliding_window as usize
    }

    /// Device bytes of weights. The selector's tables are not among them:
    /// they are read from the file's mapping.
    pub fn weight_bytes(&self) -> usize {
        self.bytes
    }
}
