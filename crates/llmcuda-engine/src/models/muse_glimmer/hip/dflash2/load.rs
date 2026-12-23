//! The drafter's weights and scratch.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_hip::kernels::attention::{AttentionKernels, AttnDecodeScratch};
use llmcuda_hip::kernels::dflash2::Dflash2Kernels;
use llmcuda_hip::kernels::gq::{Format, GqKernels, Q8_1_BLOCK, Q8_1_BYTES, top_k_scratch};
use llmcuda_hip::kernels::layer_ops::LayerOpsKernels;
use llmcuda_hip::{Hip, HipBuffer, HipDevice, HipStream};
use llmcuda_kernels::quant;
use llmcuda_model::Dflash2Config;
use smallvec::SmallVec;

use super::super::{Mat, MuseModel, Res, err, stacked};
use super::context::MAX_RUNS;

pub(super) struct Layer {
    pub(super) attn_norm: HipBuffer<f32>,
    pub(super) ffn_norm: HipBuffer<f32>,
    pub(super) q_norm: HipBuffer<f32>,
    pub(super) k_norm: HipBuffer<f32>,
    /// `[side][tap][hidden]`.
    pub(super) attn_conv_base: HipBuffer<f32>,
    pub(super) ffn_conv_base: HipBuffer<f32>,
    /// `[conv_dim][hidden]` each.
    pub(super) attn_conv_proj: Mat,
    pub(super) ffn_conv_proj: Mat,
    pub(super) wq: Mat,
    pub(super) wk: Mat,
    pub(super) wv: Mat,
    pub(super) wo: Mat,
    /// The gate and the up projection, one matrix where they are of one
    /// format. With each, where its rows sit in a row of `gate_up`.
    pub(super) gate_up: SmallVec<[(Mat, usize); 4]>,
    pub(super) down: Mat,
}

/// The drafter on one device: weights, kernels and step scratch, shared by
/// every sequence.
pub struct MuseDflash2 {
    pub(super) config: Dflash2Config,
    /// The drafter's file: the selector's two tables are read from its
    /// mapping, a row a candidate.
    pub(super) file: Arc<GgufFile>,
    pub(super) gq: GqKernels,
    pub(super) ops: LayerOpsKernels,
    pub(super) attn: AttentionKernels,
    pub(super) dec: AttnDecodeScratch,
    pub(super) glue: Dflash2Kernels,
    pub(super) layers: Vec<Layer>,
    /// `fc` cut a tap, `[hidden][hidden]` each, in the order the trunk runs
    /// the tapped layers, with the trunk layer after which each is taken:
    /// the one before the tapped layer, whose output is its input.
    pub(super) fc: Vec<(usize, Mat)>,
    pub(super) enc_norm: HipBuffer<f32>,
    pub(super) output_norm: HipBuffer<f32>,
    /// `[rank][hidden]`.
    pub(super) selector_hidden: Mat,
    bytes: usize,
    /// Rows one tap or injection takes at most.
    pub(super) max_rows: usize,

    /// A product input's copy, q8_1 or binary16.
    pub(super) copy: HipBuffer<u8>,
    // The context side, `max_rows` wide.
    pub(super) features: HipBuffer<f32>,
    pub(super) ctx_normed: HipBuffer<f32>,
    pub(super) ctx_k: HipBuffer<f32>,
    pub(super) ctx_k_normed: HipBuffer<f32>,
    pub(super) ctx_k_roped: HipBuffer<f32>,
    pub(super) ctx_v: HipBuffer<f32>,

    // A block.
    pub(super) host_embd: Vec<f32>,
    pub(super) x: HipBuffer<f32>,
    pub(super) normed: HipBuffer<f32>,
    pub(super) conv_in: HipBuffer<f32>,
    pub(super) conv_out: HipBuffer<f32>,
    pub(super) dynamic: HipBuffer<f32>,
    pub(super) q: HipBuffer<f32>,
    pub(super) q_normed: HipBuffer<f32>,
    pub(super) q_roped: HipBuffer<f32>,
    pub(super) k: HipBuffer<f32>,
    pub(super) k_normed: HipBuffer<f32>,
    pub(super) k_roped: HipBuffer<f32>,
    pub(super) v: HipBuffer<f32>,
    pub(super) attn_out: HipBuffer<f32>,
    pub(super) proj: HipBuffer<f32>,
    pub(super) gate_up: HipBuffer<f32>,
    pub(super) logits: HipBuffer<f32>,
    pub(super) selector_gate: HipBuffer<f32>,
    pub(super) top_ids: HipBuffer<i32>,
    pub(super) top_values: HipBuffer<f32>,
    pub(super) top_scratch: HipBuffer<f32>,
    /// Device scalars: each block's position and write row, then each
    /// row's deepest key from where its window starts.
    pub(super) positions: HipBuffer<i32>,
    pub(super) host_positions: Vec<i32>,
    pub(super) host_ids: Vec<i32>,
    pub(super) host_values: Vec<f32>,
    pub(super) host_gate: Vec<f32>,
    pub(super) host_candidates: Vec<u32>,
    pub(super) picked: Vec<u32>,
}

/// A token's row of a selector table, bf16 `[vocab][rank]`, into `into`.
pub(super) fn selector_row(table: &[u8], token: u32, into: &mut [f32]) {
    let rank = into.len();
    let bytes = &table[token as usize * rank * 2..][..rank * 2];
    for (v, b) in into.iter_mut().zip(bytes.as_chunks::<2>().0) {
        *v = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
    }
}

/// A weight of `file` by name, in its own layout: `rows` rows of `cols`.
fn mat(
    stream: &Arc<HipStream>,
    file: &GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
    bytes: &mut usize,
    formats: &mut Vec<Format>,
) -> Res<Mat> {
    let info = file
        .tensor(name)
        .ok_or_else(|| err(format!("the drafter has no {name}")))?;
    let raw = file
        .tensor_bytes(name)
        .ok_or_else(|| err(format!("the drafter's {name} has no data")))?;
    let (ty, dims) = (info.ggml_type, &info.dims);
    if dims.len() != 2 || dims[0] as usize != cols || dims[1] as usize != rows {
        return Err(err(format!(
            "the drafter's {name} is {dims:?}, not [{cols}, {rows}]"
        )));
    }
    let m = upload(stream, raw, ty, rows, cols, formats)?;
    *bytes += raw.len();
    Ok(m)
}

/// `raw`, `rows` rows of `cols` in format `ty`, onto the device; its format
/// noted in `formats` when it is one the products compile for.
fn upload(
    stream: &Arc<HipStream>,
    raw: &[u8],
    ty: GgmlType,
    rows: usize,
    cols: usize,
    formats: &mut Vec<Format>,
) -> Res<Mat> {
    if !Format(ty as u32).is_supported() {
        return Err(err(format!(
            "the drafter holds {}, which the HIP products do not read",
            ty.name()
        )));
    }
    let m = Mat {
        bytes: Hip::upload(stream, raw).map_err(err)?,
        ty,
        rows,
        cols,
    };
    if !m.is_float() && !formats.contains(&Format(ty as u32)) {
        formats.push(Format(ty as u32));
    }
    Ok(m)
}

/// A float vector of `file` by name, `elements` long.
fn floats(
    stream: &Arc<HipStream>,
    file: &GgufFile,
    name: &str,
    elements: usize,
    bytes: &mut usize,
) -> Res<HipBuffer<f32>> {
    let info = file
        .tensor(name)
        .ok_or_else(|| err(format!("the drafter has no {name}")))?;
    let raw = file
        .tensor_bytes(name)
        .ok_or_else(|| err(format!("the drafter's {name} has no data")))?;
    let values = quant::dequantize_tensor(info.ggml_type, raw).map_err(err)?;
    if values.len() != elements {
        return Err(err(format!(
            "the drafter's {name} holds {} values, not {elements}",
            values.len()
        )));
    }
    *bytes += values.len() * 4;
    Hip::upload(stream, &values).map_err(err)
}

impl MuseDflash2 {
    /// Upload the drafter in `file` for `model`. `target` is the trunk's
    /// file, which `model` already reads its embedding from. `max_rows`
    /// bounds one [`Self::tap`] and [`Self::inject_many`]: the widest pass.
    pub fn load(
        ctx: &Arc<HipDevice>,
        stream: &Arc<HipStream>,
        file: &Arc<GgufFile>,
        _target: &Arc<GgufFile>,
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
        if !(2..=MAX_RUNS).contains(&block) {
            return Err(err(format!(
                "a block of {block}; this path lays out at most {MAX_RUNS} rows"
            )));
        }

        let mut bytes = 0usize;
        let mut formats = Vec::new();
        let mut layers = Vec::with_capacity(config.num_layers as usize);
        for i in 0..config.num_layers {
            let name = |what: &str| format!("blk.{i}.{what}.weight");
            let mut m = |what: &str, rows: usize, cols: usize| {
                mat(
                    stream,
                    file,
                    &name(what),
                    rows,
                    cols,
                    &mut bytes,
                    &mut formats,
                )
            };
            let (wq, wk, wv, wo) = (
                m("attn_q", qd, n)?,
                m("attn_k", kv, n)?,
                m("attn_v", kv, n)?,
                m("attn_output", n, qd)?,
            );
            let down = m("ffn_down", n, ffn)?;
            let (attn_conv_proj, ffn_conv_proj) =
                (m("attn_conv_proj", conv, n)?, m("ffn_conv_proj", conv, n)?);
            let gate_up = stacked(
                stream,
                file,
                &[(name("ffn_gate"), ffn), (name("ffn_up"), ffn)],
                n,
            )?;
            for (w, _) in &gate_up {
                bytes += w.len();
                let format = Format(w.ty as u32);
                if !w.is_float() && !formats.contains(&format) {
                    formats.push(format);
                }
            }
            let mut f =
                |name: &str, elements: usize| floats(stream, file, name, elements, &mut bytes);
            layers.push(Layer {
                attn_norm: f(&name("attn_norm"), n)?,
                ffn_norm: f(&name("ffn_norm"), n)?,
                q_norm: f(&name("attn_q_norm"), dim)?,
                k_norm: f(&name("attn_k_norm"), dim)?,
                attn_conv_base: f(&format!("blk.{i}.attn_conv_base"), 4 * n)?,
                ffn_conv_base: f(&format!("blk.{i}.ffn_conv_base"), 4 * n)?,
                attn_conv_proj,
                ffn_conv_proj,
                wq,
                wk,
                wv,
                wo,
                gate_up,
                down,
            });
        }
        let selector_hidden = mat(
            stream,
            file,
            "selector_hidden.weight",
            rank,
            n,
            &mut bytes,
            &mut formats,
        )?;

        // The shared projection, cut into its taps' columns: a row of it is
        // every tap's `n` values side by side, in whole blocks.
        let fc = {
            let taps = config.target_layers.len();
            let name = "fc.weight";
            let info = file
                .tensor(name)
                .ok_or_else(|| err("the drafter has no fc.weight"))?;
            let raw = file
                .tensor_bytes(name)
                .ok_or_else(|| err("the drafter's fc.weight has no data"))?;
            let ty = info.ggml_type;
            let (per_block, block_bytes) = (ty.block_size() as usize, ty.type_size() as usize);
            if info.dims.len() != 2
                || info.dims[0] as usize != taps * n
                || info.dims[1] as usize != n
                || !n.is_multiple_of(per_block)
            {
                return Err(err(format!(
                    "the drafter's fc.weight is {:?} {}, not [{}, {n}] in whole blocks",
                    info.dims,
                    ty.name(),
                    taps * n
                )));
            }
            let tap_bytes = n / per_block * block_bytes;
            let row_bytes = taps * tap_bytes;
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
                cut.push((tapped - 1, upload(stream, &slice, ty, n, n, &mut formats)?));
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

        let host_embd = Vec::with_capacity(block * n);

        let f = |len: usize| Hip::alloc_zeros::<f32>(stream, len.max(1)).map_err(err);
        // The widest thing a product reads, in q8_1 or in binary16.
        let widest = (max_rows * n).max(block * ffn).max(block * qd);
        let copy = (widest.div_ceil(Q8_1_BLOCK) * Q8_1_BYTES).max(2 * widest);
        let positions = 2 * MAX_RUNS + block;
        Ok(Self {
            file: Arc::clone(file),
            gq: GqKernels::new(ctx, &formats, &[]).map_err(err)?,
            ops: LayerOpsKernels::new(ctx).map_err(err)?,
            attn: AttentionKernels::new(ctx, heads, kv_heads, dim).map_err(err)?,
            dec: AttnDecodeScratch::new(stream, heads, dim).map_err(err)?,
            glue: Dflash2Kernels::new(ctx).map_err(err)?,
            layers,
            fc,
            enc_norm: floats(stream, file, "enc.output_norm.weight", n, &mut bytes)?,
            output_norm: floats(stream, file, "output_norm.weight", n, &mut bytes)?,
            selector_hidden,
            bytes,
            max_rows,
            copy: Hip::alloc_zeros::<u8>(stream, copy).map_err(err)?,
            features: f(max_rows * n)?,
            ctx_normed: f(max_rows * n)?,
            ctx_k: f(max_rows * kv)?,
            ctx_k_normed: f(max_rows * kv)?,
            ctx_k_roped: f(max_rows * kv)?,
            ctx_v: f(max_rows * kv)?,
            host_embd,
            x: f(block * n)?,
            normed: f(block * n)?,
            conv_in: f(block * n)?,
            conv_out: f(block * n)?,
            dynamic: f(block * conv)?,
            q: f(block * qd)?,
            q_normed: f(block * qd)?,
            q_roped: f(block * qd)?,
            k: f(block * kv)?,
            k_normed: f(block * kv)?,
            k_roped: f(block * kv)?,
            v: f(block * kv)?,
            attn_out: f(block * qd)?,
            proj: f(block * n)?,
            gate_up: f(block * 2 * ffn)?,
            logits: f((block - 1) * vocab)?,
            selector_gate: f((block - 1) * rank)?,
            top_ids: Hip::alloc_zeros::<i32>(stream, (block - 1) * top_k).map_err(err)?,
            top_values: f((block - 1) * top_k)?,
            top_scratch: f(top_k_scratch(block - 1, vocab, top_k))?,
            positions: Hip::alloc_zeros::<i32>(stream, positions).map_err(err)?,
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
