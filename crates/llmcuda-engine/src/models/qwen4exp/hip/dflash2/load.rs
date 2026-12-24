//! The drafter's weights and scratch.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_hip::kernels::attention::{AttentionKernels, AttnDecodeScratch};
use llmcuda_hip::kernels::dflash2::Dflash2Kernels;
use llmcuda_hip::kernels::gq::{Activations, Format, GqKernels, Q8_1_BLOCK, Q8_1_BYTES, Span};
use llmcuda_hip::kernels::layer_ops::LayerOpsKernels;
use llmcuda_hip::{Hip, HipBuffer, HipDevice, HipStream};
use llmcuda_kernels::quant;
use llmcuda_model::Dflash2Config;
use llmcuda_model::weights::Role;

use super::super::{
    Copied, Input, MMA_MIN_COLUMNS, MMA_MIN_ROWS, Mat, Qwen4Error, Qwen4Model, Run, err,
};

/// What the trunk's forward holds of a drafter: which layers it taps, and
/// the projection each tap's rows take into a position's feature row.
pub(crate) struct Taps {
    /// Tapped layers, in the order the trunk runs them.
    pub(super) layers: Vec<usize>,
    /// `[hidden][hidden]` a tap, in `layers`' order: that tap's columns of
    /// the drafter's `fc`.
    fc: Vec<Mat>,
    pub(super) gq: Arc<GqKernels>,
    /// Whether the passes run now keep features.
    wanted: std::cell::Cell<bool>,
}

impl Qwen4Model {
    /// Whether a drafter reads this model's hidden states.
    pub(crate) fn has_taps(&self) -> bool {
        self.taps.is_some()
    }

    /// Whether the passes run now keep features of layer `l`.
    pub(crate) fn taps_layer(&self, l: usize) -> bool {
        self.taps
            .as_ref()
            .is_some_and(|t| t.wanted.get() && t.layers.contains(&l))
    }

    /// Keep, or stop keeping, a feature row a position of the passes run
    /// from here on: what [`Dflash2::inject`] reads. Without a drafter
    /// there is nothing to keep.
    pub fn want_features(&self, on: bool) {
        if let Some(taps) = &self.taps {
            taps.wanted.set(on);
        }
    }
}

/// `dst[c] (+)= w x[c]` for `ncols` columns of `input`, by the product the
/// shape calls for, as `Run::product` picks them: `gq` is the set compiled
/// for `w`'s format.
pub(super) fn product(
    gq: &GqKernels,
    stream: &Arc<HipStream>,
    w: &Mat,
    input: &Input<'_>,
    ncols: usize,
    dst: Span<'_>,
    add: bool,
) -> Result<(), Qwen4Error> {
    let m = w.matrix(stream);
    if w.is_float() {
        return gq
            .matmul_float(stream, &m, input.x, input.ldx, ncols, dst, w.rows, add)
            .map_err(err);
    }
    if ncols >= MMA_MIN_COLUMNS && w.rows >= MMA_MIN_ROWS && gq.has_mma(&m) {
        if input.copied.get() != Copied::Half {
            gq.to_half(stream, input.x, input.ldx, input.cols, ncols, input.copy)
                .map_err(err)?;
            input.copied.set(Copied::Half);
        }
        let x = Activations::Half(input.copy);
        return gq
            .matmul_mma(stream, &m, x, ncols, dst, w.rows, add)
            .map_err(err);
    }
    if input.copied.get() != Copied::Q8 {
        gq.quantize(stream, input.x, input.ldx, input.cols, ncols, input.copy)
            .map_err(err)?;
        input.copied.set(Copied::Q8);
    }
    gq.matmul_q8(stream, &m, input.copy, ncols, dst, w.rows, add)
        .map_err(err)
}

impl Run<'_> {
    /// After layer `l`'s first mixer: if a drafter taps the layer and this
    /// pass keeps features, the mixed rows through the tap's projection
    /// into the pass's feature rows — written by the first tapped layer,
    /// added to by the rest.
    pub(crate) fn tap(&mut self, l: usize) -> Result<(), Qwen4Error> {
        let Some(taps) = self.m.taps.as_ref().filter(|t| t.wanted.get()) else {
            return Ok(());
        };
        let Some(k) = taps.layers.iter().position(|&layer| layer == l) else {
            return Ok(());
        };
        let (t, n) = (self.t, self.m.streams.hidden);
        let features = self.a(&self.s.features).skip::<f32>(self.pass * t * n);
        let input = Input::new(self.a(&self.s.mixed), n, n, self.a(&self.s.qa));
        product(
            &taps.gq,
            self.stream,
            &taps.fc[k],
            &input,
            t,
            features,
            k > 0,
        )?;
        self.mark("taps")
    }
}

pub(super) struct Layer {
    pub(super) attn_norm: HipBuffer<f32>,
    pub(super) wq: Mat,
    pub(super) wk: Mat,
    pub(super) wv: Mat,
    pub(super) wo: Mat,
    pub(super) q_norm: HipBuffer<f32>,
    pub(super) k_norm: HipBuffer<f32>,
    pub(super) ffn_norm: HipBuffer<f32>,
    pub(super) gate: Mat,
    pub(super) up: Mat,
    pub(super) down: Mat,
    /// `[2 sides][2 taps][hidden]` each.
    pub(super) attn_conv_base: HipBuffer<f32>,
    pub(super) ffn_conv_base: HipBuffer<f32>,
    /// `[conv_dim][hidden]` each.
    pub(super) attn_conv_proj: Mat,
    pub(super) ffn_conv_proj: Mat,
}

/// The drafter on one device: weights, kernels and step scratch, shared by
/// every sequence.
pub struct Dflash2 {
    pub(super) config: Dflash2Config,
    /// The drafter's file: the selector's two tables are read from its
    /// mapping, a row a candidate.
    pub(super) file: Arc<GgufFile>,
    pub(super) selector_ty: GgmlType,
    pub(super) gq: Arc<GqKernels>,
    pub(super) ops: LayerOpsKernels,
    pub(super) attn: AttentionKernels,
    pub(super) dec: AttnDecodeScratch,
    pub(super) glue: Dflash2Kernels,
    pub(super) layers: Vec<Layer>,
    pub(super) enc_norm: HipBuffer<f32>,
    pub(super) output_norm: HipBuffer<f32>,
    /// `[rank][hidden]`.
    pub(super) selector_hidden: Mat,
    /// The mask token's embedding.
    pub(super) mask_embd: HipBuffer<f32>,
    bytes: usize,
    /// Rows one injection takes at most.
    pub(super) max_rows: usize,

    /// A product input's copy, q8_1 or binary16.
    pub(super) copy: HipBuffer<u8>,
    pub(super) features: HipBuffer<f32>,
    pub(super) ctx_k: HipBuffer<f32>,
    pub(super) ctx_k_normed: HipBuffer<f32>,
    pub(super) ctx_k_roped: HipBuffer<f32>,
    pub(super) ctx_v: HipBuffer<f32>,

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
    pub(super) gate: HipBuffer<f32>,
    pub(super) up: HipBuffer<f32>,
    pub(super) logits: HipBuffer<f32>,
    pub(super) selector_gate: HipBuffer<f32>,
    pub(super) top_ids: HipBuffer<i32>,
    pub(super) top_values: HipBuffer<f32>,
    /// Device scalars: the block's position, its write row, then each
    /// row's deepest key from where its window starts.
    pub(super) positions: HipBuffer<i32>,
    pub(super) host_positions: Vec<i32>,
    pub(super) host_ids: Vec<i32>,
    pub(super) host_values: Vec<f32>,
    pub(super) host_gate: Vec<f32>,
    pub(super) host_candidates: Vec<u32>,
    pub(super) picked: Vec<u32>,
}

/// A weight of `file` by name, in its own layout: `rows` rows of `cols`.
fn mat(
    stream: &Arc<HipStream>,
    file: &GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
    bytes: &mut usize,
    formats: &mut Vec<GgmlType>,
) -> Result<Mat, Qwen4Error> {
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
    if !Format(ty as u32).is_supported() {
        return Err(err(format!(
            "the drafter's {name} is {}, which the HIP products do not read",
            ty.name()
        )));
    }
    let m = Mat {
        bytes: Hip::upload(stream, raw).map_err(err)?,
        ty,
        rows,
        cols,
    };
    *bytes += raw.len();
    if !m.is_float() && !formats.contains(&ty) {
        formats.push(ty);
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
) -> Result<HipBuffer<f32>, Qwen4Error> {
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

impl Dflash2 {
    /// Upload the drafter in `file` for `model`, and have `model`'s passes
    /// keep the features it reads. `max_rows` bounds one [`Self::inject`]:
    /// the widest pass. Before the model's first pass is built, whose
    /// scratch holds the feature rows.
    pub fn load(
        ctx: &Arc<HipDevice>,
        stream: &Arc<HipStream>,
        file: &Arc<GgufFile>,
        model: &mut Qwen4Model,
        max_rows: usize,
    ) -> Result<Self, Qwen4Error> {
        if model.scratch.borrow().is_some() {
            return Err(err(
                "a drafter is loaded before the model's passes are built",
            ));
        }
        let config = Dflash2Config::from_gguf(file, &model.config).map_err(err)?;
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
        let taps = config.target_layers.len();
        let max_rows = max_rows.max(1);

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
            let (gate, up, down) = (
                m("ffn_gate", ffn, n)?,
                m("ffn_up", ffn, n)?,
                m("ffn_down", n, ffn)?,
            );
            let (attn_conv_proj, ffn_conv_proj) =
                (m("attn_conv_proj", conv, n)?, m("ffn_conv_proj", conv, n)?);
            let mut f =
                |name: &str, elements: usize| floats(stream, file, name, elements, &mut bytes);
            layers.push(Layer {
                attn_norm: f(&name("attn_norm"), n)?,
                wq,
                wk,
                wv,
                wo,
                q_norm: f(&name("attn_q_norm"), dim)?,
                k_norm: f(&name("attn_k_norm"), dim)?,
                ffn_norm: f(&name("ffn_norm"), n)?,
                gate,
                up,
                down,
                attn_conv_base: f(&format!("blk.{i}.attn_conv_base"), 4 * n)?,
                ffn_conv_base: f(&format!("blk.{i}.ffn_conv_base"), 4 * n)?,
                attn_conv_proj,
                ffn_conv_proj,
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
                || !Format(ty as u32).is_supported()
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
            // In the order the trunk runs the layers.
            let mut order: Vec<usize> = (0..taps).collect();
            order.sort_by_key(|&k| config.target_layers[k]);
            let mut cut = Vec::with_capacity(taps);
            let mut slice = Vec::with_capacity(n * tap_bytes);
            for &k in &order {
                slice.clear();
                for row in 0..n {
                    slice.extend_from_slice(&raw[row * row_bytes + k * tap_bytes..][..tap_bytes]);
                }
                let m = Mat {
                    bytes: Hip::upload(stream, &slice).map_err(err)?,
                    ty,
                    rows: n,
                    cols: n,
                };
                if !m.is_float() && !formats.contains(&ty) {
                    formats.push(ty);
                }
                cut.push(m);
            }
            bytes += raw.len();
            let layers = order
                .iter()
                .map(|&k| config.target_layers[k] as usize)
                .collect::<Vec<_>>();
            (layers, cut)
        };

        // The selector's tables stay in the file's mapping: a step reads a
        // few dozen of their rows.
        let selector_ty = {
            let ty = |name: &str| {
                file.tensor(name)
                    .map(|info| (info.ggml_type, info.dims.clone()))
                    .ok_or_else(|| err(format!("the drafter has no {name}")))
            };
            let (prev, next) = (
                ty("selector_predecessor.weight")?,
                ty("selector_successor.weight")?,
            );
            let shape = [rank as u64, vocab as u64];
            if prev != next || prev.1 != shape || !rank.is_multiple_of(prev.0.block_size() as usize)
            {
                return Err(err("the drafter's selector tables' shapes or formats"));
            }
            for name in ["selector_predecessor.weight", "selector_successor.weight"] {
                if let Some(table) = file.tensor_bytes(name) {
                    file.prefetch([table]);
                }
            }
            prev.0
        };

        let gq = Arc::new(
            GqKernels::new(
                ctx,
                &formats
                    .iter()
                    .map(|&t| Format(t as u32))
                    .collect::<Vec<_>>(),
                &[],
            )
            .map_err(err)?,
        );
        model.taps = Some(Taps {
            layers: fc.0,
            fc: fc.1,
            gq: Arc::clone(&gq),
            wanted: std::cell::Cell::new(false),
        });

        // The mask token's embedding, from the trunk's table.
        let mut host_embd = Vec::with_capacity(n);
        let table = model
            .file
            .tensor_bytes(Role::TokenEmbedding.suffix())
            .ok_or_else(|| err("the token embedding is missing"))?;
        Qwen4Model::host_rows(
            table,
            model.embd_ty,
            n,
            &[config.mask_token],
            &mut host_embd,
        );
        let mask_embd = Hip::upload(stream, &host_embd).map_err(err)?;

        let f = |len: usize| Hip::alloc_zeros::<f32>(stream, len).map_err(err);
        // The widest thing a product reads, in q8_1 or in binary16.
        let widest = (max_rows * n).max(block * ffn).max(block * qd);
        let copy = (widest.div_ceil(Q8_1_BLOCK) * Q8_1_BYTES).max(2 * widest);
        let positions = 2 + block;
        Ok(Self {
            file: Arc::clone(file),
            selector_ty,
            gq,
            ops: LayerOpsKernels::new(ctx).map_err(err)?,
            attn: AttentionKernels::new(ctx, heads, kv_heads, dim).map_err(err)?,
            dec: AttnDecodeScratch::new(stream, heads, dim).map_err(err)?,
            glue: Dflash2Kernels::new(ctx).map_err(err)?,
            layers,
            enc_norm: floats(stream, file, "enc.output_norm.weight", n, &mut bytes)?,
            output_norm: floats(stream, file, "output_norm.weight", n, &mut bytes)?,
            selector_hidden,
            mask_embd,
            bytes,
            max_rows,
            copy: Hip::alloc_zeros::<u8>(stream, copy).map_err(err)?,
            features: f(max_rows * n)?,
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
            gate: f(block * ffn)?,
            up: f(block * ffn)?,
            logits: f((block - 1) * vocab)?,
            selector_gate: f((block - 1) * rank)?,
            top_ids: Hip::alloc_zeros::<i32>(stream, (block - 1) * top_k).map_err(err)?,
            top_values: f((block - 1) * top_k)?,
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
