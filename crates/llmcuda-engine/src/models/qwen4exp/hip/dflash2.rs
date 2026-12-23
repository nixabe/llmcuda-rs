//! The DFlash2 drafter for Qwen4-35B-A3B: a block of drafts a decode step
//! from a small dense transformer that reads the trunk's own hidden states.
//!
//! `llmcuda_model::dflash2` owns the shape and names the upstream this
//! follows; this module owns execution. Three operations:
//!
//! - **The taps**, taken as the trunk runs (`Run::tap`): the mixed rows
//!   each tapped layer's block reads, projected by that layer's slice of
//!   the drafter's shared `fc` and summed into one feature row a position.
//!   The projection is one matrix over the taps side by side; splitting it
//!   a tap is the same products and keeps a pass from holding every tapped
//!   layer's rows until the last has run.
//! - [`Dflash2::inject`]: a pass's feature rows become context keys and
//!   values in a sequence's [`Dflash2Context`] — normalize, project with
//!   each layer's own key and value matrices, norm and rotate the keys.
//! - [`Dflash2::draft`]: `[last token, mask x n]` through the drafter's
//!   layers over that context, causally, each sublayer wrapped in its
//!   dynamic convolution; the trunk's own output matrix over the masked
//!   rows; and the selector's greedy walk over each row's largest
//!   candidates, on the host.
//!
//! Drafts are proposals: the trunk verifies each in its own window, so
//! nothing here can change what is emitted, only how many of its rows a
//! step keeps.
//!
//! The products are this forward's (`llmcuda_hip::kernels::gq`, over the
//! drafter's weights as its file stores them), the attention is the generic
//! decode kernel at the drafter's geometry, a call a row over the keys its
//! window holds, and the glue is `llmcuda_cuda::kernels::dflash2`.
//!
//! # Context windows
//!
//! Every layer's window slides: a row reads the `window - 1` positions
//! before it and itself. A sequence's caches keep that many and a margin,
//! sliding along as it grows, so a drafter costs the same at any context
//! length — and only the last window of a prompt need be tapped at all.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::attention::{AttentionKernels, AttnDecodeScratch};
use llmcuda_cuda::kernels::dflash2::Dflash2Kernels;
use llmcuda_cuda::kernels::gq::{Activations, Format, GqKernels, Q8_1_BLOCK, Q8_1_BYTES, Span};
use llmcuda_cuda::kernels::layer_ops::LayerOpsKernels;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::quant;
use llmcuda_model::Dflash2Config;
use llmcuda_model::weights::Role;

use super::{Copied, Input, MMA_MIN_COLUMNS, MMA_MIN_ROWS, Mat, Qwen4Error, Qwen4Model, Run, err};
use crate::device::viewslice::subslice;

/// What the trunk's forward holds of a drafter: which layers it taps, and
/// the projection each tap's rows take into a position's feature row.
pub(super) struct Taps {
    /// Tapped layers, in the order the trunk runs them.
    layers: Vec<usize>,
    /// `[hidden][hidden]` a tap, in `layers`' order: that tap's columns of
    /// the drafter's `fc`.
    fc: Vec<Mat>,
    gq: Arc<GqKernels>,
    /// Whether the passes run now keep features.
    wanted: std::cell::Cell<bool>,
}

impl Qwen4Model {
    /// Whether a drafter reads this model's hidden states.
    pub(super) fn has_taps(&self) -> bool {
        self.taps.is_some()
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
fn product(
    gq: &GqKernels,
    stream: &Arc<CudaStream>,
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
    pub(super) fn tap(&mut self, l: usize) -> Result<(), Qwen4Error> {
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

struct Layer {
    attn_norm: CudaSlice<f32>,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    gate: Mat,
    up: Mat,
    down: Mat,
    /// `[2 sides][2 taps][hidden]` each.
    attn_conv_base: CudaSlice<f32>,
    ffn_conv_base: CudaSlice<f32>,
    /// `[conv_dim][hidden]` each.
    attn_conv_proj: Mat,
    ffn_conv_proj: Mat,
}

/// One sequence's drafter state: every layer's keys and values over one
/// run of positions.
pub struct Dflash2Context {
    /// A layer's keys and values, binary16, `cap` rows of `[kv_heads][dim]`.
    layers: Vec<(CudaSlice<u16>, CudaSlice<u16>)>,
    /// Positions the buffers hold.
    cap: usize,
    /// Positions kept behind a write when the buffers slide.
    keep: usize,
    /// The position of row 0.
    base: usize,
    /// Positions `[start, end)` hold injected context.
    start: usize,
    end: usize,
}

impl Dflash2Context {
    /// One past the last injected position.
    pub fn end(&self) -> usize {
        self.end
    }

    /// Whether the context reaches `position` with something behind it: a
    /// block can be drafted there.
    pub fn reaches(&self, position: usize) -> bool {
        self.end == position && self.end > self.start
    }

    /// Forget everything and expect context from `position` on: what a
    /// sequence does whose earlier positions were not tapped — a prompt's
    /// start, which no draft's window reaches, or a resumed sequence's.
    pub fn restart(&mut self, position: usize) {
        self.base = position;
        self.start = position;
        self.end = position;
    }

    /// Go back to `position`, keeping the context before it: for a sequence
    /// that begins as the one this context was given did, up to there.
    /// False, and nothing changed, when the context does not hold the
    /// positions before `position`: it never reached it, or its window has
    /// slid past it. A window that slid part of the way is read as far as
    /// it goes.
    pub fn rewind(&mut self, position: usize) -> bool {
        if position <= self.start.max(self.base) || position > self.end {
            return false;
        }
        self.end = position;
        true
    }

    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|(k, v)| (k.len() + v.len()) * 2)
            .sum()
    }

    /// Room for rows `[pos, pos + rows)`: when they would not fit, the
    /// `keep` rows before `pos` move to the front and everything older is
    /// dropped.
    fn make_room(
        &mut self,
        stream: &Arc<CudaStream>,
        pos: usize,
        rows: usize,
        kv: usize,
    ) -> Result<(), Qwen4Error> {
        let rel = pos
            .checked_sub(self.base)
            .ok_or_else(|| err("a drafter cache write behind its window"))?;
        if rel + rows <= self.cap {
            return Ok(());
        }
        let keep = self.keep.min(rel);
        let shift = rel - keep;
        if shift == 0 || keep + rows > self.cap {
            return Err(err("a drafter cache is too small for its window"));
        }
        // Front to back in pieces no longer than the distance moved, so no
        // copy overlaps itself.
        for (k, v) in &self.layers {
            let mut moved = 0;
            while moved < keep {
                let piece = shift.min(keep - moved);
                for buf in [k, v] {
                    // SAFETY: both ranges are inside the buffer and disjoint.
                    let src = unsafe { subslice(stream, buf, (shift + moved) * kv, piece * kv) };
                    let mut dst = unsafe { subslice(stream, buf, moved * kv, piece * kv) };
                    Cuda::copy_all(stream, &*src, &mut *dst).map_err(err)?;
                }
                moved += piece;
            }
        }
        self.base += shift;
        Ok(())
    }
}

/// The drafter on one device: weights, kernels and step scratch, shared by
/// every sequence.
pub struct Dflash2 {
    config: Dflash2Config,
    /// The drafter's file: the selector's two tables are read from its
    /// mapping, a row a candidate.
    file: Arc<GgufFile>,
    selector_ty: GgmlType,
    gq: Arc<GqKernels>,
    ops: LayerOpsKernels,
    attn: AttentionKernels,
    dec: AttnDecodeScratch,
    glue: Dflash2Kernels,
    layers: Vec<Layer>,
    enc_norm: CudaSlice<f32>,
    output_norm: CudaSlice<f32>,
    /// `[rank][hidden]`.
    selector_hidden: Mat,
    /// The mask token's embedding.
    mask_embd: CudaSlice<f32>,
    bytes: usize,
    /// Rows one injection takes at most.
    max_rows: usize,

    /// A product input's copy, q8_1 or binary16.
    copy: CudaSlice<u8>,
    features: CudaSlice<f32>,
    ctx_k: CudaSlice<f32>,
    ctx_k_normed: CudaSlice<f32>,
    ctx_k_roped: CudaSlice<f32>,
    ctx_v: CudaSlice<f32>,

    host_embd: Vec<f32>,
    x: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    conv_in: CudaSlice<f32>,
    conv_out: CudaSlice<f32>,
    dynamic: CudaSlice<f32>,
    q: CudaSlice<f32>,
    q_normed: CudaSlice<f32>,
    q_roped: CudaSlice<f32>,
    k: CudaSlice<f32>,
    k_normed: CudaSlice<f32>,
    k_roped: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    selector_gate: CudaSlice<f32>,
    top_ids: CudaSlice<i32>,
    top_values: CudaSlice<f32>,
    /// Device scalars: the block's position, its write row, then each
    /// row's deepest key from where its window starts.
    positions: CudaSlice<i32>,
    host_positions: Vec<i32>,
    host_ids: Vec<i32>,
    host_values: Vec<f32>,
    host_gate: Vec<f32>,
    host_candidates: Vec<u32>,
    picked: Vec<u32>,
}

/// A weight of `file` by name, in its own layout: `rows` rows of `cols`.
fn mat(
    stream: &Arc<CudaStream>,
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
        bytes: Cuda::upload(stream, raw).map_err(err)?,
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
    stream: &Arc<CudaStream>,
    file: &GgufFile,
    name: &str,
    elements: usize,
    bytes: &mut usize,
) -> Result<CudaSlice<f32>, Qwen4Error> {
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
    Cuda::upload(stream, &values).map_err(err)
}

impl Dflash2 {
    /// Upload the drafter in `file` for `model`, and have `model`'s passes
    /// keep the features it reads. `max_rows` bounds one [`Self::inject`]:
    /// the widest pass. Before the model's first pass is built, whose
    /// scratch holds the feature rows.
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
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
                    bytes: Cuda::upload(stream, &slice).map_err(err)?,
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
        let mask_embd = Cuda::upload(stream, &host_embd).map_err(err)?;

        let f = |len: usize| Cuda::alloc_zeros::<f32>(stream, len).map_err(err);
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
            copy: Cuda::alloc_zeros::<u8>(stream, copy).map_err(err)?,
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
            top_ids: Cuda::alloc_zeros::<i32>(stream, (block - 1) * top_k).map_err(err)?,
            top_values: f((block - 1) * top_k)?,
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

    /// Device bytes [`Self::new_context`] takes.
    pub fn context_bytes(&self) -> u64 {
        self.config.context_bytes(self.max_rows)
    }

    /// A fresh context for a sequence.
    pub fn new_context(&self, stream: &Arc<CudaStream>) -> Result<Dflash2Context, Qwen4Error> {
        let kv = self.config.kv_dim() as usize;
        let cap = self.config.cache_rows(self.max_rows);
        let mut layers = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            layers.push((
                Cuda::alloc_zeros::<u16>(stream, cap * kv).map_err(err)?,
                Cuda::alloc_zeros::<u16>(stream, cap * kv).map_err(err)?,
            ));
        }
        Ok(Dflash2Context {
            layers,
            cap,
            keep: self.config.sliding_window as usize - 1,
            base: 0,
            start: 0,
            end: 0,
        })
    }

    /// The feature rows `model`'s last pass kept — pass `pass` of a group,
    /// `rows` positions each — become the context of positions
    /// `[pos, pos + rows)`; `pos` is where the context ends. The pass ran
    /// with [`Qwen4Model::want_features`] on.
    pub fn inject(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        pass: usize,
        rows: usize,
        ctx: &mut Dflash2Context,
        pos: usize,
    ) -> Result<(), Qwen4Error> {
        if rows == 0 {
            return Ok(());
        }
        if pos != ctx.end {
            return Err(err("drafter context is injected in order, without gaps"));
        }
        if rows > self.max_rows {
            return Err(err("more rows than one drafter injection takes"));
        }
        let c = &self.config;
        let n = c.hidden_size as usize;
        let (kv_heads, dim, kv) = (
            c.num_kv_heads as usize,
            c.head_dim as usize,
            c.kv_dim() as usize,
        );
        let (eps, theta) = (c.rms_eps, c.rope_theta);

        ctx.make_room(stream, pos, rows, kv)?;
        self.host_positions[0] = pos as i32;
        self.host_positions[1] = (pos - ctx.base) as i32;
        Cuda::copy_from_host(stream, &self.host_positions[..2], &mut self.positions, 0)
            .map_err(err)?;
        // SAFETY (every view below): a prefix or an element range of a
        // buffer this struct or the model's scratch owns, sized for
        // `max_rows` rows.
        let at = unsafe { subslice(stream, &self.positions, 0, 1) };
        let row = unsafe { subslice(stream, &self.positions, 1, 1) };

        {
            let slot = model.scratch.borrow();
            let s = slot.as_ref().ok_or_else(|| err("no pass has run"))?;
            if (pass + 1) * rows * n > s.features.len() {
                return Err(err("the pass kept no such feature rows"));
            }
            let src = unsafe { subslice(stream, &s.features, pass * rows * n, rows * n) };
            let mut dst = unsafe { subslice(stream, &self.features, 0, rows * n) };
            self.ops
                .rms_norm(stream, &src, &self.enc_norm, &mut dst, rows, n, eps)
                .map_err(err)?;
        }
        let input = Input::new(
            Span::of(&self.features, stream),
            n,
            n,
            Span::of(&self.copy, stream),
        );
        for (layer, (k_cache, v_cache)) in self.layers.iter().zip(&mut ctx.layers) {
            product(
                &self.gq,
                stream,
                &layer.wk,
                &input,
                rows,
                Span::of(&self.ctx_k, stream),
                false,
            )?;
            product(
                &self.gq,
                stream,
                &layer.wv,
                &input,
                rows,
                Span::of(&self.ctx_v, stream),
                false,
            )?;
            {
                let src = unsafe { subslice(stream, &self.ctx_k, 0, rows * kv) };
                let mut dst = unsafe { subslice(stream, &self.ctx_k_normed, 0, rows * kv) };
                self.ops
                    .rms_norm(
                        stream,
                        &src,
                        &layer.k_norm,
                        &mut dst,
                        rows * kv_heads,
                        dim,
                        eps,
                    )
                    .map_err(err)?;
            }
            {
                let src = unsafe { subslice(stream, &self.ctx_k_normed, 0, rows * kv) };
                let mut dst = unsafe { subslice(stream, &self.ctx_k_roped, 0, rows * kv) };
                self.attn
                    .rope(stream, &src, &mut dst, rows, kv_heads, dim, &at, theta)
                    .map_err(err)?;
            }
            let key = unsafe { subslice(stream, &self.ctx_k_roped, 0, rows * kv) };
            let value = unsafe { subslice(stream, &self.ctx_v, 0, rows * kv) };
            self.attn
                .append_kv(stream, &key, &value, k_cache, v_cache, rows, ctx.cap, &row)
                .map_err(err)?;
        }
        ctx.end = pos + rows;
        Ok(())
    }

    /// Draft up to `n_draft` tokens to follow `id_last`, the token at
    /// `position`, into `out`. Leaves `out` empty when the context does not
    /// reach `position`. With `p_min` above zero the block ends before the
    /// first token the selector gives less than that.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        ctx: &mut Dflash2Context,
        id_last: i32,
        n_draft: usize,
        position: usize,
        p_min: f32,
        out: &mut Vec<i32>,
    ) -> Result<(), Qwen4Error> {
        out.clear();
        let t = n_draft + 1;
        let c = &self.config;
        if n_draft == 0 || t > c.block_size as usize {
            return Err(err("a draft is between one token and the block less one"));
        }
        if !ctx.reaches(position) {
            return Ok(());
        }
        if id_last < 0 || id_last as u32 >= c.vocab_size {
            return Err(err("the committed token is outside the vocabulary"));
        }
        let n = c.hidden_size as usize;
        let (heads, kv_heads, dim) = (
            c.num_q_heads as usize,
            c.num_kv_heads as usize,
            c.head_dim as usize,
        );
        let (qd, kv, ffn) = (c.q_dim() as usize, c.kv_dim() as usize, c.ffn_size as usize);
        let (rank, top_k, vocab) = (
            c.selector_rank as usize,
            c.selector_top_k as usize,
            c.vocab_size as usize,
        );
        let group = c.conv_group as usize;
        let window = c.sliding_window as usize;
        let (eps, theta) = (c.rms_eps, c.rope_theta);

        // Where the block's rows go, and for each row where its keys start
        // and its deepest key from there: a row reads the `window`
        // positions that end with it.
        ctx.make_room(stream, position, t, kv)?;
        self.host_positions[0] = position as i32;
        self.host_positions[1] = (position - ctx.base) as i32;
        let mut starts = [0usize; 64];
        if t > starts.len() {
            return Err(err("a wider block than this path lays out"));
        }
        for (j, start) in starts.iter_mut().enumerate().take(t) {
            *start = ctx
                .start
                .max(ctx.base)
                .max((position + j + 1).saturating_sub(window));
            self.host_positions[2 + j] = (position + j - *start) as i32;
        }
        Cuda::copy_from_host(
            stream,
            &self.host_positions[..2 + t],
            &mut self.positions,
            0,
        )
        .map_err(err)?;
        // SAFETY (every view below): a prefix, a row or an element of a
        // buffer this struct owns, sized at construction for a whole block.
        let at = unsafe { subslice(stream, &self.positions, 0, 1) };
        let row = unsafe { subslice(stream, &self.positions, 1, 1) };

        // The committed token's embedding, then the mask's a slot.
        let table = model
            .file
            .tensor_bytes(Role::TokenEmbedding.suffix())
            .ok_or_else(|| err("the token embedding is missing"))?;
        self.host_embd.clear();
        Qwen4Model::host_rows(
            table,
            model.embd_ty,
            n,
            &[id_last as u32],
            &mut self.host_embd,
        );
        Cuda::copy_from_host(stream, &self.host_embd, &mut self.x, 0).map_err(err)?;
        for slot in 1..t {
            Cuda::copy(stream, &self.mask_embd, 0, &mut self.x, slot * n, n).map_err(err)?;
        }

        let gq = &self.gq;
        let copy = Span::of(&self.copy, stream);
        for (layer, (k_cache, v_cache)) in self.layers.iter().zip(&mut ctx.layers) {
            // --- attention, inside its convolution ------------------------
            {
                let x = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
                self.ops
                    .rms_norm(stream, &x, &layer.attn_norm, &mut normed, t, n, eps)
                    .map_err(err)?;
            }
            let normed = Input::new(Span::of(&self.normed, stream), n, n, copy);
            product(
                gq,
                stream,
                &layer.attn_conv_proj,
                &normed,
                t,
                Span::of(&self.dynamic, stream),
                false,
            )?;
            self.glue
                .conv(
                    stream,
                    &self.normed,
                    &self.dynamic,
                    &layer.attn_conv_base,
                    &mut self.conv_in,
                    t,
                    n,
                    group,
                    0,
                )
                .map_err(err)?;
            let input = Input::new(Span::of(&self.conv_in, stream), n, n, copy);
            product(
                gq,
                stream,
                &layer.wq,
                &input,
                t,
                Span::of(&self.q, stream),
                false,
            )?;
            product(
                gq,
                stream,
                &layer.wk,
                &input,
                t,
                Span::of(&self.k, stream),
                false,
            )?;
            product(
                gq,
                stream,
                &layer.wv,
                &input,
                t,
                Span::of(&self.v, stream),
                false,
            )?;
            {
                let src = unsafe { subslice(stream, &self.q, 0, t * qd) };
                let mut dst = unsafe { subslice(stream, &self.q_normed, 0, t * qd) };
                self.ops
                    .rms_norm(stream, &src, &layer.q_norm, &mut dst, t * heads, dim, eps)
                    .map_err(err)?;
                let src = unsafe { subslice(stream, &self.k, 0, t * kv) };
                let mut dst = unsafe { subslice(stream, &self.k_normed, 0, t * kv) };
                self.ops
                    .rms_norm(
                        stream,
                        &src,
                        &layer.k_norm,
                        &mut dst,
                        t * kv_heads,
                        dim,
                        eps,
                    )
                    .map_err(err)?;
            }
            {
                let src = unsafe { subslice(stream, &self.q_normed, 0, t * qd) };
                let mut dst = unsafe { subslice(stream, &self.q_roped, 0, t * qd) };
                self.attn
                    .rope(stream, &src, &mut dst, t, heads, dim, &at, theta)
                    .map_err(err)?;
                let src = unsafe { subslice(stream, &self.k_normed, 0, t * kv) };
                let mut dst = unsafe { subslice(stream, &self.k_roped, 0, t * kv) };
                self.attn
                    .rope(stream, &src, &mut dst, t, kv_heads, dim, &at, theta)
                    .map_err(err)?;
            }
            // The block's own keys and values join the cache at its
            // positions, so a row attends the rows before it; the next
            // injection overwrites them with the context that followed.
            {
                let key = unsafe { subslice(stream, &self.k_roped, 0, t * kv) };
                let value = unsafe { subslice(stream, &self.v, 0, t * kv) };
                self.attn
                    .append_kv(stream, &key, &value, k_cache, v_cache, t, ctx.cap, &row)
                    .map_err(err)?;
            }
            for (j, &start) in starts.iter().enumerate().take(t) {
                let first = start - ctx.base;
                let keys = unsafe { subslice(stream, k_cache, first * kv, (ctx.cap - first) * kv) };
                let values =
                    unsafe { subslice(stream, v_cache, first * kv, (ctx.cap - first) * kv) };
                let deepest = unsafe { subslice(stream, &self.positions, 2 + j, 1) };
                let q = unsafe { subslice(stream, &self.q_roped, j * qd, qd) };
                let mut o = unsafe { subslice(stream, &self.attn_out, j * qd, qd) };
                self.attn
                    .forward(
                        stream,
                        &mut self.dec,
                        &q,
                        &keys,
                        &values,
                        &mut o,
                        1,
                        ctx.cap - first,
                        position + j + 1 - start,
                        &deepest,
                    )
                    .map_err(err)?;
            }
            let attended = Input::new(Span::of(&self.attn_out, stream), qd, qd, copy);
            product(
                gq,
                stream,
                &layer.wo,
                &attended,
                t,
                Span::of(&self.proj, stream),
                false,
            )?;
            self.glue
                .conv(
                    stream,
                    &self.proj,
                    &self.dynamic,
                    &layer.attn_conv_base,
                    &mut self.conv_out,
                    t,
                    n,
                    group,
                    1,
                )
                .map_err(err)?;
            {
                let o = unsafe { subslice(stream, &self.conv_out, 0, t * n) };
                let a = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut b = unsafe { subslice(stream, &self.x, 0, t * n) };
                self.ops.add(stream, &o, &a, &mut b, t * n).map_err(err)?;
            }

            // --- the feed-forward, inside its own -------------------------
            {
                let x = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
                self.ops
                    .rms_norm(stream, &x, &layer.ffn_norm, &mut normed, t, n, eps)
                    .map_err(err)?;
            }
            let normed = Input::new(Span::of(&self.normed, stream), n, n, copy);
            product(
                gq,
                stream,
                &layer.ffn_conv_proj,
                &normed,
                t,
                Span::of(&self.dynamic, stream),
                false,
            )?;
            self.glue
                .conv(
                    stream,
                    &self.normed,
                    &self.dynamic,
                    &layer.ffn_conv_base,
                    &mut self.conv_in,
                    t,
                    n,
                    group,
                    0,
                )
                .map_err(err)?;
            let input = Input::new(Span::of(&self.conv_in, stream), n, n, copy);
            product(
                gq,
                stream,
                &layer.gate,
                &input,
                t,
                Span::of(&self.gate, stream),
                false,
            )?;
            product(
                gq,
                stream,
                &layer.up,
                &input,
                t,
                Span::of(&self.up, stream),
                false,
            )?;
            gq.swiglu(
                stream,
                Span::of(&self.gate, stream),
                Span::of(&self.up, stream),
                Span::of(&self.gate, stream),
                t * ffn,
            )
            .map_err(err)?;
            let act = Input::new(Span::of(&self.gate, stream), ffn, ffn, copy);
            product(
                gq,
                stream,
                &layer.down,
                &act,
                t,
                Span::of(&self.proj, stream),
                false,
            )?;
            self.glue
                .conv(
                    stream,
                    &self.proj,
                    &self.dynamic,
                    &layer.ffn_conv_base,
                    &mut self.conv_out,
                    t,
                    n,
                    group,
                    1,
                )
                .map_err(err)?;
            {
                let o = unsafe { subslice(stream, &self.conv_out, 0, t * n) };
                let a = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut b = unsafe { subslice(stream, &self.x, 0, t * n) };
                self.ops.add(stream, &o, &a, &mut b, t * n).map_err(err)?;
            }
        }

        // The output norm, then over the masked rows the trunk's head, the
        // selector's gate and the head's largest candidates.
        {
            let x = unsafe { subslice(stream, &self.x, 0, t * n) };
            let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
            self.ops
                .rms_norm(stream, &x, &self.output_norm, &mut normed, t, n, eps)
                .map_err(err)?;
        }
        let masked = Input::new(Span::of(&self.normed, stream).skip::<f32>(n), n, n, copy);
        product(
            &model.kernels.gq,
            stream,
            &model.lm_head,
            &masked,
            n_draft,
            Span::of(&self.logits, stream),
            false,
        )?;
        let masked = Input::new(Span::of(&self.normed, stream).skip::<f32>(n), n, n, copy);
        product(
            gq,
            stream,
            &self.selector_hidden,
            &masked,
            n_draft,
            Span::of(&self.selector_gate, stream),
            false,
        )?;
        self.glue
            .top_k(
                stream,
                &self.logits,
                n_draft,
                vocab,
                top_k,
                &mut self.top_ids,
                &mut self.top_values,
            )
            .map_err(err)?;
        Cuda::copy_to_host(stream, &self.top_ids, 0, &mut self.host_ids).map_err(err)?;
        Cuda::copy_to_host(stream, &self.top_values, 0, &mut self.host_values).map_err(err)?;
        Cuda::copy_to_host(stream, &self.selector_gate, 0, &mut self.host_gate).map_err(err)?;
        Cuda::synchronize(stream).map_err(err)?;

        // The selector's walk: a candidate's logit and its pairing with the
        // token chosen before it.
        self.host_candidates.clear();
        self.host_candidates
            .extend(self.host_ids[..n_draft * top_k].iter().map(|&id| id as u32));
        let ty = self.selector_ty;
        let row_bytes = rank / ty.block_size() as usize * ty.type_size() as usize;
        let table = |name: &str| {
            self.file
                .tensor_bytes(name)
                .ok_or_else(|| err(format!("the drafter has no {name}")))
        };
        let (prev, next) = (
            table("selector_predecessor.weight")?,
            table("selector_successor.weight")?,
        );
        let read = |table: &[u8], token: u32, into: &mut [f32]| {
            let bytes = &table[token as usize * row_bytes..][..row_bytes];
            into.copy_from_slice(&quant::dequantize_tensor(ty, bytes).expect("whole blocks"));
        };
        self.picked.clear();
        llmcuda_kernels::dflash2::select(
            id_last as u32,
            &self.host_candidates,
            &self.host_values[..n_draft * top_k],
            &self.host_gate[..n_draft * rank],
            top_k,
            rank,
            &mut |token, into| read(prev, token, into),
            &mut |token, into| read(next, token, into),
            p_min,
            &mut self.picked,
        );
        out.extend(self.picked.iter().map(|&token| token as i32));
        Ok(())
    }
}
