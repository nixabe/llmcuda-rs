//! The DFlash2 drafter for `muse-glimmer` on the HIP forward: a block of
//! drafts a decode step from a five-layer dense transformer that reads the
//! trunk's own residual stream.
//!
//! The CUDA forward's drafter (`muse/cuda/dflash2.rs`) with the same API
//! and the same three operations, and the arithmetic its module notes give:
//!
//! - **The taps** ([`MuseDflash2::tap`]): the input of each tapped layer —
//!   the residual stream after the layer before it — projected by that
//!   tap's slice of the shared `fc` and summed into one feature row a
//!   position, in the order the trunk runs the layers.
//! - [`MuseDflash2::inject`]: a pass's feature rows become context keys
//!   and values in a sequence's [`MuseDraftContext`].
//! - [`MuseDflash2::draft`]: `[last token, mask x n]` through the
//!   drafter's layers over that context, each sublayer wrapped in its
//!   dynamic convolution; the trunk's own head over the masked rows,
//!   unscaled and uncapped; the selector's greedy walk on the host.
//!
//! The block **sees itself whole**: a row reads every row of its block and
//! the context its window reaches (llama.cpp's `is_masked_swa`).
//!
//! What it launches is this backend's, as `qwen4/hip/dflash2.rs`'s is:
//! every matrix in the file's own layout through `gq`'s products, routed
//! as the trunk's are (the vector dots for a block, the wave matrix
//! multiply for a prefill piece's taps and context), the bf16 convolution
//! projections and selector gate through the float product; the attention
//! is the generic decode kernel at the drafter's geometry, a call a row;
//! the glue is `llmcuda_cuda::kernels::dflash2`.
//!
//! Drafts are proposals the trunk verifies, so nothing here changes what is
//! emitted, only how many rows of a step are kept. A verify pass gives each
//! row the bits its decode step would, in a file whose matrices are all in
//! the wide vector-dot product's formats (see the forward's notes), so a
//! drafted sequence is the undrafted one; in another file, up to near-ties.
//!
//! # Context windows
//!
//! Every layer's window slides: a row reads the `window - 1` positions
//! before it. A sequence's caches keep that many and a margin, sliding
//! along as it grows, so a drafter costs the same at any context length —
//! and only the last window of a prompt need be tapped at all.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::attention::{AttentionKernels, AttnDecodeScratch};
use llmcuda_cuda::kernels::dflash2::Dflash2Kernels;
use llmcuda_cuda::kernels::gq::{Format, GqKernels, Q8_1_BLOCK, Q8_1_BYTES, Span, top_k_scratch};
use llmcuda_cuda::kernels::layer_ops::LayerOpsKernels;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::quant;
use llmcuda_model::Dflash2Config;
use smallvec::SmallVec;

use super::{Copied, Input, Mat, MuseModel, Res, err, product, product_to, stacked};
use crate::device::viewslice::subslice;

struct Layer {
    attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    /// `[side][tap][hidden]`.
    attn_conv_base: CudaSlice<f32>,
    ffn_conv_base: CudaSlice<f32>,
    /// `[conv_dim][hidden]` each.
    attn_conv_proj: Mat,
    ffn_conv_proj: Mat,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    /// The gate and the up projection, one matrix where they are of one
    /// format. With each, where its rows sit in a row of `gate_up`.
    gate_up: SmallVec<[(Mat, usize); 4]>,
    down: Mat,
}

/// One sequence's drafter state: every layer's keys and values over one
/// run of positions.
pub struct MuseDraftContext {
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

impl MuseDraftContext {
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
    /// sequence does whose earlier positions were not tapped.
    pub fn restart(&mut self, position: usize) {
        self.base = position;
        self.start = position;
        self.end = position;
    }

    /// Go back to `position`, keeping the context before it. False, and
    /// nothing changed, when the context does not hold the positions before
    /// `position`.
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
    ) -> Res<()> {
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

/// Most sequences one injection or one draft pass serves: a block's rows.
pub const MAX_RUNS: usize = 16;

/// A run of a pass's feature rows given to one sequence's context
/// ([`MuseDflash2::inject_many`]).
pub struct Injection<'a> {
    /// The sequence's context.
    pub ctx: &'a mut MuseDraftContext,
    /// The run's first feature row.
    pub first: usize,
    /// Its rows; none gives nothing.
    pub rows: usize,
    /// The position of its first row: where `ctx` ends.
    pub pos: usize,
}

/// One sequence's block in [`MuseDflash2::draft_many`].
pub struct DraftBlock<'a> {
    /// The sequence's context.
    pub ctx: &'a mut MuseDraftContext,
    /// The committed token: the block's first row.
    pub id_last: i32,
    /// Its position.
    pub position: usize,
    /// Tokens to draft after it, fewer than a block; none drafts nothing.
    pub n_draft: usize,
}

/// The drafter on one device: weights, kernels and step scratch, shared by
/// every sequence.
pub struct MuseDflash2 {
    config: Dflash2Config,
    /// The drafter's file: the selector's two tables are read from its
    /// mapping, a row a candidate.
    file: Arc<GgufFile>,
    gq: GqKernels,
    ops: LayerOpsKernels,
    attn: AttentionKernels,
    dec: AttnDecodeScratch,
    glue: Dflash2Kernels,
    layers: Vec<Layer>,
    /// `fc` cut a tap, `[hidden][hidden]` each, in the order the trunk runs
    /// the tapped layers, with the trunk layer after which each is taken:
    /// the one before the tapped layer, whose output is its input.
    fc: Vec<(usize, Mat)>,
    enc_norm: CudaSlice<f32>,
    output_norm: CudaSlice<f32>,
    /// `[rank][hidden]`.
    selector_hidden: Mat,
    bytes: usize,
    /// Rows one tap or injection takes at most.
    max_rows: usize,

    /// A product input's copy, q8_1 or binary16.
    copy: CudaSlice<u8>,
    // The context side, `max_rows` wide.
    features: CudaSlice<f32>,
    ctx_normed: CudaSlice<f32>,
    ctx_k: CudaSlice<f32>,
    ctx_k_normed: CudaSlice<f32>,
    ctx_k_roped: CudaSlice<f32>,
    ctx_v: CudaSlice<f32>,

    // A block.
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
    gate_up: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    selector_gate: CudaSlice<f32>,
    top_ids: CudaSlice<i32>,
    top_values: CudaSlice<f32>,
    top_scratch: CudaSlice<f32>,
    /// Device scalars: each block's position and write row, then each
    /// row's deepest key from where its window starts.
    positions: CudaSlice<i32>,
    host_positions: Vec<i32>,
    host_ids: Vec<i32>,
    host_values: Vec<f32>,
    host_gate: Vec<f32>,
    host_candidates: Vec<u32>,
    picked: Vec<u32>,
}

/// A token's row of a selector table, bf16 `[vocab][rank]`, into `into`.
fn selector_row(table: &[u8], token: u32, into: &mut [f32]) {
    let rank = into.len();
    let bytes = &table[token as usize * rank * 2..][..rank * 2];
    for (v, b) in into.iter_mut().zip(bytes.as_chunks::<2>().0) {
        *v = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
    }
}

/// A weight of `file` by name, in its own layout: `rows` rows of `cols`.
fn mat(
    stream: &Arc<CudaStream>,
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
    stream: &Arc<CudaStream>,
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
        bytes: Cuda::upload(stream, raw).map_err(err)?,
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
    stream: &Arc<CudaStream>,
    file: &GgufFile,
    name: &str,
    elements: usize,
    bytes: &mut usize,
) -> Res<CudaSlice<f32>> {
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

impl MuseDflash2 {
    /// Upload the drafter in `file` for `model`. `target` is the trunk's
    /// file, which `model` already reads its embedding from. `max_rows`
    /// bounds one [`Self::tap`] and [`Self::inject`]: the widest pass.
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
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

        let f = |len: usize| Cuda::alloc_zeros::<f32>(stream, len.max(1)).map_err(err);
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
            copy: Cuda::alloc_zeros::<u8>(stream, copy).map_err(err)?,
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
            top_ids: Cuda::alloc_zeros::<i32>(stream, (block - 1) * top_k).map_err(err)?,
            top_values: f((block - 1) * top_k)?,
            top_scratch: f(top_k_scratch(block - 1, vocab, top_k))?,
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
    pub fn new_context(&self, stream: &Arc<CudaStream>) -> Res<MuseDraftContext> {
        let kv = self.config.kv_dim() as usize;
        let cap = self.config.cache_rows(self.max_rows);
        let mut layers = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            layers.push((
                Cuda::alloc_zeros::<u16>(stream, cap * kv).map_err(err)?,
                Cuda::alloc_zeros::<u16>(stream, cap * kv).map_err(err)?,
            ));
        }
        Ok(MuseDraftContext {
            layers,
            cap,
            keep: self.config.sliding_window as usize - 1,
            base: 0,
            start: 0,
            end: 0,
        })
    }

    /// Whether the trunk's layer `layer` is followed by a tap.
    pub fn taps_after(&self, layer: usize) -> bool {
        self.fc.iter().any(|&(after, _)| after == layer)
    }

    /// Rows `[skip, skip + rows)` of `h`, the residual stream after the
    /// trunk's layer `layer`, into the feature rows: the first tap of a
    /// pass sets them, each later one adds its projection. Nothing when no
    /// tap is taken after `layer`.
    pub fn tap(
        &mut self,
        stream: &Arc<CudaStream>,
        _model: &MuseModel,
        layer: usize,
        h: &CudaSlice<f32>,
        skip: usize,
        rows: usize,
    ) -> Res<()> {
        let Some(at) = self.fc.iter().position(|&(after, _)| after == layer) else {
            return Ok(());
        };
        let n = self.config.hidden_size as usize;
        if rows == 0 || rows > self.max_rows || (skip + rows) * n > h.len() {
            return Err(err(
                "tapped rows outside the pass or wider than a tap takes",
            ));
        }
        let x = Span::of(h, stream).skip::<f32>(skip * n);
        let input = Input::new(x, n, Span::of(&self.copy, stream));
        product_to(
            &self.gq,
            stream,
            &self.fc[at].1,
            &input,
            rows,
            Span::of(&self.features, stream),
            n,
            at > 0,
        )
    }

    /// The feature rows the last pass's taps left — `rows` of them —
    /// become the context of positions `[pos, pos + rows)`; `pos` is where
    /// the context ends.
    pub fn inject(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        ctx: &mut MuseDraftContext,
        rows: usize,
        pos: usize,
    ) -> Res<()> {
        self.inject_many(
            stream,
            model,
            &mut [Injection {
                ctx,
                first: 0,
                rows,
                pos,
            }],
        )
    }

    /// [`Self::inject`] for several sequences at once: each run's feature
    /// rows become its own context, every matrix applied to all the runs'
    /// rows in one product. At most [`MAX_RUNS`] runs.
    pub fn inject_many(
        &mut self,
        stream: &Arc<CudaStream>,
        _model: &MuseModel,
        runs: &mut [Injection<'_>],
    ) -> Res<()> {
        let total = runs
            .iter()
            .filter(|r| r.rows > 0)
            .map(|r| r.first + r.rows)
            .max()
            .unwrap_or(0);
        if total == 0 {
            return Ok(());
        }
        if total > self.max_rows || runs.len() > MAX_RUNS {
            return Err(err("more rows or runs than one drafter injection takes"));
        }
        if runs.iter().any(|r| r.rows > 0 && r.pos != r.ctx.end) {
            return Err(err("drafter context is injected in order, without gaps"));
        }
        let c = &self.config;
        let n = c.hidden_size as usize;
        let (kv_heads, dim, kv) = (
            c.num_kv_heads as usize,
            c.head_dim as usize,
            c.kv_dim() as usize,
        );
        let (eps, theta) = (c.rms_eps, c.rope_theta);

        for (i, r) in runs.iter_mut().enumerate() {
            if r.rows == 0 {
                continue;
            }
            r.ctx.make_room(stream, r.pos, r.rows, kv)?;
            self.host_positions[2 * i] = r.pos as i32;
            self.host_positions[2 * i + 1] = (r.pos - r.ctx.base) as i32;
        }
        Cuda::copy_from_host(
            stream,
            &self.host_positions[..2 * runs.len()],
            &mut self.positions,
            0,
        )
        .map_err(err)?;
        // SAFETY (every view below): a prefix or a range of a buffer this
        // struct owns, sized for `max_rows` rows, or an element of
        // `positions`, sized for `MAX_RUNS` runs.
        {
            let src = unsafe { subslice(stream, &self.features, 0, total * n) };
            let mut dst = unsafe { subslice(stream, &self.ctx_normed, 0, total * n) };
            self.ops
                .rms_norm(stream, &src, &self.enc_norm, &mut dst, total, n, eps)
                .map_err(err)?;
        }
        let input = Input::new(
            Span::of(&self.ctx_normed, stream),
            n,
            Span::of(&self.copy, stream),
        );
        for (li, layer) in self.layers.iter().enumerate() {
            product(
                &self.gq,
                stream,
                &layer.wk,
                &input,
                total,
                Span::of(&self.ctx_k, stream),
                kv,
            )?;
            product(
                &self.gq,
                stream,
                &layer.wv,
                &input,
                total,
                Span::of(&self.ctx_v, stream),
                kv,
            )?;
            {
                let src = unsafe { subslice(stream, &self.ctx_k, 0, total * kv) };
                let mut dst = unsafe { subslice(stream, &self.ctx_k_normed, 0, total * kv) };
                self.ops
                    .rms_norm(
                        stream,
                        &src,
                        &layer.k_norm,
                        &mut dst,
                        total * kv_heads,
                        dim,
                        eps,
                    )
                    .map_err(err)?;
            }
            for (i, r) in runs.iter_mut().enumerate() {
                if r.rows == 0 {
                    continue;
                }
                let at = unsafe { subslice(stream, &self.positions, 2 * i, 1) };
                let row = unsafe { subslice(stream, &self.positions, 2 * i + 1, 1) };
                let normed =
                    unsafe { subslice(stream, &self.ctx_k_normed, r.first * kv, r.rows * kv) };
                let mut roped =
                    unsafe { subslice(stream, &self.ctx_k_roped, r.first * kv, r.rows * kv) };
                self.attn
                    .rope(
                        stream, &normed, &mut roped, r.rows, kv_heads, dim, &at, theta,
                    )
                    .map_err(err)?;
                let value = unsafe { subslice(stream, &self.ctx_v, r.first * kv, r.rows * kv) };
                let cap = r.ctx.cap;
                let (k_cache, v_cache) = &mut r.ctx.layers[li];
                self.attn
                    .append_kv(stream, &roped, &value, k_cache, v_cache, r.rows, cap, &row)
                    .map_err(err)?;
            }
        }
        for r in runs.iter_mut().filter(|r| r.rows > 0) {
            r.ctx.end = r.pos + r.rows;
        }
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
        model: &MuseModel,
        ctx: &mut MuseDraftContext,
        id_last: i32,
        n_draft: usize,
        position: usize,
        p_min: f32,
        out: &mut Vec<i32>,
    ) -> Res<()> {
        if n_draft == 0 || n_draft >= self.config.block_size as usize {
            return Err(err("a draft is between one token and the block less one"));
        }
        let mut outs = [std::mem::take(out)];
        let drafted = self.draft_many(
            stream,
            model,
            &mut [DraftBlock {
                ctx,
                id_last,
                position,
                n_draft,
            }],
            p_min,
            &mut outs,
        );
        *out = std::mem::take(&mut outs[0]);
        drafted
    }

    /// [`Self::draft`] for several sequences in one pass: block `b`'s
    /// drafts into `outs[b]`, every matrix applied to all the blocks' rows
    /// in one product and each block's rows read its own context and one
    /// another. A block whose context does not reach its position, or that
    /// asks for nothing, drafts nothing. The blocks' rows, a token and its
    /// drafts each, are at most a block's.
    pub fn draft_many(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        blocks: &mut [DraftBlock<'_>],
        p_min: f32,
        outs: &mut [Vec<i32>],
    ) -> Res<()> {
        if outs.len() != blocks.len() {
            return Err(err("a draft output a block"));
        }
        for out in outs.iter_mut() {
            out.clear();
        }
        let c = &self.config;
        let block_size = c.block_size as usize;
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
        let (conv, group) = (c.conv_dim() as usize, c.conv_group as usize);
        let window = c.sliding_window as usize;
        let (eps, theta) = (c.rms_eps, c.rope_theta);

        // The blocks that draft, and their first rows.
        let mut live = [0usize; MAX_RUNS];
        let mut first = [0usize; MAX_RUNS];
        let mut lives = 0;
        let mut t = 0;
        for (b, block) in blocks.iter().enumerate() {
            if block.n_draft == 0 || !block.ctx.reaches(block.position) {
                continue;
            }
            if block.n_draft >= block_size {
                return Err(err("a draft is between one token and the block less one"));
            }
            if block.id_last < 0 || block.id_last as u32 >= c.vocab_size {
                return Err(err("the committed token is outside the vocabulary"));
            }
            if lives == MAX_RUNS || t + block.n_draft + 1 > block_size {
                return Err(err("more rows than one draft pass takes"));
            }
            live[lives] = b;
            first[lives] = t;
            lives += 1;
            t += block.n_draft + 1;
        }
        if lives == 0 {
            return Ok(());
        }
        let live = &live[..lives];
        let rows_of = |a: usize, blocks: &[DraftBlock<'_>]| blocks[live[a]].n_draft + 1;

        // Where each block's rows go, and for each row where its keys start
        // and its deepest key from there: a row reads the context its
        // window reaches and every row of its block.
        let mut starts = [0usize; MAX_RUNS];
        let mut owner = [0usize; MAX_RUNS];
        for (a, &b) in live.iter().enumerate() {
            let block = &mut blocks[b];
            let rows = block.n_draft + 1;
            block.ctx.make_room(stream, block.position, rows, kv)?;
            self.host_positions[2 * a] = block.position as i32;
            self.host_positions[2 * a + 1] = (block.position - block.ctx.base) as i32;
            for j in 0..rows {
                let r = first[a] + j;
                starts[r] = block
                    .ctx
                    .start
                    .max(block.ctx.base)
                    .max((block.position + j + 1).saturating_sub(window));
                self.host_positions[2 * lives + r] = (block.position + rows - 1 - starts[r]) as i32;
                owner[r] = a;
            }
        }
        Cuda::copy_from_host(
            stream,
            &self.host_positions[..2 * lives + t],
            &mut self.positions,
            0,
        )
        .map_err(err)?;

        // Each block's committed token's embedding, then the mask's a slot,
        // in one copy: the live blocks' rows follow one another.
        let mut tokens: SmallVec<[u32; MAX_RUNS]> = SmallVec::new();
        for (a, &b) in live.iter().enumerate() {
            tokens.push(blocks[b].id_last as u32);
            tokens.resize(first[a] + rows_of(a, blocks), c.mask_token);
        }
        model.embed_rows(&tokens, &mut self.host_embd)?;
        Cuda::copy_from_host(stream, &self.host_embd, &mut self.x, 0).map_err(err)?;

        let gq = &self.gq;
        let copy = Span::of(&self.copy, stream);
        for (li, layer) in self.layers.iter().enumerate() {
            // --- attention, inside its convolution ------------------------
            // SAFETY (every view below): a row range, a row or an element
            // of a buffer this struct owns, sized at construction for a
            // whole block; or a range of a context's caches.
            {
                let x = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
                self.ops
                    .rms_norm(stream, &x, &layer.attn_norm, &mut normed, t, n, eps)
                    .map_err(err)?;
            }
            let normed = Input::new(Span::of(&self.normed, stream), n, copy);
            product(
                gq,
                stream,
                &layer.attn_conv_proj,
                &normed,
                t,
                Span::of(&self.dynamic, stream),
                conv,
            )?;
            // The convolution runs along a block, never across two.
            for (a, &f) in first[..lives].iter().enumerate() {
                let rows = rows_of(a, blocks);
                let x = unsafe { subslice(stream, &self.normed, f * n, rows * n) };
                let d = unsafe { subslice(stream, &self.dynamic, f * conv, rows * conv) };
                let mut o = unsafe { subslice(stream, &self.conv_in, f * n, rows * n) };
                self.glue
                    .conv(
                        stream,
                        &x,
                        &d,
                        &layer.attn_conv_base,
                        &mut o,
                        rows,
                        n,
                        group,
                        0,
                    )
                    .map_err(err)?;
            }
            let input = Input::new(Span::of(&self.conv_in, stream), n, copy);
            for (w, out, rows) in [
                (&layer.wq, &self.q, qd),
                (&layer.wk, &self.k, kv),
                (&layer.wv, &self.v, kv),
            ] {
                product(gq, stream, w, &input, t, Span::of(out, stream), rows)?;
            }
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
            // Each block's rows rotate from its own position, and its keys
            // and values join its context's cache at their positions, so
            // every row of the block reads every row; the next injection
            // overwrites them with the context that followed.
            for (a, &b) in live.iter().enumerate() {
                let rows = rows_of(a, blocks);
                let at = unsafe { subslice(stream, &self.positions, 2 * a, 1) };
                let row = unsafe { subslice(stream, &self.positions, 2 * a + 1, 1) };
                let qn = unsafe { subslice(stream, &self.q_normed, first[a] * qd, rows * qd) };
                let mut qr = unsafe { subslice(stream, &self.q_roped, first[a] * qd, rows * qd) };
                self.attn
                    .rope(stream, &qn, &mut qr, rows, heads, dim, &at, theta)
                    .map_err(err)?;
                let kn = unsafe { subslice(stream, &self.k_normed, first[a] * kv, rows * kv) };
                let mut kr = unsafe { subslice(stream, &self.k_roped, first[a] * kv, rows * kv) };
                self.attn
                    .rope(stream, &kn, &mut kr, rows, kv_heads, dim, &at, theta)
                    .map_err(err)?;
                let value = unsafe { subslice(stream, &self.v, first[a] * kv, rows * kv) };
                let ctx = &mut *blocks[b].ctx;
                let cap = ctx.cap;
                let (k_cache, v_cache) = &mut ctx.layers[li];
                self.attn
                    .append_kv(stream, &kr, &value, k_cache, v_cache, rows, cap, &row)
                    .map_err(err)?;
            }
            for (r, &start) in starts.iter().enumerate().take(t) {
                let a = owner[r];
                let block = &blocks[live[a]];
                let rows = block.n_draft + 1;
                let ctx = &*block.ctx;
                let first_key = start - ctx.base;
                let (k_cache, v_cache) = &ctx.layers[li];
                let keys = unsafe {
                    subslice(stream, k_cache, first_key * kv, (ctx.cap - first_key) * kv)
                };
                let values = unsafe {
                    subslice(stream, v_cache, first_key * kv, (ctx.cap - first_key) * kv)
                };
                let deepest = unsafe { subslice(stream, &self.positions, 2 * lives + r, 1) };
                let q = unsafe { subslice(stream, &self.q_roped, r * qd, qd) };
                let mut o = unsafe { subslice(stream, &self.attn_out, r * qd, qd) };
                self.attn
                    .forward(
                        stream,
                        &mut self.dec,
                        &q,
                        &keys,
                        &values,
                        &mut o,
                        1,
                        ctx.cap - first_key,
                        block.position + rows - start,
                        &deepest,
                    )
                    .map_err(err)?;
            }
            let attended = Input::new(Span::of(&self.attn_out, stream), qd, copy);
            product(
                gq,
                stream,
                &layer.wo,
                &attended,
                t,
                Span::of(&self.proj, stream),
                n,
            )?;
            for (a, &f) in first[..lives].iter().enumerate() {
                let rows = rows_of(a, blocks);
                let x = unsafe { subslice(stream, &self.proj, f * n, rows * n) };
                let d = unsafe { subslice(stream, &self.dynamic, f * conv, rows * conv) };
                let mut o = unsafe { subslice(stream, &self.conv_out, f * n, rows * n) };
                self.glue
                    .conv(
                        stream,
                        &x,
                        &d,
                        &layer.attn_conv_base,
                        &mut o,
                        rows,
                        n,
                        group,
                        1,
                    )
                    .map_err(err)?;
            }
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
            let normed = Input::new(Span::of(&self.normed, stream), n, copy);
            product(
                gq,
                stream,
                &layer.ffn_conv_proj,
                &normed,
                t,
                Span::of(&self.dynamic, stream),
                conv,
            )?;
            for (a, &f) in first[..lives].iter().enumerate() {
                let rows = rows_of(a, blocks);
                let x = unsafe { subslice(stream, &self.normed, f * n, rows * n) };
                let d = unsafe { subslice(stream, &self.dynamic, f * conv, rows * conv) };
                let mut o = unsafe { subslice(stream, &self.conv_in, f * n, rows * n) };
                self.glue
                    .conv(
                        stream,
                        &x,
                        &d,
                        &layer.ffn_conv_base,
                        &mut o,
                        rows,
                        n,
                        group,
                        0,
                    )
                    .map_err(err)?;
            }
            let input = Input::new(Span::of(&self.conv_in, stream), n, copy);
            // As the trunk's: the gated rows' q8_1, which `down` reads, is
            // made with them.
            let gate_up = Span::of(&self.gate_up, stream);
            for (w, at) in &layer.gate_up {
                product(gq, stream, w, &input, t, gate_up.skip::<f32>(*at), 2 * ffn)?;
            }
            gq.swiglu_rows(stream, gate_up, ffn, 2 * ffn, t, Some(copy))
                .map_err(err)?;
            let act = Input::made(gate_up, 2 * ffn, ffn, copy, Copied::Q8);
            product(
                gq,
                stream,
                &layer.down,
                &act,
                t,
                Span::of(&self.proj, stream),
                n,
            )?;
            for (a, &f) in first[..lives].iter().enumerate() {
                let rows = rows_of(a, blocks);
                let x = unsafe { subslice(stream, &self.proj, f * n, rows * n) };
                let d = unsafe { subslice(stream, &self.dynamic, f * conv, rows * conv) };
                let mut o = unsafe { subslice(stream, &self.conv_out, f * n, rows * n) };
                self.glue
                    .conv(
                        stream,
                        &x,
                        &d,
                        &layer.ffn_conv_base,
                        &mut o,
                        rows,
                        n,
                        group,
                        1,
                    )
                    .map_err(err)?;
            }
            {
                let o = unsafe { subslice(stream, &self.conv_out, 0, t * n) };
                let a = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut b = unsafe { subslice(stream, &self.x, 0, t * n) };
                self.ops.add(stream, &o, &a, &mut b, t * n).map_err(err)?;
            }
        }

        // The output norm; each block's masked rows gathered, the committed
        // tokens' left out; over them the trunk's head, raw, the selector's
        // gate and the head's largest candidates.
        {
            let x = unsafe { subslice(stream, &self.x, 0, t * n) };
            let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
            self.ops
                .rms_norm(stream, &x, &self.output_norm, &mut normed, t, n, eps)
                .map_err(err)?;
        }
        let mut gathered = [0usize; MAX_RUNS];
        let mut masked = 0;
        for (a, at) in gathered.iter_mut().enumerate().take(lives) {
            let rows = rows_of(a, blocks) - 1;
            Cuda::copy(
                stream,
                &self.normed,
                (first[a] + 1) * n,
                &mut self.conv_out,
                masked * n,
                rows * n,
            )
            .map_err(err)?;
            *at = masked;
            masked += rows;
        }
        let rows = Input::new(Span::of(&self.conv_out, stream), n, copy);
        product(
            &model.gq,
            stream,
            &model.output,
            &rows,
            masked,
            Span::of(&self.logits, stream),
            vocab,
        )?;
        product(
            gq,
            stream,
            &self.selector_hidden,
            &rows,
            masked,
            Span::of(&self.selector_gate, stream),
            rank,
        )?;
        model
            .k
            .top_k(
                stream,
                Span::of(&self.logits, stream),
                masked,
                vocab,
                top_k,
                Span::of(&self.top_scratch, stream),
                Span::of(&self.top_ids, stream),
                Some(Span::of(&self.top_values, stream)),
            )
            .map_err(err)?;
        Cuda::copy_to_host(stream, &self.top_ids, 0, &mut self.host_ids).map_err(err)?;
        Cuda::copy_to_host(stream, &self.top_values, 0, &mut self.host_values).map_err(err)?;
        Cuda::copy_to_host(stream, &self.selector_gate, 0, &mut self.host_gate).map_err(err)?;
        Cuda::synchronize(stream).map_err(err)?;

        // Each block's selector walk: a candidate's logit and its pairing
        // with the token chosen before it.
        let table = |name: &str| {
            self.file
                .tensor_bytes(name)
                .ok_or_else(|| err(format!("the drafter has no {name}")))
        };
        let (prev, next) = (
            table("selector_predecessor.weight")?,
            table("selector_successor.weight")?,
        );
        for (a, &b) in live.iter().enumerate() {
            let rows = blocks[b].n_draft;
            let (from, to) = (gathered[a], gathered[a] + rows);
            self.host_candidates.clear();
            self.host_candidates.extend(
                self.host_ids[from * top_k..to * top_k]
                    .iter()
                    .map(|&id| id as u32),
            );
            self.picked.clear();
            llmcuda_kernels::dflash2::select(
                blocks[b].id_last as u32,
                &self.host_candidates,
                &self.host_values[from * top_k..to * top_k],
                &self.host_gate[from * rank..to * rank],
                top_k,
                rank,
                &mut |token, into| selector_row(prev, token, into),
                &mut |token, into| selector_row(next, token, into),
                p_min,
                &mut self.picked,
            );
            outs[b].extend(self.picked.iter().map(|&token| token as i32));
        }
        Ok(())
    }
}
