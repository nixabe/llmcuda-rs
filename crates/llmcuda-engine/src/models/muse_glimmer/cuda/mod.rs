//! `muse-glimmer` (Muse Glimmer 1.5) on one CUDA device: the weights, a
//! sequence's caches, and the passes that advance it.
//!
//! The model is dense and attention-only: three sliding-window layers in
//! four (window 2048, rotary) and a full-attention layer in four (no
//! position embedding), each with a sigmoid output gate on attention and
//! sandwich norms around both branches; the embedding is normalized, and
//! the logits are scaled and soft-capped. `docs/MODEL.md` has the delta from
//! the Qwen family. The CPU reference is `llmcuda_kernels::muse`, and
//! `tests/muse_forward.rs` gates this forward against llama.cpp's.
//!
//! **Caches.** A sequence holds, a full layer, a linear key and value cache
//! of its whole length, and, a sliding layer, a ring of
//! [`MuseConfig::ring_rows`] slots: the window and the widest pass, so the
//! rows a pass appends never overwrite a key one of its own rows reads.
//! Nothing else is carried from a position to the next, so a
//! [`MuseCheckpoint`] — what resuming at a position needs — is the rings'
//! last window and nothing of the linear caches, whose later rows are
//! simply written again.
//!
//! **Passes.** One [`MusePass`] holds the scratch of the widest prefill
//! piece ([`SERVING_PASS_ROWS`]) and of the widest decode batch
//! ([`MAX_BATCHED_DECODES`]); every kernel takes its row count, so nothing
//! is built per width. A prefill piece is one sequence's rows, its
//! contractions on the fp16 tensor-core GEMM over the matrices' bytes. A
//! decode step is one row a sequence, its contractions on the integer
//! GEMV, whose result for a row does not depend on the rows beside it — so
//! a request generates the same tokens batched as alone.
//!
//! **Formats.** A matrix is Q4_K as the file stores it or IQ4_XS, its
//! indices put in sequence order at load (`Matrix`); the matrices stacked
//! into one share a format. The embedding is Q4_K.
//!
//! Nothing is allocated on a pass: a sequence's caches at admission, and
//! decode attention's split workspace there too when the sequence is
//! deeper than any before it ([`MusePass::reserve`]).

pub mod dflash2;
pub(crate) mod images;
mod library;
pub mod vision;

#[path = "../save.rs"]
mod save;
#[path = "../serve.rs"]
pub mod serve;

use std::sync::Arc;

use crate::device::cuda as device;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hgemm::{HalfWeight, HgemmKernels, IQ4_XS_BYTES, iq4xs_sequential};
use llmcuda_cuda::kernels::muse::{
    Act22, AttnShape, GEMV_MAX_ROWS, Gate, HEAD_DIM, MMA_MAX_ROWS, MuseKernels, MuseWeight,
    QkShape, QkvLayout, decode_splits, decode_workspace, prefill_workspace,
};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::config::KvCacheTypes;
use llmcuda_model::{ModelConfig, MuseConfig};
use smallvec::SmallVec;

use super::{MuseError, Res, err};

/// Rows of the widest prefill piece.
pub const SERVING_PASS_ROWS: usize = MuseConfig::SERVING_PASS_ROWS as usize;
/// Most sequences one decode step advances together.
pub const MAX_BATCHED_DECODES: usize = GEMV_MAX_ROWS;
/// Most rows of a verify pass on the integer tensor cores
/// ([`MusePass::verify_many`]), which holds several sequences' drafts.
pub const MAX_VERIFY_ROWS: usize = MMA_MAX_ROWS;

/// Which product a pass of a few rows contracts on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Product {
    /// The `dp4a` GEMV, at most [`MAX_BATCHED_DECODES`] rows: the decode
    /// step's.
    Gemv,
    /// The integer tensor cores, at most [`MAX_VERIFY_ROWS`] rows.
    Mma,
}

impl Product {
    /// `out = act w^T` over `rows` rows, `w` `[n_rows][k]`.
    #[allow(clippy::too_many_arguments)]
    fn run(
        self,
        k: &MuseKernels,
        stream: &Arc<CudaStream>,
        w: &Matrix,
        act: &Act22,
        out: &mut CudaSlice<f32>,
        rows: usize,
        n_rows: usize,
        k_in: usize,
    ) -> Res<()> {
        match self {
            Self::Gemv => k.gemv(stream, w, act, out, rows, n_rows, k_in),
            Self::Mma => k.mma(stream, w, act, out, rows, n_rows, k_in),
        }
        .map_err(err)
    }
}

/// What [`MusePass::prefill`] shows the residual stream to after each
/// layer: the layer's index and the stream, `[rows][hidden]`.
pub type Tap<'a> = &'a mut dyn FnMut(usize, &CudaSlice<f32>) -> Result<(), MuseError>;

/// A matrix on the device: Q4_K as the file stores it, or IQ4_XS with its
/// indices in sequence order (`iq4xs_sequential`, at load).
pub(crate) struct Matrix {
    bytes: CudaSlice<u8>,
    iq4: bool,
}

impl Matrix {
    /// The matrix as the decode and verify products take it.
    pub(crate) fn weight(&self) -> MuseWeight<'_> {
        if self.iq4 {
            MuseWeight::Iq4Xs(&self.bytes)
        } else {
            MuseWeight::Q4K(&self.bytes)
        }
    }

    /// The matrix as `hgemm` takes it.
    fn half(&self) -> HalfWeight<'_> {
        if self.iq4 {
            HalfWeight::Iq4Xs { bytes: &self.bytes }
        } else {
            HalfWeight::Q4K { bytes: &self.bytes }
        }
    }

    /// Bytes on the device.
    fn len(&self) -> usize {
        self.bytes.len()
    }
}

impl<'a> From<&'a Matrix> for MuseWeight<'a> {
    fn from(m: &'a Matrix) -> Self {
        m.weight()
    }
}

/// One layer's weights. The attention projections are one matrix,
/// queries, gate, keys, values; the feed-forward's gate and up are another.
struct Layer {
    attn_norm: CudaSlice<f32>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    post_attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    post_ffw_norm: CudaSlice<f32>,
    qkvg: Matrix,
    o: Matrix,
    gate_up: Matrix,
    down: Matrix,
}

/// The model's weights on one device, and the kernels that run it.
pub struct MuseModel {
    config: ModelConfig,
    muse: MuseConfig,
    kernels: MuseKernels,
    hgemm: HgemmKernels,
    embed: CudaSlice<u8>,
    output: Matrix,
    output_norm: CudaSlice<f32>,
    layers: Vec<Layer>,
    hidden: usize,
    q_heads: usize,
    kv_heads: usize,
    ffn: usize,
    vocab: usize,
    weight_bytes: usize,
}

fn f32_tensor(
    stream: &Arc<CudaStream>,
    file: &GgufFile,
    name: &str,
    len: usize,
) -> Res<CudaSlice<f32>> {
    let info = file
        .tensor(name)
        .ok_or_else(|| err(format!("tensor {name} missing")))?;
    if info.ggml_type != GgmlType::F32 {
        return Err(err(format!("{name} is {:?}, not f32", info.ggml_type)));
    }
    let bytes = file
        .tensor_bytes(name)
        .ok_or_else(|| err(format!("tensor {name} has no data")))?;
    if bytes.len() != 4 * len {
        return Err(err(format!(
            "{name}: {} bytes, expected {}",
            bytes.len(),
            4 * len
        )));
    }
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    Cuda::upload(stream, &values).map_err(err)
}

/// Matrices `[rows][k]` of one format, Q4_K or IQ4_XS, stacked along their
/// rows into one. IQ4_XS is put in sequence order on the way.
fn stack(
    stream: &Arc<CudaStream>,
    file: &GgufFile,
    parts: &[(&str, usize)],
    k: usize,
) -> Res<Matrix> {
    let tensor = |name: &str| {
        file.tensor(name)
            .ok_or_else(|| err(format!("tensor {name} missing")))
    };
    let (first, _) = parts[0];
    let format = tensor(first)?.ggml_type;
    let (iq4, block) = match format {
        GgmlType::Q4K => (false, 144),
        GgmlType::Iq4Xs => (true, IQ4_XS_BYTES),
        other => {
            return Err(err(format!(
                "{first} is {other:?}; this forward reads Q4_K and IQ4_XS matrices only"
            )));
        }
    };
    let row_bytes = k / 256 * block;
    let total: usize = parts.iter().map(|&(_, rows)| rows * row_bytes).sum();
    // SAFETY: every byte is written by the copies below before any read.
    let mut out = unsafe { Cuda::alloc_uninit::<u8>(stream, total) }.map_err(err)?;
    let mut at = 0;
    let mut sequential = Vec::new();
    for &(name, rows) in parts {
        let got = tensor(name)?.ggml_type;
        if got != format {
            return Err(err(format!(
                "{name} is {got:?} where {first} is {format:?}; the matrices stacked with it \
                 must share its format"
            )));
        }
        let bytes = file
            .tensor_bytes(name)
            .ok_or_else(|| err(format!("tensor {name} has no data")))?;
        if bytes.len() != rows * row_bytes {
            return Err(err(format!(
                "{name}: {} bytes, expected {} rows of {row_bytes}",
                bytes.len(),
                rows
            )));
        }
        if iq4 {
            sequential.clear();
            sequential.extend_from_slice(bytes);
            iq4xs_sequential(&mut sequential);
            Cuda::copy_from_host(stream, &sequential, &mut out, at).map_err(err)?;
        } else {
            Cuda::copy_from_host(stream, bytes, &mut out, at).map_err(err)?;
        }
        at += bytes.len();
    }
    Ok(Matrix { bytes: out, iq4 })
}

/// [`stack`] for a reader of Q4_K only, such as the drafter's.
fn q4k_stack(
    stream: &Arc<CudaStream>,
    file: &GgufFile,
    parts: &[(&str, usize)],
    k: usize,
) -> Res<CudaSlice<u8>> {
    let m = stack(stream, file, parts, k)?;
    if m.iq4 {
        return Err(err(format!(
            "{} is IQ4_XS; this reader takes Q4_K only",
            parts[0].0
        )));
    }
    Ok(m.bytes)
}

impl MuseModel {
    /// Read the model's weights onto the device `stream` is on.
    pub fn load(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, file: &GgufFile) -> Res<Self> {
        let config = ModelConfig::from_gguf(file).map_err(err)?;
        let muse = config
            .get::<llmcuda_model::MuseConfig>()
            .copied()
            .ok_or_else(|| err("the file is not muse-glimmer"))?;
        let hidden = config.hidden_size as usize;
        let q_heads = config.attention.q_heads as usize;
        let kv_heads = config.attention.kv_heads as usize;
        let head_dim = config.attention.head_dim as usize;
        let ffn = config
            .ffn
            .dense()
            .ok_or_else(|| err("no dense FFN"))?
            .intermediate as usize;
        let vocab = config.vocab_size as usize;
        if head_dim != HEAD_DIM {
            return Err(err(format!(
                "head_dim {head_dim}; the kernels are built for {HEAD_DIM}"
            )));
        }
        let kernels = MuseKernels::new(ctx).map_err(err)?;
        let hgemm = HgemmKernels::new(ctx).map_err(err)?;
        let q_rows = q_heads * head_dim;
        let kv_rows = kv_heads * head_dim;
        let mut layers = Vec::with_capacity(config.num_layers as usize);
        for l in 0..config.num_layers as usize {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            layers.push(Layer {
                attn_norm: f32_tensor(stream, file, &n("attn_norm"), hidden)?,
                q_norm: f32_tensor(stream, file, &n("attn_q_norm"), head_dim)?,
                k_norm: f32_tensor(stream, file, &n("attn_k_norm"), head_dim)?,
                post_attn_norm: f32_tensor(stream, file, &n("post_attention_norm"), hidden)?,
                ffn_norm: f32_tensor(stream, file, &n("ffn_norm"), hidden)?,
                post_ffw_norm: f32_tensor(stream, file, &n("post_ffw_norm"), hidden)?,
                qkvg: stack(
                    stream,
                    file,
                    &[
                        (&n("attn_q"), q_rows),
                        (&n("attn_gate"), q_rows),
                        (&n("attn_k"), kv_rows),
                        (&n("attn_v"), kv_rows),
                    ],
                    hidden,
                )?,
                o: stack(stream, file, &[(&n("attn_output"), hidden)], q_rows)?,
                gate_up: stack(
                    stream,
                    file,
                    &[(&n("ffn_gate"), ffn), (&n("ffn_up"), ffn)],
                    hidden,
                )?,
                down: stack(stream, file, &[(&n("ffn_down"), hidden)], ffn)?,
            });
        }
        let embed = q4k_stack(stream, file, &[("token_embd.weight", vocab)], hidden)?;
        let output = stack(stream, file, &[("output.weight", vocab)], hidden)?;
        let output_norm = f32_tensor(stream, file, "output_norm.weight", hidden)?;
        let weight_bytes = embed.len()
            + output.len()
            + layers
                .iter()
                .map(|l| l.qkvg.len() + l.o.len() + l.gate_up.len() + l.down.len())
                .sum::<usize>();
        Ok(Self {
            config,
            muse,
            kernels,
            hgemm,
            embed,
            output,
            output_norm,
            layers,
            hidden,
            q_heads,
            kv_heads,
            ffn,
            vocab,
            weight_bytes,
        })
    }

    /// The configuration the file describes.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Whether this forward keeps caches in `kv`: binary16 only, a q8_0
    /// cache refused.
    pub fn check_kv_cache(kv: KvCacheTypes) -> Res<()> {
        if kv.is_quantized() {
            return Err(err("a q8_0 cache; this forward's caches are f16"));
        }
        Ok(())
    }

    /// Hold the caches of every sequence made from here on in `kv`, as
    /// [`Self::check_kv_cache`] allows: binary16, as they are.
    pub fn set_kv_cache(&mut self, kv: KvCacheTypes) -> Res<()> {
        Self::check_kv_cache(kv)
    }

    /// Bytes of the matrices on the device.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Vocabulary rows of the head.
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    fn layer_count(&self) -> usize {
        self.layers.len()
    }

    fn kv_row(&self) -> usize {
        self.kv_heads * HEAD_DIM
    }

    /// Floats a row of the fused attention projection.
    fn qkvg_rows(&self) -> usize {
        2 * self.q_heads * HEAD_DIM + 2 * self.kv_row()
    }

    fn layout(&self) -> QkvLayout {
        let q = self.q_heads * HEAD_DIM;
        QkvLayout {
            stride: self.qkvg_rows(),
            q: 0,
            k: 2 * q,
            v: 2 * q + self.kv_row(),
        }
    }

    fn gate_offset(&self) -> usize {
        self.q_heads * HEAD_DIM
    }

    fn mask(&self, layer: usize) -> i32 {
        if self.muse.is_sliding(layer as u32) {
            self.muse.ring_rows() as i32 - 1
        } else {
            -1
        }
    }

    fn attn_shape(&self, layer: usize) -> AttnShape {
        AttnShape {
            q_heads: self.q_heads,
            kv_heads: self.kv_heads,
            window: if self.muse.is_sliding(layer as u32) {
                self.muse.sliding_window as usize
            } else {
                0
            },
            mask: self.mask(layer),
            scale: 1.0 / (HEAD_DIM as f32).sqrt(),
        }
    }

    fn qk_shape(&self, layer: usize) -> QkShape {
        QkShape {
            q_heads: self.q_heads,
            kv_heads: self.kv_heads,
            rope: self.muse.is_sliding(layer as u32),
            base: self.muse.rope_base(),
            eps: self.muse.rms_eps(),
            mask: self.mask(layer),
        }
    }

    /// Positions a sequence can read past a point and still go back to it
    /// with its rings as they stand: the ring less the window.
    pub fn ring_slack(&self) -> usize {
        (self.muse.ring_rows() - self.muse.sliding_window) as usize
    }

    /// Floats a [`MuseCheckpoint`] holds: each sliding layer's window of
    /// keys and values.
    pub fn checkpoint_halves(&self) -> usize {
        let sliding = self.muse.sliding_count(self.layer_count() as u32) as usize;
        sliding * 2 * self.muse.sliding_window as usize * self.kv_row()
    }
}

/// One sequence's caches and how far it has read.
pub struct MuseState {
    position: usize,
    /// One past the furthest position a pass has written: past
    /// [`Self::position`] after a verify pass whose last rows were not
    /// kept ([`MusePass::verify`]), whose keys sit in the rings over older
    /// positions.
    written: usize,
    max_seq: usize,
    /// A layer's key and value caches: a ring on a sliding layer, the whole
    /// length on a full one.
    caches: Vec<(CudaSlice<u16>, CudaSlice<u16>)>,
}

impl MuseState {
    /// Caches for a sequence of at most `max_seq` positions.
    pub fn new(stream: &Arc<CudaStream>, model: &MuseModel, max_seq: usize) -> Res<Self> {
        let row = model.kv_row();
        let ring = model.muse.ring_rows() as usize;
        let mut caches = Vec::with_capacity(model.layer_count());
        for layer in 0..model.layer_count() {
            let slots = if model.muse.is_sliding(layer as u32) {
                ring
            } else {
                max_seq.max(1)
            };
            caches.push((
                Cuda::alloc_zeros::<u16>(stream, slots * row).map_err(err)?,
                Cuda::alloc_zeros::<u16>(stream, slots * row).map_err(err)?,
            ));
        }
        Ok(Self {
            position: 0,
            written: 0,
            max_seq,
            caches,
        })
    }

    /// Positions consumed.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The most positions this sequence holds.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Device bytes of the caches.
    pub fn bytes(&self) -> usize {
        self.caches
            .iter()
            .map(|(k, v)| 2 * (k.len() + v.len()))
            .sum()
    }

    /// Start over at position 0, keeping the caches.
    pub fn reset(&mut self) {
        self.position = 0;
        self.written = 0;
    }

    /// `n` positions read.
    fn advance(&mut self, n: usize) {
        self.position += n;
        self.written = self.written.max(self.position);
    }

    /// Claim the first `position` tokens are cached without computing
    /// them: the caches hold whatever they held. What a step costs at a
    /// depth does not depend on the keys' values, so a benchmark can
    /// measure a step half a million positions deep without prefilling to
    /// it. Never for serving. `false`, and nothing changed, past
    /// [`Self::max_seq`].
    pub fn assume_position(&mut self, position: usize) -> bool {
        if position > self.max_seq {
            return false;
        }
        self.position = position;
        self.written = position;
        true
    }
}

/// What resuming a sequence at a position needs: each sliding layer's last
/// window of keys and values, in host memory. Allocated once and written
/// over each time it is given a new position.
pub struct MuseCheckpoint {
    position: usize,
    halves: Vec<u16>,
}

impl MuseCheckpoint {
    /// Room for one position of one of `model`'s sequences.
    pub fn new(model: &MuseModel) -> Self {
        Self {
            position: 0,
            halves: vec![0; model.checkpoint_halves()],
        }
    }

    /// The position this resumes at.
    pub fn position(&self) -> usize {
        self.position
    }
}

/// The ring runs holding positions `[at - w, at)`: one, or two where they
/// wrap. `(first slot, slots)`.
fn ring_runs(at: usize, w: usize, ring: usize) -> [(usize, usize); 2] {
    let start = (at - w) % ring;
    if start + w <= ring {
        [(start, w), (0, 0)]
    } else {
        [(start, ring - start), (0, w - (ring - start))]
    }
}

impl MuseState {
    /// Copy what resuming at this state's position needs into `into`.
    pub fn save(
        &self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        into: &mut MuseCheckpoint,
    ) -> Res<()> {
        let row = model.kv_row();
        let w = (model.muse.sliding_window as usize).min(self.position);
        let ring = model.muse.ring_rows() as usize;
        let per = model.muse.sliding_window as usize * row;
        let mut at = 0;
        for (layer, (k, v)) in self.caches.iter().enumerate() {
            if !model.muse.is_sliding(layer as u32) {
                continue;
            }
            for cache in [k, v] {
                let mut o = at;
                for (slot, n) in ring_runs(self.position, w, ring) {
                    if n > 0 {
                        Cuda::copy_to_host(
                            stream,
                            cache,
                            slot * row,
                            &mut into.halves[o..o + n * row],
                        )
                        .map_err(err)?;
                        o += n * row;
                    }
                }
                at += per;
            }
        }
        into.position = self.position;
        Ok(())
    }

    /// Go back to the position `to` was saved at, from this state or one that
    /// held the same tokens up to there. The linear caches keep every row
    /// before it; the rings get their window back.
    pub fn rewind(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        to: &MuseCheckpoint,
    ) -> Res<()> {
        if to.position > self.max_seq {
            return Err(err(format!(
                "a checkpoint at {} for a sequence of {}",
                to.position, self.max_seq
            )));
        }
        let row = model.kv_row();
        let w = (model.muse.sliding_window as usize).min(to.position);
        let ring = model.muse.ring_rows() as usize;
        let per = model.muse.sliding_window as usize * row;
        let mut at = 0;
        for (layer, (k, v)) in self.caches.iter_mut().enumerate() {
            if !model.muse.is_sliding(layer as u32) {
                continue;
            }
            for cache in [k, v] {
                let mut o = at;
                for (slot, n) in ring_runs(to.position, w, ring) {
                    if n > 0 {
                        Cuda::copy_from_host(stream, &to.halves[o..o + n * row], cache, slot * row)
                            .map_err(err)?;
                        o += n * row;
                    }
                }
                at += per;
            }
        }
        self.position = to.position;
        self.written = to.position;
        Ok(())
    }

    /// Go back to `position` with no checkpoint: possible while the rings
    /// still hold the window before it, which is when no pass has written
    /// more than `ring - window` positions past it.
    pub fn rewind_in_place(&mut self, model: &MuseModel, position: usize) -> bool {
        let slack = model.ring_slack();
        if position > self.position || self.written - position > slack {
            return false;
        }
        self.position = position;
        true
    }
}

/// Scratch for a pass: the widest prefill piece and the widest decode batch.
pub struct MusePass {
    width: usize,
    /// Rows of a decode or verify pass: segments of the cache table.
    rows: usize,
    h: CudaSlice<f32>,
    x16: CudaSlice<u16>,
    x32: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    q16: CudaSlice<u16>,
    a16: CudaSlice<u16>,
    o: CudaSlice<f32>,
    gu: CudaSlice<f32>,
    act16: CudaSlice<u16>,
    /// The decode GEMV's activations, quantized.
    act: Act22,
    hg_ws: CudaSlice<f32>,
    /// The projections of a piece of [`library::MIN_ROWS`] rows or more.
    lib: Option<library::LibraryGemm>,
    attn_ws: CudaSlice<f32>,
    attn_splits: usize,
    /// Prefill attention's runs' parts (`MuseKernels::prefill_runs`).
    attn_runs: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    ids: CudaSlice<i32>,
    tokens: CudaSlice<i32>,
    table: CudaSlice<u64>,
    seg: CudaSlice<i32>,
    positions: CudaSlice<i32>,
    host_table: Vec<u64>,
    host_seg: Vec<i32>,
    host_ids: Vec<i32>,
    /// A norm weight of ones: the embedding's norm has none.
    ones: CudaSlice<f32>,
}

/// Rows a prefill piece takes in place of token embeddings: an image's or
/// a video's, as the vision encoder made them. Rows `row .. row + count`
/// of the piece become `src`'s rows from `src_row`, each normalized as a
/// token's embedding is (llama.cpp's `embd_norm` follows its embedding
/// input, whether looked up or given).
#[derive(Clone, Copy)]
pub struct EmbedRows<'a> {
    /// First row of the piece.
    pub row: usize,
    /// Rows.
    pub count: usize,
    /// `[..][hidden]` fp32 rows.
    pub src: &'a CudaSlice<f32>,
    /// First row of `src` taken.
    pub src_row: usize,
}

/// `out[t][..rows] = x[t] w^T` for a prefill piece of `n` rows, `w`
/// `[rows][k]` stacked as `parts` matrices: through the library when the
/// pass has it and the piece is wide enough (`library`), else `hgemm`.
#[allow(clippy::too_many_arguments)]
fn project(
    stream: &Arc<CudaStream>,
    hg: &HgemmKernels,
    kernels: &MuseKernels,
    lib: &mut Option<library::LibraryGemm>,
    hg_ws: &mut CudaSlice<f32>,
    (w, parts): (&Matrix, usize),
    x: &CudaSlice<u16>,
    out: &mut CudaSlice<f32>,
    n: usize,
    rows: usize,
    k: usize,
) -> Res<()> {
    match lib {
        Some(lib) if n >= library::MIN_ROWS => {
            lib.project(stream, kernels, w.weight(), parts, x, out, n, rows, k)
        }
        _ => hg
            .gemm(
                stream,
                w.half(),
                x,
                out,
                Some(hg_ws),
                n,
                rows,
                k,
                rows,
                false,
            )
            .map_err(err),
    }
}

impl MusePass {
    /// Scratch for prefill pieces of up to `width` rows and decode batches
    /// of up to [`MAX_BATCHED_DECODES`] sequences of up to `max_seq`.
    pub fn new(
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        width: usize,
        max_seq: usize,
    ) -> Res<Self> {
        Self::with_rows(stream, model, width, max_seq, MAX_BATCHED_DECODES)
    }

    /// As [`Self::new`], with room for `rows` rows a decode or verify pass,
    /// from [`MAX_BATCHED_DECODES`] to [`MAX_VERIFY_ROWS`]: what
    /// [`Self::verify_many`] takes past the decode step's.
    pub fn with_rows(
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        width: usize,
        max_seq: usize,
        rows: usize,
    ) -> Res<Self> {
        if width == 0 || width > SERVING_PASS_ROWS {
            return Err(err(format!(
                "a pass of {width} rows; the rings are made for at most {SERVING_PASS_ROWS}"
            )));
        }
        if !(MAX_BATCHED_DECODES..=MAX_VERIFY_ROWS).contains(&rows) {
            return Err(err(format!(
                "decode passes of {rows} rows; from {MAX_BATCHED_DECODES} to {MAX_VERIFY_ROWS}"
            )));
        }
        let (hd, q, ffn) = (model.hidden, model.q_heads * HEAD_DIM, model.ffn);
        let b = rows;
        let wide = width.max(b);
        let a = |n: usize| Cuda::alloc_zeros::<f32>(stream, n.max(1)).map_err(err);
        let a16 = |n: usize| Cuda::alloc_zeros::<u16>(stream, n.max(1)).map_err(err);
        let hg = &model.hgemm;
        let hg_ws = [
            hg.workspace_elems(width, model.qkvg_rows(), hd),
            hg.workspace_elems(width, hd, q),
            hg.workspace_elems(width, 2 * ffn, hd),
            hg.workspace_elems(width, hd, ffn),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let splits = decode_splits(max_seq.max(1));
        let segments = rows;
        Ok(Self {
            width,
            rows,
            h: a(wide * hd)?,
            x16: a16(width * hd)?,
            x32: a(b * hd)?,
            qkv: a(wide * model.qkvg_rows())?,
            q16: a16(wide * q)?,
            a16: a16(width * q)?,
            o: a(wide * hd)?,
            gu: a(wide * 2 * ffn)?,
            act16: a16(width * ffn)?,
            act: Act22::new(stream, b * hd.max(q).max(ffn)).map_err(err)?,
            hg_ws: a(hg_ws)?,
            lib: library::LibraryGemm::new(
                stream,
                width,
                &[
                    (model.qkvg_rows(), hd, 1),
                    (hd, q, 1),
                    (2 * ffn, hd, 2),
                    (hd, ffn, 1),
                ],
            )?,
            attn_ws: a(decode_workspace(b, model.kv_heads, splits))?,
            attn_splits: splits,
            attn_runs: a(prefill_workspace(width, model.q_heads))?,
            logits: a(b * model.vocab)?,
            ids: Cuda::alloc_zeros::<i32>(stream, b).map_err(err)?,
            tokens: Cuda::alloc_zeros::<i32>(stream, wide).map_err(err)?,
            table: Cuda::alloc_zeros::<u64>(stream, model.layer_count() * segments * 2)
                .map_err(err)?,
            seg: Cuda::alloc_zeros::<i32>(stream, 2 * segments).map_err(err)?,
            positions: Cuda::alloc_zeros::<i32>(stream, segments).map_err(err)?,
            host_table: vec![0; model.layer_count() * segments * 2],
            host_seg: Vec::with_capacity(2 * segments),
            host_ids: vec![0; b],
            ones: Cuda::upload(stream, &vec![1.0f32; hd]).map_err(err)?,
        })
    }

    /// Rows of the widest prefill piece.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The same pass with every projection through `hgemm`, at every width,
    /// and the library's scratch given back: what the library route is
    /// held to.
    pub fn without_library(mut self) -> Self {
        self.lib = None;
        self
    }

    /// Make room for decode attention over sequences of up to `max_seq`:
    /// the one allocation a deeper request can cause, at its admission.
    pub fn reserve(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        max_seq: usize,
    ) -> Res<()> {
        let splits = decode_splits(max_seq.max(1));
        if splits > self.attn_splits {
            self.attn_ws = Cuda::alloc_zeros::<f32>(
                stream,
                decode_workspace(self.rows, model.kv_heads, splits),
            )
            .map_err(err)?;
            self.attn_splits = splits;
        }
        Ok(())
    }

    /// The logits of the last pass: one row after a prefill piece, a row a
    /// sequence after a decode step. Scaled and soft-capped.
    pub fn logits(&self) -> &CudaSlice<f32> {
        &self.logits
    }

    /// Fill the cache table for `states` (segment `i` is `states[i]`).
    fn table(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        states: &[&MuseState],
    ) -> Res<()> {
        let segments = self.rows;
        for (layer, _) in model.layers.iter().enumerate() {
            for (s, state) in states.iter().enumerate() {
                let (k, v) = &state.caches[layer];
                let at = (layer * segments + s) * 2;
                self.host_table[at] = Cuda::address(k, stream).raw();
                self.host_table[at + 1] = Cuda::address(v, stream).raw();
            }
        }
        Cuda::copy_from_host(stream, &self.host_table, &mut self.table, 0).map_err(err)
    }

    /// Run `tokens` through `state` as one prefill piece; with `logits`, the
    /// last row's logits into [`Self::logits`]. `tap`, if given, sees the
    /// residual stream after each layer.
    pub fn prefill(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        state: &mut MuseState,
        tokens: &[u32],
        logits: bool,
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        self.prefill_with_rows(stream, model, state, tokens, &[], logits, tap)
    }

    /// [`Self::prefill`] with some rows' embeddings given rather than
    /// looked up: see [`EmbedRows`]. Those rows' tokens are still read, and
    /// must be inside the vocabulary.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_with_rows(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        state: &mut MuseState,
        tokens: &[u32],
        given: &[EmbedRows<'_>],
        logits: bool,
        mut tap: Option<Tap<'_>>,
    ) -> Res<()> {
        let n = tokens.len();
        if n == 0 {
            return Ok(());
        }
        if n > self.width {
            return Err(err(format!(
                "a piece of {n} rows in a pass of {}",
                self.width
            )));
        }
        if state.position + n > state.max_seq {
            return Err(err(format!(
                "{} positions past a sequence of {}",
                state.position + n,
                state.max_seq
            )));
        }
        let first = state.position;
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        Cuda::copy_from_host(stream, &ids, &mut self.tokens, 0).map_err(err)?;
        self.table(stream, model, &[&*state])?;
        self.host_seg.clear();
        self.host_seg.extend([0, first as i32]);
        Cuda::copy_from_host(stream, &self.host_seg, &mut self.seg, 0).map_err(err)?;

        let k = &model.kernels;
        let (hd, q, ffn) = (model.hidden, model.q_heads * HEAD_DIM, model.ffn);
        let eps = model.muse.rms_eps();
        let post_eps = MuseConfig::POST_NORM_EPS;
        let segments = self.rows;
        k.embed(stream, &model.embed, &self.tokens, &mut self.h, n, hd, eps)
            .map_err(err)?;
        for rows in given {
            if rows.row + rows.count > n || (rows.src_row + rows.count) * hd > rows.src.len() {
                return Err(err(format!(
                    "given rows {}..{} of a piece of {n}, from row {} of {}",
                    rows.row,
                    rows.row + rows.count,
                    rows.src_row,
                    rows.src.len() / hd
                )));
            }
            // SAFETY: both views lie inside their buffers, checked above,
            // and are used only by the launch below, ordered on `stream`
            // while both buffers are borrowed.
            let (src, mut dst) = unsafe {
                (
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        rows.src,
                        rows.src_row * hd,
                        rows.count * hd,
                    ),
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &self.h,
                        rows.row * hd,
                        rows.count * hd,
                    ),
                )
            };
            k.norm(
                stream,
                &src,
                &self.ones,
                None,
                Some(&mut dst),
                rows.count,
                hd,
                eps,
            )
            .map_err(err)?;
        }
        k.norm(
            stream,
            &self.h,
            &model.layers[0].attn_norm,
            Some(&mut self.x16),
            None,
            n,
            hd,
            eps,
        )
        .map_err(err)?;
        let last_layer = model.layers.len() - 1;
        for (li, layer) in model.layers.iter().enumerate() {
            let hg = &model.hgemm;
            project(
                stream,
                hg,
                k,
                &mut self.lib,
                &mut self.hg_ws,
                (&layer.qkvg, 1),
                &self.x16,
                &mut self.qkv,
                n,
                model.qkvg_rows(),
                hd,
            )?;
            // SAFETY: the table's segment 0 is `state`'s caches, made for
            // `max_seq` positions (linear) or the ring, and every position
            // here is below `max_seq`, checked above.
            unsafe {
                k.qk(
                    stream,
                    &self.qkv,
                    model.layout(),
                    &layer.q_norm,
                    &layer.k_norm,
                    &mut self.q16,
                    &self.table,
                    li,
                    segments,
                    &self.seg,
                    1,
                    n,
                    model.qk_shape(li),
                )
            }
            .map_err(err)?;
            let (kc, vc) = &state.caches[li];
            let (ka, va) = (Cuda::address(kc, stream), Cuda::address(vc, stream));
            let shape = model.attn_shape(li);
            let runs = k.prefill_runs(n, first, shape);
            // SAFETY: `kc`/`vc` are this layer's caches, holding every
            // position up to `first + n - 1` the window reaches.
            unsafe {
                k.attn_prefill(
                    stream,
                    &self.q16,
                    ka,
                    va,
                    Some(Gate {
                        buf: &self.qkv,
                        stride: model.qkvg_rows(),
                        offset: model.gate_offset(),
                    }),
                    Some(&mut self.a16),
                    None,
                    (runs > 1).then_some((&mut self.attn_runs, runs)),
                    n,
                    first,
                    shape,
                )
            }
            .map_err(err)?;
            project(
                stream,
                hg,
                k,
                &mut self.lib,
                &mut self.hg_ws,
                (&layer.o, 1),
                &self.a16,
                &mut self.o,
                n,
                hd,
                q,
            )?;
            k.post(
                stream,
                &mut self.h,
                &self.o,
                &layer.post_attn_norm,
                post_eps,
                Some((&layer.ffn_norm, eps)),
                Some(&mut self.x16),
                None,
                n,
                hd,
            )
            .map_err(err)?;
            project(
                stream,
                hg,
                k,
                &mut self.lib,
                &mut self.hg_ws,
                (&layer.gate_up, 2),
                &self.x16,
                &mut self.gu,
                n,
                2 * ffn,
                hd,
            )?;
            k.swiglu(stream, &self.gu, Some(&mut self.act16), None, None, n, ffn)
                .map_err(err)?;
            project(
                stream,
                hg,
                k,
                &mut self.lib,
                &mut self.hg_ws,
                (&layer.down, 1),
                &self.act16,
                &mut self.o,
                n,
                hd,
                ffn,
            )?;
            if li < last_layer {
                k.post(
                    stream,
                    &mut self.h,
                    &self.o,
                    &layer.post_ffw_norm,
                    post_eps,
                    Some((&model.layers[li + 1].attn_norm, eps)),
                    Some(&mut self.x16),
                    None,
                    n,
                    hd,
                )
                .map_err(err)?;
            } else {
                // The output norm, fp32, into the projection's scratch.
                k.post(
                    stream,
                    &mut self.h,
                    &self.o,
                    &layer.post_ffw_norm,
                    post_eps,
                    Some((&model.output_norm, eps)),
                    None,
                    Some(&mut self.qkv),
                    n,
                    hd,
                )
                .map_err(err)?;
            }
            if let Some(tap) = tap.as_mut() {
                tap(li, &self.h)?;
            }
        }
        state.advance(n);
        if logits {
            Cuda::copy(stream, &self.qkv, (n - 1) * hd, &mut self.x32, 0, hd).map_err(err)?;
            model
                .kernels
                .quantize(stream, &self.x32, &mut self.act, 1, hd)
                .map_err(err)?;
            self.head(stream, model, 1, Product::Gemv)?;
        }
        Ok(())
    }

    /// The head over the first `rows` rows of the planes: logits, scaled
    /// and capped.
    fn head(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        rows: usize,
        product: Product,
    ) -> Res<()> {
        let k = &model.kernels;
        product.run(
            k,
            stream,
            &model.output,
            &self.act,
            &mut self.logits,
            rows,
            model.vocab,
            model.hidden,
        )?;
        k.cap(
            stream,
            &mut self.logits,
            rows * model.vocab,
            model.muse.logit_scale(),
            model.muse.softcap(),
        )
        .map_err(err)
    }

    /// One decode step: `tokens[i]` is the next token of `states[i]`, each
    /// a different sequence. Leaves a row of logits a sequence.
    pub fn decode(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        states: &mut [&mut MuseState],
        tokens: &[u32],
    ) -> Res<()> {
        self.decode_tapped(stream, model, states, tokens, None)
    }

    /// [`Self::decode`], with `tap`, if given, shown the residual stream
    /// after each layer, a row a sequence: what keeps the drafters'
    /// contexts of sequences that step together without drafting.
    pub fn decode_tapped(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        states: &mut [&mut MuseState],
        tokens: &[u32],
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        let m = tokens.len();
        if m == 0 || m != states.len() || m > MAX_BATCHED_DECODES {
            return Err(err(format!(
                "a decode step of {m} tokens for {} sequences",
                states.len()
            )));
        }
        let mut positions = [0usize; MAX_BATCHED_DECODES];
        for (s, at) in states.iter().zip(&mut positions) {
            if s.position >= s.max_seq {
                return Err(err("a sequence at its last position"));
            }
            *at = s.position;
        }
        {
            let view: SmallVec<[&MuseState; MAX_BATCHED_DECODES]> =
                states.iter().map(|s| &**s).collect();
            self.table(stream, model, &view)?;
        }
        self.rows(stream, model, tokens, &positions[..m], tap, Product::Gemv)?;
        for s in states.iter_mut() {
            s.advance(1);
        }
        self.head(stream, model, m, Product::Gemv)
    }

    /// `tokens` at `state`'s next positions, a row each, by the decode
    /// step's arithmetic: every row's logits, scaled and capped, are the
    /// bits a decode step at its position gives — the verify pass of a
    /// speculative step, whose rows are a sequence's token and the drafts
    /// after it. At most [`MAX_BATCHED_DECODES`] rows.
    ///
    /// The state advances past every row; a caller that keeps fewer takes
    /// it back with [`MuseState::rewind_in_place`], which the rows written
    /// past the kept ones are inside the rings' slack for. `tap`, if given,
    /// sees the residual stream after each layer, a row a token.
    pub fn verify(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        state: &mut MuseState,
        tokens: &[u32],
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        let m = tokens.len();
        if m == 0 || m > MAX_BATCHED_DECODES {
            return Err(err(format!(
                "a verify pass of {m} rows; at most {MAX_BATCHED_DECODES}"
            )));
        }
        if state.position + m > state.max_seq {
            return Err(err(format!(
                "{} positions past a sequence of {}",
                state.position + m,
                state.max_seq
            )));
        }
        let mut positions = [0usize; MAX_BATCHED_DECODES];
        for (i, at) in positions.iter_mut().enumerate().take(m) {
            *at = state.position + i;
        }
        // Every row reads and writes the one sequence's caches; a row's
        // keys are written, every row's, before any row's attention reads.
        {
            let view: SmallVec<[&MuseState; MAX_BATCHED_DECODES]> =
                (0..m).map(|_| &*state).collect();
            self.table(stream, model, &view)?;
        }
        self.rows(stream, model, tokens, &positions[..m], tap, Product::Gemv)?;
        state.advance(m);
        self.head(stream, model, m, Product::Gemv)
    }

    /// Several sequences' rows in one pass on the integer tensor cores:
    /// `counts[i]` of `tokens`, in order, at `states[i]`'s next positions —
    /// the verify pass of several sequences' drafts at once. A row's
    /// logits, scaled and capped, are the bits a pass of this kind gives at
    /// its position whatever rows are beside it, and the keys it leaves are
    /// too; they are not the decode step's ([`Self::verify`]), whose
    /// products sum in another order. At most the pass's rows
    /// ([`Self::with_rows`]).
    ///
    /// Every state advances past its rows, and a caller that keeps fewer
    /// takes them back with [`MuseState::rewind_in_place`]. `tap`, if
    /// given, sees the residual stream after each layer, a row a token.
    pub fn verify_many(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        states: &mut [&mut MuseState],
        tokens: &[u32],
        counts: &[usize],
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        let m = tokens.len();
        if m == 0
            || m > self.rows
            || counts.len() != states.len()
            || counts.contains(&0)
            || counts.iter().sum::<usize>() != m
        {
            return Err(err(format!(
                "a verify pass of {m} rows in {} runs of {counts:?}; at most {}",
                states.len(),
                self.rows
            )));
        }
        let mut positions = [0usize; MAX_VERIFY_ROWS];
        let mut row = 0;
        for (s, &c) in states.iter().zip(counts) {
            if s.position + c > s.max_seq {
                return Err(err(format!(
                    "{} positions past a sequence of {}",
                    s.position + c,
                    s.max_seq
                )));
            }
            for j in 0..c {
                positions[row] = s.position + j;
                row += 1;
            }
        }
        // A segment a row, each its sequence's caches; every row's keys are
        // written before any row's attention reads.
        {
            let view: SmallVec<[&MuseState; MAX_VERIFY_ROWS]> = states
                .iter()
                .zip(counts)
                .flat_map(|(s, &c)| std::iter::repeat_n(&**s, c))
                .collect();
            self.table(stream, model, &view)?;
        }
        self.rows(stream, model, tokens, &positions[..m], tap, Product::Mma)?;
        for (s, &c) in states.iter_mut().zip(counts) {
            s.advance(c);
        }
        self.head(stream, model, m, Product::Mma)
    }

    /// The layers over `tokens`, row `i` at `positions[i]` of the caches
    /// the table's segment `i` names, contracted on `product`: the decode
    /// step's body. Leaves the output norm's planes for the head.
    fn rows(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        tokens: &[u32],
        positions: &[usize],
        mut tap: Option<Tap<'_>>,
        product: Product,
    ) -> Res<()> {
        let m = tokens.len();
        let most = match product {
            Product::Gemv => MAX_BATCHED_DECODES,
            Product::Mma => MAX_VERIFY_ROWS,
        };
        if m == 0 || m > most.min(self.rows) || positions.len() != m {
            return Err(err(format!(
                "{m} rows in a pass of {}",
                most.min(self.rows)
            )));
        }
        let deepest = positions.iter().map(|&p| p + 1).max().unwrap_or(1);
        let splits = decode_splits(deepest);
        if splits > self.attn_splits {
            return Err(err("a sequence deeper than the pass was reserved for"));
        }
        let mut ids = [0i32; MAX_VERIFY_ROWS];
        let mut at = [0i32; MAX_VERIFY_ROWS];
        for (i, (&t, &p)) in tokens.iter().zip(positions).enumerate() {
            ids[i] = t as i32;
            at[i] = p as i32;
        }
        Cuda::copy_from_host(stream, &ids[..m], &mut self.tokens, 0).map_err(err)?;
        self.host_seg.clear();
        for (i, &p) in at[..m].iter().enumerate() {
            self.host_seg.extend([i as i32, p]);
        }
        Cuda::copy_from_host(stream, &self.host_seg, &mut self.seg, 0).map_err(err)?;
        Cuda::copy_from_host(stream, &at[..m], &mut self.positions, 0).map_err(err)?;

        let k = &model.kernels;
        let (hd, q, ffn) = (model.hidden, model.q_heads * HEAD_DIM, model.ffn);
        let eps = model.muse.rms_eps();
        let post_eps = MuseConfig::POST_NORM_EPS;
        let segments = self.rows;
        k.embed(stream, &model.embed, &self.tokens, &mut self.h, m, hd, eps)
            .map_err(err)?;
        k.norm(
            stream,
            &self.h,
            &model.layers[0].attn_norm,
            None,
            Some(&mut self.x32),
            m,
            hd,
            eps,
        )
        .map_err(err)?;
        k.quantize(stream, &self.x32, &mut self.act, m, hd)
            .map_err(err)?;
        let last_layer = model.layers.len() - 1;
        for (li, layer) in model.layers.iter().enumerate() {
            product.run(
                k,
                stream,
                &layer.qkvg,
                &self.act,
                &mut self.qkv,
                m,
                model.qkvg_rows(),
                hd,
            )?;
            // SAFETY: segment `i` of the table is the caches row `i` reads,
            // and `positions[i]` is below their `max_seq`, as the callers
            // checked.
            unsafe {
                k.qk(
                    stream,
                    &self.qkv,
                    model.layout(),
                    &layer.q_norm,
                    &layer.k_norm,
                    &mut self.q16,
                    &self.table,
                    li,
                    segments,
                    &self.seg,
                    m,
                    m,
                    model.qk_shape(li),
                )
            }
            .map_err(err)?;
            let shape = model.attn_shape(li);
            let visible = |p: usize| {
                if shape.window > 0 {
                    (p + 1).min(shape.window)
                } else {
                    p + 1
                }
            };
            let max_splits = positions
                .iter()
                .map(|&p| decode_splits(visible(p)))
                .max()
                .unwrap_or(1);
            // SAFETY: as above; `positions` holds the positions `max_splits`
            // was computed from.
            unsafe {
                k.attn_decode(
                    stream,
                    &self.q16,
                    &self.table,
                    li,
                    segments,
                    &self.positions,
                    &mut self.attn_ws,
                    max_splits,
                    Some(Gate {
                        buf: &self.qkv,
                        stride: model.qkvg_rows(),
                        offset: model.gate_offset(),
                    }),
                    None,
                    None,
                    Some(&mut self.act),
                    m,
                    shape,
                )
            }
            .map_err(err)?;
            product.run(k, stream, &layer.o, &self.act, &mut self.o, m, hd, q)?;
            k.post(
                stream,
                &mut self.h,
                &self.o,
                &layer.post_attn_norm,
                post_eps,
                Some((&layer.ffn_norm, eps)),
                None,
                Some(&mut self.x32),
                m,
                hd,
            )
            .map_err(err)?;
            k.quantize(stream, &self.x32, &mut self.act, m, hd)
                .map_err(err)?;
            product.run(
                k,
                stream,
                &layer.gate_up,
                &self.act,
                &mut self.gu,
                m,
                2 * ffn,
                hd,
            )?;
            k.swiglu(stream, &self.gu, None, None, Some(&mut self.act), m, ffn)
                .map_err(err)?;
            product.run(k, stream, &layer.down, &self.act, &mut self.o, m, hd, ffn)?;
            let next = if li < last_layer {
                &model.layers[li + 1].attn_norm
            } else {
                &model.output_norm
            };
            k.post(
                stream,
                &mut self.h,
                &self.o,
                &layer.post_ffw_norm,
                post_eps,
                Some((next, eps)),
                None,
                Some(&mut self.x32),
                m,
                hd,
            )
            .map_err(err)?;
            k.quantize(stream, &self.x32, &mut self.act, m, hd)
                .map_err(err)?;
            if let Some(tap) = tap.as_mut() {
                tap(li, &self.h)?;
            }
        }
        Ok(())
    }

    /// The likeliest token of each of the first `rows` rows of logits.
    pub fn greedy(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        rows: usize,
    ) -> Res<&[i32]> {
        model
            .kernels
            .argmax(stream, &self.logits, rows, model.vocab, &mut self.ids)
            .map_err(err)?;
        Cuda::copy_to_host(stream, &self.ids, 0, &mut self.host_ids[..rows]).map_err(err)?;
        Ok(&self.host_ids[..rows])
    }
}
