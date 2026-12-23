//! `muse-glimmer` (Muse Glimmer 1.5) on the HIP backend: the weights, a
//! sequence's caches, and the passes that advance it.
//!
//! The same model, state and pass as the CUDA forward beside it
//! (`muse_glimmer/cuda`), with the same API, so that the serving runtime above both
//! (`muse/serve.rs`) runs unchanged on either. The arithmetic is the same
//! model's — `llmcuda_kernels::muse` is the reference both are held to —
//! but not the same bits: what differs is what the layers launch.
//!
//! **Products.** Every matrix stays in the file's own block layout and is
//! one `gq` product in its own format, the quants that fit a 16 GiB card
//! mixing IQ2_S, IQ3_XXS, IQ3_S and the K formats within a layer, so only
//! the attention's input projections are stacked at load, those of one
//! format that are neighbours. A pass of `MMA_MIN_COLUMNS` rows or more
//! contracts on the wave matrix multiply over its activations rounded to
//! binary16 (`GqKernels::matmul_mma`); a narrower one — a decode step — on
//! llama.cpp's integer vector dots over q8_1 activations
//! (`GqKernels::matmul_q8`). An input's copy is made once for all of its
//! products: the four attention projections of a layer read one, and so do
//! the feed-forward's gate and up.
//!
//! **Attention** is `gq::GqMuse`'s: a row is a query at its own position
//! against its own sequence's caches, which a table of device addresses
//! names, so a decode step's rows are any sequences', and a prefill piece's
//! rows are one sequence's. A row's keys are cut into spans by its position
//! alone ([`DECODE_SPANS`], [`prefill_spans`]), so its attention does not
//! depend on the rows beside it.
//!
//! **Caches.** As the CUDA forward's: a sliding layer's ring of
//! `MuseConfig::ring_rows` binary16 slots, a full layer's linear cache of
//! the sequence's whole length — binary16, or with [`MuseModel::set_kv_cache`]
//! q8_0 (136 bytes a head a position, 53% of binary16's), which is what lets
//! a quarter-million positions fit beside the weights on one card. The rings
//! stay binary16 whatever the full layers' format.
//!
//! **Memory.** The token embedding is read from the file's mapping and
//! dequantized on the host, a row a position: 0.7 GiB that never reaches
//! the card. Every other tensor is uploaded as the file holds it.
//!
//! **A row's bits are its own.** A decode row's attention reads its own
//! caches in spans cut by its own position, and a product of up to
//! [`MAX_VERIFY_ROWS`] rows gives each the bits it has alone, in the
//! formats the wide vector-dot product reads (`gq_wide.h`: Q4_K, Q5_K,
//! IQ3_XXS and IQ3_S, all of UD-IQ3_M). So a sequence decoded beside others
//! is the sequence decoded alone, and one drafted by DFlash2 ([`dflash2`])
//! the plain one (`tests/muse_steps.rs`). A file with matrices in other
//! formats keeps neither: their dots contract one column with more waves
//! than several, and drafted and plain may part at a near-tie. A prefill
//! piece of `MMA_MIN_COLUMNS` rows is another arithmetic in any file.
//!
//! Nothing is allocated on a pass: the scratch is made with the pass, a
//! sequence's caches at its admission.

pub mod dflash2;
pub(crate) mod images;
pub mod vision;

#[path = "../save.rs"]
mod save;
#[path = "../serve.rs"]
pub mod serve;

use std::cell::Cell;
use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_hip::Hip;
use llmcuda_hip::kernels::gq::{
    Activations, Format, GqKernels, GqMuse, MMA_ROWS, MUSE_HEAD, MUSE_MAX_GROUP, Matrix, MuseAttn,
    MuseRows, Span, Spans, WideFormats, muse_cache_row_bytes,
};
use llmcuda_hip::{HipBuffer, HipDevice, HipStream};
use llmcuda_kernels::quant;
use llmcuda_model::config::{KvCacheType, KvCacheTypes};
use llmcuda_model::{ModelConfig, MuseConfig};
use smallvec::SmallVec;

use super::{MuseError, Res, err};
use crate::device::hip as device;
pub use crate::stage_profile::Profile;

/// Rows of the widest prefill piece.
pub const SERVING_PASS_ROWS: usize = MuseConfig::SERVING_PASS_ROWS as usize;
/// Most sequences one decode step advances together.
pub const MAX_BATCHED_DECODES: usize = 8;
/// Most rows of a verify pass of several sequences ([`MusePass::verify_many`]).
pub const MAX_VERIFY_ROWS: usize = 16;

/// Columns from which a quantized projection runs on the wave matrix
/// multiply rather than the integer vector dots. A pass on it decodes every
/// weight whatever its width, about 150 ms of UD-IQ3_M on an RX 9070 up to
/// 64 rows, where the dots cost about 5 a row. Above [`MAX_VERIFY_ROWS`], so
/// that every verify pass is the decode step's arithmetic.
const MMA_MIN_COLUMNS: usize = 25;
const _: () = assert!(MMA_MIN_COLUMNS > MAX_VERIFY_ROWS);
/// Rows below which a projection stays on the vector dots: a block of the
/// wave-matrix product is 128 rows.
const MMA_MIN_ROWS: usize = 64;

/// How a decode or verify row's keys are cut: spans of at least 256 keys,
/// at most 128 of them: at 131,072 positions 256 cost the step 0.1 ms more
/// and 512 a millisecond, joining them being most of a span's price.
pub const DECODE_SPANS: Spans = Spans {
    min_keys: 256,
    max: 128,
};

/// Rows times spans the attention's partials hold, prefill's spans shrinking
/// as its pieces widen: four a row at 512.
const PART_ROWS: usize = MAX_BATCHED_DECODES * 256;

/// How a prefill piece's rows' keys are cut, in a pass of `width` rows:
/// spans of at least 512 keys, as many as the partials hold for every row
/// of the widest piece. A function of the pass, not of the piece, so that a
/// prompt cut into the same pieces gives the same bits.
pub fn prefill_spans(width: usize) -> Spans {
    Spans {
        min_keys: 512,
        max: (PART_ROWS / width.max(1)).clamp(1, 256),
    }
}

/// Which product a pass of a few rows contracts on: always the vector dots
/// at these widths; named for the CUDA forward's API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rows {
    /// At most [`MAX_BATCHED_DECODES`] rows.
    Decode,
    /// At most [`MAX_VERIFY_ROWS`] rows.
    Verify,
}

/// What [`MusePass::prefill`] shows the residual stream to after each
/// layer: the layer's index and the stream, `[rows][hidden]`.
pub type Tap<'a> = &'a mut dyn FnMut(usize, &HipBuffer<f32>) -> Result<(), MuseError>;

/// A weight in the file's own layout: `rows` rows of `cols` values.
struct Mat {
    bytes: HipBuffer<u8>,
    ty: GgmlType,
    rows: usize,
    cols: usize,
}

impl Mat {
    fn matrix(&self, stream: &Arc<HipStream>) -> Matrix<'_> {
        Matrix {
            at: Span::of(&self.bytes, stream),
            ty: Format(self.ty as u32),
            rows: self.rows,
            cols: self.cols,
        }
    }

    fn is_float(&self) -> bool {
        matches!(self.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16)
    }

    fn len(&self) -> usize {
        Hip::buffer_len(&self.bytes)
    }
}

/// One layer's weights.
struct Layer {
    attn_norm: HipBuffer<f32>,
    q_norm: HipBuffer<f32>,
    k_norm: HipBuffer<f32>,
    post_attn_norm: HipBuffer<f32>,
    ffn_norm: HipBuffer<f32>,
    post_ffw_norm: HipBuffer<f32>,
    /// The projections of the attention's input, `q`, `k`, `v` and the
    /// gate in that order, neighbours of one format stacked into one
    /// matrix: one product, where `k` and `v` alone are too few rows to
    /// fill the card. With each, where its rows sit in a row of `qkvg`.
    inputs: SmallVec<[(Mat, usize); 4]>,
    o: Mat,
    /// The feed-forward's gate and up, one matrix where they are of one
    /// format. With each, where its rows sit in a row of `gate_up`.
    gate_up: SmallVec<[(Mat, usize); 4]>,
    ffn_down: Mat,
}

impl Layer {
    fn matrices(&self) -> impl Iterator<Item = &Mat> {
        self.inputs
            .iter()
            .chain(&self.gate_up)
            .map(|(m, _)| m)
            .chain([&self.o, &self.ffn_down])
    }
}

/// The model's weights on one device, and the kernels that run it.
pub struct MuseModel {
    config: ModelConfig,
    muse: MuseConfig,
    file: Arc<GgufFile>,
    gq: GqKernels,
    k: GqMuse,
    /// The token embedding's format; its rows are read from `file`.
    embed_ty: GgmlType,
    output: Mat,
    output_norm: HipBuffer<f32>,
    layers: Vec<Layer>,
    hidden: usize,
    q_heads: usize,
    kv_heads: usize,
    ffn: usize,
    vocab: usize,
    /// The full layers' caches are q8_0.
    kv_q8: bool,
    weight_bytes: usize,
}

fn f32_tensor(
    stream: &Arc<HipStream>,
    file: &GgufFile,
    name: &str,
    len: usize,
) -> Res<HipBuffer<f32>> {
    let info = file
        .tensor(name)
        .ok_or_else(|| err(format!("tensor {name} missing")))?;
    let bytes = file
        .tensor_bytes(name)
        .ok_or_else(|| err(format!("tensor {name} has no data")))?;
    let values = quant::dequantize_tensor(info.ggml_type, bytes).map_err(err)?;
    if values.len() != len {
        return Err(err(format!(
            "{name}: {} values, expected {len}",
            values.len()
        )));
    }
    Hip::upload(stream, &values).map_err(err)
}

/// A matrix of `rows` rows of `cols` values, uploaded as the file holds it.
fn matrix(
    stream: &Arc<HipStream>,
    file: &GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
) -> Res<Mat> {
    let (ty, bytes) = matrix_bytes(file, name, rows, cols)?;
    file.prefetch([bytes]);
    let uploaded = Hip::upload(stream, bytes).map_err(err)?;
    file.release_range(bytes);
    Ok(Mat {
        bytes: uploaded,
        ty,
        rows,
        cols,
    })
}

/// Matrices of `cols` columns, each a name and its rows, as few as their
/// formats allow: neighbours of one format are one matrix. With each, the
/// rows before it.
fn stacked(
    stream: &Arc<HipStream>,
    file: &GgufFile,
    parts: &[(String, usize)],
    cols: usize,
) -> Res<SmallVec<[(Mat, usize); 4]>> {
    let parts = parts
        .iter()
        .map(|(name, rows)| {
            matrix_bytes(file, name, *rows, cols).map(|(ty, bytes)| (ty, bytes, *rows))
        })
        .collect::<Res<Vec<_>>>()?;
    let mut out = SmallVec::new();
    let mut before = 0;
    for run in parts.chunk_by(|a, b| a.0 == b.0) {
        let len = run.iter().map(|p| p.1.len()).sum();
        let mut bytes = Hip::alloc_zeros::<u8>(stream, len).map_err(err)?;
        let (mut at, mut rows) = (0, 0);
        for &(_, part, part_rows) in run {
            file.prefetch([part]);
            Hip::copy_from_host(stream, part, &mut bytes, at).map_err(err)?;
            file.release_range(part);
            at += part.len();
            rows += part_rows;
        }
        let ty = run[0].0;
        out.push((
            Mat {
                bytes,
                ty,
                rows,
                cols,
            },
            before,
        ));
        before += rows;
    }
    Ok(out)
}

/// The format and bytes of a matrix of `rows` rows of `cols` values, in a
/// format the products read.
fn matrix_bytes<'f>(
    file: &'f GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
) -> Res<(GgmlType, &'f [u8])> {
    let info = file
        .tensor(name)
        .ok_or_else(|| err(format!("tensor {name} missing")))?;
    let ty = info.ggml_type;
    if !Format(ty as u32).is_supported() {
        return Err(err(format!(
            "{name} is {}, which the HIP products do not read",
            ty.name()
        )));
    }
    let dims = &info.dims;
    let got_rows = dims[1..].iter().product::<u64>().max(1) as usize;
    if dims[0] as usize != cols || got_rows != rows {
        return Err(err(format!(
            "{name}: {dims:?}, expected {rows} rows of {cols}"
        )));
    }
    let bytes = file
        .tensor_bytes(name)
        .ok_or_else(|| err(format!("tensor {name} has no data")))?;
    Ok((ty, bytes))
}

impl MuseModel {
    /// Read the model's weights onto the device `stream` is on. The file
    /// stays open: the token embedding is read from it on every pass.
    pub fn load(ctx: &Arc<HipDevice>, stream: &Arc<HipStream>, file: &Arc<GgufFile>) -> Res<Self> {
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
        if head_dim != MUSE_HEAD {
            return Err(err(format!(
                "head_dim {head_dim}; the kernels are built for {MUSE_HEAD}"
            )));
        }
        if kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) || q_heads / kv_heads > MUSE_MAX_GROUP
        {
            return Err(err(format!(
                "{q_heads} query heads over {kv_heads}; a group is at most {MUSE_MAX_GROUP}"
            )));
        }
        let embed = file
            .tensor("token_embd.weight")
            .ok_or_else(|| err("tensor token_embd.weight missing"))?;
        let embed_ty = embed.ggml_type;
        if embed.dims.first().copied() != Some(hidden as u64)
            || !hidden.is_multiple_of(embed_ty.block_size() as usize)
        {
            return Err(err(format!(
                "token_embd.weight: {:?} of {}",
                embed.dims,
                embed_ty.name()
            )));
        }
        let q_rows = q_heads * head_dim;
        let kv_rows = kv_heads * head_dim;
        let mut layers = Vec::with_capacity(config.num_layers as usize);
        for l in 0..config.num_layers as usize {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            let m = |s: &str, rows: usize, cols: usize| matrix(stream, file, &n(s), rows, cols);
            let f = |s: &str, len: usize| f32_tensor(stream, file, &n(s), len);
            layers.push(Layer {
                attn_norm: f("attn_norm", hidden)?,
                q_norm: f("attn_q_norm", head_dim)?,
                k_norm: f("attn_k_norm", head_dim)?,
                post_attn_norm: f("post_attention_norm", hidden)?,
                ffn_norm: f("ffn_norm", hidden)?,
                post_ffw_norm: f("post_ffw_norm", hidden)?,
                inputs: stacked(
                    stream,
                    file,
                    &[
                        (n("attn_q"), q_rows),
                        (n("attn_k"), kv_rows),
                        (n("attn_v"), kv_rows),
                        (n("attn_gate"), q_rows),
                    ],
                    hidden,
                )?,
                o: m("attn_output", hidden, q_rows)?,
                gate_up: stacked(
                    stream,
                    file,
                    &[(n("ffn_gate"), ffn), (n("ffn_up"), ffn)],
                    hidden,
                )?,
                ffn_down: m("ffn_down", hidden, ffn)?,
            });
        }
        let output = matrix(stream, file, "output.weight", vocab, hidden)?;
        let output_norm = f32_tensor(stream, file, "output_norm.weight", hidden)?;
        let mut formats: Vec<Format> = Vec::new();
        let mut note = |m: &Mat| {
            let f = Format(m.ty as u32);
            if !m.is_float() && !formats.contains(&f) {
                formats.push(f);
            }
        };
        for layer in &layers {
            layer.matrices().for_each(&mut note);
        }
        note(&output);
        // A verify pass's rows are to have their decode steps' bits, in a
        // file of any mix of formats.
        let gq = GqKernels::with_wide(ctx, &formats, &[], WideFormats::All).map_err(err)?;
        let k = GqMuse::new(ctx).map_err(err)?;
        let weight_bytes = output.len()
            + layers
                .iter()
                .flat_map(Layer::matrices)
                .map(Mat::len)
                .sum::<usize>();
        Ok(Self {
            config,
            muse,
            file: Arc::clone(file),
            gq,
            k,
            embed_ty,
            output,
            output_norm,
            layers,
            hidden,
            q_heads,
            kv_heads,
            ffn,
            vocab,
            kv_q8: false,
            weight_bytes,
        })
    }

    /// The configuration the file describes, with the cache formats
    /// [`Self::set_kv_cache`] chose.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Whether this forward keeps caches in `kv`: binary16, or q8_0 for
    /// both halves of the full layers' caches.
    pub fn check_kv_cache(kv: KvCacheTypes) -> Res<()> {
        if kv.k != kv.v {
            return Err(err(format!(
                "the caches are both f16 or both q8_0, not K {} and V {}",
                kv.k, kv.v
            )));
        }
        if !matches!(kv.k, KvCacheType::F16 | KvCacheType::Q8_0) {
            return Err(err(format!("a {} cache; f16 or q8_0", kv.k)));
        }
        Ok(())
    }

    /// Hold the full layers' caches of every sequence made from here on in
    /// `kv`: binary16 (the default), or q8_0. The rings stay binary16. A
    /// sequence keeps the format it was made with.
    pub fn set_kv_cache(&mut self, kv: KvCacheTypes) -> Res<()> {
        Self::check_kv_cache(kv)?;
        self.kv_q8 = kv.k == KvCacheType::Q8_0;
        self.config.kv_cache = kv;
        Ok(())
    }

    /// Bytes of the matrices on the device: every one but the embedding's,
    /// which is read from the file's mapping.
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
        self.kv_heads * MUSE_HEAD
    }

    /// Floats a row of the attention projections' outputs: queries, keys,
    /// values, gate ([`Layer::inputs`]' order).
    fn qkvg_rows(&self) -> usize {
        2 * self.q_heads * MUSE_HEAD + 2 * self.kv_row()
    }

    /// Where the queries, keys and values sit in a row of `qkvg`.
    fn qkv_offsets(&self) -> (usize, usize, usize) {
        let q = self.q_heads * MUSE_HEAD;
        (0, q, q + self.kv_row())
    }

    fn gate_offset(&self) -> usize {
        self.q_heads * MUSE_HEAD + 2 * self.kv_row()
    }

    fn is_sliding(&self, layer: usize) -> bool {
        self.muse.is_sliding(layer as u32)
    }

    fn attn(&self, layer: usize) -> MuseAttn {
        let sliding = self.is_sliding(layer);
        MuseAttn {
            q_heads: self.q_heads,
            kv_heads: self.kv_heads,
            window: if sliding {
                self.muse.sliding_window as usize
            } else {
                0
            },
            mask: if sliding {
                self.muse.ring_rows() as i32 - 1
            } else {
                -1
            },
            q8: !sliding && self.kv_q8,
        }
    }

    /// Positions a sequence can read past a point and still go back to it
    /// with its rings as they stand: the ring less the window.
    pub fn ring_slack(&self) -> usize {
        (self.muse.ring_rows() - self.muse.sliding_window) as usize
    }

    /// binary16 values a [`MuseCheckpoint`] holds: each sliding layer's
    /// window of keys and values.
    pub fn checkpoint_halves(&self) -> usize {
        let sliding = self.muse.sliding_count(self.layer_count() as u32) as usize;
        sliding * 2 * self.muse.sliding_window as usize * self.kv_row()
    }

    /// Rows `tokens` of the embedding, dequantized on the host into `out`.
    fn embed_rows(&self, tokens: &[u32], out: &mut Vec<f32>) -> Res<()> {
        let table = self
            .file
            .tensor_bytes("token_embd.weight")
            .ok_or_else(|| err("the token embedding is missing"))?;
        let ty = self.embed_ty;
        let row_bytes = self.hidden / ty.block_size() as usize * ty.type_size() as usize;
        out.clear();
        for &t in tokens {
            if t as usize >= self.vocab {
                return Err(err(format!("token {t} of a vocabulary of {}", self.vocab)));
            }
            let bytes = &table[t as usize * row_bytes..][..row_bytes];
            if ty == GgmlType::Q4K {
                for block in bytes.as_chunks::<{ quant::BLOCK_Q4_K_BYTES }>().0 {
                    let b = quant::BlockQ4K::from_bytes(block).map_err(err)?;
                    out.extend_from_slice(&quant::dequantize_q4_k(&b));
                }
            } else {
                out.extend(quant::dequantize_tensor(ty, bytes).map_err(err)?);
            }
        }
        Ok(())
    }
}

/// One sequence's caches and how far it has read.
pub struct MuseState {
    position: usize,
    /// One past the furthest position a pass has written: past
    /// [`Self::position`] after a verify pass whose last rows were not kept.
    written: usize,
    max_seq: usize,
    /// A layer's key and value caches: a binary16 ring on a sliding layer,
    /// the whole length on a full one, binary16 or q8_0.
    caches: Vec<(HipBuffer<u8>, HipBuffer<u8>)>,
}

impl MuseState {
    /// Caches for a sequence of at most `max_seq` positions, the full
    /// layers' in the format the model holds them in now.
    pub fn new(stream: &Arc<HipStream>, model: &MuseModel, max_seq: usize) -> Res<Self> {
        let ring = model.muse.ring_rows() as usize;
        let mut caches = Vec::with_capacity(model.layer_count());
        for layer in 0..model.layer_count() {
            let attn = model.attn(layer);
            let slots = if model.is_sliding(layer) {
                ring
            } else {
                max_seq.max(1)
            };
            let bytes = slots * muse_cache_row_bytes(model.kv_heads, attn.q8);
            caches.push((
                Hip::alloc_zeros::<u8>(stream, bytes).map_err(err)?,
                Hip::alloc_zeros::<u8>(stream, bytes).map_err(err)?,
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
            .map(|(k, v)| Hip::buffer_len(k) + Hip::buffer_len(v))
            .sum()
    }

    /// Start over at position 0, keeping the caches.
    pub fn reset(&mut self) {
        self.position = 0;
        self.written = 0;
    }

    fn advance(&mut self, n: usize) {
        self.position += n;
        self.written = self.written.max(self.position);
    }

    /// Claim the first `position` tokens are cached without computing
    /// them, for a benchmark of a step at depth. Never for serving. `false`,
    /// and nothing changed, past [`Self::max_seq`].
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
/// window of keys and values, binary16, in host memory. Allocated once and
/// written over each time it is given a new position.
pub struct MuseCheckpoint {
    position: usize,
    bytes: Vec<u8>,
}

impl MuseCheckpoint {
    /// Room for one position of one of `model`'s sequences.
    pub fn new(model: &MuseModel) -> Self {
        Self {
            position: 0,
            bytes: vec![0; 2 * model.checkpoint_halves()],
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
        stream: &Arc<HipStream>,
        model: &MuseModel,
        into: &mut MuseCheckpoint,
    ) -> Res<()> {
        let row = 2 * model.kv_row();
        let w = (model.muse.sliding_window as usize).min(self.position);
        let ring = model.muse.ring_rows() as usize;
        let per = model.muse.sliding_window as usize * row;
        let mut at = 0;
        for (layer, (k, v)) in self.caches.iter().enumerate() {
            if !model.is_sliding(layer) {
                continue;
            }
            for cache in [k, v] {
                let mut o = at;
                for (slot, n) in ring_runs(self.position, w, ring) {
                    if n > 0 {
                        Hip::copy_to_host(
                            stream,
                            cache,
                            slot * row,
                            &mut into.bytes[o..o + n * row],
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
        stream: &Arc<HipStream>,
        model: &MuseModel,
        to: &MuseCheckpoint,
    ) -> Res<()> {
        if to.position > self.max_seq {
            return Err(err(format!(
                "a checkpoint at {} for a sequence of {}",
                to.position, self.max_seq
            )));
        }
        let row = 2 * model.kv_row();
        let w = (model.muse.sliding_window as usize).min(to.position);
        let ring = model.muse.ring_rows() as usize;
        let per = model.muse.sliding_window as usize * row;
        let mut at = 0;
        for (layer, (k, v)) in self.caches.iter_mut().enumerate() {
            if !model.is_sliding(layer) {
                continue;
            }
            for cache in [k, v] {
                let mut o = at;
                for (slot, n) in ring_runs(to.position, w, ring) {
                    if n > 0 {
                        Hip::copy_from_host(stream, &to.bytes[o..o + n * row], cache, slot * row)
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

/// A product's input: fp32 columns, and room for the copy a quantized
/// product reads — q8_1 for the vector dots, binary16 for the wave matrix
/// multiply — made by the first product that needs it and read by every
/// later one of its kind.
struct Input<'a> {
    x: Span<'a>,
    ldx: usize,
    cols: usize,
    copy: Span<'a>,
    copied: Cell<Copied>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Copied {
    Nothing,
    Q8,
    Half,
}

impl<'a> Input<'a> {
    fn new(x: Span<'a>, cols: usize, copy: Span<'a>) -> Self {
        Self::made(x, cols, cols, copy, Copied::Nothing)
    }

    /// Columns of `cols` values every `ldx` floats, whose copy is made
    /// already if `made` says so.
    fn made(x: Span<'a>, ldx: usize, cols: usize, copy: Span<'a>, made: Copied) -> Self {
        Self {
            x,
            ldx,
            cols,
            copy,
            copied: Cell::new(made),
        }
    }
}

/// `dst[c] = w x[c]` for `ncols` columns, `dst` a column every
/// `dst_stride` floats: the wave matrix multiply for a pass of
/// `MMA_MIN_COLUMNS` or more against a matrix of at least
/// [`MMA_MIN_ROWS`] rows, the float product for a float weight, and
/// otherwise the integer vector dots.
fn product(
    gq: &GqKernels,
    stream: &Arc<HipStream>,
    w: &Mat,
    input: &Input<'_>,
    ncols: usize,
    dst: Span<'_>,
    dst_stride: usize,
) -> Res<()> {
    product_to(gq, stream, w, input, ncols, dst, dst_stride, false)
}

/// [`product`], adding into `dst` with `add`.
#[allow(clippy::too_many_arguments)]
fn product_to(
    gq: &GqKernels,
    stream: &Arc<HipStream>,
    w: &Mat,
    input: &Input<'_>,
    ncols: usize,
    dst: Span<'_>,
    dst_stride: usize,
    add: bool,
) -> Res<()> {
    let m = w.matrix(stream);
    if w.is_float() {
        return gq
            .matmul_float(stream, &m, input.x, input.ldx, ncols, dst, dst_stride, add)
            .map_err(err);
    }
    let mma = ncols >= MMA_MIN_COLUMNS && w.rows >= MMA_MIN_ROWS && gq.has_mma(&m);
    if mma {
        if w.rows <= MMA_ROWS && input.copied.get() != Copied::Half {
            let x = Activations::F32 {
                x: input.x,
                stride: input.ldx,
            };
            return gq
                .matmul_mma(stream, &m, x, ncols, dst, dst_stride, add)
                .map_err(err);
        }
        if input.copied.get() != Copied::Half {
            gq.to_half(stream, input.x, input.ldx, input.cols, ncols, input.copy)
                .map_err(err)?;
            input.copied.set(Copied::Half);
        }
        gq.matmul_mma(
            stream,
            &m,
            Activations::Half(input.copy),
            ncols,
            dst,
            dst_stride,
            add,
        )
        .map_err(err)
    } else {
        if input.copied.get() != Copied::Q8 {
            gq.quantize(stream, input.x, input.ldx, input.cols, ncols, input.copy)
                .map_err(err)?;
            input.copied.set(Copied::Q8);
        }
        gq.matmul_q8(stream, &m, input.copy, ncols, dst, dst_stride, add)
            .map_err(err)
    }
}

/// The lengths of a pass's buffers, in their elements, for prefill pieces
/// of `width` rows and steps of `rows`: one place for what is allocated and
/// what is planned for.
struct Sizes {
    /// `[wide][hidden]` floats: the stream, a norm's output, a branch's.
    stream: usize,
    /// `[wide][2 q + 2 kv]` floats: the four input projections' outputs.
    qkvg: usize,
    /// `[wide][128]` floats: the rotary pairs.
    rope: usize,
    /// `[wide][q]`: the queries (binary16) and the gated attention (fp32).
    queries: usize,
    /// `[wide][2 ffn]` floats: the feed-forward's gate and up.
    gate_up: usize,
    /// Bytes of a product input's copy: the down projection's, binary16,
    /// the largest (two bytes a value, where q8_1 is 36 bytes a 32).
    copy: usize,
    /// Floats of the attention's partials.
    part: usize,
    /// `[rows][vocab]` floats.
    logits: usize,
    /// `u64`s of the cache table.
    table: usize,
}

impl Sizes {
    fn new(config: &ModelConfig, width: usize, rows: usize) -> Self {
        let hd = config.hidden_size as usize;
        let q_heads = config.attention.q_heads as usize;
        let q = q_heads * MUSE_HEAD;
        let kv = config.attention.kv_heads as usize * MUSE_HEAD;
        let ffn = config.ffn.dense().map_or(0, |f| f.intermediate as usize);
        let wide = width.max(rows);
        Self {
            stream: wide * hd,
            qkvg: wide * (2 * q + 2 * kv),
            rope: wide * MUSE_HEAD,
            queries: wide * q,
            gate_up: wide * 2 * ffn,
            copy: wide * hd.max(q).max(ffn) * 2,
            part: DECODE_SPANS
                .part_floats(rows, q_heads)
                .max(prefill_spans(width).part_floats(width, q_heads)),
            logits: rows * config.vocab_size as usize,
            table: config.num_layers as usize * rows * 2,
        }
    }
}

/// Scratch for a pass: the widest prefill piece and the widest decode or
/// verify step.
pub struct MusePass {
    width: usize,
    /// Rows of a decode or verify pass: segments of the cache table.
    rows: usize,
    h: HipBuffer<f32>,
    x: HipBuffer<f32>,
    qkvg: HipBuffer<f32>,
    /// The pass's rotary pairs, a row a position.
    rope: HipBuffer<f32>,
    q16: HipBuffer<u16>,
    attn: HipBuffer<f32>,
    o: HipBuffer<f32>,
    gate_up: HipBuffer<f32>,
    /// A product input's q8_1 or binary16 copy.
    copy: HipBuffer<u8>,
    part: HipBuffer<f32>,
    logits: HipBuffer<f32>,
    ids: HipBuffer<i32>,
    table: HipBuffer<u64>,
    seg: HipBuffer<i32>,
    host_rows: Vec<f32>,
    host_table: Vec<u64>,
    /// What `table` holds on the device, so that a pass whose sequences
    /// are the last pass's does not copy it again.
    uploaded_table: Vec<u64>,
    host_seg: Vec<i32>,
    host_ids: Vec<i32>,
    /// Marks every stage of every pass, when a bench asks.
    profile: Option<Profile>,
}

impl MusePass {
    /// Scratch for prefill pieces of up to `width` rows and decode steps of
    /// up to [`MAX_BATCHED_DECODES`] sequences. `max_seq` is the CUDA
    /// forward's argument; the attention's scratch here does not grow with
    /// the depth.
    pub fn new(
        stream: &Arc<HipStream>,
        model: &MuseModel,
        width: usize,
        max_seq: usize,
    ) -> Res<Self> {
        Self::with_rows(stream, model, width, max_seq, MAX_BATCHED_DECODES)
    }

    /// As [`Self::new`], with room for `rows` rows a decode or verify pass,
    /// from [`MAX_BATCHED_DECODES`] to [`MAX_VERIFY_ROWS`].
    pub fn with_rows(
        stream: &Arc<HipStream>,
        model: &MuseModel,
        width: usize,
        _max_seq: usize,
        rows: usize,
    ) -> Res<Self> {
        let most = model.muse.ring_rows() as usize - model.muse.sliding_window as usize;
        if width == 0 || width > SERVING_PASS_ROWS.min(most) {
            return Err(err(format!(
                "a pass of {width} rows; the rings are made for at most {}",
                SERVING_PASS_ROWS.min(most)
            )));
        }
        if !(MAX_BATCHED_DECODES..=MAX_VERIFY_ROWS).contains(&rows) {
            return Err(err(format!(
                "decode passes of {rows} rows; from {MAX_BATCHED_DECODES} to {MAX_VERIFY_ROWS}"
            )));
        }
        let z = Sizes::new(&model.config, width, rows);
        let a = |n: usize| Hip::alloc_zeros::<f32>(stream, n.max(1)).map_err(err);
        let host_table = vec![0; z.table];
        Ok(Self {
            width,
            rows,
            h: a(z.stream)?,
            x: a(z.stream)?,
            qkvg: a(z.qkvg)?,
            rope: a(z.rope)?,
            q16: Hip::alloc_zeros::<u16>(stream, z.queries).map_err(err)?,
            attn: a(z.queries)?,
            o: a(z.stream)?,
            gate_up: a(z.gate_up)?,
            copy: Hip::alloc_zeros::<u8>(stream, z.copy).map_err(err)?,
            part: a(z.part)?,
            logits: a(z.logits)?,
            ids: Hip::alloc_zeros::<i32>(stream, rows).map_err(err)?,
            table: Hip::alloc_zeros::<u64>(stream, z.table).map_err(err)?,
            seg: Hip::alloc_zeros::<i32>(stream, 2 * rows).map_err(err)?,
            host_rows: Vec::with_capacity(z.stream),
            uploaded_table: vec![0; z.table],
            host_table,
            host_seg: Vec::with_capacity(2 * rows),
            host_ids: vec![0; rows],
            profile: None,
        })
    }

    /// Device bytes [`Self::with_rows`] allocates for a model of `config`:
    /// what a server plans for the pass beside the weights and caches.
    pub fn scratch_bytes(config: &ModelConfig, width: usize, rows: usize) -> u64 {
        let z = Sizes::new(config, width, rows);
        let floats = 3 * z.stream + z.qkvg + z.rope + z.queries + z.gate_up + z.part + z.logits;
        (4 * floats + 2 * z.queries + z.copy + 8 * z.table + 4 * 3 * rows) as u64
    }

    /// The profile every pass marks its stages in, for a bench to set,
    /// clear and read. A product's label is its matrix and its format.
    pub fn profile(&mut self) -> &mut Option<Profile> {
        &mut self.profile
    }

    /// The end of a stage, when profiling; `w` is the matrix a product
    /// stage read.
    fn mark(&self, stream: &Arc<HipStream>, stage: &'static str, w: Option<&Mat>) -> Res<()> {
        let Some(profile) = &self.profile else {
            return Ok(());
        };
        match w {
            Some(w) => profile.mark(stream, format!("{stage} {}", Format(w.ty as u32).name())),
            None => profile.mark(stream, stage),
        }
        .map_err(err)
    }

    /// Rows of the widest prefill piece.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Make room for decode attention over sequences of up to `max_seq`:
    /// nothing here, whose attention's scratch is cut by spans, not depth.
    pub fn reserve(
        &mut self,
        _stream: &Arc<HipStream>,
        _model: &MuseModel,
        _max_seq: usize,
    ) -> Res<()> {
        Ok(())
    }

    /// The logits of the last pass: one row after a prefill piece, a row a
    /// sequence after a decode step. Scaled and soft-capped.
    pub fn logits(&self) -> &HipBuffer<f32> {
        &self.logits
    }

    /// Fill the cache table for `states` (segment `i` is `states[i]`), and
    /// copy it to the device if it is not what is there.
    fn table(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        states: &[&MuseState],
    ) -> Res<()> {
        let segments = self.rows;
        for layer in 0..model.layer_count() {
            for (s, state) in states.iter().enumerate() {
                let (k, v) = &state.caches[layer];
                let at = (layer * segments + s) * 2;
                self.host_table[at] = Hip::address(k, stream).raw();
                self.host_table[at + 1] = Hip::address(v, stream).raw();
            }
        }
        if self.host_table != self.uploaded_table {
            Hip::copy_from_host(stream, &self.host_table, &mut self.table, 0).map_err(err)?;
            self.uploaded_table.copy_from_slice(&self.host_table);
        }
        Ok(())
    }

    /// The rows' segments: `(first row, first position)` each.
    fn segments(&mut self, stream: &Arc<HipStream>, segs: &[(usize, usize)]) -> Res<()> {
        self.host_seg.clear();
        for &(row, position) in segs {
            self.host_seg.extend([row as i32, position as i32]);
        }
        Hip::copy_from_host(stream, &self.host_seg, &mut self.seg, 0).map_err(err)
    }

    /// Run `tokens` through `state` as one prefill piece; with `logits`, the
    /// last row's logits into [`Self::logits`]. `tap`, if given, sees the
    /// residual stream after each layer.
    pub fn prefill(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        state: &mut MuseState,
        tokens: &[u32],
        logits: bool,
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        self.prefill_with_rows(stream, model, state, tokens, &[], logits, tap)
    }

    /// [`Self::prefill`], the embeddings of the piece's rows `rows` names
    /// given in place of their tokens': an image's rows, from its tower.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_with_rows(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        state: &mut MuseState,
        tokens: &[u32],
        rows: &[(usize, &[f32])],
        logits: bool,
        tap: Option<Tap<'_>>,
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
        self.table(stream, model, &[&*state])?;
        self.segments(stream, &[(0, first)])?;
        self.layers(
            stream,
            model,
            tokens,
            rows,
            1,
            prefill_spans(self.width),
            tap,
        )?;
        state.advance(n);
        if logits {
            self.head(stream, model, n - 1, 1, n == 1)?;
        }
        Ok(())
    }

    /// The head over `rows` rows of the output norm's planes from row
    /// `first`: logits, scaled and capped, into [`Self::logits`]. With
    /// `made`, the rows' q8_1 is in `copy` already.
    fn head(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        first: usize,
        rows: usize,
        made: bool,
    ) -> Res<()> {
        let hd = model.hidden;
        let x = Span::of(&self.x, stream).skip::<f32>(first * hd);
        // A step's rows are all the head's, and the last layer's norm left
        // their q8_1.
        let made = if made { Copied::Q8 } else { Copied::Nothing };
        let input = Input::made(x, hd, hd, Span::of(&self.copy, stream), made);
        product(
            &model.gq,
            stream,
            &model.output,
            &input,
            rows,
            Span::of(&self.logits, stream),
            model.vocab,
        )?;
        self.mark(stream, "head", Some(&model.output))?;
        model
            .k
            .cap(
                stream,
                Span::of(&self.logits, stream),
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
        stream: &Arc<HipStream>,
        model: &MuseModel,
        states: &mut [&mut MuseState],
        tokens: &[u32],
    ) -> Res<()> {
        self.decode_tapped(stream, model, states, tokens, None)
    }

    /// [`Self::decode`], with `tap`, if given, shown the residual stream
    /// after each layer, a row a sequence.
    pub fn decode_tapped(
        &mut self,
        stream: &Arc<HipStream>,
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
        let mut segs: SmallVec<[(usize, usize); MAX_BATCHED_DECODES]> = SmallVec::new();
        for (row, s) in states.iter().enumerate() {
            if s.position >= s.max_seq {
                return Err(err("a sequence at its last position"));
            }
            segs.push((row, s.position));
        }
        {
            let view: SmallVec<[&MuseState; MAX_BATCHED_DECODES]> =
                states.iter().map(|s| &**s).collect();
            self.table(stream, model, &view)?;
        }
        self.segments(stream, &segs)?;
        self.rows_pass(stream, model, tokens, m, Rows::Decode, tap)?;
        for s in states.iter_mut() {
            s.advance(1);
        }
        self.head(stream, model, 0, m, m < MMA_MIN_COLUMNS)
    }

    /// `tokens` at `state`'s next positions, a row each, by the decode
    /// step's arithmetic: the verify pass of a speculative step. At most
    /// [`MAX_BATCHED_DECODES`] rows. The state advances past every row; a
    /// caller that keeps fewer takes it back with
    /// [`MuseState::rewind_in_place`].
    pub fn verify(
        &mut self,
        stream: &Arc<HipStream>,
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
        self.table(stream, model, &[&*state])?;
        self.segments(stream, &[(0, state.position)])?;
        self.rows_pass(stream, model, tokens, 1, Rows::Decode, tap)?;
        state.advance(m);
        self.head(stream, model, 0, m, m < MMA_MIN_COLUMNS)
    }

    /// Several sequences' rows in one pass: `counts[i]` of `tokens`, in
    /// order, at `states[i]`'s next positions. At most the pass's rows
    /// ([`Self::with_rows`]). Every state advances past its rows.
    pub fn verify_many(
        &mut self,
        stream: &Arc<HipStream>,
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
            || counts.len() > self.rows
            || counts.contains(&0)
            || counts.iter().sum::<usize>() != m
        {
            return Err(err(format!(
                "a verify pass of {m} rows in {} runs of {counts:?}; at most {}",
                states.len(),
                self.rows
            )));
        }
        let mut segs: SmallVec<[(usize, usize); MAX_VERIFY_ROWS]> = SmallVec::new();
        let mut row = 0;
        for (s, &c) in states.iter().zip(counts) {
            if s.position + c > s.max_seq {
                return Err(err(format!(
                    "{} positions past a sequence of {}",
                    s.position + c,
                    s.max_seq
                )));
            }
            segs.push((row, s.position));
            row += c;
        }
        {
            let view: SmallVec<[&MuseState; MAX_VERIFY_ROWS]> =
                states.iter().map(|s| &**s).collect();
            self.table(stream, model, &view)?;
        }
        self.segments(stream, &segs)?;
        self.rows_pass(stream, model, tokens, segs.len(), Rows::Verify, tap)?;
        for (s, &c) in states.iter_mut().zip(counts) {
            s.advance(c);
        }
        self.head(stream, model, 0, m, m < MMA_MIN_COLUMNS)
    }

    /// The layers over a decode or verify pass's rows, whose segments are
    /// set: the decode step's body.
    fn rows_pass(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        tokens: &[u32],
        segments: usize,
        kind: Rows,
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        let most = match kind {
            Rows::Decode => MAX_BATCHED_DECODES,
            Rows::Verify => MAX_VERIFY_ROWS,
        };
        let m = tokens.len();
        if m == 0 || m > most.min(self.rows) {
            return Err(err(format!(
                "{m} rows in a pass of {}",
                most.min(self.rows)
            )));
        }
        self.layers(stream, model, tokens, &[], segments, DECODE_SPANS, tap)
    }

    /// Every layer over `tokens`, a row each, the rows' segments and the
    /// table set: the body of every pass. Leaves the output norm's planes
    /// in `x` for the head.
    #[allow(clippy::too_many_arguments)]
    fn layers(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        tokens: &[u32],
        rows: &[(usize, &[f32])],
        segments: usize,
        spans: Spans,
        mut tap: Option<Tap<'_>>,
    ) -> Res<()> {
        let n = tokens.len();
        let (hd, q, ffn) = (model.hidden, model.q_heads * MUSE_HEAD, model.ffn);
        let eps = model.muse.rms_eps();
        let post_eps = MuseConfig::POST_NORM_EPS;
        let (gq, k) = (&model.gq, &model.k);
        fn spans_of<'b>(stream: &Arc<HipStream>) -> impl Fn(&'b HipBuffer<f32>) -> Span<'b> {
            move |b| Span::of(b, stream)
        }
        let sp = spans_of(stream);

        model.embed_rows(tokens, &mut self.host_rows)?;
        // An image's rows stand in for its positions' embeddings, and are
        // normed with them (llama.cpp `muse-glimmer.cpp`: the weightless
        // norm follows `build_inp_embd`).
        for &(row, values) in rows {
            if row >= n || values.len() != hd {
                return Err(err("an input row outside the pass or not the hidden width"));
            }
            self.host_rows[row * hd..(row + 1) * hd].copy_from_slice(values);
        }
        self.mark(stream, "between passes", None)?;
        Hip::copy_from_host(stream, &self.host_rows, &mut self.h, 0).map_err(err)?;
        k.norm(stream, sp(&self.h), None, sp(&self.h), n, hd, eps)
            .map_err(err)?;
        k.norm(
            stream,
            sp(&self.h),
            Some(sp(&model.layers[0].attn_norm)),
            sp(&self.x),
            n,
            hd,
            eps,
        )
        .map_err(err)?;
        let rows = MuseRows {
            table: Span::of(&self.table, stream),
            layer: 0,
            max_segments: self.rows,
            seg: Span::of(&self.seg, stream),
            segments,
        };
        k.rope(stream, &rows, n, model.muse.rope_base(), sp(&self.rope))
            .map_err(err)?;
        self.mark(stream, "embedding", None)?;
        let stride = model.qkvg_rows();
        let (q_off, k_off, v_off) = model.qkv_offsets();
        let gate_off = model.gate_offset();
        let last = model.layers.len() - 1;
        for (li, layer) in model.layers.iter().enumerate() {
            let copy = Span::of(&self.copy, stream);
            // A step's products read their inputs' q8_1, which the kernel
            // an input comes from writes with it: a pass to quantize it is
            // a launch more, and at one row a launch costs its latency.
            let (q8, made) = if n < MMA_MIN_COLUMNS {
                (Some(copy), Copied::Q8)
            } else {
                (None, Copied::Nothing)
            };
            // The four input projections, one copy of their input.
            {
                // The first layer's norm is `norm`'s, which does not.
                let made = if li == 0 { Copied::Nothing } else { made };
                let input = Input::made(sp(&self.x), hd, hd, copy, made);
                let out = sp(&self.qkvg);
                for (w, at) in &layer.inputs {
                    product(gq, stream, w, &input, n, out.skip::<f32>(*at), stride)?;
                    let name = if *at == gate_off {
                        "attn_gate"
                    } else {
                        "attn_qkv"
                    };
                    self.mark(stream, name, Some(w))?;
                }
            }
            let attn = model.attn(li);
            let rows = MuseRows {
                table: Span::of(&self.table, stream),
                layer: li,
                max_segments: self.rows,
                seg: Span::of(&self.seg, stream),
                segments,
            };
            let rope = model.is_sliding(li).then(|| sp(&self.rope));
            // SAFETY: the table's segments in use are the caches of the
            // states the pass was given, made for this model: a ring on a
            // sliding layer, every position below `max_seq` on a full one,
            // in the format `attn` says; every row's position was checked
            // below its state's `max_seq`.
            unsafe {
                k.qk(
                    stream,
                    sp(&self.qkvg),
                    stride,
                    (q_off, k_off, v_off),
                    sp(&layer.q_norm),
                    sp(&layer.k_norm),
                    Span::of(&self.q16, stream),
                    &rows,
                    n,
                    attn,
                    rope,
                    eps,
                )
            }
            .map_err(err)?;
            self.mark(stream, "qk", None)?;
            // SAFETY: as above, and `qk` has written every row's keys.
            unsafe {
                k.attention(
                    stream,
                    Span::of(&self.q16, stream),
                    &rows,
                    sp(&self.part),
                    sp(&self.qkvg),
                    stride,
                    gate_off,
                    sp(&self.attn),
                    q8,
                    n,
                    attn,
                    spans,
                )
            }
            .map_err(err)?;
            let kind = if model.is_sliding(li) {
                "attention, sliding"
            } else {
                "attention, full"
            };
            self.mark(stream, kind, None)?;
            {
                let input = Input::made(sp(&self.attn), q, q, copy, made);
                product(gq, stream, &layer.o, &input, n, sp(&self.o), hd)?;
                self.mark(stream, "attn_output", Some(&layer.o))?;
            }
            k.post(
                stream,
                sp(&self.h),
                sp(&self.o),
                sp(&layer.post_attn_norm),
                post_eps,
                Some((sp(&layer.ffn_norm), eps)),
                sp(&self.x),
                q8,
                n,
                hd,
            )
            .map_err(err)?;
            self.mark(stream, "post", None)?;
            {
                let input = Input::made(sp(&self.x), hd, hd, copy, made);
                let out = sp(&self.gate_up);
                for (w, at) in &layer.gate_up {
                    product(gq, stream, w, &input, n, out.skip::<f32>(*at), 2 * ffn)?;
                    self.mark(stream, "ffn_gate_up", Some(w))?;
                }
            }
            gq.swiglu_rows(stream, sp(&self.gate_up), ffn, 2 * ffn, n, q8)
                .map_err(err)?;
            self.mark(stream, "swiglu", None)?;
            {
                let input = Input::made(sp(&self.gate_up), 2 * ffn, ffn, copy, made);
                product(gq, stream, &layer.ffn_down, &input, n, sp(&self.o), hd)?;
                self.mark(stream, "ffn_down", Some(&layer.ffn_down))?;
            }
            let next = if li < last {
                &model.layers[li + 1].attn_norm
            } else {
                &model.output_norm
            };
            k.post(
                stream,
                sp(&self.h),
                sp(&self.o),
                sp(&layer.post_ffw_norm),
                post_eps,
                Some((sp(next), eps)),
                sp(&self.x),
                q8,
                n,
                hd,
            )
            .map_err(err)?;
            self.mark(stream, "post", None)?;
            if let Some(tap) = tap.as_mut() {
                tap(li, &self.h)?;
            }
        }
        Ok(())
    }

    /// The likeliest token of each of the first `rows` rows of logits.
    pub fn greedy(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        rows: usize,
    ) -> Res<&[i32]> {
        model
            .k
            .argmax(
                stream,
                Span::of(&self.logits, stream),
                rows,
                model.vocab,
                // Nothing of the attention's is wanted by now.
                Span::of(&self.part, stream),
                Span::of(&self.ids, stream),
            )
            .map_err(err)?;
        Hip::copy_to_host(stream, &self.ids, 0, &mut self.host_ids[..rows]).map_err(err)?;
        Ok(&self.host_ids[..rows])
    }
}
