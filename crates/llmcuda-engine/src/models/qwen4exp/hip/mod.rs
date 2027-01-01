//! `qwen4exp` (Qwen4-35B-A3B) on the HIP backend.
//!
//! The same model, state and pass as the CUDA forward beside it
//! (`qwen4exp/cuda`), with the same API, so that the serving runtime above
//! both (`qwen4exp/serve`) runs unchanged on either. What
//! differs is what the layers launch. The CUDA module reaches its
//! projections, attention and experts through the engine's blocks, which
//! repack a file's weights at load into the few formats their kernels read;
//! a quant built from importance-matrix codebooks (Unsloth's IQ2_S, IQ3_XXS
//! and IQ3_S expert stacks) is not one of them, and those blocks are not on
//! this backend. Here every weight stays in the file's own block layout and
//! is read by `llmcuda_hip::kernels::gq`'s products, with llama.cpp's
//! integer vector dots. The stream mixer, the n-gram embedding and the
//! indexer are the shared `qwen4` kernels; the Gated DeltaNet recurrence is
//! the shared `gdn` and `gdn_chunked` sets.
//!
//! The arithmetic is `llmcuda_kernels::qwen4`'s, which the CUDA module is
//! held to as well.
//!
//! # Memory
//!
//! Sized for one 16 GiB card. The token embedding is read from the file's
//! mapping and dequantized on the host, a row a position; the n-gram table
//! (a third of the file) is read from host memory or from the mapping —
//! see [`EngramPlacement`] — and may be any format `llmcuda_kernels::quant`
//! decodes, which is what lets a separately shipped table replace the one
//! in the file. All passes share one scratch, sized for the widest; the MTP
//! block is never loaded.

mod attention;
mod dflash2;
mod engram;
mod ffn;
mod gdn;
mod images;
mod load;
mod mtp;
mod pass;
mod run;
mod scratch;

#[path = "../checkpoint.rs"]
mod checkpoint;
#[path = "../mtp_state.rs"]
mod mtp_state;
#[path = "../placements.rs"]
mod placements;
#[path = "../serve/mod.rs"]
pub(crate) mod serve;
#[path = "../share.rs"]
mod share;
#[path = "../tower.rs"]
mod tower;

pub use crate::stage_profile::Profile;
pub use checkpoint::Qwen4Checkpoint;
pub use dflash2::{Dflash2, Dflash2Context};

use std::cell::RefCell;
use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress};
use llmcuda_gguf::{GgmlType, GgufFile, LockWhen};
use llmcuda_hip::Hip;
use llmcuda_hip::kernels::gdn::{GdnKernels, GdnScratch};
use llmcuda_hip::kernels::gdn_chunked::{GdnChunkedKernels, GdnChunkedScratch};
use llmcuda_hip::kernels::gq::{Format, GqKernels, Matrix, Span};
use llmcuda_hip::kernels::qwen4::{EngramShape, Indexer, Qwen4Kernels, Streams};
use llmcuda_hip::{HipBuffer, HipStream};
use llmcuda_kernels::quant;
use llmcuda_model::config::{KvCacheType, KvCacheTypes};
use llmcuda_model::{EngramConfig, ModelConfig};

pub use super::EngramPlacement;
use super::left::{self, Left};
use super::{Qwen4Error, err, recent};
use crate::device::hip as device;
use crate::models::qwen35moe::vision::hip as vision;

enum EngramTable {
    Host(Vec<u8>),
    Mapped,
}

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
}

/// One stream mixer's weights.
struct MixerWeights {
    norm: HipBuffer<f32>,
    /// `[rank + streams][wide]` for a layer's mixer, as the file holds it:
    /// the bottleneck rows, then one injection row a stream. `[rank][wide]`
    /// for the head's, which injects nothing.
    down: Mat,
    /// `[wide][rank]`.
    up: Mat,
}

struct GdnWeights {
    /// `[q | k | v | z][hidden]`.
    qkv_gate: Mat,
    /// `[beta | alpha][hidden]`.
    beta_alpha: Mat,
    /// `[channels][kernel]`.
    conv: HipBuffer<f32>,
    a: HipBuffer<f32>,
    dt: HipBuffer<f32>,
    norm: HipBuffer<f32>,
    out: Mat,
}

struct AttnWeights {
    /// Each head's query, then its output gate.
    q: Mat,
    k: Mat,
    v: Mat,
    q_norm: HipBuffer<f32>,
    k_norm: HipBuffer<f32>,
    out: Mat,
    index_q: Mat,
    index_k: Mat,
    index_q_norm: HipBuffer<f32>,
    index_k_norm: HipBuffer<f32>,
}

enum Mixer {
    Gdn(Box<GdnWeights>),
    Attn(Box<AttnWeights>),
}

struct MoeWeights {
    router: Mat,
    /// `[experts][inter][hidden]` each, one format.
    gate: Mat,
    up: Mat,
    /// `[experts][hidden][inter]`.
    down: Mat,
    shared_gate: Mat,
    shared_up: Mat,
    shared_down: Mat,
    /// `[1][hidden]`.
    shared_gate_inp: Mat,
    /// The routed stacks are in mapped host memory.
    host: bool,
    /// The experts this layer's steps used last, on the device: for a host
    /// layer.
    cache: Option<ExpertCache>,
}

/// Device slots for the experts a host layer's steps selected last, a
/// slot an expert of each stack, with the tables that say which
/// (`GqKernels::cache_admit`).
///
/// A decode step selects 8 of a layer's 256 experts and reads them across
/// the bus, about 0.3 ms a layer. Text selects the same experts again and
/// again — a slot's expert stays while it is used — so a step with a cache
/// reads across the bus only the experts it has not seen lately, and the
/// rest from the card. The slots are the model's, not a sequence's: what
/// they hold is weights.
struct ExpertCache {
    slots: usize,
    gate: HipBuffer<u8>,
    up: HipBuffer<u8>,
    down: HipBuffer<u8>,
    /// An expert's slot or -1, `[experts]`.
    slot_of: HipBuffer<i32>,
    /// A slot's expert or -1, and the step it was last used in.
    expert_of: HipBuffer<i32>,
    stamp: HipBuffer<i32>,
    clock: HipBuffer<i32>,
}

impl ExpertCache {
    fn new(
        stream: &Arc<HipStream>,
        w: &MoeWeights,
        experts: usize,
        slots: usize,
    ) -> Result<Self, Qwen4Error> {
        let room = |stack: &Mat| {
            let expert_bytes = Hip::buffer_len(&stack.bytes) / experts;
            Hip::alloc_zeros::<u8>(stream, slots * expert_bytes).map_err(err)
        };
        Ok(Self {
            slots,
            gate: room(&w.gate)?,
            up: room(&w.up)?,
            down: room(&w.down)?,
            slot_of: Hip::upload(stream, &vec![-1i32; experts]).map_err(err)?,
            expert_of: Hip::upload(stream, &vec![-1i32; slots]).map_err(err)?,
            stamp: Hip::alloc_zeros::<i32>(stream, slots).map_err(err)?,
            clock: Hip::alloc_zeros::<i32>(stream, 1).map_err(err)?,
        })
    }

    /// Device bytes of the slots.
    fn bytes(&self) -> usize {
        Hip::buffer_len(&self.gate) + Hip::buffer_len(&self.up) + Hip::buffer_len(&self.down)
    }
}

impl MoeWeights {
    /// What staging this layer's routed stacks takes: the larger of its
    /// halves, the gate and up stacks and the down stack, each stack
    /// rounded up to [`STAGE_ALIGN`]. The buffer holds a half at a time
    /// (`ffn.rs`).
    fn staged_bytes(&self) -> usize {
        let bytes = |m: &Mat| Hip::buffer_len(&m.bytes).next_multiple_of(STAGE_ALIGN);
        (bytes(&self.gate) + bytes(&self.up)).max(bytes(&self.down))
    }
}

/// Where each routed stack starts in the staging buffer.
const STAGE_ALIGN: usize = 256;

/// A pass at least this wide copies a host layer's routed stacks to the
/// device before reading them: the wave-matrix product reads its weights
/// in pieces too small for the bus (a layer's stacks read in place took a
/// pass of 512 positions 720 ms longer, against about 15 ms to copy them).
/// A narrower one reads the experts it selects in place.
const STAGE_MIN_POSITIONS: usize = MMA_MIN_EXPERT_POSITIONS;

struct EngramWeights {
    config: EngramConfig,
    shape: EngramShape,
    table: EngramTable,
    table_ty: GgmlType,
    /// The file the table is read from (the model's, or the one given in
    /// its place) and the table's name in it.
    table_file: Arc<GgufFile>,
    table_name: String,
    key: Mat,
    value: Mat,
    norm_key: HipBuffer<f32>,
    norm_query: HipBuffer<f32>,
    norm_conv: HipBuffer<f32>,
    conv: HipBuffer<f32>,
}

/// Every kernel set a pass launches, compiled once a model.
struct Kernels {
    gq: GqKernels,
    q4: Qwen4Kernels,
    gdn: GdnKernels,
    chunked: GdnChunkedKernels,
}

/// One device's Qwen4 weights, kernels, and the scratch every pass shares.
pub struct Qwen4Model {
    config: ModelConfig,
    file: Arc<GgufFile>,
    eps: f32,
    rope_theta: f32,
    streams: Streams,
    indexer: Indexer,
    embd_ty: GgmlType,
    lm_head: Mat,
    head_mixer: MixerWeights,
    mixers: Vec<[MixerWeights; 2]>,
    layers: Vec<Mixer>,
    moe: Vec<MoeWeights>,
    /// The MTP block, when it was asked for: its layer's weights are the
    /// last of `mixers`, `layers` and `moe`, after the trunk's.
    mtp: Option<mtp::MtpWeights>,
    /// What a DFlash2 drafter has the passes keep for it, with one loaded
    /// (`dflash2`).
    taps: Option<dflash2::Taps>,
    engram: Option<EngramWeights>,
    kernels: Kernels,
    scratch: RefCell<Option<Scratch>>,
    /// Device room for half of one host layer's routed stacks (the gate
    /// and up stacks, or the down stack), which a wide pass copies in
    /// before reading them; `None` with every expert on the device.
    staging: Option<RefCell<HipBuffer<u8>>>,
    /// The layer and half whose stacks `staging` holds, if any: the weights
    /// never change, so a half run over several passes in a row (a group,
    /// see [`Qwen4Pass::run_group`]) is copied in once.
    staged: std::cell::Cell<Option<(usize, ffn::Half)>>,
}

/// Queries whose blocks are scored and chosen at once. A wider pass's go
/// in runs of this many: a score is a query's alone, so the blocks chosen
/// are the same, and the scores' scratch is this many rows of every block
/// rather than a pass's worth — at 512 rows and 131,072 positions, 8 MiB
/// for 64. A multiple of the scoring kernel's tile of 32 rows, so that a
/// run is cut where a tile is.
const INDEX_SCORE_ROWS: usize = 64;

/// Most passes [`Qwen4Pass::run_group`] runs layer by layer at once.
pub const MAX_GROUP: usize = 8;

/// The widest prefill pass the serving runtime builds. All passes share one
/// scratch, sized for the widest.
pub const SERVING_PASS_ROWS: usize = 512;

/// Most widest passes the serving runtime runs as one group, layer by layer
/// ([`Qwen4Pass::run_group`]): a scheduler step grants a sequence at most
/// 2,048 positions, four passes of 512.
pub const SERVING_GROUP_PASSES: usize = 4;

/// Narrowest pass the serving runtime runs in groups: below this a pass's
/// experts are on the vector dots and nothing is shared across a group.
pub(crate) const GROUP_MIN_ROWS: usize = MMA_MIN_EXPERT_POSITIONS;

/// Most sequences one decode pass advances: one. This forward has no
/// batched step ([`Qwen4Pass::run_batch`]); the serving runtime steps its
/// sequences one after another.
pub const MAX_BATCHED_DECODES: usize = 1;

/// The widths of the prefill passes the serving runtime builds, widest
/// first, the widest at most `widest`: every power of two, a pass running
/// exactly its width.
pub(crate) fn serving_widths(widest: usize) -> Vec<usize> {
    let mut widths = Vec::new();
    let mut width = next_piece(widest, widest);
    while width >= 1 {
        widths.push(width);
        width /= 2;
    }
    widths
}

/// How many of `left` positions the serving runtime runs next, its widest
/// pass `widest` rows: the largest power of two no greater than either, a
/// pass being built at every power of two.
pub const fn next_piece(left: usize, widest: usize) -> usize {
    let cap = if left < widest { left } else { widest };
    if cap == 0 {
        return 0;
    }
    1 << (usize::BITS - 1 - cap.leading_zeros())
}

impl Qwen4Model {
    /// Whether this build's forward takes a sequence's images: it does
    /// (`images.rs`).
    pub const SERVES_IMAGES: bool = true;

    /// The model's geometry.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// The residual's geometry.
    pub fn streams(&self) -> Streams {
        self.streams
    }

    /// The sparse-attention indexer's geometry.
    pub fn indexer(&self) -> Indexer {
        self.indexer
    }

    /// The n-gram embedding's configuration and shape, for the code both
    /// forwards share.
    pub(super) fn engram_geometry(&self) -> Option<(EngramConfig, EngramShape)> {
        self.engram.as_ref().map(|e| (e.config, e.shape))
    }

    /// Read an n-gram table held in the file's mapping
    /// ([`EngramPlacement::Mapped`]) into the OS's file cache now, where the
    /// first passes would otherwise read it from the disk a row at a time
    /// (`GgufFile::preload`). Returns the bytes read: none for a table held
    /// any other way, or a model without one.
    pub fn preload_engram(&self) -> u64 {
        let Some((file, table)) = self.mapped_engram() else {
            return 0;
        };
        file.preload(table);
        table.len() as u64
    }

    /// Keep that table in memory while the model lives (`GgufFile::lock`).
    pub fn lock_engram(&self, when: LockWhen) -> Result<(), Qwen4Error> {
        self.mapped_engram()
            .map_or(Ok(()), |(file, table)| file.lock(table, when).map_err(err))
    }

    /// The n-gram table that is read through its file's mapping, and the
    /// file.
    fn mapped_engram(&self) -> Option<(&GgufFile, &[u8])> {
        let e = self.engram.as_ref()?;
        if !matches!(e.table, EngramTable::Mapped) {
            return None;
        }
        let table = e.table_file.tensor_bytes(&e.table_name);
        Some((&e.table_file, table.expect("checked at load")))
    }

    /// Hold the attention caches of every sequence made from here on in
    /// `kv`: binary16 (the default), or q8_0 for both halves, 53% of the
    /// bytes. A sequence keeps the format it was made with.
    pub fn set_kv_cache(&mut self, kv: KvCacheTypes) -> Result<(), Qwen4Error> {
        if kv.k != kv.v {
            return Err(err(format!(
                "the attention caches are both f16 or both q8_0, not K {} and V {}",
                kv.k, kv.v
            )));
        }
        self.config.kv_cache = kv;
        Ok(())
    }

    fn kv_q8(&self) -> bool {
        self.config.kv_cache.k == KvCacheType::Q8_0
    }

    /// Bytes of one `row_dim`-wide row of a `ty` table.
    fn row_bytes(ty: GgmlType, row_dim: usize) -> usize {
        row_dim / ty.block_size() as usize * ty.type_size() as usize
    }

    /// Rows `ids` of a table of `row_dim`-wide rows in format `ty`,
    /// dequantized on the host and appended to `out`.
    fn host_rows(table: &[u8], ty: GgmlType, row_dim: usize, ids: &[u32], out: &mut Vec<f32>) {
        let row_bytes = Self::row_bytes(ty, row_dim);
        for &r in ids {
            let bytes = &table[r as usize * row_bytes..][..row_bytes];
            out.extend(quant::dequantize_tensor(ty, bytes).expect("whole blocks"));
        }
    }
}

/// One sequence's carried state.
pub struct Qwen4State {
    /// A Gated DeltaNet layer's recurrent state, `[value_heads][d][d]`, and
    /// its convolution's carried inputs, `[channels][kernel - 1]`.
    gdn: Vec<(HipBuffer<f32>, HipBuffer<f32>)>,
    /// An attention layer's key and value caches, `max_seq` rows of
    /// `[kv_heads][256]`, binary16 or q8_0 as the model said when this was
    /// made.
    kv: Vec<(HipBuffer<u8>, HipBuffer<u8>)>,
    kv_q8: bool,
    /// `[position, position]` for each pass of a group (one for a single
    /// pass): the first position of the pass, as the indexer kernels read
    /// it.
    d_position: HipBuffer<i32>,
    pub(super) position: usize,
    max_seq: usize,
    engram_history: Option<HipBuffer<f32>>,
    pub(super) recent: Vec<u32>,
    /// An attention layer's indexer block keys and open block's key sum.
    index: Vec<(HipBuffer<f32>, HipBuffer<f32>)>,
    /// The sequence's images, none for text alone.
    images: Option<images::Images>,
    /// With the MTP block loaded: what a sequence keeps for it besides the
    /// last of `kv` and `index`, which are its caches.
    mtp: Option<mtp_state::MtpState>,
    /// What a draft window is taken back to (`qwen4exp/mtp_state.rs`).
    held: mtp_state::Held,
}

impl Qwen4State {
    /// How many positions have been written.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Most positions this state can hold.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Attention layers with caches, the MTP block's last.
    pub(super) fn cache_layers(&self) -> usize {
        self.kv.len()
    }

    /// Bytes of a row of `layer`'s key, value and block key caches: one a
    /// position of the first two, one a block of the third.
    pub(super) fn row_bytes(&self, layer: usize) -> [usize; 3] {
        let (k, v) = &self.kv[layer];
        let (_, open) = &self.index[layer];
        let row = |bytes: usize| bytes / self.max_seq;
        [row(k.len()), row(v.len()), open.len() * size_of::<f32>()]
    }

    /// Bytes of `layer`'s block key cache.
    pub(super) fn block_key_bytes(&self, layer: usize) -> usize {
        size_of::<f32>() * self.index[layer].0.len()
    }

    /// Where those caches start.
    pub(super) fn caches(&self, layer: usize, stream: &Arc<HipStream>) -> [DeviceAddress; 3] {
        let (k, v) = &self.kv[layer];
        let (blocks, _) = &self.index[layer];
        [
            Hip::address(k, stream),
            Hip::address(v, stream),
            Hip::address(blocks, stream),
        ]
    }

    /// Every buffer this state overwrites as it advances, in the order a
    /// checkpoint holds them (`checkpoint.rs`): each Gated DeltaNet layer's
    /// recurrent state and convolution inputs, each indexer's open block
    /// (the MTP block's last), the n-gram convolution's history, the
    /// residual the MTP block reads next.
    pub(super) fn each_carried(
        &self,
        f: &mut dyn FnMut(&HipBuffer<f32>) -> Result<(), Qwen4Error>,
    ) -> Result<(), Qwen4Error> {
        for (recurrent, conv) in &self.gdn {
            f(recurrent)?;
            f(conv)?;
        }
        for (_, open) in &self.index {
            f(open)?;
        }
        if let Some(history) = &self.engram_history {
            f(history)?;
        }
        self.mtp.as_ref().map_or(Ok(()), |m| f(&m.pending))
    }

    /// As [`Self::each_carried`], to write them.
    pub(super) fn each_carried_mut(
        &mut self,
        f: &mut dyn FnMut(&mut HipBuffer<f32>) -> Result<(), Qwen4Error>,
    ) -> Result<(), Qwen4Error> {
        for (recurrent, conv) in &mut self.gdn {
            f(recurrent)?;
            f(conv)?;
        }
        for (_, open) in &mut self.index {
            f(open)?;
        }
        if let Some(history) = &mut self.engram_history {
            f(history)?;
        }
        self.mtp.as_mut().map_or(Ok(()), |m| f(&mut m.pending))
    }
}

/// The scratch of a pass of up to `tokens` positions; every pass of one
/// model shares the widest.
struct Scratch {
    tokens: usize,
    host_rows: Vec<f32>,
    /// Each pass's `[position, position]` of a group, as the kernels read
    /// them.
    host_positions: Vec<i32>,
    /// The residuals of a group's passes after the first, which swap with
    /// `residual` as each pass takes its turn at a layer; grown by
    /// [`Qwen4Pass::reserve_group`].
    group_residual: Vec<HipBuffer<f32>>,
    /// The injection weights a pass's second mixer leaves its layer's last
    /// combine, for a group's passes after the first: they swap with
    /// `bottleneck` as the residuals do.
    group_bottleneck: Vec<HipBuffer<f32>>,
    /// Passes the feed-forward's buffers hold at once: one, or what
    /// [`Qwen4Pass::reserve_group`] grew them to. `ids`, `weights`,
    /// `sorted`, `act`, `sh_gate` and `sh_logit` are that many passes' end
    /// to end, `expert_out` [`DOWN_PASSES`] of them at most.
    group: usize,
    /// Every pass's `mixed` of a group, end to end: what the experts' gate
    /// and up products read. Unused by a pass alone.
    group_mixed: HipBuffer<f32>,
    /// Scratch of the sort in blocks (`GqKernels::sort_blocks`).
    sort_work: HipBuffer<i32>,
    /// What `qa` holds of `mixed` after a pass's routing.
    mixed_copy: Copied,
    embedding: HipBuffer<f32>,
    residual: HipBuffer<f32>,
    normalized: HipBuffer<f32>,
    /// A product input's copy, q8_1 or binary16 ([`Input`]): two, for the
    /// products whose input outlives a second copy.
    qa: HipBuffer<u8>,
    qb: HipBuffer<u8>,
    /// A mixer's bottleneck rows, `[positions][rank + streams]`: the
    /// bottleneck, then the injection weights the layer's combine reads.
    bottleneck: HipBuffer<f32>,
    zero_inject: HipBuffer<f32>,
    gate: HipBuffer<f32>,
    mixed: HipBuffer<f32>,
    block_out: HipBuffer<f32>,

    qkvz: HipBuffer<f32>,
    ba: HipBuffer<f32>,
    gq: HipBuffer<f32>,
    gk: HipBuffer<f32>,
    gv: HipBuffer<f32>,
    beta: HipBuffer<f32>,
    decay: HipBuffer<f32>,
    core: HipBuffer<f32>,
    gated: HipBuffer<f32>,
    gdn_scratch: GdnScratch,
    chunked_scratch: GdnChunkedScratch,

    qfull: HipBuffer<f32>,
    kraw: HipBuffer<f32>,
    vraw: HipBuffer<f32>,
    q: HipBuffer<f32>,
    attn: HipBuffer<f32>,
    part_o: HipBuffer<f32>,
    part_ml: HipBuffer<f32>,
    index_keys: HipBuffer<f32>,
    index_queries: HipBuffer<f32>,
    /// A score a block for each of [`INDEX_SCORE_ROWS`] queries, `stride`
    /// a row. Grown by [`Qwen4Pass::reserve`].
    index_scores: HipBuffer<f32>,
    index_stride: usize,
    /// The first position of each run of [`INDEX_SCORE_ROWS`] queries of a
    /// wider pass, as the selection's kernels read it.
    index_tile_positions: HipBuffer<i32>,
    host_tile_positions: Vec<i32>,
    index_blocks: HipBuffer<i32>,
    /// Where a short pass's selection shortlists its blocks
    /// (`GqKernels::index_select`).
    index_lists: HipBuffer<i32>,

    logits: HipBuffer<f32>,
    ids: HipBuffer<i32>,
    weights: HipBuffer<f32>,
    sorted: HipBuffer<i32>,
    chunks: HipBuffer<i32>,
    nchunks: HipBuffer<i32>,
    /// A step's experts as an expert cache's slots, and the experts to
    /// copy into it (`GqKernels::cache_admit`).
    cache_ids: HipBuffer<i32>,
    cache_copies: HipBuffer<i32>,
    cache_count: HipBuffer<i32>,
    act: HipBuffer<f32>,
    expert_out: HipBuffer<f32>,
    sh_gate: HipBuffer<f32>,
    sh_up: HipBuffer<f32>,
    shared: HipBuffer<f32>,
    sh_logit: HipBuffer<f32>,

    engram_emb: HipBuffer<f32>,
    engram_gate: HipBuffer<f32>,

    /// With the MTP block: a pass's rows of the trunk's residual, each one
    /// position back, and the block's input columns,
    /// `[positions][streams][2 * hidden]`.
    mtp_h: HipBuffer<f32>,
    mtp_cols: HipBuffer<f32>,

    /// With a drafter: a feature row a position, every pass of a group end
    /// to end, summed over the tapped layers as they run (`dflash2`).
    features: HipBuffer<f32>,
}

/// Passes whose routed experts' down products run as one. Their output is
/// 16 KiB a pair, 64 MiB a pass of 512 positions, and nothing else of a
/// pass is as large: a group's gate and up products run over all its
/// passes, its down products this many at a time.
pub(super) const DOWN_PASSES: usize = 4;

/// Names a pass's intermediate tensors as the reference's tap does
/// (`llmcuda_kernels::qwen4`): the name, the layer (`usize::MAX` outside
/// the layers) and the buffer, whose first positions-times-width values
/// are the tensor.
pub type Waypoint<'a> = &'a mut dyn FnMut(&str, usize, &HipBuffer<f32>);

const NO_LAYER: usize = usize::MAX;

/// Which logits are read of the positions a run takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Logits {
    /// The last position's.
    Last,
    /// None: a piece of a prompt before its last, run for what the
    /// sequence keeps of it.
    Nothing,
    /// Every position's, into `row_logits`: a window, whose tokens may not
    /// all be the sequence's for good, so that the MTP block is not given
    /// them yet.
    EveryRow,
}

/// A pass over exactly `tokens` positions.
pub struct Qwen4Pass {
    tokens: usize,
    logits: HipBuffer<f32>,
    /// What of `logits` and `row_logits` the last run made.
    left: Left,
    /// Every row's logits, for a pass that has run a window
    /// ([`Qwen4Pass::run_rows`]).
    row_logits: Option<HipBuffer<f32>>,
}

/// Columns from which a quantized projection runs on the wave matrix
/// multiply rather than the integer vector dots.
const MMA_MIN_COLUMNS: usize = 16;
/// Rows below which a projection stays on the vector dots: a block of the
/// wave-matrix product is 128 rows.
const MMA_MIN_ROWS: usize = 64;
/// Positions from which a pass runs its routed experts on the wave matrix
/// multiply: 8 pairs a position over 256 experts, so that at this width
/// an expert averages one pair.
const MMA_MIN_EXPERT_POSITIONS: usize = 32;

/// What an input's copy buffer holds of it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Copied {
    Nothing,
    /// The q8_1 blocks the vector dots read.
    Q8,
    /// The binary16 columns the wave-matrix products read.
    Half,
}

/// A product's input: fp32 columns, and room for the copy a quantized
/// product reads — q8_1 for the vector dots, binary16 for the wave matrix
/// multiply — made by the first product that needs it and read by every
/// later one of its kind. One buffer: an input's products are all of one
/// kind but where a weight is too small or of a format the wave matrix
/// multiply does not decode, and there the copy is made again.
struct Input<'a> {
    x: Span<'a>,
    ldx: usize,
    cols: usize,
    copy: Span<'a>,
    copied: std::cell::Cell<Copied>,
}

impl<'a> Input<'a> {
    fn new(x: Span<'a>, ldx: usize, cols: usize, copy: Span<'a>) -> Self {
        Self {
            x,
            ldx,
            cols,
            copy,
            copied: std::cell::Cell::new(Copied::Nothing),
        }
    }
}

/// One pass's launches.
struct Run<'a> {
    stream: &'a Arc<HipStream>,
    m: &'a Qwen4Model,
    k: &'a Kernels,
    s: &'a mut Scratch,
    t: usize,
    /// The position of the pass at hand, and which of its group's passes
    /// it is: where its position is in the state's `d_position`.
    pos: usize,
    pass: usize,
    /// Passes this run takes through each layer together.
    group: usize,
    profile: Option<&'a Profile>,
    on: Waypoint<'a>,
}
