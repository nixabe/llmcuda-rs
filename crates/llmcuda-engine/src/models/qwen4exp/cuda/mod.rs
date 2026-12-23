//! `qwen4exp` (Qwen4-35B-A3B) on the CUDA backend.
//!
//! Qwen4 runs Qwen3.6's layers — the same Gated DeltaNet, gated attention and
//! routed MoE blocks, launched here through the same [`crate::models::qwen35moe::block`] code —
//! inside a different residual: `streams` copies of the hidden state, read by
//! a mixer before each block and written by a per-stream combine after it,
//! with an n-gram hash embedding (Engram) added at one layer and no norms
//! anywhere. See `llmcuda_kernels::qwen4`, the CPU reference this is held to,
//! for the arithmetic and its source in llama.cpp.
//!
//! # Three pieces
//!
//! - [`Qwen4Model`]: one device's weights. Loaded once, shared by every
//!   shape.
//! - [`Qwen4Pass`]: the kernels and scratch for a fixed number of positions.
//!   A prefill chunk and a decode step are passes of different widths over
//!   the same model and the same state.
//! - [`Qwen4State`]: one sequence — recurrent state, key/value caches, the
//!   n-gram window and its convolution history.
//!
//! # Where the n-gram table lives
//!
//! The table is a third of the file (10.7 GiB at IQ4_NL) and a position
//! reads sixteen 72-byte rows of it. [`EngramPlacement`] says where those
//! rows come from: device memory, host memory, or the file's mapping. On a
//! host whose disk is slow a mapped row that is not in the page cache costs
//! a seek, sixteen times a token; [`Qwen4Model::preload_engram`] reads the
//! whole table into the page cache ahead of the first pass.
//!
//! # Sparse attention
//!
//! An attention layer reads every earlier position only while the sequence
//! has no more complete blocks than its indexer keeps (2,048 positions and
//! the open block, for the shipped file). Past that each query reads the
//! blocks the indexer scores highest for it, and the open block. The
//! sequence carries one indexer key a block and layer; a pass folds its
//! positions into those, and when any of its queries has more blocks than it
//! keeps, selects per query and attends over gathered rows
//! (`GatedAttentionBlock::forward_sparse`) — a launch a row, where the dense
//! read is one tile.
//!
//! # What is not here
//!
//! The shared prefix tree's snapshots (the runtime keeps its own
//! checkpoints, `checkpoint.rs`), a quantized KV cache, a replacement
//! n-gram table and host-resident experts: those are the HIP forward's.

mod dflash2;
mod images;
mod mtp;

#[path = "../checkpoint.rs"]
mod checkpoint;
#[path = "../mtp_state.rs"]
mod mtp_state;
#[path = "../placements.rs"]
mod placements;
#[path = "../serve.rs"]
pub(crate) mod serve;
#[path = "../tower.rs"]
mod tower;

pub use checkpoint::Qwen4Checkpoint;
pub use dflash2::{Dflash2, Dflash2Context};

use std::borrow::Cow;
use std::mem::ManuallyDrop;
use std::sync::Arc;

use crate::device::cuda as device;
use crate::models::qwen35moe::block::half::HalfStage;
use crate::models::qwen35moe::vision::cuda as vision;
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::attention::AttnDecodeScratch;
use llmcuda_cuda::kernels::hgemm::{HalfWeight, bf16_half_exponent};
use llmcuda_cuda::kernels::lm_head::{
    ARGMAX_BLOCKS, HeadFormat, HeadTensor, LmHeadGeometry, LmHeadKernels,
};
use llmcuda_cuda::kernels::qwen4::{EngramShape, Indexer, Qwen4Kernels, Streams};
use llmcuda_cuda::kernels::qwen4_attn::{self, MaskedAttention};
use llmcuda_cuda::kernels::qwen4_step::{
    BATCH_SLOTS, INDEX_POOL_MAX_POSITIONS, Qwen4SelectKernels, Qwen4StepKernels, SplitMatrix,
};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::quant;
use llmcuda_model::config::LayerKind;
use llmcuda_model::weights::{Directory, Role, WeightSchema};
use llmcuda_model::{EngramConfig, ModelConfig};
use smallvec::SmallVec;

use crate::models::qwen35moe::block::attention::{
    AttentionKernelSet, AttentionLayerWeights, AttnScratch, BatchRead, GatedAttentionBlock,
    KvCache, MaskedRead, RopeSource, SparseBatch, SparseRead,
};
use crate::models::qwen35moe::block::gdn::{
    GdnBlock, GdnGeometry, GdnLayerInt8, GdnLayerWeights, GdnState, ProjQuant, Projection,
};
use crate::models::qwen35moe::block::moe::{MoeBlock, MoeLayerWeights};
use crate::models::qwen35moe::forward::{RMS_EPS_SUFFIX, ROPE_FREQ_BASE_SUFFIX, moe_block_size};
use crate::models::qwen35moe::weights::DeviceWeights;

pub use super::EngramPlacement;
use super::{Qwen4Error, err};

enum EngramTable {
    Device(CudaSlice<u8>),
    Host(<Cuda as Backend>::HostBuffer<u8>),
    Mapped(Arc<GgufFile>),
}

/// The widest prefill pass the serving runtime builds, unless
/// `--prefill-chunk` asks for a narrower one.
///
/// A pass decodes every expert its rows route to once, whatever their
/// number, so the feed-forward's cost a row falls with the width until every
/// expert's tiles are full: measured on the shipped file, a 1,855-token
/// prompt prefills at 2,101 tok/s as pieces of at most 512 rows and at 2,927
/// as one of 2,048. The pass's scratch is 1.4 MiB a row.
pub const SERVING_PASS_ROWS: usize = 2048;

/// Most sequences one decode pass advances: what the blocks' batched steps
/// carry in one launch (`kernels::attention::STEP_SLOTS`,
/// `kernels::gdn::STEP_MAX_BATCH`).
pub const MAX_BATCHED_DECODES: usize = 8;

/// Most passes the serving runtime runs as one group
/// ([`Qwen4Pass::run_group`]): one, this forward sharing nothing across a
/// group; its wide pass takes a whole grant instead.
pub const SERVING_GROUP_PASSES: usize = 1;

/// Narrowest pass the serving runtime would run in groups. Moot here, with
/// groups of one.
pub(crate) const GROUP_MIN_ROWS: usize = MIN_PARTIAL_ROWS;

/// The widths of the prefill passes the serving runtime builds, widest
/// first, the widest at most `widest`: one wide pass, which runs any piece
/// from [`MIN_PARTIAL_ROWS`] rows up to its width, and under that a pass at
/// every power of two.
pub(crate) fn serving_widths(widest: usize) -> Vec<usize> {
    let mut widths = Vec::new();
    let mut width = widest;
    if width >= MIN_PARTIAL_ROWS {
        widths.push(width);
        width = MIN_PARTIAL_ROWS - 1;
    }
    width = next_piece(width, width);
    while width >= 1 {
        widths.push(width);
        width /= 2;
    }
    widths
}

/// Fewest positions a wide pass runs as a piece narrower than itself: the
/// width from which a pass takes the tensor cores, so that a piece runs the
/// kernels an exact pass of its length would.
pub const MIN_PARTIAL_ROWS: usize = llmcuda_cuda::kernels::mma::MMA_SPLIT_TOKENS;

/// How many of `left` positions a runtime runs next, holding one wide pass
/// of `widest` rows and a pass at every power of two below
/// [`MIN_PARTIAL_ROWS`]: as much as the wide pass takes, less whatever keeps
/// the rest from being a tail too short for it, and under the minimum the
/// largest power of two that fits.
///
/// A prompt of at least [`MIN_PARTIAL_ROWS`] positions is so cut into wide
/// pieces alone. That matters more than its launch count suggests: a pass
/// decodes every expert a row of it routes to, once, so six narrow passes
/// over a 63-position tail read more expert weights than one pass over a
/// thousand positions does.
pub const fn next_piece(left: usize, widest: usize) -> usize {
    if widest >= MIN_PARTIAL_ROWS && left >= MIN_PARTIAL_ROWS {
        let take = if left < widest { left } else { widest };
        if left > take && left - take < MIN_PARTIAL_ROWS && left >= 2 * MIN_PARTIAL_ROWS {
            return left - MIN_PARTIAL_ROWS;
        }
        return take;
    }
    let cap = if left < widest { left } else { widest };
    if cap == 0 {
        return 0;
    }
    // The largest power of two no greater than `cap`.
    1 << (usize::BITS - 1 - cap.leading_zeros())
}

struct Proj {
    bytes: CudaSlice<u8>,
    ty: GgmlType,
    /// The power of two a bf16 tensor is scaled by on its way to the fp16
    /// tensor cores (`bf16_half_exponent`); zero for every other format.
    half_exponent: i32,
}

impl Proj {
    /// The tensor as the fp16 GEMM reads it, for bf16 or K-quant weights.
    fn half(&self) -> Option<HalfWeight<'_>> {
        match self.ty {
            GgmlType::Bf16 => Some(HalfWeight::Bf16 {
                bytes: &self.bytes,
                exponent: self.half_exponent,
            }),
            GgmlType::Q6K if llmcuda_cuda::kernels::hgemm::K_QUANTS => {
                Some(HalfWeight::Q6K { bytes: &self.bytes })
            }
            GgmlType::Q5K if llmcuda_cuda::kernels::hgemm::K_QUANTS => {
                Some(HalfWeight::Q5K { bytes: &self.bytes })
            }
            GgmlType::Q4K if llmcuda_cuda::kernels::hgemm::K_QUANTS => {
                Some(HalfWeight::Q4K { bytes: &self.bytes })
            }
            _ => None,
        }
    }

    fn view(&self) -> Result<Projection<'_>, Qwen4Error> {
        Ok(match self.ty {
            GgmlType::Q8_0 => Projection::Q8_0(&self.bytes),
            ty => Projection::Quant(
                &self.bytes,
                ProjQuant::from_ggml(ty)
                    .ok_or_else(|| err(format!("no projection kernel reads {}", ty.name())))?,
            ),
        })
    }
}

/// A Q8_0 matrix in the split int8 layout: the quants contiguous, one fp16
/// scale a 32-element block beside them. The same bytes as the file's
/// layout, which is not kept. See [`GdnLayerInt8`].
struct Split {
    q: CudaSlice<i8>,
    s: CudaSlice<u16>,
}

/// A mixer projection whose input is the wide residual: repacked when the
/// file stores it Q8_0, and otherwise as stored.
enum Matrix {
    Split(Split),
    Stored(Proj),
}

impl Split {
    fn matrix(&self) -> SplitMatrix<'_> {
        SplitMatrix {
            quants: &self.q,
            scales: &self.s,
        }
    }
}

impl Matrix {
    fn load(
        gdn: &GdnBlock,
        stream: &Arc<CudaStream>,
        bytes: &[u8],
        ty: GgmlType,
        elements: usize,
    ) -> Result<Self, Qwen4Error> {
        let stored = Cuda::upload(stream, bytes).map_err(err)?;
        Ok(if ty == GgmlType::Q8_0 {
            let (q, s) = gdn.repack_q8_0(stream, &stored, elements).map_err(err)?;
            Self::Split(Split { q, s })
        } else {
            Self::Stored(Proj {
                bytes: stored,
                ty,
                half_exponent: if ty == GgmlType::Bf16 {
                    bf16_half_exponent(bytes)
                } else {
                    0
                },
            })
        })
    }
}

/// One stream mixer's weights.
struct MixerWeights {
    /// `[streams][hidden]` gains.
    norm: CudaSlice<f32>,
    /// `[rank][wide]`.
    down: Matrix,
    /// `[streams][wide]`: the injection rows, absent for the head's mixer.
    inject: Option<Matrix>,
    /// `[wide][rank]`, as stored: what a narrow pass reads, its 256-wide
    /// input being narrower than the split GEMV's step.
    up: Proj,
    /// `up` repacked for the tensor cores, when it is Q8_0.
    up_split: Option<Split>,
}

struct EngramWeights {
    config: EngramConfig,
    shape: EngramShape,
    table: EngramTable,
    key: Proj,
    value: Proj,
    norm_key: CudaSlice<f32>,
    norm_query: CudaSlice<f32>,
    norm_conv: CudaSlice<f32>,
    /// `[wide][kernel]`, oldest tap first.
    conv: CudaSlice<f32>,
}

/// One attention layer's indexer weights.
struct IndexerWeights {
    /// `[heads * dim][hidden]`.
    q_proj: Proj,
    /// `[dim][hidden]`.
    k_proj: Proj,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    /// At least every block key's Euclidean norm: a key is normalized to a
    /// root mean square of one and scaled by `k_norm`, then rotated.
    key_bound: f32,
}

/// One device's Qwen4 weights.
pub struct Qwen4Model {
    config: ModelConfig,
    eps: f32,
    rope_theta: f32,
    streams: Streams,
    /// The per-head attention norms. Never read here: the attention layers'
    /// weights alias it, so it has to live as long as they do.
    _arena: DeviceWeights,
    token_embd: Proj,
    lm_head: CudaSlice<u8>,
    lm_head_format: HeadFormat,
    head_mixer: MixerWeights,
    /// `[layer]`: the mixer before the token mixer, then the one before the
    /// feed-forward.
    mixers: Vec<[MixerWeights; 2]>,
    gdn: Vec<GdnLayerWeights>,
    /// A Gated DeltaNet layer's three projections repacked, when the file
    /// stores all three Q8_0; they are then resident in no other form.
    gdn_int8: Vec<Option<GdnLayerInt8>>,
    attention: Vec<Arc<AttentionLayerWeights>>,
    /// One an attention layer, in layer order.
    indexers: Vec<IndexerWeights>,
    indexer: Indexer,
    moe: Vec<MoeLayerWeights>,
    engram: Option<EngramWeights>,
    /// The MTP block's own weights, when it was loaded to draft with; its
    /// layer's are the last of `mixers`, `attention`, `indexers` and `moe`.
    mtp: Option<mtp::MtpWeights>,
}

/// The table and the host experts are the HIP build's forward's.
fn refuse_hip_only(
    table: Option<&Arc<GgufFile>>,
    host_expert_layers: usize,
) -> Result<(), Qwen4Error> {
    if table.is_some() {
        return Err(err(
            "this build reads the n-gram table from the model file only",
        ));
    }
    if host_expert_layers > 0 {
        return Err(err("this build holds every routed expert on the device"));
    }
    Ok(())
}

impl Qwen4Model {
    /// [`Self::load_with_table`] for a server: with `mtp`, the MTP block is
    /// loaded too, to draft with ([`Qwen4Pass::draft`]).
    pub fn load_serving(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Arc<GgufFile>,
        placement: EngramPlacement,
        table: Option<&Arc<GgufFile>>,
        host_expert_layers: usize,
        mtp: bool,
    ) -> Result<Self, Qwen4Error> {
        refuse_hip_only(table, host_expert_layers)?;
        let mut config = ModelConfig::from_gguf(file).map_err(err)?;
        if let Some(q4) = config.get_mut::<llmcuda_model::Qwen4Config>() {
            q4.mtp_block = mtp;
        }
        Self::load_with(ctx, stream, file, config, placement)
    }

    /// Whether this build's forward takes a sequence's images: it does
    /// (`images.rs`).
    pub const SERVES_IMAGES: bool = true;

    /// Upload every tensor the trunk reads.
    ///
    /// `file` is the first shard of a `qwen4exp` GGUF. `placement` says where
    /// the n-gram table goes; see [`EngramPlacement`].
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Arc<GgufFile>,
        placement: EngramPlacement,
    ) -> Result<Self, Qwen4Error> {
        let config = ModelConfig::from_gguf(file).map_err(err)?;
        Self::load_with(ctx, stream, file, config, placement)
    }

    /// As [`Self::load`], with the n-gram table read from `table` in place of
    /// `file` when one is given, and the routed experts of the first
    /// `host_expert_layers` layers in host memory. This build reads the table
    /// from the model file only and holds every expert on the device, and
    /// refuses either.
    pub fn load_with_table(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Arc<GgufFile>,
        placement: EngramPlacement,
        table: Option<&Arc<GgufFile>>,
        host_expert_layers: usize,
    ) -> Result<Self, Qwen4Error> {
        refuse_hip_only(table, host_expert_layers)?;
        Self::load(ctx, stream, file, placement)
    }

    /// A cache of the experts held in host memory, which this build has
    /// none of: nothing is made, whatever `slots` asks.
    pub fn cache_host_experts(
        &mut self,
        _stream: &Arc<CudaStream>,
        _slots: usize,
    ) -> Result<usize, Qwen4Error> {
        Ok(0)
    }

    /// The attention caches' format. This build holds them in binary16
    /// only, and refuses another.
    pub fn set_kv_cache(
        &mut self,
        kv: llmcuda_model::config::KvCacheTypes,
    ) -> Result<(), Qwen4Error> {
        if kv != llmcuda_model::config::KvCacheTypes::F16 {
            return Err(err(format!(
                "this build holds the attention caches in f16 only, not K {} and V {}",
                kv.k, kv.v
            )));
        }
        Ok(())
    }

    /// As [`Self::load`], with a configuration the caller has already read
    /// from `file` and may have set serving choices on. A test narrows the
    /// indexer's budget here, so that a short prompt reads sparsely.
    pub fn load_with(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Arc<GgufFile>,
        config: ModelConfig,
        placement: EngramPlacement,
    ) -> Result<Self, Qwen4Error> {
        let q4 = config
            .get::<llmcuda_model::Qwen4Config>()
            .copied()
            .ok_or_else(|| err(format!("`{}` is not qwen4exp", config.architecture)))?;
        // The MTP block is loaded only when it is to draft: its weights and
        // its own caches are nothing the trunk reads.
        let with_mtp = q4.mtp_block;
        if with_mtp && config.mtp_layers() != 1 {
            return Err(err(format!(
                "the file has {} MTP blocks, and drafting needs its one",
                config.mtp_layers()
            )));
        }
        let schema = if with_mtp {
            WeightSchema::with_mtp(&config)
        } else {
            WeightSchema::new(&config)
        };
        let directory = schema
            .resolve(file)
            .map_err(|e| err(format!("{} tensors do not match the schema", e.len())))?;
        let get_f32 = |suffix: &str| {
            let key = config.hparam_key(suffix);
            file.get_f32(&key)
                .ok_or_else(|| err(format!("GGUF `{key}` is missing")))
        };
        let eps = get_f32(RMS_EPS_SUFFIX)?;
        let rope_theta = get_f32(ROPE_FREQ_BASE_SUFFIX)?;

        let hidden = config.hidden_size as usize;
        let streams = Streams {
            hidden,
            streams: q4.streams as usize,
            rank: q4.mixer_rank as usize,
        };
        let wide = streams.wide();

        // The MTP block drafts and nothing else, so its projections give up
        // the file's K-quant values for the Q8_0 kernels the trunk runs.
        let mtp_q8_0 = with_mtp && !mtp_as_stored();
        let loader = Loader {
            stream,
            file,
            directory: &directory,
            as_q8_0: mtp_q8_0.then_some(config.num_layers),
        };

        // --- the globals --------------------------------------------------
        let token_embd = loader.proj(Role::TokenEmbedding, None)?;
        let lm = loader.proj(Role::LmHead, None)?;
        let lm_head_format = match lm.ty {
            GgmlType::Q8_0 => HeadFormat::Q8_0,
            GgmlType::Bf16 => HeadFormat::Bf16,
            GgmlType::Q6K => HeadFormat::Q6K,
            GgmlType::F16 => HeadFormat::F16,
            GgmlType::Q4_0 => HeadFormat::Q4_0,
            GgmlType::Q4K => HeadFormat::Q4K,
            GgmlType::Q5K => HeadFormat::Q5K,
            ty => return Err(err(format!("no LM head kernel reads {}", ty.name()))),
        };
        // Compiled for its repacker; the passes build their own.
        let repacker =
            GdnBlock::new(ctx, GdnGeometry::from_config(&config, 1, eps)).map_err(err)?;
        let up_of = |role: Role, layer: Option<u32>| -> Result<(Proj, Option<Split>), Qwen4Error> {
            let up = loader.proj(role, layer)?;
            let split = match up.ty {
                GgmlType::Q8_0 => {
                    let (q, s) = repacker
                        .repack_q8_0(stream, &up.bytes, wide * streams.rank)
                        .map_err(err)?;
                    Some(Split { q, s })
                }
                _ => None,
            };
            Ok((up, split))
        };
        let head_mixer = {
            let (bytes, ty) = loader.raw(Role::HcHeadDown, None)?;
            let (up, up_split) = up_of(Role::HcHeadUp, None)?;
            MixerWeights {
                norm: loader.floats(Role::HcHeadNorm, None)?,
                down: Matrix::load(&repacker, stream, &bytes, ty, streams.rank * wide)?,
                inject: None,
                up,
                up_split,
            }
        };

        // --- the layers ---------------------------------------------------
        let (arena, _) = DeviceWeights::load_where(ctx, stream, file, &directory, |role| {
            matches!(role, Role::AttnQNorm | Role::AttnKNorm)
        })
        .map_err(err)?;
        let attn_kernels = Arc::new(AttentionKernelSet::new(ctx, &config, 1).map_err(err)?);
        let moe_geometry = MoeBlock::geometry_for(&config, moe_block_size(WIDE_PASS), WIDE_PASS)
            .ok_or_else(|| err("qwen4exp without a routed feed-forward is not supported"))?;

        let (mut mixers, mut gdn, mut attention, mut moe) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut gdn_int8 = Vec::new();
        let mut indexers = Vec::new();
        let indexer = Indexer {
            heads: q4.indexer_heads as usize,
            dim: q4.indexer_head_dim as usize,
            block: q4.sparse_block as usize,
            keep: (q4.sparse_budget / q4.sparse_block) as usize,
            rope_dim: config.attention.rope_dim as usize,
            theta: rope_theta,
            eps,
        };
        // The MTP block's own layer follows the trunk's: an attention layer.
        for layer in 0..config.num_layers + u32::from(with_mtp) {
            let l = Some(layer);
            let mixer = |norm, down_inject, up| -> Result<MixerWeights, Qwen4Error> {
                // `down_inject` is the bottleneck rows followed by one row a
                // stream; a row is whole quantization blocks, so each half is
                // a byte range.
                let (bytes, ty) = loader.raw(down_inject, l)?;
                let row = bytes.len() / streams.bottleneck_row();
                if bytes.len() != row * streams.bottleneck_row() {
                    return Err(err(format!("blk.{layer} {down_inject} is not whole rows")));
                }
                let split = streams.rank * row;
                let (up, up_split) = up_of(up, l)?;
                Ok(MixerWeights {
                    norm: loader.floats(norm, l)?,
                    down: Matrix::load(
                        &repacker,
                        stream,
                        &bytes[..split],
                        ty,
                        streams.rank * wide,
                    )?,
                    inject: Some(Matrix::load(
                        &repacker,
                        stream,
                        &bytes[split..],
                        ty,
                        streams.streams * wide,
                    )?),
                    up,
                    up_split,
                })
            };
            mixers.push([
                mixer(Role::HcAttnNorm, Role::HcAttnDownInject, Role::HcAttnUp)?,
                mixer(Role::HcFfnNorm, Role::HcFfnDownInject, Role::HcFfnUp)?,
            ]);
            let kind = if layer < config.num_layers {
                config.layer_kind(layer)
            } else {
                LayerKind::GatedAttention
            };
            match kind {
                LayerKind::GatedDeltaNet => {
                    type SplitPair = (CudaSlice<i8>, CudaSlice<u16>);
                    let mut w =
                        GdnLayerWeights::upload(stream, file, &directory, layer).map_err(err)?;
                    let repack_one = |role: Role,
                                      slot: &mut Option<CudaSlice<u8>>,
                                      fmt: ProjQuant|
                     -> Result<Option<SplitPair>, Qwen4Error> {
                        if fmt != ProjQuant::Q8_0 {
                            return Ok(None);
                        }
                        let raw = slot.as_ref().expect("uploaded above");
                        let repacked = repacker
                            .repack_projection(stream, role, raw, fmt)
                            .map_err(err)?;
                        // Every width reads the repack; the file's layout is
                        // not kept beside it.
                        *slot = None;
                        Ok(Some(repacked))
                    };
                    let qkv = repack_one(Role::GdnQkv, &mut w.qkv, w.qkv_fmt)?;
                    let gate = repack_one(Role::GdnGate, &mut w.gate, w.gate_fmt)?;
                    let out = repack_one(Role::GdnOut, &mut w.out, w.out_fmt)?;
                    gdn_int8.push(GdnLayerInt8::from_options(qkv, gate, out));
                    gdn.push(w)
                }
                LayerKind::GatedAttention => {
                    let largest = loader
                        .host_floats(Role::IndexerKNorm, l)?
                        .iter()
                        .fold(0.0f32, |m, w| m.max(w.abs()));
                    indexers.push(IndexerWeights {
                        q_proj: loader.proj(Role::IndexerQProj, l)?,
                        k_proj: loader.proj(Role::IndexerKProj, l)?,
                        q_norm: loader.floats(Role::IndexerQNorm, l)?,
                        k_norm: loader.floats(Role::IndexerKNorm, l)?,
                        key_bound: largest * (indexer.dim as f32).sqrt() * 1.0001,
                    });
                    let build = if mtp_q8_0 && layer == config.num_layers {
                        GatedAttentionBlock::new_as_q8_0
                    } else {
                        GatedAttentionBlock::new
                    };
                    attention.push(
                        build(
                            Arc::clone(&attn_kernels),
                            stream,
                            &arena,
                            file,
                            &directory,
                            &config,
                            layer,
                            1,
                            eps,
                            rope_theta,
                        )
                        .map_err(err)?
                        .shared_weights(),
                    )
                }
            }
            moe.push(
                MoeLayerWeights::upload(stream, file, &directory, layer, &moe_geometry)
                    .map_err(err)?,
            );
        }

        // --- the n-gram embedding -----------------------------------------
        let engram = match q4.engram {
            None => None,
            Some(e) => {
                let l = Some(e.layer);
                let shape = EngramShape {
                    row_dim: e.row_dim as usize,
                    heads: e.heads() as usize,
                    kernel: e.conv_kernel as usize,
                    dilation: e.ngram as usize,
                };
                let (table_bytes, table_ty) = loader.raw(Role::EngramTable, None)?;
                let table_bytes: &[u8] = &table_bytes;
                if table_ty != GgmlType::Iq4Nl
                    || table_bytes.len() as u64 != e.table_rows * shape.row_bytes() as u64
                {
                    return Err(err(format!(
                        "the n-gram table is {}, {} bytes; only IQ4_NL is read",
                        table_ty.name(),
                        table_bytes.len()
                    )));
                }
                let table = match placement {
                    EngramPlacement::Device => {
                        EngramTable::Device(Cuda::upload(stream, table_bytes).map_err(err)?)
                    }
                    EngramPlacement::Host => {
                        // SAFETY: every byte is written by the copy below
                        // before the buffer is read.
                        let mut pinned = unsafe { Cuda::alloc_host::<u8>(ctx, table_bytes.len()) }
                            .map_err(err)?;
                        Cuda::host_slice_mut(&mut pinned)
                            .map_err(err)?
                            .copy_from_slice(table_bytes);
                        EngramTable::Host(pinned)
                    }
                    EngramPlacement::Mapped => EngramTable::Mapped(Arc::clone(file)),
                };
                // The kernel is stored `[kernel, wide]` in whatever float
                // type the converter kept; the convolution reads fp32.
                let (conv_bytes, conv_ty) = loader.raw(Role::EngramConv1d, l)?;
                let conv = quant::dequantize_tensor(conv_ty, &conv_bytes).map_err(err)?;
                if conv.len() != wide * shape.kernel {
                    return Err(err("the n-gram convolution kernel has the wrong shape"));
                }
                Some(EngramWeights {
                    config: e,
                    shape,
                    table,
                    key: loader.proj(Role::EngramKey, l)?,
                    value: loader.proj(Role::EngramValue, l)?,
                    norm_key: loader.floats(Role::EngramNormKey, l)?,
                    norm_query: loader.floats(Role::EngramNormQuery, l)?,
                    norm_conv: loader.floats(Role::EngramNormConv, l)?,
                    conv: Cuda::upload(stream, &conv).map_err(err)?,
                })
            }
        };

        let mtp = if with_mtp {
            let l = Some(config.num_layers);
            let (bytes, ty) = loader.raw(Role::MtpHcHeadDown, l)?;
            let (up, up_split) = up_of(Role::MtpHcHeadUp, l)?;
            let (eh_bytes, eh_ty) = loader.raw(Role::MtpEhProj, l)?;
            let eh_proj = Matrix::load(&repacker, stream, &eh_bytes, eh_ty, hidden * 2 * hidden)?;
            if let Matrix::Stored(stored) = &eh_proj {
                // The projection reads it through the GEMV's view.
                stored.view()?;
            }
            Some(mtp::MtpWeights {
                eh_proj,
                enorm: loader.floats(Role::MtpENorm, l)?,
                hnorm: loader.floats(Role::MtpHNorm, l)?,
                head: MixerWeights {
                    norm: loader.floats(Role::MtpHcHeadNorm, l)?,
                    down: Matrix::load(&repacker, stream, &bytes, ty, streams.rank * wide)?,
                    inject: None,
                    up,
                    up_split,
                },
            })
        } else {
            None
        };

        Ok(Self {
            config,
            eps,
            rope_theta,
            streams,
            _arena: arena,
            token_embd,
            lm_head: lm.bytes,
            lm_head_format,
            head_mixer,
            mixers,
            gdn,
            gdn_int8,
            attention,
            indexers,
            indexer,
            moe,
            engram,
            mtp,
        })
    }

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
        let Some(EngramTable::Mapped(file)) = self.engram.as_ref().map(|e| &e.table) else {
            return 0;
        };
        let table = file
            .tensor_bytes(Role::EngramTable.suffix())
            .expect("checked at load");
        file.preload(table);
        table.len() as u64
    }

    /// One position's gathered n-gram embedding rows, dequantized on the
    /// host, appended to `out`.
    fn host_rows(&self, e: &EngramWeights, rows: &[u32], out: &mut Vec<f32>) {
        let row_bytes = e.shape.row_bytes();
        let table: &[u8] = match &e.table {
            EngramTable::Host(pinned) => {
                Cuda::host_slice(pinned).expect("no copy is pending on the table")
            }
            EngramTable::Mapped(file) => file
                .tensor_bytes(Role::EngramTable.suffix())
                .expect("checked at load"),
            EngramTable::Device(_) => unreachable!("device rows are gathered by a kernel"),
        };
        for &r in rows {
            let bytes = &table[r as usize * row_bytes..][..row_bytes];
            out.extend(quant::dequantize_row_iq4_nl(bytes).expect("whole blocks"));
        }
    }
}

struct Loader<'a> {
    stream: &'a Arc<CudaStream>,
    file: &'a GgufFile,
    directory: &'a Directory<'a>,
    /// The layer whose quantized projections are encoded again as Q8_0 as
    /// they are read: the MTP block's, unless it is kept as stored
    /// ([`mtp_as_stored`]).
    as_q8_0: Option<u32>,
}

/// `LLMCUDA_QWEN4_MTP_EXACT=1`: read the MTP block's projections in the
/// formats the file stores them in, for A/B against the Q8_0 encoding.
fn mtp_as_stored() -> bool {
    std::env::var("LLMCUDA_QWEN4_MTP_EXACT").as_deref() == Ok("1")
}

impl<'a> Loader<'a> {
    /// A tensor's bytes and format: the file's, or for a quantized
    /// projection of the layer in `as_q8_0`, Q8_0
    /// (`quant::requantize_q8_0`).
    fn raw(&self, role: Role, layer: Option<u32>) -> Result<(Cow<'a, [u8]>, GgmlType), Qwen4Error> {
        let missing = || err(format!("missing tensor {role} (layer {layer:?})"));
        let entry = self.directory.find(role, layer).ok_or_else(missing)?;
        let bytes = self
            .file
            .tensor_bytes(&entry.spec.name)
            .ok_or_else(missing)?;
        let ty = entry.info.ggml_type;
        let dense = matches!(
            ty,
            GgmlType::Q8_0 | GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16
        );
        if layer.is_some() && layer == self.as_q8_0 && !dense {
            let q8 = quant::requantize_q8_0(ty, bytes)
                .map_err(|e| err(format!("{role} (layer {layer:?}) as Q8_0: {e}")))?;
            return Ok((Cow::Owned(q8), GgmlType::Q8_0));
        }
        Ok((Cow::Borrowed(bytes), ty))
    }

    fn proj(&self, role: Role, layer: Option<u32>) -> Result<Proj, Qwen4Error> {
        let (bytes, ty) = self.raw(role, layer)?;
        Ok(Proj {
            bytes: Cuda::upload(self.stream, &bytes[..]).map_err(err)?,
            ty,
            half_exponent: if ty == GgmlType::Bf16 {
                bf16_half_exponent(&bytes)
            } else {
                0
            },
        })
    }

    fn host_floats(&self, role: Role, layer: Option<u32>) -> Result<Vec<f32>, Qwen4Error> {
        let (bytes, ty) = self.raw(role, layer)?;
        if ty != GgmlType::F32 {
            return Err(err(format!("{role} is {}, expected f32", ty.name())));
        }
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect())
    }

    fn floats(&self, role: Role, layer: Option<u32>) -> Result<CudaSlice<f32>, Qwen4Error> {
        Cuda::upload(self.stream, &self.host_floats(role, layer)?).map_err(err)
    }
}

/// One sequence's carried state.
pub struct Qwen4State {
    gdn: Vec<GdnState>,
    kv: Vec<KvCache>,
    /// `[position, position]`: the cache slot and the rotary base, which
    /// differ only for image-bearing sequences.
    d_position: CudaSlice<i32>,
    slot_view: ManuallyDrop<CudaSlice<i32>>,
    rope_view: ManuallyDrop<CudaSlice<i32>>,
    pub(super) position: usize,
    max_seq: usize,
    /// The n-gram convolution's history, `[history][wide]`, oldest first.
    engram_history: Option<CudaSlice<f32>>,
    /// The last `ngram - 1` tokens, oldest first.
    pub(super) recent: Vec<u32>,
    /// An attention layer's indexer block keys, `[max_seq / block][dim]`,
    /// and the open block's raw-key sum, `[dim]`.
    index: Vec<(CudaSlice<f32>, CudaSlice<f32>)>,
    /// The sequence's images and the rotary positions they give its rows;
    /// `None` for text.
    images: Option<images::Images>,
    /// What the MTP block keeps for the sequence besides its caches, which
    /// are the last of `kv` and `index`; `None` without the block.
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

    /// Every buffer this state overwrites as it advances, in the order a
    /// checkpoint holds them (`checkpoint.rs`): each Gated DeltaNet layer's
    /// recurrent state and convolution inputs, each indexer's open block
    /// (the MTP block's last), the n-gram convolution's history, and the
    /// trunk residual the MTP block reads next.
    pub(super) fn each_carried(
        &self,
        f: &mut dyn FnMut(&CudaSlice<f32>) -> Result<(), Qwen4Error>,
    ) -> Result<(), Qwen4Error> {
        for layer in &self.gdn {
            f(&layer.recurrent)?;
            f(&layer.conv)?;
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
        f: &mut dyn FnMut(&mut CudaSlice<f32>) -> Result<(), Qwen4Error>,
    ) -> Result<(), Qwen4Error> {
        for layer in &mut self.gdn {
            f(&mut layer.recurrent)?;
            f(&mut layer.conv)?;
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

/// Names a pass's intermediate tensors as the reference's tap does.
pub type Waypoint<'a> = &'a mut dyn FnMut(&str, usize, &CudaSlice<f32>);

const NO_LAYER: usize = usize::MAX;

/// A pass width at which every block takes its tensor-core form. The model
/// uploads the feed-forward weights for a geometry this wide, so that the
/// shared expert's int8 repack is built once, at load, for whichever pass
/// wants it.
const WIDE_PASS: usize = 512;

/// A batched step's head: one row of logits a sequence.
struct BatchHead {
    lm_head: LmHeadKernels,
    /// `[tokens][vocab]`.
    logits: CudaSlice<f32>,
    greedy: Greedy,
}

/// The device argmax's scratch and result for `rows` rows of logits.
struct Greedy {
    /// `[rows][ARGMAX_BLOCKS]`, a block's best value and its index.
    values: CudaSlice<f32>,
    indices: CudaSlice<i32>,
    /// `[rows]`.
    out: CudaSlice<i32>,
}

impl Greedy {
    fn new(stream: &Arc<CudaStream>, rows: usize) -> Result<Self, Qwen4Error> {
        Ok(Self {
            values: Cuda::alloc_zeros::<f32>(stream, rows * ARGMAX_BLOCKS).map_err(err)?,
            indices: Cuda::alloc_zeros::<i32>(stream, rows * ARGMAX_BLOCKS).map_err(err)?,
            out: Cuda::alloc_zeros::<i32>(stream, rows).map_err(err)?,
        })
    }

    /// `host[i] = argmax(logits[i])` for the first `host.len()` rows of
    /// `[rows][vocab]`, ties to the lower id.
    fn choose(
        &mut self,
        stream: &Arc<CudaStream>,
        kernels: &LmHeadKernels,
        logits: &CudaSlice<f32>,
        vocab: usize,
        host: &mut [i32],
    ) -> Result<(), Qwen4Error> {
        for i in 0..host.len() {
            // SAFETY: row `i` of `logits`, of the two `[rows][ARGMAX_BLOCKS]`
            // scratch arrays and of `out`, all owned by the pass and none
            // used whole while the views are.
            let row = unsafe {
                crate::device::cuda::viewslice::subslice(stream, logits, i * vocab, vocab)
            };
            let mut values = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &self.values,
                    i * ARGMAX_BLOCKS,
                    ARGMAX_BLOCKS,
                )
            };
            let mut indices = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &self.indices,
                    i * ARGMAX_BLOCKS,
                    ARGMAX_BLOCKS,
                )
            };
            let mut out =
                unsafe { crate::device::cuda::viewslice::subslice(stream, &self.out, i, 1) };
            kernels
                .argmax(stream, &row, vocab, &mut values, &mut indices, &mut out)
                .map_err(err)?;
        }
        Cuda::copy_to_host(stream, &self.out, 0, host).map_err(err)
    }
}

/// Which buffer a combine adds to the streams.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockOut {
    /// The token embedding, at unit weight.
    Embedding,
    Gdn,
    Attention,
    Ffn,
}

/// The kernels and scratch for passes of exactly `tokens` positions.
pub struct Qwen4Pass {
    tokens: usize,
    /// Positions the run in progress holds: `tokens`, or fewer for a prompt
    /// piece run through a wide pass ([`Self::takes`]).
    rows: usize,
    q4: Qwen4Kernels,
    /// The narrow pass's own kernels: the mixer in two launches and the
    /// indexer's rotation across threads. `None` for a pass wide enough to
    /// take the tensor cores.
    step: Option<Qwen4StepKernels>,
    /// The indexer's selection in two launches, scored across the card,
    /// and a wide pass's block keys a block of the grid each.
    select: Qwen4SelectKernels,
    /// Whether a wide pass's block keys are made on one block instead
    /// (`LLMCUDA_QWEN4_POOL_SERIAL=1`): the same keys.
    pool_serial: bool,
    /// Whether a wide pass scores every block in fp32 instead of on the
    /// tensor cores with the near ones settled in fp32
    /// (`LLMCUDA_QWEN4_SCORE_FP32=1`): the same blocks.
    score_fp32: bool,
    /// The fp16 tensor-core GEMM for the bf16 projections — the n-gram
    /// embedding's two and the indexer's two — in a pass wide enough to
    /// take the tensor cores.
    half: Option<HalfStage>,
    gdn: GdnBlock,
    attention: Vec<GatedAttentionBlock>,
    attn_scratch: AttnScratch,
    moe: MoeBlock,
    lm_head: LmHeadKernels,
    embed_q8_0: CudaFunction,
    embed_quant: CudaFunction,

    d_tokens: CudaSlice<i32>,
    embedding: CudaSlice<f32>,
    residual: CudaSlice<f32>,
    normalized: CudaSlice<f32>,
    bottleneck: CudaSlice<f32>,
    inject: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    mixed: CudaSlice<f32>,
    /// What a block writes besides the output this path reads.
    discard: CudaSlice<f32>,
    /// Zeros: the residual's starting value, and the injection weights that
    /// make its first combine a plain add of the embedding.
    zero_wide: CudaSlice<f32>,
    zero_inject: CudaSlice<f32>,
    ffn_out: CudaSlice<f32>,
    final_hidden: CudaSlice<f32>,
    last_hidden: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    /// What a batched step adds: a head over every row. See
    /// [`Self::enable_batch`].
    batch: Option<BatchHead>,
    /// Which sequences of a batched step read sparsely at the layer running.
    batch_sparse: Vec<bool>,
    /// Whether a batched step runs what belongs to a sequence — its
    /// indexer's pool and selection, its attention read — a sequence at a
    /// time (`LLMCUDA_QWEN4_BATCH_SERIAL=1`), where it otherwise runs each
    /// for every sequence in one launch: the same tokens, for A/B.
    batch_serial: bool,
    /// The one-launch attention read of a narrow pass's rows or a batched
    /// step's sequences (`Qwen4SelectKernels::read_batch_raw`), where the
    /// attention blocks take it and `LLMCUDA_QWEN4_READ_SERIAL=1` does not
    /// ask for a gather and a read a row: partials for a launch of rows,
    /// and what each row reads, `[rows][3]` — the cache rows its block list
    /// names, the row the rest start at, and the rows read.
    read: Option<(AttnDecodeScratch, CudaSlice<i32>)>,
    read_shape_host: Vec<i32>,

    /// Longest sequence the indexer's score scratch covers; see
    /// [`Self::reserve`].
    max_positions: usize,
    index_keys: CudaSlice<f32>,
    index_queries: CudaSlice<f32>,
    index_scores: CudaSlice<f32>,
    /// The sequence's block keys in binary16, for a wide pass's
    /// tensor-core scoring: rewritten a layer.
    index_half: CudaSlice<u32>,
    index_blocks: CudaSlice<i32>,
    index_last: CudaSlice<i32>,
    index_last_host: Vec<i32>,
    /// The rows one query reads, gathered: a cache of the indexer's budget.
    gathered: KvCache,
    /// The one-launch sparse read, for a pass at least a query tile wide,
    /// and each row's block bitmap, `[tokens][mask_words]`.
    masked: Option<MaskedAttention>,
    index_mask: CudaSlice<u32>,
    mask_words: usize,
    /// How the masked read walks the keys before a query tile's open
    /// block: the blocks some row of the tile reads, two a step.
    /// `LLMCUDA_QWEN4_SKIP=1` steps a key tile at a time over the ones no
    /// row reads, and `=0` scans every one, for A/B; those two are the
    /// same bits, and the list the same sums in other groups
    /// (`qwen4_cuda_kernels_differential.rs`).
    mask_walk: qwen4_attn::Walk,

    engram_rows: CudaSlice<i32>,
    engram_emb: CudaSlice<f32>,
    engram_key: CudaSlice<f32>,
    engram_value: CudaSlice<f32>,
    engram_gate: CudaSlice<f32>,
    engram_gated: CudaSlice<f32>,
    engram_normalized: CudaSlice<f32>,
    engram_conv: CudaSlice<f32>,
    greedy: Greedy,
    /// A block output not yet added to the streams ([`Self::combine`]).
    pending: Option<BlockOut>,

    /// The MTP block's rows before its projection,
    /// `[tokens][streams][2 * hidden]`, and the trunk residual each reads,
    /// `[tokens][wide]`. One float each without the block.
    mtp_cols: CudaSlice<f32>,
    mtp_h: CudaSlice<f32>,
}

impl Qwen4Pass {
    /// Compile the kernels and allocate the scratch for `tokens` positions.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        tokens: usize,
    ) -> Result<Self, Qwen4Error> {
        if tokens == 0 {
            return Err(err("a pass needs at least one position"));
        }
        let config = &model.config;
        let g = model.streams;
        let (n, wide) = (g.hidden, g.wide());

        let mut gdn =
            GdnBlock::new(ctx, GdnGeometry::from_config(config, tokens, model.eps)).map_err(err)?;
        // A wide pass's Q8_0 projections outside the attention block take
        // the fp16 tensor cores, not the integer ones: the Gated DeltaNet's
        // and, more to the point, the mixers', whose 8,192-wide input by a
        // few hundred output rows is a shape the integer kernel tiles badly
        // (0.59 ms a launch against 0.22). It is also the closer path: the
        // activations are rounded to fp16, not quantized to int8.
        // `LLMCUDA_HALF_GEMM=0` keeps the integer path, for A/B. The
        // attention block's four stay on it: measured the same either way.
        if crate::models::qwen35moe::block::half::enabled_for(true)
            && GdnBlock::uses_tensor_cores(tokens)
        {
            gdn.enable_half_gemm(ctx).map_err(err)?;
            for (rows, k) in [(g.rank, wide), (g.streams, wide), (wide, g.rank)] {
                gdn.reserve_half(stream, tokens, rows, k).map_err(err)?;
            }
            // The MTP block's input projection: a row a position and stream.
            if model.has_mtp() {
                gdn.reserve_half(stream, tokens * g.streams, n, 2 * n)
                    .map_err(err)?;
            }
        }
        let attn_kernels = Arc::new(AttentionKernelSet::new(ctx, config, tokens).map_err(err)?);
        let mut attention = Vec::new();
        let mut slot = 0;
        for layer in 0..config.num_layers {
            if config.layer_kind(layer) != LayerKind::GatedAttention {
                continue;
            }
            attention.push(
                GatedAttentionBlock::from_shared(
                    Arc::clone(&attn_kernels),
                    stream,
                    Arc::clone(&model.attention[slot]),
                    config,
                    layer,
                    tokens,
                    model.eps,
                    model.rope_theta,
                )
                .map_err(err)?,
            );
            slot += 1;
        }
        // The MTP block's layer, whose weights follow the trunk's.
        if model.has_mtp() {
            attention.push(
                GatedAttentionBlock::from_shared(
                    Arc::clone(&attn_kernels),
                    stream,
                    Arc::clone(&model.attention[slot]),
                    config,
                    config.num_layers,
                    tokens,
                    model.eps,
                    model.rope_theta,
                )
                .map_err(err)?,
            );
        }
        let moe_geometry = MoeBlock::geometry_for(config, moe_block_size(tokens), tokens)
            .expect("checked at load");
        let moe = MoeBlock::new(ctx, stream, moe_geometry, model.eps).map_err(err)?;
        let lm_head = LmHeadKernels::new(
            ctx,
            LmHeadGeometry {
                hidden: n,
                vocab: config.vocab_size as usize,
                max_tokens: 1,
            },
        )
        .map_err(err)?;
        let rust = llmcuda_cuda::kernels::load_rust_kernels(ctx).map_err(err)?;

        let zeros = |len: usize| Cuda::alloc_zeros::<f32>(stream, len).map_err(err);
        let e = model.engram.as_ref().map(|e| e.shape);
        let emb = e.map_or(0, |e| e.embedding());
        let heads = e.map_or(0, |e| e.heads);
        let engram_wide = if e.is_some() { tokens * wide } else { 0 };
        let read = {
            let serial = std::env::var("LLMCUDA_QWEN4_READ_SERIAL").as_deref() == Ok("1");
            // Wider passes read through the mask; the rows of a piece
            // narrower than a query tile are what this serves.
            let rows = tokens.min(qwen4_attn::MIN_ROWS);
            match attention.first() {
                Some(block) if !serial && block.batch_read_geometry(model.indexer).is_some() => {
                    let a = config.attention;
                    Some((
                        AttnDecodeScratch::new_batch(
                            stream,
                            a.q_heads as usize,
                            a.head_dim as usize,
                            rows.min(BATCH_SLOTS),
                        )
                        .map_err(err)?,
                        Cuda::alloc_zeros::<i32>(stream, rows * 3).map_err(err)?,
                    ))
                }
                _ => None,
            }
        };
        Ok(Self {
            tokens,
            rows: tokens,
            q4: Qwen4Kernels::new(ctx).map_err(err)?,
            step: if !GdnBlock::uses_tensor_cores(tokens) && Qwen4StepKernels::serves(g) {
                Some(Qwen4StepKernels::new(ctx).map_err(err)?)
            } else {
                None
            },
            select: Qwen4SelectKernels::new(ctx).map_err(err)?,
            pool_serial: std::env::var("LLMCUDA_QWEN4_POOL_SERIAL").as_deref() == Ok("1"),
            score_fp32: std::env::var("LLMCUDA_QWEN4_SCORE_FP32").as_deref() == Ok("1"),
            half: {
                // What a wide pass projects through bf16 tensors: the
                // n-gram embedding into its key and value, and the mixed
                // residual into the indexer's keys and queries.
                let mut shapes = Vec::new();
                if let Some(e) = &model.engram
                    && e.key.half().is_some()
                    && e.value.half().is_some()
                {
                    let emb = e.shape.embedding();
                    shapes.extend([(g.wide(), emb), (g.hidden, emb)]);
                }
                if let Some(w) = model.indexers.first()
                    && w.k_proj.half().is_some()
                    && w.q_proj.half().is_some()
                {
                    let ix = model.indexer;
                    shapes.extend([(ix.dim, g.hidden), (ix.heads * ix.dim, g.hidden)]);
                }
                if GdnBlock::uses_tensor_cores(tokens) && !shapes.is_empty() {
                    let mut half = HalfStage::new(ctx).map_err(err)?;
                    for (rows, k) in shapes {
                        half.reserve(stream, tokens, rows, k).map_err(err)?;
                    }
                    Some(half)
                } else {
                    None
                }
            },
            gdn,
            attention,
            attn_scratch: {
                let mut sc = AttnScratch::new(stream, config, tokens).map_err(err)?;
                if crate::models::qwen35moe::block::half::enabled_for(true)
                    && GdnBlock::uses_tensor_cores(tokens)
                    && model
                        .attention
                        .iter()
                        .any(|w| w.has_non_q8_half_projection())
                {
                    sc.enable_half_gemm(ctx, config).map_err(err)?;
                }
                sc
            },
            moe,
            lm_head,
            embed_q8_0: Cuda::kernel(&rust, "embed_q8_0").map_err(err)?,
            embed_quant: Cuda::kernel(&rust, "fwd_embed_quant").map_err(err)?,
            d_tokens: Cuda::alloc_zeros::<i32>(stream, tokens).map_err(err)?,
            embedding: zeros(tokens * n)?,
            residual: zeros(tokens * wide)?,
            normalized: zeros(tokens * wide)?,
            bottleneck: zeros(tokens * g.rank)?,
            inject: zeros(tokens * g.streams)?,
            gate: zeros(tokens * wide)?,
            mixed: zeros(tokens * n)?,
            discard: zeros(tokens * n)?,
            zero_wide: zeros(tokens * wide)?,
            zero_inject: zeros(tokens * g.streams)?,
            ffn_out: zeros(tokens * n)?,
            final_hidden: zeros(tokens * n)?,
            last_hidden: zeros(n)?,
            logits: zeros(config.vocab_size as usize)?,
            batch: None,
            batch_sparse: Vec::with_capacity(tokens.min(64)),
            batch_serial: std::env::var("LLMCUDA_QWEN4_BATCH_SERIAL").as_deref() == Ok("1"),
            read,
            read_shape_host: Vec::with_capacity(tokens.min(qwen4_attn::MIN_ROWS) * 3),
            max_positions: 0,
            index_keys: zeros(tokens * model.indexer.dim)?,
            index_queries: zeros(tokens * model.indexer.heads * model.indexer.dim)?,
            index_scores: zeros(1)?,
            index_half: Cuda::alloc_zeros::<u32>(stream, 1).map_err(err)?,
            index_blocks: Cuda::alloc_zeros::<i32>(stream, tokens * model.indexer.keep)
                .map_err(err)?,
            index_last: Cuda::alloc_zeros::<i32>(stream, tokens).map_err(err)?,
            index_last_host: vec![0; tokens],
            gathered: KvCache::new(stream, config, model.indexer.max_rows_read()).map_err(err)?,
            masked: if tokens >= qwen4_attn::MIN_ROWS && MaskedAttention::serves(model.indexer) {
                let a = config.attention;
                MaskedAttention::new(
                    ctx,
                    a.q_heads as usize,
                    a.kv_heads as usize,
                    a.head_dim as usize,
                )
                .map_err(err)?
            } else {
                None
            },
            index_mask: Cuda::alloc_zeros::<u32>(stream, 1).map_err(err)?,
            mask_words: 0,
            mask_walk: match std::env::var("LLMCUDA_QWEN4_SKIP").as_deref() {
                Ok("0") => qwen4_attn::Walk::Scan,
                Ok("1") => qwen4_attn::Walk::Skip,
                Ok("2") if MaskedAttention::lists(model.indexer) => qwen4_attn::Walk::List,
                // Whether a warp can take a row depends on the sequence's
                // length too: settled in `reserve`.
                _ if MaskedAttention::lists(model.indexer) => qwen4_attn::Walk::Rows,
                _ => qwen4_attn::Walk::Skip,
            },
            engram_rows: Cuda::alloc_zeros::<i32>(stream, (tokens * heads).max(1)).map_err(err)?,
            engram_emb: zeros((tokens * emb).max(1))?,
            engram_key: zeros(engram_wide.max(1))?,
            engram_value: zeros(if e.is_some() { tokens * n } else { 1 })?,
            engram_gate: zeros(if e.is_some() { tokens * g.streams } else { 1 })?,
            engram_gated: zeros(engram_wide.max(1))?,
            engram_normalized: zeros(engram_wide.max(1))?,
            engram_conv: zeros(engram_wide.max(1))?,
            greedy: Greedy::new(stream, 1)?,
            pending: None,
            mtp_cols: zeros(if model.has_mtp() {
                tokens * 2 * wide
            } else {
                1
            })?,
            mtp_h: zeros(if model.has_mtp() { tokens * wide } else { 1 })?,
        })
    }

    /// Whether this pass runs a piece of `rows` positions: its own width,
    /// or for a pass wide enough to take the tensor cores any count from
    /// [`MIN_PARTIAL_ROWS`] up to it.
    ///
    /// A row's arithmetic does not depend on how many rows run beside it or
    /// on the pass's width: a piece through two wide passes of different
    /// widths is the same to the bit. It is not the pass built for exactly
    /// its length to the bit — one contraction is summed in another order —
    /// and int8 rounding makes of that what it makes of any two tensor-core
    /// passes (`qwen4_long.rs`).
    pub fn takes(&self, rows: usize) -> bool {
        rows == self.tokens || (MIN_PARTIAL_ROWS..=self.tokens).contains(&rows)
    }

    /// Run every projection in fp32: drop the int8 tensor-core forms the
    /// attention and MoE blocks take at prefill widths, which quantize
    /// activations and so make a wide pass differ from a narrow one by that
    /// quantization. With them off, any cut of a prompt into passes computes
    /// the same arithmetic, which is what the cut-invariance gates compare.
    pub fn disable_tensor_cores(&mut self) {
        self.half = None;
        self.gdn.disable_tensor_cores();
        self.moe.disable_tensor_cores();
        for block in &mut self.attention {
            block.disable_tensor_cores();
        }
    }

    /// Let this pass run as a batched decode step ([`Self::run_batch`]): a
    /// head that reads every row, and a row of logits for each. That is
    /// `tokens` times the vocabulary in floats, so it is asked for and not
    /// given to every pass — a megabyte a row is nothing to a step of three
    /// sequences and half a gibibyte to a 512-row prefill pass.
    pub fn enable_batch(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
    ) -> Result<(), Qwen4Error> {
        if self.batch.is_some() {
            return Ok(());
        }
        let vocab = model.config.vocab_size as usize;
        self.batch = Some(BatchHead {
            lm_head: LmHeadKernels::new(
                ctx,
                LmHeadGeometry {
                    hidden: model.streams.hidden,
                    vocab,
                    max_tokens: self.tokens,
                },
            )
            .map_err(err)?,
            logits: Cuda::alloc_zeros::<f32>(stream, self.tokens * vocab).map_err(err)?,
            greedy: Greedy::new(stream, self.tokens)?,
        });
        Ok(())
    }

    /// Whether this forward chooses a greedy token on the device
    /// ([`Self::greedy`], [`Self::greedy_batch`]).
    pub const CHOOSES_GREEDY: bool = true;

    /// The most likely token of [`Self::logits`], ties to the lower id,
    /// chosen on the device: the token the host's argmax over the row
    /// chooses, for four bytes read back in place of the row.
    pub fn greedy(&mut self, stream: &Arc<CudaStream>) -> Result<i32, Qwen4Error> {
        let mut token = [0i32];
        let vocab = self.logits.len();
        self.greedy
            .choose(stream, &self.lm_head, &self.logits, vocab, &mut token)?;
        Ok(token[0])
    }

    /// [`Self::greedy`] for every row of [`Self::batch_logits`]: `out[i]`
    /// is the choice for the sequence [`Self::run_batch`] was given `i`-th.
    pub fn greedy_batch(
        &mut self,
        stream: &Arc<CudaStream>,
        out: &mut [i32],
    ) -> Result<(), Qwen4Error> {
        let t = self.tokens;
        let head = self
            .batch
            .as_mut()
            .ok_or_else(|| err("greedy_batch was called before enable_batch"))?;
        if out.len() != t {
            return Err(err(format!(
                "this pass steps {t} sequences, got room for {} choices",
                out.len()
            )));
        }
        let vocab = head.logits.len() / t;
        head.greedy
            .choose(stream, &head.lm_head, &head.logits, vocab, out)
    }

    /// The logits of the last batched step, `[tokens][vocab]`, row `i` the
    /// sequence [`Self::run_batch`] was given `i`-th.
    pub fn batch_logits(&self) -> Option<&CudaSlice<f32>> {
        self.batch.as_ref().map(|b| &b.logits)
    }

    /// Positions per pass.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Make room to score the blocks of sequences of up to `max_seq`
    /// positions: a float a block and row of this pass, and nothing while no
    /// sequence has more blocks than the indexer keeps. Grows, never shrinks.
    ///
    /// Called when a sequence is admitted, for every pass that will run it —
    /// [`Self::run`] refuses a sequence longer than was reserved for rather
    /// than allocate.
    pub fn reserve(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        max_seq: usize,
    ) -> Result<(), Qwen4Error> {
        let ix = model.indexer;
        if max_seq > self.max_positions {
            if max_seq / ix.block > ix.keep {
                self.index_scores =
                    Cuda::alloc_zeros::<f32>(stream, self.tokens * (max_seq / ix.block))
                        .map_err(err)?;
                if Qwen4SelectKernels::settles(ix, self.tokens) {
                    self.index_half = Cuda::alloc_zeros::<u32>(
                        stream,
                        Qwen4SelectKernels::half_len(ix, max_seq / ix.block),
                    )
                    .map_err(err)?;
                }
                if self.masked.is_some() {
                    self.mask_words = MaskedAttention::mask_words(ix, max_seq);
                    // A sequence whose block numbers pass sixteen bits
                    // keeps the tile's list ascending.
                    if self.mask_walk == qwen4_attn::Walk::Rows
                        && !MaskedAttention::rows(ix, self.mask_words)
                    {
                        self.mask_walk = qwen4_attn::Walk::List;
                    }
                    self.index_mask = Cuda::alloc_zeros::<u32>(
                        stream,
                        MaskedAttention::mask_len(ix, self.tokens, self.mask_words),
                    )
                    .map_err(err)?;
                }
            }
            self.max_positions = max_seq;
        }
        Ok(())
    }

    /// A fresh sequence of up to `max_seq` positions.
    pub fn new_state(
        &self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        max_seq: usize,
    ) -> Result<Qwen4State, Qwen4Error> {
        let config = &model.config;
        let ix = model.indexer;
        let mut index = Vec::new();
        let (mut gdn, mut kv) = (Vec::new(), Vec::new());
        for layer in 0..config.num_layers {
            match config.layer_kind(layer) {
                LayerKind::GatedDeltaNet => gdn.push(self.gdn.state(stream).map_err(err)?),
                LayerKind::GatedAttention => {
                    kv.push(KvCache::new(stream, config, max_seq).map_err(err)?);
                    index.push((
                        Cuda::alloc_zeros::<f32>(stream, (max_seq / ix.block).max(1) * ix.dim)
                            .map_err(err)?,
                        Cuda::alloc_zeros::<f32>(stream, ix.dim).map_err(err)?,
                    ));
                }
            }
        }
        // The MTP block is one more attention layer, after the trunk's.
        if model.has_mtp() {
            kv.push(KvCache::new(stream, config, max_seq).map_err(err)?);
            index.push((
                Cuda::alloc_zeros::<f32>(stream, (max_seq / ix.block).max(1) * ix.dim)
                    .map_err(err)?,
                Cuda::alloc_zeros::<f32>(stream, ix.dim).map_err(err)?,
            ));
        }
        let d_position = Cuda::alloc_zeros::<i32>(stream, 2).map_err(err)?;
        // SAFETY: both views are inside the two-element buffer just
        // allocated and live exactly as long as the state that owns it.
        let slot_view =
            unsafe { crate::device::cuda::viewslice::subslice(stream, &d_position, 0, 1) };
        let rope_view =
            unsafe { crate::device::cuda::viewslice::subslice(stream, &d_position, 1, 1) };
        let engram_history = match &model.engram {
            Some(e) => Some(
                Cuda::alloc_zeros::<f32>(stream, e.shape.history() * model.streams.wide())
                    .map_err(err)?,
            ),
            None => None,
        };
        let mut state = Qwen4State {
            gdn,
            kv,
            d_position,
            slot_view,
            rope_view,
            position: 0,
            max_seq,
            engram_history,
            recent: Vec::new(),
            index,
            images: None,
            mtp: match model.has_mtp() {
                true => Some(mtp_state::MtpState::new(stream, model)?),
                false => None,
            },
            held: Default::default(),
        };
        if model.has_mtp() {
            state.make_held(stream)?;
        }
        Ok(state)
    }

    /// The logits of the last position of the last pass.
    pub fn logits(&self) -> &CudaSlice<f32> {
        &self.logits
    }

    /// The hidden states the LM head reads, every position of the last pass:
    /// llama.cpp's `result_norm`.
    pub fn final_hidden(&self) -> &CudaSlice<f32> {
        &self.final_hidden
    }

    /// Run `tokens` — exactly [`Self::tokens`] of them — as the next
    /// positions of `state`, leaving the last position's logits in
    /// [`Self::logits`].
    pub fn run(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        self.run_inner(stream, model, state, tokens, &mut |_, _, _| {}, true, true)
    }

    /// `tokens` — a whole number of [`Self::tokens`] — as that many
    /// passes, one after another: the same as calling [`Self::run`] on
    /// each. The HIP forward runs such a group layer by layer, to share
    /// work done once a layer; this one has none to share.
    pub fn run_group(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        let width = self.tokens;
        if width == 0 || !tokens.len().is_multiple_of(width) {
            return Err(err(format!(
                "a group of {width}-position passes, got {} positions",
                tokens.len()
            )));
        }
        for pass in tokens.chunks(width) {
            self.run(stream, model, state, pass)?;
        }
        Ok(())
    }

    /// Room for [`Self::run_group`]: nothing here, which runs a group one
    /// pass at a time.
    pub fn reserve_group(
        &mut self,
        _stream: &Arc<CudaStream>,
        _model: &Qwen4Model,
        _passes: usize,
    ) -> Result<(), Qwen4Error> {
        Ok(())
    }

    /// As [`Self::run`], handing each named intermediate to `on` as it is
    /// produced. The names are the reference's (`llmcuda_kernels::qwen4`).
    ///
    /// A narrow pass runs its mixers one operation a launch here, so that
    /// each has its tensor to hand over; [`Self::run`] runs them in two
    /// launches that never write the gate. The two agree to a reduction's
    /// order (`qwen4_cuda_kernels_differential.rs`, and `qwen4_forward.rs`
    /// at the logits).
    pub fn run_with_waypoints(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        on: Waypoint<'_>,
    ) -> Result<(), Qwen4Error> {
        self.run_inner(stream, model, state, tokens, on, false, true)
    }

    /// `kept` says the tokens are the sequence's for good: the MTP block is
    /// then given them too, and the last row's logits are left in
    /// [`Self::logits`]. Without it every row's logits are left in
    /// [`Self::row_logits`] instead ([`Self::run_rows`]).
    #[allow(clippy::too_many_arguments)]
    fn run_inner(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        on: Waypoint<'_>,
        fused: bool,
        kept: bool,
    ) -> Result<(), Qwen4Error> {
        let t = tokens.len();
        if !self.takes(t) {
            return Err(err(format!(
                "this pass runs {} positions{}, got {t}",
                self.tokens,
                if self.tokens >= MIN_PARTIAL_ROWS {
                    format!(" or any count from {MIN_PARTIAL_ROWS}")
                } else {
                    String::new()
                },
            )));
        }
        self.rows = t;
        if state.position + t > state.max_seq {
            return Err(err(format!(
                "position {} plus {t} exceeds the sequence's {} positions",
                state.position, state.max_seq
            )));
        }
        let config = &model.config;
        let g = model.streams;
        let n = g.hidden;
        let vocab = config.vocab_size;
        if let Some(&bad) = tokens.iter().find(|&&id| id >= vocab) {
            return Err(err(format!("token {bad} is outside the vocabulary")));
        }

        // --- inputs -------------------------------------------------------
        let ids: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
        Cuda::copy_from_host(stream, &ids, &mut self.d_tokens, 0).map_err(err)?;
        let pos = state.position as i32;
        Cuda::copy_from_host(stream, &[pos, pos], &mut state.d_position, 0).map_err(err)?;

        self.embed(stream, model)?;
        if let Some(images) = state.images.as_mut() {
            images.place(stream, state.position, t, model.indexer.block)?;
            images.inject(stream, &mut self.embedding, state.position, t, n)?;
        }
        on("model.input_embed", NO_LAYER, &self.embedding);
        // The residual starts as `streams` copies of the embedding: a combine
        // of the embedding into zeros at weight `2 * sigmoid(0) = 1`.
        Cuda::copy_all(stream, &self.zero_wide, &mut self.residual).map_err(err)?;
        self.combine(stream, g, BlockOut::Embedding, fused)?;

        // The mixer blocks take their row count from their input's length:
        // hand them the run's rows of the two buffers they read and write.
        // SAFETY: both views are prefixes of buffers this pass owns, are
        // never freed (`ManuallyDrop`), and do not outlive this call; no
        // other alias of `discard` is used while the view is, and `mixed` is
        // written only between the blocks' reads of its view.
        let mixed =
            unsafe { crate::device::cuda::viewslice::subslice(stream, &self.mixed, 0, t * n) };
        let mut discard =
            unsafe { crate::device::cuda::viewslice::subslice(stream, &self.discard, 0, t * n) };

        // --- the layers ---------------------------------------------------
        let (mut gdn_slot, mut attn_slot) = (0usize, 0usize);
        for layer in 0..config.num_layers {
            let l = layer as usize;
            if let Some(e) = model.engram.as_ref().filter(|e| e.config.layer == layer) {
                self.settle(stream, g)?;
                self.engram(stream, model, e, state, tokens, l, on)?;
            }

            // 1. the token mixer, from the mixed streams.
            self.mix(stream, model, &model.mixers[l][0], l, on, fused)?;
            match config.layer_kind(layer) {
                LayerKind::GatedDeltaNet => {
                    self.gdn
                        .forward(
                            stream,
                            &model.gdn[gdn_slot],
                            model.gdn_int8[gdn_slot].as_ref(),
                            &mut state.gdn[gdn_slot],
                            &mixed,
                            &mut discard,
                        )
                        .map_err(err)?;
                    let out = self.gdn.projected().expect("the forward just ran");
                    on("linear_attn_out", l, out);
                    self.combine(stream, g, BlockOut::Gdn, fused)?;
                    gdn_slot += 1;
                }
                LayerKind::GatedAttention => {
                    self.attention_layer(
                        stream,
                        model,
                        state,
                        attn_slot,
                        l,
                        &mixed,
                        &mut discard,
                        on,
                        fused,
                    )?;
                    attn_slot += 1;
                }
            }
            on("hc_combine", l, &self.residual);

            // 2. the feed-forward.
            self.feed_forward(stream, model, l, on, fused)?;
        }

        // --- the head -----------------------------------------------------
        self.mix(stream, model, &model.head_mixer, NO_LAYER, on, fused)?;
        Cuda::copy(stream, &self.mixed, 0, &mut self.final_hidden, 0, t * n).map_err(err)?;
        on("result_norm", NO_LAYER, &self.final_hidden);
        let head = HeadTensor {
            bytes: &model.lm_head,
            format: model.lm_head_format,
        };
        if kept {
            Cuda::copy(
                stream,
                &self.mixed,
                (t - 1) * n,
                &mut self.last_hidden,
                0,
                n,
            )
            .map_err(err)?;
            self.lm_head
                .forward(stream, head, &self.last_hidden, 1, &mut self.logits)
                .map_err(err)?;
        } else {
            let rows = self
                .batch
                .as_mut()
                .ok_or_else(|| err("a window's head over every row is made by run_rows"))?;
            rows.lm_head
                .forward(stream, head, &self.mixed, t, &mut rows.logits)
                .map_err(err)?;
        }

        // --- the MTP block, given what the trunk has just kept -------------
        if kept && state.mtp_live() {
            self.mtp_catch_up(stream, model, state)?;
        }

        // --- commit -------------------------------------------------------
        state.position += t;
        if let Some(e) = &model.engram {
            let keep = e.config.ngram as usize - 1;
            state.recent.extend_from_slice(tokens);
            let drop = state.recent.len().saturating_sub(keep);
            state.recent.drain(..drop);
        }
        Ok(())
    }

    /// An attention layer's token mixer, from `mixed` — the run's rows of
    /// `self.mixed` — into the residual: the indexer, the attention over
    /// the cache in `slot` dense or sparse, and the combine. `discard` is
    /// the run's rows of `self.discard`.
    #[allow(clippy::too_many_arguments)]
    fn attention_layer(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        slot: usize,
        l: usize,
        mixed: &CudaSlice<f32>,
        discard: &mut CudaSlice<f32>,
        on: Waypoint<'_>,
        defer: bool,
    ) -> Result<(), Qwen4Error> {
        let sparse = self.index(stream, model, state, slot, l, on, true)?;
        if sparse {
            self.attention[slot]
                .forward_sparse(
                    stream,
                    &mut self.attn_scratch,
                    mixed,
                    &mut state.kv[slot],
                    state.position,
                    &state.slot_view,
                    match &state.images {
                        Some(images) => RopeSource::PerToken(&images.d_rows),
                        None => RopeSource::Scalar(&state.rope_view),
                    },
                    discard,
                    SparseRead {
                        kernels: &self.q4,
                        indexer: model.indexer,
                        blocks: &self.index_blocks,
                        last_row: &self.index_last,
                        keys: &mut self.gathered.k,
                        values: &mut self.gathered.v,
                        masked: match &self.masked {
                            Some(kernels) => Some(MaskedRead {
                                kernels,
                                mask: &mut self.index_mask,
                                words: self.mask_words,
                                walk: self.mask_walk,
                            }),
                            None => None,
                        },
                        read: match self.read.as_mut() {
                            Some((partials, shape)) if self.rows < qwen4_attn::MIN_ROWS => {
                                Some(BatchRead {
                                    kernels: &self.select,
                                    shape,
                                    partials,
                                })
                            }
                            _ => None,
                        },
                    },
                )
                .map_err(err)?;
        } else {
            self.attention[slot]
                .forward(
                    stream,
                    &mut self.attn_scratch,
                    mixed,
                    &mut state.kv[slot],
                    state.position,
                    &state.slot_view,
                    match &state.images {
                        Some(images) => RopeSource::PerToken(&images.d_rows),
                        None => RopeSource::Scalar(&state.rope_view),
                    },
                    discard,
                )
                .map_err(err)?;
        }
        let out = self.attn_scratch.projected();
        on("attn_output", l, out);
        self.combine(stream, model.streams, BlockOut::Attention, defer)
    }

    /// What [`Self::attention_layer`] leaves in the sequence's caches, and
    /// nothing else: the rows' indexer keys folded into the layer's block
    /// keys, and their keys and values appended to the cache in `slot`. No
    /// block is selected, nothing is read back and the residual is not
    /// written.
    fn attention_keys(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        slot: usize,
        l: usize,
        mixed: &CudaSlice<f32>,
    ) -> Result<(), Qwen4Error> {
        self.index(stream, model, state, slot, l, &mut |_, _, _| {}, false)?;
        self.attention[slot]
            .write_cache(
                stream,
                &mut self.attn_scratch,
                mixed,
                &mut state.kv[slot],
                state.position,
                &state.slot_view,
                match &state.images {
                    Some(images) => RopeSource::PerToken(&images.d_rows),
                    None => RopeSource::Scalar(&state.rope_view),
                },
            )
            .map_err(err)
    }

    /// Layer `l`'s feed-forward: its mixer, its routed experts, and the
    /// combine into the residual.
    fn feed_forward(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        l: usize,
        on: Waypoint<'_>,
        fused: bool,
    ) -> Result<(), Qwen4Error> {
        let t = self.rows;
        self.mix(stream, model, &model.mixers[l][1], l, on, fused)?;
        self.moe
            .forward(
                stream,
                &model.moe[l],
                &self.mixed,
                t,
                &mut self.ffn_out,
                &mut self.discard,
            )
            .map_err(err)?;
        on("ffn_out", l, &self.ffn_out);
        self.combine(stream, model.streams, BlockOut::Ffn, fused)?;
        on("hc_combine", l, &self.residual);
        on("l_last", l, &self.residual);
        Ok(())
    }

    /// One decode step of [`Self::tokens`] **different sequences**: row `i`
    /// is `tokens[i]`, the next position of `states[i]`. Leaves every row's
    /// logits in [`Self::batch_logits`]. Needs [`Self::enable_batch`].
    ///
    /// Every projection — the mixers, the three blocks' weights, the routed
    /// experts, the head — runs once over the rows, which is the point: a
    /// step reads the weights once however many sequences it advances. What
    /// belongs to a sequence is read and written a sequence at a time or
    /// through a pointer a sequence: the recurrent state, the key/value
    /// cache and the position, the indexer's block keys and selection, and
    /// the n-gram window and its convolution history.
    ///
    /// The rows take the arithmetic a one-row pass takes — no block
    /// quantizes its activations this narrow — so a sequence generates the
    /// tokens it generates alone (`qwen4_serve.rs`).
    pub fn run_batch(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        states: &mut [&mut Qwen4State],
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        let t = self.tokens;
        self.rows = t;
        if tokens.len() != t || states.len() != t {
            return Err(err(format!(
                "this pass steps {t} sequences, got {} tokens for {}",
                tokens.len(),
                states.len()
            )));
        }
        if self.batch.is_none() {
            return Err(err("run_batch was called before enable_batch"));
        }
        let config = &model.config;
        let g = model.streams;
        let vocab = config.vocab_size;
        if let Some(&bad) = tokens.iter().find(|&&id| id >= vocab) {
            return Err(err(format!("token {bad} is outside the vocabulary")));
        }
        if states.iter().any(|s| s.images.is_some()) {
            return Err(err(
                "a sequence with images steps alone: its rows rotate to their own positions",
            ));
        }
        if states.iter().any(|s| s.mtp_live()) {
            return Err(err(
                "a sequence the MTP block drafts for steps alone: the block is given its rows",
            ));
        }
        if let Some(full) = states.iter().find(|s| s.position >= s.max_seq) {
            return Err(err(format!(
                "a sequence is at its last position, {}",
                full.max_seq
            )));
        }
        let quiet: Waypoint<'_> = &mut |_, _, _| {};

        // --- inputs -------------------------------------------------------
        let ids: SmallVec<[i32; 8]> = tokens.iter().map(|&id| id as i32).collect();
        Cuda::copy_from_host(stream, &ids, &mut self.d_tokens, 0).map_err(err)?;
        for state in states.iter_mut() {
            let pos = state.position as i32;
            Cuda::copy_from_host(stream, &[pos, pos], &mut state.d_position, 0).map_err(err)?;
        }
        // What each sequence's attention reads this step is its position's
        // to say, the same at every layer: once a step.
        let batched = !self.batch_serial && t <= BATCH_SLOTS;
        let read_together = batched && t < qwen4_attn::MIN_ROWS && self.read.is_some();
        if read_together {
            self.upload_read_shape(stream, model.indexer, states.iter().map(|s| s.position))?;
        }
        self.embed(stream, model)?;
        Cuda::copy_all(stream, &self.zero_wide, &mut self.residual).map_err(err)?;
        self.combine(stream, g, BlockOut::Embedding, true)?;

        // --- the layers ---------------------------------------------------
        let (mut gdn_slot, mut attn_slot) = (0usize, 0usize);
        for layer in 0..config.num_layers {
            let l = layer as usize;
            if let Some(e) = model.engram.as_ref().filter(|e| e.config.layer == layer) {
                self.settle(stream, g)?;
                self.engram_batch(stream, model, e, states, tokens)?;
            }

            self.mix(stream, model, &model.mixers[l][0], l, quiet, true)?;
            match config.layer_kind(layer) {
                LayerKind::GatedDeltaNet => {
                    let mut gdn: SmallVec<[&mut GdnState; 8]> =
                        states.iter_mut().map(|s| &mut s.gdn[gdn_slot]).collect();
                    self.gdn
                        .forward_batch_decode(
                            stream,
                            &model.gdn[gdn_slot],
                            model.gdn_int8[gdn_slot].as_ref(),
                            &mut gdn,
                            &self.mixed,
                            &mut self.discard,
                        )
                        .map_err(err)?;
                    self.combine(stream, g, BlockOut::Gdn, true)?;
                    gdn_slot += 1;
                }
                LayerKind::GatedAttention => {
                    self.index_batch(stream, model, states, attn_slot)?;
                    let mut caches: SmallVec<[&mut KvCache; 8]> = SmallVec::new();
                    let mut slots: SmallVec<[&CudaSlice<i32>; 8]> = SmallVec::new();
                    let mut ropes: SmallVec<[&CudaSlice<i32>; 8]> = SmallVec::new();
                    let mut offsets: SmallVec<[usize; 8]> = SmallVec::new();
                    for state in states.iter_mut() {
                        let Qwen4State {
                            kv,
                            slot_view,
                            rope_view,
                            position,
                            ..
                        } = &mut **state;
                        caches.push(&mut kv[attn_slot]);
                        slots.push(&**slot_view);
                        ropes.push(&**rope_view);
                        offsets.push(*position);
                    }
                    self.attention[attn_slot]
                        .forward_batch_decode_sparse(
                            stream,
                            &mut self.attn_scratch,
                            &self.mixed,
                            &mut caches,
                            &offsets,
                            &slots,
                            &ropes,
                            &mut self.discard,
                            SparseBatch {
                                kernels: &self.q4,
                                indexer: model.indexer,
                                sparse: &self.batch_sparse,
                                blocks: &self.index_blocks,
                                last_row: &self.index_last,
                                keys: &mut self.gathered.k,
                                values: &mut self.gathered.v,
                                read: match self.read.as_mut().filter(|_| read_together) {
                                    Some((partials, shape)) => Some(BatchRead {
                                        kernels: &self.select,
                                        shape,
                                        partials,
                                    }),
                                    None => None,
                                },
                            },
                        )
                        .map_err(err)?;
                    self.combine(stream, g, BlockOut::Attention, true)?;
                    attn_slot += 1;
                }
            }

            self.mix(stream, model, &model.mixers[l][1], l, quiet, true)?;
            self.moe
                .forward(
                    stream,
                    &model.moe[l],
                    &self.mixed,
                    t,
                    &mut self.ffn_out,
                    &mut self.discard,
                )
                .map_err(err)?;
            self.combine(stream, g, BlockOut::Ffn, true)?;
        }

        // --- the head, over every row --------------------------------------
        self.mix(stream, model, &model.head_mixer, NO_LAYER, quiet, true)?;
        let head = self.batch.as_mut().expect("checked above");
        head.lm_head
            .forward(
                stream,
                HeadTensor {
                    bytes: &model.lm_head,
                    format: model.lm_head_format,
                },
                &self.mixed,
                t,
                &mut head.logits,
            )
            .map_err(err)?;

        // --- commit -------------------------------------------------------
        for (state, &token) in states.iter_mut().zip(tokens) {
            state.position += 1;
            if let Some(e) = &model.engram {
                let keep = e.config.ngram as usize - 1;
                state.recent.push(token);
                let drop = state.recent.len().saturating_sub(keep);
                state.recent.drain(..drop);
            }
        }
        Ok(())
    }

    /// [`Self::engram`] for a batched step: each row hashes its own
    /// sequence's window, and convolves against and advances that
    /// sequence's history.
    fn engram_batch(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        e: &EngramWeights,
        states: &mut [&mut Qwen4State],
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        let (t, g) = (self.rows, model.streams);
        let (heads, wide) = (e.shape.heads, g.wide());
        let ngram = e.config.ngram as usize;
        let mut rows = vec![0u32; t * heads];
        let mut window = vec![None; ngram];
        for ((out, state), &token) in rows.chunks_mut(heads).zip(states.iter()).zip(tokens) {
            for (s, w) in window.iter_mut().enumerate() {
                *w = if s == 0 {
                    Some(token)
                } else {
                    state.recent.len().checked_sub(s).map(|at| state.recent[at])
                };
            }
            e.config.rows(&window, out);
        }
        self.engram_gated_values(stream, model, e, &rows)?;
        for (i, state) in states.iter_mut().enumerate() {
            let history = state
                .engram_history
                .as_mut()
                .expect("a state for a model with an n-gram embedding");
            // SAFETY: row `i` of five `[t][wide]` buffers this pass owns;
            // the views are dropped before the buffers are used whole again.
            let row = |b: &CudaSlice<f32>| unsafe {
                crate::device::cuda::viewslice::subslice(stream, b, i * wide, wide)
            };
            let normalized = row(&self.engram_normalized);
            let gated = row(&self.engram_gated);
            let (mut residual, mut conv) = (row(&self.residual), row(&self.engram_conv));
            self.q4
                .engram_conv(
                    stream,
                    g,
                    e.shape,
                    &normalized,
                    history,
                    &e.conv,
                    &gated,
                    &mut residual,
                    &mut conv,
                    1,
                )
                .map_err(err)?;
            self.q4
                .engram_advance(stream, g, e.shape, history, &normalized, 1)
                .map_err(err)?;
        }
        Ok(())
    }

    /// [`Self::index`] for a batched step: fold each row into its own
    /// sequence's block keys, and choose the blocks of each sequence whose
    /// query sees more than it keeps. Marks those in `self.batch_sparse`.
    fn index_batch(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        states: &mut [&mut Qwen4State],
        slot: usize,
    ) -> Result<(), Qwen4Error> {
        let (t, ix, n) = (self.rows, model.indexer, model.streams.hidden);
        let w = &model.indexers[slot];
        self.gdn
            .project(
                stream,
                w.k_proj.view()?,
                &self.mixed,
                &mut self.index_keys,
                n,
                ix.dim,
                t,
            )
            .map_err(err)?;
        self.batch_sparse.clear();
        if !self.batch_serial && t <= BATCH_SLOTS {
            return self.index_batch_together(stream, model, states, slot);
        }
        for (i, state) in states.iter_mut().enumerate() {
            let Qwen4State {
                index,
                slot_view,
                position,
                ..
            } = &mut **state;
            let (pooled, partial) = &mut index[slot];
            // SAFETY: row `i` of `[t][dim]`.
            let raw = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &self.index_keys,
                    i * ix.dim,
                    ix.dim,
                )
            };
            match &self.step {
                Some(step) => step.index_pool(
                    stream, ix, &raw, partial, pooled, &w.k_norm, slot_view, *position, 1,
                ),
                None => self.q4.index_pool(
                    stream, ix, &raw, partial, pooled, &w.k_norm, slot_view, *position, 1,
                ),
            }
            .map_err(err)?;
            self.batch_sparse.push(!ix.is_dense(*position));
        }
        if !self.batch_sparse.contains(&true) {
            return Ok(());
        }
        let width = ix.heads * ix.dim;
        self.gdn
            .project(
                stream,
                w.q_proj.view()?,
                &self.mixed,
                &mut self.index_queries,
                n,
                width,
                t,
            )
            .map_err(err)?;
        for (i, state) in states.iter_mut().enumerate() {
            if !self.batch_sparse[i] {
                continue;
            }
            if state.max_seq > self.max_positions {
                return Err(err(format!(
                    "this pass reserved score scratch for sequences of up to {} positions, not {}",
                    self.max_positions, state.max_seq
                )));
            }
            // SAFETY: row `i` of `[t][heads * dim]` and of `[t][keep]`.
            let mut query = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &self.index_queries,
                    i * width,
                    width,
                )
            };
            let mut chosen = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &self.index_blocks,
                    i * ix.keep,
                    ix.keep,
                )
            };
            self.select
                .index_query(stream, ix, &mut query, &w.q_norm, &state.slot_view, 1)
                .map_err(err)?;
            self.select
                .index_select(
                    stream,
                    ix,
                    &query,
                    &state.index[slot].0,
                    &mut self.index_scores,
                    &mut chosen,
                    &state.slot_view,
                    state.position,
                    1,
                    self.max_positions / ix.block,
                )
                .map_err(err)?;
            self.index_last_host[i] = ix.rows_read(state.position) as i32 - 1;
        }
        Cuda::copy_from_host(stream, &self.index_last_host, &mut self.index_last, 0)
            .map_err(err)?;
        Ok(())
    }

    /// [`Self::index_batch`] after its key projection, with every
    /// sequence's pool in one launch and, where any reads sparsely, their
    /// query rotations in one, their scorings in one and their picks in
    /// one: a sequence a plane of each grid, its block keys, carry and
    /// position riding in as pointers. The same keys and the same blocks.
    fn index_batch_together(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        states: &mut [&mut Qwen4State],
        slot: usize,
    ) -> Result<(), Qwen4Error> {
        let (t, ix, n) = (self.rows, model.indexer, model.streams.hidden);
        let w = &model.indexers[slot];
        let address = |buffer: &CudaSlice<f32>| Cuda::address(buffer, stream).raw();
        type Slots = SmallVec<[u64; BATCH_SLOTS]>;
        let (mut pooled, mut partial, mut positions) = (Slots::new(), Slots::new(), Slots::new());
        let mut most_visible = 0usize;
        for state in states.iter() {
            if state.max_seq > self.max_positions {
                return Err(err(format!(
                    "this pass reserved score scratch for sequences of up to {} positions, not {}",
                    self.max_positions, state.max_seq
                )));
            }
            let (keys, carry) = &state.index[slot];
            if keys.len() < ix.visible(state.position) * ix.dim || carry.len() < ix.dim {
                return Err(err("a sequence's indexer keys are short of its position"));
            }
            pooled.push(address(keys));
            partial.push(address(carry));
            positions.push(Cuda::address(&*state.slot_view, stream).raw());
            most_visible = most_visible.max(ix.visible(state.position));
            self.batch_sparse.push(!ix.is_dense(state.position));
        }
        if self.read.is_none() {
            // A gather and a read a sequence follow, and each read is told
            // its query's place in the run gathered for it.
            for (last, state) in self.index_last_host.iter_mut().zip(states.iter()) {
                *last = ix.rows_read(state.position) as i32 - 1;
            }
            Cuda::copy_from_host(stream, &self.index_last_host, &mut self.index_last, 0)
                .map_err(err)?;
        }
        // SAFETY: each pointer is a buffer of one of `states`, which are
        // distinct sequences borrowed mutably for this call: its carry of
        // `dim` floats, its block keys through the block its position
        // completes (checked above), and its device position.
        unsafe {
            self.select.index_pool_batch_raw(
                stream,
                ix,
                &self.index_keys,
                &w.k_norm,
                &partial,
                &pooled,
                &positions,
            )
        }
        .map_err(err)?;
        if !self.batch_sparse.contains(&true) {
            return Ok(());
        }
        let width = ix.heads * ix.dim;
        self.gdn
            .project(
                stream,
                w.q_proj.view()?,
                &self.mixed,
                &mut self.index_queries,
                n,
                width,
                t,
            )
            .map_err(err)?;
        // SAFETY: as above; the scores are a row a sequence of this pass's
        // scratch, sized for the longest sequence it was reserved for.
        unsafe {
            self.select
                .index_query_batch_raw(stream, ix, &mut self.index_queries, &w.q_norm, &positions)
                .map_err(err)?;
            self.select
                .index_select_batch_raw(
                    stream,
                    ix,
                    &self.index_queries,
                    &mut self.index_scores,
                    &mut self.index_blocks,
                    self.max_positions / ix.block,
                    most_visible,
                    &pooled,
                    &positions,
                )
                .map_err(err)?;
        }
        Ok(())
    }

    /// `get_rows(token_embd.weight, ids)` into `self.embedding`.
    fn embed(&mut self, stream: &Arc<CudaStream>, model: &Qwen4Model) -> Result<(), Qwen4Error> {
        let cfg = LaunchDims {
            grid_dim: (self.rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (hidden, tokens) = (model.streams.hidden as i32, self.rows as i32);
        // `fwd_embed_quant`'s format codes, as its source matches on them.
        let code = match model.token_embd.ty {
            GgmlType::Q8_0 => None,
            GgmlType::Q6K => Some(0i32),
            GgmlType::Q4_0 => Some(1),
            GgmlType::Q4K => Some(2),
            GgmlType::Q5K => Some(3),
            GgmlType::F16 => Some(4),
            ty => return Err(err(format!("no embedding gather reads {}", ty.name()))),
        };
        let function = if code.is_some() {
            &self.embed_quant
        } else {
            &self.embed_q8_0
        };
        let mut builder = Cuda::launch(stream, function);
        builder
            .arg(&model.token_embd.bytes)
            .arg(&self.d_tokens)
            .arg(&mut self.embedding)
            .arg(&hidden)
            .arg(&tokens);
        if let Some(code) = &code {
            builder.arg(code);
        }
        // SAFETY: one block per position; the output holds `tokens * hidden`
        // floats, the table holds `vocab` rows in the format the code names
        // (the schema checked its shape), and every id was checked against
        // the vocabulary before the pass began.
        unsafe { builder.launch(cfg) }.map_err(err)?;
        Ok(())
    }

    /// The indexer for one attention layer, from `self.mixed`: fold the
    /// pass's positions into the sequence's block keys, and when any query
    /// of the pass sees more blocks than it keeps, choose each query's
    /// blocks into `self.index_blocks`. Whether it chose.
    #[allow(clippy::too_many_arguments)]
    fn index(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        slot: usize,
        layer: usize,
        on: Waypoint<'_>,
        select: bool,
    ) -> Result<bool, Qwen4Error> {
        let (t, ix, n) = (self.rows, model.indexer, model.streams.hidden);
        let w = &model.indexers[slot];
        let (pooled, partial) = &mut state.index[slot];
        // An image sequence's block keys and queries are normalized here
        // and rotated to their own positions after.
        let pool_ix = match &state.images {
            Some(_) => Indexer { rope_dim: 0, ..ix },
            None => ix,
        };
        // One rounding of the mixed residual to fp16 serves the keys here
        // and the queries below.
        let staged = match (&mut self.half, w.k_proj.half(), w.q_proj.half()) {
            (Some(half), Some(k), Some(_)) => {
                half.stage(stream, &self.mixed, t * n).map_err(err)?;
                half.project(stream, k, &mut self.index_keys, n, ix.dim, t)
                    .map_err(err)?;
                true
            }
            _ => {
                self.gdn
                    .project(
                        stream,
                        w.k_proj.view()?,
                        &self.mixed,
                        &mut self.index_keys,
                        n,
                        ix.dim,
                        t,
                    )
                    .map_err(err)?;
                false
            }
        };
        on("indexer_k_raw", layer, &self.index_keys);
        match self.step.as_ref().filter(|_| t <= INDEX_POOL_MAX_POSITIONS) {
            Some(step) => step.index_pool(
                stream,
                pool_ix,
                &self.index_keys,
                partial,
                pooled,
                &w.k_norm,
                &state.slot_view,
                state.position,
                t,
            ),
            // A wide pass completes hundreds of blocks: a block of the grid
            // each. `LLMCUDA_QWEN4_POOL_SERIAL=1` walks them on one, for A/B.
            None if self.pool_serial => self.q4.index_pool(
                stream,
                pool_ix,
                &self.index_keys,
                partial,
                pooled,
                &w.k_norm,
                &state.slot_view,
                state.position,
                t,
            ),
            None => self.select.index_pool(
                stream,
                pool_ix,
                &self.index_keys,
                partial,
                pooled,
                &w.k_norm,
                &state.slot_view,
                state.position,
                t,
            ),
        }
        .map_err(err)?;
        if let Some(images) = state.images.as_ref().filter(|i| i.blocks > 0) {
            self.select
                .mrope_rotate(
                    stream,
                    ix,
                    pooled,
                    &images.d_blocks,
                    images.first_block,
                    images.blocks,
                    1,
                    placements::SECTIONS,
                )
                .map_err(err)?;
        }
        if !select || ix.is_dense(state.position + t - 1) {
            return Ok(false);
        }
        if state.max_seq > self.max_positions {
            return Err(err(format!(
                "this pass reserved score scratch for sequences of up to {} positions, not {}",
                self.max_positions, state.max_seq
            )));
        }
        match (&mut self.half, w.q_proj.half()) {
            (Some(half), Some(q)) if staged => half
                .project(stream, q, &mut self.index_queries, n, ix.heads * ix.dim, t)
                .map_err(err)?,
            _ => self
                .gdn
                .project(
                    stream,
                    w.q_proj.view()?,
                    &self.mixed,
                    &mut self.index_queries,
                    n,
                    ix.heads * ix.dim,
                    t,
                )
                .map_err(err)?,
        }
        self.select
            .index_query(
                stream,
                pool_ix,
                &mut self.index_queries,
                &w.q_norm,
                &state.slot_view,
                t,
            )
            .map_err(err)?;
        if let Some(images) = &state.images {
            self.select
                .mrope_rotate(
                    stream,
                    ix,
                    &mut self.index_queries,
                    &images.d_rows,
                    0,
                    t,
                    ix.heads,
                    placements::SECTIONS,
                )
                .map_err(err)?;
        }
        let stride = self.max_positions / ix.block;
        if !self.score_fp32
            && Qwen4SelectKernels::settles(ix, t)
            && Qwen4SelectKernels::half_serves(w.key_bound)
            && self.index_half.len() >= Qwen4SelectKernels::half_len(ix, stride)
        {
            self.select
                .index_select_settled(
                    stream,
                    ix,
                    &self.index_queries,
                    pooled,
                    &mut self.index_half,
                    &mut self.index_scores,
                    &mut self.index_blocks,
                    &state.slot_view,
                    state.position,
                    t,
                    stride,
                    w.key_bound,
                )
                .map_err(err)?;
        } else {
            self.select
                .index_select(
                    stream,
                    ix,
                    &self.index_queries,
                    pooled,
                    &mut self.index_scores,
                    &mut self.index_blocks,
                    &state.slot_view,
                    state.position,
                    t,
                    stride,
                )
                .map_err(err)?;
        }
        if t < qwen4_attn::MIN_ROWS && self.read.is_some() {
            // The one-launch read takes each row's shape, not its place in
            // a gathered run.
            let first = state.position;
            self.upload_read_shape(stream, ix, first..first + t)?;
            return Ok(true);
        }
        for (i, last) in self.index_last_host.iter_mut().enumerate() {
            *last = ix.rows_read(state.position + i) as i32 - 1;
        }
        Cuda::copy_from_host(stream, &self.index_last_host, &mut self.index_last, 0)
            .map_err(err)?;
        Ok(true)
    }

    /// What the query at each of `positions` reads, into the one-launch
    /// read's shapes: nothing its block list names and all of its cache
    /// while it reads densely, and its list's rows and the open block's
    /// after.
    fn upload_read_shape(
        &mut self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        positions: impl Iterator<Item = usize>,
    ) -> Result<(), Qwen4Error> {
        self.read_shape_host.clear();
        for p in positions {
            self.read_shape_host.extend(if ix.is_dense(p) {
                [0, 0, p as i32 + 1]
            } else {
                [
                    (ix.blocks_read(p) * ix.block) as i32,
                    ix.tail_start(p) as i32,
                    ix.rows_read(p) as i32,
                ]
            });
        }
        let Some((_, shape)) = self.read.as_mut() else {
            return Err(err("the one-launch read was not reserved for this pass"));
        };
        if self.read_shape_host.len() > shape.len() {
            return Err(err("more rows than the one-launch read was reserved for"));
        }
        Cuda::copy_from_host(stream, &self.read_shape_host, shape, 0).map_err(err)
    }

    /// Add a block's output to every stream of `self.residual`
    /// (`Qwen4Kernels::combine`), or with `defer` leave it to the mixer that
    /// normalizes them next, whose launch does both
    /// (`Qwen4Kernels::combine_norm`). Whatever reads the residual before
    /// that mixer calls [`Self::settle`] first.
    fn combine(
        &mut self,
        stream: &Arc<CudaStream>,
        g: Streams,
        which: BlockOut,
        defer: bool,
    ) -> Result<(), Qwen4Error> {
        self.settle(stream, g)?;
        self.pending = Some(which);
        if defer {
            return Ok(());
        }
        self.settle(stream, g)
    }

    /// Apply a deferred [`Self::combine`] now.
    fn settle(&mut self, stream: &Arc<CudaStream>, g: Streams) -> Result<(), Qwen4Error> {
        let Some(which) = self.pending.take() else {
            return Ok(());
        };
        let output: &CudaSlice<f32> = match which {
            BlockOut::Embedding => &self.embedding,
            BlockOut::Gdn => self.gdn.projected().expect("the forward ran"),
            BlockOut::Attention => self.attn_scratch.projected(),
            BlockOut::Ffn => &self.ffn_out,
        };
        let inject = match which {
            BlockOut::Embedding => &self.zero_inject,
            _ => &self.inject,
        };
        self.q4
            .combine(
                stream,
                Streams { rank: 0, ..g },
                &mut self.residual,
                output,
                inject,
                self.rows,
            )
            .map_err(err)
    }

    /// One stream mixer: `self.residual` into `self.mixed`, and for a layer's
    /// mixer the injection weights into `self.inject`.
    ///
    /// `fused` lets a narrow pass take the two-launch form, which hands `on`
    /// the norm and nothing after it.
    fn mix(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        w: &MixerWeights,
        layer: usize,
        on: Waypoint<'_>,
        fused: bool,
    ) -> Result<(), Qwen4Error> {
        let (t, g) = (self.rows, model.streams);
        let wide = g.wide();
        let half_tc = self.gdn.takes_tensor_cores(t) && self.gdn.half_gemm_enabled();
        let mut prestaged_half = false;
        match self.pending.take() {
            // The block output a combine left to this launch.
            Some(which) => {
                let inject = match which {
                    BlockOut::Embedding => &self.zero_inject,
                    _ => &self.inject,
                };
                // When wide prefill will immediately stage `self.normalized` to
                // fp16 for `gdn`'s `HalfStage`, write both fp32 and fp16 in one
                // fused launch.
                if half_tc && self.gdn.half_stage_buf_len() >= t * wide {
                    let (output, out_half): (&CudaSlice<f32>, &mut CudaSlice<u16>) = match which {
                        BlockOut::Gdn => self
                            .gdn
                            .projected_and_half_stage_buf_mut()
                            .expect("the forward ran and half stage is reserved"),
                        BlockOut::Embedding => (
                            &self.embedding,
                            self.gdn.half_stage_buf_mut().expect("checked above"),
                        ),
                        BlockOut::Attention => (
                            self.attn_scratch.projected(),
                            self.gdn.half_stage_buf_mut().expect("checked above"),
                        ),
                        BlockOut::Ffn => (
                            &self.ffn_out,
                            self.gdn.half_stage_buf_mut().expect("checked above"),
                        ),
                    };
                    self.select
                        .combine_norm_f16(
                            stream,
                            Streams { rank: 0, ..g },
                            &mut self.residual,
                            output,
                            inject,
                            &w.norm,
                            &mut self.normalized,
                            out_half,
                            t,
                            model.eps,
                        )
                        .map_err(err)?;
                    prestaged_half = true;
                } else {
                    let output: &CudaSlice<f32> = match which {
                        BlockOut::Embedding => &self.embedding,
                        BlockOut::Gdn => self.gdn.projected().expect("the forward ran"),
                        BlockOut::Attention => self.attn_scratch.projected(),
                        BlockOut::Ffn => &self.ffn_out,
                    };
                    self.q4
                        .combine_norm(
                            stream,
                            Streams { rank: 0, ..g },
                            &mut self.residual,
                            output,
                            inject,
                            &w.norm,
                            &mut self.normalized,
                            t,
                            model.eps,
                        )
                        .map_err(err)?;
                }
            }
            None => self
                .q4
                .stream_norm(
                    stream,
                    g,
                    &self.residual,
                    &w.norm,
                    &mut self.normalized,
                    t,
                    model.eps,
                )
                .map_err(err)?,
        }
        on("hc_norm", layer, &self.normalized);
        let inject = match &w.inject {
            None => Some(None),
            Some(Matrix::Split(rows)) => Some(Some(rows.matrix())),
            Some(Matrix::Stored(_)) => None,
        };
        if let (true, Some(step), Matrix::Split(down), Some(inject), Some(up)) =
            (fused, &self.step, &w.down, inject, &w.up_split)
        {
            step.mix_down(
                stream,
                g,
                down.matrix(),
                inject,
                &self.normalized,
                &mut self.bottleneck,
                &mut self.inject,
                t,
            )
            .map_err(err)?;
            step.mix_up(
                stream,
                g,
                up.matrix(),
                &self.bottleneck,
                &self.normalized,
                &mut self.mixed,
                t,
            )
            .map_err(err)?;
            return Ok(());
        }
        let inject_bf16 = match &w.inject {
            None => Some(None),
            Some(Matrix::Stored(rows)) if rows.ty == GgmlType::Bf16 => Some(Some(&rows.bytes)),
            _ => None,
        };
        if let (true, Some(step), Matrix::Stored(down), Some(inject)) =
            (fused, &self.step, &w.down, inject_bf16)
            && down.ty == GgmlType::Bf16
            && w.up.ty == GgmlType::Bf16
        {
            step.mix_down_bf16(
                stream,
                g,
                &down.bytes,
                inject,
                &self.normalized,
                &mut self.bottleneck,
                &mut self.inject,
                t,
            )
            .map_err(err)?;
            step.mix_up_bf16(
                stream,
                g,
                &w.up.bytes,
                &self.bottleneck,
                &self.normalized,
                &mut self.mixed,
                t,
            )
            .map_err(err)?;
            return Ok(());
        }
        // The bottleneck and the injection weights contract the same
        // activation: repacked or on the fp16 tensor cores, they share one
        // staging of it.
        match (&w.down, &w.inject) {
            (Matrix::Split(down), Some(Matrix::Split(inject))) => {
                if prestaged_half {
                    self.gdn
                        .project_repacked_prestaged(
                            stream,
                            wide,
                            t,
                            &mut [
                                (&down.q, &down.s, &mut self.bottleneck, g.rank),
                                (&inject.q, &inject.s, &mut self.inject, g.streams),
                            ],
                        )
                        .map_err(err)?;
                } else {
                    self.gdn
                        .project_repacked(
                            stream,
                            &self.normalized,
                            wide,
                            t,
                            &mut [
                                (&down.q, &down.s, &mut self.bottleneck, g.rank),
                                (&inject.q, &inject.s, &mut self.inject, g.streams),
                            ],
                        )
                        .map_err(err)?;
                }
            }
            (Matrix::Stored(down), Some(Matrix::Stored(inject)))
                if half_tc && down.half().is_some() && inject.half().is_some() =>
            {
                let dh = down.half().expect("checked above");
                let ih = inject.half().expect("checked above");
                if prestaged_half {
                    self.gdn
                        .project_half_prestaged(
                            stream,
                            wide,
                            t,
                            &mut [
                                (dh, &mut self.bottleneck, g.rank),
                                (ih, &mut self.inject, g.streams),
                            ],
                        )
                        .map_err(err)?;
                } else {
                    self.gdn
                        .project_half(
                            stream,
                            &self.normalized,
                            wide,
                            t,
                            &mut [
                                (dh, &mut self.bottleneck, g.rank),
                                (ih, &mut self.inject, g.streams),
                            ],
                        )
                        .map_err(err)?;
                }
            }
            (down, inject) => {
                for (matrix, out, rows) in [
                    (Some(down), &mut self.bottleneck, g.rank),
                    (inject.as_ref(), &mut self.inject, g.streams),
                ] {
                    match matrix {
                        None => {}
                        Some(Matrix::Split(m)) => {
                            if prestaged_half {
                                self.gdn
                                    .project_repacked_prestaged(
                                        stream,
                                        wide,
                                        t,
                                        &mut [(&m.q, &m.s, out, rows)],
                                    )
                                    .map_err(err)?;
                            } else {
                                self.gdn
                                    .project_repacked(
                                        stream,
                                        &self.normalized,
                                        wide,
                                        t,
                                        &mut [(&m.q, &m.s, out, rows)],
                                    )
                                    .map_err(err)?;
                            }
                        }
                        Some(Matrix::Stored(m)) if half_tc && m.half().is_some() => {
                            let mh = m.half().expect("checked above");
                            if prestaged_half {
                                self.gdn
                                    .project_half_prestaged(stream, wide, t, &mut [(mh, out, rows)])
                                    .map_err(err)?;
                            } else {
                                self.gdn
                                    .project_half(
                                        stream,
                                        &self.normalized,
                                        wide,
                                        t,
                                        &mut [(mh, out, rows)],
                                    )
                                    .map_err(err)?;
                            }
                        }
                        Some(Matrix::Stored(m)) => self
                            .gdn
                            .project(stream, m.view()?, &self.normalized, out, wide, rows, t)
                            .map_err(err)?,
                    }
                }
            }
        }
        self.q4
            .mix_bottleneck(stream, g, &mut self.bottleneck, t, g.rank)
            .map_err(err)?;
        if w.inject.is_some() {
            // The same `1 / streams` the bottleneck takes, and no SiLU.
            let linear = Streams { rank: 0, ..g };
            self.q4
                .mix_bottleneck(stream, linear, &mut self.inject, t, g.streams)
                .map_err(err)?;
            on("hc_inject", layer, &self.inject);
        }
        match w
            .up_split
            .as_ref()
            .filter(|_| self.gdn.takes_tensor_cores(t))
        {
            Some(up) => self
                .gdn
                .project_repacked(
                    stream,
                    &self.bottleneck,
                    g.rank,
                    t,
                    &mut [(&up.q, &up.s, &mut self.gate, wide)],
                )
                .map_err(err)?,
            None if half_tc && w.up.half().is_some() => self
                .gdn
                .project_half(
                    stream,
                    &self.bottleneck,
                    g.rank,
                    t,
                    &mut [(w.up.half().expect("checked above"), &mut self.gate, wide)],
                )
                .map_err(err)?,
            None => self
                .gdn
                .project(
                    stream,
                    w.up.view()?,
                    &self.bottleneck,
                    &mut self.gate,
                    g.rank,
                    wide,
                    t,
                )
                .map_err(err)?,
        }
        on("hc_gate", layer, &self.gate);
        self.q4
            .mix_gate(stream, g, &self.normalized, &self.gate, &mut self.mixed, t)
            .map_err(err)?;
        on("hc_mixed", layer, &self.mixed);
        Ok(())
    }

    /// The stateless half of the n-gram embedding: gather the hashed table
    /// `rows` (`heads` a position), project them to a key and a value, and
    /// gate the value by each stream's agreement with the key. Leaves
    /// `engram_gate`, `engram_gated` and `engram_normalized`, the
    /// convolution's input.
    fn engram_gated_values(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        e: &EngramWeights,
        rows: &[u32],
    ) -> Result<(), Qwen4Error> {
        let (t, g) = (self.rows, model.streams);
        match &e.table {
            EngramTable::Device(table) => {
                let ids: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
                Cuda::copy_from_host(stream, &ids, &mut self.engram_rows, 0).map_err(err)?;
                self.q4
                    .engram_gather(
                        stream,
                        e.shape,
                        table,
                        &self.engram_rows,
                        &mut self.engram_emb,
                        rows.len(),
                    )
                    .map_err(err)?;
            }
            EngramTable::Host(_) | EngramTable::Mapped(_) => {
                let mut emb = Vec::with_capacity(t * e.shape.embedding());
                model.host_rows(e, rows, &mut emb);
                Cuda::copy_from_host(stream, &emb, &mut self.engram_emb, 0).map_err(err)?;
            }
        }
        let emb = e.shape.embedding();
        if let (Some(half), Some(key), Some(value)) = (&mut self.half, e.key.half(), e.value.half())
        {
            // One rounding of the embedding to fp16 serves both.
            half.stage(stream, &self.engram_emb, t * emb).map_err(err)?;
            half.project(stream, key, &mut self.engram_key, emb, g.wide(), t)
                .map_err(err)?;
            half.project(stream, value, &mut self.engram_value, emb, g.hidden, t)
                .map_err(err)?;
            return self.engram_gate(stream, model, e);
        }
        self.gdn
            .project(
                stream,
                e.key.view()?,
                &self.engram_emb,
                &mut self.engram_key,
                emb,
                g.wide(),
                t,
            )
            .map_err(err)?;
        self.gdn
            .project(
                stream,
                e.value.view()?,
                &self.engram_emb,
                &mut self.engram_value,
                emb,
                g.hidden,
                t,
            )
            .map_err(err)?;
        self.engram_gate(stream, model, e)
    }

    /// The n-gram embedding's gate over the projected key and value.
    fn engram_gate(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        e: &EngramWeights,
    ) -> Result<(), Qwen4Error> {
        self.q4
            .engram_gate(
                stream,
                model.streams,
                &self.engram_key,
                &self.engram_value,
                &self.residual,
                &e.norm_key,
                &e.norm_query,
                &e.norm_conv,
                &mut self.engram_gate,
                &mut self.engram_gated,
                &mut self.engram_normalized,
                self.rows,
                model.eps,
            )
            .map_err(err)?;
        Ok(())
    }

    /// The n-gram embedding, added to `self.residual` in place.
    #[allow(clippy::too_many_arguments)]
    fn engram(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        e: &EngramWeights,
        state: &mut Qwen4State,
        tokens: &[u32],
        layer: usize,
        on: Waypoint<'_>,
    ) -> Result<(), Qwen4Error> {
        let (t, g) = (self.rows, model.streams);
        let heads = e.shape.heads;
        let ngram = e.config.ngram as usize;

        // Hash each position's window: its own token, then its predecessors
        // from this pass or from the sequence's last tokens.
        let mut rows = vec![0u32; t * heads];
        let mut window = vec![None; ngram];
        for (i, out) in rows.chunks_mut(heads).enumerate() {
            for (s, w) in window.iter_mut().enumerate() {
                *w = if s <= i {
                    Some(tokens[i - s])
                } else {
                    // `s - i` positions before this pass began.
                    state
                        .recent
                        .len()
                        .checked_sub(s - i)
                        .map(|at| state.recent[at])
                };
            }
            e.config.rows(&window, out);
        }

        self.engram_gated_values(stream, model, e, &rows)?;
        on("ple_embd", NO_LAYER, &self.engram_emb);
        on("ple_gate", layer, &self.engram_gate);
        on("ple_gated_value", layer, &self.engram_gated);
        let history = state
            .engram_history
            .as_mut()
            .expect("a state for a model with an n-gram embedding");
        self.q4
            .engram_conv(
                stream,
                g,
                e.shape,
                &self.engram_normalized,
                history,
                &e.conv,
                &self.engram_gated,
                &mut self.residual,
                &mut self.engram_conv,
                t,
            )
            .map_err(err)?;
        on("ple_conv_out", layer, &self.engram_conv);
        self.q4
            .engram_advance(stream, g, e.shape, history, &self.engram_normalized, t)
            .map_err(err)?;
        Ok(())
    }
}

#[cfg(test)]
mod piece_tests {
    use super::{MIN_PARTIAL_ROWS, next_piece};

    fn cut(mut left: usize, widest: usize) -> Vec<usize> {
        let mut out = Vec::new();
        while left > 0 {
            let take = next_piece(left, widest);
            assert!(take > 0 && take <= left && take <= widest.max(1));
            out.push(take);
            left -= take;
        }
        out
    }

    #[test]
    fn a_prompt_is_cut_into_wide_pieces_where_it_can_be() {
        assert_eq!(MIN_PARTIAL_ROWS, 64);
        assert_eq!(cut(1855, 2048), [1855]);
        assert_eq!(cut(2048, 2048), [2048]);
        // A tail under the minimum is taken out of the piece before it.
        assert_eq!(cut(2058, 2048), [1994, 64]);
        assert_eq!(cut(4096 + 63, 2048), [2048, 2047, 64]);
        assert_eq!(cut(64, 2048), [64]);
        // Under the minimum there is no wide piece to be had.
        assert_eq!(cut(63, 2048), [32, 16, 8, 4, 2, 1]);
        assert_eq!(cut(1, 2048), [1]);
        // A runtime with no wide pass cuts in powers of two.
        assert_eq!(cut(100, 32), [32, 32, 32, 4]);
        for len in 1..5000 {
            for widest in [1, 8, 64, 512, 2048] {
                let pieces = cut(len, widest);
                assert_eq!(pieces.iter().sum::<usize>(), len);
                if widest >= 2 * MIN_PARTIAL_ROWS && len >= MIN_PARTIAL_ROWS {
                    assert!(
                        pieces.iter().all(|&p| p >= MIN_PARTIAL_ROWS),
                        "{len} {widest}"
                    );
                }
            }
        }
    }
}
