//! `qwen4exp` (Qwen4-35B-A3B) on the device.
//!
//! Qwen4 runs Qwen3.6's layers — the same Gated DeltaNet, gated attention and
//! routed MoE blocks, launched here through the same [`crate::block`] code —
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
//! rows come from: device memory, host memory, or the file's mapping. The
//! last is for tests and tools: on a host whose disk is slow a row that is
//! not in the page cache costs a seek, sixteen times a token.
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
//! The MTP block, images, batched decode, snapshots, and the int8
//! tensor-core repacks of the projections: every projection runs fp32
//! against the file's own layout.

mod checkpoint;
pub(crate) mod serve;
mod tower;

pub use checkpoint::Qwen4Checkpoint;

use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::lm_head::{HeadFormat, HeadTensor, LmHeadGeometry, LmHeadKernels};
use llmcuda_cuda::kernels::qwen4::{EngramShape, Indexer, Qwen4Kernels, Streams};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::quant;
use llmcuda_model::config::LayerKind;
use llmcuda_model::weights::{Directory, Role, WeightSchema};
use llmcuda_model::{EngramConfig, ModelConfig};

use crate::block::attention::{
    AttentionKernelSet, AttentionLayerWeights, AttnScratch, GatedAttentionBlock, KvCache,
    RopeSource, SparseRead,
};
use crate::block::gdn::{GdnBlock, GdnGeometry, GdnLayerWeights, GdnState, ProjQuant, Projection};
use crate::block::moe::{MoeBlock, MoeLayerWeights};
use crate::forward::{RMS_EPS_SUFFIX, ROPE_FREQ_BASE_SUFFIX, moe_block_size};
use crate::weights::DeviceWeights;

/// Something went wrong loading or running Qwen4.
#[derive(Debug)]
pub struct Qwen4Error(pub String);

impl std::fmt::Display for Qwen4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Qwen4Error {}

fn err(e: impl std::fmt::Display) -> Qwen4Error {
    Qwen4Error(e.to_string())
}

/// Where the n-gram table's rows are read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngramPlacement {
    /// The whole table in device memory; rows are gathered and dequantized
    /// by a kernel.
    Device,
    /// The whole table copied into host memory; rows are dequantized on the
    /// host and uploaded, `heads * row_dim` floats a position.
    Host,
    /// Rows read through the file's memory mapping, and so from the page
    /// cache or the disk. For tests and tools.
    Mapped,
}

enum EngramTable {
    Device(CudaSlice<u8>),
    Host(Vec<u8>),
    Mapped(Arc<GgufFile>),
}

/// A projection weight in the file's own layout, with its format.
struct Proj {
    bytes: CudaSlice<u8>,
    ty: GgmlType,
}

impl Proj {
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

/// One stream mixer's weights.
struct MixerWeights {
    /// `[streams][hidden]` gains.
    norm: CudaSlice<f32>,
    /// `[rank][wide]`.
    down: Proj,
    /// `[streams][wide]`: the injection rows, absent for the head's mixer.
    inject: Option<Proj>,
    /// `[wide][rank]`.
    up: Proj,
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
    attention: Vec<Arc<AttentionLayerWeights>>,
    /// One an attention layer, in layer order.
    indexers: Vec<IndexerWeights>,
    indexer: Indexer,
    moe: Vec<MoeLayerWeights>,
    engram: Option<EngramWeights>,
}

fn no_mtp() -> Qwen4Error {
    err("this build's qwen4exp forward has no MTP block")
}

/// The HIP forward's drafting entry points, which the shared serving
/// runtime names: each refuses here, and none is reached, a sequence of
/// this forward never being live for drafting.
impl Qwen4Pass {
    pub fn row_logits(&self) -> Option<&CudaSlice<f32>> {
        None
    }

    pub fn run_rows(
        &mut self,
        _stream: &Arc<CudaStream>,
        _model: &Qwen4Model,
        _state: &mut Qwen4State,
        _tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        Err(no_mtp())
    }

    pub fn catch_up(
        &mut self,
        _stream: &Arc<CudaStream>,
        _model: &Qwen4Model,
        _state: &mut Qwen4State,
        _tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        Err(no_mtp())
    }

    pub fn draft(
        &mut self,
        _stream: &Arc<CudaStream>,
        _model: &Qwen4Model,
        _state: &mut Qwen4State,
        _token: u32,
        _step: usize,
    ) -> Result<(), Qwen4Error> {
        Err(no_mtp())
    }

    pub fn end_draft(
        &mut self,
        _stream: &Arc<CudaStream>,
        _state: &mut Qwen4State,
    ) -> Result<(), Qwen4Error> {
        Err(no_mtp())
    }
}

impl Qwen4Model {
    /// [`Self::load_with_table`] for a server. The MTP block is the HIP
    /// build's forward's: asked for here, it is refused.
    pub fn load_serving(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Arc<GgufFile>,
        placement: EngramPlacement,
        table: Option<&Arc<GgufFile>>,
        host_expert_layers: usize,
        mtp: bool,
    ) -> Result<Self, Qwen4Error> {
        if mtp {
            return Err(err("this build's qwen4exp forward has no MTP block"));
        }
        Self::load_with_table(ctx, stream, file, placement, table, host_expert_layers)
    }

    /// The MTP block is the HIP build's forward's: never loaded here.
    pub fn has_mtp(&self) -> bool {
        false
    }

    /// A checkpoint's share of the MTP block: none here.
    pub(crate) fn mtp_carried_floats(&self) -> usize {
        0
    }

    /// Whether this build's forward takes a sequence's images: it does not;
    /// the HIP build's does.
    pub const SERVES_IMAGES: bool = false;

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
        if table.is_some() {
            return Err(err(
                "this build reads the n-gram table from the model file only",
            ));
        }
        if host_expert_layers > 0 {
            return Err(err("this build holds every routed expert on the device"));
        }
        Self::load(ctx, stream, file, placement)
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
            .qwen4
            .ok_or_else(|| err(format!("`{}` is not qwen4exp", config.architecture)))?;
        let schema = WeightSchema::new(&config);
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

        let loader = Loader {
            stream,
            file,
            directory: &directory,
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
        let head_mixer = MixerWeights {
            norm: loader.floats(Role::HcHeadNorm, None)?,
            down: loader.proj(Role::HcHeadDown, None)?,
            inject: None,
            up: loader.proj(Role::HcHeadUp, None)?,
        };

        // --- the layers ---------------------------------------------------
        let (arena, _) = DeviceWeights::load_where(ctx, stream, file, &directory, |role| {
            matches!(role, Role::AttnQNorm | Role::AttnKNorm)
        })
        .map_err(err)?;
        let attn_kernels = Arc::new(AttentionKernelSet::new(ctx, &config, 1).map_err(err)?);
        let moe_geometry = MoeBlock::geometry_for(&config, moe_block_size(1), 1)
            .ok_or_else(|| err("qwen4exp without a routed feed-forward is not supported"))?;

        let (mut mixers, mut gdn, mut attention, mut moe) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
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
        for layer in 0..config.num_layers {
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
                Ok(MixerWeights {
                    norm: loader.floats(norm, l)?,
                    down: Proj {
                        bytes: Cuda::upload(stream, &bytes[..split]).map_err(err)?,
                        ty,
                    },
                    inject: Some(Proj {
                        bytes: Cuda::upload(stream, &bytes[split..]).map_err(err)?,
                        ty,
                    }),
                    up: loader.proj(up, l)?,
                })
            };
            mixers.push([
                mixer(Role::HcAttnNorm, Role::HcAttnDownInject, Role::HcAttnUp)?,
                mixer(Role::HcFfnNorm, Role::HcFfnDownInject, Role::HcFfnUp)?,
            ]);
            match config.layer_kind(layer) {
                LayerKind::GatedDeltaNet => {
                    gdn.push(GdnLayerWeights::upload(stream, file, &directory, layer).map_err(err)?)
                }
                LayerKind::GatedAttention => {
                    indexers.push(IndexerWeights {
                        q_proj: loader.proj(Role::IndexerQProj, l)?,
                        k_proj: loader.proj(Role::IndexerKProj, l)?,
                        q_norm: loader.floats(Role::IndexerQNorm, l)?,
                        k_norm: loader.floats(Role::IndexerKNorm, l)?,
                    });
                    attention.push(
                        GatedAttentionBlock::new(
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
                    EngramPlacement::Host => EngramTable::Host(table_bytes.to_vec()),
                    EngramPlacement::Mapped => EngramTable::Mapped(Arc::clone(file)),
                };
                // The kernel is stored `[kernel, wide]` in whatever float
                // type the converter kept; the convolution reads fp32.
                let (conv_bytes, conv_ty) = loader.raw(Role::EngramConv1d, l)?;
                let conv = quant::dequantize_tensor(conv_ty, conv_bytes).map_err(err)?;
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
            attention,
            indexers,
            indexer,
            moe,
            engram,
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

    /// One position's gathered n-gram embedding rows, dequantized on the
    /// host, appended to `out`.
    fn host_rows(&self, e: &EngramWeights, rows: &[u32], out: &mut Vec<f32>) {
        let row_bytes = e.shape.row_bytes();
        let table: &[u8] = match &e.table {
            EngramTable::Host(bytes) => bytes,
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
}

impl<'a> Loader<'a> {
    fn raw(&self, role: Role, layer: Option<u32>) -> Result<(&'a [u8], GgmlType), Qwen4Error> {
        let missing = || err(format!("missing tensor {role} (layer {layer:?})"));
        let entry = self.directory.find(role, layer).ok_or_else(missing)?;
        let bytes = self
            .file
            .tensor_bytes(&entry.spec.name)
            .ok_or_else(missing)?;
        Ok((bytes, entry.info.ggml_type))
    }

    fn proj(&self, role: Role, layer: Option<u32>) -> Result<Proj, Qwen4Error> {
        let (bytes, ty) = self.raw(role, layer)?;
        Ok(Proj {
            bytes: Cuda::upload(self.stream, bytes).map_err(err)?,
            ty,
        })
    }

    fn floats(&self, role: Role, layer: Option<u32>) -> Result<CudaSlice<f32>, Qwen4Error> {
        let (bytes, ty) = self.raw(role, layer)?;
        if ty != GgmlType::F32 {
            return Err(err(format!("{role} is {}, expected f32", ty.name())));
        }
        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        Cuda::upload(self.stream, &values).map_err(err)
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
    position: usize,
    max_seq: usize,
    /// The n-gram convolution's history, `[history][wide]`, oldest first.
    engram_history: Option<CudaSlice<f32>>,
    /// The last `ngram - 1` tokens, oldest first.
    recent: Vec<u32>,
    /// An attention layer's indexer block keys, `[max_seq / block][dim]`,
    /// and the open block's raw-key sum, `[dim]`.
    index: Vec<(CudaSlice<f32>, CudaSlice<f32>)>,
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

    /// Images are the HIP build's forward's ([`Qwen4Model::SERVES_IMAGES`]):
    /// this one has no rows or positions to give them.
    pub fn set_images(
        &mut self,
        _stream: &Arc<CudaStream>,
        _model: &Qwen4Model,
        _placements: Vec<crate::image::ImagePlacement>,
        _rows: CudaSlice<f32>,
        _widest: usize,
    ) -> Result<(), Qwen4Error> {
        Err(err("this build's qwen4exp forward takes no images"))
    }

    /// A sequence here never has images.
    pub fn clear_images(&mut self) {}

    /// No sequence here is drafted for: the MTP block is the HIP build's.
    pub fn mtp_live(&self) -> bool {
        false
    }

    /// Nothing to hold without the MTP block.
    pub fn hold(&mut self, _stream: &Arc<CudaStream>) -> Result<(), Qwen4Error> {
        Err(no_mtp())
    }

    /// Nothing was held.
    pub fn take_back(&mut self, _stream: &Arc<CudaStream>) -> Result<(), Qwen4Error> {
        Err(no_mtp())
    }

    /// The sequence's images' placements: none.
    pub fn image_placements(&self) -> &[crate::image::ImagePlacement] {
        &[]
    }

    /// Every buffer this state overwrites as it advances, in the order a
    /// checkpoint holds them (`checkpoint.rs`): each Gated DeltaNet layer's
    /// recurrent state and convolution inputs, each indexer's open block,
    /// the n-gram convolution's history.
    fn each_carried(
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
        self.engram_history.as_ref().map_or(Ok(()), f)
    }

    /// As [`Self::each_carried`], to write them.
    fn each_carried_mut(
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
        self.engram_history.as_mut().map_or(Ok(()), f)
    }
}

/// Names a pass's intermediate tensors as the reference's tap does.
pub type Waypoint<'a> = &'a mut dyn FnMut(&str, usize, &CudaSlice<f32>);

const NO_LAYER: usize = usize::MAX;

/// The kernels and scratch for passes of exactly `tokens` positions.
pub struct Qwen4Pass {
    tokens: usize,
    q4: Qwen4Kernels,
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

    /// Longest sequence the indexer's score scratch covers; see
    /// [`Self::reserve`].
    max_positions: usize,
    index_keys: CudaSlice<f32>,
    index_queries: CudaSlice<f32>,
    index_scores: CudaSlice<f32>,
    index_blocks: CudaSlice<i32>,
    index_last: CudaSlice<i32>,
    index_last_host: Vec<i32>,
    /// The rows one query reads, gathered: a cache of the indexer's budget.
    gathered: KvCache,

    engram_rows: CudaSlice<i32>,
    engram_emb: CudaSlice<f32>,
    engram_key: CudaSlice<f32>,
    engram_value: CudaSlice<f32>,
    engram_gate: CudaSlice<f32>,
    engram_gated: CudaSlice<f32>,
    engram_normalized: CudaSlice<f32>,
    engram_conv: CudaSlice<f32>,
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

        let gdn =
            GdnBlock::new(ctx, GdnGeometry::from_config(config, tokens, model.eps)).map_err(err)?;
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
        Ok(Self {
            tokens,
            q4: Qwen4Kernels::new(ctx).map_err(err)?,
            gdn,
            attention,
            attn_scratch: AttnScratch::new(stream, config, tokens).map_err(err)?,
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
            max_positions: 0,
            index_keys: zeros(tokens * model.indexer.dim)?,
            index_queries: zeros(tokens * model.indexer.heads * model.indexer.dim)?,
            index_scores: zeros(1)?,
            index_blocks: Cuda::alloc_zeros::<i32>(stream, tokens * model.indexer.keep)
                .map_err(err)?,
            index_last: Cuda::alloc_zeros::<i32>(stream, tokens).map_err(err)?,
            index_last_host: vec![0; tokens],
            gathered: KvCache::new(stream, config, model.indexer.max_rows_read()).map_err(err)?,
            engram_rows: Cuda::alloc_zeros::<i32>(stream, (tokens * heads).max(1)).map_err(err)?,
            engram_emb: zeros((tokens * emb).max(1))?,
            engram_key: zeros(engram_wide.max(1))?,
            engram_value: zeros(if e.is_some() { tokens * n } else { 1 })?,
            engram_gate: zeros(if e.is_some() { tokens * g.streams } else { 1 })?,
            engram_gated: zeros(engram_wide.max(1))?,
            engram_normalized: zeros(engram_wide.max(1))?,
            engram_conv: zeros(engram_wide.max(1))?,
        })
    }

    /// Run every projection in fp32: drop the int8 tensor-core forms the
    /// attention and MoE blocks take at prefill widths, which quantize
    /// activations and so make a wide pass differ from a narrow one by that
    /// quantization. With them off, any cut of a prompt into passes computes
    /// the same arithmetic, which is what the cut-invariance gates compare.
    pub fn disable_tensor_cores(&mut self) {
        self.moe.disable_tensor_cores();
        for block in &mut self.attention {
            block.disable_tensor_cores();
        }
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
        let d_position = Cuda::alloc_zeros::<i32>(stream, 2).map_err(err)?;
        // SAFETY: both views are inside the two-element buffer just
        // allocated and live exactly as long as the state that owns it.
        let slot_view = unsafe { crate::viewslice::subslice(stream, &d_position, 0, 1) };
        let rope_view = unsafe { crate::viewslice::subslice(stream, &d_position, 1, 1) };
        let engram_history = match &model.engram {
            Some(e) => Some(
                Cuda::alloc_zeros::<f32>(stream, e.shape.history() * model.streams.wide())
                    .map_err(err)?,
            ),
            None => None,
        };
        Ok(Qwen4State {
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
        })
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
        self.run_with_waypoints(stream, model, state, tokens, &mut |_, _, _| {})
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
    pub fn run_with_waypoints(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        on: Waypoint<'_>,
    ) -> Result<(), Qwen4Error> {
        let t = self.tokens;
        if tokens.len() != t {
            return Err(err(format!(
                "this pass runs {t} positions, got {}",
                tokens.len()
            )));
        }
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
        on("model.input_embed", NO_LAYER, &self.embedding);
        // The residual starts as `streams` copies of the embedding: a combine
        // of the embedding into zeros at weight `2 * sigmoid(0) = 1`.
        let unit = Streams { rank: 0, ..g };
        Cuda::copy_all(stream, &self.zero_wide, &mut self.residual).map_err(err)?;
        self.q4
            .combine(
                stream,
                unit,
                &mut self.residual,
                &self.embedding,
                &self.zero_inject,
                t,
            )
            .map_err(err)?;

        // --- the layers ---------------------------------------------------
        let (mut gdn_slot, mut attn_slot) = (0usize, 0usize);
        for layer in 0..config.num_layers {
            let l = layer as usize;
            if let Some(e) = model.engram.as_ref().filter(|e| e.config.layer == layer) {
                self.engram(stream, model, e, state, tokens, l, on)?;
            }

            // 1. the token mixer, from the mixed streams.
            self.mix(stream, model, &model.mixers[l][0], l, on)?;
            match config.layer_kind(layer) {
                LayerKind::GatedDeltaNet => {
                    self.gdn
                        .forward(
                            stream,
                            &model.gdn[gdn_slot],
                            None,
                            &mut state.gdn[gdn_slot],
                            &self.mixed,
                            &mut self.discard,
                        )
                        .map_err(err)?;
                    let out = self.gdn.projected().expect("the forward just ran");
                    on("linear_attn_out", l, out);
                    self.q4
                        .combine(stream, unit, &mut self.residual, out, &self.inject, t)
                        .map_err(err)?;
                    gdn_slot += 1;
                }
                LayerKind::GatedAttention => {
                    let sparse = self.index(stream, model, state, attn_slot, l, on)?;
                    if sparse {
                        self.attention[attn_slot]
                            .forward_sparse(
                                stream,
                                &mut self.attn_scratch,
                                &self.mixed,
                                &mut state.kv[attn_slot],
                                state.position,
                                &state.slot_view,
                                RopeSource::Scalar(&state.rope_view),
                                &mut self.discard,
                                SparseRead {
                                    kernels: &self.q4,
                                    indexer: model.indexer,
                                    blocks: &self.index_blocks,
                                    last_row: &self.index_last,
                                    keys: &mut self.gathered.k,
                                    values: &mut self.gathered.v,
                                },
                            )
                            .map_err(err)?;
                    } else {
                        self.attention[attn_slot]
                            .forward(
                                stream,
                                &mut self.attn_scratch,
                                &self.mixed,
                                &mut state.kv[attn_slot],
                                state.position,
                                &state.slot_view,
                                RopeSource::Scalar(&state.rope_view),
                                &mut self.discard,
                            )
                            .map_err(err)?;
                    }
                    let out = self.attn_scratch.projected();
                    on("attn_output", l, out);
                    self.q4
                        .combine(stream, unit, &mut self.residual, out, &self.inject, t)
                        .map_err(err)?;
                    attn_slot += 1;
                }
            }
            on("hc_combine", l, &self.residual);

            // 2. the feed-forward.
            self.mix(stream, model, &model.mixers[l][1], l, on)?;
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
            self.q4
                .combine(
                    stream,
                    unit,
                    &mut self.residual,
                    &self.ffn_out,
                    &self.inject,
                    t,
                )
                .map_err(err)?;
            on("hc_combine", l, &self.residual);
            on("l_last", l, &self.residual);
        }

        // --- the head -----------------------------------------------------
        self.mix(stream, model, &model.head_mixer, NO_LAYER, on)?;
        Cuda::copy(stream, &self.mixed, 0, &mut self.final_hidden, 0, t * n).map_err(err)?;
        on("result_norm", NO_LAYER, &self.final_hidden);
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
            .forward(
                stream,
                HeadTensor {
                    bytes: &model.lm_head,
                    format: model.lm_head_format,
                },
                &self.last_hidden,
                1,
                &mut self.logits,
            )
            .map_err(err)?;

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

    /// `get_rows(token_embd.weight, ids)` into `self.embedding`.
    fn embed(&mut self, stream: &Arc<CudaStream>, model: &Qwen4Model) -> Result<(), Qwen4Error> {
        let cfg = LaunchDims {
            grid_dim: (self.tokens as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (hidden, tokens) = (model.streams.hidden as i32, self.tokens as i32);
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
    fn index(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        slot: usize,
        layer: usize,
        on: Waypoint<'_>,
    ) -> Result<bool, Qwen4Error> {
        let (t, ix, n) = (self.tokens, model.indexer, model.streams.hidden);
        let w = &model.indexers[slot];
        let (pooled, partial) = &mut state.index[slot];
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
        on("indexer_k_raw", layer, &self.index_keys);
        self.q4
            .index_pool(
                stream,
                ix,
                &self.index_keys,
                partial,
                pooled,
                &w.k_norm,
                &state.slot_view,
                state.position,
                t,
            )
            .map_err(err)?;
        if ix.is_dense(state.position + t - 1) {
            return Ok(false);
        }
        if state.max_seq > self.max_positions {
            return Err(err(format!(
                "this pass reserved score scratch for sequences of up to {} positions, not {}",
                self.max_positions, state.max_seq
            )));
        }
        self.gdn
            .project(
                stream,
                w.q_proj.view()?,
                &self.mixed,
                &mut self.index_queries,
                n,
                ix.heads * ix.dim,
                t,
            )
            .map_err(err)?;
        self.q4
            .index_query(
                stream,
                ix,
                &mut self.index_queries,
                &w.q_norm,
                &state.slot_view,
                t,
            )
            .map_err(err)?;
        self.q4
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
                self.max_positions / ix.block,
            )
            .map_err(err)?;
        for (i, last) in self.index_last_host.iter_mut().enumerate() {
            *last = ix.rows_read(state.position + i) as i32 - 1;
        }
        Cuda::copy_from_host(stream, &self.index_last_host, &mut self.index_last, 0)
            .map_err(err)?;
        Ok(true)
    }

    /// One stream mixer: `self.residual` into `self.mixed`, and for a layer's
    /// mixer the injection weights into `self.inject`.
    fn mix(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        w: &MixerWeights,
        layer: usize,
        on: Waypoint<'_>,
    ) -> Result<(), Qwen4Error> {
        let (t, g) = (self.tokens, model.streams);
        let wide = g.wide();
        self.q4
            .stream_norm(
                stream,
                g,
                &self.residual,
                &w.norm,
                &mut self.normalized,
                t,
                model.eps,
            )
            .map_err(err)?;
        on("hc_norm", layer, &self.normalized);
        self.gdn
            .project(
                stream,
                w.down.view()?,
                &self.normalized,
                &mut self.bottleneck,
                wide,
                g.rank,
                t,
            )
            .map_err(err)?;
        self.q4
            .mix_bottleneck(stream, g, &mut self.bottleneck, t, g.rank)
            .map_err(err)?;
        if let Some(inject) = &w.inject {
            self.gdn
                .project(
                    stream,
                    inject.view()?,
                    &self.normalized,
                    &mut self.inject,
                    wide,
                    g.streams,
                    t,
                )
                .map_err(err)?;
            // The same `1 / streams` the bottleneck takes, and no SiLU.
            let linear = Streams { rank: 0, ..g };
            self.q4
                .mix_bottleneck(stream, linear, &mut self.inject, t, g.streams)
                .map_err(err)?;
            on("hc_inject", layer, &self.inject);
        }
        self.gdn
            .project(
                stream,
                w.up.view()?,
                &self.bottleneck,
                &mut self.gate,
                g.rank,
                wide,
                t,
            )
            .map_err(err)?;
        on("hc_gate", layer, &self.gate);
        self.q4
            .mix_gate(stream, g, &self.normalized, &self.gate, &mut self.mixed, t)
            .map_err(err)?;
        on("hc_mixed", layer, &self.mixed);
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
        let (t, g) = (self.tokens, model.streams);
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
                        t * heads,
                    )
                    .map_err(err)?;
            }
            EngramTable::Host(_) | EngramTable::Mapped(_) => {
                let mut emb = Vec::with_capacity(t * e.shape.embedding());
                model.host_rows(e, &rows, &mut emb);
                Cuda::copy_from_host(stream, &emb, &mut self.engram_emb, 0).map_err(err)?;
            }
        }
        on("ple_embd", NO_LAYER, &self.engram_emb);

        let emb = e.shape.embedding();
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
        self.q4
            .engram_gate(
                stream,
                g,
                &self.engram_key,
                &self.engram_value,
                &self.residual,
                &e.norm_key,
                &e.norm_query,
                &e.norm_conv,
                &mut self.engram_gate,
                &mut self.engram_gated,
                &mut self.engram_normalized,
                t,
                model.eps,
            )
            .map_err(err)?;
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
