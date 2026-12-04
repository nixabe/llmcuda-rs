//! `qwen4exp` (Qwen4-35B-A3B) on the HIP backend.
//!
//! The same model, state and pass as the CUDA module of this name
//! (`src/qwen4/mod.rs`), with the same API, so that its serving runtime
//! (`serve.rs`, included from there) runs unchanged on either. What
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

#[path = "../qwen4/serve.rs"]
pub(crate) mod serve;

use std::cell::RefCell;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, DeviceAddress};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::gdn::{GdnKernels, GdnScratch};
use llmcuda_cuda::kernels::gdn_chunked::{GdnChunkedKernels, GdnChunkedScratch};
use llmcuda_cuda::kernels::gq::{Format, GqKernels, MMA_CHUNK, Matrix, Q8_1_BLOCK, Q8_1_BYTES};
use llmcuda_cuda::kernels::qwen4::{EngramShape, Indexer, Qwen4Kernels, Streams};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::quant;
use llmcuda_model::config::{KvCacheType, KvCacheTypes, LayerKind};
use llmcuda_model::weights::{Directory, Role, WeightSchema};
use llmcuda_model::{EngramConfig, ModelConfig};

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
    /// The whole table in device memory. This backend has no room for it
    /// beside the rest of the weights on the card it targets, and reads the
    /// table from host memory instead, as [`Self::Host`].
    Device,
    /// The whole table copied into host memory; rows are dequantized on the
    /// host and uploaded, `heads * row_dim` floats a position.
    Host,
    /// Rows read through the file's memory mapping, and so from the page
    /// cache or the disk.
    Mapped,
}

enum EngramTable {
    Host(Vec<u8>),
    Mapped,
}

/// A weight in the file's own layout: `rows` rows of `cols` values.
struct Mat {
    bytes: CudaSlice<u8>,
    ty: GgmlType,
    rows: usize,
    cols: usize,
}

impl Mat {
    fn matrix(&self, stream: &Arc<CudaStream>) -> Matrix {
        Matrix {
            at: Cuda::address(&self.bytes, stream),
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
    norm: CudaSlice<f32>,
    /// `[rank][wide]`.
    down: Mat,
    /// `[streams][wide]`: the injection rows, absent for the head's mixer.
    inject: Option<Mat>,
    /// `[wide][rank]`.
    up: Mat,
}

struct GdnWeights {
    /// `[q | k | v | z][hidden]`.
    qkv_gate: Mat,
    /// `[beta | alpha][hidden]`.
    beta_alpha: Mat,
    /// `[channels][kernel]`.
    conv: CudaSlice<f32>,
    a: CudaSlice<f32>,
    dt: CudaSlice<f32>,
    norm: CudaSlice<f32>,
    out: Mat,
}

struct AttnWeights {
    /// Each head's query, then its output gate.
    q: Mat,
    k: Mat,
    v: Mat,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    out: Mat,
    index_q: Mat,
    index_k: Mat,
    index_q_norm: CudaSlice<f32>,
    index_k_norm: CudaSlice<f32>,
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
}

impl MoeWeights {
    /// The three routed stacks' bytes, each rounded up to [`STAGE_ALIGN`]:
    /// what staging them takes.
    fn staged_bytes(&self) -> usize {
        [&self.gate, &self.up, &self.down]
            .iter()
            .map(|m| Cuda::buffer_len(&m.bytes).next_multiple_of(STAGE_ALIGN))
            .sum()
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
    norm_key: CudaSlice<f32>,
    norm_query: CudaSlice<f32>,
    norm_conv: CudaSlice<f32>,
    conv: CudaSlice<f32>,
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
    engram: Option<EngramWeights>,
    kernels: Kernels,
    scratch: RefCell<Option<Scratch>>,
    /// Device room for one host layer's routed stacks, which a wide pass
    /// copies in before reading them; `None` with every expert on the
    /// device.
    staging: Option<RefCell<CudaSlice<u8>>>,
    /// The layer whose stacks `staging` holds, if any: the weights never
    /// change, so a layer run over several passes in a row (a group, see
    /// [`Qwen4Pass::run_group`]) is copied in once.
    staged: std::cell::Cell<Option<usize>>,
}

/// Most passes [`Qwen4Pass::run_group`] runs layer by layer at once.
pub const MAX_GROUP: usize = 8;

struct Loader<'a> {
    stream: &'a Arc<CudaStream>,
    file: &'a GgufFile,
    directory: &'a Directory<'a>,
}

impl<'a> Loader<'a> {
    fn raw(
        &self,
        role: Role,
        layer: Option<u32>,
    ) -> Result<(&'a [u8], GgmlType, &'a [u64]), Qwen4Error> {
        let missing = || err(format!("missing tensor {role} (layer {layer:?})"));
        let entry = self.directory.find(role, layer).ok_or_else(missing)?;
        let bytes = self
            .file
            .tensor_bytes(&entry.spec.name)
            .ok_or_else(missing)?;
        Ok((bytes, entry.info.ggml_type, &entry.info.dims))
    }

    /// Ask for a tensor's bytes in one go before reading them: on a cold
    /// file the reads are then large and concurrent, not a page fault at a
    /// time.
    fn fetch(&self, bytes: &[u8]) {
        self.file.prefetch([bytes]);
    }

    /// A tensor's bytes are copied where they go: out of the working set
    /// with them (`GgufFile::release_range`), so that the file's pages do
    /// not pile up over the load and push the host-memory copies (the
    /// experts, the n-gram table) out to the page file.
    fn done(&self, bytes: &[u8]) {
        self.file.release_range(bytes);
    }

    /// A matrix of `rows` rows (all dimensions after the first) of
    /// `dims[0]` values.
    fn mat(&self, role: Role, layer: Option<u32>) -> Result<Mat, Qwen4Error> {
        let (bytes, ty, dims) = self.raw(role, layer)?;
        Self::check(role, ty)?;
        let cols = dims[0] as usize;
        let rows = dims[1..].iter().product::<u64>().max(1) as usize;
        self.fetch(bytes);
        let uploaded = Cuda::upload(self.stream, bytes).map_err(err)?;
        self.done(bytes);
        Ok(Mat {
            bytes: uploaded,
            ty,
            rows,
            cols,
        })
    }

    /// An expert stack: one matrix's rows (`dims[1]`), the stack uploaded
    /// whole, or with `host` copied into mapped host memory the kernels
    /// read in place.
    fn stack(&self, role: Role, layer: Option<u32>, host: bool) -> Result<Mat, Qwen4Error> {
        let (raw, ty, dims) = self.raw(role, layer)?;
        Self::check(role, ty)?;
        self.fetch(raw);
        let bytes = if host {
            Cuda::upload_host_resident(self.stream, raw)
        } else {
            Cuda::upload(self.stream, raw)
        };
        self.done(raw);
        Ok(Mat {
            bytes: bytes.map_err(err)?,
            ty,
            rows: dims[1] as usize,
            cols: dims[0] as usize,
        })
    }

    fn check(role: Role, ty: GgmlType) -> Result<(), Qwen4Error> {
        if Format(ty as u32).is_supported() {
            Ok(())
        } else {
            Err(err(format!(
                "{role} is {}, which the HIP products do not read",
                ty.name()
            )))
        }
    }

    fn floats_host(&self, role: Role, layer: Option<u32>) -> Result<Vec<f32>, Qwen4Error> {
        let (bytes, ty, _) = self.raw(role, layer)?;
        let values = quant::dequantize_tensor(ty, bytes).map_err(err);
        self.done(bytes);
        values
    }

    fn floats(&self, role: Role, layer: Option<u32>) -> Result<CudaSlice<f32>, Qwen4Error> {
        let values = self.floats_host(role, layer)?;
        Cuda::upload(self.stream, &values).map_err(err)
    }
}

/// The formats the products are compiled for.
fn note(formats: &mut Vec<GgmlType>, m: &Mat) {
    if !m.is_float() && !formats.contains(&m.ty) {
        formats.push(m.ty);
    }
}

impl Qwen4Model {
    /// Upload every tensor the trunk reads and compile the kernels.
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
    /// the model file's own when one is given: a GGUF holding one table of
    /// the model's shape (`per_layer_token_embd.weight`, or its only tensor)
    /// in any format `llmcuda_kernels::quant` decodes. Unsloth publishes
    /// such tables beside its quants in several formats, which llama.cpp
    /// loads with `--ple`.
    ///
    /// The routed experts of the first `host_expert_layers` layers are held
    /// in mapped host memory and read across the bus where a pass selects
    /// them, as llama.cpp's `--n-cpu-moe` keeps them off the card (it runs
    /// them on the processor; here the device reads them in place). A
    /// layer's stacks are about a fortieth of the weights.
    pub fn load_with_table(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Arc<GgufFile>,
        placement: EngramPlacement,
        table: Option<&Arc<GgufFile>>,
        host_expert_layers: usize,
    ) -> Result<Self, Qwen4Error> {
        let config = ModelConfig::from_gguf(file).map_err(err)?;
        Self::load_inner(
            ctx,
            stream,
            file,
            config,
            placement,
            table,
            host_expert_layers,
        )
    }

    /// As [`Self::load`], with a configuration the caller has already read.
    pub fn load_with(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Arc<GgufFile>,
        config: ModelConfig,
        placement: EngramPlacement,
    ) -> Result<Self, Qwen4Error> {
        Self::load_inner(ctx, stream, file, config, placement, None, 0)
    }

    fn load_inner(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Arc<GgufFile>,
        config: ModelConfig,
        placement: EngramPlacement,
        alternate: Option<&Arc<GgufFile>>,
        host_expert_layers: usize,
    ) -> Result<Self, Qwen4Error> {
        let q4 = config
            .qwen4
            .ok_or_else(|| err(format!("`{}` is not qwen4exp", config.architecture)))?;
        let moe_config = config
            .moe()
            .ok_or_else(|| err("qwen4exp without a routed feed-forward is not supported"))?;
        let schema = WeightSchema::new(&config);
        let directory = schema
            .resolve(file)
            .map_err(|e| err(format!("{} tensors do not match the schema", e.len())))?;
        let get_f32 = |suffix: &str| {
            let key = config.hparam_key(suffix);
            file.get_f32(&key)
                .ok_or_else(|| err(format!("GGUF `{key}` is missing")))
        };
        let eps = get_f32("attention.layer_norm_rms_epsilon")?;
        let rope_theta = get_f32("rope.freq_base")?;
        let hidden = config.hidden_size as usize;
        let streams = Streams {
            hidden,
            streams: q4.streams as usize,
            rank: q4.mixer_rank as usize,
        };
        let indexer = Indexer {
            heads: q4.indexer_heads as usize,
            dim: q4.indexer_head_dim as usize,
            block: q4.sparse_block as usize,
            keep: (q4.sparse_budget / q4.sparse_block) as usize,
            rope_dim: config.attention.rope_dim as usize,
            theta: rope_theta,
            eps,
        };
        if config.attention.head_dim != 256 {
            return Err(err(format!(
                "attention heads of {} (only 256 is implemented here)",
                config.attention.head_dim
            )));
        }

        let loader = Loader {
            stream,
            file,
            directory: &directory,
        };
        let (mut dense, mut experts) = (Vec::new(), Vec::new());

        // --- the globals --------------------------------------------------
        let (_, embd_ty, embd_dims) = loader.raw(Role::TokenEmbedding, None)?;
        if embd_dims[0] as usize != hidden {
            return Err(err("the token embedding's rows are not the hidden width"));
        }
        let lm_head = loader.mat(Role::LmHead, None)?;
        note(&mut dense, &lm_head);
        let head_mixer = MixerWeights {
            norm: loader.floats(Role::HcHeadNorm, None)?,
            down: loader.mat(Role::HcHeadDown, None)?,
            inject: None,
            up: loader.mat(Role::HcHeadUp, None)?,
        };
        note(&mut dense, &head_mixer.down);
        note(&mut dense, &head_mixer.up);

        // --- the layers ---------------------------------------------------
        let (mut mixers, mut layers, mut moe) = (Vec::new(), Vec::new(), Vec::new());
        for layer in 0..config.num_layers {
            let l = Some(layer);
            let mixer = |norm, down_inject, up| -> Result<MixerWeights, Qwen4Error> {
                // The bottleneck rows, then one row a stream: a row is whole
                // quantization blocks, so each part is a byte range.
                let (bytes, ty, dims) = loader.raw(down_inject, l)?;
                Loader::check(down_inject, ty)?;
                let row = bytes.len() / streams.bottleneck_row();
                if bytes.len() != row * streams.bottleneck_row() {
                    return Err(err(format!("blk.{layer} {down_inject} is not whole rows")));
                }
                let split = streams.rank * row;
                let cols = dims[0] as usize;
                Ok(MixerWeights {
                    norm: loader.floats(norm, l)?,
                    down: Mat {
                        bytes: Cuda::upload(stream, &bytes[..split]).map_err(err)?,
                        ty,
                        rows: streams.rank,
                        cols,
                    },
                    inject: Some(Mat {
                        bytes: Cuda::upload(stream, &bytes[split..]).map_err(err)?,
                        ty,
                        rows: streams.streams,
                        cols,
                    }),
                    up: loader.mat(up, l)?,
                })
            };
            let pair = [
                mixer(Role::HcAttnNorm, Role::HcAttnDownInject, Role::HcAttnUp)?,
                mixer(Role::HcFfnNorm, Role::HcFfnDownInject, Role::HcFfnUp)?,
            ];
            for m in &pair {
                note(&mut dense, &m.down);
                note(
                    &mut dense,
                    m.inject.as_ref().expect("a layer mixer injects"),
                );
                note(&mut dense, &m.up);
            }
            mixers.push(pair);
            let block = match config.layer_kind(layer) {
                LayerKind::GatedDeltaNet => {
                    let w = GdnWeights {
                        qkv_gate: loader.mat(Role::GdnQkvGate, l)?,
                        beta_alpha: loader.mat(Role::GdnBetaAlpha, l)?,
                        conv: loader.floats(Role::GdnConv1d, l)?,
                        a: loader.floats(Role::GdnA, l)?,
                        dt: loader.floats(Role::GdnDtBias, l)?,
                        norm: loader.floats(Role::GdnNorm, l)?,
                        out: loader.mat(Role::GdnOut, l)?,
                    };
                    for m in [&w.qkv_gate, &w.beta_alpha, &w.out] {
                        note(&mut dense, m);
                    }
                    Mixer::Gdn(Box::new(w))
                }
                LayerKind::GatedAttention => {
                    let w = AttnWeights {
                        q: loader.mat(Role::AttnQGate, l)?,
                        k: loader.mat(Role::AttnK, l)?,
                        v: loader.mat(Role::AttnV, l)?,
                        q_norm: loader.floats(Role::AttnQNorm, l)?,
                        k_norm: loader.floats(Role::AttnKNorm, l)?,
                        out: loader.mat(Role::AttnOut, l)?,
                        index_q: loader.mat(Role::IndexerQProj, l)?,
                        index_k: loader.mat(Role::IndexerKProj, l)?,
                        index_q_norm: loader.floats(Role::IndexerQNorm, l)?,
                        index_k_norm: loader.floats(Role::IndexerKNorm, l)?,
                    };
                    for m in [&w.q, &w.k, &w.v, &w.out, &w.index_q, &w.index_k] {
                        note(&mut dense, m);
                    }
                    Mixer::Attn(Box::new(w))
                }
            };
            layers.push(block);
            let host = (layer as usize) < host_expert_layers;
            let w = MoeWeights {
                router: loader.mat(Role::MoeRouter, l)?,
                gate: loader.stack(Role::MoeGateExps, l, host)?,
                up: loader.stack(Role::MoeUpExps, l, host)?,
                down: loader.stack(Role::MoeDownExps, l, host)?,
                shared_gate: loader.mat(Role::MoeSharedGate, l)?,
                shared_up: loader.mat(Role::MoeSharedUp, l)?,
                shared_down: loader.mat(Role::MoeSharedDown, l)?,
                shared_gate_inp: loader.mat(Role::MoeSharedGateInp, l)?,
                host,
            };
            if w.gate.ty != w.up.ty || w.gate.rows != w.up.rows {
                return Err(err(format!(
                    "blk.{layer}: the gate and up expert stacks differ ({} and {})",
                    w.gate.ty.name(),
                    w.up.ty.name()
                )));
            }
            if w.gate.rows != moe_config.expert_intermediate as usize || w.down.rows != hidden {
                return Err(err(format!("blk.{layer}: the expert stacks' shapes")));
            }
            for m in [&w.router, &w.shared_gate, &w.shared_up, &w.shared_down] {
                note(&mut dense, m);
            }
            note(&mut experts, &w.gate);
            note(&mut experts, &w.down);
            moe.push(w);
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
                let (table_file, table_name, table_bytes, table_ty) = match alternate {
                    None => {
                        let (bytes, ty, _) = loader.raw(Role::EngramTable, None)?;
                        let name = Role::EngramTable.suffix().to_owned();
                        (file.clone(), name, bytes, ty)
                    }
                    Some(alt) => {
                        let info = alt
                            .tensor(Role::EngramTable.suffix())
                            .or(match alt.tensors() {
                                [only] => Some(only),
                                _ => None,
                            })
                            .ok_or_else(|| {
                                err(format!(
                                    "the n-gram table file holds no `{}` and is not a single table",
                                    Role::EngramTable.suffix()
                                ))
                            })?;
                        if info.dims[..] != [e.row_dim as u64, e.table_rows] {
                            return Err(err(format!(
                                "the n-gram table file's `{}` is {:?}, the model's table [{}, {}]",
                                info.name, info.dims, e.row_dim, e.table_rows
                            )));
                        }
                        let bytes = alt
                            .tensor_bytes(&info.name)
                            .ok_or_else(|| err("the n-gram table file's data is missing"))?;
                        (alt.clone(), info.name.clone(), bytes, info.ggml_type)
                    }
                };
                if !(shape.row_dim as u64).is_multiple_of(table_ty.block_size()) {
                    return Err(err(format!(
                        "n-gram rows of {} are not whole {} blocks",
                        shape.row_dim,
                        table_ty.name()
                    )));
                }
                let row_bytes =
                    shape.row_dim / table_ty.block_size() as usize * table_ty.type_size() as usize;
                if table_bytes.len() as u64 != e.table_rows * row_bytes as u64 {
                    return Err(err(format!(
                        "the n-gram table is {} bytes of {}, not {} rows of {}",
                        table_bytes.len(),
                        table_ty.name(),
                        e.table_rows,
                        shape.row_dim
                    )));
                }
                // A position's rows are decoded on the host: the format must
                // be one the decoders read.
                quant::dequantize_tensor(table_ty, &table_bytes[..row_bytes])
                    .map_err(|e| err(format!("an n-gram table in {}: {e}", table_ty.name())))?;
                let table = match placement {
                    EngramPlacement::Host | EngramPlacement::Device => {
                        // Read in large requests, and out of the working
                        // set once copied: the table is 10.7 GiB, and its
                        // pages beside the copy push the copy to the page
                        // file.
                        table_file.prefetch([table_bytes]);
                        let copy = table_bytes.to_vec();
                        table_file.release_range(table_bytes);
                        EngramTable::Host(copy)
                    }
                    EngramPlacement::Mapped => EngramTable::Mapped,
                };
                let conv = loader.floats_host(Role::EngramConv1d, l)?;
                if conv.len() != streams.wide() * shape.kernel {
                    return Err(err("the n-gram convolution kernel has the wrong shape"));
                }
                let w = EngramWeights {
                    config: e,
                    shape,
                    table,
                    table_ty,
                    table_file,
                    table_name,
                    key: loader.mat(Role::EngramKey, l)?,
                    value: loader.mat(Role::EngramValue, l)?,
                    norm_key: loader.floats(Role::EngramNormKey, l)?,
                    norm_query: loader.floats(Role::EngramNormQuery, l)?,
                    norm_conv: loader.floats(Role::EngramNormConv, l)?,
                    conv: Cuda::upload(stream, &conv).map_err(err)?,
                };
                note(&mut dense, &w.key);
                note(&mut dense, &w.value);
                Some(w)
            }
        };

        let g = config.gdn;
        let kernels = Kernels {
            gq: GqKernels::new(
                ctx,
                &dense.iter().map(|&t| Format(t as u32)).collect::<Vec<_>>(),
                &experts
                    .iter()
                    .map(|&t| Format(t as u32))
                    .collect::<Vec<_>>(),
            )
            .map_err(err)?,
            q4: Qwen4Kernels::new(ctx).map_err(err)?,
            gdn: GdnKernels::new(
                ctx,
                g.head_dim as usize,
                g.value_heads as usize,
                g.qk_heads as usize,
            )
            .map_err(err)?,
            chunked: GdnChunkedKernels::new(
                ctx,
                g.head_dim as usize,
                g.value_heads as usize,
                g.qk_heads as usize,
                g.chunk_len as usize,
            )
            .map_err(err)?,
        };

        // Every weight is on the device (or copied to host memory), so the
        // file's pages that were read to put it there need not stay resident:
        // left in the working set they are most of the file (14 GB of
        // UD-IQ2_S's 25.5), and push out of memory the n-gram rows a server
        // still reads through the mapping. Rows read later fault back in.
        file.release_resident();
        if let Some(table) = alternate {
            table.release_resident();
        }
        // Except the token embedding, which every pass and step reads a row
        // of on the host: asked back into the file cache whole. Released
        // with the rest, a step's one new row came from the disk, 0.4-1.1
        // ms with the device idle. Out of the working set, a row is then a
        // soft fault; the cache's pages are not the process's commit.
        if let Some(table) = file.tensor_bytes(Role::TokenEmbedding.suffix()) {
            file.prefetch([table]);
        }

        Ok(Self {
            config,
            file: Arc::clone(file),
            eps,
            rope_theta,
            streams,
            indexer,
            embd_ty,
            lm_head,
            head_mixer,
            mixers,
            layers,
            staged: std::cell::Cell::new(None),
            staging: {
                let bytes = moe
                    .iter()
                    .filter(|w| w.host)
                    .map(MoeWeights::staged_bytes)
                    .max();
                match bytes {
                    Some(b) => Some(RefCell::new(
                        Cuda::alloc_zeros::<u8>(stream, b).map_err(err)?,
                    )),
                    None => None,
                }
            },
            moe,
            engram,
            kernels,
            scratch: RefCell::new(None),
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
    gdn: Vec<(CudaSlice<f32>, CudaSlice<f32>)>,
    /// An attention layer's key and value caches, `max_seq` rows of
    /// `[kv_heads][256]`, binary16 or q8_0 as the model said when this was
    /// made.
    kv: Vec<(CudaSlice<u8>, CudaSlice<u8>)>,
    kv_q8: bool,
    /// `[position, position]` for each pass of a group (one for a single
    /// pass): the first position of the pass, as the indexer kernels read
    /// it.
    d_position: CudaSlice<i32>,
    position: usize,
    max_seq: usize,
    engram_history: Option<CudaSlice<f32>>,
    recent: Vec<u32>,
    /// An attention layer's indexer block keys and open block's key sum.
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
    group_residual: Vec<CudaSlice<f32>>,
    embedding: CudaSlice<f32>,
    residual: CudaSlice<f32>,
    normalized: CudaSlice<f32>,
    /// q8_1 activations: two, for the products whose input outlives a
    /// second quantization.
    qa: CudaSlice<u8>,
    qb: CudaSlice<u8>,
    bottleneck: CudaSlice<f32>,
    inject: CudaSlice<f32>,
    zero_inject: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    mixed: CudaSlice<f32>,
    block_out: CudaSlice<f32>,

    qkvz: CudaSlice<f32>,
    ba: CudaSlice<f32>,
    gq: CudaSlice<f32>,
    gk: CudaSlice<f32>,
    gv: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    decay: CudaSlice<f32>,
    core: CudaSlice<f32>,
    gated: CudaSlice<f32>,
    gdn_scratch: GdnScratch,
    chunked_scratch: GdnChunkedScratch,

    qfull: CudaSlice<f32>,
    kraw: CudaSlice<f32>,
    vraw: CudaSlice<f32>,
    q: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    part_o: CudaSlice<f32>,
    part_ml: CudaSlice<f32>,
    index_keys: CudaSlice<f32>,
    index_queries: CudaSlice<f32>,
    /// Grown by [`Qwen4Pass::reserve`].
    index_scores: CudaSlice<f32>,
    index_stride: usize,
    index_blocks: CudaSlice<i32>,

    logits: CudaSlice<f32>,
    ids: CudaSlice<i32>,
    weights: CudaSlice<f32>,
    sorted: CudaSlice<i32>,
    chunks: CudaSlice<i32>,
    nchunks: CudaSlice<i32>,
    act: CudaSlice<f32>,
    expert_out: CudaSlice<f32>,
    sh_gate: CudaSlice<f32>,
    sh_up: CudaSlice<f32>,
    shared: CudaSlice<f32>,
    sh_logit: CudaSlice<f32>,

    engram_emb: CudaSlice<f32>,
    engram_key: CudaSlice<f32>,
    engram_value: CudaSlice<f32>,
    engram_gate: CudaSlice<f32>,
    engram_gated: CudaSlice<f32>,
    engram_normalized: CudaSlice<f32>,
    engram_conv: CudaSlice<f32>,
}

impl Scratch {
    fn new(
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        w: usize,
        index_stride: usize,
    ) -> Result<Self, Qwen4Error> {
        let c = &model.config;
        let g = model.streams;
        let (n, wide) = (g.hidden, g.wide());
        let gd = c.gdn;
        let (d, vh, kh) = (
            gd.head_dim as usize,
            gd.value_heads as usize,
            gd.qk_heads as usize,
        );
        let (key_dim, value_dim) = (kh * d, vh * d);
        let channels = 2 * key_dim + value_dim;
        let a = c.attention;
        let (qh, kvh, ad) = (a.q_heads as usize, a.kv_heads as usize, a.head_dim as usize);
        let m = c.moe().expect("checked at load");
        let (e, k, inter) = (
            m.num_experts as usize,
            m.experts_per_token as usize,
            m.expert_intermediate as usize,
        );
        let sh_inter = model.moe[0].shared_gate.rows;
        let ix = model.indexer;
        let emb = model.engram.as_ref().map_or(0, |e| e.shape.embedding());
        let pairs = w * k;
        let widest = [wide, value_dim, qh * ad, k * inter, sh_inter, emb, n]
            .into_iter()
            .max()
            .expect("non-empty");
        let q8 = (pairs.max(w) * widest).div_ceil(Q8_1_BLOCK) * Q8_1_BYTES;
        let f = |len: usize| Cuda::alloc_zeros::<f32>(stream, len.max(1)).map_err(err);
        let i = |len: usize| Cuda::alloc_zeros::<i32>(stream, len.max(1)).map_err(err);
        let u8s = |len: usize| Cuda::alloc_zeros::<u8>(stream, len.max(1)).map_err(err);
        let splits_rows = w.max(256);
        let max_chunks = GqKernels::max_chunks(pairs, e, GqKernels::moe_width(w).max(1))
            .max(GqKernels::max_chunks(pairs, e, 1));
        Ok(Self {
            tokens: w,
            host_rows: Vec::with_capacity(w * n.max(emb)),
            host_positions: Vec::with_capacity(2 * MAX_GROUP),
            group_residual: Vec::new(),
            embedding: f(w * n)?,
            residual: f(w * wide)?,
            normalized: f(w * wide)?,
            qa: u8s(q8)?,
            qb: u8s(q8)?,
            bottleneck: f(w * g.rank)?,
            inject: f(w * g.streams)?,
            zero_inject: f(w * g.streams)?,
            gate: f(w * wide)?,
            mixed: f(w * n)?,
            block_out: f(w * n)?,
            qkvz: f(w * (channels + value_dim))?,
            ba: f(w * 2 * vh)?,
            gq: f(w * key_dim)?,
            gk: f(w * key_dim)?,
            gv: f(w * value_dim)?,
            beta: f(w * vh)?,
            decay: f(w * vh)?,
            core: f(w * value_dim)?,
            gated: f(w * value_dim)?,
            gdn_scratch: model.kernels.gdn.scratch(stream).map_err(err)?,
            chunked_scratch: model.kernels.chunked.scratch(stream, w).map_err(err)?,
            qfull: f(w * qh * 2 * ad)?,
            kraw: f(w * kvh * ad)?,
            vraw: f(w * kvh * ad)?,
            q: f(w * qh * ad)?,
            attn: f(w * qh * ad)?,
            part_o: f(splits_rows * qh * ad)?,
            part_ml: f(splits_rows * qh * 2)?,
            index_keys: f(w * ix.dim)?,
            index_queries: f(w * ix.heads * ix.dim)?,
            index_scores: f(w * index_stride)?,
            index_stride,
            index_blocks: i(w * ix.keep)?,
            logits: f(w * e)?,
            ids: i(pairs)?,
            weights: f(pairs)?,
            sorted: i(pairs)?,
            chunks: i(3 * max_chunks)?,
            nchunks: i(1)?,
            act: f(pairs * inter)?,
            expert_out: f(pairs * n)?,
            sh_gate: f(w * sh_inter)?,
            sh_up: f(w * sh_inter)?,
            shared: f(w * n)?,
            sh_logit: f(w)?,
            engram_emb: f(w * emb)?,
            engram_key: f(if emb > 0 { w * wide } else { 0 })?,
            engram_value: f(if emb > 0 { w * n } else { 0 })?,
            engram_gate: f(if emb > 0 { w * g.streams } else { 0 })?,
            engram_gated: f(if emb > 0 { w * wide } else { 0 })?,
            engram_normalized: f(if emb > 0 { w * wide } else { 0 })?,
            engram_conv: f(if emb > 0 { w * wide } else { 0 })?,
        })
    }
}

fn addr<T: llmcuda_backend::Element>(b: &CudaSlice<T>, stream: &Arc<CudaStream>) -> DeviceAddress {
    Cuda::address(b, stream)
}

/// Device time by stage, for a bench: events recorded between a pass's
/// stages and summed by label. A pass run without one records nothing.
pub struct Profile {
    events: Vec<<Cuda as Backend>::Event>,
    labels: Vec<&'static str>,
    used: usize,
}

impl Profile {
    /// Room for `capacity` marks; a 40-layer pass makes about 330.
    pub fn new(ctx: &Arc<CudaContext>, capacity: usize) -> Result<Self, Qwen4Error> {
        let events = (0..capacity)
            .map(|_| Cuda::new_event(ctx, llmcuda_backend::EventKind::Timing).map_err(err))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            events,
            labels: vec![""; capacity],
            used: 0,
        })
    }

    /// Forget the marks so far.
    pub fn clear(&mut self) {
        self.used = 0;
    }

    fn mark(&mut self, stream: &Arc<CudaStream>, label: &'static str) -> Result<(), Qwen4Error> {
        let Some(event) = self.events.get(self.used) else {
            return Err(err("the profile is out of events"));
        };
        Cuda::record_event(event, stream).map_err(err)?;
        self.labels[self.used] = label;
        self.used += 1;
        Ok(())
    }

    /// Milliseconds by label, in first-seen order: each span between two
    /// marks belongs to the later mark's label. Waits for the last mark.
    pub fn totals(&self) -> Result<Vec<(&'static str, f32)>, Qwen4Error> {
        let mut out: Vec<(&'static str, f32)> = Vec::new();
        if self.used < 2 {
            return Ok(out);
        }
        Cuda::synchronize_event(&self.events[self.used - 1]).map_err(err)?;
        for i in 1..self.used {
            let ms = Cuda::elapsed_ms(&self.events[i - 1], &self.events[i]).map_err(err)?;
            let label = self.labels[i];
            match out.iter_mut().find(|(l, _)| *l == label) {
                Some(entry) => entry.1 += ms,
                None => out.push((label, ms)),
            }
        }
        Ok(out)
    }
}

/// Names a pass's intermediate tensors as the reference's tap does
/// (`llmcuda_kernels::qwen4`): the name, the layer (`usize::MAX` outside
/// the layers) and the buffer, whose first positions-times-width values
/// are the tensor.
pub type Waypoint<'a> = &'a mut dyn FnMut(&str, usize, &CudaSlice<f32>);

const NO_LAYER: usize = usize::MAX;

/// A pass over exactly `tokens` positions.
pub struct Qwen4Pass {
    tokens: usize,
    logits: CudaSlice<f32>,
}

impl Qwen4Pass {
    /// A pass of `tokens` positions: grows the model's shared scratch to
    /// cover it.
    pub fn new(
        _ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        tokens: usize,
    ) -> Result<Self, Qwen4Error> {
        if tokens == 0 {
            return Err(err("a pass needs at least one position"));
        }
        let mut slot = model.scratch.borrow_mut();
        let stride = slot.as_ref().map_or(0, |s| s.index_stride);
        if slot.as_ref().is_none_or(|s| s.tokens < tokens) {
            *slot = None;
            *slot = Some(Scratch::new(stream, model, tokens, stride)?);
        }
        Ok(Self {
            tokens,
            logits: Cuda::alloc_zeros::<f32>(stream, model.config.vocab_size as usize)
                .map_err(err)?,
        })
    }

    /// Positions per pass.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Make room to score the indexer blocks of sequences of up to
    /// `max_seq` positions. Grows, never shrinks.
    pub fn reserve(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        max_seq: usize,
    ) -> Result<(), Qwen4Error> {
        let ix = model.indexer;
        let blocks = max_seq / ix.block;
        let mut slot = model.scratch.borrow_mut();
        let s = slot.as_mut().expect("a pass was built");
        if blocks > ix.keep && blocks > s.index_stride {
            s.index_scores = Cuda::alloc_zeros::<f32>(stream, s.tokens * blocks).map_err(err)?;
            s.index_stride = blocks;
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
        let c = &model.config;
        let gd = c.gdn;
        let (d, vh, kh) = (
            gd.head_dim as usize,
            gd.value_heads as usize,
            gd.qk_heads as usize,
        );
        let channels = 2 * kh * d + vh * d;
        let a = c.attention;
        let ix = model.indexer;
        let f = |len: usize| Cuda::alloc_zeros::<f32>(stream, len).map_err(err);
        let (mut gdn, mut kv, mut index) = (Vec::new(), Vec::new(), Vec::new());
        for layer in 0..c.num_layers {
            match c.layer_kind(layer) {
                LayerKind::GatedDeltaNet => {
                    gdn.push((f(vh * d * d)?, f(channels * (gd.conv_kernel as usize - 1))?));
                }
                LayerKind::GatedAttention => {
                    let row = c
                        .kv_cache
                        .k
                        .row_bytes(u64::from(a.kv_heads) * u64::from(a.head_dim));
                    let cache = max_seq * row as usize;
                    kv.push((
                        Cuda::alloc_zeros::<u8>(stream, cache).map_err(err)?,
                        Cuda::alloc_zeros::<u8>(stream, cache).map_err(err)?,
                    ));
                    index.push((f((max_seq / ix.block).max(1) * ix.dim)?, f(ix.dim)?));
                }
            }
        }
        let engram_history = match &model.engram {
            Some(e) => Some(f(e.shape.history() * model.streams.wide())?),
            None => None,
        };
        Ok(Qwen4State {
            gdn,
            kv,
            kv_q8: model.kv_q8(),
            d_position: Cuda::alloc_zeros::<i32>(stream, 2 * MAX_GROUP).map_err(err)?,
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
        self.run_inner(stream, model, state, tokens, None, &mut |_, _, _| {})
    }

    /// Run `tokens` — a whole number of [`Self::tokens`], at most
    /// [`MAX_GROUP`] passes' worth — as consecutive passes, layer by layer:
    /// every pass through a layer before the next layer. The same
    /// arithmetic as that many calls of [`Self::run`] and the same logits,
    /// with the work done once a layer shared across the passes — chiefly
    /// copying a host-memory layer's routed experts to the device, which a
    /// pass alone does once a layer and pass. Only for passes of
    /// [`MMA_MIN_EXPERT_POSITIONS`] or more; [`Self::reserve_group`] first.
    pub fn run_group(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        self.run_inner(stream, model, state, tokens, None, &mut |_, _, _| {})
    }

    /// [`Self::run_group`], marking each stage's end in `profile`.
    pub fn run_group_profiled(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        profile: Option<&mut Profile>,
    ) -> Result<(), Qwen4Error> {
        self.run_inner(stream, model, state, tokens, profile, &mut |_, _, _| {})
    }

    /// Make room for [`Self::run_group`] over up to `passes` passes of the
    /// shared scratch's width: a residual a pass after the first. Grows,
    /// never shrinks.
    pub fn reserve_group(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        passes: usize,
    ) -> Result<(), Qwen4Error> {
        if passes > MAX_GROUP {
            return Err(err(format!("a group of at most {MAX_GROUP} passes")));
        }
        let mut slot = model.scratch.borrow_mut();
        let s = slot.as_mut().expect("a pass was built");
        let len = Cuda::buffer_len(&s.residual);
        while s.group_residual.len() + 1 < passes {
            s.group_residual
                .push(Cuda::alloc_zeros::<f32>(stream, len).map_err(err)?);
        }
        Ok(())
    }

    /// As [`Self::run`], handing each named intermediate to `on` as it is
    /// produced.
    pub fn run_with_waypoints(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        on: Waypoint<'_>,
    ) -> Result<(), Qwen4Error> {
        self.run_inner(stream, model, state, tokens, None, on)
    }

    /// [`Self::run`], marking each stage's end in `profile` when given one.
    pub fn run_profiled(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        profile: Option<&mut Profile>,
    ) -> Result<(), Qwen4Error> {
        self.run_inner(stream, model, state, tokens, profile, &mut |_, _, _| {})
    }

    fn run_inner(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        profile: Option<&mut Profile>,
        on: Waypoint<'_>,
    ) -> Result<(), Qwen4Error> {
        let t = self.tokens;
        let group = tokens.len() / t;
        if group == 0 || !tokens.len().is_multiple_of(t) {
            return Err(err(format!(
                "this pass runs {t} positions at a time, got {}",
                tokens.len()
            )));
        }
        if group > 1 && t < MMA_MIN_EXPERT_POSITIONS {
            return Err(err(format!(
                "a group is of wide passes; this one runs {t} positions"
            )));
        }
        if state.position + tokens.len() > state.max_seq {
            return Err(err(format!(
                "position {} plus {} exceeds the sequence's {} positions",
                state.position,
                tokens.len(),
                state.max_seq
            )));
        }
        let vocab = model.config.vocab_size;
        if let Some(&bad) = tokens.iter().find(|&&id| id >= vocab) {
            return Err(err(format!("token {bad} is outside the vocabulary")));
        }
        let mut slot = model.scratch.borrow_mut();
        let s = slot.as_mut().expect("a pass was built");
        if s.group_residual.len() + 1 < group {
            return Err(err(format!(
                "a group of {group} passes needs reserve_group first"
            )));
        }
        let mut run = Run {
            stream,
            m: model,
            k: &model.kernels,
            s,
            t,
            pos: state.position,
            d_pos: addr(&state.d_position, stream),
            profile,
            on,
        };
        run.mark("start")?;
        run.forward(state, tokens, &mut self.logits)?;

        state.position += tokens.len();
        if let Some(e) = &model.engram {
            let keep = e.config.ngram as usize - 1;
            state.recent.extend_from_slice(tokens);
            let drop = state.recent.len().saturating_sub(keep);
            state.recent.drain(..drop);
        }
        Ok(())
    }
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

/// A product's input: fp32 columns, and the q8_1 copy the vector dots read,
/// made by the first product that needs it.
struct Input {
    x: DeviceAddress,
    ldx: usize,
    cols: usize,
    q8: DeviceAddress,
    quantized: std::cell::Cell<bool>,
}

impl Input {
    fn new(x: DeviceAddress, ldx: usize, cols: usize, q8: DeviceAddress) -> Self {
        Self {
            x,
            ldx,
            cols,
            q8,
            quantized: std::cell::Cell::new(false),
        }
    }
}

/// One pass's launches.
struct Run<'a> {
    stream: &'a Arc<CudaStream>,
    m: &'a Qwen4Model,
    k: &'a Kernels,
    s: &'a mut Scratch,
    t: usize,
    /// The position of the pass at hand, and its `[position, position]`
    /// on the device.
    pos: usize,
    d_pos: DeviceAddress,
    profile: Option<&'a mut Profile>,
    on: Waypoint<'a>,
}

impl Run<'_> {
    /// The end of a stage, when profiling.
    fn mark(&mut self, label: &'static str) -> Result<(), Qwen4Error> {
        match self.profile.as_deref_mut() {
            Some(p) => p.mark(self.stream, label),
            None => Ok(()),
        }
    }

    fn a<T: llmcuda_backend::Element>(&self, b: &CudaSlice<T>) -> DeviceAddress {
        addr(b, self.stream)
    }

    /// `dst[c] = w x[c]` for `ncols` columns of `x` (a column every `ldx`
    /// floats), `dst` a column every `w.rows`; quantizes `x` into `q8`
    /// first if the product reads it so.
    #[allow(clippy::too_many_arguments)]
    fn project(
        &self,
        w: &Mat,
        x: DeviceAddress,
        ldx: usize,
        ncols: usize,
        q8: DeviceAddress,
        dst: DeviceAddress,
    ) -> Result<(), Qwen4Error> {
        let input = Input::new(x, ldx, w.cols, q8);
        self.product(w, &input, ncols, dst)
    }

    /// `dst[c] = w x[c]`, by the product the shape calls for: the wave
    /// matrix multiply over the fp32 activations for a pass of
    /// [`MMA_MIN_COLUMNS`] or more against a matrix of at least
    /// [`MMA_MIN_ROWS`] rows, the float matrix-vector product for a float
    /// weight, and otherwise the integer vector dots over the input's q8_1
    /// copy, made on first need.
    fn product(
        &self,
        w: &Mat,
        input: &Input,
        ncols: usize,
        dst: DeviceAddress,
    ) -> Result<(), Qwen4Error> {
        let m = w.matrix(self.stream);
        let gq = &self.k.gq;
        // SAFETY: every buffer is scratch sized for the widest pass and
        // every column count is this pass's, at most that; `w` is a whole
        // tensor of the file, its shape the loader's.
        unsafe {
            if w.is_float() {
                gq.matmul_float(
                    self.stream,
                    &m,
                    input.x,
                    input.ldx,
                    ncols,
                    dst,
                    w.rows,
                    false,
                )
                .map_err(err)
            } else if ncols >= MMA_MIN_COLUMNS && w.rows >= MMA_MIN_ROWS && gq.has_mma(&m) {
                gq.matmul_mma(
                    self.stream,
                    &m,
                    input.x,
                    input.ldx,
                    ncols,
                    dst,
                    w.rows,
                    false,
                )
                .map_err(err)
            } else {
                if !input.quantized.get() {
                    gq.quantize(self.stream, input.x, input.ldx, input.cols, ncols, input.q8)
                        .map_err(err)?;
                    input.quantized.set(true);
                }
                gq.matmul_q8(self.stream, &m, input.q8, ncols, dst, w.rows, false)
                    .map_err(err)
            }
        }
    }

    /// The passes of `tokens`, `self.t` positions each, from position
    /// `state.position`: one pass runs every layer in turn; a group of
    /// several runs each layer over every pass before the next layer. The
    /// arithmetic of a pass at a layer is the same either way, and so are
    /// the state each layer carries from one pass to the next (recurrence,
    /// caches, indexer keys, n-gram history), which a layer sees in pass
    /// order; what a group saves is the work done once a layer, as copying
    /// a host-memory layer's experts in. The logits are the last pass's.
    fn forward(
        &mut self,
        state: &mut Qwen4State,
        tokens: &[u32],
        logits: &mut CudaSlice<f32>,
    ) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let group = tokens.len() / t;
        let base = state.position;
        self.s.host_positions.clear();
        for g in 0..group {
            let p = (base + g * t) as i32;
            self.s.host_positions.extend_from_slice(&[p, p]);
        }
        Cuda::copy_from_host(
            self.stream,
            &self.s.host_positions,
            &mut state.d_position,
            0,
        )
        .map_err(err)?;
        let d_position = addr(&state.d_position, self.stream);
        // Pass `g`'s residual in place, before its turn and again after.
        let swap = |s: &mut Scratch, g: usize| {
            if g > 0 {
                std::mem::swap(&mut s.residual, &mut s.group_residual[g - 1]);
            }
        };
        // A pass's rows asked for in one go: read in turn, a cold pass's
        // 512 rows fault in one at a time, a quarter of a second on this
        // host (the mapping's pages leave the working set after the load).
        // A step's single row gains nothing from it.
        if tokens.len() > 1 {
            let table = m
                .file
                .tensor_bytes(Role::TokenEmbedding.suffix())
                .ok_or_else(|| err("the token embedding is missing"))?;
            let row_bytes = Qwen4Model::row_bytes(m.embd_ty, m.streams.hidden);
            m.file.prefetch(
                tokens
                    .iter()
                    .map(|&r| &table[r as usize * row_bytes..][..row_bytes]),
            );
        }
        for g in 0..group {
            swap(self.s, g);
            self.embed(&tokens[g * t..(g + 1) * t])?;
            swap(self.s, g);
        }
        self.mark("embed")?;

        // The n-gram window looks back past a pass's start: for a later
        // pass of the group, at the end of the pass before it.
        let keep = m.engram.as_ref().map_or(0, |e| e.config.ngram as usize - 1);
        let (mut gdn_slot, mut attn_slot) = (0usize, 0usize);
        for layer in 0..m.config.num_layers {
            let l = layer as usize;
            for g in 0..group {
                self.pos = base + g * t;
                self.d_pos = d_position.element::<i32>(2 * g);
                if g > 0 && m.engram.as_ref().is_some_and(|e| e.config.layer == layer) {
                    state.recent.clear();
                    state.recent.extend_from_slice(&tokens[g * t - keep..g * t]);
                }
                swap(self.s, g);
                let ran = self.layer(state, &tokens[g * t..(g + 1) * t], l, gdn_slot, attn_slot);
                swap(self.s, g);
                ran?;
            }
            match m.layers[l] {
                Mixer::Gdn(_) => gdn_slot += 1,
                Mixer::Attn(_) => attn_slot += 1,
            }
        }

        // --- the head -----------------------------------------------------
        let last = group - 1;
        swap(self.s, last);
        let head = self.head(logits);
        swap(self.s, last);
        head
    }

    /// One pass's embedding, read from the file's mapping, into `residual`.
    fn embed(&mut self, tokens: &[u32]) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let g = m.streams;
        let n = g.hidden;
        let table = m
            .file
            .tensor_bytes(Role::TokenEmbedding.suffix())
            .ok_or_else(|| err("the token embedding is missing"))?;
        self.s.host_rows.clear();
        Qwen4Model::host_rows(table, m.embd_ty, n, tokens, &mut self.s.host_rows);
        Cuda::copy_from_host(self.stream, &self.s.host_rows, &mut self.s.embedding, 0)
            .map_err(err)?;
        // The residual starts as `streams` copies of the embedding: a combine
        // into zeros at weight `2 * sigmoid(0) = 1`.
        let unit = Streams { rank: 0, ..g };
        Cuda::zero(self.stream, &mut self.s.residual).map_err(err)?;
        self.k
            .q4
            .combine(
                self.stream,
                unit,
                &mut self.s.residual,
                &self.s.embedding,
                &self.s.zero_inject,
                t,
            )
            .map_err(err)
    }

    /// Layer `l` of one pass, on `residual`, at `self.pos`.
    fn layer(
        &mut self,
        state: &mut Qwen4State,
        tokens: &[u32],
        l: usize,
        gdn_slot: usize,
        attn_slot: usize,
    ) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let unit = Streams {
            rank: 0,
            ..m.streams
        };
        if let Some(e) = m.engram.as_ref().filter(|e| e.config.layer as usize == l) {
            self.engram(e, state, tokens)?;
            self.mark("engram")?;
        }
        self.mix(&m.mixers[l][0])?;
        (self.on)("hc_mixed", l, &self.s.mixed);
        self.mark("mixers")?;
        match &m.layers[l] {
            Mixer::Gdn(w) => {
                self.gdn(w, &mut state.gdn[gdn_slot])?;
                (self.on)("linear_attn_out", l, &self.s.block_out);
                self.mark("gdn out")?;
            }
            Mixer::Attn(w) => {
                self.attention(w, state, attn_slot)?;
                (self.on)("attn_output", l, &self.s.block_out);
                self.mark("attn out")?;
            }
        }
        self.k
            .q4
            .combine(
                self.stream,
                unit,
                &mut self.s.residual,
                &self.s.block_out,
                &self.s.inject,
                t,
            )
            .map_err(err)?;
        (self.on)("hc_combine", l, &self.s.residual);
        self.mix(&m.mixers[l][1])?;
        (self.on)("hc_mixed", l, &self.s.mixed);
        self.mark("mixers")?;
        self.ffn(&m.moe[l], l)?;
        (self.on)("ffn_out", l, &self.s.block_out);
        self.k
            .q4
            .combine(
                self.stream,
                unit,
                &mut self.s.residual,
                &self.s.block_out,
                &self.s.inject,
                t,
            )
            .map_err(err)?;
        (self.on)("hc_combine", l, &self.s.residual);
        (self.on)("l_last", l, &self.s.residual);
        Ok(())
    }

    /// The last position's logits from `residual`.
    fn head(&mut self, logits: &mut CudaSlice<f32>) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let n = m.streams.hidden;
        self.mark("mixers")?;
        self.mix(&m.head_mixer)?;
        (self.on)("result_norm", NO_LAYER, &self.s.mixed);
        let last = self.a(&self.s.mixed).element::<f32>((t - 1) * n);
        let q8 = self.a(&self.s.qa);
        self.project(&m.lm_head, last, n, 1, q8, addr(logits, self.stream))?;
        self.mark("head")
    }

    /// One stream mixer: the residual into `mixed`, and for a layer's mixer
    /// the injection weights into `inject`.
    fn mix(&mut self, w: &MixerWeights) -> Result<(), Qwen4Error> {
        let (t, g) = (self.t, self.m.streams);
        let wide = g.wide();
        self.k
            .q4
            .stream_norm(
                self.stream,
                g,
                &self.s.residual,
                &w.norm,
                &mut self.s.normalized,
                t,
                self.m.eps,
            )
            .map_err(err)?;
        let input = Input::new(self.a(&self.s.normalized), wide, wide, self.a(&self.s.qa));
        self.product(&w.down, &input, t, self.a(&self.s.bottleneck))?;
        self.k
            .q4
            .mix_bottleneck(self.stream, g, &mut self.s.bottleneck, t, g.rank)
            .map_err(err)?;
        if let Some(inject) = &w.inject {
            // The same input as `down`, and its q8_1 copy if that made one.
            self.product(inject, &input, t, self.a(&self.s.inject))?;
            let linear = Streams { rank: 0, ..g };
            self.k
                .q4
                .mix_bottleneck(self.stream, linear, &mut self.s.inject, t, g.streams)
                .map_err(err)?;
        }
        let (bottleneck, qb) = (self.a(&self.s.bottleneck), self.a(&self.s.qb));
        self.project(&w.up, bottleneck, g.rank, t, qb, self.a(&self.s.gate))?;
        self.k
            .q4
            .mix_gate(
                self.stream,
                g,
                &self.s.normalized,
                &self.s.gate,
                &mut self.s.mixed,
                t,
            )
            .map_err(err)?;
        Ok(())
    }

    /// A Gated DeltaNet layer from `mixed` into `block_out`.
    fn gdn(
        &mut self,
        w: &GdnWeights,
        state: &mut (CudaSlice<f32>, CudaSlice<f32>),
    ) -> Result<(), Qwen4Error> {
        let (t, c) = (self.t, &self.m.config);
        let n = self.m.streams.hidden;
        let gd = c.gdn;
        let (d, vh, kh) = (
            gd.head_dim as usize,
            gd.value_heads as usize,
            gd.qk_heads as usize,
        );
        let (key_dim, value_dim) = (kh * d, vh * d);
        let channels = 2 * key_dim + value_dim;
        let stride = channels + value_dim;
        if w.qkv_gate.rows != stride || w.beta_alpha.rows != 2 * vh {
            return Err(err("a Gated DeltaNet projection's rows"));
        }
        // One input, and at most one q8_1 copy of it, for both projections.
        let input = Input::new(self.a(&self.s.mixed), n, n, self.a(&self.s.qa));
        self.product(&w.qkv_gate, &input, t, self.a(&self.s.qkvz))?;
        self.product(&w.beta_alpha, &input, t, self.a(&self.s.ba))?;
        // SAFETY: as `project`.
        unsafe {
            self.k
                .gq
                .gdn_conv(
                    self.stream,
                    self.a(&self.s.qkvz),
                    stride,
                    (key_dim, value_dim),
                    self.a(&w.conv),
                    self.a(&state.1),
                    (self.a(&self.s.gq), self.a(&self.s.gk), self.a(&self.s.gv)),
                    t,
                    gd.conv_kernel as usize,
                )
                .map_err(err)?;
            self.k
                .gq
                .gdn_gates(
                    self.stream,
                    self.a(&self.s.ba),
                    self.a(&w.dt),
                    self.a(&w.a),
                    self.a(&self.s.beta),
                    self.a(&self.s.decay),
                    t,
                    vh,
                )
                .map_err(err)?;
        }
        self.mark("gdn proj")?;
        if t == 1 {
            self.k
                .gdn
                .step(
                    self.stream,
                    &mut self.s.gdn_scratch,
                    &mut state.0,
                    &self.s.gq,
                    &self.s.gk,
                    &self.s.gv,
                    &self.s.decay,
                    &self.s.beta,
                    &mut self.s.core,
                )
                .map_err(err)?;
        } else {
            self.k
                .chunked
                .scan(
                    self.stream,
                    &mut self.s.chunked_scratch,
                    &mut state.0,
                    &self.s.gq,
                    &self.s.gk,
                    &self.s.gv,
                    &self.s.decay,
                    &self.s.beta,
                    &mut self.s.core,
                    t,
                )
                .map_err(err)?;
        }
        self.mark("gdn recur")?;
        // SAFETY: as `project`.
        unsafe {
            self.k
                .gq
                .gdn_norm_gate(
                    self.stream,
                    self.a(&self.s.core),
                    self.a(&self.s.qkvz),
                    stride,
                    channels,
                    self.a(&w.norm),
                    self.a(&self.s.gated),
                    t,
                    (vh, d),
                    self.m.eps,
                )
                .map_err(err)?;
        }
        let (gated, qa) = (self.a(&self.s.gated), self.a(&self.s.qa));
        self.project(&w.out, gated, value_dim, t, qa, self.a(&self.s.block_out))
    }

    /// A gated attention layer from `mixed` into `block_out`, with its
    /// indexer.
    fn attention(
        &mut self,
        w: &AttnWeights,
        state: &mut Qwen4State,
        slot: usize,
    ) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let (ix, n) = (m.indexer, m.streams.hidden);
        let a = m.config.attention;
        let (qh, kvh, d) = (a.q_heads as usize, a.kv_heads as usize, a.head_dim as usize);
        let pos = self.pos;
        let qa = self.a(&self.s.qa);
        // Every projection here reads `mixed`: one q8_1 copy at most.
        let input = Input::new(self.a(&self.s.mixed), n, n, qa);

        // --- the indexer ----------------------------------------------------
        self.product(&w.index_k, &input, t, self.a(&self.s.index_keys))?;
        let (pooled, partial) = &state.index[slot];
        if (pos + t) / ix.block * ix.dim > pooled.len() {
            return Err(err(
                "the indexer's block keys were sized for a shorter sequence",
            ));
        }
        // SAFETY: the raw keys are this pass's `t` rows, the carry and the
        // norm a head wide, `pooled` checked above against the pass's last
        // complete block.
        unsafe {
            self.k
                .gq
                .index_pool(
                    self.stream,
                    &ix,
                    self.a(&self.s.index_keys),
                    addr(partial, self.stream),
                    addr(pooled, self.stream),
                    self.a(&w.index_k_norm),
                    self.d_pos,
                    t,
                )
                .map_err(err)?;
        }
        let sparse = !ix.is_dense(pos + t - 1);
        if sparse {
            let visible = ix.visible(pos + t - 1);
            if visible > self.s.index_stride {
                return Err(err(format!(
                    "indexer scratch was reserved for {} blocks, the pass sees {visible}",
                    self.s.index_stride
                )));
            }
            self.product(&w.index_q, &input, t, self.a(&self.s.index_queries))?;
            // SAFETY: the queries are this pass's `t` rows of every head,
            // the norm a head wide.
            unsafe {
                self.k
                    .gq
                    .index_query(
                        self.stream,
                        &ix,
                        self.a(&self.s.index_queries),
                        self.a(&w.index_q_norm),
                        self.d_pos,
                        t,
                    )
                    .map_err(err)?;
            }
            // SAFETY: the scores are `t` rows of `index_stride`, checked
            // above against the blocks the pass's last query sees; the
            // selection `t` rows of `keep`, sized with the scratch.
            unsafe {
                self.k
                    .gq
                    .index_select(
                        self.stream,
                        &ix,
                        self.a(&self.s.index_queries),
                        addr(pooled, self.stream),
                        self.a(&self.s.index_scores),
                        self.a(&self.s.index_blocks),
                        self.d_pos,
                        pos,
                        t,
                        self.s.index_stride,
                    )
                    .map_err(err)?;
            }
        }

        self.mark("indexer")?;

        // --- attention ------------------------------------------------------
        self.product(&w.q, &input, t, self.a(&self.s.qfull))?;
        self.product(&w.k, &input, t, self.a(&self.s.kraw))?;
        self.product(&w.v, &input, t, self.a(&self.s.vraw))?;
        // SAFETY: as `project`.
        unsafe {
            let (kc, vc) = &state.kv[slot];
            self.k
                .gq
                .qk_prep(
                    self.stream,
                    self.a(&self.s.qfull),
                    self.a(&self.s.kraw),
                    self.a(&self.s.vraw),
                    self.a(&w.q_norm),
                    self.a(&w.k_norm),
                    self.a(&self.s.q),
                    addr(kc, self.stream),
                    addr(vc, self.stream),
                    t,
                    (qh, kvh, d),
                    a.rope_dim as usize,
                    m.rope_theta,
                    m.eps,
                    pos,
                    pos,
                    state.kv_q8,
                )
                .map_err(err)?;
            let rows = if sparse { ix.max_rows_read() } else { pos + t };
            self.mark("attn proj")?;
            let splits = GqKernels::attention_splits(t, rows);
            self.k
                .gq
                .attention(
                    self.stream,
                    self.a(&self.s.q),
                    self.a(&self.s.qfull),
                    addr(kc, self.stream),
                    addr(vc, self.stream),
                    sparse.then(|| (self.a(&self.s.index_blocks), ix.keep, ix.block)),
                    self.a(&self.s.part_o),
                    self.a(&self.s.part_ml),
                    self.a(&self.s.attn),
                    t,
                    (qh, kvh, d),
                    pos,
                    splits,
                    state.kv_q8,
                )
                .map_err(err)?;
        }
        self.mark("attn core")?;
        let attn = self.a(&self.s.attn);
        self.project(&w.out, attn, qh * d, t, qa, self.a(&self.s.block_out))
    }

    /// The routed experts and the gated shared one, `mixed` into
    /// `block_out`.
    fn ffn(&mut self, w: &MoeWeights, layer: usize) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let n = m.streams.hidden;
        let moe = m.config.moe().expect("checked at load");
        let (e, k) = (moe.num_experts as usize, moe.experts_per_token as usize);
        let pairs = t * k;
        let inter = w.gate.rows;
        let sh_inter = w.shared_gate.rows;
        let s = self.stream;
        let kernels: &Kernels = self.k;
        let gq = &kernels.gq;
        // The routed experts on the wave matrix multiply for a wide pass,
        // over chunks of its width; on the vector dots otherwise.
        let mma = t >= MMA_MIN_EXPERT_POSITIONS
            && gq.has_mma_experts(&w.up.matrix(s))
            && gq.has_mma_experts(&w.down.matrix(s));
        let width = if mma {
            MMA_CHUNK
        } else {
            GqKernels::moe_width(t)
        };
        let max_chunks = GqKernels::max_chunks(pairs, e, width);
        let input = Input::new(self.a(&self.s.mixed), n, n, self.a(&self.s.qa));

        // The shared expert's gate and up, the router and the shared
        // expert's gate logit.
        self.product(&w.shared_gate, &input, t, self.a(&self.s.sh_gate))?;
        self.product(&w.shared_up, &input, t, self.a(&self.s.sh_up))?;
        self.product(&w.router, &input, t, self.a(&self.s.logits))?;
        self.product(&w.shared_gate_inp, &input, t, self.a(&self.s.sh_logit))?;
        let sh_act = self.a(&self.s.sh_gate);
        let (sorted, chunks, nchunks) = (
            self.a(&self.s.sorted),
            self.a(&self.s.chunks),
            self.a(&self.s.nchunks),
        );
        // SAFETY: as `project`; the sort's buffers are sized for the widest
        // pass's pairs and their chunks at any width.
        unsafe {
            gq.swiglu(s, sh_act, self.a(&self.s.sh_up), sh_act, t * sh_inter)
                .map_err(err)?;
            gq.route(
                s,
                self.a(&self.s.logits),
                t,
                e,
                k,
                self.a(&self.s.ids),
                self.a(&self.s.weights),
            )
            .map_err(err)?;
            gq.sort(
                s,
                self.a(&self.s.ids),
                pairs,
                e,
                width,
                sorted,
                chunks,
                nchunks,
            )
            .map_err(err)?;
        }
        self.mark("moe dense")?;
        let (gate, up, down) = match &self.m.staging {
            Some(staging) if w.host && t >= STAGE_MIN_POSITIONS => {
                let mut staging = staging.borrow_mut();
                // Already there when the group's previous pass ran this
                // layer: copied once a layer a group, not once a pass.
                let copy = self.m.staged.get() != Some(layer);
                self.m.staged.set(Some(layer));
                let mut at = 0;
                let mut stage = |m: &Mat| -> Result<Matrix, Qwen4Error> {
                    let len = Cuda::buffer_len(&m.bytes);
                    if copy {
                        Cuda::copy(s, &m.bytes, 0, &mut staging, at, len).map_err(err)?;
                    }
                    let matrix = Matrix {
                        at: Cuda::address(&*staging, s).element::<u8>(at),
                        ..m.matrix(s)
                    };
                    at += len.next_multiple_of(STAGE_ALIGN);
                    Ok(matrix)
                };
                (stage(&w.gate)?, stage(&w.up)?, stage(&w.down)?)
            }
            _ => (w.gate.matrix(s), w.up.matrix(s), w.down.matrix(s)),
        };
        // SAFETY: as above.
        unsafe {
            if mma {
                gq.experts_mma(
                    s,
                    Some(&gate),
                    &up,
                    input.x,
                    n,
                    k,
                    sorted,
                    chunks,
                    nchunks,
                    max_chunks,
                    self.a(&self.s.act),
                )
                .map_err(err)?;
            } else {
                if !input.quantized.get() {
                    gq.quantize(s, input.x, n, n, t, input.q8).map_err(err)?;
                    input.quantized.set(true);
                }
                gq.experts(
                    s,
                    Some(&gate),
                    &up,
                    input.q8,
                    k,
                    width,
                    sorted,
                    chunks,
                    nchunks,
                    max_chunks,
                    self.a(&self.s.act),
                )
                .map_err(err)?;
            }
        }
        self.mark("moe experts")?;
        // The shared expert's down projection, then the routed ones'.
        let qb = self.a(&self.s.qb);
        self.project(
            &w.shared_down,
            sh_act,
            sh_inter,
            t,
            qb,
            self.a(&self.s.shared),
        )?;
        self.mark("moe dense")?;
        let act = self.a(&self.s.act);
        // SAFETY: as above.
        unsafe {
            if mma {
                gq.experts_mma(
                    s,
                    None,
                    &down,
                    act,
                    inter,
                    1,
                    sorted,
                    chunks,
                    nchunks,
                    max_chunks,
                    self.a(&self.s.expert_out),
                )
                .map_err(err)?;
            } else {
                gq.quantize(s, act, inter, inter, pairs, qb).map_err(err)?;
                gq.experts(
                    s,
                    None,
                    &down,
                    qb,
                    1,
                    width,
                    sorted,
                    chunks,
                    nchunks,
                    max_chunks,
                    self.a(&self.s.expert_out),
                )
                .map_err(err)?;
            }
            gq.combine(
                s,
                self.a(&self.s.expert_out),
                self.a(&self.s.weights),
                Some(self.a(&self.s.shared)),
                Some(self.a(&self.s.sh_logit)),
                self.a(&self.s.block_out),
                t,
                n,
                k,
            )
            .map_err(err)?;
        }
        self.mark("moe experts")
    }

    /// The n-gram embedding, added to the residual in place.
    fn engram(
        &mut self,
        e: &EngramWeights,
        state: &mut Qwen4State,
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let g = m.streams;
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
                    state
                        .recent
                        .len()
                        .checked_sub(s - i)
                        .map(|at| state.recent[at])
                };
            }
            e.config.rows(&window, out);
        }
        let table: &[u8] = match &e.table {
            EngramTable::Host(bytes) => bytes,
            EngramTable::Mapped => {
                let table = e
                    .table_file
                    .tensor_bytes(&e.table_name)
                    .ok_or_else(|| err("the n-gram table is missing"))?;
                // Every row this pass reads, asked of the disk at once: read
                // through the mapping one by one, a cold row costs a disk
                // round trip each, in series.
                let row_bytes = Qwen4Model::row_bytes(e.table_ty, e.shape.row_dim);
                e.table_file.prefetch(
                    rows.iter()
                        .map(|&r| &table[r as usize * row_bytes..][..row_bytes]),
                );
                table
            }
        };
        self.s.host_rows.clear();
        Qwen4Model::host_rows(
            table,
            e.table_ty,
            e.shape.row_dim,
            &rows,
            &mut self.s.host_rows,
        );
        Cuda::copy_from_host(self.stream, &self.s.host_rows, &mut self.s.engram_emb, 0)
            .map_err(err)?;
        (self.on)("ple_embd", NO_LAYER, &self.s.engram_emb);

        let emb = e.shape.embedding();
        let (embv, qa) = (self.a(&self.s.engram_emb), self.a(&self.s.qa));
        self.project(&e.key, embv, emb, t, qa, self.a(&self.s.engram_key))?;
        let qb = self.a(&self.s.qb);
        self.project(&e.value, embv, emb, t, qb, self.a(&self.s.engram_value))?;
        self.k
            .q4
            .engram_gate(
                self.stream,
                g,
                &self.s.engram_key,
                &self.s.engram_value,
                &self.s.residual,
                &e.norm_key,
                &e.norm_query,
                &e.norm_conv,
                &mut self.s.engram_gate,
                &mut self.s.engram_gated,
                &mut self.s.engram_normalized,
                t,
                m.eps,
            )
            .map_err(err)?;
        let history = state
            .engram_history
            .as_mut()
            .expect("a state for a model with an n-gram embedding");
        self.k
            .q4
            .engram_conv(
                self.stream,
                g,
                e.shape,
                &self.s.engram_normalized,
                history,
                &e.conv,
                &self.s.engram_gated,
                &mut self.s.residual,
                &mut self.s.engram_conv,
                t,
            )
            .map_err(err)?;
        let layer = e.config.layer as usize;
        (self.on)("ple_gate", layer, &self.s.engram_gate);
        (self.on)("ple_gated_value", layer, &self.s.engram_gated);
        (self.on)("ple_conv_out", layer, &self.s.engram_conv);
        self.k
            .q4
            .engram_advance(
                self.stream,
                g,
                e.shape,
                history,
                &self.s.engram_normalized,
                t,
            )
            .map_err(err)?;
        Ok(())
    }
}
