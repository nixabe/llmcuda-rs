//! Reading a model's weights from its file and compiling its kernels.

use std::cell::RefCell;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::gdn::GdnKernels;
use llmcuda_cuda::kernels::gdn_chunked::GdnChunkedKernels;
use llmcuda_cuda::kernels::gq::{Format, GqKernels};
use llmcuda_cuda::kernels::qwen4::{EngramShape, Indexer, Qwen4Kernels, Streams};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::quant;
use llmcuda_model::ModelConfig;
use llmcuda_model::weights::{Directory, Role, WeightSchema};
use llmcuda_model::{EngramConfig, LayerKind};

use super::{
    AttnWeights, EngramPlacement, EngramTable, EngramWeights, GdnWeights, Kernels, Mat, Mixer,
    MixerWeights, MoeWeights, Qwen4Error, Qwen4Model, err,
};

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

/// Bytes of the n-gram table read, copied to host memory and released from
/// the file's mapping at a time: what the load holds of the table twice.
const TABLE_COPY_PIECE: usize = 256 << 20;

/// The n-gram embedding's weights: its table from `file`, or from
/// `alternate` when one is given, held where `placement` says.
fn load_engram(
    loader: &Loader<'_>,
    file: &Arc<GgufFile>,
    alternate: Option<&Arc<GgufFile>>,
    placement: EngramPlacement,
    e: EngramConfig,
    streams: Streams,
    dense: &mut Vec<GgmlType>,
) -> Result<EngramWeights, Qwen4Error> {
    let stream = loader.stream;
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
    let row_bytes = shape.row_dim / table_ty.block_size() as usize * table_ty.type_size() as usize;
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
            // set once copied, a piece at a time: the table is
            // 10.7 GiB, and asked for whole its pages were all
            // resident beside the copy, twice the table at the
            // load's peak.
            let mut copy = Vec::with_capacity(table_bytes.len());
            for piece in table_bytes.chunks(TABLE_COPY_PIECE) {
                table_file.prefetch([piece]);
                copy.extend_from_slice(piece);
                table_file.release_range(piece);
            }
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
    note(dense, &w.key);
    note(dense, &w.value);
    Ok(w)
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

    /// [`Self::load_with_table`] for a server: with `mtp`, the MTP block is
    /// loaded too, to draft with ([`Qwen4Pass::draft`](super::Qwen4Pass::draft)).
    pub fn load_serving(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &Arc<GgufFile>,
        placement: EngramPlacement,
        table: Option<&Arc<GgufFile>>,
        host_expert_layers: usize,
        mtp: bool,
    ) -> Result<Self, Qwen4Error> {
        let mut config = ModelConfig::from_gguf(file).map_err(err)?;
        if let Some(q4) = config.get_mut::<llmcuda_model::Qwen4Config>() {
            q4.mtp_block = mtp;
        }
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

    /// Slots a host layer's expert cache may have: none, or a multiple of
    /// 32 up to the kernel's block that holds a step's experts.
    pub fn expert_cache_takes(&self, slots: usize) -> bool {
        let moe = self.config.moe().expect("checked at load");
        slots == 0
            || (slots.is_multiple_of(32)
                && slots <= GqKernels::CACHE_MAX_SLOTS.min(moe.num_experts as usize)
                && slots >= moe.experts_per_token as usize)
    }

    /// Give every layer whose routed experts are in host memory a cache of
    /// `slots` of them on the device (`ExpertCache`), or with 0 none: a
    /// decode step then reads across the bus only the experts the layer
    /// has not selected lately. What the model computes is the same, bit
    /// for bit. Returns the device bytes the caches take.
    pub fn cache_host_experts(
        &mut self,
        stream: &Arc<CudaStream>,
        slots: usize,
    ) -> Result<usize, Qwen4Error> {
        if !self.expert_cache_takes(slots) {
            return Err(err(format!(
                "an expert cache of {slots} slots: 0, or a multiple of 32 up to {}",
                GqKernels::CACHE_MAX_SLOTS
            )));
        }
        let experts = self.config.moe().expect("checked at load").num_experts as usize;
        let mut bytes = 0;
        for w in &mut self.moe {
            w.cache = None;
            if w.host && slots > 0 {
                let cache = super::ExpertCache::new(stream, w, experts, slots)?;
                bytes += cache.bytes();
                w.cache = Some(cache);
            }
        }
        Ok(bytes)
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
            .get::<llmcuda_model::Qwen4Config>()
            .copied()
            .ok_or_else(|| err(format!("`{}` is not qwen4exp", config.architecture)))?;
        let moe_config = config
            .moe()
            .ok_or_else(|| err("qwen4exp without a routed feed-forward is not supported"))?;
        // The MTP block is loaded only when it is to draft: 0.46 GiB.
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
            up: loader.mat(Role::HcHeadUp, None)?,
        };
        note(&mut dense, &head_mixer.down);
        note(&mut dense, &head_mixer.up);

        // --- the layers ---------------------------------------------------
        let (mut mixers, mut layers, mut moe) = (Vec::new(), Vec::new(), Vec::new());
        // The MTP block's own layer follows the trunk's: an attention layer.
        for layer in 0..config.num_layers + u32::from(with_mtp) {
            let l = Some(layer);
            let mixer = |norm, down_inject, up| -> Result<MixerWeights, Qwen4Error> {
                // One matrix, one product: the bottleneck rows and the
                // injection rows read the same input.
                let down = loader.mat(down_inject, l)?;
                if down.rows != streams.bottleneck_row() {
                    return Err(err(format!(
                        "blk.{layer} {down_inject} has {} rows, not the mixer's {}",
                        down.rows,
                        streams.bottleneck_row()
                    )));
                }
                Ok(MixerWeights {
                    norm: loader.floats(norm, l)?,
                    down,
                    up: loader.mat(up, l)?,
                })
            };
            let pair = [
                mixer(Role::HcAttnNorm, Role::HcAttnDownInject, Role::HcAttnUp)?,
                mixer(Role::HcFfnNorm, Role::HcFfnDownInject, Role::HcFfnUp)?,
            ];
            for m in &pair {
                note(&mut dense, &m.down);
                note(&mut dense, &m.up);
            }
            mixers.push(pair);
            let kind = if layer < config.num_layers {
                config.layer_kind(layer)
            } else {
                LayerKind::GatedAttention
            };
            let block = match kind {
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
                cache: None,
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

        let mtp = if with_mtp {
            let l = Some(config.num_layers);
            let w = super::mtp::MtpWeights {
                eh_proj: loader.mat(Role::MtpEhProj, l)?,
                enorm: loader.floats(Role::MtpENorm, l)?,
                hnorm: loader.floats(Role::MtpHNorm, l)?,
                head: MixerWeights {
                    norm: loader.floats(Role::MtpHcHeadNorm, l)?,
                    down: loader.mat(Role::MtpHcHeadDown, l)?,
                    up: loader.mat(Role::MtpHcHeadUp, l)?,
                },
            };
            if w.eh_proj.rows != hidden || w.eh_proj.cols != 2 * hidden {
                return Err(err("the MTP block's input projection's shape"));
            }
            for m in [&w.eh_proj, &w.head.down, &w.head.up] {
                note(&mut dense, m);
            }
            Some(w)
        } else {
            None
        };

        // --- the n-gram embedding -----------------------------------------
        let engram = match q4.engram {
            None => None,
            Some(e) => Some(load_engram(
                &loader, file, alternate, placement, e, streams, &mut dense,
            )?),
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
            mtp,
            taps: None,
            engram,
            kernels,
            scratch: RefCell::new(None),
        })
    }
}
