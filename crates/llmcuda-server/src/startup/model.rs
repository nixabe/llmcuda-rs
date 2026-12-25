//! The model at a path, before it is loaded.

use llmcuda_engine::models::{ModelSpec, ServingOptions};
use llmcuda_engine::{Speculation, models};
use llmcuda_model::{
    DeviceBackend, EngramMapping, EngramStore, Features, KvCacheType, KvCacheTypes, ModelConfig,
};
use llmcuda_server::cli::{Args, EngramHome};

/// The model at a path: its settings, and what they are served with.
pub(crate) struct Model {
    pub(crate) spec: &'static dyn ModelSpec,
    pub(crate) features: Features,
    pub(crate) config: ModelConfig,
    /// The file's own name, for `/v1/models`. `ModelConfig::name` is the
    /// name of the *architecture's* transcribed configuration, which is the
    /// right thing for a shape check and the wrong thing to serve: a second
    /// checkpoint of the same architecture would advertise itself as the
    /// first. See the `qwen35moe` note in docs/MODEL.md.
    pub(crate) name: Option<String>,
    pub(crate) has_mtp: bool,
    pub(crate) weight_bytes: u64,
}

/// Read the model at `path`, whatever it declares itself to be, to serve on
/// `backend`.
///
/// Opening the GGUF here costs an mmap and a header parse; the alternative —
/// defaulting to one architecture and letting the weight schema object —
/// produces a hundred shape mismatches for what is one fact.
pub(crate) fn read_model(path: &std::path::Path, backend: DeviceBackend) -> Result<Model, String> {
    if !path.is_file() {
        return Err(format!("{} is not a file", path.display()));
    }
    let named = |e: String| format!("{}: {e}", path.display());
    let file = llmcuda_gguf::GgufFile::open(path).map_err(|e| named(e.to_string()))?;
    let config = ModelConfig::from_gguf(&file).map_err(|e| named(e.to_string()))?;
    let spec = models::find(config.architecture).map_err(named)?;
    let features = config
        .features(backend)
        .ok_or_else(|| named(format!("{} does not run on {backend}", config.architecture)))?;
    Ok(Model {
        spec,
        features,
        name: file.get_str("general.name").map(str::to_owned),
        has_mtp: spec.has_mtp(backend, &file, &config),
        weight_bytes: spec
            .weight_bytes(backend, path, &file, &config)
            .map_err(named)?,
        config,
    })
}

/// What `args` ask of the model itself.
pub(crate) fn serving_options(
    args: &Args,
    backend: DeviceBackend,
    speculation: Speculation,
) -> ServingOptions {
    ServingOptions {
        backend,
        split: args.split_mode,
        model: args.model.clone(),
        slots: args.slots_per_worker,
        total_context: args.total_context,
        prefill_chunk: args.prefill_chunk,
        kv_cache: KvCacheTypes {
            k: args.cache_type_k,
            v: args.cache_type_v,
        },
        ring_q8: args.cache_type_swa == KvCacheType::Q8_0,
        host_embeddings: args.host_embeddings,
        mmproj: args.mmproj.clone(),
        image_max_tokens: args.image_max_tokens,
        vision_on_demand: args.mmproj_on_demand,
        ngram_table: match args.engram {
            EngramHome::Device => EngramStore::Device,
            EngramHome::Host => EngramStore::Host,
            EngramHome::Mmap | EngramHome::MappedPreload => EngramStore::Mapped(EngramMapping {
                preload: args.engram_preload || args.engram == EngramHome::MappedPreload,
                lock: args.engram_lock,
            }),
        },
        ngram_table_file: args.engram_table.clone(),
        host_expert_layers: args.host_expert_layers,
        host_expert_cache: args.host_expert_cache,
        speculation,
        drafter: args.spec_dflash.clone(),
        batched_drafts: args.spec_dflash_batched,
        draft_context: args.ctx_size_draft,
    }
}
