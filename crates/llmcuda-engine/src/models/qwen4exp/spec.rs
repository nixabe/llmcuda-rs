//! What the server asks of it before it is loaded.

use std::path::Path;

use llmcuda_gguf::{GgufFile, may_lock};
use llmcuda_model::{DeviceBackend, EngramStore, KvCacheType, ModelConfig, Qwen4Config, qwen4};

use crate::models::images::ImageInput;
use crate::models::spec::{dflash2, gib, open, plan_tower};
use crate::models::{ModelSpec, ServingOptions, SnapshotLayout, VramPlan};
use crate::serving::worker::Speculation;

/// The n-gram table's tensor.
const NGRAM_TABLE: &str = "per_layer_token_embd.weight";

pub(crate) struct Qwen4Exp;

impl ModelSpec for Qwen4Exp {
    fn architecture(&self) -> &'static str {
        qwen4::ARCHITECTURE
    }

    fn image_input(
        &self,
        _backend: DeviceBackend,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<Box<dyn ImageInput>, String> {
        crate::models::qwen35moe::input::image_input(file, config)
    }

    /// The CUDA forward's are its loader's to say. The HIP forward uploads
    /// the file's tensors as the file stores them. The MTP block is left out
    /// here and counted when it is loaded to draft with. The token embedding
    /// stays in the file mapping; the n-gram table's share is taken off with
    /// the rest of where it is held.
    fn weight_bytes(
        &self,
        backend: DeviceBackend,
        _path: &Path,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<u64, String> {
        #[cfg(feature = "cuda")]
        if backend == DeviceBackend::Cuda {
            return crate::models::qwen35moe::spec::resident_bytes(
                file,
                config,
                crate::DeviceWeights::required_bytes,
            );
        }
        let _ = backend;
        let mtp = format!("blk.{}.", config.num_layers);
        Ok(file
            .tensors()
            .iter()
            .filter(|t| !t.name.starts_with(&mtp) && t.name != "token_embd.weight")
            .map(|t| t.n_bytes)
            .sum())
    }

    fn has_mtp(&self, backend: DeviceBackend, file: &GgufFile, config: &ModelConfig) -> bool {
        match backend {
            DeviceBackend::Cuda => config.mtp_available(file),
            DeviceBackend::Hip => file
                .tensor_bytes(&format!("blk.{}.nextn.eh_proj.weight", config.num_layers))
                .is_some(),
        }
    }

    fn configure(
        &self,
        config: &mut ModelConfig,
        options: &ServingOptions,
        notes: &mut Vec<String>,
    ) -> Result<(), String> {
        let q4: &mut Qwen4Config = config.get_mut().expect("a qwen4exp configuration");
        q4.vision_on_demand = options.vision_on_demand;
        q4.engram_store = options.ngram_table;
        q4.mtp_loaded = options.speculation == Speculation::Mtp;
        if let Some(path) = &options.ngram_table_file {
            let want = q4.engram.map(|e| [u64::from(e.row_dim), e.table_rows]);
            let format = check_table(path, want).map_err(|why| format!("--engram-table: {why}"))?;
            notes.push(format!(
                "engram table     {} ({format}, in place of the model's)",
                path.display()
            ));
        }
        Ok(())
    }

    fn plan_vram(
        &self,
        config: &ModelConfig,
        options: &ServingOptions,
        plan: &mut VramPlan,
    ) -> Result<(), String> {
        let q4: &Qwen4Config = config.get().expect("a qwen4exp configuration");
        plan_table(q4.engram_store, options, plan)?;
        plan_experts(config, options, plan);
        // The sparse-attention indexer: a key a block and attention layer
        // for every position served, and what the passes score the blocks of
        // the deepest slot in.
        let blocks = u64::from(options.total_context / q4.sparse_block.max(1));
        let keys =
            blocks * u64::from(config.num_attention_layers()) * u64::from(q4.indexer_head_dim) * 4;
        let scores = scores(config, q4, options);
        plan.budget.compute_buffer_bytes += keys + scores;
        plan.notes.push(format!(
            "indexer          {:.2} GiB of block keys and score scratch",
            gib(keys + scores)
        ));
        if options.speculation == Speculation::Mtp {
            plan_mtp(config, q4, options, keys, plan);
        }
        if let Some(path) = options.trained_drafter() {
            plan_drafter(path, config, options, plan)?;
        }
        // Its vision tower shares the one card. Its activations, which
        // `--image-max-tokens` sizes, are not counted.
        plan_tower(options, plan);
        Ok(())
    }

    /// An attention layer's half has the indexer's block keys behind its
    /// keys; everything a sequence overwrites as it advances is one buffer,
    /// in the order `Qwen4State::each_carried` names it.
    fn snapshot_layout(&self, config: &ModelConfig, interval: usize) -> SnapshotLayout {
        let q4: &Qwen4Config = config.get().expect("a qwen4exp configuration");
        let kv = config.attention.kv_row();
        let words = |t: KvCacheType| t.row_bytes(kv) as usize / size_of::<u16>();
        let key = q4.indexer_head_dim as usize * size_of::<f32>() / size_of::<u16>();
        SnapshotLayout {
            attention_layers: config.num_attention_layers() as usize + usize::from(q4.mtp_loaded),
            positions: interval,
            k_row: words(config.kv_cache.k) + key.div_ceil(q4.sparse_block as usize),
            v_row: words(config.kv_cache.v),
            gdn_layers: 1,
            conv_elements: 0,
            recurrent_elements: carried_floats(config, q4),
        }
    }
}

/// Floats a sequence carries from a position to the next besides its caches:
/// `Qwen4Model::checkpoint_floats`, before there is a model.
fn carried_floats(config: &ModelConfig, q4: &Qwen4Config) -> usize {
    let gdn = config.gdn;
    let head = gdn.head_dim as usize;
    let channels = (2 * gdn.qk_heads + gdn.value_heads) as usize * head;
    let recurrent = gdn.value_heads as usize * head * head;
    let attention = config.num_attention_layers() as usize;
    let recurrent_layers = config.num_layers as usize - attention;
    let wide = (config.hidden_size * q4.streams) as usize;
    let history = q4.engram.map_or(0, |e| e.conv_history() as usize * wide);
    let mtp = if q4.mtp_loaded {
        q4.indexer_head_dim as usize + wide
    } else {
        0
    };
    recurrent_layers * (recurrent + channels * (gdn.conv_kernel as usize - 1))
        + attention * q4.indexer_head_dim as usize
        + history
        + mtp
}

/// The format of the n-gram table in `path`, if it can replace one of the
/// `want` dimensions.
fn check_table(path: &Path, want: Option<[u64; 2]>) -> Result<&'static str, String> {
    let file = open(path)?;
    let want = want.ok_or("the model has no n-gram table to replace")?;
    let table = file
        .tensor(NGRAM_TABLE)
        .or(match file.tensors() {
            [only] => Some(only),
            _ => None,
        })
        .ok_or_else(|| format!("{} holds no n-gram table", path.display()))?;
    if table.dims[..] != want[..] {
        return Err(format!(
            "{}'s table is {:?}, the model's {want:?}",
            path.display(),
            table.dims
        ));
    }
    Ok(table.ggml_type.name())
}

/// The n-gram table, taken off the card where it is held elsewhere.
fn plan_table(
    store: EngramStore,
    options: &ServingOptions,
    plan: &mut VramPlan,
) -> Result<(), String> {
    // The HIP forward holds a `device` table in host memory: its card has no
    // room for it.
    if store == EngramStore::Device && options.backend == DeviceBackend::Cuda {
        plan.notes
            .push("\nengram           n-gram table held on the device".to_owned());
        return Ok(());
    }
    let file = options.ngram_table_file.as_ref().unwrap_or(&options.model);
    let table = GgufFile::open(file)
        .ok()
        .and_then(|f| {
            f.tensor_bytes(NGRAM_TABLE)
                .or_else(|| match f.tensors() {
                    [only] => f.tensor_bytes(&only.name),
                    _ => None,
                })
                .map(<[u8]>::len)
        })
        .unwrap_or(0) as u64;
    let held = match store {
        EngramStore::Mapped(mapping) => {
            if mapping.lock {
                may_lock(table).map_err(|e| format!("--engram-lock: {e}"))?;
            }
            mapping.describe()
        }
        EngramStore::Device | EngramStore::Host => "held in host memory",
    };
    plan.budget.weights_bytes = plan.budget.weights_bytes.saturating_sub(table);
    plan.notes.push(format!(
        "\nengram           {:.2} GiB n-gram table {held}",
        gib(table),
    ));
    Ok(())
}

/// The routed expert stacks of the first layers, in host memory.
fn plan_experts(config: &ModelConfig, options: &ServingOptions, plan: &mut VramPlan) {
    if options.host_expert_layers == 0 {
        return;
    }
    let host: u64 = GgufFile::open(&options.model)
        .map(|f| {
            (0..options.host_expert_layers)
                .flat_map(|l| {
                    ["gate", "up", "down"].map(|m| format!("blk.{l}.ffn_{m}_exps.weight"))
                })
                .filter_map(|name| f.tensor_bytes(&name).map(<[u8]>::len))
                .sum::<usize>() as u64
        })
        .unwrap_or(0);
    // Of which each layer keeps some on the device: a slot an expert.
    let experts = u64::from(config.moe().map_or(1, |moe| moe.num_experts).max(1));
    let cached = host * u64::from(options.host_expert_cache) / experts;
    plan.budget.weights_bytes = plan.budget.weights_bytes.saturating_sub(host) + cached;
    plan.notes.push(format!(
        "experts          {:.2} GiB of routed experts, layers 0..{}, in host memory",
        gib(host),
        options.host_expert_layers
    ));
    if cached > 0 {
        plan.notes.push(format!(
            "                 {:.2} GiB of them cached on the device, {} experts a layer",
            gib(cached),
            options.host_expert_cache
        ));
    }
}

/// What the backend's passes choose the blocks of a slot's sequence in.
#[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
fn scores(config: &ModelConfig, q4: &Qwen4Config, options: &ServingOptions) -> u64 {
    let slots = options.slots();
    let per_slot = u64::from(options.total_context) / slots;
    #[cfg(feature = "cuda")]
    if options.backend == DeviceBackend::Cuda {
        let widest = options.prefill_chunk;
        let bytes = super::cuda::serving_choosing_bytes(
            config,
            q4,
            widest,
            slots as usize,
            per_slot as usize,
        );
        return bytes as u64;
    }
    // A score a block for each of the 64 queries chosen for at once.
    per_slot / u64::from(q4.sparse_block.max(1)) * 64 * 4
}

/// The widest prefill pass `backend`'s runtime builds, in rows.
fn widest_pass(backend: DeviceBackend) -> usize {
    match backend {
        #[cfg(feature = "cuda")]
        DeviceBackend::Cuda => super::cuda::SERVING_PASS_ROWS,
        #[cfg(feature = "hip")]
        DeviceBackend::Hip => super::hip::SERVING_PASS_ROWS,
        #[allow(unreachable_patterns)]
        _ => unreachable!("{backend} is not in this build"),
    }
}

/// The MTP block, loaded to draft with: its weights, one more attention
/// layer's caches, a pass's rows of its input, and a copy of what a sequence
/// carries, held across a window.
fn plan_mtp(
    config: &ModelConfig,
    q4: &Qwen4Config,
    options: &ServingOptions,
    keys: u64,
    plan: &mut VramPlan,
) {
    let prefix = format!("blk.{}.", config.num_layers);
    let block: u64 = GgufFile::open(&options.model)
        .map(|f| {
            f.tensors()
                .iter()
                .filter(|t| t.name.starts_with(&prefix))
                .map(|t| t.n_bytes)
                .sum()
        })
        .unwrap_or(0);
    let budget = &mut plan.budget;
    let layers = u64::from(config.num_attention_layers()).max(1);
    let cache = budget.kv_pool_bytes / layers + keys / layers;
    let rows = options.prefill_chunk.min(widest_pass(options.backend)) as u64;
    let scratch = rows * 3 * u64::from(config.hidden_size) * u64::from(q4.streams) * 4;
    let held = budget.gdn_state_bytes;
    budget.weights_bytes += block;
    budget.kv_pool_bytes += cache;
    budget.compute_buffer_bytes += scratch + held;
    plan.notes.push(format!(
        "mtp              {:.2} GiB block, {:.2} GiB of caches, {:.2} GiB of scratch and held state",
        gib(block),
        gib(cache),
        gib(scratch + held)
    ));
}

/// A DFlash2 drafter in the MTP block's place: its weights and a window of
/// keys and values a layer for each sequence.
fn plan_drafter(
    path: &Path,
    config: &ModelConfig,
    options: &ServingOptions,
    plan: &mut VramPlan,
) -> Result<(), String> {
    let (shape, weights) = dflash2(path, config)?;
    let rows = options.prefill_chunk.min(512);
    let context = options.slots() * shape.context_bytes(rows);
    let features = 4 * rows as u64 * u64::from(config.hidden_size) * 4;
    let held = plan.budget.gdn_state_bytes;
    plan.budget.weights_bytes += weights;
    plan.budget.compute_buffer_bytes += context + features + held;
    plan.notes.push(format!(
        "dflash2          {:.2} GiB drafter, {:.2} GiB of context windows, feature rows and held \
         state",
        gib(weights),
        gib(context + features + held)
    ));
    Ok(())
}
