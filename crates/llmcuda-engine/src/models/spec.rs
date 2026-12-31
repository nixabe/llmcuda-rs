//! What the server asks of a model before it is loaded.

use std::path::{Path, PathBuf};

use llmcuda_gguf::{GgufFile, GgufValue};
use llmcuda_model::budget::VramBudget;
use llmcuda_model::{
    DeviceBackend, EngramStore, KvCacheType, KvCacheTypes, ModelConfig, SplitMode,
};

use super::images::ImageInput;
use crate::serving::worker::Speculation;

/// What a server was asked for, as far as a model's settings and its share
/// of the card depend on it.
///
/// It is checked against the model's [`llmcuda_model::Features`] first: what
/// a model does not take is at its default here.
#[derive(Debug, Clone)]
pub struct ServingOptions {
    pub backend: DeviceBackend,
    /// How the model lies on a worker's cards.
    pub split: SplitMode,
    pub model: PathBuf,
    /// Sequences a worker holds at once.
    pub slots: u32,
    /// Positions they share.
    pub total_context: u32,
    /// The widest prefill pass asked for, in tokens.
    pub prefill_chunk: usize,
    /// Formats of the growing caches.
    pub kv_cache: KvCacheTypes,
    /// Whether sliding-window ring caches are q8_0.
    pub ring_q8: bool,
    pub host_embeddings: bool,
    pub mmproj: Option<PathBuf>,
    pub image_max_tokens: u32,
    pub vision_on_demand: bool,
    pub ngram_table: EngramStore,
    pub ngram_table_file: Option<PathBuf>,
    /// Layers, from the first, whose routed experts stay in host memory.
    pub host_expert_layers: u32,
    /// Experts each of them keeps on the device.
    pub host_expert_cache: u32,
    pub speculation: Speculation,
    /// The trained drafter's file.
    pub drafter: Option<PathBuf>,
    pub batched_drafts: bool,
    /// Positions a trained drafter keeps, or zero for all.
    pub draft_context: u32,
}

impl ServingOptions {
    pub(crate) fn slots(&self) -> u64 {
        u64::from(self.slots.max(1))
    }

    /// The trained drafter's file, when the server drafts with one.
    pub(crate) fn trained_drafter(&self) -> Option<&PathBuf> {
        match self.speculation {
            Speculation::DFlash => self.drafter.as_ref(),
            _ => None,
        }
    }

    /// The MTP block's file, when the server drafts with one that has a file
    /// of its own.
    // Asked by `nemochonk` alone, which runs on CUDA.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn mtp_file(&self) -> Option<&PathBuf> {
        match self.speculation {
            Speculation::Mtp => self.drafter.as_ref(),
            _ => None,
        }
    }
}

/// A card's memory as a server plans it.
#[derive(Debug, Clone)]
pub struct VramPlan {
    /// The generic budget, which a model corrects.
    pub budget: VramBudget,
    /// What the model says of its share, a line each.
    pub notes: Vec<String>,
    /// Whether `notes` account for the vision tower, counted or not.
    pub vision_noted: bool,
    /// Cards the vision tower may be divided over, by a model that can: all
    /// of the worker's, or the first alone. Its loader is told the same,
    /// [`RuntimeConfig::vision_cards`](crate::serving::runtime::RuntimeConfig).
    pub vision_cards: usize,
    /// Bytes this card keeps of one checkpoint of a sequence, for a model
    /// that takes them: all of it, or its part where cards share the model.
    /// Not in `budget`, whose owner says how many there are.
    pub checkpoint_bytes: u64,
}

/// The sampling a file recommends, `general.sampling.*`: what a request that
/// sets none and a server told of none samples with.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FileSampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub top_k: Option<u32>,
}

impl FileSampling {
    // Read by `nemochonk` alone, which runs on CUDA.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn read(file: &GgufFile) -> Self {
        let float = |name: &str| file.get_f32(&format!("general.sampling.{name}"));
        Self {
            temperature: float("temp"),
            top_p: float("top_p"),
            min_p: float("min_p"),
            top_k: file
                .get("general.sampling.top_k")
                .and_then(|value| match value {
                    GgufValue::I32(k) => u32::try_from(*k).ok(),
                    GgufValue::U32(k) => Some(*k),
                    _ => None,
                }),
        }
    }
}

/// One model, before it is loaded.
pub trait ModelSpec: Sync {
    /// The `general.architecture` its files declare.
    fn architecture(&self) -> &'static str;

    /// Bytes on a `backend` device of the weights in `file`, the one at
    /// `path`, as the loader lays them out with every option at its default.
    fn weight_bytes(
        &self,
        backend: DeviceBackend,
        path: &Path,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<u64, String>;

    /// Whether `file` holds an MTP block that `backend` drafts with.
    fn has_mtp(&self, _backend: DeviceBackend, file: &GgufFile, config: &ModelConfig) -> bool {
        config.mtp_available(file)
    }

    /// Set the serving choices the model keeps among its settings, or say
    /// why one cannot be. `notes` takes what there is to report.
    fn configure(
        &self,
        _config: &mut ModelConfig,
        _options: &ServingOptions,
        _notes: &mut Vec<String>,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Correct the generic budget to what the model allocates.
    fn plan_vram(
        &self,
        _config: &ModelConfig,
        _options: &ServingOptions,
        _plan: &mut VramPlan,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Each card's budget for a worker on cards of `capacities` bytes, in the
    /// order of its ranks, from the generic budget of the whole model.
    ///
    /// A model on one card has the one [`Self::plan_vram`] corrects. A model
    /// that can be split says here what of it is on which card, by
    /// [`ServingOptions::split`], and its loader must do the same:
    /// [`llmcuda_model::assign_layers`] gives both the same layers from the
    /// same numbers.
    fn plan_cards(
        &self,
        config: &ModelConfig,
        options: &ServingOptions,
        capacities: &[u64],
        mut whole: VramPlan,
    ) -> Result<Vec<VramPlan>, String> {
        if capacities.len() != 1 {
            return Err(format!(
                "{} has no plan for several cards",
                config.architecture
            ));
        }
        self.plan_vram(config, options, &mut whole)?;
        Ok(vec![whole])
    }

    /// The sampling defaults of `file` the server takes for its own.
    fn sampling(&self, _file: &GgufFile) -> FileSampling {
        FileSampling::default()
    }

    /// The image input of the projector in `file`, checked against the
    /// model, for a tower on `backend`.
    fn image_input(
        &self,
        backend: DeviceBackend,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<Box<dyn ImageInput>, String>;

    /// The shape of a sequence's save, one retention interval long.
    fn snapshot_layout(&self, config: &ModelConfig, interval: usize) -> SnapshotLayout {
        SnapshotLayout::hybrid(config, interval)
    }
}

/// The shape of one snapshot: attention rows that grow with the sequence,
/// and state of fixed size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotLayout {
    pub(crate) attention_layers: usize,
    /// Positions one snapshot can carry: the retention interval.
    pub(crate) positions: usize,
    /// `u16` words one position occupies in the key and value halves, in
    /// the model's cache formats (q8_0 rows are 17/32 of binary16's).
    pub(crate) k_row: usize,
    pub(crate) v_row: usize,
    pub(crate) gdn_layers: usize,
    pub(crate) conv_elements: usize,
    pub(crate) recurrent_elements: usize,
}

impl SnapshotLayout {
    /// The Qwen3.5 hybrid's: one attention layer a period, and the
    /// convolution and delta-rule state of the recurrent layers between.
    fn hybrid(config: &ModelConfig, positions: usize) -> Self {
        let attention_layers = config.num_attention_layers() as usize;
        let kv = config.attention.kv_row();
        let words = |t: KvCacheType| t.row_bytes(kv) as usize / size_of::<u16>();
        let (k_row, v_row) = (words(config.kv_cache.k), words(config.kv_cache.v));
        let gdn = config.gdn;
        let conv = (2 * gdn.qk_heads + gdn.value_heads) as usize * gdn.head_dim as usize;
        Self {
            attention_layers,
            positions,
            k_row,
            v_row,
            gdn_layers: config.num_layers as usize - attention_layers,
            conv_elements: conv * (gdn.conv_kernel as usize - 1),
            recurrent_elements: gdn.value_heads as usize
                * gdn.head_dim as usize
                * gdn.head_dim as usize,
        }
    }

    pub(crate) fn attention_bytes(self) -> usize {
        self.attention_layers * self.positions * (self.k_row + self.v_row) * size_of::<u16>()
    }

    pub(crate) fn gdn_bytes(self) -> usize {
        self.gdn_layers * (self.conv_elements + self.recurrent_elements) * size_of::<f32>()
    }
}

/// `bytes` in GiB, for a note.
pub(crate) fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// Open `path`, or say which file could not be.
pub(crate) fn open(path: &Path) -> Result<GgufFile, String> {
    GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Bytes of the file at `path`; zero for one that cannot be read.
pub(crate) fn file_bytes(path: &Path) -> u64 {
    std::fs::metadata(path).map_or(0, |m| m.len())
}

/// A DFlash2 drafter's shape, and its weights on the device: all but the
/// selector's two tables, which are read from the file's mapping.
pub(crate) fn dflash2(
    path: &Path,
    config: &ModelConfig,
) -> Result<(llmcuda_model::Dflash2Config, u64), String> {
    let file = GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let shape = llmcuda_model::Dflash2Config::from_gguf(&file, config)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let weights = file
        .tensors()
        .iter()
        .filter(|t| !t.name.starts_with("selector_predecessor"))
        .filter(|t| !t.name.starts_with("selector_successor"))
        .map(|t| t.n_bytes)
        .sum();
    Ok((shape, weights))
}

/// Count a vision tower whose weights are held as the file holds them.
pub(crate) fn plan_tower(options: &ServingOptions, plan: &mut VramPlan) {
    plan.vision_noted = true;
    let Some(path) = &options.mmproj else {
        return;
    };
    let tower = file_bytes(path);
    plan.notes.push(if options.vision_on_demand {
        format!(
            "vision           {:.2} GiB tower on the device only while a request's images are \
             encoded: not counted, and needed as headroom then",
            gib(tower)
        )
    } else {
        plan.budget.weights_bytes += tower;
        format!(
            "vision           {:.2} GiB tower on the device (its activations not counted)",
            gib(tower)
        )
    });
}
