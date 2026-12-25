//! What the server asks of it before it is loaded.

use std::path::Path;

use llmcuda_gguf::{GgufFile, may_lock};
use llmcuda_model::{
    DeviceBackend, EngramStore, Hy4Config, Hy4VisionConfig, ModelConfig, SplitMode, hy4,
};

use super::cuda::{
    HyVision, Limits, cache_bytes, checkpoint_bytes, drafter_bytes, joined_by, scratch_bytes,
};
use super::plan;
use crate::models::images::ImageInput;
use crate::models::spec::{gib, open};
use crate::models::{ModelSpec, ServingOptions, SnapshotLayout, VramPlan};

pub(crate) struct HyFlash;

fn settings(config: &ModelConfig) -> &Hy4Config {
    config.get().expect("an hy_v4_flash configuration")
}

impl ModelSpec for HyFlash {
    fn architecture(&self) -> &'static str {
        hy4::ARCHITECTURE
    }

    /// Every tensor is uploaded as the file has it but two: the token
    /// embedding is read from the file's mapping, and the n-gram table is in
    /// host memory.
    fn weight_bytes(
        &self,
        _backend: DeviceBackend,
        _path: &Path,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<u64, String> {
        let (layers, head) = plan::weight_bytes(file, config, 1);
        Ok(layers.iter().sum::<u64>() + head)
    }

    fn has_mtp(&self, _backend: DeviceBackend, _file: &GgufFile, _config: &ModelConfig) -> bool {
        false
    }

    fn configure(
        &self,
        config: &mut ModelConfig,
        options: &ServingOptions,
        notes: &mut Vec<String>,
    ) -> Result<(), String> {
        let hy: &mut Hy4Config = config.get_mut().expect("an hy_v4_flash configuration");
        if options.ngram_table == EngramStore::Device {
            return Err("--engram device: this model's table is larger than a card".into());
        }
        hy.engram_store = options.ngram_table;
        if let Some(engram) = &hy.engram {
            let bytes = engram.table_rows * u64::from(engram.row_dim) / 32 * 18;
            let held = match hy.engram_store {
                EngramStore::Mapped(mapping) => {
                    if mapping.lock {
                        may_lock(bytes).map_err(|e| format!("--engram-lock: {e}"))?;
                    }
                    mapping.describe()
                }
                EngramStore::Host | EngramStore::Device => "copied into host memory",
            };
            notes.push(format!("engram table     {:.2} GiB, {held}", gib(bytes)));
        }
        Ok(())
    }

    fn plan_cards(
        &self,
        config: &ModelConfig,
        options: &ServingOptions,
        capacities: &[u64],
        whole: VramPlan,
    ) -> Result<Vec<VramPlan>, String> {
        let hy = settings(config);
        let file = open(&options.model)?;
        let positions = u64::from(options.total_context);
        let slots = options.slots() as usize;
        let ceiling = options.total_context as usize / slots;
        let limits = Limits {
            pass_rows: options
                .prefill_chunk
                .min(hy.serving_pass_rows as usize)
                .min(ceiling)
                .max(1),
            positions: ceiling.max(1),
        };
        let shares = plan::shares(&file, config, options.split, positions, capacities);
        let (layers, head) = plan::weight_bytes(&file, config, shares[0].parts as u64);
        let joined = joined_by(config, hy, options.split, limits);
        let drafter = match options.trained_drafter() {
            None => 0,
            Some(path) => {
                let bytes = drafter_bytes(&open(path)?, config, shares[0].parts);
                bytes.map_err(|e| format!("{}: {e}", path.display()))? as u64
            }
        };
        // The tower for an image of the most cells the server takes, and its
        // rows of a pass.
        let tower = match &options.mmproj {
            None => None,
            Some(path) => {
                let vision = Hy4VisionConfig::from_gguf(&open(path)?, config);
                let vision = vision.map_err(|e| format!("{}: {e}", path.display()))?;
                let patches = options.image_max_tokens * vision.tower.merge_factor();
                Some(HyVision::planned_bytes(&vision, patches as usize))
            }
        };
        let pass_images = 4 * limits.pass_rows as u64 * u64::from(config.hidden_size);
        let mut plans = Vec::with_capacity(shares.len());
        for (rank, share) in shares.iter().enumerate() {
            let text = |e: super::cuda::HyError| e.to_string();
            let mut plan = whole.clone();
            let last = share.layers.end == layers.len();
            let budget = &mut plan.budget;
            budget.weights_bytes = layers[share.layers.clone()].iter().sum::<u64>();
            budget.weights_bytes += if last { head } else { 0 };
            let caches = cache_bytes(config, hy, share, ceiling, limits.pass_rows);
            budget.kv_pool_bytes = (slots * caches.map_err(text)?) as u64;
            budget.gdn_state_bytes = 0;
            let scratch = scratch_bytes(config, hy, share, limits).map_err(text)?;
            budget.compute_buffer_bytes = scratch as u64 + joined.mailbox_bytes(rank, shares.len());
            let part = match options.split {
                SplitMode::None => String::new(),
                SplitMode::Layer => {
                    format!(", layers {}-{}", share.layers.start, share.layers.end - 1)
                }
                SplitMode::Tensor => format!(", part {} of {}", share.part + 1, share.parts),
            };
            plan.notes.push(format!(
                "card {rank}           {:.2} GiB of weights{part}, {:.2} GiB of caches, {:.2} GiB \
                 for passes of {} rows",
                gib(plan.budget.weights_bytes),
                gib(plan.budget.kv_pool_bytes),
                gib(plan.budget.compute_buffer_bytes),
                limits.pass_rows,
            ));
            if last && drafter > 0 {
                plan.budget.weights_bytes += drafter;
                plan.notes.push(format!(
                    "dfly             {:.2} GiB drafter on card {rank}, with the model's embeddings",
                    gib(drafter)
                ));
            }
            if let Some((weights, room)) = tower {
                if share.layers.start == 0 {
                    plan.budget.compute_buffer_bytes += pass_images;
                }
                if rank == 0 {
                    plan.budget.weights_bytes += weights as u64;
                    plan.budget.compute_buffer_bytes += room as u64;
                    plan.notes.push(format!(
                        "vision           {:.2} GiB tower on card 0, {:.2} GiB for images of up \
                         to {} cells",
                        gib(weights as u64),
                        gib(room as u64),
                        options.image_max_tokens
                    ));
                }
            }
            plan.vision_noted = true;
            plan.checkpoint_bytes = checkpoint_bytes(hy, share) as u64;
            plans.push(plan);
        }
        Ok(plans)
    }

    fn image_input(
        &self,
        _backend: DeviceBackend,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<Box<dyn ImageInput>, String> {
        super::input::image_input(file, config)
    }

    /// The caches that grow stay on the cards; a checkpoint is every sliding
    /// layer's window, once however many cards hold a copy.
    fn snapshot_layout(&self, config: &ModelConfig, interval: usize) -> SnapshotLayout {
        let hy = settings(config);
        let whole = super::cuda::Share::whole(config.num_layers as usize);
        SnapshotLayout {
            attention_layers: 0,
            positions: interval,
            k_row: 0,
            v_row: 0,
            gdn_layers: 1,
            conv_elements: 0,
            recurrent_elements: checkpoint_bytes(hy, &whole) / size_of::<f32>(),
        }
    }
}
