//! What the server asks of it before it is loaded.

use std::path::Path;

use llmcuda_gguf::GgufFile;
use llmcuda_model::{DeviceBackend, ModelConfig, NemoConfig, nemochonk};

use super::cuda::NemoPass;
use crate::models::images::ImageInput;
use crate::models::spec::gib;
use crate::models::{FileSampling, ModelSpec, ServingOptions, SnapshotLayout, VramPlan};

/// Of the card the plan is made for, a TU102. How a few products are split,
/// some megabytes of scratch, follows from it.
const SHADER_MODULES: usize = 72;

pub(crate) struct NemoChonk;

impl ModelSpec for NemoChonk {
    fn architecture(&self) -> &'static str {
        nemochonk::ARCHITECTURE
    }

    /// Every tensor at the file's size but the embedding, which stays in
    /// host memory.
    fn weight_bytes(
        &self,
        _backend: DeviceBackend,
        _path: &Path,
        file: &GgufFile,
        _config: &ModelConfig,
    ) -> Result<u64, String> {
        let on_card = file
            .tensors()
            .iter()
            .filter(|t| t.name != "token_embd.weight");
        Ok(on_card.map(|t| t.n_bytes).sum())
    }

    /// The forward's own scratch in place of the generic allowance, and the
    /// indexer's keys beside the keys and values.
    fn plan_vram(
        &self,
        config: &ModelConfig,
        options: &ServingOptions,
        plan: &mut VramPlan,
    ) -> Result<(), String> {
        let nemo: &NemoConfig = config.get().expect("a nemochonk configuration");
        let slot = u64::from(options.total_context) / options.slots();
        let pass = NemoPass::bytes_for(
            config,
            nemo,
            options.prefill_chunk,
            slot as usize,
            SHADER_MODULES,
        );
        let pass = pass.map_err(|why| why.to_string())? as u64;
        let layers = u64::from(config.num_attention_layers());
        let keys = u64::from(options.total_context) * layers * 2 * u64::from(nemo.indexer_head_dim);
        plan.budget.compute_buffer_bytes = pass;
        plan.budget.kv_pool_bytes += keys;
        plan.notes.push(format!(
            "pass scratch     {:.2} GiB, indexer keys {:.2} GiB",
            gib(pass),
            gib(keys)
        ));
        Ok(())
    }

    /// What a sequence resumes from: every recurrent layer's convolution
    /// history and state. The attention caches stay with the sequence.
    fn snapshot_layout(&self, config: &ModelConfig, interval: usize) -> SnapshotLayout {
        let nemo: &NemoConfig = config.get().expect("a nemochonk configuration");
        SnapshotLayout {
            attention_layers: 0,
            positions: interval,
            k_row: 0,
            v_row: 0,
            gdn_layers: (config.num_layers - config.num_attention_layers()) as usize,
            conv_elements: nemo.conv_elements(&config.gdn) as usize,
            recurrent_elements: nemo.state_elements(&config.gdn) as usize,
        }
    }

    fn sampling(&self, file: &GgufFile) -> FileSampling {
        FileSampling::read(file)
    }

    fn image_input(
        &self,
        _backend: DeviceBackend,
        _file: &GgufFile,
        _config: &ModelConfig,
    ) -> Result<Box<dyn ImageInput>, String> {
        Err("nemochonk serves no images".into())
    }
}
