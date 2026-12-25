//! What the server asks of it before it is loaded.

use std::path::Path;

use llmcuda_gguf::GgufFile;
use llmcuda_model::{DeviceBackend, ModelConfig, NemoConfig, PixtralConfig, nemochonk};

use super::cuda::vision::NemoVision;
use super::cuda::{NemoMtp, NemoPass, UNREAD_ROWS};
use super::input::PixtralImages;
use crate::models::images::ImageInput;
use crate::models::spec::{gib, open};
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

    fn configure(
        &self,
        config: &mut ModelConfig,
        options: &ServingOptions,
        _notes: &mut Vec<String>,
    ) -> Result<(), String> {
        let nemo: &mut NemoConfig = config.get_mut().expect("a nemochonk configuration");
        nemo.vision_on_demand = options.vision_on_demand;
        nemo.drafted = options.mtp_file().is_some();
        Ok(())
    }

    /// The forward's own scratch in place of the generic allowance, the
    /// indexer's keys beside the keys and values, the vision tower, which
    /// works in the forward's scratch, and the MTP block.
    fn plan_vram(
        &self,
        config: &ModelConfig,
        options: &ServingOptions,
        plan: &mut VramPlan,
    ) -> Result<(), String> {
        let nemo: &NemoConfig = config.get().expect("a nemochonk configuration");
        let slot = u64::from(options.total_context) / options.slots();
        let tower = plan_tower(config, options, plan)?;
        let pass = NemoPass::bytes_for(
            config,
            nemo,
            options.prefill_chunk,
            slot as usize,
            SHADER_MODULES,
            tower,
        );
        let pass = pass.map_err(|why| why.to_string())? as u64;
        let layers = u64::from(config.num_attention_layers());
        let keys = u64::from(options.total_context) * layers * 2 * u64::from(nemo.indexer_head_dim);
        plan.budget.compute_buffer_bytes = pass;
        plan.budget.kv_pool_bytes += keys;
        plan_drafter(config, nemo, options, layers, plan)?;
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
        let recurrent_layers = (config.num_layers - config.num_attention_layers()) as usize;
        // Drafted for, the trunk's rows that the MTP block has not read too.
        let unread = match nemo.drafted {
            true => (UNREAD_ROWS * config.hidden_size as usize).div_ceil(recurrent_layers),
            false => 0,
        };
        SnapshotLayout {
            attention_layers: 0,
            positions: interval,
            k_row: 0,
            v_row: 0,
            gdn_layers: recurrent_layers,
            conv_elements: nemo.conv_elements(&config.gdn) as usize + unread,
            recurrent_elements: nemo.state_elements(&config.gdn) as usize,
        }
    }

    fn sampling(&self, file: &GgufFile) -> FileSampling {
        FileSampling::read(file)
    }

    fn image_input(
        &self,
        _backend: DeviceBackend,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<Box<dyn ImageInput>, String> {
        let tower = PixtralConfig::from_gguf(file, config.hidden_size);
        Ok(Box::new(PixtralImages(tower.map_err(|e| e.to_string())?)))
    }
}

/// Count the MTP block: its weights, a layer more of the caches there are for
/// `layers`, and what taking drafts back needs.
fn plan_drafter(
    config: &ModelConfig,
    nemo: &NemoConfig,
    options: &ServingOptions,
    layers: u64,
    plan: &mut VramPlan,
) -> Result<(), String> {
    let Some(path) = options.mtp_file() else {
        return Ok(());
    };
    let weights = NemoMtp::bytes_for(&open(path)?);
    let caches = plan.budget.kv_pool_bytes / layers;
    let recurrent = u64::from(config.num_layers) - layers;
    let state = nemo.conv_elements(&config.gdn) + nemo.state_elements(&config.gdn);
    let unread = 4 * UNREAD_ROWS as u64 * u64::from(config.hidden_size);
    let kept = NemoPass::drafts_bytes((recurrent * u64::from(state)) as usize) as u64
        + unread * options.slots();
    plan.budget.weights_bytes += weights;
    plan.budget.kv_pool_bytes += caches;
    plan.budget.compute_buffer_bytes += kept;
    plan.notes.push(format!(
        "drafter          {:.2} GiB MTP block, {:.2} GiB of its cache, {:.2} GiB to take drafts back",
        gib(weights),
        gib(caches),
        gib(kept)
    ));
    Ok(())
}

/// Count the vision tower's weights, and give the scratch its encodes need.
fn plan_tower(
    config: &ModelConfig,
    options: &ServingOptions,
    plan: &mut VramPlan,
) -> Result<usize, String> {
    plan.vision_noted = true;
    let Some(path) = &options.mmproj else {
        return Ok(0);
    };
    let file = open(path)?;
    let cfg = PixtralConfig::from_gguf(&file, config.hidden_size).map_err(|e| e.to_string())?;
    let bytes = NemoVision::bytes_for(&file, &cfg, options.image_max_tokens as usize)
        .map_err(|e| e.to_string())?;
    let host = if options.vision_on_demand {
        bytes.blocks as u64
    } else {
        0
    };
    let here = bytes.weights as u64 - host;
    plan.budget.weights_bytes += here;
    plan.notes.push(if options.vision_on_demand {
        format!(
            "vision           {:.2} GiB of the tower on the device; {:.2} GiB in locked host \
             memory, through the pass's scratch as an image is encoded",
            gib(here),
            gib(host)
        )
    } else {
        format!(
            "vision           {:.2} GiB tower on the device; it works in the pass's scratch",
            gib(here)
        )
    });
    Ok(bytes.scratch[usize::from(options.vision_on_demand)])
}
