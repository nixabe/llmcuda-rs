//! What the server asks of it before it is loaded.

use std::path::Path;

use llmcuda_gguf::GgufFile;
use llmcuda_model::{DeviceBackend, ModelConfig, MuseConfig, MuseVisionConfig, muse};

use crate::models::images::ImageInput;
use crate::models::spec::{dflash2, gib, plan_tower};
use crate::models::{ModelSpec, ServingOptions, SnapshotLayout, VramPlan};

pub(crate) struct MuseGlimmer;

impl ModelSpec for MuseGlimmer {
    fn architecture(&self) -> &'static str {
        muse::ARCHITECTURE
    }

    fn image_input(
        &self,
        backend: DeviceBackend,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<Box<dyn ImageInput>, String> {
        let tower = MuseVisionConfig::from_gguf(file, config).map_err(|e| e.to_string())?;
        Ok(Box::new(super::input::MuseImages::new(tower, backend)))
    }

    /// Every tensor is uploaded as the file stores it, on CUDA the four
    /// input projections of a layer stacked into one matrix. The HIP forward
    /// reads the token embedding from the file mapping.
    fn weight_bytes(
        &self,
        backend: DeviceBackend,
        _path: &Path,
        file: &GgufFile,
        _config: &ModelConfig,
    ) -> Result<u64, String> {
        let cuda = backend == DeviceBackend::Cuda;
        Ok(file
            .tensors()
            .iter()
            .filter(|t| cuda || t.name != "token_embd.weight")
            .map(|t| t.n_bytes)
            .sum())
    }

    fn has_mtp(&self, _backend: DeviceBackend, _file: &GgufFile, _config: &ModelConfig) -> bool {
        false
    }

    fn configure(
        &self,
        config: &mut ModelConfig,
        options: &ServingOptions,
        _notes: &mut Vec<String>,
    ) -> Result<(), String> {
        let m: &mut MuseConfig = config.get_mut().expect("a muse-glimmer configuration");
        m.vision_on_demand = options.vision_on_demand;
        Ok(())
    }

    fn plan_vram(
        &self,
        config: &ModelConfig,
        options: &ServingOptions,
        plan: &mut VramPlan,
    ) -> Result<(), String> {
        let rows = options
            .prefill_chunk
            .min(MuseConfig::SERVING_PASS_ROWS as usize);
        #[cfg(feature = "hip")]
        if options.backend == DeviceBackend::Hip {
            plan_hip(config, options, rows, plan)?;
        }
        plan_drafter(config, options, rows, plan)?;
        // The perception encoder shares the card, in binary16 at the size
        // the file's BF16 has. The HIP build counted its own above.
        if options.backend == DeviceBackend::Cuda {
            plan_tower(options, plan);
        }
        plan.vision_noted = true;
        Ok(())
    }

    /// No recurrent layers: the full layers' keys and values are the
    /// per-interval half, and what a resume needs of a sliding layer is its
    /// ring's last window, keys and values together in binary16 units.
    fn snapshot_layout(&self, config: &ModelConfig, interval: usize) -> SnapshotLayout {
        let m: &MuseConfig = config.get().expect("a muse-glimmer configuration");
        let kv = config.attention.kv_row() as usize;
        SnapshotLayout {
            attention_layers: m.full_count(config.num_layers) as usize,
            positions: interval,
            k_row: kv,
            v_row: kv,
            gdn_layers: m.sliding_count(config.num_layers) as usize,
            conv_elements: 0,
            recurrent_elements: m.sliding_window as usize * kv,
        }
    }
}

/// The HIP pass's scratch as the forward allocates it, for the pieces it is
/// built for, in place of the generic allowance (which is the Qwen-family
/// engine's, and unmeasured); and its vision tower.
#[cfg(feature = "hip")]
fn plan_hip(
    config: &ModelConfig,
    options: &ServingOptions,
    width: usize,
    plan: &mut VramPlan,
) -> Result<(), String> {
    use llmcuda_kernels::muse_vision::raster;

    use super::hip::{MAX_BATCHED_DECODES, MAX_VERIFY_ROWS, MusePass, vision};
    use crate::models::spec::{file_bytes, open};

    // Batched drafting verifies every sequence's block in one pass of
    // sixteen rows.
    let rows = if options.batched_drafts {
        MAX_VERIFY_ROWS
    } else {
        MAX_BATCHED_DECODES
    };
    let scratch = MusePass::scratch_bytes(config, width, rows);
    plan.budget.compute_buffer_bytes = scratch;
    plan.notes.push(format!(
        "\npass             {:.2} GiB of scratch, prefill pieces of {width} rows",
        gib(scratch)
    ));
    // The projector's matrices as the file holds them (the position table
    // stays on the host), and the scratch of an image of
    // `--image-max-tokens` rows.
    if let Some(path) = &options.mmproj {
        let tower = raster::MuseVisionConfig::from_gguf(&open(path)?)?;
        let weights = file_bytes(path);
        let patches = options.image_max_tokens as usize * 4;
        let scratch = vision::scratch_bytes(&tower, patches);
        plan.budget.weights_bytes += weights;
        plan.budget.compute_buffer_bytes += scratch;
        plan.notes.push(format!(
            "vision           {:.2} GiB tower, {:.2} GiB of scratch for images of up to {} rows \
             ({patches} patches)",
            gib(weights),
            gib(scratch),
            options.image_max_tokens
        ));
    }
    Ok(())
}

/// A DFlash2 drafter: its weights, a window of keys and values a layer for
/// each sequence, and a prefill piece's tapped rows.
fn plan_drafter(
    config: &ModelConfig,
    options: &ServingOptions,
    rows: usize,
    plan: &mut VramPlan,
) -> Result<(), String> {
    let Some(path) = options.trained_drafter() else {
        return Ok(());
    };
    let cuda = options.backend == DeviceBackend::Cuda;
    let (shape, weights) = dflash2(path, config)?;
    let context = options.slots() * shape.context_bytes(rows);
    // A row: the CUDA drafter's binary16 copy, features and normed copy; the
    // HIP drafter's features, normed rows and binary16 copy. Then the keys
    // three ways and the values, fp32.
    let per_row = if cuda { 8 } else { 10 };
    let tapped =
        rows as u64 * (per_row * u64::from(shape.hidden_size) + 16 * u64::from(shape.kv_dim()));
    // Batched, the CUDA trunk's pass holds sixteen rows, not eight: eight
    // more rows of logits and of decode attention's split workspace, at its
    // most (1,024 splits, four to a part, of sixteen heads' outputs and two
    // scalars each, both key-value heads). The HIP pass's is in its scratch,
    // counted at sixteen rows.
    let batched = if options.batched_drafts && cuda {
        let workspace = 2 * 256 * 16 * (128 + 2) * 4;
        8 * (u64::from(config.vocab_size) * 4 + workspace)
    } else {
        0
    };
    plan.budget.weights_bytes += weights;
    plan.budget.compute_buffer_bytes += context + tapped + batched;
    plan.notes.push(format!(
        "dflash2          {:.2} GiB drafter, {:.2} GiB of context windows and tapped rows",
        gib(weights),
        gib(context + tapped)
    ));
    Ok(())
}
