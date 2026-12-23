//! What the server asks of it before it is loaded.

use std::path::Path;

use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::{
    DSparkConfig, DeviceBackend, InklingConfig, InklingVisionConfig, KvCacheType, ModelConfig,
    inkling,
};

use crate::models::images::ImageInput;
use crate::models::spec::{file_bytes, open};
use crate::models::{ModelSpec, ServingOptions, SnapshotLayout, VramPlan};
use crate::serving::worker::Speculation;

pub(crate) struct Inkling2Loop;

impl ModelSpec for Inkling2Loop {
    fn architecture(&self) -> &'static str {
        inkling::ARCHITECTURE
    }

    fn image_input(
        &self,
        _backend: DeviceBackend,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<Box<dyn ImageInput>, String> {
        let tower = InklingVisionConfig::from_gguf(file, config).map_err(|e| e.to_string())?;
        Ok(Box::new(super::input::InklingImages(tower)))
    }

    /// The file's tensors and what the loader lays out again for the decode
    /// kernels. With Q8_0 projections those are views of one copy: measured
    /// 1.4% over the file, budgeted at 2%. With bf16 projections
    /// (UD-Q8_K_XL) the decode-shaped copies are separate: measured 4.6%,
    /// budgeted at 6%.
    fn weight_bytes(
        &self,
        _backend: DeviceBackend,
        path: &Path,
        file: &GgufFile,
        _config: &ModelConfig,
    ) -> Result<u64, String> {
        let on_disk = file_bytes(path);
        let shared = file
            .tensor("blk.0.attn_q.weight")
            .is_some_and(|t| t.ggml_type == GgmlType::Q8_0);
        let over = if shared { 2 } else { 6 };
        Ok(on_disk + on_disk * over / 100)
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
        let k = settings_mut(config);
        // A sequence's ring caches are sized by the widest pass, and the
        // pager counts them at that size.
        k.serving_pass_rows = u32::try_from(options.prefill_chunk)
            .unwrap_or(u32::MAX)
            .clamp(1, k.serving_pass_rows);
        k.host_embeddings = options.host_embeddings;
        k.draft_context = options.draft_context;
        k.vision_on_demand = options.vision_on_demand;
        k.sliding_q8 = options.ring_q8;
        Ok(())
    }

    /// Measured on a Quadro RTX 8000 with the driver's own free-memory count
    /// (docs/MODEL.md, "Fitting 256K positions in 16 GiB"), each rounded up:
    /// a bare context with every kernel module loaded is 168 MiB; the
    /// prefill passes take 172 MiB and a further 1 MiB a row of the widest
    /// (428 MiB at 256 rows, 684 at 512, 2,124 at 2,048), less the tenth of
    /// a MiB a row (ten planes of the hidden width and one of the heads', in
    /// fp32) that a pass has since shared between stages; a decode step
    /// takes 20 MiB, and there is one a batch width, or eight when a drafter
    /// makes steps of windows. A drafter is its file and, a slot, its
    /// context caches.
    fn plan_vram(
        &self,
        config: &ModelConfig,
        options: &ServingOptions,
        plan: &mut VramPlan,
    ) -> Result<(), String> {
        const MIB: u64 = 1 << 20;
        let k = settings(config);
        let slots = options.slots();
        let pass_rows = u64::from(k.serving_pass_rows);
        let steps = match options.speculation {
            Speculation::None => slots,
            _ => 8,
        };
        let host_embeddings = if k.host_embeddings {
            open(&options.model)?
                .tensor_bytes("token_embd.weight")
                .map_or(0, |bytes| bytes.len() as u64)
        } else {
            0
        };
        let drafter = match options.trained_drafter() {
            Some(path) => {
                let file = open(path)?;
                let shape = DSparkConfig::from_gguf(&file, config)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                let positions = (options.total_context / options.slots.max(1)) as usize;
                let full_keep = (k.draft_context > 0).then_some(k.draft_context as usize);
                // The widest injection: a prefill pass, or a step of windows.
                let max_rows = (pass_rows as usize).max(8);
                file_bytes(path) + slots * shape.context_bytes(positions, max_rows, full_keep)
            }
            None => 0,
        };
        let scratch = (172 + pass_rows - pass_rows / 10 + 20 * steps) * MIB;
        let budget = &mut plan.budget;
        budget.compute_buffer_bytes = scratch + drafter;
        budget.cuda_context_overhead_bytes = 192 * MIB;
        budget.weights_bytes = budget.weights_bytes.saturating_sub(host_embeddings);
        Ok(())
    }

    /// No recurrent layers, and two kinds of cache: a full-attention slot's
    /// keys and values grow with the sequence and are the per-interval half;
    /// everything of fixed size is the per-state half, one entry a layer
    /// application - its four convolution carries and, on a sliding slot,
    /// the window of keys and of values its next rows can still reach (in
    /// the rings' format, keys and values together counted here in the f32
    /// words the pinned buffer is made of: a row's binary16-sized units).
    fn snapshot_layout(&self, config: &ModelConfig, interval: usize) -> SnapshotLayout {
        let k = settings(config);
        let layers = config.num_layers;
        let kv = config.attention.kv_row() as usize;
        let ring_row = if k.sliding_q8 {
            KvCacheType::Q8_0.row_bytes(kv as u64) as usize / 2
        } else {
            kv
        };
        let carry = k.conv_taps as usize - 1;
        SnapshotLayout {
            attention_layers: k.full_slots(layers) as usize,
            positions: interval,
            k_row: kv,
            v_row: kv,
            gdn_layers: k.slots(layers) as usize,
            conv_elements: carry * 2 * (kv + config.hidden_size as usize),
            recurrent_elements: k.sliding_window as usize * ring_row,
        }
    }
}

fn settings(config: &ModelConfig) -> &InklingConfig {
    config.get().expect("an inkling2_loop configuration")
}

fn settings_mut(config: &mut ModelConfig) -> &mut InklingConfig {
    config.get_mut().expect("an inkling2_loop configuration")
}
