//! The runtime, and loading a model onto its device.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_gguf::GgufFile;
use llmcuda_model::ModelConfig;
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::device::{Device, Stream};
use super::super::dflash2::{MuseDflash2, MuseDraftContext};
use super::super::host_row::HostRow;
use super::super::images::MuseImages;
use super::super::{
    MAX_BATCHED_DECODES, MAX_VERIFY_ROWS, MuseCheckpoint, MuseModel, MusePass, MuseState,
};
use super::sequence::Sequence;
use crate::cache::buffer::Home;
use crate::cache::residents::{Residents, Retention};
use crate::cache::snapshots::{SnapshotArena, SnapshotArenaSize};
use crate::sampling::picker::end_tokens;
use crate::serving::runtime::{RuntimeConfig, RuntimeError};

/// One card's `muse-glimmer` model, its pass, and live sequences.
pub(crate) struct MuseGlimmerRuntime {
    pub(super) stream: Arc<Stream>,
    pub(super) model: MuseModel,
    pub(super) pass: MusePass,
    pub(super) sequences: HashMap<RequestId, Sequence>,
    pub(super) host_logits: HostRow,
    pub(super) scratch: Vec<(f32, u32)>,
    pub(super) pass_tokens: Vec<u32>,
    pub(super) eos: SmallVec<[i32; 2]>,
    pub(super) vocab: u32,
    /// Holds nothing: this runtime publishes no snapshots.
    pub(super) arena: SnapshotArena,
    /// Ended sequences a request may resume, their checkpoints and, with a
    /// drafter, its context of each.
    pub(super) residents: Residents<MuseState, MuseDraftContext>,
    /// A DFlash2 drafter, the most tokens it drafts a step, the fewest
    /// worth a verify pass and the least probability a draft continues at.
    pub(super) dflash: Option<MuseDflash2>,
    pub(super) dflash_drafts: usize,
    pub(super) draft_n_min: usize,
    pub(super) draft_p_min: f32,
    /// Every decoding sequence drafts, verified together on the tensor
    /// cores.
    pub(super) dflash_batched: bool,
    /// Where each sequence of a step's drafts are left.
    pub(super) draft_outs: Vec<Vec<i32>>,
    /// The vision tower, with `--mmproj`.
    pub(super) vision: Option<MuseImages>,
}

impl MuseGlimmerRuntime {
    pub(crate) fn load(
        model_path: &Path,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        let device_ordinal = runtime.devices.first().ordinal;
        let refuse = |what: &str| {
            RuntimeError::Model(
                llmcuda_model::muse::ARCHITECTURE,
                format!("muse-glimmer does not serve {what}"),
            )
        };
        if runtime.prefill_chunk == 0 {
            return Err(RuntimeError::ZeroPrefillChunk);
        }
        if runtime.max_batch == 0 {
            return Err(RuntimeError::ZeroBatchWidth);
        }
        if runtime.spec.is_some() || runtime.mtp_drafts > 0 {
            return Err(refuse(
                "speculative decoding other than a DFlash2 drafter's",
            ));
        }
        if !config.has::<llmcuda_model::MuseConfig>() {
            return Err(refuse("a model that is not muse-glimmer"));
        }
        MuseModel::check_kv_cache(config.kv_cache)?;
        let ctx = Device::open(device_ordinal)?;
        let stream = Device::default_stream(&ctx);
        let used = || -> Result<u64, RuntimeError> {
            let (free, total) = super::super::device::memory_info(&ctx)?;
            Ok(total - free)
        };
        let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
        let at_start = used()?;
        let file = Arc::new(GgufFile::open(model_path)?);
        let mut model = MuseModel::load(&ctx, &stream, &file)?;
        // The forward says which cache formats it keeps: binary16 on CUDA,
        // q8_0 full-attention caches too on HIP.
        model.set_kv_cache(config.kv_cache)?;
        let after_weights = used()?;
        let width = runtime.prefill_chunk.min(super::super::SERVING_PASS_ROWS);
        let batched = runtime
            .dflash
            .as_ref()
            .is_some_and(|serving| serving.batched && serving.drafts > 0);
        // A batched verify pass holds several sequences' drafts.
        let rows = if batched {
            MAX_VERIFY_ROWS
        } else {
            MAX_BATCHED_DECODES
        };
        let pass = MusePass::with_rows(
            &stream,
            &model,
            width,
            runtime.sequence_ceiling.max(1),
            rows,
        )?;
        Device::synchronize(&stream)?;
        let (dflash, dflash_drafts) = match &runtime.dflash {
            Some(serving) if serving.drafts > 0 => {
                let before = used()?;
                let drafter = Arc::new(GgufFile::open(&serving.gguf)?);
                if !llmcuda_model::Dflash2Config::is_dflash2(&drafter) {
                    return Err(refuse("a drafter that is not DFlash2"));
                }
                let dflash = MuseDflash2::load(&ctx, &stream, &drafter, &file, &model, width)?;
                Device::synchronize(&stream)?;
                // A verify pass is at most a pass's rows.
                let drafts = serving.drafts.min(dflash.max_drafts()).min(rows - 1);
                tracing::info!(
                    "device {device_ordinal} muse-glimmer DFlash2 drafter: up to {drafts} tokens \
                     a step{}, weights {:.0} MiB ({:.0} MiB by the device's count), {:.1} MiB of \
                     context a sequence",
                    if batched {
                        ", every sequence's verified together on the tensor cores"
                    } else {
                        " while a sequence decodes alone"
                    },
                    mib(dflash.weight_bytes() as u64),
                    mib(used()?.saturating_sub(before)),
                    mib(dflash.context_bytes()),
                );
                (Some(dflash), drafts)
            }
            _ => (None, 0),
        };
        let vision = match runtime.mmproj.as_deref() {
            Some(path) => {
                let before = used()?;
                let (images, what) = MuseImages::load(
                    &ctx,
                    &stream,
                    path,
                    &config,
                    runtime.max_image_patches,
                    width,
                )?;
                Device::synchronize(&stream)?;
                tracing::info!(
                    "device {device_ordinal} muse-glimmer {what}, {:.0} MiB by the device's count",
                    mib(used()?.saturating_sub(before)),
                );
                Some(images)
            }
            None => None,
        };
        let (on_card, in_host) = (runtime.vram_checkpoints, runtime.snapshot_slots.states);
        let buffers = Home::of_each(on_card, in_host)
            .map(|home| MuseCheckpoint::new(&stream, &model, home))
            .collect::<Result<_, _>>()?;
        let residents = Residents::new(
            Retention {
                interval: runtime.retention_interval,
                width: runtime.max_batch,
                ceiling: runtime.sequence_ceiling,
                in_place: Some(model.ring_slack()),
                snapshots: false,
            },
            buffers,
        );
        tracing::info!(
            "device {device_ordinal} muse-glimmer: weights {:.0} MiB, a pass of {width} rows \
             {:.0} MiB",
            mib(after_weights - at_start),
            mib(used()? - after_weights),
        );
        if on_card + in_host > 0 {
            tracing::info!(
                "device {device_ordinal} muse-glimmer: checkpoints of {:.1} MiB, {}, one every \
                 {} tokens",
                mib(model.checkpoint_halves() as u64 * 2),
                Home::describe(on_card, in_host),
                runtime.retention_interval.max(1),
            );
        }
        // Last, when what is left is known but for the sequences to come.
        let kept = model.keep_spare(
            &stream,
            runtime.max_batch,
            runtime.sequence_ceiling.max(1),
            dflash.as_ref(),
            runtime.mmproj.is_some(),
        )?;
        if kept > 0 {
            tracing::info!(
                "device {device_ordinal} muse-glimmer: matrices kept in binary16 too, for \
                 prompts: {:.0} MiB",
                mib(kept as u64),
            );
        }
        let eos = end_tokens(&file, runtime.stop_on_eos);
        let arena = SnapshotArena::new::<Device>(
            &ctx,
            &config,
            runtime.retention_interval.max(1),
            SnapshotArenaSize::NONE,
        )?;
        let vocab = config.vocab_size;
        let host_logits = HostRow::new(&stream, vocab as usize)?;
        Ok(Self {
            stream,
            model,
            pass,
            sequences: HashMap::with_capacity(runtime.max_batch * 4),
            host_logits,
            scratch: Vec::with_capacity(vocab as usize),
            pass_tokens: Vec::with_capacity(width.max(MAX_BATCHED_DECODES)),
            eos,
            vocab,
            arena,
            residents,
            dflash,
            dflash_drafts,
            draft_n_min: runtime.draft_n_min,
            draft_p_min: runtime.draft_p_min,
            dflash_batched: batched,
            draft_outs: (0..MAX_BATCHED_DECODES)
                .map(|_| Vec::with_capacity(MAX_VERIFY_ROWS))
                .collect(),
            vision,
        })
    }
}
