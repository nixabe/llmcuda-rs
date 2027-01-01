//! The runtime, and loading a model onto its device.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::GgufFile;
use llmcuda_model::{KvCacheType, ModelConfig, NemoConfig, PixtralConfig};
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::super::NemoError;
use super::super::super::layers::Lay;
use super::super::vision::NemoVision;
use super::super::{HostRow, NemoCards, NemoModel, NemoPass, NemoSave, NemoSequence};
use super::drafted::Drafting;
use super::images::ImageRows;
use super::refuse;
use crate::cache::buffer::Home;
use crate::cache::residents::{Residents, Retention};
use crate::cache::snapshots::{SnapshotArena, SnapshotArenaSize};
use crate::drafting::DraftTally;
use crate::drafting::length::Lengths;
use crate::image::ImagePlacement;
use crate::sampling::picker::{Output, TokenPicker, end_tokens};
use crate::serving::runtime::{RuntimeConfig, RuntimeError};

/// What the runtime keeps of a live sequence.
pub(super) struct Sequence {
    pub(super) state: NemoSequence,
    /// The prompt, then every decoded token the state has consumed.
    pub(super) tokens: Vec<i32>,
    pub(super) prompt_len: usize,
    pub(super) prefilled: usize,
    pub(super) output: Output,
    pub(super) picker: TokenPicker,
    /// Where this sequence can be resumed, ascending.
    pub(super) checkpoints: Vec<NemoSave>,
    /// Where the prompt's images are, and the rows of those still unread.
    pub(super) images: Vec<ImagePlacement>,
    pub(super) image_rows: ImageRows,
    /// How long this text's drafts are worth being, and what they did.
    pub(super) lengths: Lengths,
    pub(super) tally: DraftTally,
}

/// A worker's `nemochonk` model, its passes, and live sequences.
pub(crate) struct NemoRuntime {
    pub(super) cards: NemoCards,
    pub(super) tower: Option<NemoVision>,
    pub(super) drafting: Option<Drafting>,
    pub(super) sequences: HashMap<RequestId, Sequence>,
    pub(super) host_logits: HostRow,
    pub(super) scratch: Vec<(f32, u32)>,
    pub(super) pass_tokens: Vec<u32>,
    pub(super) eos: SmallVec<[i32; 2]>,
    pub(super) vocab: u32,
    /// How a sequence's keys and values are held.
    pub(super) cache: KvCacheType,
    /// Holds nothing: this runtime publishes no snapshots.
    pub(super) arena: SnapshotArena,
    /// Ended sequences a request may resume.
    pub(super) residents: Residents<NemoSequence>,
}

/// What each card has had taken, step by step.
struct Meter<'a> {
    streams: &'a [Arc<CudaStream>],
    used: Vec<u64>,
}

impl<'a> Meter<'a> {
    fn new(streams: &'a [Arc<CudaStream>]) -> Result<Self, RuntimeError> {
        let mut meter = Self {
            streams,
            used: vec![0; streams.len()],
        };
        meter.taken()?;
        Ok(meter)
    }

    /// MiB since this was last asked, a card each.
    fn taken(&mut self) -> Result<String, RuntimeError> {
        let mut said = Vec::with_capacity(self.used.len());
        for (stream, used) in self.streams.iter().zip(&mut self.used) {
            Cuda::synchronize(stream)?;
            let memory = Cuda::memory_info(Cuda::stream_device(stream))?;
            let now = memory.total - memory.free;
            // Another process may free some meanwhile.
            said.push(format!("{:.0}", mib(now.saturating_sub(*used))));
            *used = now;
        }
        Ok(said.join(" + "))
    }
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 20) as f64
}

impl NemoRuntime {
    pub(crate) fn load(
        model_path: &Path,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        if runtime.prefill_chunk == 0 {
            return Err(RuntimeError::ZeroPrefillChunk);
        }
        if runtime.max_batch == 0 {
            return Err(RuntimeError::ZeroBatchWidth);
        }
        let mtp = match &runtime.mtp_gguf {
            Some(path) if runtime.mtp_drafts > 0 => Some(path),
            _ => None,
        };
        let others = runtime.spec.is_some() || runtime.dflash.is_some();
        if others || mtp.is_some() != (runtime.mtp_drafts > 0) {
            return Err(refuse("drafts but those of its MTP block's file"));
        }
        if config.kv_cache.k != config.kv_cache.v {
            return Err(refuse("keys and values in two formats"));
        }
        let devices = &runtime.devices;
        let open = |&ordinal: &usize| Ok(Cuda::default_stream(&Cuda::open(ordinal)?));
        let streams = devices.ordinals().iter().map(open);
        let streams: Vec<Arc<CudaStream>> = streams.collect::<Result<_, RuntimeError>>()?;
        let mut meter = Meter::new(&streams)?;
        let file = GgufFile::open(model_path)?;
        let capacities = streams.iter().map(|stream| {
            let memory = Cuda::memory_info(Cuda::stream_device(stream))?;
            Ok(memory.total)
        });
        let capacities: Vec<u64> = capacities.collect::<Result<_, RuntimeError>>()?;
        let ceiling = runtime.sequence_ceiling.max(1);
        let positions = ceiling as u64 * runtime.max_batch as u64;
        let lay = Lay::new(&file, &config, devices.split(), positions, &capacities);
        let lay = lay.map_err(NemoError)?;
        let models = match (&streams[..], lay.halves) {
            ([first, second], true) => {
                NemoModel::load_halves(&[Arc::clone(first), Arc::clone(second)], &file)?
            }
            _ => NemoModel::load_over(&streams, &file, &lay.ranges)?,
        };
        let weights = meter.taken()?;
        if devices.count() > 1 {
            let of = if lay.halves { "half of " } else { "" };
            for (ordinal, range) in devices.ordinals().iter().zip(&lay.ranges) {
                let (start, end) = (range.start, range.end - 1);
                tracing::info!("{devices}: {of}layers {start}-{end} on device {ordinal}");
            }
        }
        let first = &streams[0];
        let tower = match &runtime.mmproj {
            Some(path) => {
                let on_demand = config
                    .get::<NemoConfig>()
                    .is_some_and(|n| n.vision_on_demand);
                let file = GgufFile::open(path)?;
                let cfg = PixtralConfig::from_gguf(&file, config.hidden_size)
                    .map_err(|why| RuntimeError::Vision(why.to_string()))?;
                let cells = runtime.max_image_patches.div_ceil(4);
                // Its rows enter by the first card; two with half of every
                // layer may have half of every block too.
                let on = &streams[..lay.vision_cards(runtime.vision_cards)];
                let tower = NemoVision::load(on, &file, &cfg, cells, on_demand)?;
                tracing::info!(
                    "{devices} vision tower: images of up to {cells} tokens, {} MiB on the card{}",
                    meter.taken()?,
                    if on_demand {
                        ", its blocks in host memory"
                    } else {
                        ""
                    }
                );
                Some(tower)
            }
            None => None,
        };
        let mut parts = Vec::with_capacity(models.len());
        for (stream, model) in streams.iter().zip(models) {
            // The tower works in the scratch of the cards it is on.
            let tower = tower.as_ref().filter(|t| parts.len() < t.cards());
            let beside = tower.map_or(0, NemoVision::scratch_bytes);
            let width = runtime.prefill_chunk;
            let mut pass = NemoPass::beside(stream, &model, width, ceiling, beside)?;
            if mtp.is_some() {
                pass = pass.with_drafts(stream, &model)?;
            }
            parts.push((Arc::clone(stream), model, pass));
        }
        let mut cards = NemoCards::new(parts)?;
        let passes = meter.taken()?;
        if lay.lent.is_some() && cards.share(&file)? {
            tracing::info!(
                "{devices} both cards work on a pass of a few tokens, {} MiB",
                meter.taken()?
            );
        }
        let drafting = match mtp {
            Some(path) => {
                let drafting = Drafting::load(path, &cards, &runtime)?;
                tracing::info!(
                    "{devices} nemochonk drafts with its MTP block, {} MiB",
                    meter.taken()?
                );
                Some(drafting)
            }
            None => None,
        };
        let (on_card, in_host) = (runtime.vram_checkpoints, runtime.snapshot_slots.states);
        let buffers = Home::of_each(on_card, in_host)
            .map(|home| NemoSave::new(&cards, home, drafting.is_some()))
            .collect::<Result<_, _>>()?;
        let residents = Residents::new(
            Retention {
                interval: runtime.retention_interval,
                width: runtime.max_batch,
                ceiling: runtime.sequence_ceiling,
                in_place: Some(0),
                snapshots: false,
            },
            buffers,
        );
        tracing::info!(
            "{devices} nemochonk: weights {weights} MiB, passes of {} rows {passes} MiB; \
             checkpoints of {:.1} MiB, {}, one every {} tokens",
            cards.width(),
            mib(NemoSave::bytes(&cards, drafting.is_some())),
            Home::describe(on_card, in_host),
            runtime.retention_interval.max(1),
        );
        // Last, when what is left is known but for the sequences to come. What
        // those take beyond a share each, the weights kept make way for.
        let each = cards.sequence_bytes(ceiling, config.kv_cache.k, drafting.is_some());
        cards.keep_spare(each.iter().map(|bytes| bytes * runtime.max_batch))?;
        tracing::info!(
            "{devices} dense weights kept in binary16 too, for prompts: {} MiB",
            meter.taken()?
        );
        let eos = end_tokens(&file, runtime.stop_on_eos);
        let arena = SnapshotArena::new::<Cuda>(
            Cuda::stream_device(first),
            &config,
            runtime.retention_interval.max(1),
            SnapshotArenaSize::NONE,
        )?;
        let vocab = config.vocab_size;
        Ok(Self {
            host_logits: cards.host_row()?,
            pass_tokens: Vec::with_capacity(cards.width()),
            cards,
            tower,
            drafting,
            sequences: HashMap::with_capacity(runtime.max_batch * 4),
            scratch: Vec::with_capacity(vocab as usize),
            eos,
            vocab,
            cache: config.kv_cache.k,
            arena,
            residents,
        })
    }
}
