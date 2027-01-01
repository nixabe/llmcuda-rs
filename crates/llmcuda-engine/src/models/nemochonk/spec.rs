//! What the server asks of it before it is loaded.

use core::ops::Range;
use std::path::Path;

use llmcuda_gguf::GgufFile;
use llmcuda_model::{DeviceBackend, ModelConfig, NemoConfig, PixtralConfig, nemochonk};

use super::cuda::vision::{NemoVision, Share};
use super::cuda::{Joints, NemoMtp, NemoPass, UNREAD_ROWS};
use super::input::PixtralImages;
use super::layers::{self, Lay};
use crate::device::cuda::library::MIN_ROWS;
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

    /// Each card's layers with their caches and states, and in place of the
    /// generic allowance the forward's own scratch. The first card has the
    /// vision tower, which works in that, and the last the head and the MTP
    /// block. Of a tensor split each has half of every layer and all of the
    /// caches, and half of the tower's blocks if it may be on both.
    fn plan_cards(
        &self,
        config: &ModelConfig,
        options: &ServingOptions,
        capacities: &[u64],
        whole: VramPlan,
    ) -> Result<Vec<VramPlan>, String> {
        let nemo: &NemoConfig = config.get().expect("a nemochonk configuration");
        let file = open(&options.model)?;
        let positions = u64::from(options.total_context);
        let lay = Lay::new(&file, config, options.split, positions, capacities)?;
        let (ranges, halves) = (&lay.ranges, lay.halves);
        let towers = Share::all(lay.vision_cards(whole.vision_cards));
        let tower = towers.map(|share| plan_tower(config, options, share));
        let tower: Vec<_> = tower.collect::<Result<_, _>>()?;
        let drafter = match options.mtp_file() {
            Some(path) => Some(NemoMtp::bytes_for(&open(path)?)),
            None => None,
        };
        let count = ranges.len();
        let plan = |(card, range): (usize, &Range<usize>)| {
            let (first, last) = (card == 0, card + 1 == count);
            let mut plan = whole.clone();
            plan.vision_noted = true;
            let attend = range.clone().filter(|&l| nemo.is_attention(l as u32));
            let attend = attend.count() as u64;
            let states = (range.len() as u64 - attend) * recurrent_bytes(config, nemo);
            let states = if halves { states / 2 } else { states };
            let caches = positions * layers::position_bytes(config, nemo);
            let budget = &mut plan.budget;
            budget.weights_bytes = lay.weights[card];
            budget.kv_pool_bytes = attend * caches;
            budget.gdn_state_bytes = options.slots() * states;
            let tower = tower.get(card).and_then(Option::as_ref);
            let least = tower.map_or(0, |t| t.scratch);
            let pass = NemoPass::bytes_for(
                config,
                nemo,
                options.prefill_chunk,
                (positions / options.slots()) as usize,
                SHADER_MODULES,
                (least, halves),
            );
            let pass = pass.map_err(|why| why.to_string())? as u64;
            // What the card before leaves its streams in, or the other its
            // part of a sum.
            let streams = u64::from(nemo.streams) * u64::from(config.hidden_size);
            let inbox = match (halves, first) {
                (true, _) => Joints::bytes_for(options.prefill_chunk, config.hidden_size as usize),
                (false, true) => 0,
                (false, false) => 4 * streams * options.prefill_chunk as u64,
            };
            budget.compute_buffer_bytes = pass + inbox;
            plan.checkpoint_bytes = states;
            if count > 1 {
                plan.notes.push(format!(
                    "card {card}           {}layers {}-{}, {:.2} GiB of weights, {:.2} GiB of \
                     caches",
                    if halves { "half of " } else { "" },
                    range.start,
                    range.end - 1,
                    gib(plan.budget.weights_bytes),
                    gib(plan.budget.kv_pool_bytes),
                ));
            }
            if let Some(lent) = lay.lent {
                let what = match (halves, first) {
                    (true, true) => "some of the head's rows",
                    (true, false) => "room for those rows from the other card",
                    (false, _) => "some of the other card's rows",
                };
                plan.budget.weights_bytes += lent[card];
                plan.notes.push(format!(
                    "shared passes    {:.2} GiB for passes of a few tokens: {what}",
                    gib(lent[card])
                ));
            }
            if let Some(tower) = tower {
                plan.budget.weights_bytes += tower.here;
                plan.notes.push(tower.note.clone());
            }
            if let Some(block) = drafter {
                // Every card takes its own states back, and the last has the
                // block, its cache and the trunk's rows it has not read.
                let unread = 4 * UNREAD_ROWS as u64 * u64::from(config.hidden_size);
                let (block, caches, unread) = if last {
                    (block, caches, unread)
                } else {
                    (0, 0, 0)
                };
                let kept = NemoPass::drafts_bytes((states / 4) as usize) as u64;
                let kept = kept + unread * options.slots();
                plan.checkpoint_bytes += unread;
                plan.budget.weights_bytes += block;
                plan.budget.kv_pool_bytes += caches;
                plan.budget.compute_buffer_bytes += kept;
                plan.notes.push(match last {
                    true => format!(
                        "drafter          {:.2} GiB MTP block, {:.2} GiB of its cache, {:.2} GiB \
                         to take drafts back",
                        gib(block),
                        gib(caches),
                        gib(kept)
                    ),
                    false => format!("drafter          {:.2} GiB to take drafts back", gib(kept)),
                });
            }
            if options.prefill_chunk >= MIN_ROWS {
                plan.notes.push(
                    "left over        for the dense weights in binary16 too, which prompts read \
                     faster, all but 2 GiB; what a longer request needs of it they give back"
                        .to_owned(),
                );
            }
            let keys = positions * attend * 2 * u64::from(nemo.indexer_head_dim);
            plan.notes.push(format!(
                "pass scratch     {:.2} GiB, indexer keys {:.2} GiB",
                gib(pass + inbox),
                gib(keys)
            ));
            Ok(plan)
        };
        ranges.iter().enumerate().map(plan).collect()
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

/// Bytes of a recurrent layer's convolution history and state.
fn recurrent_bytes(config: &ModelConfig, nemo: &NemoConfig) -> u64 {
    4 * u64::from(nemo.conv_elements(&config.gdn) + nemo.state_elements(&config.gdn))
}

/// What the vision tower takes of its card.
struct Tower {
    /// Its weights there.
    here: u64,
    /// The scratch its encodes need.
    scratch: usize,
    note: String,
}

fn plan_tower(
    config: &ModelConfig,
    options: &ServingOptions,
    share: Share,
) -> Result<Option<Tower>, String> {
    let Some(path) = &options.mmproj else {
        return Ok(None);
    };
    let file = open(path)?;
    let cfg = PixtralConfig::from_gguf(&file, config.hidden_size).map_err(|e| e.to_string())?;
    let cells = options.image_max_tokens as usize;
    let bytes = NemoVision::bytes_for(&file, &cfg, cells, share).map_err(|e| e.to_string())?;
    let host = if options.vision_on_demand {
        bytes.blocks as u64
    } else {
        0
    };
    let here = bytes.weights as u64 - host;
    let (what, whole) = if share.of > 1 {
        ("of half of the tower", ", half of the tower,")
    } else {
        ("of the tower", " tower")
    };
    let note = if options.vision_on_demand {
        format!(
            "vision           {:.2} GiB {what} on the device; {:.2} GiB in locked host memory, \
             through the pass's scratch as an image is encoded",
            gib(here),
            gib(host)
        )
    } else {
        format!(
            "vision           {:.2} GiB{whole} on the device; it works in the pass's scratch",
            gib(here)
        )
    };
    Ok(Some(Tower {
        here,
        scratch: bytes.scratch[usize::from(options.vision_on_demand)],
        note,
    }))
}
