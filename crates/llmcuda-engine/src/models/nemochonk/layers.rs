//! What of the model is on which card, and what it takes there: the same
//! numbers for the server's plan and for the loader.

use core::ops::Range;

use llmcuda_cuda::kernels::nemo::CacheRow;
use llmcuda_gguf::GgufFile;
use llmcuda_model::{KvCacheType, LayerCosts, ModelConfig, NemoConfig, SplitMode, pace_layers};

use super::cuda::lent;

/// How the model lies on the cards of a worker.
pub(super) struct Lay {
    /// The layers of each card. Of a tensor split both have all of them, half
    /// of each.
    pub(super) ranges: Vec<Range<usize>>,
    pub(super) halves: bool,
    /// Bytes of each card's weights, the head's on the last.
    pub(super) weights: Vec<u64>,
    /// Bytes of what each of two cards has for the other's narrow passes, if
    /// there is room for it.
    pub(super) lent: Option<[u64; 2]>,
}

/// What a sequence takes of a card, but for what an MTP block keeps of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Takes {
    /// Bytes for each position it is made for: the caches of the layers that
    /// attend.
    pub position: u64,
    /// Bytes besides: the histories and states of the others.
    pub states: u64,
}

/// [`Takes`] of each card, in the order of the ranks, for a worker that holds
/// `positions` positions in all, the model of `file` split by `split` over
/// cards of `capacities` bytes.
pub fn sequence_takes(
    file: &GgufFile,
    config: &ModelConfig,
    split: SplitMode,
    positions: u64,
    capacities: &[u64],
) -> Result<Vec<Takes>, String> {
    Ok(Lay::new(file, config, split, positions, capacities)?.takes(config))
}

impl Lay {
    /// The model of `file` split by `split` over cards of `capacities` bytes,
    /// for a worker that holds `positions` positions in all.
    pub(super) fn new(
        file: &GgufFile,
        config: &ModelConfig,
        split: SplitMode,
        positions: u64,
        capacities: &[u64],
    ) -> Result<Self, String> {
        let nemo: &NemoConfig = config.get().expect("a nemochonk configuration");
        let halves = split == SplitMode::Tensor;
        if halves && capacities.len() != 2 {
            return Err(format!(
                "a tensor split of {} is over two cards, not {}: --split-cards 2",
                config.architecture,
                capacities.len()
            ));
        }
        let (layers, head) = weight_bytes(file, config, halves);
        let ranges = match halves {
            true => vec![0..layers.len(); 2],
            false => ranges(config, nemo, layers.clone(), head, positions, capacities),
        };
        let mut weights: Vec<u64> = ranges
            .iter()
            .map(|range| layers[range.clone()].iter().sum())
            .collect();
        *weights.last_mut().ok_or("a model on no card")? += head;
        let lent = match (&ranges[..], halves) {
            ([_, _], true) => Some(None),
            ([a, b], false) => Some(Some([a.clone(), b.clone()])),
            _ => None,
        };
        let lent = lent.map(|layers| lent::bytes_for(file, config, nemo, layers));
        let lent = lent.transpose().map_err(|why| why.to_string())?;
        let caches = |range: &Range<usize>| {
            let attends = range.clone().filter(|&l| nemo.is_attention(l as u32));
            attends.count() as u64 * position_bytes(config, nemo) * positions
        };
        let fits = |lent: &[u64; 2]| {
            let mut cards = ranges.iter().zip(&weights).zip(capacities).zip(lent);
            cards.all(|(((range, weights), capacity), lent)| {
                weights + caches(range) + lent + SPARE <= *capacity
            })
        };
        Ok(Self {
            lent: lent.filter(fits),
            ranges,
            halves,
            weights,
        })
    }

    /// What a sequence takes of each card. Two with half of every layer have
    /// all of the caches, and half of the recurrent heads.
    pub(super) fn takes(&self, config: &ModelConfig) -> Vec<Takes> {
        let nemo: &NemoConfig = config.get().expect("a nemochonk configuration");
        let takes = |range: &Range<usize>| {
            let attend = range.clone().filter(|&l| nemo.is_attention(l as u32));
            let attend = attend.count() as u64;
            let states = (range.len() as u64 - attend) * recurrent_bytes(config, nemo);
            Takes {
                position: attend * position_bytes(config, nemo),
                states: if self.halves { states / 2 } else { states },
            }
        };
        self.ranges.iter().map(takes).collect()
    }

    /// How many of the cards the vision tower is on, if it may be on
    /// `allowed`: both have a half of its blocks where they have one of every
    /// layer.
    pub(super) fn vision_cards(&self, allowed: usize) -> usize {
        match self.halves && allowed >= self.ranges.len() {
            true => self.ranges.len(),
            false => 1,
        }
    }
}

/// Whether two cards that divide every layer have half each of the tensor
/// `name` of one, which `attends` or not: of what the recurrence makes by
/// heads, and of every block's inner width.
fn is_halved(name: &str, attends: bool) -> bool {
    let name = name.trim_end_matches(".weight").trim_end_matches(".bias");
    match name {
        "attn_q" | "attn_k" | "attn_v" | "attn_gate" | "attn_output" => !attends,
        "ssm_alpha" | "ssm_beta" | "ssm_conv1d" | "ssm_dt" | "ssm_a" | "ssm_norm" => true,
        "ffn_up" | "ffn_down" | "ffn_up_shexp" | "ffn_down_shexp" => true,
        "ffn_up_exps" | "ffn_down_exps" => true,
        _ => false,
    }
}

/// Device bytes of a card's weights of each layer, of all or of half of it,
/// and of what follows the last, as the file has them. The token embedding is
/// on no card.
fn weight_bytes(file: &GgufFile, config: &ModelConfig, halves: bool) -> (Vec<u64>, u64) {
    let nemo: &NemoConfig = config.get().expect("a nemochonk configuration");
    let mut layers = vec![0; config.num_layers as usize];
    let mut head = 0;
    for tensor in file.tensors() {
        let name = tensor.name.as_str();
        let layer = name.strip_prefix("blk.").and_then(|rest| {
            let (layer, name) = rest.split_once('.')?;
            Some((layer.parse::<usize>().ok()?, name))
        });
        match layer {
            Some((l, name)) if l < layers.len() => {
                let two = halves && is_halved(name, nemo.is_attention(l as u32));
                layers[l] += tensor.n_bytes / if two { 2 } else { 1 };
            }
            // Not a layer of the trunk.
            Some(_) => {}
            None if name == "token_embd.weight" => {}
            None => head += tensor.n_bytes,
        }
    }
    (layers, head)
}

/// Bytes an attention layer keeps of a position: its key, its value and its
/// index key.
pub(super) fn position_bytes(config: &ModelConfig, nemo: &NemoConfig) -> u64 {
    let row = |cache| match cache {
        KvCacheType::F16 => CacheRow::F16.bytes(),
        KvCacheType::Q8_0 => CacheRow::Q8_0.bytes(),
    };
    let rows = row(config.kv_cache.k) + row(config.kv_cache.v);
    rows as u64 + 2 * u64::from(nemo.indexer_head_dim)
}

/// Bytes of a recurrent layer's convolution history and state.
fn recurrent_bytes(config: &ModelConfig, nemo: &NemoConfig) -> u64 {
    4 * u64::from(nemo.conv_elements(&config.gdn) + nemo.state_elements(&config.gdn))
}

/// What a card needs beside its layers and their caches: a pass's buffers,
/// the tower or the MTP block, what the driver takes.
const SPARE: u64 = 6 << 30;

/// The layers of each card of a worker that holds `positions` positions in
/// all: as many on each, since a pass takes about as long over any layer, or
/// as the cards' memory divides them if that is short.
fn ranges(
    config: &ModelConfig,
    nemo: &NemoConfig,
    mut layers: Vec<u64>,
    last: u64,
    positions: u64,
    capacities: &[u64],
) -> Vec<Range<usize>> {
    for (l, bytes) in layers.iter_mut().enumerate() {
        if nemo.is_attention(l as u32) {
            *bytes += position_bytes(config, nemo) * positions;
        }
    }
    let costs = LayerCosts {
        layers: &layers,
        first: 0,
        last,
    };
    pace_layers(costs, capacities, SPARE)
}
