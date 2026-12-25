//! What of the model is on which card, and what it takes there: the same
//! numbers for the server's plan and for the loader.

use std::ops::Range;

use llmcuda_gguf::GgufFile;
use llmcuda_model::{Hy4Config, LayerCosts, ModelConfig, SplitMode, hy4, pace_layers};

use super::cuda::Share;

/// Tensors a tensor split divides among its cards; every other is on each.
const DIVIDED: [&str; 14] = [
    "attn_gate.weight",
    "attn_q_b.weight",
    "attn_k_b.weight",
    "attn_v_b.weight",
    "attn_output.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
];

/// Device bytes of each layer's weights, and of what follows the last, on a
/// card with one of `parts` parts of each: as the file has them, which is
/// how they are uploaded. The token embedding and the n-gram table are on
/// no card.
pub(super) fn weight_bytes(file: &GgufFile, config: &ModelConfig, parts: u64) -> (Vec<u64>, u64) {
    let mut layers = vec![0; config.num_layers as usize];
    let mut head = 0;
    for tensor in file.tensors() {
        let name = tensor.name.as_str();
        if ["token_embd.weight", hy4::ENGRAM_TABLE].contains(&name) {
            continue;
        }
        let of_layer = name.strip_prefix("blk.").and_then(|rest| {
            let (layer, name) = rest.split_once('.')?;
            Some((layer.parse::<usize>().ok()?, name))
        });
        let divided = match of_layer {
            Some((_, name)) => DIVIDED.contains(&name),
            None => name == "output.weight",
        };
        let bytes = match divided {
            true => tensor.n_bytes.div_ceil(parts),
            false => tensor.n_bytes,
        };
        match of_layer {
            Some((layer, _)) if layer < layers.len() => layers[layer] += bytes,
            Some(_) => {}
            None => head += bytes,
        }
    }
    (layers, head)
}

/// What a card of a layer split needs beside its layers and their caches: a
/// pass's buffers, the drafter, what the driver takes.
const SPARE: u64 = 6 << 30;

/// The layers of each card of a layer split, for a worker that holds
/// `positions` positions in all: as many on each, since a pass takes about
/// as long over any layer, or as the cards' memory divides them if that is
/// short.
pub fn layer_ranges(
    file: &GgufFile,
    config: &ModelConfig,
    positions: u64,
    capacities: &[u64],
) -> Vec<Range<usize>> {
    let (mut layers, head) = weight_bytes(file, config, 1);
    let hy: &Hy4Config = config.get().expect("an hy_v4_flash configuration");
    let sparse = hy.sparse_bytes_per_token(config, config.kv_cache.k);
    for (layer, bytes) in layers.iter_mut().enumerate() {
        if !hy.is_sliding(layer as u32) {
            *bytes += sparse * positions;
        }
    }
    let costs = LayerCosts {
        layers: &layers,
        first: 0,
        last: head,
    };
    pace_layers(costs, capacities, SPARE)
}

/// What each card has of the model, split over them by `mode`.
pub(super) fn shares(
    file: &GgufFile,
    config: &ModelConfig,
    mode: SplitMode,
    positions: u64,
    capacities: &[u64],
) -> Vec<Share> {
    let ranges = match mode {
        SplitMode::Layer => layer_ranges(file, config, positions, capacities),
        SplitMode::None | SplitMode::Tensor => {
            vec![0..config.num_layers as usize; capacities.len()]
        }
    };
    let share = |rank| Share::new(mode, rank, &ranges);
    (0..capacities.len()).map(share).collect()
}
