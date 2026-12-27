//! Which layers are on which card, and what they take there: the same
//! numbers for the server's plan and for the loader.

use core::ops::Range;

use llmcuda_cuda::kernels::nemo::CacheRow;
use llmcuda_gguf::GgufFile;
use llmcuda_model::{KvCacheType, LayerCosts, ModelConfig, NemoConfig, pace_layers};

/// Device bytes of each layer's weights, and of what follows the last, as
/// the file has them. The token embedding is on no card.
pub(super) fn weight_bytes(file: &GgufFile, config: &ModelConfig) -> (Vec<u64>, u64) {
    let mut layers = vec![0; config.num_layers as usize];
    let mut head = 0;
    for tensor in file.tensors() {
        let name = tensor.name.as_str();
        let layer = name.strip_prefix("blk.").and_then(|rest| {
            let (layer, _) = rest.split_once('.')?;
            layer.parse::<usize>().ok()
        });
        match layer.map(|l| layers.get_mut(l)) {
            Some(Some(layer)) => *layer += tensor.n_bytes,
            // Not a layer of the trunk.
            Some(None) => {}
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

/// What a card needs beside its layers and their caches: a pass's buffers,
/// the tower or the MTP block, what the driver takes.
const SPARE: u64 = 6 << 30;

/// The layers of each card of a worker that holds `positions` positions in
/// all: as many on each, since a pass takes about as long over any layer, or
/// as the cards' memory divides them if that is short.
pub(super) fn ranges(
    file: &GgufFile,
    config: &ModelConfig,
    positions: u64,
    capacities: &[u64],
) -> Vec<Range<usize>> {
    let nemo: &NemoConfig = config.get().expect("a nemochonk configuration");
    let (mut layers, last) = weight_bytes(file, config);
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
