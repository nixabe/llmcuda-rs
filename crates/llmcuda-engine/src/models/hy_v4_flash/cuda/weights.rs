//! The weights on one card, by the launch that reads them.

use std::ops::Range;

use cudarc::driver::CudaSlice;
use llmcuda_cuda::kernels::hy4::HeadStack;
use llmcuda_cuda::kernels::hy4_trunk::{Dense, Floats, Gate};
use llmcuda_cuda::kernels::moe_low::LowFormats;

/// A layer on one card. What is a part of the layer's under a tensor split
/// ([`Share`](super::Share)) says so.
pub(super) struct LayerWeights {
    pub engram: Option<EngramWeights>,
    /// How the attention block reads the streams, and what its output is
    /// normalized by before it is written to them.
    pub attn_gate: Gate,
    pub attn_norm: CudaSlice<f32>,
    pub attn_post_norm: CudaSlice<f32>,
    pub attn: AttnWeights,
    /// The same of the feed-forward block.
    pub ffn_gate: Gate,
    pub ffn_norm: CudaSlice<f32>,
    pub ffn_post_norm: CudaSlice<f32>,
    pub ffn: FfnWeights,
}

/// The n-gram embedding's projection and its gates.
pub(super) struct EngramWeights {
    /// Which of the hashing layers it is.
    pub module: usize,
    pub row_norm: CudaSlice<f32>,
    /// Rows of the table to a key a stream and the value they share.
    pub key_value: Dense,
    pub bias: CudaSlice<f32>,
    pub gate: CudaSlice<f32>,
    pub value_scale: CudaSlice<f32>,
    pub stream_scale: CudaSlice<f32>,
}

pub(super) struct AttnWeights {
    /// Whether it reads a window of the sequence or what its indexer picks.
    pub sliding: bool,
    pub q_a: Dense,
    pub q_a_norm: CudaSlice<f32>,
    pub kv_a: Dense,
    pub kv_norm: CudaSlice<f32>,
    /// Its heads' rows.
    pub gate: Dense,
    pub q_b: Dense,
    pub k_b: HeadStack,
    pub v_b: HeadStack,
    pub sinks: CudaSlice<f32>,
    /// Its heads' columns.
    pub out: Dense,
    pub indexer: Option<IndexerWeights>,
}

/// A sparse layer's indexer, whole on every card.
pub(super) struct IndexerWeights {
    pub k: Dense,
    pub q_b: Dense,
    /// `[heads][hidden]`.
    pub head_weights: Floats,
    /// The key side's small tensors end to end
    /// ([`llmcuda_cuda::kernels::hy4::IndexerWeights`]).
    pub keys: CudaSlice<f32>,
}

/// A feed-forward block: a SwiGLU, with routed experts or alone.
pub(super) struct FfnWeights {
    /// This card's channels of the SwiGLU.
    pub width: usize,
    /// Their gate rows, then their up rows.
    pub gate_up: Dense,
    /// The last product, its columns the SwiGLU's down projection followed
    /// by the routed experts' way back to the hidden width.
    pub down: Dense,
    pub routed: Option<RoutedWeights>,
}

pub(super) struct RoutedWeights {
    /// `[experts][hidden]`.
    pub router: Floats,
    pub bias: CudaSlice<f32>,
    /// The hidden width to the experts' latent one.
    pub into_latent: Dense,
    pub formats: LowFormats,
    pub gate: CudaSlice<u8>,
    pub up: CudaSlice<u8>,
    pub down: CudaSlice<u8>,
}

/// What follows the last layer.
pub(super) struct HeadWeights {
    pub gate: Gate,
    pub norm: CudaSlice<f32>,
    /// This card's tokens, and their rows as the file has them, bf16.
    pub vocab: Range<usize>,
    pub output: CudaSlice<u8>,
}

fn gate_bytes(gate: &Gate) -> usize {
    4 * (gate.mix.len() + gate.base.len() + gate.scale.len())
}

impl LayerWeights {
    /// Whether one of the matrices of floats is in fp32, whose products are
    /// the GEMV's at any width.
    pub fn has_fp32_matrix(&self) -> bool {
        let head_weights = self.attn.indexer.as_ref().map(|ix| &ix.head_weights);
        let router = self.ffn.routed.as_ref().map(|r| &r.router);
        let mut both = head_weights.into_iter().chain(router);
        both.any(|w| matches!(w, Floats::Full(_)))
    }

    /// The matrices a pass multiplies its rows by, but for the attention's
    /// and the experts'.
    pub fn products(&self) -> impl Iterator<Item = &Dense> {
        let (a, f) = (&self.attn, &self.ffn);
        let indexer = a.indexer.as_ref().map(|ix| [&ix.k, &ix.q_b]);
        [
            &a.q_a, &a.kv_a, &a.gate, &a.q_b, &a.out, &f.gate_up, &f.down,
        ]
        .into_iter()
        .chain(indexer.into_iter().flatten())
        .chain(self.engram.as_ref().map(|e| &e.key_value))
        .chain(f.routed.as_ref().map(|r| &r.into_latent))
    }

    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        let a = &self.attn;
        let norms = [
            &self.attn_norm,
            &self.attn_post_norm,
            &self.ffn_norm,
            &self.ffn_post_norm,
            &a.q_a_norm,
            &a.kv_norm,
            &a.sinks,
        ];
        let mut bytes: usize = norms.iter().map(|n| 4 * n.len()).sum();
        bytes += gate_bytes(&self.attn_gate) + gate_bytes(&self.ffn_gate);
        let dense = [&a.q_a, &a.kv_a, &a.gate, &a.q_b, &a.out];
        bytes += dense.iter().map(|d| d.bytes()).sum::<usize>();
        bytes += a.k_b.bytes() + a.v_b.bytes();
        if let Some(ix) = &a.indexer {
            bytes += ix.k.bytes() + ix.q_b.bytes() + ix.head_weights.bytes() + 4 * ix.keys.len();
        }
        if let Some(e) = &self.engram {
            let small = [
                &e.row_norm,
                &e.bias,
                &e.gate,
                &e.value_scale,
                &e.stream_scale,
            ];
            bytes += e.key_value.bytes() + small.iter().map(|s| 4 * s.len()).sum::<usize>();
        }
        bytes += self.ffn.gate_up.bytes() + self.ffn.down.bytes();
        if let Some(r) = &self.ffn.routed {
            bytes += r.router.bytes() + 4 * r.bias.len() + r.into_latent.bytes();
            bytes += r.gate.len() + r.up.len() + r.down.len();
        }
        bytes
    }
}

impl HeadWeights {
    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        gate_bytes(&self.gate) + 4 * self.norm.len() + self.output.len()
    }
}
