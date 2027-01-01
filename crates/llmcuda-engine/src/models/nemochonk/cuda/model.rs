//! The model's weights on the device.

use std::sync::Arc;

use cudarc::driver::CudaSlice;
use llmcuda_cuda::kernels::hgemm::HgemmKernels;
use llmcuda_cuda::kernels::moe_low::{LowExperts, LowFormats};
use llmcuda_cuda::kernels::muse::MuseKernels;
use llmcuda_cuda::kernels::nemo::{NemoKernels, StreamWrite};
use llmcuda_model::{ModelConfig, NemoConfig};

use super::embed::Embeddings;
use super::weights::Matrix;

/// What a block reads: a weight a stream, and the norm after.
pub(super) struct Read {
    pub(super) weight: [f32; 3],
    pub(super) norm: CudaSlice<f32>,
}

/// A layer norm's weight and bias.
pub(super) struct LayerNorm {
    pub(super) weight: CudaSlice<f32>,
    pub(super) bias: CudaSlice<f32>,
}

/// A recurrent layer's mixer.
pub(super) struct Recurrent {
    pub(super) q: Matrix,
    pub(super) k: Matrix,
    pub(super) v: Matrix,
    pub(super) gate: Matrix,
    pub(super) out: Matrix,
    pub(super) alpha: Matrix,
    pub(super) beta: Matrix,
    pub(super) conv: CudaSlice<f32>,
    pub(super) dt: CudaSlice<f32>,
    pub(super) a: CudaSlice<f32>,
    pub(super) norm: CudaSlice<f32>,
}

/// An attention layer's mixer and its indexer.
pub(super) struct Attention {
    pub(super) q: Matrix,
    pub(super) k: Matrix,
    pub(super) v: Matrix,
    pub(super) out: Matrix,
    pub(super) index_k: Matrix,
    pub(super) index_k_norm: LayerNorm,
    pub(super) index_q: Matrix,
    pub(super) index_q_norm: LayerNorm,
    pub(super) index_weight: Matrix,
}

pub(super) enum Mixer {
    Recurrent(Box<Recurrent>),
    Attention(Box<Attention>),
}

impl Mixer {
    /// Whether something reads the mixer's input in fp32: a matrix, or the
    /// norm before the indexer's queries.
    pub(super) fn reads_fp32(&self) -> bool {
        matches!(self, Self::Attention(_)) || self.reads_all_fp32()
    }

    /// Whether a card that has half of the layer reads every row of a wide
    /// pass in fp32, and not its own alone.
    pub(super) fn reads_all_fp32(&self) -> bool {
        let of_all = match self {
            Self::Recurrent(w) => &[&w.q, &w.k, &w.v, &w.gate, &w.alpha, &w.beta][..],
            Self::Attention(w) => &[&w.k, &w.v, &w.index_k],
        };
        of_all.iter().any(|m| m.in_fp32())
    }
}

/// The routed experts and what is around them.
pub(super) struct Experts {
    /// Reads the streams as they are before the layer's mixer.
    pub(super) read: Read,
    pub(super) router: Matrix,
    pub(super) bias: CudaSlice<f32>,
    pub(super) narrow: Matrix,
    /// The experts' stacks, packed for [`NemoModel::experts`].
    pub(super) up: CudaSlice<u8>,
    pub(super) down: CudaSlice<u8>,
    pub(super) formats: LowFormats,
    pub(super) norm: CudaSlice<f32>,
    pub(super) widen: Matrix,
}

/// A feed-forward block: an ungated MLP, which beside routed experts is
/// the shared one.
pub(super) struct FeedForward {
    pub(super) read: Read,
    pub(super) up: Matrix,
    pub(super) down: Matrix,
    pub(super) experts: Option<Experts>,
    pub(super) write: StreamWrite,
}

pub(super) struct Layer {
    pub(super) read: Read,
    pub(super) mixer: Mixer,
    pub(super) write: StreamWrite,
    pub(super) ffn: Option<FeedForward>,
}

impl Layer {
    pub(super) fn experts(&self) -> Option<&Experts> {
        self.ffn.as_ref().and_then(|f| f.experts.as_ref())
    }
}

/// What follows the last layer.
pub(super) struct Head {
    pub(super) read: Read,
    pub(super) output: Matrix,
}

/// The model's weights on one device, and the kernels that run it: all of
/// them, or those of some layers one after another where several devices have
/// one model.
pub struct NemoModel {
    pub(super) config: ModelConfig,
    pub(super) nemo: NemoConfig,
    pub(super) nemo_kernels: NemoKernels,
    pub(super) muse_kernels: MuseKernels,
    pub(super) hgemm: HgemmKernels,
    pub(super) experts: LowExperts,
    pub(super) codebooks: CudaSlice<u64>,
    /// The one table of every device's part: the first reads the tokens'
    /// embeddings, and the last those its MTP block takes.
    pub(super) embed: Arc<Embeddings>,
    /// Which of the model's layers the first of `layers` is.
    pub(super) first: usize,
    pub(super) layers: Vec<Layer>,
    /// With the last of them.
    pub(super) head: Option<Head>,
    /// What the head reads, on a card that has half of the layers and not the
    /// head: of a wide pass each has the streams of some rows.
    pub(super) last: Option<Read>,
    /// Which half of every layer is here, of two cards that divide them.
    pub(super) half: Option<usize>,
}

impl NemoModel {
    /// The configuration the file describes.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Vocabulary rows of the head.
    pub fn vocab(&self) -> usize {
        self.config.vocab_size as usize
    }

    pub(super) fn hidden(&self) -> usize {
        self.config.hidden_size as usize
    }

    /// Whether the model's last layer is here.
    pub(super) fn has_end(&self) -> bool {
        self.head.is_some() || self.last.is_some()
    }

    /// Recurrent heads here.
    pub(super) fn heads(&self) -> usize {
        let all = self.config.gdn.qk_heads as usize;
        if self.half.is_some() { all / 2 } else { all }
    }

    /// The most positions an attention row reads.
    pub(super) fn budget(&self) -> usize {
        self.nemo.sparse_budget as usize
    }

    /// Whether layer `l` of those here attends.
    pub(super) fn attends(&self, l: usize) -> bool {
        self.nemo.is_attention((self.first + l) as u32)
    }

    /// The embedding of `token`, appended to `out`.
    pub fn embedding(&self, token: u32, out: &mut Vec<f32>) {
        self.embed.read(token, out);
    }
}
