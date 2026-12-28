//! The sizes a pass's memory follows from: the configuration's, known
//! before the weights are read.

use llmcuda_cuda::kernels::moe_low::LowShape;
use llmcuda_cuda::kernels::nemo::{
    DELTA_KEY, DELTA_STEPS, DELTA_VALUE, HEAD_DIM, INDEX_DIM, INDEX_HEADS, Q_HEADS,
};
use llmcuda_model::{ModelConfig, NemoConfig};

use super::{Res, err};

#[derive(Clone, Copy)]
pub(super) struct Dims {
    pub(super) hidden: usize,
    /// Recurrent heads.
    pub(super) heads: usize,
    /// The most positions an attention row reads.
    pub(super) budget: usize,
    pub(super) vocab: usize,
    /// The routed experts, which read and write the latent space.
    pub(super) experts: LowShape,
    /// Inner widths of the dense blocks and of the shared expert.
    pub(super) dense: usize,
    pub(super) shared: usize,
}

impl Dims {
    pub(super) fn new(c: &ModelConfig, nemo: &NemoConfig) -> Res<Self> {
        let moe = c.moe().ok_or_else(|| err("no expert configuration"))?;
        let intermediate = moe.expert_intermediate as usize;
        Ok(Self {
            hidden: c.hidden_size as usize,
            heads: c.gdn.qk_heads as usize,
            budget: nemo.sparse_budget as usize,
            vocab: c.vocab_size as usize,
            experts: LowShape {
                hidden: nemo.latent as usize,
                intermediate,
                output: nemo.latent as usize,
                num_experts: moe.num_experts as usize,
                top_k: moe.experts_per_token as usize,
            },
            dense: nemo.dense_intermediate as usize,
            shared: moe.shared_experts as usize * intermediate,
        })
    }

    /// The same for each of two cards that divide every layer: half of the
    /// recurrent heads, and of the inner width of every block.
    pub(super) fn halved(&self) -> Res<Self> {
        let mut dims = *self;
        let halves = [
            &mut dims.heads,
            &mut dims.experts.intermediate,
            &mut dims.dense,
            &mut dims.shared,
        ];
        for width in halves {
            if !width.is_multiple_of(2) {
                return Err(err(format!("{width} heads or activations in two")));
            }
            *width /= 2;
        }
        Ok(dims)
    }

    /// `[rows][k]` of every matrix a wide pass contracts with on the
    /// tensor cores, but the head and the experts; the last is the MTP
    /// block's own.
    pub(super) fn matrices(&self) -> impl Iterator<Item = (usize, usize)> {
        let (n, h, latent) = (self.hidden, self.heads, self.experts.hidden);
        let read_out = [h * DELTA_VALUE, Q_HEADS * HEAD_DIM];
        let from_hidden = [
            h * DELTA_KEY,
            h * DELTA_STEPS * DELTA_KEY,
            h * DELTA_STEPS * DELTA_VALUE,
            h * DELTA_VALUE,
            h,
            h * DELTA_STEPS,
            Q_HEADS * HEAD_DIM,
            HEAD_DIM,
            INDEX_DIM,
            INDEX_HEADS * INDEX_DIM,
            self.dense,
            self.shared,
            latent,
        ];
        let to_hidden = [self.dense, self.shared, latent];
        let down = read_out.into_iter().chain(to_hidden).map(move |k| (n, k));
        let all = from_hidden.map(|rows| (rows, n)).into_iter().chain(down);
        all.chain([(n, n)])
    }
}
