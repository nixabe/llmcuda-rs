//! The buffers a request works in.

use cudarc::driver::CudaSlice;

use super::weights::Buf;

/// Workspace bounds, fixed at load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecisionLimits {
    /// Longest prompt the head will read.
    pub max_positions: usize,
    /// Most questions in one request.
    pub max_questions: usize,
    /// Most options across all questions of one request.
    pub max_options: usize,
}

/// Preallocated activations, sized by [`DecisionLimits`].
pub(super) struct Workspace {
    /// i32 request metadata: question spans, option spans, the last-position
    /// span and the prompt's token ids (see the `META_*` offsets).
    pub(super) meta: CudaSlice<i32>,
    pub(super) meta_ptr: u64,
    /// `[positions]` (mean, rstd) of the hidden states.
    pub(super) hstats: Buf,
    /// `[positions][width]`.
    pub(super) memory: Buf,
    /// `[positions]` (mean, rstd) of the memory rows.
    pub(super) mstats: Buf,
    /// `[positions][2 * width]`: one layer's keys then values.
    pub(super) kv: Buf,
    /// `[questions][hidden]` span means of the normed hidden state.
    pub(super) qmean: Buf,
    /// `[options][2 * hidden]`: context span mean, then lexical mean.
    pub(super) optin: Buf,
    /// `[hidden]`: the normed last position.
    pub(super) global: Buf,
    /// `[options][width]`: the routed option vectors.
    pub(super) opts: Buf,
    /// `[max(options, questions)]` (mean, rstd).
    pub(super) rstats: Buf,
    /// Attention queries (and the self-attention's keys and values).
    pub(super) qbuf: Buf,
    /// `[max(options, questions)][width]` attention output.
    pub(super) attn: Buf,
    /// Feed-forward hidden, later the scorer's features.
    pub(super) up: Buf,
    /// `[questions][2 * width]`: `proj_question` then `proj_option_question`.
    pub(super) qproj: Buf,
    /// `[width]`.
    pub(super) gproj: Buf,
    /// `[questions][width]`.
    pub(super) fields: Buf,
    /// `[questions][width]`, after `field_norm`.
    pub(super) fieldn: Buf,
    /// `[options][width]`, after `option_norm`.
    pub(super) optn: Buf,
    /// `[options][width]`, the scorer's GELU output.
    pub(super) scorer_h: Buf,
    /// `[options]` summary softmax weights.
    pub(super) weights: Buf,
    /// `[options][2]` (prior, cosine).
    pub(super) aux: Buf,
    /// `[options]`.
    pub(super) scores: CudaSlice<f32>,
    pub(super) scores_ptr: u64,
    pub(super) split: Buf,
    pub(super) split_capacity: usize,
    pub(super) attn_part: Buf,
    pub(super) attn_capacity: usize,
}

/// Elements of split-K partials kept for small-M projections.
pub(super) const SPLIT_SCRATCH: usize = 1 << 20;

/// Query-split rows of attention partials kept for long-key attention.
pub(super) const ATTN_SPLIT_ROWS: usize = 4096;

/// i32 offset of the question spans (`[max_questions][start, end, type]`).
pub(super) const META_QUESTIONS: usize = 0;

/// i32 offset of the option spans (`[max_options][start, end, question]`).
pub(super) const fn meta_options_at(l: DecisionLimits) -> usize {
    META_QUESTIONS + 3 * l.max_questions
}

/// i32 offset of the last-position span (`[start, end]`).
pub(super) const fn meta_global_at(l: DecisionLimits) -> usize {
    meta_options_at(l) + 3 * l.max_options
}

/// i32 offset of the token ids (`[max_positions]`).
pub(super) const fn meta_tokens_at(l: DecisionLimits) -> usize {
    meta_global_at(l) + 2
}

pub(super) const fn meta_len(l: DecisionLimits) -> usize {
    meta_tokens_at(l) + l.max_positions
}
