//! What the runtime keeps of a sequence.

use std::sync::Arc;

use llmcuda_sched::request::RequestId;
use llmcuda_sched::spec::SelfSpeculator;
use smallvec::SmallVec;

use super::super::InklingState;
use super::super::device::Buffer;
use super::super::dspark::DSparkContext;
use super::policy::DraftPolicy;
use crate::cache::snapshots::SequenceSnapshot;
use crate::cache::trail::Trail;
use crate::sampling::picker::TokenPicker;

pub(super) struct Sequence {
    pub(super) state: InklingState,
    pub(super) prompt: Vec<i32>,
    pub(super) prefilled: usize,
    /// The token the next decode step consumes: the last one emitted.
    pub(super) next_token: Option<i32>,
    pub(super) emitted: u32,
    pub(super) max_output: u32,
    pub(super) picker: TokenPicker,
    pub(super) trail: Trail,
    /// Resumed from a snapshot of its whole prompt: the first output token
    /// is the snapshot's, emitted on the first grant.
    pub(super) first_from_snapshot: bool,
    /// Proposes tokens from what this sequence has seen, when the server
    /// speculates.
    pub(super) spec: Option<SelfSpeculator>,
    /// The trained drafter's picture of this sequence, when the server
    /// drafts with one.
    pub(super) dspark: Option<DSparkContext>,
    /// With a drafter context: the tokens emitted, which with the prompt
    /// are what its positions were made from.
    pub(super) emitted_tokens: Vec<i32>,
    /// What the trained drafter's blocks have been worth on this sequence.
    pub(super) policy: DraftPolicy,
    /// Decode steps taken, tokens drafted for them and drafts kept.
    pub(super) steps: u32,
    pub(super) drafted: u32,
    pub(super) accepted: u32,
    /// Seconds the drafter took for this sequence, its passes waited for.
    pub(super) draft_seconds: f64,
    /// The tokens drafted for the step in flight.
    pub(super) draft: Vec<i32>,
    /// The prompt's image spans, in order: first position, rows, and the
    /// first row of `image_rows` that holds them.
    pub(super) images: SmallVec<[(usize, usize, usize); 2]>,
    /// Every image's rows from the vision tower, encoded at admission.
    pub(super) image_rows: Option<Buffer<f32>>,
}

impl Sequence {
    /// What drafting did for this sequence, as it leaves.
    pub(super) fn log_drafts(&self, id: RequestId) {
        if self.drafted > 0 {
            tracing::debug!(
                "request {id:?}: {} tokens in {} steps, {} of {} drafted tokens kept, \
                 {:.1} ms a step drafting",
                self.emitted,
                self.steps,
                self.accepted,
                self.drafted,
                1e3 * self.draft_seconds / f64::from(self.steps.max(1)),
            );
        }
    }
}

/// Snapshots a step took, by request.
pub(super) type Retained = SmallVec<[(RequestId, Arc<SequenceSnapshot>); 8]>;
