//! What a card's device thread asks of the model it serves.

use std::sync::Arc;

use llmcuda_grammar::ToolConstraint;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};

use crate::cache::PrefixCache;
use crate::cache::snapshots::{SequenceSnapshot, SnapshotSlots};
use crate::image::SequenceImage;
use crate::sampling::SamplingParams;
use crate::serving::decision::DecisionSpans;
use crate::serving::runtime::{RuntimeError, RuntimeStep};

/// One card's loaded model and its live sequences.
///
/// The scheduler, the pager and the engine see a model only through this.
/// A request a model has no path for is refused by the default methods with
/// [`Self::refuse`]'s error.
pub(crate) trait ModelRuntime {
    /// The error for a request this model does not serve, `what` naming it.
    fn refuse(&self, what: &str) -> RuntimeError;

    /// How much room the pinned snapshot arena has left.
    fn slots(&self) -> SnapshotSlots;

    /// The prefixes only this card can resume, where the model keeps any:
    /// its ended sequences, for the router to ask about from its own thread.
    fn kept_here(&self) -> Option<Arc<dyn PrefixCache + Send + Sync>> {
        None
    }

    /// Admit a sequence. The count returned is how many of its prompt's
    /// tokens the runtime already had computed and will not run again.
    fn admit(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<u32, RuntimeError>;

    /// Admit a sequence whose prompt begins with what `snapshot` holds.
    /// Whether that was copied to the card, or was still there.
    fn admit_restored(
        &mut self,
        _req: NewRequest,
        _prompt: Vec<i32>,
        _images: Vec<SequenceImage>,
        _snapshot: Arc<SequenceSnapshot>,
        _sampling: SamplingParams,
        _constraint: Option<Box<ToolConstraint>>,
    ) -> Result<bool, RuntimeError> {
        Err(self.refuse("resuming from a snapshot"))
    }

    /// Admit a decision request: prefill only, scored by a decision head.
    fn admit_decision(
        &mut self,
        _req: NewRequest,
        _prompt: Vec<i32>,
        _images: Vec<SequenceImage>,
        _spans: DecisionSpans,
    ) -> Result<(), RuntimeError> {
        Err(self.refuse("decision requests"))
    }

    /// The rows of `image`, `[tokens][hidden]`, for a request that is not
    /// admitted yet: what its [`SequenceImage::rows`] is given, so that other
    /// sequences step between one image of a request and the next. `None`
    /// where the tower is there only while a request is admitted, which
    /// encodes them all.
    fn encode_image(&mut self, _image: &SequenceImage) -> Result<Option<Arc<[f32]>>, RuntimeError> {
        Ok(None)
    }

    /// Drop a sequence. Whether there was one.
    fn remove(&mut self, id: RequestId) -> bool;

    /// Run one scheduler step.
    ///
    /// A prompt piece that yields no token may still be running on the device
    /// when this returns; [`Self::settle`] waits for it.
    fn execute(&mut self, batch: BatchDescription) -> Result<RuntimeStep, RuntimeError>;

    /// Wait for the device to finish what it was given.
    fn settle(&self) -> Result<(), RuntimeError>;

    /// The most prompt steps to have with the device at once, for a model
    /// split over cards that each work on a step of their own: one for every
    /// card and one more, so that the first card has its next at hand. Zero,
    /// for a model on one card, counts none and waits for none.
    fn steps_ahead(&self) -> usize {
        0
    }

    /// Note how far the device's work goes now as mark `slot`, one of
    /// [`Self::steps_ahead`], in place of what was noted there before.
    fn mark(&mut self, _slot: usize) -> Result<(), RuntimeError> {
        Ok(())
    }

    /// Wait for the device to get as far as mark `slot` was noted at.
    fn reach(&self, _slot: usize) -> Result<(), RuntimeError> {
        Ok(())
    }

    /// A snapshot of a live sequence where it stands. The engine asks for
    /// none itself: what a step passes a boundary with is in its
    /// [`RuntimeStep::retained`].
    fn snapshot(&self, _id: RequestId) -> Result<Arc<SequenceSnapshot>, RuntimeError> {
        Err(self.refuse("snapshots"))
    }
}
