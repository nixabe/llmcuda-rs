//! What is kept of the sequences an engine has run, so that a later request
//! need not compute it again.
//!
//! Two traits say what a model has to offer:
//!
//! - `SequenceSave`: how a sequence's state is saved at a position and put
//!   back there. What a save holds is the model's choice. `muse-glimmer`
//!   and `qwen4exp` save what they carry from one position to the next and
//!   leave the caches on the device (`residents`); the Qwen3.6 family and
//!   `inkling2_loop` save the caches too, into the pinned arena, where any
//!   card can read them (`trail`).
//! - `PrefixCache`: how much of a prompt a cache holds, and where a
//!   request can resume it. Both kinds of cache answer it.
//!
//! Neither is called inside a pass.

pub mod buffer;
pub(crate) mod pinned;
pub(crate) mod prefix;
pub(crate) mod residents;
pub(crate) mod shared;
pub mod snapshots;
pub(crate) mod trail;

use llmcuda_cache::radix::BlockHash;

use crate::image::ImagePlacement;

/// A sequence saved at one position.
pub(crate) trait Saved {
    /// How many tokens the sequence had consumed.
    fn position(&self) -> usize;
}

/// A sequence's state on a device, which can be saved and put back.
pub(crate) trait SequenceSave {
    /// What a save is copied with: the stream, and the model where the
    /// state does not describe itself.
    type With<'a>: Copy;
    /// What a save fills. Made beforehand and written over, so that saving
    /// allocates nothing.
    type Saved: Saved;
    type Error;

    /// How many tokens the state has consumed.
    fn position(&self) -> usize;

    /// The most it can.
    fn max_seq(&self) -> usize;

    /// Save the state at its position into `into`.
    fn save(&self, with: Self::With<'_>, into: &mut Self::Saved) -> Result<(), Self::Error>;

    /// Go to the position `from` was saved at: from a save of this state,
    /// or of one that held the same tokens up to that position.
    fn restore(&mut self, with: Self::With<'_>, from: &Self::Saved) -> Result<(), Self::Error>;

    /// Go back to `position` without a save. An error past what the state
    /// still covers, which for most models is anything.
    fn go_back(&mut self, with: Self::With<'_>, position: usize) -> Result<(), Self::Error>;
}

/// A prompt, as a cache looks it up.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Prompt<'a> {
    pub tokens: &'a [i32],
    /// Where its images are.
    pub images: &'a [ImagePlacement],
    /// The names of its complete blocks, for a cache that files by them:
    /// the shared tree. Empty where only a card's own sequences are asked.
    pub blocks: &'a [BlockHash],
}

/// How much of a prompt a cache holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Held {
    /// Positions of the prompt the cache has computed before.
    pub matched: usize,
    /// Where a request for it resumes: how many of those positions need not
    /// be computed again. Zero when nothing there can be restored.
    pub resume: usize,
}

/// A cache of prefixes.
pub(crate) trait PrefixCache {
    /// How much of `prompt` this holds, for a request that needs `full`
    /// positions in all. Not a use: asking about a prompt keeps nothing.
    fn held(&self, prompt: Prompt<'_>, full: usize) -> Held;
}
