//! The serving runtime for `inkling2_loop`: what a worker's device thread
//! runs in place of `Qwen35MoeRuntime` for this architecture.
//!
//! It answers the same commands — admit, remove, execute a scheduler step —
//! and returns the same step record, so the scheduler, the pager and the
//! engine above it are unchanged: prefix snapshots are retained and resumed
//! as there, images are encoded before admission and their rows stand in the
//! prompt, and the n-gram drafters are verified in the decode step itself.
//! It has no decision requests and no trained drafter. Every token is chosen
//! on the host from a row of logits, greedy or sampled, grammar applied
//! first.
//!
//! Nothing is allocated per step. Prefill passes are prebuilt at every power
//! of two up to the chunk, so a grant of any length is a handful of exact
//! passes — and any cut of a prompt into passes is the same bits
//! (`inkling_forward.rs`). Decode steps are prebuilt at every width.

mod admission;
mod drafter;
mod load;
mod policy;
mod sequence;
mod step;
#[cfg(test)]
mod tests;

pub(crate) use load::Inkling2LoopRuntime;
#[cfg(test)]
use policy::{BlockCosts, DraftPolicy, Line, StepCosts};
