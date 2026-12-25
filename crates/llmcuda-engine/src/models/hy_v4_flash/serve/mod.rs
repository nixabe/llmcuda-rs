//! The serving runtime for `hy_v4_flash`, on one card or on several that
//! share the model.
//!
//! It answers what every runtime does — admit, remove, execute a scheduler
//! step — and nothing above it sees how many cards there are: the worker's
//! device thread has this runtime, and the runtime's
//! [`HyModel`](super::cuda::HyModel) has a thread a card.
//!
//! What it does not do, each refused where it is asked for: video, drafts
//! but those of its published drafter, decision requests, and the shared
//! prefix tree's snapshots.
//!
//! **Prefill.** A prompt's piece is submitted and not waited for, so under a
//! layer split its pieces follow one another through the cards. A piece ends
//! at a retention boundary and never crosses one.
//!
//! **Decode.** A step advances its sequences together, a row each of one
//! pass, up to [`MAX_SEQUENCES`](super::cuda::MAX_SEQUENCES) at a time. A
//! row's arithmetic does not depend on the rows beside it, so a request
//! generates the tokens it generates alone.
//!
//! **Drafts.** With a [`dfly`](super::cuda::dfly) file, a sequence that
//! decodes alone runs its token and what is drafted after it as the rows of
//! one pass (`drafted`). Each row chooses what it would have chosen by
//! itself, so drafts change how many tokens a step yields and never which.
//! Sequences beside one another decode without.
//!
//! **Images**, with a projector file, are encoded when their request is
//! admitted, on the first card, and wait in host memory for the prompt's
//! pieces to read them (`images`). Those that a kept sequence has read
//! already are not encoded again.
//!
//! **Prefix reuse**, as `muse_glimmer`'s: a sequence that ends stays on the
//! cards with checkpoints of its sliding layers' windows
//! ([`HyCheckpoint`](super::cuda::HyCheckpoint)), and a request whose prompt
//! begins as it did, its images included, goes on from the furthest point the two share that can
//! be restored. The caches that grow never leave the cards.

mod drafted;
mod images;
mod length;
mod load;
mod runtime;

pub use length::{Costs, Lengths, Step};
pub(crate) use load::HyFlashRuntime;
