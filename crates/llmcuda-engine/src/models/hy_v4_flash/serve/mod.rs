//! The serving runtime for `hy_v4_flash`, on one card or on several that
//! share the model.
//!
//! It answers what every runtime does — admit, remove, execute a scheduler
//! step — and nothing above it sees how many cards there are: the worker's
//! device thread has this runtime, and the runtime's
//! [`HyModel`](super::cuda::HyModel) has a thread a card.
//!
//! What it does not do, each refused where it is asked for: images,
//! drafting, decision requests, and the shared prefix tree's snapshots.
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
//! **Prefix reuse**, as `muse_glimmer`'s: a sequence that ends stays on the
//! cards with checkpoints of its sliding layers' windows
//! ([`HyCheckpoint`](super::cuda::HyCheckpoint)), and a request whose prompt
//! begins as it did goes on from the furthest point the two share that can
//! be restored. The caches that grow never leave the cards.

mod load;
mod runtime;

pub(crate) use load::HyFlashRuntime;
