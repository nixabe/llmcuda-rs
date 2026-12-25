//! The serving runtime for `nemochonk`: what a worker's device thread runs
//! for this architecture.
//!
//! Every token is chosen from a row of logits: on the device for a greedy
//! sequence, on the host for a sampled or constrained one, grammar applied
//! first.
//!
//! **Decode.** A step runs its sequences one after another, a pass of one
//! row each: this forward's passes are one sequence's. A sequence's tokens
//! do not depend on what else is served.
//!
//! **Prefix reuse.** A sequence that ends stays on the device, a resident,
//! with copies of its recurrent states at the retention boundaries it
//! passed ([`NemoCheckpoint`](super::NemoCheckpoint)). A request whose
//! prompt begins as that sequence did takes the caches over and starts at
//! the furthest checkpoint inside what the two share, or at the resident's
//! own end where it shares it whole.
//!
//! Nothing is allocated per step: a pass's scratch is made at load, and a
//! sequence's caches at its admission. A prefill piece never crosses a
//! retention boundary.
//!
//! **Images** are encoded when their request is admitted (`images`), those
//! a resumed sequence has read left out: a kept sequence is taken over only
//! as far as its pictures are the request's.
//!
//! What it does not do, each refused where it is asked for: drafting,
//! decision requests, and the shared prefix tree's snapshots.

mod images;
mod load;
mod runtime;

pub(crate) use load::NemoRuntime;
