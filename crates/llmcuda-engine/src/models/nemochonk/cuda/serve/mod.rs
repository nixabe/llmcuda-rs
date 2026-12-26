//! The serving runtime for `nemochonk`: what a worker's device thread runs
//! for this architecture.
//!
//! Every token is chosen from a row of logits: on the device for a greedy
//! sequence, on the host for a sampled or constrained one, grammar applied
//! first.
//!
//! **Decode.** Sequences that decode beside each other share a pass, a row
//! each, up to four; more go four at a time (`together`). A row has the bits
//! it has alone, so a sequence's tokens do not depend on what else is served.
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
//! **Drafts.** With the publisher's MTP block
//! ([`NemoMtp`](super::NemoMtp)) a decode step runs a sequence's token and
//! what is drafted after it as the rows of one pass (`drafted`). Each row
//! chooses what it would have chosen by itself, so drafts change how many
//! tokens a step yields and never which. Two sequences that share a pass are
//! both drafted for in one pass of the block, a token each at most
//! (`together`). With three or four no row is left that is worth its time:
//! they decode undrafted, and the block goes over what it has missed, some 30
//! rows at a time, so that a sequence can draft again when the others are
//! done.
//!
//! What it does not do, each refused where it is asked for: other drafters,
//! decision requests, and the shared prefix tree's snapshots.

mod drafted;
mod images;
mod load;
mod runtime;
mod together;

pub use drafted::DRAFTS;
pub(crate) use load::NemoRuntime;

use crate::serving::runtime::RuntimeError;

fn refuse(what: &str) -> RuntimeError {
    RuntimeError::Model(
        llmcuda_model::nemochonk::ARCHITECTURE,
        format!("nemochonk does not serve {what}"),
    )
}
