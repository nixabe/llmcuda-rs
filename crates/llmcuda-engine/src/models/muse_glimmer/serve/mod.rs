//! The serving runtime for `muse-glimmer`: what a worker's device thread
//! runs in place of `Qwen35MoeRuntime` for this architecture.
//!
//! It answers the same commands — admit, remove, execute a scheduler step —
//! and returns the same step record, so the scheduler, the pager and the
//! engine above it are unchanged. Every token is chosen from a row of
//! logits: on the device for a greedy sequence, on the host for a sampled
//! or constrained one, grammar applied first.
//!
//! What it does not do, each refused where it is asked for: the shared
//! prefix tree's snapshots, decision requests, and drafting other than by a
//! DFlash2 drafter.
//!
//! **Images**, and video on CUDA, with `--mmproj` (`MuseImages`, the
//! forward's own): a request's images and frame pairs are encoded before its
//! admission, or with an encoder on demand at it, into rows it holds, and
//! each prefill piece takes them in
//! place of the placeholder tokens' embeddings. The positions are plain
//! (llama.cpp's `MTMD_POS_TYPE_NORMAL` for this model). A kept
//! sequence is resumed only as far as its images are the request's
//! (`cache::residents`).
//!
//! **Decode.** A step advances its sequences together, one row each of one
//! pass ([`MusePass::decode`](super::MusePass::decode)), so the weights are read once a step; past
//! [`MAX_BATCHED_DECODES`](super::MAX_BATCHED_DECODES) a step runs in groups of that many. A row's
//! arithmetic does not depend on the rows beside it, so a request generates
//! the tokens it generates alone.
//!
//! **Drafting**, with a DFlash2 drafter (`--spec-type spec-dflash`,
//! [`MuseDflash2`](super::dflash2::MuseDflash2)): a sequence that decodes alone drafts. The drafter
//! proposes a block after the sequence's token, and the token and the
//! block are one verify pass ([`MusePass::verify`](super::MusePass::verify)) — the decode step's
//! arithmetic, a row a position — whose rows are kept for as long as each
//! row's choice is the draft the next was fed; the rows past those are
//! taken back. Every kept row is the row a decode step would have made, so
//! a request generates the tokens it generates without a drafter, bit for
//! bit. Sequences that decode together do not draft: a verify pass of
//! their rows on the GEMV costs more than plain decoding saves, past three
//! rows (`docs/BENCHMARKS.md`). They step as one decode pass, tapped, so
//! that each drafter context goes on. Every pass taps the trunk's residual
//! stream for the drafters' contexts, and a prompt's last window is tapped
//! as it is prefilled.
//!
//! **Batched drafting** (`--spec-draft-batched`): every decoding sequence
//! drafts, the blocks in one drafter pass ([`MuseDflash2::draft_many`](super::dflash2::MuseDflash2::draft_many)),
//! and the trunk checks every sequence's token and drafts in one pass on
//! the integer tensor cores ([`MusePass::verify_many`](super::MusePass::verify_many)), up to
//! [`MAX_VERIFY_ROWS`](super::MAX_VERIFY_ROWS) rows. That product gives a row the same bits
//! whatever rows are beside it, so a request generates the same tokens at
//! any concurrency; but it sums in another order than the GEMV, so they
//! are not plain decoding's where two tokens nearly tie.
//!
//! **Prefix reuse**, by `qwen4exp`'s route (`qwen4::serve`). A sequence that
//! ends stays on the device, a resident, with host copies of its rings'
//! window at the retention boundaries it passed ([`MuseCheckpoint`](super::MuseCheckpoint)); a
//! request whose prompt begins as that sequence did takes the caches over
//! and starts at the furthest point the two share that the runtime can
//! restore: a checkpoint, or — within the rings' slack past the shared
//! prefix — the sequence's own rings as they stand, which is a
//! conversation's next turn when it repeats the last one whole. The linear
//! caches never leave the device. The sequence's drafter context is kept and
//! taken over with them, back to the same point if it still reaches behind
//! it. It is per runtime, so with several workers a request finds its prefix
//! only on the worker that served it.
//!
//! Nothing is allocated per step: one pass's scratch is made at load, and a
//! sequence's caches at its admission. A prefill piece never crosses a
//! retention boundary.

mod admission;
mod drafter;
mod load;
mod sequence;
mod step;

pub(crate) use load::MuseGlimmerRuntime;
