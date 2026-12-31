//! The serving runtime for `qwen4exp`: what a worker's device thread runs in
//! place of `Qwen35MoeRuntime` for this architecture.
//!
//! It answers the same commands — admit, remove, execute a scheduler step —
//! and returns the same step record, so the scheduler, the pager and the
//! engine above it are unchanged. Every token is chosen on the host from a
//! row of logits, greedy or sampled, grammar applied first.
//!
//! What it does not do, each refused where it is asked for: decision
//! requests, and drafting by anything but the model's own MTP block.
//!
//! The runtime is shared by both builds' forwards (`qwen4exp/cuda` and
//! `qwen4exp/hip`). What differs between them is the shape of the
//! passes it holds, which each forward names: [`SERVING_PASS_ROWS`],
//! [`MAX_BATCHED_DECODES`], [`SERVING_GROUP_PASSES`], how a grant is cut
//! ([`super::next_piece`]) and which pass runs a piece
//! ([`Qwen4Pass::takes`]).
//!
//! **Decode.** A step advances its sequences together, one row each of one
//! pass ([`Qwen4Pass::run_batch`]), so the weights are read once a step, on
//! a forward that has batched passes (the CUDA build's). A pass is prebuilt
//! for every count up to [`MAX_BATCHED_DECODES`]; past that a step runs in
//! groups of that many. The rows of such a pass take the arithmetic a
//! one-row pass takes, so a request generates the tokens it generates
//! alone. A sequence the MTP block drafts for, or one with images, steps
//! alone: a batched row neither feeds the block nor takes an image
//! sequence's rotary positions.
//!
//! **MTP drafting** (`cuda/mtp.rs`, and `hip/mtp.rs` on the HIP build;
//! the window is the widest pass that fits, [`window_rows`]). A decode step
//! of a sequence the block has every row of runs the block as a chain from
//! the trunk's last residual, a draft a link; then the trunk over the last
//! token and the drafts as one pass, every row's logits kept; then the
//! sequence's own choice at each row, grammar and sampler and all, for as
//! long as it is the draft that row was fed next. The tokens emitted are
//! the trunk's choices, never the block's. If every row was kept the block
//! is given them; if not the state goes back to what it was before the
//! pass and the kept rows are run again, which is the cost of a miss.
//!
//! **Images**: a request's are encoded by the Qwen3.6 family's tower
//! (`tower.rs`), before its admission or, with a tower on demand, at it.
//! The rows of those it has still to read are given to its sequence, whose
//! forward reads them and every image's positions (`cuda/images.rs`, and `hip/images.rs`
//! on the HIP build). Such a sequence steps alone.
//!
//! **Prefix reuse.** A sequence that ends stays on the device, a
//! [`Resident`](crate::cache::residents::Resident). Given an arena with room
//! for whole snapshots, every sequence also files one at each retention
//! boundary it passes (`share.rs`), which any card resumes: this one from its
//! own caches and the snapshot's state where it still has a sequence of the
//! same tokens, another from the snapshot whole. Without, a sequence keeps
//! host copies of its recurrent state at those boundaries
//! ([`Qwen4Checkpoint`]), and a request whose prompt begins as it did takes
//! the state over and starts at the last such boundary the two share: found
//! only on the worker that served it.
//!
//! Nothing is allocated per step. The prefill passes are prebuilt: on the
//! CUDA build one of [`SERVING_PASS_ROWS`] rows, which runs any piece of 64
//! rows or more, and one at every power of two under that; on the HIP build
//! one at every power of two up to [`SERVING_PASS_ROWS`], the widest run
//! in groups of up to [`SERVING_GROUP_PASSES`]. A piece never crosses a
//! retention boundary.

mod admission;
mod drafter;
mod load;
mod sequence;
mod step;

pub(crate) use load::Qwen4ExpRuntime;
