//! `muse-glimmer` (Muse Glimmer 1.5) on one CUDA device: the weights, a
//! sequence's caches, and the passes that advance it.
//!
//! The model is dense and attention-only: three sliding-window layers in
//! four (window 2048, rotary) and a full-attention layer in four (no
//! position embedding), each with a sigmoid output gate on attention and
//! sandwich norms around both branches; the embedding is normalized, and
//! the logits are scaled and soft-capped. `docs/MODEL.md` has the delta from
//! the Qwen family. The CPU reference is `llmcuda_kernels::muse`, and
//! `tests/muse_forward.rs` gates this forward against llama.cpp's.
//!
//! **Caches.** A sequence holds, a full layer, a linear key and value cache
//! of its whole length, and, a sliding layer, a ring of
//! [`MuseConfig::ring_rows`](llmcuda_model::muse::MuseConfig::ring_rows) slots: the window and the widest pass, so the
//! rows a pass appends never overwrite a key one of its own rows reads.
//! Nothing else is carried from a position to the next, so a
//! [`MuseCheckpoint`] — what resuming at a position needs — is the rings'
//! last window and nothing of the linear caches, whose later rows are
//! simply written again.
//!
//! **Passes.** One [`MusePass`] holds the scratch of the widest prefill
//! piece ([`SERVING_PASS_ROWS`]) and of the widest decode batch
//! ([`MAX_BATCHED_DECODES`]); every kernel takes its row count, so nothing
//! is built per width. A prefill piece is one sequence's rows, its
//! contractions on the fp16 tensor-core GEMM over the matrices' bytes. A
//! decode step is one row a sequence, its contractions on the integer
//! GEMV, whose result for a row does not depend on the rows beside it — so
//! a request generates the same tokens batched as alone.
//!
//! **Formats.** A matrix is Q4_K as the file stores it or IQ4_XS, its
//! indices put in sequence order at load (`Matrix`); the matrices stacked
//! into one share a format. The embedding is Q4_K.
//!
//! Nothing is allocated on a pass: a sequence's caches at admission, and
//! decode attention's split workspace there too when the sequence is
//! deeper than any before it ([`MusePass::reserve`]).

mod decode;
pub mod dflash2;
#[path = "../host_row.rs"]
mod host_row;
pub(crate) mod images;
mod kept;
mod model;
mod pass;
#[cfg(test)]
mod pass_tests;
mod prefill;
#[path = "../save.rs"]
mod save;
#[path = "../serve/mod.rs"]
pub mod serve;
mod state;
pub mod vision;
mod weights;

pub use host_row::HostRow;
pub use model::MuseModel;
pub use pass::{EmbedRows, MAX_BATCHED_DECODES, MAX_VERIFY_ROWS, MusePass, SERVING_PASS_ROWS, Tap};
pub use state::{MuseCheckpoint, MuseState};
use weights::{f32_tensor, q4k_stack};

use super::{MuseError, Res, err};
use crate::device::cuda as device;
