//! `muse-glimmer` (Muse Glimmer 1.5) on the HIP backend: the weights, a
//! sequence's caches, and the passes that advance it.
//!
//! The same model, state and pass as the CUDA forward beside it
//! (`muse_glimmer/cuda`), with the same API, so that the serving runtime above both
//! (`muse_glimmer/serve`) runs unchanged on either. The arithmetic is the same
//! model's — `llmcuda_kernels::muse` is the reference both are held to —
//! but not the same bits: what differs is what the layers launch.
//!
//! **Products.** Every matrix stays in the file's own block layout and is
//! one `gq` product in its own format, the quants that fit a 16 GiB card
//! mixing IQ2_S, IQ3_XXS, IQ3_S and the K formats within a layer, so only
//! the attention's input projections are stacked at load, those of one
//! format that are neighbours. A pass of `MMA_MIN_COLUMNS` rows or more
//! contracts on the wave matrix multiply over its activations rounded to
//! binary16 (`GqKernels::matmul_mma`); a narrower one — a decode step — on
//! llama.cpp's integer vector dots over q8_1 activations
//! (`GqKernels::matmul_q8`). An input's copy is made once for all of its
//! products: the four attention projections of a layer read one, and so do
//! the feed-forward's gate and up.
//!
//! **Attention** is `gq::GqMuse`'s: a row is a query at its own position
//! against its own sequence's caches, which a table of device addresses
//! names, so a decode step's rows are any sequences', and a prefill piece's
//! rows are one sequence's. A row's keys are cut into spans by its position
//! alone ([`DECODE_SPANS`], [`prefill_spans`]), so its attention does not
//! depend on the rows beside it.
//!
//! **Caches.** As the CUDA forward's: a sliding layer's ring of
//! `MuseConfig::ring_rows` binary16 slots, a full layer's linear cache of
//! the sequence's whole length — binary16, or with [`MuseModel::set_kv_cache`]
//! q8_0 (136 bytes a head a position, 53% of binary16's), which is what lets
//! a quarter-million positions fit beside the weights on one card. The rings
//! stay binary16 whatever the full layers' format.
//!
//! **Memory.** The token embedding is read from the file's mapping and
//! dequantized on the host, a row a position: 0.7 GiB that never reaches
//! the card. Every other tensor is uploaded as the file holds it.
//!
//! **A row's bits are its own.** A decode row's attention reads its own
//! caches in spans cut by its own position, and a product of up to
//! [`MAX_VERIFY_ROWS`] rows gives each the bits it has alone, in the
//! formats the wide vector-dot product reads (`gq_wide.h`: Q4_K, Q5_K,
//! IQ3_XXS and IQ3_S, all of UD-IQ3_M). So a sequence decoded beside others
//! is the sequence decoded alone, and one drafted by DFlash2 ([`dflash2`])
//! the plain one (`tests/hip_muse_steps.rs`). A file with matrices in other
//! formats keeps neither: their dots contract one column with more waves
//! than several, and drafted and plain may part at a near-tie. A prefill
//! piece of `MMA_MIN_COLUMNS` rows is another arithmetic in any file.
//!
//! Nothing is allocated on a pass: the scratch is made with the pass, a
//! sequence's caches at its admission.

mod decode;
pub mod dflash2;
#[path = "../host_row.rs"]
mod host_row;
pub(crate) mod images;
mod layers;
mod model;
mod pass;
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
pub use pass::{
    DECODE_SPANS, MAX_BATCHED_DECODES, MAX_VERIFY_ROWS, MusePass, SERVING_PASS_ROWS, Tap,
    prefill_spans,
};
pub use state::{MuseCheckpoint, MuseState};
use weights::{Copied, Input, Mat, matrix, product, product_to, stacked};

use super::{MuseError, Res, err};
use crate::device::hip as device;
pub use crate::stage_profile::Profile;
