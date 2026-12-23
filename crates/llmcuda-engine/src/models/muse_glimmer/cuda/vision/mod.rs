//! Muse Glimmer 1.5's perception encoder on the device: preprocessed images
//! and video frame pairs to the rows the language model takes in place of
//! token embeddings.
//!
//! The reference, and the encoder's provenance in llama.cpp, is
//! [`llmcuda_kernels::muse_vision`]. This is that pipeline over
//! [`VisionKernels`](llmcuda_cuda::kernels::vision::VisionKernels), with binary16 weights and activations. What the
//! reference does by moving rows, this does by choosing where rows sit, at
//! load and per image:
//!
//! - **Row order.** The blocks see their rows window by window, and the
//!   mask of a windowed block is block-diagonal over windows, so each window
//!   is a contiguous run of rows and a windowed block is plain attention
//!   within each run. Positions are explicit, so the order inside a window
//!   is free: rows go token cell by token cell, a cell's patches
//!   consecutive (2×2 for an image, 4×4 for a frame pair).
//! - **Pixel shuffle.** A token is then four consecutive rows read as one;
//!   the reference's channel-outer concatenation (`c * 4 + s`) is a
//!   permutation of `mm.0`'s columns, made at load.
//! - **Video pool.** A pair's 2×2 average pool precedes `mm.0` with nothing
//!   between, and both are linear: it is folded into a second copy of
//!   `mm.0` that reads a token's sixteen rows, each pooled group's four
//!   columns a quarter of the one they replace. That copy is 4× the
//!   first's size (201 MB), and is built only for a tower that takes video.
//! - **Rotary layout.** As in [`crate::models::inkling2_loop::cuda::vision`]: llama.cpp rotates
//!   adjacent pairs, x in the first half of a head and y in the second;
//!   `vision_rope_qk` rotates `(j, j + head_dim / 2)`, so the query and key
//!   rows are permuted to match.
//! - **Residual scale.** The last block's feed-forward output reaches
//!   about 156,000 and its residual 194,000 on every capture here, past
//!   binary16's 65,504. Every LayerNorm that reads the residual is
//!   scale-invariant once its epsilon scales with the variance, so the
//!   stream is carried at [`RESIDUAL_SCALE`]: the pre-norm's affine and
//!   each block's output and feed-forward projections are scaled at load,
//!   and those norms take `eps * scale²`. Exact in real arithmetic; it moves
//!   the peak to about 12,000. The feed-forward's own intermediate, which a
//!   scale cannot reach past its GELU, peaks at 6,136.
//! - **Two temporal kernels.** An image is one frame seen by both patch
//!   convolutions: their sum is one matrix, made at load. A pair's frames
//!   take one each, the second accumulated onto the first.
//!
//! The encoder's tokens come out in window order and are copied to raster
//! order, a run at a time.
//!
//! One instance per worker, every buffer allocated at construction for
//! `max_patches`; encoding allocates nothing on the device. Built with
//! [`MuseVisionForward::on_demand`], the weights stay converted on the host
//! and the device holds them only from an encode to the next
//! [`MuseVisionForward::release`]: about 3.9 GB not held between images.

mod encode;
#[cfg(test)]
mod tests;
mod tower;

#[cfg(test)]
use encode::RowPlan;
pub use tower::{MuseVisionForward, RESIDUAL_SCALE};
