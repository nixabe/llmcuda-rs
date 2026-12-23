//! Reference forward pass of the Muse Glimmer 1.5 vision path: image
//! preprocessing, the 50-block windowed ViT, the 2×2 pixel shuffle and the
//! three-layer projector into the language model's residual width
//! (projector type `muse-glimmer-1.5`).
//!
//! Transcribed from llama.cpp at tag b13574 (`f9e6c25`):
//!
//! - preprocessing: `muse_glimmer_grid_size` and
//!   `mtmd_image_preprocessor_muse_glimmer::preprocess`, `img_tool::resize`
//!   and `img_tool::resize_pillow` (`tools/mtmd/mtmd-image.cpp`, itself a
//!   port of Pillow's `libImaging/Resample.c`), and `mtmd_image_f32::from_u8`
//!   / `normalize` (`tools/mtmd/mtmd-impl.h`);
//! - the graph: `mtmd_graph_muse_glimmer::build`
//!   (`tools/mtmd/models/muse-glimmer.cpp`), with `build_vit`,
//!   `build_rope_2d` and `build_inp_temporal_merge`
//!   (`tools/mtmd/mtmd-graph.cpp`);
//! - the host-side graph inputs (window permutation and mask, RoPE
//!   positions, pixel-shuffle gather): `mtmd_subcontext::set_input`, case
//!   `PROJECTOR_TYPE_MUSE_GLIMMER_1_5` (`tools/mtmd/mtmd-subcontext.cpp`);
//! - the ggml CPU operators those nodes run (`ggml/src/ggml-cpu/ops.cpp`:
//!   `ggml_compute_forward_upscale_f32` in its bilinear branch,
//!   `ggml_compute_forward_norm_f32`, `ggml_rope_cache_init` and
//!   `rotate_pairs`; `ggml/src/ggml-cpu/vec.h`: `ggml_gelu_erf_f32`).
//!
//! # Layout
//!
//! Activations are row-major `[rows][channels]` in one flat `Vec<f32>`.
//! Matrices are row-major `[out][in]`, the byte order of the GGUF tensors
//! as stored (ggml `ne0` is the input dimension), so loading dequantizes
//! and never transposes.
//!
//! The tower runs in raster patch order (`t = py * Wp + px`). llama.cpp
//! permutes the rows so that every 32×32 window is contiguous and masks
//! with a block diagonal; LayerNorm, the MLP and the projections are per
//! row, and the RoPE positions move with the rows, so masking "same window"
//! in raster order is the same function. Only fp32 summation order differs.
//!
//! # Precision
//!
//! fp32 throughout from the normalized pixels on, matmuls included, with a
//! fixed summation order ([`dot`]); LayerNorm statistics and the softmax
//! normalizer are summed in f64 as ggml sums them, and the error function
//! is evaluated in f64. llama.cpp departs from this in three places, none
//! of which the model requires: it rounds the pixels and the patch kernel
//! to F16 in `ggml_conv_2d`'s `im2col`, it quantizes activations to Q8_0
//! (CPU) or Q8_1 (GPU) to multiply them by Q8_0 weights, and with flash
//! attention it casts keys and values to F16.
//!
//! The output of [`encode`] is the projector output, `[N][6656]`: the
//! language model applies its weightless embedding RMSNorm to these rows
//! afterwards, as it does to token embeddings; that is not done here.

mod config;
mod encode;
mod image;
mod ops;
#[cfg(test)]
mod tests;
mod weights;

pub use config::{CELL, DEFAULT_MAX_TOKENS, MERGE, MuseVisionConfig, PATCH, PROJECTOR_TYPE};
pub use encode::{
    MuseVisionNumerics, MuseVisionTap, block, block_with, encode, encode_with, merge, project,
    project_with, round_q8_0,
};
pub use image::{MusePreprocessed, grid_size, patches, preprocess, resize_lanczos};
#[cfg(test)]
use ops::dot4;
pub use ops::{
    attention, dot, erf, gelu_erf, layer_norm, linear, patch_embed, position_embed, rope_2d,
    window_of,
};
pub use weights::{MuseVisionLayerWeights, MuseVisionWeights};
