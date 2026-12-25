//! CPU reference for the Pixtral tower NemoChonk ships (`pixtral` mmproj).
//!
//! The oracle the device tower is compared against, stage by stage:
//! [`preprocess()`] turns RGB8 into normalized patches, and [`encode`] turns
//! those into the rows the language model takes in place of an image's
//! placeholder embeddings, one per 2×2 cell of patches, raster order.
//! [`image_grid`] answers how many rows an image becomes from its size
//! alone.
//!
//! The reference is itself held to llama.cpp's execution of the same
//! mmproj, node by node, in `tests/pixtral_vision_golden.rs`.
//!
//! Ported from llama.cpp at 0fd7adf8e; each submodule cites its sources.

pub mod preprocess;
pub mod tower;

pub use preprocess::{PixtralImageError, image_grid, preprocess, resize_bicubic_opencv};
pub use tower::{
    PixtralBlockWeights, PixtralLoadError, PixtralTap, PixtralWeights, block, encode,
    encode_tapped, finish, merge_cells, patch_embed, rms_norm_rows, rope_rows,
};
