//! CPU reference for Hy4.1-flash's vision tower and projector
//! (`hy_v4_flash` mmproj).
//!
//! [`preprocess`] turns RGB8 into normalized patches and [`encode`] those
//! into the rows the language model takes in place of token embeddings, a
//! newline's at the end of each row of cells among them. [`image_grid`] says
//! what an image becomes from its size alone.
//!
//! Patches are in the Qwen towers' order, a 2×2 cell after the other
//! ([`cell_order_index`](crate::vision::cell_order_index)): attention has no
//! rotary positions here and does not see the order, and a cell's patches
//! side by side make the projector's convolution a matrix.
//!
//! Ported from the publisher's code: transformers' `models/hy_v4_vl`
//! (`HYV4VLImageProcessor`, `HYV4VLVisionPatchEmbed`,
//! `HYV4VLVisionPatchMerger`) and SGLang's `models/hunyuan_v4_vl.py`; and
//! held to llama.cpp's execution of the same file, with its form of the
//! activation, in `tests/hy4_vision_golden.rs`.

mod preprocess;
mod tower;

pub use preprocess::{image_grid, preprocess};
pub use tower::{
    Hy4VisionWeights, block, cell_matrix, embed, encode, gelu, position_embedding, project,
};
