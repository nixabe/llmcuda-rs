//! CPU reference for Muse Glimmer 1.5's perception encoder
//! (`muse-glimmer-1.5` mmproj).
//!
//! The oracle a device implementation is compared against, stage by stage:
//! [`preprocess_image`] and [`preprocess_pair`] turn RGB8 into normalized
//! patches, and [`encode`] turns those into the rows the language model
//! takes in place of token embeddings, one per token cell, raster order,
//! with nothing between them. [`image_tokens`] and [`pair_tokens`] answer
//! how many rows an input becomes from its size alone.
//!
//! The reference is itself held to llama.cpp's execution of the same
//! mmproj, node by node, in `tests/muse_vision_golden.rs`.
//!
//! Ported from llama.cpp at 79513e8; each submodule cites its sources.
//!
//! [`raster`] is a second, whole reference of the image path, in raster
//! patch order over the projector's own formats, which the HIP tower is
//! held to. Its preprocessing is this one's: `raster`'s tests compare them.

pub mod preprocess;
pub mod raster;
pub mod tower;

pub use preprocess::{
    MAX_RESIZE_EDGE, MuseImageError, PreprocessedMuseImage, grid_size, image_size, image_tokens,
    normalize, pair_tokens, preprocess_image, preprocess_pair, video_frame_size,
};
pub use tower::{
    MuseVisionBlockWeights, MuseVisionLoadError, MuseVisionNumerics, MuseVisionTap,
    MuseVisionWeights, adapt, average_pool, block, embeddings, encode, encode_tapped, finish,
    patch_embed, pixel_shuffle, tensor_f32, window_order,
};
