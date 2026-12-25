//! The `inkling2v` projector's image input.

use llmcuda_kernels::inkling_vision::{preprocess, token_count};
use llmcuda_model::InklingVisionConfig;

use crate::models::images::{ImageInput, ImageMarkup, PreprocessedImage};

#[derive(Debug)]
pub(crate) struct InklingImages(pub InklingVisionConfig);

impl ImageInput for InklingImages {
    /// The template writes `<|content_image|><|unused_200054|>`.
    fn markup(&self) -> ImageMarkup {
        ImageMarkup {
            pad: "<|unused_200054|>",
            around: &["<|content_image|>"],
            wrap: None,
            row_ends: None,
        }
    }

    fn merge(&self) -> u32 {
        self.0.spatial_merge
    }

    /// Raster patches under the shared type: the runtime knows what its own
    /// tower was given.
    fn preprocess(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        max_tokens: u32,
    ) -> Result<PreprocessedImage, String> {
        let pre = preprocess(&self.0, rgb, width, height, max_tokens).map_err(|e| e.to_string())?;
        Ok(PreprocessedImage {
            patches: pre.patches,
            grid_h: pre.grid_h,
            grid_w: pre.grid_w,
        })
    }

    fn tokens(&self, width: u32, height: u32, max_tokens: u32) -> Result<usize, String> {
        token_count(&self.0, width, height, max_tokens).map_err(|e| e.to_string())
    }
}
