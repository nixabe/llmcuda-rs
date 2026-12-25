//! The `pixtral` projector's image input.

use llmcuda_kernels::pixtral_vision::{image_grid, preprocess};
use llmcuda_model::PixtralConfig;

use crate::models::images::{ImageInput, ImageMarkup, PreprocessedImage};

#[derive(Debug)]
pub(crate) struct PixtralImages(pub(crate) PixtralConfig);

impl ImageInput for PixtralImages {
    /// The template renders `[IMG]` alone. As the publisher's processor and
    /// llama.cpp (`tools/mtmd/models/pixtral.cpp`) have it, each row of the
    /// image's grid ends in `[IMG_BREAK]`, and the last in `[IMG_END]`.
    fn markup(&self) -> ImageMarkup {
        ImageMarkup {
            pad: "[IMG]",
            around: &[],
            wrap: None,
            row_ends: Some(("[IMG_BREAK]", "[IMG_END]")),
        }
    }

    fn merge(&self) -> u32 {
        self.0.spatial_merge
    }

    fn token_grid(&self, grid_h: u32, grid_w: u32) -> (u32, u32) {
        (grid_h / self.merge(), grid_w / self.merge() + 1)
    }

    fn preprocess(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        max_tokens: u32,
    ) -> Result<PreprocessedImage, String> {
        preprocess(&self.0, rgb, width, height, max_tokens).map_err(|e| e.to_string())
    }

    fn tokens(&self, width: u32, height: u32, max_tokens: u32) -> Result<usize, String> {
        let grid = image_grid(&self.0, width, height, max_tokens);
        let (across, down) = grid.map_err(|e| e.to_string())?;
        Ok(((across + 1) * down) as usize)
    }
}
