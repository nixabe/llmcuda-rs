//! The `hy_v4_flash` projector's image input.

use llmcuda_gguf::GgufFile;
use llmcuda_kernels::hy4_vision::{image_grid, preprocess};
use llmcuda_model::hy4::IMAGE_TOKEN;
use llmcuda_model::{Hy4VisionConfig, ModelConfig};

use crate::models::images::{ImageInput, ImageMarkup, PreprocessedImage};

/// Read the projector in `file`, for the model `config` describes.
pub(crate) fn image_input(
    file: &GgufFile,
    config: &ModelConfig,
) -> Result<Box<dyn ImageInput>, String> {
    let tower = Hy4VisionConfig::from_gguf(file, config).map_err(|e| e.to_string())?;
    Ok(Box::new(HyImageInput(tower)))
}

#[derive(Debug)]
pub(crate) struct HyImageInput(pub Hy4VisionConfig);

impl ImageInput for HyImageInput {
    /// The template renders the pad between the other two.
    fn markup(&self) -> ImageMarkup {
        ImageMarkup {
            pad: IMAGE_TOKEN,
            around: &[
                "<｜hy_image▁start:opensource｜>",
                "<｜hy_image▁end:opensource｜>",
            ],
            wrap: None,
            // A newline's row stands under the pad, as an image's others do.
            row_ends: None,
        }
    }

    fn merge(&self) -> u32 {
        self.0.tower.spatial_merge
    }

    /// A newline's row ends each line of cells.
    fn token_grid(&self, grid_h: u32, grid_w: u32) -> (u32, u32) {
        self.0.token_grid(grid_h, grid_w)
    }

    fn preprocess(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        max_tokens: u32,
    ) -> Result<PreprocessedImage, String> {
        preprocess(&self.0, rgb, width, height, max_tokens)
    }

    fn tokens(&self, width: u32, height: u32, max_tokens: u32) -> Result<usize, String> {
        let (grid_h, grid_w) = image_grid(&self.0, width, height, max_tokens)?;
        Ok(self.0.output_tokens(grid_h, grid_w) as usize)
    }
}
