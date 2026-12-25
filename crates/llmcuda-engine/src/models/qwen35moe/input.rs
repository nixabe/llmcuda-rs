//! The `qwen3vl_merger` projector's image input, for every model that takes
//! that projector.

use llmcuda_gguf::GgufFile;
use llmcuda_kernels::vision::{
    PreprocessedImage, preprocess_bounded, preprocess_hf, smart_resize_bounded,
};
use llmcuda_model::{ModelConfig, VisionConfig};

use crate::models::images::{ImageInput, ImageMarkup};

/// Read the projector in `file`, for the model `config` describes.
pub(crate) fn image_input(
    file: &GgufFile,
    config: &ModelConfig,
) -> Result<Box<dyn ImageInput>, String> {
    let tower = VisionConfig::from_gguf(file, config).map_err(|e| e.to_string())?;
    Ok(Box::new(QwenImages(tower)))
}

#[derive(Debug)]
pub(crate) struct QwenImages(pub VisionConfig);

impl ImageInput for QwenImages {
    fn markup(&self) -> ImageMarkup {
        ImageMarkup {
            pad: "<|image_pad|>",
            around: &["<|vision_start|>", "<|vision_end|>"],
            wrap: None,
            row_ends: None,
        }
    }

    fn merge(&self) -> u32 {
        self.0.spatial_merge
    }

    fn preprocess(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        max_tokens: u32,
    ) -> Result<PreprocessedImage, String> {
        Ok(preprocess_bounded(&self.0, rgb, width, height, max_tokens))
    }

    fn tokens(&self, width: u32, height: u32, max_tokens: u32) -> Result<usize, String> {
        let (width, height) = smart_resize_bounded(&self.0, width, height, max_tokens);
        let patch = self.0.patch_size;
        Ok(self.0.output_tokens(height / patch, width / patch) as usize)
    }

    fn preprocess_for_decision(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        max_tokens: u32,
    ) -> Result<PreprocessedImage, String> {
        preprocess_hf(&self.0, rgb, width, height, max_tokens)
    }
}
