//! The `muse-glimmer-1.5` projector's image and video input.

use llmcuda_kernels::muse_vision::{
    PreprocessedMuseImage, image_tokens, pair_tokens, preprocess_image, preprocess_pair,
};
use llmcuda_model::{MuseVisionConfig, muse};

use crate::models::BACKEND;
use crate::models::images::{ImageInput, ImageMarkup, PreprocessedImage, VideoInput, VideoMarkup};

#[derive(Debug)]
pub(in crate::models) struct MuseImages(pub MuseVisionConfig);

/// Raster patches, under the shared type.
fn shared(pre: PreprocessedMuseImage) -> PreprocessedImage {
    PreprocessedImage {
        patches: pre.patches,
        grid_h: pre.grid_h,
        grid_w: pre.grid_w,
    }
}

impl ImageInput for MuseImages {
    /// The template renders the pad alone; llama.cpp puts
    /// `<|image_start|>` and `<|image_end|>` around the image's rows in its
    /// place (`tools/mtmd/mtmd.cpp`).
    fn markup(&self) -> ImageMarkup {
        ImageMarkup {
            pad: "<|patch|>",
            around: &["<|image_start|>", "<|image_end|>"],
            wrap: Some(("<|image_start|>", "<|image_end|>")),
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
        preprocess_image(&self.0, rgb, width, height, max_tokens)
            .map(shared)
            .map_err(|e| e.to_string())
    }

    fn tokens(&self, width: u32, height: u32, max_tokens: u32) -> Result<usize, String> {
        Ok(image_tokens(&self.0, width, height, max_tokens))
    }

    fn video(&self) -> Option<&dyn VideoInput> {
        muse::features(BACKEND)
            .is_some_and(|features| features.video)
            .then_some(self)
    }
}

impl VideoInput for MuseImages {
    fn markup(&self) -> VideoMarkup {
        VideoMarkup {
            pad: "<|video|>",
            start: "<|vid_start|>",
            end: "<|vid_end|>",
            separator: "<|vid_frame_separator|>",
        }
    }

    fn max_frames(&self) -> u32 {
        self.0.video_max_frames
    }

    fn merge(&self) -> u32 {
        self.0.video_cell() / self.0.patch_size
    }

    fn pair_tokens(&self, width: u32, height: u32) -> usize {
        pair_tokens(&self.0, width, height)
    }

    fn preprocess_pair(
        &self,
        first: &[u8],
        second: &[u8],
        width: u32,
        height: u32,
    ) -> Result<PreprocessedImage, String> {
        preprocess_pair(&self.0, first, second, width, height)
            .map(shared)
            .map_err(|e| e.to_string())
    }
}
