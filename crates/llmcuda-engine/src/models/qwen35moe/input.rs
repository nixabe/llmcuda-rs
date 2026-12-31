//! The `qwen3vl_merger` projector's image input, for every model that takes
//! that projector, and its video input, for those that are served with it.

use llmcuda_gguf::GgufFile;
use llmcuda_kernels::vision::{
    PreprocessedImage, preprocess_bounded, preprocess_hf, smart_resize_bounded, video,
};
use llmcuda_model::{ModelConfig, VisionConfig};

use crate::models::images::{ImageInput, ImageMarkup, VideoInput, VideoMarkup};

/// Read the projector in `file`, for the model `config` describes, which
/// takes images, and video if `video` says so.
pub(crate) fn image_input(
    file: &GgufFile,
    config: &ModelConfig,
    video: bool,
) -> Result<Box<dyn ImageInput>, String> {
    let tower = VisionConfig::from_gguf(file, config).map_err(|e| e.to_string())?;
    Ok(Box::new(QwenImages { tower, video }))
}

#[derive(Debug)]
pub(crate) struct QwenImages {
    pub(crate) tower: VisionConfig,
    /// Whether the forward it feeds takes video.
    pub(crate) video: bool,
}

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
        self.tower.spatial_merge
    }

    fn preprocess(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        max_tokens: u32,
    ) -> Result<PreprocessedImage, String> {
        Ok(preprocess_bounded(
            &self.tower,
            rgb,
            width,
            height,
            max_tokens,
        ))
    }

    fn tokens(&self, width: u32, height: u32, max_tokens: u32) -> Result<usize, String> {
        let (width, height) = smart_resize_bounded(&self.tower, width, height, max_tokens);
        let patch = self.tower.patch_size;
        Ok(self.tower.output_tokens(height / patch, width / patch) as usize)
    }

    fn preprocess_for_decision(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        max_tokens: u32,
    ) -> Result<PreprocessedImage, String> {
        preprocess_hf(&self.tower, rgb, width, height, max_tokens)
    }

    fn video(&self) -> Option<&dyn VideoInput> {
        self.video.then_some(self)
    }
}

impl VideoInput for QwenImages {
    /// A clip is its pairs one after the other, each as an image is, behind
    /// its time: `<0.2 seconds><|vision_start|>`, the rows,
    /// `<|vision_end|>`. The two the template puts around the whole of it
    /// are dropped, as transformers' `Qwen3VLProcessor`, vLLM and llama.cpp
    /// do; the copy of that processor Qwen4 is published with is from before
    /// it did, and keeps them.
    ///
    /// The rows stand in for `<|video_pad|>`, as in all but llama.cpp, which
    /// has one token for whatever is no text. It matters to `qwen4exp`,
    /// whose n-gram table is read by the prompt's tokens.
    fn markup(&self) -> VideoMarkup {
        VideoMarkup {
            pad: "<|video_pad|>",
            dropped: Some(("<|vision_start|>", "<|vision_end|>")),
            around: None,
            wrap: Some(("<|vision_start|>", "<|vision_end|>")),
            row: "<|video_pad|>",
            stamps: &[],
        }
    }

    fn sample(&self, frames: u32, fps: f64) -> Vec<u32> {
        video::sample(frames, fps)
    }

    fn stamp(&self, _pair: usize, at: [f64; 2]) -> String {
        video::stamp(at)
    }

    fn frame_size(
        &self,
        frames: usize,
        width: u32,
        height: u32,
        max_tokens: u32,
    ) -> Result<(u32, u32), String> {
        video::frame_size(&self.tower, frames, width, height, max_tokens)
    }

    fn merge(&self) -> u32 {
        self.tower.spatial_merge
    }

    fn pair_tokens(&self, width: u32, height: u32) -> usize {
        let patch = self.tower.patch_size;
        self.tower.output_tokens(height / patch, width / patch) as usize
    }

    fn preprocess_pair(
        &self,
        first: &[u8],
        second: &[u8],
        width: u32,
        height: u32,
    ) -> Result<PreprocessedImage, String> {
        video::preprocess_pair(&self.tower, first, second, width, height)
    }
}
