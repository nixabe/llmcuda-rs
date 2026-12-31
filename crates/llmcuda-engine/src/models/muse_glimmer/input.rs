//! The `muse-glimmer-1.5` projector's image and video input.

use llmcuda_kernels::muse_vision::{
    PreprocessedMuseImage, image_tokens, pair_tokens, preprocess_image, preprocess_pair,
};
use llmcuda_model::{DeviceBackend, MuseVisionConfig, muse};

use crate::models::images::{ImageInput, ImageMarkup, PreprocessedImage, VideoInput, VideoMarkup};

#[derive(Debug)]
pub(crate) struct MuseImages {
    pub(super) tower: MuseVisionConfig,
    /// Whether the forward it feeds takes video.
    pub(super) video: bool,
}

impl MuseImages {
    pub(crate) fn new(tower: MuseVisionConfig, backend: DeviceBackend) -> Self {
        let video = muse::features(backend).is_some_and(|features| features.video);
        Self { tower, video }
    }
}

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
        preprocess_image(&self.tower, rgb, width, height, max_tokens)
            .map(shared)
            .map_err(|e| e.to_string())
    }

    fn tokens(&self, width: u32, height: u32, max_tokens: u32) -> Result<usize, String> {
        Ok(image_tokens(&self.tower, width, height, max_tokens))
    }

    fn video(&self) -> Option<&dyn VideoInput> {
        self.video.then_some(self)
    }
}

/// Frames sampled a second.
const SAMPLE_FPS: f64 = 2.0;

/// The source frames sampled from a clip of `frames` at `fps`, at most
/// `max_frames` of them: llama.cpp's `mtmd_video_config_init` for
/// `MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER` and `mtmd_helper_video_seq::configure`
/// (79513e8). Two at least, an even count, frame `i` of `n` the clip's
/// `trunc(i (N - 1) / (n - 1))`.
fn sample(frames: u32, fps: f64, max_frames: u32) -> Vec<u32> {
    let (src_n, max_frames) = (i64::from(frames), i64::from(max_frames));
    let mut n = (src_n as f64 * SAMPLE_FPS / fps) as i64;
    n = n.max(2).min(max_frames.min(src_n));
    n = (n / 2 * 2).max(2);
    let step = if n > 1 && src_n > 1 {
        (src_n - 1) as f64 / (n - 1) as f64
    } else {
        0.0
    };
    (0..n).map(|i| (i as f64 * step) as u32).collect()
}

/// The first frame's time, after a separator for all pairs but the first.
fn stamp(pair: usize, at: f64) -> String {
    let separator = if pair == 0 { "" } else { SEPARATOR };
    format!("{separator}Time: {at:.1}s")
}

const SEPARATOR: &str = "<|vid_frame_separator|>";

impl VideoInput for MuseImages {
    fn markup(&self) -> VideoMarkup {
        VideoMarkup {
            pad: "<|video|>",
            dropped: None,
            around: Some(("<|vid_start|>", "<|vid_end|>")),
            wrap: None,
            row: "<|patch|>",
            stamps: &[SEPARATOR],
        }
    }

    fn sample(&self, frames: u32, fps: f64) -> Vec<u32> {
        sample(frames, fps, self.tower.video_max_frames)
    }

    fn stamp(&self, pair: usize, at: [f64; 2]) -> String {
        stamp(pair, at[0])
    }

    /// As they are: the encoder's own resize is part of its preprocessing,
    /// under a bound of its own.
    fn frame_size(
        &self,
        _frames: usize,
        width: u32,
        height: u32,
        _max_tokens: u32,
    ) -> Result<(u32, u32), String> {
        Ok((width, height))
    }

    fn merge(&self) -> u32 {
        self.tower.video_cell() / self.tower.patch_size
    }

    fn pair_tokens(&self, width: u32, height: u32) -> usize {
        pair_tokens(&self.tower, width, height)
    }

    fn preprocess_pair(
        &self,
        first: &[u8],
        second: &[u8],
        width: u32,
        height: u32,
    ) -> Result<PreprocessedImage, String> {
        preprocess_pair(&self.tower, first, second, width, height)
            .map(shared)
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_is_llama_cpp_s() {
        // Ten seconds at 30 fps: 20 frames, the last the clip's last.
        let picks = sample(300, 30.0, 600);
        assert_eq!(picks.len(), 20);
        assert_eq!(picks[0], 0);
        assert_eq!(picks[1], (299.0f64 / 19.0) as u32);
        assert_eq!(picks[19], 299);
        // Short: never under two, never more than the clip has, even.
        assert_eq!(sample(1, 30.0, 600), vec![0, 0]);
        // Seven frames at two a second: six, a step of 1.2 truncated.
        assert_eq!(sample(7, 2.0, 600), vec![0, 1, 2, 3, 4, 6]);
        // Long: the ceiling.
        assert_eq!(sample(100_000, 25.0, 600).len(), 600);
    }

    #[test]
    fn stamps_are_tenths_of_seconds() {
        assert_eq!(stamp(0, 0.0), "Time: 0.0s");
        assert_eq!(stamp(1, 15.0 / 30.0), "<|vid_frame_separator|>Time: 0.5s");
        let at = 1001.0 / (30_000.0 / 1001.0);
        assert_eq!(stamp(3, at), "<|vid_frame_separator|>Time: 33.4s");
    }
}
