//! Video for the Qwen tower: which frames of a clip are looked at, how large
//! they are, and how two of them become one encoder input.
//!
//! The reference is the model's own video processor, transformers'
//! `Qwen3VLVideoProcessor` (`models/qwen3_vl/video_processing_qwen3_vl.py`)
//! under Qwen/Qwen4-35B-A3B's `video_preprocessor_config.json`: two frames a
//! second, 4 to 768 of them, all of one clip within 25,165,824 pixels. A
//! pair of frames is what an image is to the tower, each frame through a
//! temporal slice of the patch embedding of its own
//! ([`super::tower::encode`]).
//!
//! llama.cpp's `mtmd_video_config_init` and
//! `mtmd_image_preprocessor_qwen3vl::smart_resize` (79513e8) are ports of the
//! same, but for a clip of an odd number of frames: in its budget they round
//! half a pair to the even count, and transformers, as here, up.
//!
//! One bound is this project's: no pair may take more tokens than an image
//! may (`--image-max-tokens`), for which the tower's memory is made. It bites
//! on short clips of large frames alone, for the budget is the whole clip's:
//! at 1,024 tokens, on those of up to 24 frames.

use llmcuda_model::VisionConfig;

use super::PreprocessedImage;
use super::preprocess::{align_edge, patchify};

const SAMPLE_FPS: f64 = 2.0;
const MIN_FRAMES: i64 = 4;
const MAX_FRAMES: i64 = 768;

/// `size.shortest_edge` and `size.longest_edge`, which are pixels of all the
/// frames together.
const MIN_PIXELS: f64 = 4_096.0;
const MAX_PIXELS: f64 = 25_165_824.0;

/// The source frames looked at of a clip of `frames` at `fps`, two a pair:
/// `sample_frames`, and the last one again where they are odd in number
/// (`patchify`).
pub fn sample(frames: u32, fps: f64) -> Vec<u32> {
    let total = i64::from(frames);
    let n = (f64::from(frames) / fps * SAMPLE_FPS) as i64;
    let n = n.clamp(MIN_FRAMES, MAX_FRAMES).min(total).max(1);
    let step = if n > 1 {
        (total - 1) as f64 / (n - 1) as f64
    } else {
        0.0
    };
    let mut picks: Vec<u32> = (0..n)
        .map(|i| (i as f64 * step).round_ties_even() as u32)
        .collect();
    if picks.len() % 2 == 1 {
        picks.extend(picks.last().copied());
    }
    picks
}

/// The text before a pair whose frames are at these seconds: the time
/// halfway between them (`_calculate_timestamps` and `replace_video_token`
/// in `processing_qwen3_vl.py`).
pub fn stamp(at: [f64; 2]) -> String {
    format!("<{:.1} seconds>", (at[0] + at[1]) / 2.0)
}

/// The size `frames` sampled frames of `w × h` are shown at, `(width,
/// height)`: `smart_resize`, with at most `max_tokens` a pair.
pub fn frame_size(
    cfg: &VisionConfig,
    frames: usize,
    w: u32,
    h: u32,
    max_tokens: u32,
) -> Result<(u32, u32), String> {
    let factor = f64::from(align_edge(cfg));
    let (mut w, mut h) = (f64::from(w), f64::from(h));
    if h < factor || w < factor {
        let scale = (factor / h).max(factor / w);
        (w, h) = ((w * scale).trunc(), (h * scale).trunc());
    }
    let ratio = w.max(h) / w.min(h);
    if ratio > 200.0 {
        return Err(format!(
            "absolute aspect ratio must be smaller than 200, got {ratio}"
        ));
    }
    let frames = frames.next_multiple_of(2) as f64;
    let token = factor * factor;
    let most = MAX_PIXELS.min(f64::from(max_tokens) * token * frames);
    let round = |v: f64| (v / factor).round_ties_even() * factor;
    let (mut w_bar, mut h_bar) = (round(w), round(h));
    let area = frames * h_bar * w_bar;
    if area > most {
        let beta = (frames * h * w / most).sqrt();
        let floor = |v: f64| ((v / beta / factor).floor() * factor).max(factor);
        (w_bar, h_bar) = (floor(w), floor(h));
    } else if area < MIN_PIXELS {
        let beta = (MIN_PIXELS / (frames * h * w)).sqrt();
        let ceil = |v: f64| (v * beta / factor).ceil() * factor;
        (w_bar, h_bar) = (ceil(w), ceil(h));
    }
    // An edge that cannot shrink below a cell leaves the other too long.
    let tokens = w_bar * h_bar / token;
    if tokens > f64::from(max_tokens) {
        return Err(format!(
            "its frames resize to {w_bar}x{h_bar}, {tokens} tokens a pair, over the {max_tokens} \
             the server allows (--image-max-tokens)"
        ));
    }
    Ok((w_bar as u32, h_bar as u32))
}

/// Two frames of interleaved RGB8, already of the size [`frame_size`] gives,
/// as one encoder input: the patches of the first and then the second's.
pub fn preprocess_pair(
    cfg: &VisionConfig,
    first: &[u8],
    second: &[u8],
    w: u32,
    h: u32,
) -> Result<PreprocessedImage, String> {
    let edge = align_edge(cfg);
    let bytes = w as usize * h as usize * 3;
    if w == 0 || h == 0 || !w.is_multiple_of(edge) || !h.is_multiple_of(edge) {
        return Err(format!("a frame of {w}x{h} is not whole cells of {edge}"));
    }
    if first.len() != bytes || second.len() != bytes {
        return Err(format!(
            "{} and {} bytes for frames of {w}x{h}",
            first.len(),
            second.len()
        ));
    }
    let mut pair = patchify(cfg, first, w, h);
    pair.patches.extend(patchify(cfg, second, w, h).patches);
    Ok(pair)
}

/// The encoder input that llama.cpp's graph is given as `raster`, floats
/// `x + w (y + h (c + 3 frame))` of one frame or two, as its patches here. A
/// clip's last frame, where it has no other to be a pair with, is both.
pub fn pair_from_raster(cfg: &VisionConfig, raster: &[f32], w: u32, h: u32) -> PreprocessedImage {
    let patch = cfg.patch_size;
    let (grid_w, grid_h) = (w / patch, h / patch);
    let frame = (3 * w * h) as usize;
    let len = (3 * patch * patch) as usize;
    let one = |raster: &[f32]| {
        let mut patches = vec![0.0; frame];
        for (y, x) in (0..grid_h).flat_map(|y| (0..grid_w).map(move |x| (y, x))) {
            let to = super::cell_order_index(x, y, grid_w) * len;
            for c in 0..3 {
                for py in 0..patch {
                    let from = (x * patch + w * (y * patch + py + h * c)) as usize;
                    let at = to + (patch * (py + patch * c)) as usize;
                    patches[at..at + patch as usize]
                        .copy_from_slice(&raster[from..from + patch as usize]);
                }
            }
        }
        patches
    };
    let (first, rest) = raster.split_at(frame);
    let second = if rest.is_empty() { first } else { rest };
    PreprocessedImage {
        patches: [one(first), one(second)].concat(),
        grid_h,
        grid_w,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_are_sampled_as_the_processor_does() {
        // np.linspace(0, 299, 20).round()
        let picks = sample(300, 30.0);
        assert_eq!(picks.len(), 20);
        assert_eq!(picks[..4], [0, 16, 31, 47]);
        assert_eq!(picks[19], 299);
        // Four at least, a frame each if there are no more, the last twice
        // where they are odd in number.
        assert_eq!(sample(30, 30.0), [0, 10, 19, 29]);
        assert_eq!(sample(3, 30.0), [0, 1, 2, 2]);
        assert_eq!(sample(1, 30.0), [0, 0]);
        // Halves go to the even one: 0, 1.5, 3, 4.5, 6.
        assert_eq!(sample(7, 2.8), [0, 2, 3, 4, 6, 6]);
        assert_eq!(sample(1_000_000, 25.0).len(), 768);
    }

    #[test]
    fn a_pair_is_stamped_halfway() {
        assert_eq!(stamp([0.0, 0.5]), "<0.2 seconds>");
        assert_eq!(stamp([1.0, 1.5]), "<1.2 seconds>");
        assert_eq!(stamp([12.0, 12.52]), "<12.3 seconds>");
        assert_eq!(stamp([0.0, 0.0]), "<0.0 seconds>");
    }

    #[test]
    fn a_clip_shares_its_pixels() {
        let cfg = VisionConfig::qwen3_6_35b_a3b();
        let size = |frames, w, h| frame_size(&cfg, frames, w, h, 4096).expect("a size");
        // As it is, to whole cells of 32.
        assert_eq!(size(12, 1280, 720), (1280, 704));
        assert_eq!(size(4, 96, 64), (96, 64));
        // Sixty seconds: 120 frames of at most 209,715 pixels.
        let (w, h) = size(120, 1280, 720);
        assert_eq!((w, h), (608, 320));
        assert!(120 * w * h <= 25_165_824);
        // An odd number counts as the pairs it makes.
        assert_eq!(size(119, 1280, 720), size(120, 1280, 720));
        // An edge under a cell is brought up to one.
        assert_eq!(size(4, 100, 10), (320, 32));
        assert!(frame_size(&cfg, 4, 10_000, 40, 4096).is_err());
        // The server's bound, a pair's as an image's.
        let (w, h) = frame_size(&cfg, 4, 1920, 1080, 1024).expect("a size");
        assert!(w * h <= 1024 * 1024, "{w}x{h}");
        assert_eq!(size(4, 1920, 1080), (1920, 1088));
        assert!(frame_size(&cfg, 4, 6000, 32, 64).is_err());
    }

    #[test]
    fn a_pair_is_two_images_patches() {
        let cfg = VisionConfig::qwen3_6_35b_a3b();
        let frame = |seed: usize| -> Vec<u8> {
            (0..64 * 32 * 3)
                .map(|i| ((i * 7 + seed) % 251) as u8)
                .collect()
        };
        let (a, b) = (frame(1), frame(90));
        let pair = preprocess_pair(&cfg, &a, &b, 64, 32).expect("cuts");
        assert_eq!((pair.grid_h, pair.grid_w), (2, 4));
        let (first, second) = pair.patches.split_at(pair.patches.len() / 2);
        assert_eq!(first, patchify(&cfg, &a, 64, 32).patches);
        assert_eq!(second, patchify(&cfg, &b, 64, 32).patches);
        // And back from the planes llama.cpp has them in.
        let plane = |frame: &[u8]| -> Vec<f32> {
            let at = |c: usize| frame.iter().skip(c).step_by(3);
            let all = (0..3).flat_map(at);
            all.map(|&v| (f32::from(v) / 255.0 - 0.5) / 0.5).collect()
        };
        let raster = [plane(&a), plane(&b)].concat();
        assert_eq!(pair_from_raster(&cfg, &raster, 64, 32), pair);
        let alone = pair_from_raster(&cfg, &plane(&a), 64, 32);
        assert_eq!(alone.patches, [first, first].concat());
        assert!(preprocess_pair(&cfg, &a, &b, 48, 32).is_err());
        assert!(preprocess_pair(&cfg, &a, &b[1..], 64, 32).is_err());
    }
}
