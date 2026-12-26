//! From an image's bytes to its patches, as the publisher's processor makes
//! them.
//!
//! `HYV4VLImageProcessor` (transformers,
//! `models/hy_v4_vl/image_processing_hy_v4_vl.py`): `smart_resize` to edges
//! of whole cells within the file's pixel bounds, a stretch to that size
//! with PyTorch's antialiased bicubic, then scaling to `[0, 1]` and the
//! per-channel normalization. Its configuration asks for Lanczos
//! (`resample = 1`), which its own `resize` replaces by bicubic; llama.cpp
//! does the same (`PROJECTOR_TYPE_HY_V4_FLASH` in
//! `tools/mtmd/mtmd-model.cpp`).

use llmcuda_model::Hy4VisionConfig;

use crate::vision::preprocess::patchify;
use crate::vision::{PreprocessedImage, resize_bicubic_aa, smart_resize_hf};

/// The size an image of `w × h` pixels is resized to, and why it cannot be
/// served. `max_cells` bounds the cells it is cut into below what the file
/// allows: each is a token, and every row of them has one more.
fn resized(cfg: &Hy4VisionConfig, w: u32, h: u32, max_cells: u32) -> Result<(u32, u32), String> {
    if w == 0 || h == 0 {
        return Err(format!("an image of {w}x{h} pixels"));
    }
    let cell = u64::from(cfg.cell_pixels());
    let most = u64::from(cfg.max_pixels).min(u64::from(max_cells.max(1)) * cell);
    let least = u64::from(cfg.min_pixels).min(most);
    let (tw, th) = smart_resize_hf(&cfg.tower, w, h, least, most)?;
    // A long thin image keeps an edge of one cell and grows past the bound.
    if u64::from(tw) * u64::from(th) > most {
        return Err(format!(
            "the image resizes to {tw}x{th}, {} cells, over the {} allowed (--image-max-tokens)",
            u64::from(tw) * u64::from(th) / cell,
            most / cell
        ));
    }
    Ok((tw, th))
}

/// The patch grid, rows then columns, of an image of `w × h` pixels cut into
/// at most `max_cells` cells.
pub fn image_grid(
    cfg: &Hy4VisionConfig,
    w: u32,
    h: u32,
    max_cells: u32,
) -> Result<(u32, u32), String> {
    let (tw, th) = resized(cfg, w, h, max_cells)?;
    Ok((th / cfg.tower.patch_size, tw / cfg.tower.patch_size))
}

/// Resize, normalize and cut an image of interleaved RGB8.
pub fn preprocess(
    cfg: &Hy4VisionConfig,
    rgb: &[u8],
    w: u32,
    h: u32,
    max_cells: u32,
) -> Result<PreprocessedImage, String> {
    assert_eq!(
        rgb.len(),
        w as usize * h as usize * 3,
        "interleaved RGB8 expected"
    );
    let (tw, th) = resized(cfg, w, h, max_cells)?;
    Ok(match (tw, th) == (w, h) {
        true => patchify(&cfg.tower, rgb, tw, th),
        false => patchify(&cfg.tower, &resize_bicubic_aa(rgb, w, h, tw, th), tw, th),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: u32 = 4096;

    #[test]
    fn sizes_are_the_processor_s() {
        let cfg = Hy4VisionConfig::hy4_1_flash();
        let grid = |w, h, most| image_grid(&cfg, w, h, most).expect("served");
        // Python's `round` takes ties to even: 80 pixels are two cells, 112
        // are four.
        assert_eq!(grid(80, 112, FILE), (8, 4));
        assert_eq!(grid(640, 480, FILE), (30, 40));
        // Enlarged to 4,096 pixels, and shrunk to 4,194,304.
        assert_eq!(grid(1, 1, FILE), (4, 4));
        assert_eq!(grid(4000, 4000, FILE), (128, 128));
        assert_eq!(grid(3840, 2160, FILE), (96, 170));
        // A server's lower bound shrinks further.
        let (rows, columns) = grid(3840, 2160, 1024);
        assert!(rows * columns / 4 <= 1024, "{rows}x{columns}");
    }

    #[test]
    fn what_no_size_fits_is_refused() {
        let cfg = Hy4VisionConfig::hy4_1_flash();
        assert!(image_grid(&cfg, 0, 5, FILE).is_err());
        let thin = image_grid(&cfg, 20_100, 100, FILE).unwrap_err();
        assert!(thin.contains("aspect ratio"), "{thin}");
        let long = image_grid(&cfg, 6400, 32, 8).unwrap_err();
        assert!(long.contains("--image-max-tokens"), "{long}");
    }

    #[test]
    fn an_image_of_whole_cells_is_cut_as_it_is() {
        let cfg = Hy4VisionConfig::hy4_1_flash();
        let rgb: Vec<u8> = (0..64 * 96 * 3).map(|i| (i % 251) as u8).collect();
        let cut = preprocess(&cfg, &rgb, 64, 96, FILE).expect("served");
        assert_eq!((cut.grid_h, cut.grid_w), (6, 4));
        assert_eq!(cut.patches.len(), 24 * 768);
        // The second patch of the sequence is the one right of the first.
        let at = |x: usize, y: usize, c: usize| f32::from(rgb[(y * 64 + x) * 3 + c]) / 127.5 - 1.0;
        assert!((cut.patches[768 + 256 * 2 + 16 * 3 + 5] - at(21, 3, 2)).abs() < 1e-6);
    }
}
