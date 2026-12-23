use super::*;

fn cfg() -> InklingVisionConfig {
    InklingVisionConfig::inkling2_mini()
}

const MAX: u32 = 4096;

#[test]
fn an_aligned_image_keeps_its_size_and_a_ragged_one_pads_up() {
    let c = cfg();
    let p = plan(&c, 640, 480, MAX).unwrap();
    assert_eq!((p.resize, p.width, p.height), (None, 640, 480));
    assert_eq!(
        (p.grid_w, p.grid_h, p.merged_w, p.merged_h),
        (32, 24, 16, 12)
    );
    assert_eq!(p.tokens(), 192);

    let p = plan(&c, 333, 207, MAX).unwrap();
    assert_eq!((p.resize, p.width, p.height), (None, 360, 240));
    assert_eq!(p.tokens(), 9 * 6);
}

#[test]
fn a_tiny_image_is_one_token_not_an_upscale() {
    let p = plan(&cfg(), 1, 1, MAX).unwrap();
    assert_eq!((p.resize, p.width, p.height, p.tokens()), (None, 40, 40, 1));
    assert_eq!(token_count(&cfg(), 40, 41, MAX).unwrap(), 2);
}

#[test]
fn an_image_at_the_ceiling_is_not_resized_and_one_past_it_is() {
    let c = cfg();
    // 2560 * 2560 = 4096 tokens exactly.
    let p = plan(&c, 2560, 2560, MAX).unwrap();
    assert_eq!((p.resize, p.tokens()), (None, 4096));
    // One more pixel of width pads to 2600 * 2560, over the ceiling.
    // round(2561 / 40) = 64 blocks, so the rounded size is back within
    // it: a resize, but by one pixel.
    let p = plan(&c, 2561, 2560, MAX).unwrap();
    assert_eq!((p.resize, p.tokens()), (Some((2560, 2560)), 4096));
}

#[test]
fn the_shrink_floors_both_edges_from_the_original_size() {
    // 4000 x 3000: beta = sqrt(12e6 / 6553600) = 1.35317; 3000 / beta =
    // 2217.0 -> 2200, 4000 / beta = 2956.0 -> 2920.
    let p = plan(&cfg(), 4000, 3000, MAX).unwrap();
    assert_eq!(p.resize, Some((2920, 2200)));
    assert_eq!((p.width, p.height), (2920, 2200));
    assert_eq!(p.tokens(), 73 * 55);
    assert!(p.tokens() <= MAX as usize);
}

#[test]
fn rounding_not_ceiling_picks_the_resize_target() {
    // Padded, 2040 * 3280 is over the ceiling; rounded, 2000 * 3240 is
    // within it, so the image is squashed slightly rather than scaled.
    let p = plan(&cfg(), 2010, 3250, MAX).unwrap();
    assert_eq!(p.resize, Some((2000, 3240)));
    assert_eq!(p.tokens(), 50 * 81);
}

#[test]
fn a_thin_image_can_exceed_the_ceiling() {
    // The short edge floors to zero blocks and is held at one, while
    // the long edge is scaled as if it had shrunk: 920 x 40.
    let p = plan(&cfg(), 1000, 30, 16).unwrap();
    assert_eq!(p.resize, Some((920, 40)));
    assert_eq!(p.tokens(), 23);
}

#[test]
fn bad_requests_are_errors_not_panics() {
    let c = cfg();
    assert_eq!(
        plan(&c, 0, 10, MAX),
        Err(InklingImageError::Empty {
            width: 0,
            height: 10
        })
    );
    assert_eq!(plan(&c, 10, 10, 0), Err(InklingImageError::NoTokenBudget));
    assert_eq!(
        preprocess(&c, &[0; 10], 2, 2, MAX),
        Err(InklingImageError::BufferSize {
            expected: 12,
            found: 10
        })
    );
    assert!(matches!(
        plan(&c, 200_000, 30, MAX),
        Err(InklingImageError::ResizeOutOfRange { .. })
    ));
}

#[test]
fn padding_is_below_black_and_anchored_bottom_right() {
    let c = cfg();
    // 41 x 39 white pixels: canvas 80 x 40, two patches wide, two tall.
    let img = preprocess(&c, &vec![255u8; 41 * 39 * 3], 41, 39, MAX).unwrap();
    assert_eq!((img.grid_w, img.grid_h), (4, 2));
    let planar = img.planar(&c);
    let at = |ch: usize, x: usize, y: usize| planar[(ch * 40 + y) * 80 + x];
    let pad = (-1.0f32 - 127.5) / 127.5;
    assert!(pad < normalize(&c, 0.0, 0));
    for ch in 0..3 {
        assert_eq!(at(ch, 0, 0), 1.0);
        assert_eq!(at(ch, 40, 38), 1.0);
        assert_eq!(at(ch, 41, 38), pad);
        assert_eq!(at(ch, 40, 39), pad);
        assert_eq!(at(ch, 79, 39), pad);
    }
}

#[test]
fn patches_follow_the_conv_weight_layout() {
    let c = cfg();
    // Each pixel encodes its own coordinates and channel.
    let (w, h) = (80u32, 40u32);
    let mut rgb = Vec::new();
    for y in 0..h {
        for x in 0..w {
            rgb.extend([x as u8, y as u8, (x + y) as u8]);
        }
    }
    let img = preprocess(&c, &rgb, w, h, MAX).unwrap();
    assert_eq!(img.n_patches(), 8);
    assert_eq!(img.tokens(&c), 2);
    // Patch (x=3, y=1), kernel offset (kx=7, ky=11).
    let patch = &img.patches[(4 + 3) * 1200..][..1200];
    let (x, y) = (3 * 20 + 7, 20 + 11);
    assert_eq!(patch[11 * 20 + 7], normalize(&c, x as f32, 0));
    assert_eq!(patch[400 + 11 * 20 + 7], normalize(&c, y as f32, 1));
    assert_eq!(patch[800 + 11 * 20 + 7], normalize(&c, (x + y) as f32, 2));
    // Planar and back is the identity.
    let again = PreprocessedInklingImage::from_planar(&c, &img.planar(&c), 4, 2);
    assert_eq!(again, img);
}

#[test]
fn resize_leaves_a_flat_image_flat_and_an_unchanged_axis_alone() {
    let flat = vec![93u8; 50 * 30 * 3];
    assert_eq!(
        resize_bicubic_pillow(&flat, 50, 30, 20, 13),
        vec![93u8; 20 * 13 * 3]
    );
    let ramp: Vec<u8> = (0..7 * 5 * 3).map(|i| (i * 2) as u8).collect();
    assert_eq!(resize_bicubic_pillow(&ramp, 7, 5, 7, 5), ramp);
}

#[test]
fn halving_a_step_edge_matches_pillow_by_hand() {
    // One row, 8 -> 4, a step from 0 to 200 between source pixels 3 and
    // 4. Pillow's bicubic at scale 2 has support 4 and 9 taps; for the
    // output centred at source 3.0 the normalized taps over sources
    // 0..=6 are the kernel at -1.25, -0.75, -0.25, 0.25, 0.75, 1.25
    // (and 1.75 for source 6 — the centre sits between pixels 2 and 3).
    let k = |x: f64| bicubic_filter(x);
    let taps: Vec<f64> = (0..7).map(|s| k((s as f64 - 3.0 + 0.5) * 0.5)).collect();
    let total: f64 = taps.iter().sum();
    let want = (200.0 * taps[4..].iter().sum::<f64>() / total).round() as u8;
    let mut row = vec![0u8; 8 * 3];
    row[12..].fill(200);
    let out = resize_bicubic_pillow(&row, 8, 1, 4, 1);
    assert_eq!(out[3], want);
    // Symmetric about the step: the two middle outputs sum to 200.
    assert_eq!(u32::from(out[3]) + u32::from(out[6]), 200);
    // Overshoot on the far sides is clipped into a byte, not wrapped.
    assert!(out[0] <= 2 && out[9] >= 198);
}
