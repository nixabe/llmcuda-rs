use super::*;

fn cfg() -> VisionConfig {
    VisionConfig::qwen3_6_35b_a3b()
}

#[test]
fn already_aligned_sizes_pass_through() {
    assert_eq!(smart_resize(&cfg(), 768, 768), (768, 768));
    assert_eq!(smart_resize(&cfg(), 96, 128), (96, 128));
}

#[test]
fn sizes_round_to_the_nearest_multiple_of_32() {
    assert_eq!(smart_resize(&cfg(), 100, 100), (96, 96));
    assert_eq!(smart_resize(&cfg(), 113, 97), (128, 96));
}

#[test]
fn images_below_the_pixel_floor_scale_up() {
    // 64x64 = 4096 px < 8192 px minimum: beta = sqrt(2), 64*sqrt(2) ≈
    // 90.5, ceil to 96 on both edges.
    assert_eq!(smart_resize(&cfg(), 64, 64), (96, 96));
}

#[test]
fn tiny_images_scale_up_to_the_minimum_budget() {
    // 10x10 = 100 px < 8192 px minimum; beta = sqrt(8192/100) ≈ 9.05,
    // 10*9.05 = 90.5 -> ceil to 96. 96*96 = 9216 >= 8192.
    let (w, h) = smart_resize(&cfg(), 10, 10);
    assert_eq!((w, h), (96, 96));
    assert!(w * h >= MIN_IMAGE_TOKENS * 1024);
}

#[test]
fn huge_images_scale_down_to_the_maximum_budget() {
    let (w, h) = smart_resize(&cfg(), 10_000, 10_000);
    assert!(w * h <= MAX_IMAGE_TOKENS * 1024);
    assert_eq!(w % 32, 0);
    assert_eq!(h % 32, 0);
    // Aspect preserved: square in, square out.
    assert_eq!(w, h);
}

#[test]
fn extreme_aspect_ratios_keep_the_minimum_edge() {
    let (w, h) = smart_resize(&cfg(), 5000, 40);
    assert!(w >= 32 && h >= 32);
    assert_eq!(w % 32, 0);
    assert_eq!(h % 32, 0);
}

#[test]
fn identity_resize_needs_no_interpolation() {
    let cfg = cfg();
    // 96x96 solid color (9216 px, above the floor): every normalized
    // value is exact.
    let rgb = vec![128u8; 96 * 96 * 3];
    let img = preprocess(&cfg, &rgb, 96, 96);
    assert_eq!((img.grid_w, img.grid_h), (6, 6));
    assert_eq!(img.output_tokens(&cfg), 9);
    let expect = (128.0 / 255.0 - 0.5) / 0.5;
    assert!(img.patches.iter().all(|&v| (v - expect).abs() < 1e-6));
}

#[test]
fn channels_are_planar_within_a_patch() {
    let cfg = cfg();
    // Pure red 96x96: R channel = (1.0-0.5)/0.5 = 1, G/B = -1.
    let mut rgb = vec![0u8; 96 * 96 * 3];
    for px in rgb.as_chunks_mut::<3>().0 {
        px[0] = 255;
    }
    let img = preprocess(&cfg, &rgb, 96, 96);
    let plane = (cfg.patch_size * cfg.patch_size) as usize;
    for p in 0..36 {
        let patch = &img.patches[p * 3 * plane..(p + 1) * 3 * plane];
        assert!(patch[..plane].iter().all(|&v| (v - 1.0).abs() < 1e-6));
        assert!(patch[plane..].iter().all(|&v| (v + 1.0).abs() < 1e-6));
    }
}

#[test]
fn patchify_places_pixels_in_cell_order() {
    let cfg = cfg();
    // 96x96, unique value per 16x16 patch: patch (gx,gy) is filled with
    // 24*gy+4*gx. After preprocessing, sequence slot
    // cell_order_index(gx,gy) must hold that value.
    let mut rgb = vec![0u8; 96 * 96 * 3];
    for y in 0..96u32 {
        for x in 0..96u32 {
            let v = ((y / 16) * 24 + (x / 16) * 4) as u8;
            let i = ((y * 96 + x) * 3) as usize;
            rgb[i] = v;
            rgb[i + 1] = v;
            rgb[i + 2] = v;
        }
    }
    let img = preprocess(&cfg, &rgb, 96, 96);
    let patch_len = (3 * cfg.patch_size * cfg.patch_size) as usize;
    for gy in 0..6u32 {
        for gx in 0..6u32 {
            let slot = cell_order_index(gx, gy, 6);
            let got = img.patches[slot * patch_len];
            let raw = (gy * 24 + gx * 4) as f32;
            let expect = (raw / 255.0 - 0.5) / 0.5;
            assert!(
                (got - expect).abs() < 1e-6,
                "patch ({gx},{gy}) at slot {slot}: got {got}, expected {expect}"
            );
        }
    }
}

#[test]
fn a_lowered_ceiling_shrinks_large_images_and_spares_small_ones() {
    let cfg = cfg();
    // 1920x1080 lands over 256 tokens at the model budget; a 256-token
    // ceiling must pull it under while keeping alignment and aspect.
    let (tw, th) = smart_resize_bounded(&cfg, 1920, 1080, 256);
    assert!((tw / 32) * (th / 32) <= 256, "{tw}x{th}");
    assert_eq!(tw % 32, 0);
    assert_eq!(th % 32, 0);
    // A small image is untouched by the ceiling.
    assert_eq!(smart_resize_bounded(&cfg, 96, 96, 256), (96, 96));
    // A ceiling below the model's floor clamps to the floor, and the
    // shrink's floor-rounding still bounds the result by it.
    let (tw, th) = smart_resize_bounded(&cfg, 96, 96, 1);
    assert!((tw / 32) * (th / 32) <= MIN_IMAGE_TOKENS);
    assert!(tw >= 32 && th >= 32);
}

#[test]
fn hf_smart_resize_rounds_ties_to_even_like_python() {
    // 80/32 = 2.5 and 48/32 = 1.5 both round to 2; half-away-from-zero
    // would make the first 96.
    assert_eq!(smart_resize_hf(&cfg(), 80, 48, 0, u64::MAX), Ok((64, 64)));
}

#[test]
fn hf_smart_resize_grows_to_the_processor_floor_and_shrinks_to_the_ceiling() {
    // 100x100: beta = sqrt(65536 / 10000) = 2.56, and 256 is aligned.
    assert_eq!(
        smart_resize_hf(&cfg(), 100, 100, HF_MIN_PIXELS, HF_MAX_PIXELS),
        Ok((256, 256))
    );
    // 4000x3000 under 1 MiP: beta = sqrt(12e6 / 2^20) ~ 3.383, so
    // floor(36.95) and floor(27.71) blocks of 32.
    assert_eq!(
        smart_resize_hf(&cfg(), 4000, 3000, HF_MIN_PIXELS, 1 << 20),
        Ok((1152, 864))
    );
    assert!(smart_resize_hf(&cfg(), 200, 1, 0, u64::MAX).is_ok());
    assert!(smart_resize_hf(&cfg(), 201, 1, 0, u64::MAX).is_err());
}

#[test]
fn an_unchanged_size_resizes_to_the_same_bytes() {
    let src: Vec<u8> = (0..32 * 64 * 3).map(|i| (i * 7 % 251) as u8).collect();
    assert_eq!(resize_bicubic_aa(&src, 32, 64, 32, 64), src);
}

#[test]
fn hf_preprocessing_of_an_aligned_in_range_image_is_the_llama_cpp_one() {
    // 512x384 is aligned and 192 tokens: neither pipeline resizes, so
    // the two agree exactly.
    let cfg = cfg();
    let rgb: Vec<u8> = (0..512 * 384 * 3).map(|i| (i * 31 % 253) as u8).collect();
    let hf = preprocess_hf(&cfg, &rgb, 512, 384, 1024).expect("in range");
    assert_eq!(hf, preprocess_bounded(&cfg, &rgb, 512, 384, 1024));
}

#[test]
fn hf_preprocessing_grows_small_images_and_refuses_what_overflows_the_tower() {
    let cfg = cfg();
    let img = preprocess_hf(&cfg, &[128u8; 96 * 96 * 3], 96, 96, 1024).unwrap();
    assert_eq!(
        (img.grid_w, img.grid_h),
        (16, 16),
        "64 tokens, the processor's floor"
    );
    // 1x150 grows to 32x3136 = 98 tokens; a 64-token ceiling cannot
    // hold it, and shrinking it would no longer be the processor's image.
    let thin = vec![0u8; 150 * 3];
    assert!(preprocess_hf(&cfg, &thin, 1, 150, 1024).is_ok());
    assert!(preprocess_hf(&cfg, &thin, 1, 150, 64).is_err());
}

#[test]
fn output_token_count_stays_within_the_declared_budget() {
    let cfg = cfg();
    for (w, h) in [(48, 48), (640, 480), (1920, 1080), (4096, 4096), (33, 5000)] {
        let (tw, th) = smart_resize(&cfg, w, h);
        let tokens = (tw / 32) * (th / 32);
        assert!(
            (MIN_IMAGE_TOKENS..=MAX_IMAGE_TOKENS).contains(&tokens),
            "{w}x{h} -> {tw}x{th} = {tokens} tokens"
        );
    }
}
