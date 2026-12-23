use super::*;
use crate::rng::Xorshift64Star as Rng;

#[test]
fn erf_matches_tabulated_values_far_below_fp32_resolution() {
    // Abramowitz & Stegun table 7.1 / high-precision references.
    for (x, want) in [
        (0.0, 0.0),
        (1e-8, 1.128_379_167_095_512_6e-8),
        (0.1, 0.112_462_916_018_284_89),
        (0.5, 0.520_499_877_813_046_5),
        (1.0, 0.842_700_792_949_714_9),
        (2.0, 0.995_322_265_018_952_7),
        (3.5, 0.999_999_256_901_627_7),
        (5.0, 0.999_999_999_998_462_5),
        (7.0, 1.0),
    ] {
        let got = erf(x);
        assert!(
            (got - want).abs() <= 2e-15 * want.abs(),
            "erf({x}) = {got:e}, want {want:e}"
        );
        assert_eq!(erf(-x), -got, "erf is odd");
    }
    assert!(erf(f64::NAN).is_nan());
}

#[test]
fn gelu_erf_is_the_exact_gelu_not_the_tanh_one() {
    // Phi(1) = 0.8413447460685429; the tanh approximation gives
    // 0.841192 at x = 1, a difference fp32 resolves.
    assert!((f64::from(gelu_erf(1.0)) - 0.841_344_746_068_542_9).abs() < 3e-8);
    assert_eq!(gelu_erf(0.0), 0.0);
    assert!((f64::from(gelu_erf(-1.0)) + 0.158_655_253_931_457_05).abs() < 1e-8);
    assert_eq!(gelu_erf(12.0), 12.0);
    assert_eq!(gelu_erf(-12.0), 0.0);
}

#[test]
fn dot_matches_an_f64_sum_and_handles_a_ragged_tail() {
    let mut rng = Rng::new(7);
    for len in [0usize, 1, 7, 8, 9, 64, 1027] {
        let a: Vec<f32> = (0..len).map(|_| rng.next_f32() - 0.5).collect();
        let b: Vec<f32> = (0..len).map(|_| rng.next_f32() - 0.5).collect();
        let want: f64 = a
            .iter()
            .zip(&b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum();
        assert!((f64::from(dot(&a, &b)) - want).abs() < 1e-5, "len {len}");
    }
}

#[test]
fn layer_norm_standardizes_then_scales_and_shifts() {
    let x = [1.0f32, 2.0, 3.0, 4.0];
    // mean 2.5, population variance 1.25.
    let out = layer_norm(&x, &[2.0; 4], &[0.5; 4], 0.0);
    let s = 1.25f64.sqrt();
    for (o, v) in out.iter().zip(x) {
        let want = (f64::from(v) - 2.5) / s * 2.0 + 0.5;
        assert!((f64::from(*o) - want).abs() < 1e-6);
    }
}

#[test]
fn rope_positions_put_the_class_token_at_the_origin() {
    assert_eq!(rope_position(0, 5), (0, 0));
    assert_eq!(rope_position(1, 5), (1, 1));
    assert_eq!(rope_position(5, 5), (5, 1));
    assert_eq!(rope_position(6, 5), (1, 2));
}

#[test]
fn rope_rotates_the_first_half_by_x_and_the_second_by_y() {
    let mut head: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin()).collect();
    let before = head.clone();

    // The class token's position is the identity.
    rope_2d(&mut head, 0, 0, 10_000.0);
    assert_eq!(head, before);

    // x only: the second half is untouched, and pair i of the first
    // half turns by 3 * 10000^(-i/16).
    rope_2d(&mut head, 3, 0, 10_000.0);
    assert_eq!(head[32..], before[32..]);
    for i in 0..16 {
        let angle = 3.0 * 10_000f64.powf(-(i as f64) / 16.0);
        let (x0, x1) = (f64::from(before[2 * i]), f64::from(before[2 * i + 1]));
        assert!((f64::from(head[2 * i]) - (x0 * angle.cos() - x1 * angle.sin())).abs() < 1e-6);
        assert!((f64::from(head[2 * i + 1]) - (x0 * angle.sin() + x1 * angle.cos())).abs() < 1e-6);
    }

    // y only: the mirror image, with the frequency index restarting.
    let mut head = before.clone();
    rope_2d(&mut head, 0, 5, 10_000.0);
    assert_eq!(head[..32], before[..32]);
    let angle = 5.0 * 10_000f64.powf(-1.0 / 16.0);
    let (x0, x1) = (f64::from(before[34]), f64::from(before[35]));
    assert!((f64::from(head[34]) - (x0 * angle.cos() - x1 * angle.sin())).abs() < 1e-6);
}

#[test]
fn rope_preserves_the_norm_of_every_pair() {
    let mut rng = Rng::new(3);
    let mut head: Vec<f32> = (0..64).map(|_| rng.next_f32() - 0.5).collect();
    let before = head.clone();
    rope_2d(&mut head, 17, 29, 10_000.0);
    for (a, b) in head
        .as_chunks::<2>()
        .0
        .iter()
        .zip(before.as_chunks::<2>().0)
    {
        let (na, nb) = (a[0].hypot(a[1]), b[0].hypot(b[1]));
        assert!((na - nb).abs() < 1e-6);
    }
}

/// A position grid whose channel 0 is the column and channel 1 the row.
fn coordinate_grid(edge: usize) -> Vec<f32> {
    let mut grid = Vec::new();
    for row in 0..edge {
        for col in 0..edge {
            grid.extend([col as f32, row as f32]);
        }
    }
    grid
}

#[test]
fn position_grid_at_its_native_size_is_returned_unchanged() {
    let mut rng = Rng::new(11);
    let grid: Vec<f32> = (0..4 * 4 * 3).map(|_| rng.next_f32()).collect();
    assert_eq!(resized_position_embedding(&grid, 3, 4, 4, 4), grid);
}

#[test]
fn position_resize_uses_half_pixel_centres_and_clamps_the_edges() {
    let grid = coordinate_grid(4);
    // 4 -> 8 columns: src = (i + 0.5) / 2 - 0.5 = -0.25, 0.25, 0.75, ...
    // clamped to [0, 3]. Rows unchanged (4 -> 4).
    let out = resized_position_embedding(&grid, 2, 4, 8, 4);
    let cols: Vec<f32> = out
        .as_chunks::<2>()
        .0
        .iter()
        .take(8)
        .map(|v| v[0])
        .collect();
    assert_eq!(cols, [0.0, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.0]);
    // Raster order: second output row carries source row 1.
    assert_eq!(out[8 * 2 + 1], 1.0);

    // 4 -> 2 rows: src = (i + 0.5) * 2 - 0.5 = 0.5, 2.5 — plain
    // two-tap averages, no antialiasing.
    let out = resized_position_embedding(&grid, 2, 4, 4, 2);
    let rows: Vec<f32> = out
        .as_chunks::<2>()
        .0
        .iter()
        .step_by(4)
        .map(|v| v[1])
        .collect();
    assert_eq!(rows, [0.5, 2.5]);
}

#[test]
fn attention_with_equal_scores_averages_the_values() {
    // Zero queries: every score ties, so each head's output is the
    // mean of the values.
    let (heads, d_head, rows) = (2, 4, 3);
    let hidden = heads * d_head;
    let q = vec![0.0f32; rows * hidden];
    let mut rng = Rng::new(5);
    let k: Vec<f32> = (0..rows * hidden).map(|_| rng.next_f32()).collect();
    let v: Vec<f32> = (0..rows * hidden).map(|_| rng.next_f32()).collect();
    let out = attention(&q, &k, &v, heads, d_head);
    for c in 0..hidden {
        let mean = (0..rows).map(|j| v[j * hidden + c]).sum::<f32>() / rows as f32;
        for i in 0..rows {
            assert!((out[i * hidden + c] - mean).abs() < 1e-6);
        }
    }
}

#[test]
fn attention_scales_scores_by_the_root_of_the_head_width() {
    // One head of width 4, two rows. q = k_0 = [2, 0, 0, 0], k_1 = 0:
    // scores (4, 0) / sqrt(4) = (2, 0).
    let q = [2.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let k = q;
    let v = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let out = attention(&q, &k, &v, 1, 4);
    let p0 = 2f32.exp() / (2f32.exp() + 1.0);
    assert!((out[0] - p0).abs() < 1e-6);
    assert!((out[1] - (1.0 - p0)).abs() < 1e-6);
    // The second row's query is zero: a tie.
    assert!((out[4] - 0.5).abs() < 1e-6);
}

#[test]
fn merge_concatenates_each_window_in_raster_order() {
    // A 4 x 2 grid of 1-wide patches numbered in raster order.
    let patches: Vec<f32> = (0..8).map(|p| p as f32).collect();
    let merged = merge_patches(&patches, 1, 4, 2, 2);
    assert_eq!(merged, [0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0]);
}

#[test]
fn linear_is_row_major_out_by_in() {
    // [[1, 2, 3], [4, 5, 6]] x [1, 0, -1] + [10, 20], twice.
    let w = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = [1.0, 0.0, -1.0, 0.0, 1.0, 0.0];
    assert_eq!(
        linear(&w, Some(&[10.0, 20.0]), 3, &x),
        [8.0, 18.0, 12.0, 25.0]
    );
    assert_eq!(linear(&w, None, 3, &x[..3]), [-2.0, -2.0]);
}

#[test]
fn only_the_llama_cpp_numerics_round_the_pixels_to_half_precision() {
    // One patch whose every value is 1 + 2^-12 — not an F16 value, it
    // rounds to 1 — against a kernel of ones.
    let (cfg, mut w) = tiny();
    w.patch_embed.fill(1.0);
    let image = PreprocessedInklingImage {
        patches: vec![1.0 + 1.0 / 4096.0; 12],
        grid_w: 1,
        grid_h: 1,
    };
    let fp32 = patch_embed(&cfg, &w, &image, InklingVisionNumerics::Fp32);
    let rounded = patch_embed(&cfg, &w, &image, InklingVisionNumerics::LlamaCpp);
    assert_eq!(fp32[0], 12.0 * (1.0 + 1.0 / 4096.0));
    assert_eq!(rounded[0], 12.0);
}

/// A small random tower: 2 blocks, 16 wide, 2 heads of 8, patch 2.
fn tiny() -> (InklingVisionConfig, InklingVisionWeights) {
    let cfg = InklingVisionConfig {
        num_layers: 2,
        hidden_size: 16,
        num_heads: 2,
        ffn_size: 24,
        image_size: 8,
        patch_size: 2,
        projection_dim: 10,
        ..InklingVisionConfig::inkling2_mini()
    };
    let mut rng = Rng::new(2024);
    let mut t = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.next_f32() - 0.5).collect() };
    let (h, f) = (16, 24);
    let blocks = (0..2)
        .map(|_| InklingVisionBlockWeights {
            ln1_w: t(h),
            ln1_b: t(h),
            q_w: t(h * h),
            q_b: t(h),
            k_w: t(h * h),
            k_b: t(h),
            v_w: t(h * h),
            v_b: t(h),
            out_w: t(h * h),
            out_b: t(h),
            ls1: t(h),
            ln2_w: t(h),
            ln2_b: t(h),
            up_w: t(f * h),
            up_b: t(f),
            down_w: t(h * f),
            down_b: t(h),
            ls2: t(h),
        })
        .collect();
    let w = InklingVisionWeights {
        class_embed: t(h),
        class_pos_embed: t(h),
        patch_embed: t(h * 12),
        pos_embed: t(16 * h),
        pre_ln_w: t(h),
        pre_ln_b: t(h),
        blocks,
        mm1_w: t(4 * h * 4 * h),
        mm2_w: t(10 * 4 * h),
    };
    (cfg, w)
}

fn tiny_image(cfg: &InklingVisionConfig, grid_w: u32, grid_h: u32) -> PreprocessedInklingImage {
    let mut rng = Rng::new(99);
    let n = (grid_w * grid_h * cfg.patch_elems()) as usize;
    PreprocessedInklingImage {
        patches: (0..n).map(|_| rng.next_f32() * 2.0 - 1.0).collect(),
        grid_w,
        grid_h,
    }
}

#[test]
fn encode_returns_one_row_per_merged_window_and_taps_every_node() {
    let (cfg, w) = tiny();
    let image = tiny_image(&cfg, 6, 4);
    let mut seen: Vec<(String, usize)> = Vec::new();
    let out = encode_tapped(
        &cfg,
        &w,
        &image,
        InklingVisionNumerics::Fp32,
        &mut |name, value| seen.push((name.to_string(), value.len())),
    );
    assert_eq!(out.len(), 6 * 10);
    assert!(out.iter().all(|v| v.is_finite()));

    assert_eq!(seen.len(), 3 + 2 * 14 + 3);
    assert_eq!(seen[0], ("patch_embd".into(), 24 * 16));
    assert_eq!(seen[1], ("embeddings".into(), 25 * 16));
    assert_eq!(seen[3].0, "layer_inp_normed-0");
    assert_eq!(seen[3 + 14 + 13].0, "layer_out-1");
    let tail: Vec<&str> = seen[31..].iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(tail, ["encoder_out", "pixel_shuffle", "projected"]);
    assert_eq!(seen[32].1, 6 * 64);
}

#[test]
fn the_class_token_reaches_the_output_only_through_attention() {
    // Changing the class embedding must change the patches' output (it
    // is attended to), and the output must carry no row for it.
    let (cfg, mut w) = tiny();
    let image = tiny_image(&cfg, 4, 4);
    let base = encode(&cfg, &w, &image);
    assert_eq!(base.len(), 4 * 10);
    w.class_embed[0] += 1.0;
    assert_ne!(encode(&cfg, &w, &image), base);
}

#[test]
fn patch_positions_matter_through_the_rotary_embedding_alone() {
    // With a constant position grid the only thing telling two patch
    // layouts apart is RoPE: the same 8 patches as 4x2 and as 2x4 must
    // encode differently before the merge.
    let (cfg, mut w) = tiny();
    let row: Vec<f32> = w.pos_embed[..16].to_vec();
    for chunk in w.pos_embed.as_chunks_mut::<16>().0 {
        chunk.copy_from_slice(&row);
    }
    let wide = tiny_image(&cfg, 4, 2);
    let tall = PreprocessedInklingImage {
        grid_w: 2,
        grid_h: 4,
        ..wide.clone()
    };
    let run = |image: &PreprocessedInklingImage| {
        let mut encoder_out = Vec::new();
        encode_tapped(
            &cfg,
            &w,
            image,
            InklingVisionNumerics::Fp32,
            &mut |name, value| {
                if name == "encoder_out" {
                    encoder_out = value.to_vec();
                }
            },
        );
        encoder_out
    };
    let (a, b) = (run(&wide), run(&tall));
    assert_eq!(a.len(), b.len());
    // Patch 0 is at (1, 1) in both; patch 1 is at (2, 1) or (1, 2).
    assert_ne!(a[2 * 16..3 * 16], b[2 * 16..3 * 16]);
}

#[test]
fn the_three_numerics_differ_by_half_precision_rounding_and_no_more() {
    let (cfg, w) = tiny();
    let image = tiny_image(&cfg, 4, 4);
    let run = |numerics| encode_tapped(&cfg, &w, &image, numerics, &mut |_, _| {});
    let fp32 = run(InklingVisionNumerics::Fp32);
    let llama = run(InklingVisionNumerics::LlamaCpp);
    let flash = run(InklingVisionNumerics::LlamaCppFlashAttn);
    assert_eq!(llama, encode(&cfg, &w, &image));
    for (name, a, b) in [("pixels", &llama, &fp32), ("keys/values", &flash, &llama)] {
        assert_ne!(a, b, "{name}");
        let result = crate::compare::compare(a, b);
        assert!(result.max_abs_error < 2e-2, "{name}: {result:?}");
        assert!(result.cosine_similarity > 0.9999, "{name}: {result:?}");
    }
}
