use super::*;

#[test]
fn gelu_matches_known_values() {
    // Spot values against the published tanh approximation.
    assert_eq!(gelu(0.0), 0.0);
    assert!((gelu(1.0) - 0.841192).abs() < 1e-5);
    assert!((gelu(-1.0) + 0.158808).abs() < 1e-5);
    assert!((gelu(3.0) - 2.996363).abs() < 1e-5);
}

#[test]
fn layer_norm_zero_means_and_unit_scales() {
    let x = vec![1.0, 2.0, 3.0, 4.0];
    let w = vec![1.0; 4];
    let b = vec![0.0; 4];
    let out = layer_norm(&x, &w, &b, 0.0);
    let mean: f32 = out.iter().sum::<f32>() / 4.0;
    let var: f32 = out.iter().map(|v| v * v).sum::<f32>() / 4.0;
    assert!(mean.abs() < 1e-6);
    assert!((var - 1.0).abs() < 1e-5);
}

#[test]
fn vision_rope_at_origin_is_identity() {
    let mut head: Vec<f32> = (0..72).map(|i| (i as f32 * 0.31).sin()).collect();
    let orig = head.clone();
    vision_rope(&mut head, 0, 0, 10_000.0);
    assert_eq!(head, orig);
}

#[test]
fn vision_rope_row_only_moves_first_half_pairs() {
    let base: Vec<f32> = (0..72).map(|i| (i as f32 * 0.17).cos()).collect();
    let mut moved = base.clone();
    vision_rope(&mut moved, 5, 0, 10_000.0);
    for j in 0..36 {
        let changed = moved[j] != base[j] || moved[j + 36] != base[j + 36];
        assert_eq!(changed, j < 18, "pair {j}");
    }
}

#[test]
fn pos_embed_resize_to_native_grid_is_identity() {
    // grid_edge=4 stand-in: resizing 4×4 -> 4×4 must reproduce the
    // grid exactly (modulo the cell reorder).
    let hidden = 2usize;
    let edge = 4usize;
    let grid: Vec<f32> = (0..edge * edge * hidden).map(|i| i as f32).collect();
    let out = resized_pos_embed(&grid, hidden, edge, 4, 4);
    for y in 0..4u32 {
        for x in 0..4u32 {
            let dst = cell_order_index(x, y, 4) * hidden;
            let src = (y as usize * edge + x as usize) * hidden;
            assert_eq!(&out[dst..dst + hidden], &grid[src..src + hidden]);
        }
    }
}

#[test]
fn pos_embed_resize_corners_are_exact() {
    // Align-corners: output corners equal input corners regardless of
    // scale.
    let hidden = 1usize;
    let edge = 48usize;
    let grid: Vec<f32> = (0..edge * edge).map(|i| (i as f32).sqrt()).collect();
    let (gh, gw) = (6u32, 10u32);
    let out = resized_pos_embed(&grid, hidden, edge, gh, gw);
    let corner = |x: u32, y: u32| out[cell_order_index(x, y, gw)];
    assert_eq!(corner(0, 0), grid[0]);
    assert_eq!(corner(gw - 1, 0), grid[edge - 1]);
    assert_eq!(corner(0, gh - 1), grid[(edge - 1) * edge]);
    assert_eq!(corner(gw - 1, gh - 1), grid[edge * edge - 1]);
}

fn tiny_cfg() -> VisionConfig {
    VisionConfig {
        num_layers: 2,
        hidden_size: 8,
        num_heads: 2,
        ffn_size: 16,
        image_size: 64,
        patch_size: 16,
        temporal_patch_size: 2,
        spatial_merge: 2,
        projection_dim: 6,
        ln_eps: 1e-6,
        rope_theta: 10_000.0,
        image_mean: [0.5; 3],
        image_std: [0.5; 3],
    }
}

fn tiny_weights(cfg: &VisionConfig, seed: u64) -> VisionWeights {
    use crate::rng::Xorshift64Star;
    let mut rng = Xorshift64Star::new(seed);
    let h = cfg.hidden_size as usize;
    let ffn = cfg.ffn_size as usize;
    let patch = (cfg.patch_elems() / cfg.temporal_patch_size) as usize;
    let edge = cfg.pos_grid_edge() as usize;
    let merged = cfg.merger_input_dim() as usize;
    let proj = cfg.projection_dim as usize;
    let mut v = |n: usize| rng.vec_f32(n, -0.1, 0.1);
    VisionWeights {
        patch_embed: v(patch * h),
        patch_embed_frames: None,
        patch_bias: v(h),
        pos_embed: v(edge * edge * h),
        blocks: (0..cfg.num_layers)
            .map(|_| VisionBlockWeights {
                ln1_w: v(h).iter().map(|x| 1.0 + x).collect(),
                ln1_b: v(h),
                qkv_w: v(h * 3 * h),
                qkv_b: v(3 * h),
                out_w: v(h * h),
                out_b: v(h),
                ln2_w: v(h).iter().map(|x| 1.0 + x).collect(),
                ln2_b: v(h),
                up_w: v(h * ffn),
                up_b: v(ffn),
                down_w: v(ffn * h),
                down_b: v(h),
            })
            .collect(),
        post_ln_w: v(h).iter().map(|x| 1.0 + x).collect(),
        post_ln_b: v(h),
        fc1_w: v(merged * merged),
        fc1_b: v(merged),
        fc2_w: v(merged * proj),
        fc2_b: v(proj),
    }
}

#[test]
fn encode_produces_the_expected_shape() {
    let cfg = tiny_cfg();
    let w = tiny_weights(&cfg, 3);
    let patch = (cfg.patch_elems() / cfg.temporal_patch_size) as usize;
    let (gh, gw) = (2u32, 4u32);
    let patches = vec![0.25f32; (gh * gw) as usize * patch];
    let out = encode(&cfg, &w, &patches, gh, gw);
    assert_eq!(
        out.len(),
        cfg.output_tokens(gh, gw) as usize * cfg.projection_dim as usize
    );
    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
fn encode_is_deterministic_and_input_sensitive() {
    let cfg = tiny_cfg();
    let w = tiny_weights(&cfg, 5);
    let patch = (cfg.patch_elems() / cfg.temporal_patch_size) as usize;
    let patches = vec![0.5f32; 8 * patch];
    let a = encode(&cfg, &w, &patches, 2, 4);
    let b = encode(&cfg, &w, &patches, 2, 4);
    assert_eq!(a, b);
    let mut patches2 = patches;
    patches2[0] += 0.1;
    let c = encode(&cfg, &w, &patches2, 2, 4);
    assert_ne!(a, c);
}

#[test]
fn attention_mixes_across_every_patch() {
    // Bidirectional attention: perturbing the LAST patch must change
    // the FIRST output token. A causal implementation would not.
    let cfg = tiny_cfg();
    let w = tiny_weights(&cfg, 9);
    let patch = (cfg.patch_elems() / cfg.temporal_patch_size) as usize;
    let patches = vec![0.1f32; 8 * patch];
    let a = encode(&cfg, &w, &patches, 2, 4);
    let mut patches2 = patches;
    let last = patches2.len() - 1;
    patches2[last] = 0.9;
    let b = encode(&cfg, &w, &patches2, 2, 4);
    let first_token = cfg.projection_dim as usize;
    assert_ne!(&a[..first_token], &b[..first_token]);
}

/// A tower whose two slices differ, their sum the image's.
fn with_frames(mut w: VisionWeights) -> VisionWeights {
    let first: Vec<f32> = w.patch_embed.iter().map(|v| (v * 64.0).round()).collect();
    let second: Vec<f32> = first.iter().map(|v| 3.0 - v * 2.0).collect();
    // Whole numbers, so that the sum is exact.
    w.patch_embed = first.iter().zip(&second).map(|(a, b)| a + b).collect();
    w.patch_embed_frames = Some([first, second]);
    w
}

#[test]
fn a_pair_of_one_frame_is_that_image() {
    let cfg = tiny_cfg();
    let w = with_frames(tiny_weights(&cfg, 21));
    let patch = (cfg.patch_elems() / cfg.temporal_patch_size) as usize;
    let mut rng = crate::rng::Xorshift64Star::new(4);
    let mut frame = || -> Vec<f32> {
        // Eighths, exact as well.
        let v = rng.vec_f32(8 * patch, -8.0, 8.0);
        v.iter().map(|v| v.round() / 8.0).collect()
    };
    let (a, b) = (frame(), frame());
    let pair = |a: &[f32], b: &[f32]| encode(&cfg, &w, &[a, b].concat(), 2, 4);
    let image = encode(&cfg, &w, &a, 2, 4);
    let r = crate::compare::compare(&pair(&a, &a), &image);
    assert!(r.max_abs_error < 1e-4, "{r}");
    // Each frame goes through a slice of its own.
    assert_ne!(pair(&a, &b), pair(&b, &a));
    assert_ne!(pair(&a, &b), image);
}
