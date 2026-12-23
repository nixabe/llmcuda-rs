use super::*;

/// The byte generator of the Pillow cases: a 64-bit LCG, top byte, per
/// channel in raster order; `smooth` adds it (±16) to a gradient.
fn gen_image(w: u32, h: u32, seed: u64, smooth: bool) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            for c in 0..3u32 {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let r = (s >> 56) as u32;
                let v = if smooth {
                    let base = (x * 255 / (w - 1).max(1) + y * 97 / (h - 1).max(1) + c * 60) % 256;
                    (base + r % 32 + 256 - 16) % 256
                } else {
                    r
                };
                out.push(v as u8);
            }
        }
    }
    out
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// `(w, h, tw, th, seed, smooth, FNV-1a of Pillow's output)`, produced
/// by Pillow 12.3 `Image.frombytes("RGB", (w, h), src).resize((tw,
/// th), Image.LANCZOS)` over [`gen_image`]'s bytes.
const PILLOW_CASES: [(u32, u32, u32, u32, u64, bool, u64); 8] = [
    (37, 23, 50, 31, 1, false, 0x0ecf1b2b1c381649),
    (64, 48, 20, 13, 2, true, 0xf18ab698a3af3a3d),
    (45, 30, 45, 17, 3, false, 0xcc3b9b9076cb7289),
    (30, 40, 71, 40, 4, true, 0xd6e79f52b901f559),
    (100, 7, 28, 28, 5, false, 0xd8440c3e9604cc1a),
    (470, 170, 476, 168, 6, true, 0x3e3a49d41978dffe),
    (300, 200, 28, 56, 7, true, 0x62681aac3359ee4d),
    (5, 4, 3, 2, 8, false, 0x7e73afb4d4998784),
];

#[test]
fn lanczos_matches_pillow() {
    for (w, h, tw, th, seed, smooth, want) in PILLOW_CASES {
        let out = resize_lanczos(&gen_image(w, h, seed, smooth), w, h, tw, th);
        assert_eq!(out.len(), (tw * th * 3) as usize);
        assert_eq!(fnv1a(&out), want, "{w}x{h} -> {tw}x{th}");
    }
    // The smallest case in full, as Pillow printed it.
    assert_eq!(
        resize_lanczos(&gen_image(5, 4, 8, false), 5, 4, 3, 2),
        [
            128, 165, 146, 148, 85, 114, 161, 113, 178, 110, 224, 190, 136, 114, 107, 138, 143, 85
        ]
    );
    let flat = vec![77u8; 9 * 4 * 3];
    assert_eq!(resize_lanczos(&flat, 9, 4, 9, 4), flat);
    assert_eq!(resize_lanczos(&flat, 9, 4, 30, 2), vec![77u8; 30 * 2 * 3]);
}

#[test]
fn grid_size_worked_examples() {
    // Spec §1.2: capped at 1024 cells, 24 x 42 cells.
    assert_eq!(grid_size(1920, 1080, 1024), (1176, 672));
    // 3.57 cells a side: 3x3 and 4x4 tie at d = 0, more tokens wins.
    assert_eq!(grid_size(100, 100, 1024), (112, 112));
    // The golden image: 16.8 x 6.1 cells, 17 x 6 is the closest ratio.
    assert_eq!(grid_size(470, 170, 1024), (476, 168));
    // Exact multiples are kept.
    assert_eq!(grid_size(476, 168, 1024), (476, 168));
    // Tiny: one cell.
    assert_eq!(grid_size(10, 10, 1024), (28, 28));
    // Nothing fits under a zero cap: the rounded fallback, clamped to 1.
    assert_eq!(grid_size(84, 84, 0), (28, 28));
    let (w, h) = grid_size(4000, 3000, 1024);
    assert!((w / CELL) * (h / CELL) <= 1024);
}

/// The server preprocesses with [`super::super::preprocess_image`] for
/// either backend's tower: the same grid and the same bits.
#[test]
fn preprocessing_is_the_other_reference_s() {
    let cfg = llmcuda_model::MuseVisionConfig::muse_glimmer_1_5();
    for (w, h, max) in [
        (470, 170, 1024),
        (64, 48, 1024),
        (1300, 900, 256),
        (56, 28, 1024),
    ] {
        let rgb = gen_image(w, h, 17, true);
        let here = preprocess(&rgb, w, h, max as usize);
        let there = super::super::preprocess_image(&cfg, &rgb, w, h, max).expect("an image");
        assert_eq!(
            (there.grid_w as usize, there.grid_h as usize),
            here.grid(PATCH)
        );
        let patches = patches(&here, PATCH);
        assert_eq!(patches.len(), there.patches.len());
        assert!(
            patches
                .iter()
                .zip(&there.patches)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{w}x{h} at {max}"
        );
    }
}

#[test]
fn preprocess_normalizes_and_patches_in_conv_order() {
    let (w, h) = (56u32, 28u32);
    let mut rgb = Vec::new();
    for y in 0..h {
        for x in 0..w {
            rgb.extend([x as u8 * 4, y as u8 * 9, 255 - x as u8]);
        }
    }
    let pre = preprocess(&rgb, w, h, 1024);
    assert_eq!((pre.width, pre.height), (56, 28));
    assert_eq!(pre.tokens(), 2);
    let norm = |b: u8| (f32::from(b) / 255.0 - 0.5) / 0.5;
    assert_eq!(norm(255), 1.0);
    assert_eq!(norm(0), -1.0);
    let p = patches(&pre, PATCH);
    assert_eq!(p.len(), 8 * 588);
    // Patch (px = 3, py = 1), channel 1, (ky = 5, kx = 9).
    let (x, y) = (3 * 14 + 9, 14 + 5);
    assert_eq!(p[(4 + 3) * 588 + 196 + 5 * 14 + 9], norm(y as u8 * 9));
    assert_eq!(p[(4 + 3) * 588 + 5 * 14 + 9], norm(x as u8 * 4));
}

#[test]
fn global_layers_follow_the_sparse_factor() {
    let cfg = MuseVisionConfig {
        patch: 14,
        merge: 2,
        width: 1536,
        heads: 16,
        layers: 50,
        ffn: 8960,
        eps: 1e-5,
        out: 6656,
        pos_side: 32,
        window: 32,
        global_every: 4,
        rope_theta: 1e4,
        max_tokens: 1024,
    };
    let global: Vec<usize> = (0..50).filter(|&l| cfg.is_global(l)).collect();
    assert_eq!(global, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49]);
    assert_eq!(cfg.head_dim(), 96);
}

#[test]
fn dot4_is_four_dots() {
    let mut rng = crate::rng::Xorshift64Star::new(7);
    for n in [1usize, 7, 8, 9, 63, 588, 1536] {
        let x: Vec<f32> = (0..n).map(|_| rng.next_f32() - 0.5).collect();
        let w: Vec<Vec<f32>> = (0..4)
            .map(|_| (0..n).map(|_| rng.next_f32() - 0.5).collect())
            .collect();
        let got = dot4([&w[0], &w[1], &w[2], &w[3]], &x);
        for k in 0..4 {
            assert_eq!(got[k].to_bits(), dot(&w[k], &x).to_bits());
        }
    }
    // linear agrees with per-element dots, including a ragged column
    // tail and a bias.
    let (rows, n_in, n_out) = (70, 13, 11);
    let x: Vec<f32> = (0..rows * n_in).map(|_| rng.next_f32()).collect();
    let w: Vec<f32> = (0..n_out * n_in).map(|_| rng.next_f32()).collect();
    let b: Vec<f32> = (0..n_out).map(|_| rng.next_f32()).collect();
    let y = linear(&x, n_in, &w, Some(&b));
    for r in 0..rows {
        for o in 0..n_out {
            let want = dot(&w[o * n_in..][..n_in], &x[r * n_in..][..n_in]) + b[o];
            assert_eq!(y[r * n_out + o].to_bits(), want.to_bits());
        }
    }
}

#[test]
fn position_embed_is_identity_on_its_own_grid() {
    let mut rng = crate::rng::Xorshift64Star::new(3);
    let width = 5;
    let table: Vec<f32> = (0..32 * 32 * width).map(|_| rng.next_f32()).collect();
    assert_eq!(position_embed(&table, 32, 32, width), table);
    // Shrinking 32 -> 16 averages neighbour pairs exactly (s = 2i + 0.5).
    let out = position_embed(&table, 16, 1, width);
    let gy = 15; // s = (0 + 0.5) * 32 - 0.5 = 15.5, rows 15 and 16
    for ch in 0..width {
        let at = |y: usize, x: usize| table[(y * 32 + x) * width + ch];
        let want = (at(gy, 0) * 0.5 + at(gy, 1) * 0.5) * 0.5
            + (at(gy + 1, 0) * 0.5 + at(gy + 1, 1) * 0.5) * 0.5;
        assert!((out[ch] - want).abs() < 1e-6);
    }
}

#[test]
fn merge_interleaves_channels_major() {
    let (wp, hp, width) = (4, 2, 3);
    let x: Vec<f32> = (0..wp * hp)
        .flat_map(|t| (0..width).map(move |c| (t * 10 + c) as f32))
        .collect();
    let m = merge(&x, wp, hp, width);
    // Output 0 holds patches 0, 1 (top) and 4, 5 (bottom).
    assert_eq!(
        &m[..12],
        &[0., 10., 40., 50., 1., 11., 41., 51., 2., 12., 42., 52.]
    );
    // Output 1 holds patches 2, 3, 6, 7.
    assert_eq!(m[12..16], [20., 30., 60., 70.]);
}

#[test]
fn rope_2d_matches_the_direct_formula() {
    let (wp, hp, heads, hd) = (5, 3, 2, 96);
    let mut rng = crate::rng::Xorshift64Star::new(11);
    let x: Vec<f32> = (0..wp * hp * heads * hd)
        .map(|_| rng.next_f32() - 0.5)
        .collect();
    let mut y = x.clone();
    rope_2d(&mut y, wp, hp, heads, hd, 1e4);
    for t in 0..wp * hp {
        let pos = [(t % wp + 1) as f64, (t / wp + 1) as f64];
        for h in 0..heads {
            for (half, p) in pos.iter().enumerate() {
                for j in 0..24 {
                    let i = (t * heads + h) * hd + half * 48 + 2 * j;
                    let ang = p * 1e4f64.powf(-2.0 * j as f64 / 48.0);
                    let (s, c) = ang.sin_cos();
                    let (x0, x1) = (f64::from(x[i]), f64::from(x[i + 1]));
                    assert!((f64::from(y[i]) - (x0 * c - x1 * s)).abs() < 2e-5);
                    assert!((f64::from(y[i + 1]) - (x0 * s + x1 * c)).abs() < 2e-5);
                }
            }
        }
    }
}

#[test]
fn windowed_attention_stays_in_its_window() {
    // 34 x 2 patches: columns 0..32 are window 0, 32..34 window 1.
    let (wp, hp, heads, hd) = (34, 2, 2, 8);
    let n = wp * hp;
    assert_eq!(window_of(31, wp, 32), 0);
    assert_eq!(window_of(32, wp, 32), 1);
    assert_eq!(window_of(34 + 33, wp, 32), 1);
    assert_eq!(window_of(5, 70, 32), 0);
    assert_eq!(window_of(70 * 32 + 65, 70, 32), 5);
    let mut rng = crate::rng::Xorshift64Star::new(5);
    let mut r = |len: usize| -> Vec<f32> { (0..len).map(|_| rng.next_f32() - 0.5).collect() };
    let (q, k, v) = (r(n * heads * hd), r(n * heads * hd), r(n * heads * hd));
    let base_w = attention(&q, &k, &v, heads, hd, wp, Some(32));
    let base_g = attention(&q, &k, &v, heads, hd, wp, None);
    // Perturb the value of patch (33, 0), in window 1.
    let mut v2 = v.clone();
    for x in &mut v2[33 * heads * hd..34 * heads * hd] {
        *x += 1.0;
    }
    let w2 = attention(&q, &k, &v2, heads, hd, wp, Some(32));
    let g2 = attention(&q, &k, &v2, heads, hd, wp, None);
    let row = |a: &[f32], t: usize| a[t * heads * hd..(t + 1) * heads * hd].to_vec();
    // Patch (0, 1) is in window 0: windowed output unchanged, global moves.
    assert_eq!(row(&w2, 34), row(&base_w, 34));
    assert_ne!(row(&g2, 34), row(&base_g, 34));
    // Patch (32, 1) is in window 1: both move.
    assert_ne!(row(&w2, 34 + 32), row(&base_w, 34 + 32));
    // Equal keys: the output is the mean of the window's values.
    let k0 = vec![0.25f32; n * heads * hd];
    let out = attention(&q, &k0, &v, heads, hd, wp, Some(32));
    let members = [32usize, 33, 66, 67];
    for d in 0..heads * hd {
        let mean: f32 = members.iter().map(|&t| v[t * heads * hd + d]).sum::<f32>() / 4.0;
        assert!((out[66 * heads * hd + d] - mean).abs() < 1e-6);
    }
}
