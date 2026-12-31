//! Differential test: the device vision tower against the scalar
//! reference, at a small synthetic geometry and at the real mmproj.
//!
//! The reference (`llmcuda_kernels::vision::encode`) is itself validated
//! against llama.cpp executing the same mmproj file
//! (`llmcuda-kernels/tests/vision_golden.rs`), so agreement here chains the
//! device path back to upstream.
//!
//! ## Tolerances
//!
//! The device path stores every activation as f16 (matching llama.cpp's
//! CUDA clip path) while the reference is scalar f32, so this is *not* a
//! same-formula fp32 comparison: 27 blocks of f16 rounding compound.
//! The gates below were set from measurement — see each assertion — and
//! cosine similarity is the primary gate, per `docs/TESTING.md`, with
//! max-abs quoted against the observed value on the real weights.
//!
//! SKIPS without a driver, an sm_75 device, or (for the real-weights case)
//! the mmproj file.

use super::on::{Context, Device, DeviceInfo, driver_available};

use llmcuda_backend::Backend;
use std::path::PathBuf;
use std::sync::Arc;

use super::on::kernels::vision::VisionKernels;
use super::on::kernels::vision_attention::VisionAttention;
use super::on::qwen_vision::{VisionForward, load_vision_weights};
use half::f16;
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::inkling_vision::attention as reference_attention;
use llmcuda_kernels::rng::Xorshift64Star;
use llmcuda_kernels::vision::tower::{VisionBlockWeights, VisionWeights, encode};
use llmcuda_kernels::vision::{PreprocessedImage, preprocess, video};
use llmcuda_model::VisionConfig;

const DEFAULT_MMPROJ_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Qwen3.6-35B-A3B-GGUF/mmproj-F16.gguf"
);

fn setup() -> Option<Arc<Context>> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return None;
    }
    let ctx = match Device::open(0) {
        Ok(ctx) => ctx,
        Err(e) => {
            println!("SKIPPED: could not create a context on device 0: {e}");
            return None;
        }
    };
    match DeviceInfo::from_context(0, &ctx) {
        Ok(info) if info.is_supported() => Some(ctx),
        Ok(_) => {
            println!("SKIPPED: device 0 is below the sm_75 minimum");
            None
        }
        Err(e) => {
            println!("SKIPPED: could not probe device 0: {e}");
            None
        }
    }
}

fn tiny_cfg() -> VisionConfig {
    VisionConfig {
        num_layers: 3,
        hidden_size: 64,
        num_heads: 2,
        ffn_size: 128,
        image_size: 64, // 4x4 position grid
        patch_size: 16,
        temporal_patch_size: 2,
        spatial_merge: 2,
        projection_dim: 32,
        ln_eps: 1e-6,
        rope_theta: 10_000.0,
        image_mean: [0.5; 3],
        image_std: [0.5; 3],
    }
}

fn tiny_weights(cfg: &VisionConfig, seed: u64) -> VisionWeights {
    let mut rng = Xorshift64Star::new(seed);
    let h = cfg.hidden_size as usize;
    let ffn = cfg.ffn_size as usize;
    let patch = (cfg.patch_elems() / cfg.temporal_patch_size) as usize;
    let edge = cfg.pos_grid_edge() as usize;
    let merged = cfg.merger_input_dim() as usize;
    let proj = cfg.projection_dim as usize;
    let mut v = |n: usize| rng.vec_f32(n, -0.08, 0.08);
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

/// The shared qwen3vl tower with the file's one model-dependent width
/// (see `VisionConfig::for_model`): 2048 for Qwen3.6-35B-A3B, 4096 for
/// Clef-Flash.
fn file_cfg(file: &llmcuda_gguf::GgufFile) -> VisionConfig {
    VisionConfig {
        projection_dim: file
            .get_u32("clip.vision.projection_dim")
            .expect("mmproj declares its projection width"),
        ..VisionConfig::qwen3_6_35b_a3b()
    }
}

/// A 96x96 gradient image through the real preprocessing: 6x6 patch
/// grid, 9 output tokens.
fn gradient_image(cfg: &VisionConfig) -> PreprocessedImage {
    let mut rgb = vec![0u8; 96 * 96 * 3];
    for y in 0..96u32 {
        for x in 0..96u32 {
            let i = ((y * 96 + x) * 3) as usize;
            rgb[i] = (x * 255 / 95) as u8;
            rgb[i + 1] = (y * 255 / 95) as u8;
            rgb[i + 2] = ((x + y) * 255 / 190) as u8;
        }
    }
    let image = preprocess(cfg, &rgb, 96, 96);
    assert_eq!((image.grid_h, image.grid_w), (6, 6));
    image
}

#[test]
fn device_tower_matches_the_reference_at_a_synthetic_geometry() {
    let Some(ctx) = setup() else { return };
    let stream = Device::default_stream(&ctx);
    let cfg = tiny_cfg();
    let weights = tiny_weights(&cfg, 11);
    let mut fwd =
        VisionForward::new(&ctx, stream, &cfg, &weights, 64).expect("device tower builds");

    // A non-square grid exercises the position-embedding resize, the rope
    // row/col split, and the cell ordering asymmetrically.
    let patch_len = (cfg.patch_elems() / cfg.temporal_patch_size) as usize;
    let (gh, gw) = (4u32, 8u32);
    let mut rng = Xorshift64Star::new(23);
    let image = PreprocessedImage {
        patches: rng.vec_f32((gh * gw) as usize * patch_len, -1.0, 1.0),
        grid_h: gh,
        grid_w: gw,
    };

    let device = fwd.encode_to_host(&image).expect("device encode");
    let reference = encode(&cfg, &weights, &image.patches, gh, gw);

    let result = compare(&device, &reference);
    println!(
        "tiny: max_abs {:.3e}  max_rel {:.3e}  cosine {:.6}",
        result.max_abs_error, result.max_rel_error, result.cosine_similarity
    );
    // Measured on this geometry: max_abs 1.1e-3, cosine 1.000000. The
    // gates leave ~4x headroom without admitting a transposed weight or a
    // head-offset bug, both of which push cosine far below 0.99.
    assert!(result.cosine_similarity > 0.9999, "cosine degraded");
    assert!(result.max_abs_error < 8e-3, "max_abs degraded");
}

/// [`tiny_weights`] of a tower that takes video: two slices of the patch
/// embedding that have nothing to do with each other.
fn tiny_video_weights(cfg: &VisionConfig, seed: u64) -> VisionWeights {
    let mut weights = tiny_weights(cfg, seed);
    let mut rng = Xorshift64Star::new(seed + 1);
    let slices = [(); 2].map(|()| rng.vec_f32(weights.patch_embed.len(), -0.06, 0.06));
    let sum = slices[0].iter().zip(&slices[1]).map(|(a, b)| a + b);
    weights.patch_embed = sum.collect();
    weights.patch_embed_frames = Some(slices);
    weights
}

/// Two frames, through a slice each, and an image after them, through the
/// sum: neither may see what the other left.
#[test]
fn a_pair_of_frames_matches_the_reference_at_a_synthetic_geometry() {
    let Some(ctx) = setup() else { return };
    let cfg = tiny_cfg();
    let weights = tiny_video_weights(&cfg, 17);
    let tower = |weights: &VisionWeights| {
        VisionForward::new(&ctx, Device::default_stream(&ctx), &cfg, weights, 64)
            .expect("device tower builds")
    };
    let mut fwd = tower(&weights);
    let patch_len = (cfg.patch_elems() / cfg.temporal_patch_size) as usize;
    let (gh, gw) = (4u32, 8u32);
    let mut rng = Xorshift64Star::new(29);
    let mut input = |frames: usize| PreprocessedImage {
        patches: rng.vec_f32(frames * (gh * gw) as usize * patch_len, -1.0, 1.0),
        grid_h: gh,
        grid_w: gw,
    };
    let (pair, image) = (input(2), input(1));
    for (what, input) in [("pair", &pair), ("image", &image), ("pair again", &pair)] {
        let device = fwd.encode_to_host(input).expect("device encode");
        let reference = encode(&cfg, &weights, &input.patches, gh, gw);
        let r = compare(&device, &reference);
        println!("tiny {what}: {r}");
        // As an image alone measures.
        assert!(r.cosine_similarity > 0.9999, "{what}: {r}");
        assert!(r.max_abs_error < 8e-3, "{what}: {r}");
    }
    // The frames are told apart, and a tower for images refuses them.
    let n = pair.patches.len() / 2;
    let (first, second) = pair.patches.split_at(n);
    let turned = PreprocessedImage {
        patches: [second, first].concat(),
        ..pair.clone()
    };
    let (one, other) = (fwd.encode_to_host(&pair), fwd.encode_to_host(&turned));
    assert_ne!(one.unwrap(), other.unwrap());
    let mut blind = tower(&tiny_weights(&cfg, 17));
    assert!(blind.encode_to_host(&pair).is_err());
}

/// Pairs of frames of real clips through the real mmproj, against
/// llama.cpp's own rows of them (`tools/oracle/capture_qwen_video.cpp`).
///
/// SKIPS without the captures (`LLMCUDA_QWEN_VIDEO_GOLDEN_DIR`) or the mmproj
/// they were made with (`LLMCUDA_MMPROJ`).
#[test]
fn a_pair_of_frames_matches_llama_cpp_on_the_real_mmproj() {
    let Some(ctx) = setup() else { return };
    let captures = llmcuda_kernels::capture::captures_in("LLMCUDA_QWEN_VIDEO_GOLDEN_DIR");
    let path = std::env::var_os("LLMCUDA_MMPROJ").map_or(DEFAULT_MMPROJ_PATH.into(), PathBuf::from);
    if captures.is_empty() || !path.exists() {
        println!("SKIPPED: no captures, or no mmproj at {}", path.display());
        return;
    }
    let file = llmcuda_gguf::GgufFile::open(&path).expect("mmproj parses");
    let cfg = file_cfg(&file);
    let weights = load_vision_weights(&file, &cfg, true).expect("mmproj loads");
    let stream = Device::default_stream(&ctx);
    let mut fwd = VisionForward::new(&ctx, stream, &cfg, &weights, 1024).expect("it builds");
    let mut compared = 0;
    for (name, capture) in captures {
        for p in 0.. {
            let Some(input) = capture.get(&format!("inp_raw.{p}")) else {
                break;
            };
            let (w, h) = (input.ne[0] as u32, input.ne[1] as u32);
            let pair = video::pair_from_raster(&cfg, &input.f32(), w, h);
            let got = fwd.encode_to_host(&pair).expect("device encode");
            let want = capture.get(&format!("output.{p}")).expect("its rows").f32();
            let r = compare(&got, &want);
            println!("{name} pair {p}, {w}x{h} of {} frames: {r}", input.ne[3]);
            assert_eq!(r.non_finite_count, 0);
            // Measured: cosine 0.999977 and max_abs 9.6e-3 at worst, on a
            // pair of 80 rows.
            assert!(r.cosine_similarity > 0.9998, "{name} pair {p}: {r}");
            assert!(r.max_abs_error < 5e-2, "{name} pair {p}: {r}");
            compared += 1;
        }
    }
    assert!(compared > 0, "the captures have no encoded pair");
}

/// Every size of head an encoder here has, and one that no kernel is made
/// for; all rows together and windows of them, of counts that fill the
/// kernel's tiles of 128 and 256 queries by 32 keys and that do not.
#[test]
fn the_attention_matches_the_reference() {
    let Some(ctx) = setup() else {
        return;
    };
    let stream = Device::default_stream(&ctx);
    let kernels = VisionKernels::new(&ctx, stream.clone()).expect("the kernels load");
    let runs: [&[usize]; 5] = [&[1], &[300], &[256, 32], &[7, 129, 64, 33], &[8, 520]];
    let mut rng = Xorshift64Star::new(0xA77E_4710);
    for (heads, d) in [(3, 64), (2, 72), (3, 96), (2, 128), (5, 16)] {
        let hidden = heads * d;
        let attention = VisionAttention::new(&ctx, heads, d).expect("the attention builds");
        let mut room = attention.room(&stream, 528).expect("room for its rows");
        for lens in runs {
            let rows: usize = lens.iter().sum();
            // Scores some units apart, so that maxima move and few keys
            // carry a row.
            let mut values = |scale: f32| -> Vec<f32> {
                let of = |v: f32| f16::from_f32(v * scale).to_f32();
                (0..rows * hidden)
                    .map(|_| of(rng.next_f32_range(-1.0, 1.0)))
                    .collect()
            };
            let (q, k, v) = (values(3.0), values(3.0), values(1.0));
            let mut packed = Vec::with_capacity(rows * 3 * hidden);
            for row in 0..rows {
                for part in [&q, &k, &v] {
                    let of_row = &part[row * hidden..][..hidden];
                    packed.extend(of_row.iter().map(|&v| f16::from_f32(v)));
                }
            }
            let packed = Device::upload(&stream, &packed).expect("uploads");
            // One row more than there are, which stays as it is.
            let before = vec![f16::from_f32(-77.0); (rows + 1) * hidden];
            let mut out = Device::upload(&stream, &before).expect("uploads");
            attention.lay_out(&stream, &mut room, lens).unwrap();
            attention
                .run(&kernels, &stream, &mut room, &packed, &mut out)
                .expect("the attention runs");
            let out = Device::download(&stream, &out).expect("reads back");
            assert_eq!(
                out[rows * hidden..],
                before[rows * hidden..],
                "past the end"
            );
            let got: Vec<f32> = out[..rows * hidden].iter().map(|v| v.to_f32()).collect();
            let (mut want, mut from) = (Vec::new(), 0);
            for len in lens {
                let of = |part: &'_ [f32]| part[from * hidden..][..len * hidden].to_vec();
                want.extend(reference_attention(&of(&q), &of(&k), &of(&v), heads, d));
                from += len;
            }
            let r = compare(&got, &want);
            let turned = 1.0 - f64::from(r.cosine_similarity);
            println!(
                "{heads} heads of {d}, runs {lens:?}: max-abs {:.2e}, 1-cos {turned:.2e}",
                r.max_abs_error
            );
            assert_eq!(r.non_finite_count, 0);
            assert!(
                r.max_abs_error < 4e-3 && turned < 2e-6,
                "{heads}x{d} {lens:?}"
            );
        }
    }
}

#[test]
fn device_tower_matches_the_reference_on_the_real_mmproj() {
    let Some(ctx) = setup() else { return };
    let path = std::env::var_os("LLMCUDA_MMPROJ")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_MMPROJ_PATH));
    if !path.exists() {
        println!("SKIPPED: mmproj not found at {}", path.display());
        return;
    }
    let file = llmcuda_gguf::GgufFile::open(&path).expect("mmproj parses");
    let cfg = file_cfg(&file);
    let weights = load_vision_weights(&file, &cfg, false).expect("mmproj loads");

    let stream = Device::default_stream(&ctx);
    let mut fwd =
        VisionForward::new(&ctx, stream, &cfg, &weights, 256).expect("device tower builds");
    let image = gradient_image(&cfg);

    let device = fwd.encode_to_host(&image).expect("device encode");
    let reference = encode(&cfg, &weights, &image.patches, image.grid_h, image.grid_w);

    let result = compare(&device, &reference);
    println!(
        "real: max_abs {:.3e}  max_rel {:.3e}  cosine {:.6}",
        result.max_abs_error, result.max_rel_error, result.cosine_similarity
    );
    // 27 blocks of f16 activation rounding against scalar f32; measured
    // max_abs 1.02e-2, cosine 0.999990 (max_rel is uninformative here —
    // near-zero elements, the gdn_differential.rs trap). Gates leave ~5x
    // headroom on max_abs without admitting a transposed weight or a
    // head-offset bug, which push cosine far below 0.99.
    assert!(result.cosine_similarity > 0.999, "cosine degraded");
    assert!(result.max_abs_error < 5e-2, "max_abs degraded");
}

/// The tower's matrices by name — every tensor a Q8_0 export may quantize.
fn matrices(w: &VisionWeights) -> Vec<(String, &[f32])> {
    let mut out: Vec<(String, &[f32])> = w
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(l, b)| {
            [
                ("attn_qkv", &b.qkv_w),
                ("attn_out", &b.out_w),
                ("ffn_up", &b.up_w),
                ("ffn_down", &b.down_w),
            ]
            .map(|(name, t)| (format!("v.blk.{l}.{name}"), t.as_slice()))
        })
        .collect();
    out.push(("mm.0".into(), &w.fc1_w));
    out.push(("mm.2".into(), &w.fc2_w));
    out
}

/// A Q8_0 mmproj against the f16 export of the same checkpoint.
///
/// `device_tower_matches_the_reference_on_the_real_mmproj` cannot see a
/// loader bug — both of its sides read `load_vision_weights`. Two exports
/// of one checkpoint can: each dequantized matrix must sit inside Q8_0's
/// own error bound of its f16 twin, and the towers built from each must
/// agree on an image. Measured on Clef-Flash's block-5 matrices, a clean
/// load sits at 0.48 steps; swapping two blocks of one row reads 30-38,
/// a transposed matrix ~130.
///
/// Needs both files: `LLMCUDA_MMPROJ_Q8_0` and `LLMCUDA_MMPROJ_F16` (the
/// export commands are in docs/MODEL.md's Clef section). The weight
/// bounds need no device; the tower comparison SKIPS without one.
#[test]
fn q8_0_mmproj_tracks_its_f16_export() {
    let paths = ["LLMCUDA_MMPROJ_Q8_0", "LLMCUDA_MMPROJ_F16"].map(std::env::var_os);
    let [Some(q8_path), Some(f16_path)] = paths else {
        println!("SKIPPED: set LLMCUDA_MMPROJ_Q8_0 and LLMCUDA_MMPROJ_F16");
        return;
    };
    let q8_file = llmcuda_gguf::GgufFile::open(&q8_path).expect("q8_0 mmproj parses");
    let f16_file = llmcuda_gguf::GgufFile::open(&f16_path).expect("f16 mmproj parses");
    let cfg = file_cfg(&q8_file);
    assert_eq!(
        cfg.projection_dim,
        file_cfg(&f16_file).projection_dim,
        "the two files are not exports of one tower"
    );
    let quantized = (0..cfg.num_layers)
        .flat_map(|l| {
            ["attn_qkv", "attn_out", "ffn_up", "ffn_down"].map(|t| format!("v.blk.{l}.{t}.weight"))
        })
        .chain(["mm.0.weight".into(), "mm.2.weight".into()])
        .filter(|n| q8_file.tensor(n).unwrap().ggml_type == llmcuda_gguf::GgmlType::Q8_0)
        .count();
    assert!(quantized > 0, "LLMCUDA_MMPROJ_Q8_0 holds no Q8_0 matrix");

    let q8 = load_vision_weights(&q8_file, &cfg, false).expect("q8_0 mmproj loads");
    let f16 = load_vision_weights(&f16_file, &cfg, false).expect("f16 mmproj loads");

    // Q8_0 rounds to the nearest step `d = amax_block / 127`, then stores
    // `d` as f16: |error| <= d/2 + 127 * 2^-11 * d < 0.57 d, and
    // d <= amax_tensor / 127. Bound per tensor at 0.6 * amax / 127.
    let mut worst_ratio = 0.0f32;
    let mut worst_cosine = 1.0f64;
    for ((name, a), (_, b)) in matrices(&q8).into_iter().zip(matrices(&f16)) {
        let amax = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let r = compare(a, b);
        let ratio = r.max_abs_error as f32 / (amax / 127.0);
        worst_ratio = worst_ratio.max(ratio);
        worst_cosine = worst_cosine.min(r.cosine_similarity as f64);
        assert!(
            ratio < 0.6,
            "{name}: max_abs {:.3e} is {ratio:.2} Q8_0 steps (amax {amax:.3e})",
            r.max_abs_error
        );
    }
    println!(
        "weights: {quantized} Q8_0 matrices; worst max_abs {worst_ratio:.3} steps, \
         worst cosine {worst_cosine:.7}"
    );

    let Some(ctx) = setup() else { return };
    let image = gradient_image(&cfg);
    let encode_with = |w: &VisionWeights| {
        VisionForward::new(&ctx, Device::default_stream(&ctx), &cfg, w, 256)
            .expect("device tower builds")
            .encode_to_host(&image)
            .expect("device encode")
    };
    let (q8_out, f16_out) = (encode_with(&q8), encode_with(&f16));
    let r = compare(&q8_out, &f16_out);
    let amax = f16_out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!(
        "tower q8_0 vs f16: max_abs {:.3e} (of |out| <= {amax:.2})  cosine {:.6}",
        r.max_abs_error, r.cosine_similarity
    );
    // What Q8_0 costs the embeddings, through 27 blocks; the per-matrix
    // bound above is the sharp layout check. Measured on Clef-Flash's two
    // exports: max_abs 1.17e-1 against |out| <= 18.7, cosine 0.999973.
    // Gates leave ~7x on 1 - cosine and ~4x on max_abs.
    assert!(r.cosine_similarity > 0.9998, "q8_0 tower diverged from f16");
    assert!(r.max_abs_error < 0.5, "q8_0 tower max_abs degraded");
}
