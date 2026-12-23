//! Muse Glimmer 1.5's device encoder against its CPU reference and against
//! llama.cpp's own execution, on the real mmproj file.
//!
//! The reference (`llmcuda_kernels::muse_vision`) is itself held to
//! llama.cpp's tensors by `llmcuda-kernels/tests/muse_vision_golden.rs`.
//! This is the device's distance from both. The device keeps binary16
//! weights and activations where the reference keeps fp32.
//!
//! Two kinds of bound, because the encoder has two regimes:
//!
//! - **Through block 32** the residual stream is tame, and the device holds
//!   it to the reference tightly: measured `1 - cosine` at most 4.4e-6 over
//!   the stream and 5.0e-5 on its worst patch, across one window, two, and
//!   a frame pair.
//! - **From block 33 on** two channels (1082 and 1265) carry massive
//!   activations, reaching about 194,000 in the last block, and those blocks
//!   amplify any arithmetic difference: the reference itself, in fp32,
//!   drifts from llama.cpp there by 72 at block 34 and by 82,000 on the
//!   massive channel at block 50, and lands 1 - 3.3e-3 from llama.cpp's
//!   output. The post-norm divides each patch by a deviation those channels
//!   dominate, so a token whose massive value moved is rescaled whole. The
//!   final rows' bounds are therefore loose, set from the measurements
//!   beside them; agreement of the language model's answer is checked end
//!   to end, not here.
//!
//! Needs a device and the mmproj (`LLMCUDA_MUSE_MMPROJ`, default the
//! in-tree model directory); SKIPS without either. The comparison with
//! llama.cpp also needs `LLMCUDA_MUSE_VISION_GOLDEN_DIR` (see the golden
//! test's documentation) and SKIPS without it.
#![cfg(feature = "cuda")]

use std::path::{Path, PathBuf};

use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::models::muse_glimmer::cuda::vision::MuseVisionForward;
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::muse_vision::{
    MuseVisionNumerics, MuseVisionWeights, PreprocessedMuseImage, encode_tapped, preprocess_image,
    preprocess_pair, window_order,
};
use llmcuda_model::MuseVisionConfig;

/// Device rows against the fp32 reference's, relative max-abs and cosine.
/// Measured worst: `1 - cosine` 2.0e-3 and 0.167 relative (900x200). The
/// cosine is the bound; max-abs, which one rescaled token sets, is only
/// capped.
const REFERENCE: (f32, f32) = (0.5, 1.0 - 1e-2);
/// Device rows against llama.cpp's CPU backend. Measured worst: `1 -
/// cosine` 2.6e-3 and 7.9e-2 relative (gradient 333x207), where llama.cpp's
/// output and the fp32 reference's are themselves 1 - 3.3e-3 apart.
const LLAMA: (f32, f32) = (0.5, 1.0 - 1e-2);
/// The residual after block 32 against the reference's, whole and on its
/// worst patch (`1 - cosine`).
const TAME: (f64, f64) = (2e-5, 1e-4);
/// The last block before the massive activations.
const TAME_BLOCKS: usize = 32;
/// The most patches a frame has here: a 1280x720 frame pair, 84x48.
const MAX_PATCHES: usize = 4096;

fn mmproj() -> Option<GgufFile> {
    let path = std::env::var_os("LLMCUDA_MUSE_MMPROJ")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                "../../models/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf",
            )
        });
    if !path.exists() {
        println!("SKIPPED: {} is not on this host", path.display());
        return None;
    }
    Some(GgufFile::open(&path).expect("the mmproj opens"))
}

/// A deterministic RGB image with structure at several scales.
fn image(width: u32, height: u32, seed: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let checker = ((x / 16 + y / 16 + seed) % 2) * 90;
            rgb.push(((x * 255 / width.max(1)) / 2 + checker) as u8);
            rgb.push(((y * 255 / height.max(1)) / 2 + checker) as u8);
            rgb.push((((x * 7 + y * 13 + seed * 31) % 251) / 2 + checker) as u8);
        }
    }
    rgb
}

/// Relative max-abs and cosine of `got` against `want`, reported.
fn measure(label: &str, got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len(), "{label}: row count");
    let r = compare(got, want);
    let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert_eq!(r.non_finite_count, 0, "{label}: non-finite rows");
    let rel = r.max_abs_error / peak;
    println!(
        "{label}: max-abs {:.3e} of {peak:.2} ({rel:.3e}), 1-cos {:.3e}",
        r.max_abs_error,
        1.0 - f64::from(r.cosine_similarity)
    );
    (rel, r.cosine_similarity)
}

fn setup() -> Option<(MuseVisionConfig, MuseVisionWeights)> {
    let file = mmproj()?;
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return None;
    }
    let cfg = MuseVisionConfig::muse_glimmer_1_5();
    let weights = MuseVisionWeights::from_gguf(&file, &cfg).expect("the weights load");
    Some((cfg, weights))
}

#[test]
fn device_encoder_matches_the_reference_on_the_real_mmproj() {
    let Some((cfg, weights)) = setup() else {
        return;
    };
    let ctx = Cuda::open(0).expect("device 0");
    let stream = Cuda::default_stream(&ctx);
    let mut tower = MuseVisionForward::new(&ctx, stream, &cfg, &weights, MAX_PATCHES, true)
        .expect("the encoder builds");
    // One window and a partial one, one tiny cell, two windows across,
    // and a frame pair.
    let inputs: Vec<(String, PreprocessedMuseImage)> = vec![
        (
            "333x207".into(),
            preprocess_image(&cfg, &image(333, 207, 1), 333, 207, 1024).unwrap(),
        ),
        (
            "64x48".into(),
            preprocess_image(&cfg, &image(64, 48, 2), 64, 48, 1024).unwrap(),
        ),
        (
            "900x200".into(),
            preprocess_image(&cfg, &image(900, 200, 3), 900, 200, 1024).unwrap(),
        ),
        (
            "pair 320x240".into(),
            preprocess_pair(&cfg, &image(320, 240, 4), &image(320, 240, 5), 320, 240).unwrap(),
        ),
    ];
    for (label, pre) in &inputs {
        let want = encode_tapped(
            &cfg,
            &weights,
            pre,
            MuseVisionNumerics::Fp32,
            &mut |_, _| {},
        );
        let got = tower.encode_to_host(pre).expect("the device encodes");
        let (rel, cosine) = measure(
            &format!(
                "{label} -> {}x{} patches, {} tokens",
                pre.grid_w,
                pre.grid_h,
                pre.tokens(&cfg)
            ),
            &got,
            &want,
        );
        assert!(
            rel < REFERENCE.0 && cosine > REFERENCE.1,
            "{label}: out of bound"
        );
    }
}

/// One capture's input and llama.cpp's output.
struct Capture {
    name: String,
    pre: PreprocessedMuseImage,
    output: Vec<f32>,
}

fn read_capture(cfg: &MuseVisionConfig, path: &Path) -> Option<Capture> {
    let bytes = std::fs::read(path).expect("golden file reads");
    assert_eq!(&bytes[..8], b"LLMCGOLD");
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    let mut at = 16;
    let (mut rgb, mut rgb_1, mut output) = (None, None, None);
    let (mut size, mut max_tokens, mut flash) = ((0, 0), 0, false);
    for _ in 0..u32_at(12) {
        let len = u32_at(at) as usize;
        let name = std::str::from_utf8(&bytes[at + 4..at + 4 + len])
            .unwrap()
            .to_owned();
        at += 4 + len;
        let ne1 = u64_at(at + 12) as u32;
        let ne2 = u64_at(at + 20) as u32;
        let n = u64_at(at + 36) as usize;
        at += 44;
        let words = bytes[at..at + 4 * n].as_chunks::<4>().0;
        at += 4 * n;
        let ints = || {
            words
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect::<Vec<_>>()
        };
        match name.as_str() {
            "image_rgb" => {
                size = (ne1, ne2);
                rgb = Some(ints().into_iter().map(|v| v as u8).collect::<Vec<u8>>());
            }
            "image_rgb_1" => rgb_1 = Some(ints().into_iter().map(|v| v as u8).collect::<Vec<u8>>()),
            "image_max_tokens" => max_tokens = ints()[0] as u32,
            "flash_attn" => flash = ints()[0] != 0,
            "output" => output = Some(words.iter().map(|c| f32::from_le_bytes(*c)).collect()),
            _ => {}
        }
    }
    if flash {
        return None;
    }
    let (w, h) = size;
    let rgb = rgb.unwrap();
    let pre = match &rgb_1 {
        Some(second) => preprocess_pair(cfg, &rgb, second, w, h),
        None => preprocess_image(cfg, &rgb, w, h, max_tokens),
    }
    .unwrap();
    Some(Capture {
        name: path.file_stem().unwrap().to_string_lossy().into_owned(),
        pre,
        output: output.unwrap(),
    })
}

#[test]
fn device_encoder_matches_llama_cpp_s_capture() {
    let Some(dir) = std::env::var_os("LLMCUDA_MUSE_VISION_GOLDEN_DIR").map(PathBuf::from) else {
        println!("SKIPPED: LLMCUDA_MUSE_VISION_GOLDEN_DIR not set");
        return;
    };
    let Some((cfg, weights)) = setup() else {
        return;
    };
    let ctx = Cuda::open(0).expect("device 0");
    let stream = Cuda::default_stream(&ctx);
    let mut tower = MuseVisionForward::new(&ctx, stream.clone(), &cfg, &weights, MAX_PATCHES, true)
        .expect("the encoder builds");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("golden directory lists")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "bin"))
        .collect();
    paths.sort();
    let start = Cuda::new_event(&ctx, EventKind::Timing).expect("event");
    let end = Cuda::new_event(&ctx, EventKind::Timing).expect("event");
    let mut compared = 0;
    for path in &paths {
        let Some(c) = read_capture(&cfg, path) else {
            continue;
        };
        // Device time for one encode, after a first that warms it.
        tower.encode(&c.pre).expect("the device encodes");
        Cuda::record_event(&start, &stream).expect("event");
        tower.encode(&c.pre).expect("the device encodes");
        Cuda::record_event(&end, &stream).expect("event");
        Cuda::synchronize_event(&end).expect("event");
        let ms = Cuda::elapsed_ms(&start, &end).expect("elapsed");
        let got = tower.encode_to_host(&c.pre).expect("the device encodes");
        let (rel, cosine) = measure(
            &format!("{} ({} tokens, {ms:.1} ms)", c.name, c.pre.tokens(&cfg)),
            &got,
            &c.output,
        );
        assert!(
            rel < LLAMA.0 && cosine > LLAMA.1,
            "{}: out of bound",
            c.name
        );
        compared += 1;
    }
    assert!(compared > 0, "no captures in {}", dir.display());
}

/// An encoder on demand encodes the resident one's rows to the bit, before
/// a release and after one.
#[test]
fn an_encoder_on_demand_encodes_what_a_resident_one_does() {
    let Some((cfg, weights)) = setup() else {
        return;
    };
    let ctx = Cuda::open(0).expect("device 0");
    let stream = Cuda::default_stream(&ctx);
    let pre = preprocess_image(&cfg, &image(333, 207, 1), 333, 207, 1024).unwrap();
    let want = {
        let mut resident =
            MuseVisionForward::new(&ctx, stream.clone(), &cfg, &weights, 1024, false)
                .expect("the encoder builds");
        resident
            .encode_to_host(&pre)
            .expect("the resident encoder encodes")
    };
    let mut lazy = MuseVisionForward::on_demand(&ctx, stream, &cfg, &weights, 1024, false)
        .expect("the encoder builds");
    for round in 0..2 {
        let got = lazy
            .encode_to_host(&pre)
            .expect("the encoder on demand encodes");
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "round {round}: not the resident encoder's bits"
        );
        lazy.release();
    }
}

/// The device's residual stream, block by block, against the reference's
/// through the blocks before the massive activations: a tight check of
/// every stage of a block, the windows and the row order included.
#[test]
fn device_residual_matches_the_reference_through_the_tame_blocks() {
    let Some((cfg, weights)) = setup() else {
        return;
    };
    let ctx = Cuda::open(0).expect("device 0");
    let stream = Cuda::default_stream(&ctx);
    let mut tower = MuseVisionForward::new(&ctx, stream, &cfg, &weights, MAX_PATCHES, true)
        .expect("the encoder builds");
    let hidden = cfg.hidden_size as usize;
    let inputs = [
        (
            "333x207",
            preprocess_image(&cfg, &image(333, 207, 1), 333, 207, 1024).unwrap(),
        ),
        (
            "900x200, two windows",
            preprocess_image(&cfg, &image(900, 200, 3), 900, 200, 1024).unwrap(),
        ),
        (
            "pair 320x240",
            preprocess_pair(&cfg, &image(320, 240, 4), &image(320, 240, 5), 320, 240).unwrap(),
        ),
    ];
    for (label, pre) in &inputs {
        let mut want = Vec::new();
        encode_tapped(
            &cfg,
            &weights,
            pre,
            MuseVisionNumerics::Fp32,
            &mut |name, v| {
                if name.starts_with("layer_out-") {
                    want.push(v.to_vec());
                }
            },
        );
        let (order, _) = window_order(pre.grid_w, pre.grid_h, cfg.window_edge());
        for n in [1, 2, 4, 8, 16, TAME_BLOCKS] {
            let got = tower.encode_through(pre, n).expect("the device encodes");
            // The reference's residual is in window order.
            let mut raster = vec![0.0f32; got.len()];
            for (row, &r) in want[n - 1].chunks_exact(hidden).zip(&order) {
                raster[r as usize * hidden..][..hidden].copy_from_slice(row);
            }
            let whole = 1.0 - f64::from(compare(&got, &raster).cosine_similarity);
            let worst = (0..pre.n_patches())
                .map(|t| {
                    let r = compare(
                        &got[t * hidden..][..hidden],
                        &raster[t * hidden..][..hidden],
                    );
                    1.0 - f64::from(r.cosine_similarity)
                })
                .fold(0.0f64, f64::max);
            println!("{label}, after {n:2} blocks: 1-cos {whole:.3e}, worst patch {worst:.3e}");
            assert!(
                whole <= TAME.0 && worst <= TAME.1,
                "{label} after {n} blocks: out of bound"
            );
        }
    }
}
