//! Hy4.1-flash's vision tower on the device against the CPU reference
//! (`llmcuda_kernels::hy4_vision`), with the published projector's weights.
//!
//! The reference is itself held to llama.cpp's execution of the same file
//! (`llmcuda-kernels/tests/hy4_vision_golden.rs`). It is fp32 and the device
//! is binary16 throughout, so 27 blocks of its rounding are between them;
//! the bounds are from measurement, and cosine is the one that counts.
//!
//! SKIPS without a device or the projector (`LLMCUDA_HY4_MMPROJ`, default
//! the in-tree model directory). A skipped test is not a passing one.
#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hy4_trunk::TrunkKernels;
use llmcuda_engine::models::hy_v4_flash::cuda::HyVision;
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::hy4_vision::{Hy4VisionWeights, encode, preprocess};
use llmcuda_kernels::rng::Xorshift64Star as Rng;
use llmcuda_kernels::vision::PreprocessedImage;
use llmcuda_model::Hy4VisionConfig;

const MMPROJ: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Hy4.1-flash-GGUF/mmproj-Hy4.1-flash-Q8_0.gguf"
);

struct Rig {
    cfg: Hy4VisionConfig,
    weights: Hy4VisionWeights,
    trunk: TrunkKernels,
    stream: Arc<CudaStream>,
}

fn rig() -> Option<Rig> {
    if !Cuda::available() || Cuda::device_count().unwrap_or(0) == 0 {
        println!("SKIPPED: no CUDA device");
        return None;
    }
    let path = std::env::var_os("LLMCUDA_HY4_MMPROJ").map_or(MMPROJ.into(), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no projector at {}", path.display());
        return None;
    }
    let file = GgufFile::open(&path).expect("the projector parses");
    let cfg = Hy4VisionConfig::hy4_1_flash();
    let ctx = Cuda::open(0).expect("device 0 opens");
    Some(Rig {
        cfg,
        weights: Hy4VisionWeights::from_gguf(&file, &cfg).expect("the tower"),
        trunk: TrunkKernels::new(&ctx).unwrap_or_else(|e| panic!("{e}")),
        stream: Cuda::default_stream(&ctx),
    })
}

/// A picture of ramps and noise, `w` by `h` pixels.
fn picture(cfg: &Hy4VisionConfig, w: u32, h: u32) -> PreprocessedImage {
    let mut rng = Rng::new(u64::from(w * h));
    let pixels = (0..h).flat_map(|y| (0..w).map(move |x| (x, y)));
    let rgb: Vec<u8> = pixels
        .flat_map(|(x, y)| {
            let grain = rng.next_u32_below(24);
            [
                (x * 230 / w + grain) as u8,
                (y * 230 / h + grain) as u8,
                (if (x / 9 + y / 7) % 2 == 0 { 220 } else { 30 }) + grain as u8,
            ]
        })
        .collect();
    preprocess(cfg, &rgb, w, h, 4096).expect("served")
}

#[test]
fn the_tower_matches_the_reference() {
    let Some(r) = rig() else { return };
    let mut tower = HyVision::new(&r.stream, &r.cfg, &r.weights, 1024).expect("it loads");
    let mut first = Vec::new();
    for (w, h) in [(64, 96), (50, 150), (300, 100)] {
        let image = picture(&r.cfg, w, h);
        let got = tower.encode(&r.trunk, &image).expect("it encodes");
        let (rows, columns) = r.cfg.token_grid(image.grid_h, image.grid_w);
        assert_eq!(got.len(), (rows * columns) as usize * 3072);
        let (gh, gw) = (image.grid_h, image.grid_w);
        let want = encode(&r.cfg, &r.weights, &image.patches, gh, gw);
        let c = compare(&got, &want);
        println!("{w}x{h}, {rows} by {columns} tokens: {c}");
        assert!(c.non_finite_count == 0, "{c}");
        assert!(c.cosine_similarity > 0.9999, "{w}x{h}: {c}");
        // The newline's row ends each line, to the bit.
        for line in got.chunks_exact(columns as usize * 3072) {
            let newline = &line[(columns as usize - 1) * 3072..];
            assert_eq!(newline, r.weights.newline);
        }
        first.push(got);
    }
    // An image does not depend on those before it.
    let again = tower.encode(&r.trunk, &picture(&r.cfg, 64, 96)).unwrap();
    assert!(again == first[0]);
}

/// The largest image a server takes by default, and refusals.
#[test]
fn a_large_image_encodes_and_a_larger_is_refused() {
    let Some(r) = rig() else { return };
    let mut tower = HyVision::new(&r.stream, &r.cfg, &r.weights, 4096).expect("it loads");
    let image = picture(&r.cfg, 1024, 1024);
    assert_eq!((image.grid_h, image.grid_w), (64, 64));
    let mut took = Vec::new();
    for _ in 0..3 {
        let began = Instant::now();
        let rows = tower.encode(&r.trunk, &image).expect("it encodes");
        took.push(began.elapsed().as_millis());
        assert_eq!(rows.len(), 32 * 33 * 3072);
        assert!(rows.iter().all(|v| v.is_finite()));
    }
    println!("4,096 patches: {took:?} ms");
    let (weights, room) = HyVision::planned_bytes(&r.cfg, 4096);
    println!(
        "{} MiB of weights, {} MiB to encode in",
        weights >> 20,
        room >> 20
    );

    let larger = tower.encode(&r.trunk, &picture(&r.cfg, 1056, 1024));
    assert!(larger.unwrap_err().to_string().contains("4096 at most"));
    let mut odd = image;
    odd.grid_w = 63;
    assert!(tower.encode(&r.trunk, &odd).is_err());
}
