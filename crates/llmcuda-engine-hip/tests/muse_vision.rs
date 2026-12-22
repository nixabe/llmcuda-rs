//! `muse-glimmer`'s vision tower on HIP (`muse::vision::MuseVision`)
//! against the CPU reference (`llmcuda_kernels::muse_vision::raster::encode`) over
//! the projector's own matrices dequantized to fp32.
//!
//! The image is synthetic, 476 x 168: a patch grid of 34 x 12, so the
//! windowed layers see two windows across, the second partial, and the
//! image keeps its size through preprocessing. Every one of its 102 rows is
//! compared.
//!
//! Needs a device and the projector (`LLMCUDA_MUSE_MMPROJ`, an absolute
//! path); SKIPS without them.

extern crate llmcuda_cuda as cudarc;
extern crate llmcuda_engine_hip as llmcuda_engine;

use llmcuda_backend::Backend;
use llmcuda_cuda::Hip;
use llmcuda_engine::models::muse_glimmer::vision::MuseVision;
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::muse_vision::raster as mv;
use llmcuda_kernels::vision::PreprocessedImage;

/// Smooth gradients, stripes and a disc: an image with structure at the
/// scale of a window and of a patch.
fn image(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            let stripe = if (x / 9 + y / 13) % 2 == 0 { 40.0 } else { 0.0 };
            let (dx, dy) = (x as f32 - 330.0, y as f32 - 80.0);
            let disc = if dx * dx + dy * dy < 50.0 * 50.0 {
                120.0
            } else {
                0.0
            };
            out.push((200.0 * fx + stripe).min(255.0) as u8);
            out.push((180.0 * fy + disc).min(255.0) as u8);
            out.push((255.0 * (1.0 - fx) * 0.6 + stripe * 0.5 + disc * 0.5).min(255.0) as u8);
        }
    }
    out
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        d += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    d / (na.sqrt() * nb.sqrt()).max(1e-30)
}

#[test]
fn the_device_tower_tracks_the_reference() {
    let Some(path) = std::env::var_os("LLMCUDA_MUSE_MMPROJ") else {
        println!("SKIPPED: LLMCUDA_MUSE_MMPROJ is not set");
        return;
    };
    if !llmcuda_cuda::device::driver_available() {
        println!("SKIPPED: no HIP runtime present");
        return;
    }
    let file = GgufFile::open(&path).expect("the projector opens");
    let cfg = mv::MuseVisionConfig::from_gguf(&file).expect("a muse-glimmer-1.5 projector");
    let (w, h) = (476, 168);
    let pre = mv::preprocess(&image(w, h), w, h, 1024);
    let (wp, hp) = pre.grid(cfg.patch);
    assert_eq!((wp, hp), (34, 12), "the image keeps its size");
    let image = PreprocessedImage {
        patches: mv::patches(&pre, cfg.patch),
        grid_h: hp as u32,
        grid_w: wp as u32,
    };

    let ctx = Hip::open(0).expect("device 0");
    let stream = Hip::default_stream(&ctx);
    let mut tower = MuseVision::load(&ctx, &stream, &file, 4096).expect("the tower loads");
    let mut got = Vec::new();
    let started = std::time::Instant::now();
    tower
        .encode(&stream, &image, &mut got)
        .expect("the image encodes");
    println!(
        "device encode: {:.1} ms",
        started.elapsed().as_secs_f64() * 1e3
    );
    drop(tower);

    let weights = mv::MuseVisionWeights::load(&file, &cfg).expect("the weights dequantize");
    let started = std::time::Instant::now();
    let want = mv::encode(&pre, &weights, &cfg);
    println!("reference encode: {:.1} s", started.elapsed().as_secs_f64());
    assert_eq!(got.len(), want.len(), "rows");

    // A few rows sit where the tower's residual stream has grown a few
    // channels a hundred times the rest (to |x| ~ 2e5 by block 49), and
    // there the last norm passes on what rounding decides: llama.cpp's own
    // flash-attention on and off part to a row cosine of 0.37. So the
    // rows are bounded by quantile, not at their worst: measured 0.999957
    // whole, and the tenth and fiftieth percentile rows past 0.9999 and
    // 0.99999 (the worst 0.990) on the Q8_0 projector; on Q4_K_M, the
    // worst row 0.9985.
    let rows = want.len() / cfg.out;
    let mut by_row: Vec<f64> = (0..rows)
        .map(|r| {
            let s = r * cfg.out..(r + 1) * cfg.out;
            cosine(&got[s.clone()], &want[s])
        })
        .collect();
    by_row.sort_by(f64::total_cmp);
    let (worst, tenth, median) = (by_row[0], by_row[rows / 10], by_row[rows / 2]);
    let whole = cosine(&got, &want);
    println!(
        "{rows} rows: cosine {whole:.6} whole; rows {worst:.6} worst, {tenth:.6} at the tenth \
         percentile, {median:.6} at the median"
    );
    assert!(whole > 0.9995, "the rows' cosine {whole}");
    assert!(tenth > 0.999, "the tenth percentile row's cosine {tenth}");
    assert!(median > 0.9999, "the median row's cosine {median}");
    assert!(worst > 0.95, "the worst row's cosine {worst}");
}
