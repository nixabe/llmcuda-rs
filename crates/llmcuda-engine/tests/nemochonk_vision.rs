//! The `pixtral` tower on the device: its kernels and its whole path against
//! the CPU reference and against llama.cpp's own execution, on the real
//! mmproj file.
//!
//! The reference (`llmcuda_kernels::pixtral_vision`) is itself held to
//! llama.cpp's tensors by `llmcuda-kernels/tests/pixtral_vision_golden.rs`,
//! which says what the captures are of. This is the device's distance from
//! both: it contracts in binary16 and sums in fp32.
//!
//! Needs a device, the halves two of them, and all but the kernels the mmproj
//! (`LLMCUDA_NEMOCHONK_MMPROJ`, default the in-tree one); the comparison
//! with llama.cpp also `LLMCUDA_PIXTRAL_GOLDEN_DIR`. SKIPS without, and says
//! so.
mod golden;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaContext, CudaStream};
use golden::Golden;
use half::f16;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_cuda::kernels::pixtral::{PixtralKernels, SWIGLU_UNIT};
use llmcuda_engine::models::nemochonk::cuda::vision::{NemoVision, Workspace};
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::norm::{rms_norm, swiglu};
use llmcuda_kernels::pixtral_vision::{PixtralWeights, encode_tapped, preprocess, rope_rows};
use llmcuda_kernels::quant::dequantize_row_q8_0;
use llmcuda_kernels::vision::PreprocessedImage;
use llmcuda_model::PixtralConfig;

const CFG: PixtralConfig = PixtralConfig::nemochonk();
/// Largest `1 - cosine` of the residual stream after any block, and of the
/// rows, against the reference in fp32.
const REFERENCE: (f64, f64) = (1e-4, 1e-3);
/// Of the rows against llama.cpp's, its matrices in F16.
const LLAMA: f64 = 5e-4;

fn device() -> Option<(Arc<CudaContext>, Arc<CudaStream>)> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver on this host");
        return None;
    }
    let ctx = Cuda::open(0).expect("device 0 opens");
    let stream = Cuda::default_stream(&ctx);
    Some((ctx, stream))
}

fn mmproj() -> Option<GgufFile> {
    let path = std::env::var_os("LLMCUDA_NEMOCHONK_MMPROJ").map_or_else(
        || {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                "../../models/NemoChonk-Nano-95B-A7B-Preview-GGUF/\
                 mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
            )
        },
        PathBuf::from,
    );
    if !path.exists() {
        println!("SKIPPED: no mmproj at {}", path.display());
        return None;
    }
    Some(GgufFile::open(&path).expect("the mmproj opens"))
}

/// The tower for images of up to `cells` tokens on the cards of `streams`,
/// and memory to work in.
fn tower(
    streams: &[Arc<CudaStream>],
    file: &GgufFile,
    cells: usize,
    on_demand: bool,
) -> (NemoVision, Workspace) {
    let tower = NemoVision::load(streams, file, &CFG, cells, on_demand).expect("loads");
    let work = tower.own_scratch().unwrap();
    (tower, work)
}

/// A deterministic image with structure at several scales.
fn picture(width: u32, height: u32) -> PreprocessedImage {
    let mut rgb = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let checker = (x / 16 + y / 16) % 2 * 90;
            rgb.push((x * 255 / width / 2 + checker) as u8);
            rgb.push((y * 255 / height / 2 + checker) as u8);
            rgb.push(((x * 7 + y * 13) % 251 / 2 + checker) as u8);
        }
    }
    preprocess(&CFG, &rgb, width, height, 1024).expect("preprocesses")
}

/// `1 - cosine` of `got` against `want`, reported with the largest error.
fn apart(label: &str, got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "{label}: size");
    let r = compare(got, want);
    assert_eq!(r.non_finite_count, 0, "{label}: not finite");
    let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let turn = 1.0 - f64::from(r.cosine_similarity);
    println!(
        "{label}: 1-cos {turn:.2e}, max-abs {:.2e} of {largest:.2e}",
        r.max_abs_error
    );
    turn
}

/// The device's rows are the reference's in cell order.
fn cell_order(grid_w: usize, grid_h: usize) -> impl Iterator<Item = usize> {
    let cells = (0..grid_h / 2).flat_map(move |y| (0..grid_w / 2).map(move |x| (2 * y, 2 * x)));
    cells
        .flat_map(move |(y, x)| [(y, x), (y, x + 1), (y + 1, x), (y + 1, x + 1)])
        .map(move |(y, x)| y * grid_w + x)
}

#[test]
fn the_kernels_match_the_reference() {
    let Some((ctx, stream)) = device() else {
        return;
    };
    let kernels = PixtralKernels::new(&ctx).expect("compiles");

    // Every code at scales over binary16's range, subnormal ones among them.
    let scales = [1.0f32, 3.1e-3, 7.7e-6, 6.0e-8, 240.0];
    let mut bytes = Vec::new();
    for i in 0..40usize {
        bytes.extend(f16::from_f32(scales[i % 5]).to_le_bytes());
        bytes.extend((0..32).map(|c| (i * 32 + c) as u8));
    }
    let want = dequantize_row_q8_0(&bytes).expect("whole blocks");
    let mut out = Cuda::alloc_zeros::<u16>(&stream, want.len()).unwrap();
    let held = Cuda::upload(&stream, &bytes).unwrap();
    kernels
        .q8_half(&stream, &held, &mut out, want.len())
        .unwrap();
    let got = Cuda::download(&stream, &out).unwrap();
    for (i, (&got, &want)) in got.iter().zip(&want).enumerate() {
        assert_eq!(got, f16::from_f32(want).to_bits(), "weight {i}");
    }

    let (gw, gh, hidden, d) = (14, 6, 512, 128);
    let row = |seed: usize| -> Vec<f32> {
        let of = |i: usize| ((i * 7919 + seed * 104_729) % 2003) as f32 / 1001.0 - 1.0;
        (0..hidden).map(|i| f16::from_f32(of(i)).to_f32()).collect()
    };
    let raster: Vec<f32> = (0..gw * gh).flat_map(row).collect();
    let turned = rope_rows(&raster, hidden, d, gw as u32, CFG.rope_theta);
    // Queries, keys the same reversed in sign, and values left alone.
    let mut qkv = Vec::new();
    let mut want = Vec::new();
    for p in cell_order(gw, gh) {
        let (q, t) = (
            &raster[p * hidden..][..hidden],
            &turned[p * hidden..][..hidden],
        );
        qkv.extend(
            q.iter()
                .chain(&q.iter().map(|v| -v).collect::<Vec<_>>())
                .chain(q),
        );
        want.extend(
            t.iter()
                .copied()
                .chain(t.iter().map(|v| -v))
                .chain(q.iter().copied()),
        );
    }
    let halves: Vec<f16> = qkv.iter().map(|&v| f16::from_f32(v)).collect();
    let mut on_card = Cuda::upload(&stream, &halves).unwrap();
    kernels
        .rope(&stream, &mut on_card, gw * gh, hidden, gw, CFG.rope_theta)
        .unwrap();
    let got = Cuda::download(&stream, &on_card).unwrap();
    let got: Vec<f32> = got.iter().map(|v| v.to_f32()).collect();
    let worst = got
        .iter()
        .zip(&want)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    println!("rope: max-abs {worst:.2e}");
    assert!(worst < 1.1e-3, "a binary16 step below two");

    // Activations past what binary16 holds, as the last blocks have them, and
    // small ones.
    let (rows, n) = (37, 1028);
    let of = |i: usize| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0;
    let scale = |i: usize| [1.0f32, 30.0, 900.0, 1500.0][i % 4];
    let halves: Vec<f16> = (0..rows * 2 * n)
        .map(|i| f16::from_f32(of(i) * scale(i)))
        .collect();
    let gu: Vec<f32> = halves.iter().map(|v| v.to_f32()).collect();
    let mut out = Cuda::alloc_zeros::<f16>(&stream, rows * n).unwrap();
    let held = Cuda::upload(&stream, &halves).unwrap();
    kernels.swiglu(&stream, &held, &mut out, rows, n).unwrap();
    let got = Cuda::download(&stream, &out).unwrap();
    let want: Vec<f32> = gu
        .chunks_exact(2 * n)
        .flat_map(|row| swiglu(&row[..n], &row[n..]))
        .collect();
    let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(largest > 4e5, "{largest}: nothing past binary16");
    for (i, (&got, &want)) in got.iter().zip(&want).enumerate() {
        let got = got.to_f32() * SWIGLU_UNIT;
        // A step of binary16, or of its subnormals in that unit.
        let near = (want.abs() / 1000.0).max(4e-6);
        assert!(
            (got - want).abs() <= near,
            "activation {i}: {got} for {want}"
        );
    }

    // A row wider than a block has threads, and one that is not; with a sum
    // that is still to be added, and without; to either width, or none.
    for (rows, n) in [(5, 2048), (3, 260)] {
        let row = |seed: usize| -> Vec<f32> { (0..rows * n).map(|i| of(i * 3 + seed)).collect() };
        let (x, y, w) = (row(1), row(2), row(3)[..n].to_vec());
        let [held_y, held_w] = [&y, &w].map(|v| Cuda::upload(&stream, v).unwrap());
        for unit in [None, Some(1.0), Some(64.0)] {
            let mut held = Cuda::upload(&stream, &x).unwrap();
            let mut half = Cuda::alloc_zeros::<f16>(&stream, rows * n).unwrap();
            let mut full = Cuda::alloc_zeros::<f32>(&stream, rows * n).unwrap();
            let add = unit.map(|unit| (&held_y, unit));
            let (to16, to32) = (Some(&mut half), Some(&mut full));
            (kernels)
                .norm(&stream, &mut held, add, &held_w, to16, to32, rows, n, 1e-5)
                .unwrap();
            let sum = |(x, y): (&f32, &f32)| unit.map_or(*x, |unit| y.mul_add(unit, *x));
            let want_x: Vec<f32> = x.iter().zip(&y).map(sum).collect();
            assert_eq!(Cuda::download(&stream, &held).unwrap(), want_x, "the sum");
            let want = want_x
                .chunks_exact(n)
                .flat_map(|row| rms_norm(row, &w, 1e-5));
            let want: Vec<f32> = want.collect();
            let (half, full) = (
                Cuda::download(&stream, &half).unwrap(),
                Cuda::download(&stream, &full).unwrap(),
            );
            for (i, &want) in want.iter().enumerate() {
                let near = want.abs().max(1.0);
                assert!((full[i] - want).abs() < 1e-6 * near, "norm {i}");
                assert!((half[i].to_f32() - want).abs() < 6e-4 * near, "norm {i}");
            }
            // The sum alone.
            let mut again = Cuda::upload(&stream, &x).unwrap();
            (kernels)
                .norm(&stream, &mut again, add, &held_w, None, None, rows, n, 1e-5)
                .unwrap();
            assert_eq!(Cuda::download(&stream, &again).unwrap(), want_x);
        }
    }
}

/// Device 0's stream and another card's, if there is one.
fn both(first: Arc<CudaStream>) -> Option<[Arc<CudaStream>; 2]> {
    if CudaContext::device_count().unwrap_or(0) < 2 {
        println!("SKIPPED: the halves need two devices");
        return None;
    }
    let second = Cuda::open(1).expect("device 1 opens");
    Some([first, Cuda::default_stream(&second)])
}

/// On one card, and by halves on two.
#[test]
fn the_tower_matches_the_reference() {
    let (Some((_, stream)), Some(file)) = (device(), mmproj()) else {
        return;
    };
    let reference = PixtralWeights::from_gguf(&file, &CFG).expect("a pixtral tower");
    let mut towers = vec![tower(&[Arc::clone(&stream)], &file, 256, false)];
    towers.extend(both(stream).map(|streams| tower(&streams, &file, 256, false)));
    for (w, h) in [(64, 48), (333, 207)] {
        let image = picture(w, h);
        let mut after = Vec::new();
        let want = encode_tapped(&CFG, &reference, &image, &mut |n, v| {
            if n == "pre_ln" || n.starts_with("layer_out") {
                after.push(v.to_vec());
            }
        })
        .expect("the reference encodes");
        for (i, (tower, work)) in towers.iter_mut().enumerate() {
            let what = format!("{w}x{h}, cards {}", i + 1);
            for blocks in [0, 1, 2, 10, 20, 30] {
                let got = tower.encode_in(work, &image, Some(blocks)).unwrap();
                let what = format!("{what}, after {blocks} blocks");
                assert!(apart(&what, &got, &after[blocks]) < REFERENCE.0, "{what}");
            }
            let got = tower.encode_in(work, &image, None).unwrap();
            assert!(apart(&what, &got, &want) < REFERENCE.1, "{what}: the rows");
        }
    }
}

/// An image whose sums go in several runs, on two cards and on one; and
/// from halves that are in host memory the same bits.
#[test]
fn the_halves_give_one_card_s_rows() {
    let (Some((_, stream)), Some(file)) = (device(), mmproj()) else {
        return;
    };
    let Some(streams) = both(stream) else {
        return;
    };
    let image = picture(1000, 600);
    let encode = |streams: &[Arc<CudaStream>], on_demand| {
        let (mut tower, work) = tower(streams, &file, 1024, on_demand);
        [(); 2].map(|()| tower.encode_in(&work, &image, None).unwrap())
    };
    let alone = encode(&streams[..1], false);
    let (resident, staged) = (encode(&streams, false), encode(&streams, true));
    let off = apart("1000x600, two cards and one", &resident[0], &alone[0]);
    assert!(off < REFERENCE.1);
    assert!(resident[0] == resident[1], "not the same twice");
    assert!(resident == staged, "not the resident halves' bits");
}

#[test]
fn the_tower_on_demand_gives_the_resident_one_s_bits() {
    let (Some((_, stream)), Some(file)) = (device(), mmproj()) else {
        return;
    };
    let streams = [stream];
    let images = [picture(1000, 600), picture(333, 207)];
    let encode = |on_demand| {
        let (mut tower, work) = tower(&streams, &file, 1024, on_demand);
        // Twice each, the second in memory the first has used.
        [&images[0], &images[1], &images[0], &images[1]].map(|image| {
            let start = Instant::now();
            let made = tower.encode_in(&work, image, None).unwrap();
            println!(
                "{} patches, on demand {on_demand}: {:.1} ms",
                image.grid_w * image.grid_h,
                1e3 * start.elapsed().as_secs_f64()
            );
            made.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
        })
    };
    let (resident, staged) = (encode(false), encode(true));
    assert!(resident[..2] == resident[2..], "not the same twice");
    assert!(resident == staged, "not the resident tower's bits");
}

#[test]
fn the_tower_matches_llama_cpp_s_captures() {
    let Some(dir) = std::env::var_os("LLMCUDA_PIXTRAL_GOLDEN_DIR").map(PathBuf::from) else {
        println!("SKIPPED: LLMCUDA_PIXTRAL_GOLDEN_DIR not set");
        return;
    };
    let (Some((_, stream)), Some(file)) = (device(), mmproj()) else {
        return;
    };
    let (mut tower, work) = tower(&[stream], &file, 1024, false);
    let mut compared = 0;
    for entry in std::fs::read_dir(&dir).expect("the directory lists") {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "bin") {
            continue;
        }
        let g = Golden::load(&path).expect("the capture loads");
        let rgb = g.expect("image_rgb");
        let bytes: Vec<u8> = rgb.i32_data.iter().map(|&v| v as u8).collect();
        let max = g.expect("image_max_tokens").i32_data[0] as u32;
        let (w, h) = (rgb.ne[1] as u32, rgb.ne[2] as u32);
        let image = preprocess(&CFG, &bytes, w, h, max).expect("preprocesses");
        let got = tower.encode_in(&work, &image, None).unwrap();
        // Its output has a row more after each row of the grid but the last.
        let width = CFG.projection_dim as usize;
        let output = g.expect("output").f32_data.chunks_exact(width);
        let columns = image.grid_w as usize / 2;
        let rows_only = output
            .enumerate()
            .filter(|(i, _)| i % (columns + 1) != columns);
        let want: Vec<f32> = rows_only.flat_map(|(_, row)| row).copied().collect();
        let off = apart(&path.file_stem().unwrap().to_string_lossy(), &got, &want);
        assert!(off < LLAMA, "{}: the rows", path.display());
        compared += 1;
    }
    assert!(compared > 0, "no captures in {}", dir.display());
}
