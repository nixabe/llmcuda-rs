//! Cross-implementation check of the Muse Glimmer 1.5 vision reference
//! (`llmcuda_kernels::muse_vision::raster`) against llama.cpp's own execution of the
//! same mmproj file.
//!
//! The test builds a deterministic synthetic 470×170 RGB image (gradients,
//! a disc, a striped box, banding), which preprocesses to 476×168: a
//! Lanczos resize on both axes, a 34×12 patch grid (two attention windows
//! across, the second partial) and 17×6 = 102 output rows. It encodes it
//! with the reference and compares the projector output with the rows
//! llama.cpp dumped for the same pixels, per row and as a whole.
//!
//! Captured goldens are never committed (AGENTS.md). The test SKIPS unless
//! `LLMCUDA_MUSE_MMPROJ` names the mmproj (`mmproj-*-Q8_0.gguf`) and
//! `LLMCUDA_MUSE_VISION_GOLDEN` names the dump. A skipped test is not a
//! passing test. To regenerate the dump (llama.cpp b13574, CPU build):
//!
//! ```sh
//! # 1. write the image as binary PPM, convert it losslessly to PNG
//! LLMCUDA_MUSE_VISION_WRITE_PPM=$DIR/muse_golden.ppm \
//!   cargo test --release -p llmcuda-kernels --test muse_vision_raster_golden
//! python -I -c "import sys; from PIL import Image; Image.open(sys.argv[1]).save(sys.argv[2])" \
//!   $DIR/muse_golden.ppm $DIR/muse_golden.png
//! # 2. encode it with llama.cpp on the CPU and dump the projector output.
//! #    (Any text GGUF of the model will do; the language model only has to
//! #    load. b13574 exits with status 127 right after logging "Using
//! #    specialized template: Muse Spark" unless a plain template is forced.)
//! MTMD_DEBUG_EMBEDDINGS=$DIR/muse_golden.f32 llama-mtmd-cli \
//!   -m Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf --mmproj mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf \
//!   --no-mmproj-offload -ngl 0 -c 1024 --chat-template chatml \
//!   --image $DIR/muse_golden.png -p "Describe the image." -n 1 --temp 0
//! # 3. compare
//! LLMCUDA_MUSE_MMPROJ=.../mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf \
//! LLMCUDA_MUSE_VISION_GOLDEN=$DIR/muse_golden.f32 \
//!   cargo test --release -p llmcuda-kernels --test muse_vision_raster_golden -- --nocapture
//! ```
//!
//! The dump is `[i32 n_tokens][i32 n_embd][f32; n_tokens * n_embd]`,
//! row-major by token. llama.cpp logs the preprocessed size
//! (`encode: copying image 1/1 to input buffer (nx=476, ny=168)` with `-v`).
//!
//! For a stage-by-stage look, add `MTMD_DEBUG_GRAPH=1 --no-warmup` to step 2
//! (it logs a corner of every graph node, in llama.cpp's window-permuted
//! token order) and set `LLMCUDA_MUSE_VISION_TAPS=<dir>` in step 3: the
//! test then writes every reference intermediate there as raw f32, raster
//! order, named as in [`muse_vision::encode_with`].
//!
//! # Thresholds
//!
//! The two sides do not compute the same arithmetic. The reference under
//! [`MuseVisionNumerics::Fp32`] is fp32 on dequantized weights; llama.cpp's
//! CPU backend rounds the pixels and the patch kernel to F16, quantizes
//! every activation to Q8_0 before multiplying it by a Q8_0 weight, and
//! runs flash attention with F16 keys and values.
//! [`MuseVisionNumerics::LlamaCppQ8Cpu`] emulates those roundings (not
//! ggml's summation order).
//!
//! That difference does not stay small. The tower's residual stream grows
//! a few massive channels (|x| up to ~2e5 by the last block, against a
//! median of ~1e3), and for some tokens the rest of the row, which is what
//! `post_ln` passes on, ends up decided by rounding. Those rows come out of
//! the projector with a cosine anywhere from 0.3 to 0.99 against any other
//! implementation, and which rows they are moves with the rounding. This
//! is a property of the model, not of either side: measured on this image,
//!
//! | pair | whole cosine | worst row | 10th pct row | 25th pct | median |
//! | --- | --- | --- | --- | --- | --- |
//! | llama.cpp flash attn on vs off (both CPU) | 0.877 | 0.366 | 0.988 | 0.997 | 0.9991 |
//! | reference `Fp32` vs `LlamaCppQ8Cpu` | 0.948 | 0.301 | 0.973 | 0.9925 | 0.9985 |
//! | reference `LlamaCppQ8Cpu` vs llama.cpp | 0.909 | 0.374 | 0.988 | 0.9969 | 0.9992 |
//! | reference `Fp32` vs llama.cpp | 0.852 | 0.270 | 0.967 | 0.9907 | 0.9986 |
//!
//! (llama.cpp b13574, CPU backend, flash attention on — its default — for
//! the dump the test reads.) The whole-tensor cosine and the worst row are
//! dominated by those few rows, so the bounds are on row-cosine quantiles,
//! with only a loose floor on the whole tensor. A stage-by-stage
//! comparison against llama.cpp's `MTMD_DEBUG_GRAPH=1` log (first and last
//! three tokens and channels of every node, and each node's sum) agreed to
//! 1e-3 after block 0 and drifted smoothly from there, with no step at any
//! block, windowed or global.

use std::path::PathBuf;
use std::time::Instant;

use llmcuda_gguf::GgufFile;
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::muse_vision::raster::{
    self as muse_vision, MuseVisionConfig, MuseVisionNumerics, MuseVisionWeights,
};

/// Source image size. Preprocesses to 476×168.
const SRC_W: u32 = 470;
const SRC_H: u32 = 170;

/// A bound on one comparison of `[rows][width]` tensors.
struct Bound {
    /// Whole-tensor cosine, lower bound.
    whole: f32,
    /// Row-cosine lower bounds at the 10th, 25th and 50th percentile.
    rows: [f32; 3],
}

/// The percentiles [`Bound::rows`] applies to.
const PERCENTILES: [f64; 3] = [0.10, 0.25, 0.50];

/// Reference under [`MuseVisionNumerics::LlamaCppQ8Cpu`]. Measured: whole
/// 0.9089; rows 0.9882, 0.9969, 0.99919.
const LLAMA_CPP_NUMERICS: Bound = Bound {
    whole: 0.85,
    rows: [0.98, 0.995, 0.999],
};

/// Reference under [`MuseVisionNumerics::Fp32`]. Measured: whole 0.8520;
/// rows 0.9671, 0.9907, 0.99857.
const FP32_NUMERICS: Bound = Bound {
    whole: 0.80,
    rows: [0.95, 0.985, 0.998],
};

/// Per-row cosines of two `[rows][width]` tensors.
fn row_cosines(a: &[f32], b: &[f32], width: usize) -> Vec<f32> {
    a.chunks_exact(width)
        .zip(b.chunks_exact(width))
        .map(|(a, b)| compare(a, b).cosine_similarity)
        .collect()
}

/// The `p` quantile (nearest rank, rounding down) of `v`.
fn quantile(v: &[f32], p: f64) -> f32 {
    let mut s = v.to_vec();
    s.sort_by(f32::total_cmp);
    s[((s.len() - 1) as f64 * p) as usize]
}

/// Compare, print, and return a list of bound violations.
fn measure(
    label: &str,
    got: &[f32],
    want: &[f32],
    width: usize,
    grid_w: usize,
    b: &Bound,
) -> Vec<String> {
    assert_eq!(got.len(), want.len());
    let whole = compare(got, want);
    let rows = row_cosines(got, want, width);
    let mut grid = String::new();
    for (r, c) in rows.iter().enumerate() {
        grid += &format!(" {c:.5}");
        if (r + 1) % grid_w == 0 {
            grid += "\n";
        }
    }
    let worst = rows
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|(r, &c)| (r, c))
        .unwrap();
    let q = PERCENTILES.map(|p| quantile(&rows, p));
    println!("{label}: row cosine over the merged grid:\n{grid}");
    println!("{label}: whole tensor {whole}");
    println!(
        "{label}: worst row {:.5} (row {}); row cosine at 10/25/50% {:.5} {:.5} {:.5}",
        worst.1, worst.0, q[0], q[1], q[2]
    );
    let mut fails = Vec::new();
    if whole.non_finite_count != 0 {
        fails.push(format!(
            "{label}: {} non-finite values",
            whole.non_finite_count
        ));
    }
    if whole.cosine_similarity < b.whole {
        fails.push(format!(
            "{label}: whole cosine {} < {}",
            whole.cosine_similarity, b.whole
        ));
    }
    for ((p, got), want) in PERCENTILES.iter().zip(q).zip(b.rows) {
        if got < want {
            fails.push(format!("{label}: row cosine at {p} is {got} < {want}"));
        }
    }
    fails
}

/// A deterministic test image, interleaved RGB8: horizontal and vertical
/// colour gradients, a red disc, a blue box with diagonal white stripes
/// and a band of alternating dark rows along the bottom. Integer
/// arithmetic only, so the bytes are the same on every machine.
fn synthetic_image(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let mut px = [
                (20 + x * 200 / w) as u8,
                (10 + y * 220 / h) as u8,
                ((x + y) * 255 / (w + h)) as u8,
            ];
            let (dx, dy) = (x as i64 - 120, y as i64 - 85);
            if dx * dx + dy * dy <= 50 * 50 {
                px = [230, 60, (40 + y / 4) as u8];
            }
            if (260..380).contains(&x) && (30..110).contains(&y) {
                px = if ((x + y) / 6).is_multiple_of(2) {
                    [30, 70, 220]
                } else {
                    [240, 240, 235]
                };
            }
            if y >= 140 && (y / 3).is_multiple_of(2) {
                px = px.map(|v| v / 4);
            }
            out.extend(px);
        }
    }
    out
}

fn env_path(var: &str) -> Option<PathBuf> {
    let Some(path) = std::env::var_os(var).map(PathBuf::from) else {
        println!("SKIPPED: {var} not set; see the module docs");
        return None;
    };
    if !path.exists() {
        println!("SKIPPED: {var}={} does not exist", path.display());
        return None;
    }
    Some(path)
}

/// `(n_tokens, n_embd, data)` from an `MTMD_DEBUG_EMBEDDINGS` dump.
fn read_dump(path: &PathBuf) -> (usize, usize, Vec<f32>) {
    let bytes = std::fs::read(path).expect("read golden dump");
    assert!(bytes.len() >= 8, "dump has no header");
    let n_tokens = i32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let n_embd = i32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let data: Vec<f32> = bytes[8..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(
        data.len(),
        n_tokens * n_embd,
        "dump size disagrees with its header"
    );
    (n_tokens, n_embd, data)
}

#[test]
fn synthetic_image_preprocesses_to_two_windows_across() {
    let pre = muse_vision::preprocess(
        &synthetic_image(SRC_W, SRC_H),
        SRC_W,
        SRC_H,
        muse_vision::DEFAULT_MAX_TOKENS,
    );
    assert_eq!((pre.width, pre.height), (476, 168));
    assert_eq!(pre.grid(muse_vision::PATCH), (34, 12));
    assert_eq!(pre.tokens(), 102);
}

#[test]
fn muse_vision_matches_llama_cpp() {
    let rgb = synthetic_image(SRC_W, SRC_H);
    if let Some(path) = std::env::var_os("LLMCUDA_MUSE_VISION_WRITE_PPM") {
        let mut ppm = format!("P6\n{SRC_W} {SRC_H}\n255\n").into_bytes();
        ppm.extend_from_slice(&rgb);
        std::fs::write(&path, ppm).expect("write PPM");
        println!("wrote {}", PathBuf::from(path).display());
    }
    let Some(mmproj) = env_path("LLMCUDA_MUSE_MMPROJ") else {
        return;
    };
    let Some(golden) = env_path("LLMCUDA_MUSE_VISION_GOLDEN") else {
        return;
    };
    let (n_tokens, n_embd, want) = read_dump(&golden);

    let file = GgufFile::open(&mmproj).expect("open mmproj");
    let cfg = MuseVisionConfig::from_gguf(&file).expect("muse-glimmer-1.5 mmproj");
    let t = Instant::now();
    let weights = MuseVisionWeights::load(&file, &cfg).expect("load weights");
    println!("loaded weights in {:.1} s", t.elapsed().as_secs_f64());

    let pre = muse_vision::preprocess(&rgb, SRC_W, SRC_H, cfg.max_tokens);
    let (wp, hp) = pre.grid(cfg.patch);
    println!(
        "preprocessed {SRC_W}x{SRC_H} -> {}x{}, patch grid {wp}x{hp}, {} tokens",
        pre.width,
        pre.height,
        pre.tokens()
    );
    assert_eq!(
        n_tokens,
        pre.tokens(),
        "llama.cpp produced another token count"
    );
    assert_eq!(
        n_embd, cfg.out,
        "llama.cpp produced another embedding width"
    );

    // Optionally write every intermediate as raw f32, for a stage-by-stage
    // comparison against llama.cpp's MTMD_DEBUG_GRAPH=1 log.
    let taps = std::env::var_os("LLMCUDA_MUSE_VISION_TAPS").map(PathBuf::from);
    let mut outputs = Vec::new();
    let mut fails = Vec::new();
    for (numerics, bound) in [
        (MuseVisionNumerics::LlamaCppQ8Cpu, LLAMA_CPP_NUMERICS),
        (MuseVisionNumerics::Fp32, FP32_NUMERICS),
    ] {
        let mut tap = |name: &str, value: &[f32]| {
            if let Some(dir) = &taps {
                let bytes: Vec<u8> = value.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(dir.join(format!("{numerics:?}-{name}.f32")), bytes)
                    .expect("write tap");
            }
        };
        let t = Instant::now();
        let got = muse_vision::encode_with(&pre, &weights, &cfg, numerics, &mut tap);
        println!(
            "{numerics:?}: encoded in {:.1} s",
            t.elapsed().as_secs_f64()
        );
        fails.extend(measure(
            &format!("{numerics:?}"),
            &got,
            &want,
            n_embd,
            wp / 2,
            &bound,
        ));
        outputs.push(got);
    }
    // For scale: how far the reference moves under llama.cpp's roundings.
    let own = row_cosines(&outputs[0], &outputs[1], n_embd);
    println!(
        "reference Fp32 vs LlamaCppQ8Cpu: whole {}; row cosine at 10/25/50% {:.5} {:.5} {:.5}",
        compare(&outputs[1], &outputs[0]),
        quantile(&own, 0.10),
        quantile(&own, 0.25),
        quantile(&own, 0.50)
    );
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
