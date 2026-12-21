//! Cross-implementation check of the `muse-glimmer-1.5` encoder reference
//! against llama.cpp's own execution of the same mmproj file.
//!
//! `tools/oracle/capture_muse_vision.cpp` drives llama.cpp's libmtmd on the
//! CPU over a fixed set of synthetic inputs — a checkerboard, a textured
//! gradient, noise wide enough for six attention windows, two frame pairs,
//! one image shrunk under a lowered token ceiling, one run with flash
//! attention — and writes, per input, the bytes, the preprocessed graph
//! input, intermediate graph tensors and the final embeddings. These tests
//! rerun the reference on the stored bytes and compare:
//!
//! - the token count of a sweep of image and frame sizes, exactly;
//! - the preprocessed input, bit for bit, through the Lanczos resize;
//! - every stage fed llama.cpp's own input — each block its previous
//!   block's captured output, the tail the last block's — under
//!   [`MuseVisionNumerics::LlamaCppCpu`], which rounds where llama.cpp's CPU
//!   backend does: tight, so that a structural mistake cannot hide in
//!   rounding;
//! - every captured tensor of the whole encoder run end to end, and its
//!   output, under the same numerics;
//! - the final embeddings under [`MuseVisionNumerics::Fp32`], which
//!   measures what those roundings are worth at the output;
//! - the flash-attention capture under
//!   [`MuseVisionNumerics::LlamaCppCpuFlashAttn`].
//!
//! Captured goldens are never committed (AGENTS.md). The tests read
//! `LLMCUDA_MUSE_VISION_GOLDEN_DIR` and SKIP without it, or without the
//! mmproj (`LLMCUDA_MUSE_MMPROJ`, default the in-tree model directory).
//! A skipped test is not a passing test. To regenerate:
//!
//! ```sh
//! cd tools/oracle && make capture_muse_vision
//! mkdir -p $LLMCUDA_MUSE_VISION_GOLDEN_DIR
//! CUDA_VISIBLE_DEVICES="" ./capture_muse_vision <Muse-Glimmer-1.5-30B-*.gguf> \
//!   <mmproj-Muse-Glimmer-1.5-30B-BF16.gguf> $LLMCUDA_MUSE_VISION_GOLDEN_DIR 20
//! ```
//!
//! The language model is opened vocabulary-only; about three minutes on 20
//! cores and 1.5 GB of output.
//!
//! # Thresholds
//!
//! Measured against llama.cpp 79513e8, CPU backend (its CUDA backend was
//! not run), BF16 mmproj, on a 20-core x86 host. Figures are max-abs
//! relative to the tensor's largest value, and `1 - cosine`.
//!
//! A stage fed llama.cpp's input agrees to 1.7e-3 relative and `1 - cosine`
//! 2.4e-7 at worst (the 64×48 checkerboard, 24 patches, where one element
//! weighs most); the larger inputs to 4.4e-4. That is the structural check.
//!
//! Chained, the encoder is not tame. From block 33 two channels carry
//! massive activations, about 194,000 in the last block on every capture,
//! and those blocks amplify any arithmetic difference: llama.cpp's BF16
//! rounding of each product's input flips here and there against ours, and
//! by the last block the massive channel of some patches differs by tens of
//! percent. The post-norm divides each patch by a deviation those channels
//! dominate. So the chained bounds are cosine-led and loose by design: one
//! output value can be a quarter of the tensor's largest away while the
//! tensor's cosine stays within 1e-2.
//!
//! | capture | tokens | `LlamaCppCpu` output | `Fp32` output |
//! | --- | --- | --- | --- |
//! | checker 64×48 | 6 | 8.8e-3, 2.1e-5 | 9.4e-3, 4.1e-5 |
//! | gradient 333×207 | 77 | 2.7e-1, 3.3e-3 | 4.3e-1, 5.8e-3 |
//! | gradient 500×380, 20-token ceiling | 20 | 1.2e-2, 1.0e-4 | 2.4e-2, 3.7e-4 |
//! | noise 1000×600, six windows | 735 | 1.2e-1, 1.0e-3 | 2.1e-2, 3.8e-4 |
//! | pair, gradient 320×240 | 20 | 4.6e-2, 2.4e-4 | 4.1e-2, 3.0e-4 |
//! | pair, noise 1280×720 | 252 | 3.4e-2, 2.1e-4 | 3.3e-2, 4.6e-4 |
//!
//! The worst chained intermediate is the gradient's last residual, `1 -
//! cosine` 2.0e-3. Against the flash-attention capture of the gradient the
//! output is 2.1e-1, 2.4e-3 under `LlamaCppCpuFlashAttn` and 2.4e-1, 2.1e-3
//! under `Fp32`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use llmcuda_gguf::GgufFile;
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::muse_vision::{
    self, MuseVisionNumerics, MuseVisionWeights, PreprocessedMuseImage,
};
use llmcuda_model::MuseVisionConfig;

const DEFAULT_MMPROJ_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
);

/// A bound on one comparison: largest absolute difference relative to the
/// tensor's largest value, and smallest cosine similarity. Relative,
/// because the residual stream of this tower grows to the thousands while
/// its normalized tensors stay near one.
#[derive(Clone, Copy)]
struct Bound {
    rel_max_abs: f32,
    min_cosine: f32,
}

/// Any captured tensor of a stage fed llama.cpp's own input (a block its
/// previous block's captured output), reference under `LlamaCppCpu`.
/// Measured worst: 1.7e-3, 2.4e-7.
const FED: Bound = Bound {
    rel_max_abs: 5e-3,
    min_cosine: 1.0 - 1e-6,
};

/// Any captured tensor of the encoder run end to end, under
/// `LlamaCppCpu`: cosine only, for the reason in the module documentation.
/// Measured worst `1 - cosine`: 2.0e-3.
const CHAINED: Bound = Bound {
    rel_max_abs: f32::INFINITY,
    min_cosine: 1.0 - 1e-2,
};

/// Final embeddings under `LlamaCppCpu`. Measured worst: 2.7e-1, 3.3e-3.
const CHAINED_OUTPUT: Bound = Bound {
    rel_max_abs: 0.5,
    min_cosine: 1.0 - 1e-2,
};

/// Final embeddings under `Fp32`, against any capture: what llama.cpp's
/// F16 pixels and BF16 activations are worth at the output. Measured
/// worst: 4.3e-1, 5.8e-3.
const FP32_OUTPUT: Bound = Bound {
    rel_max_abs: 0.75,
    min_cosine: 1.0 - 2e-2,
};

/// Final embeddings of the flash-attention capture under
/// `LlamaCppCpuFlashAttn`. Measured: 2.1e-1, 2.4e-3.
const FLASH_ATTN_OUTPUT: Bound = Bound {
    rel_max_abs: 0.5,
    min_cosine: 1.0 - 1e-2,
};

fn golden_dir() -> Option<PathBuf> {
    let Some(dir) = std::env::var_os("LLMCUDA_MUSE_VISION_GOLDEN_DIR").map(PathBuf::from) else {
        println!(
            "SKIPPED: LLMCUDA_MUSE_VISION_GOLDEN_DIR not set; see module docs to generate goldens"
        );
        return None;
    };
    if !dir.is_dir() {
        println!("SKIPPED: golden directory {} does not exist", dir.display());
        return None;
    }
    Some(dir)
}

fn weights() -> Option<MuseVisionWeights> {
    let path = std::env::var_os("LLMCUDA_MUSE_MMPROJ")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_MMPROJ_PATH));
    if !path.exists() {
        println!(
            "SKIPPED: mmproj not found at {}; set LLMCUDA_MUSE_MMPROJ",
            path.display()
        );
        return None;
    }
    let file = GgufFile::open(&path).expect("mmproj parses");
    let cfg = MuseVisionConfig::muse_glimmer_1_5();
    Some(MuseVisionWeights::from_gguf(&file, &cfg).expect("mmproj is a muse-glimmer-1.5 encoder"))
}

/// One capture: the `LLMCGOLD` container `capture_muse_vision` writes.
struct Golden {
    name: String,
    width: u32,
    height: u32,
    rgb: Vec<u8>,
    /// A pair's second frame.
    rgb_1: Option<Vec<u8>>,
    max_tokens: u32,
    flash_attn: bool,
    /// Graph tensors by node name, flat in ggml order (`ne[0]` fastest),
    /// which for these is row-major `[rows][channels]`.
    tensors: HashMap<String, Vec<f32>>,
}

fn read_golden(path: &Path) -> Golden {
    let bytes = std::fs::read(path).expect("golden file reads");
    assert_eq!(&bytes[..8], b"LLMCGOLD", "{}: bad magic", path.display());
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    assert_eq!(u32_at(8), 1, "container version");
    let n_records = u32_at(12);

    let mut at = 16;
    let mut ints: HashMap<String, (Vec<u64>, Vec<i32>)> = HashMap::new();
    let mut tensors = HashMap::new();
    for _ in 0..n_records {
        let name_len = u32_at(at) as usize;
        let name = String::from_utf8(bytes[at + 4..at + 4 + name_len].to_vec()).unwrap();
        at += 4 + name_len;
        let dtype = u32_at(at);
        let ne: Vec<u64> = (0..4).map(|i| u64_at(at + 4 + 8 * i)).collect();
        let n = u64_at(at + 36) as usize;
        at += 44;
        let payload = bytes[at..at + 4 * n].as_chunks::<4>().0;
        at += 4 * n;
        match dtype {
            0 => {
                let values = payload.iter().map(|c| f32::from_le_bytes(*c)).collect();
                tensors.insert(name, values);
            }
            1 => {
                let values = payload.iter().map(|c| i32::from_le_bytes(*c)).collect();
                ints.insert(name, (ne, values));
            }
            other => panic!("{}: record {name} has dtype {other}", path.display()),
        }
    }
    assert_eq!(at, bytes.len(), "{}: trailing bytes", path.display());

    let to_u8 = |v: &[i32]| v.iter().map(|&v| v as u8).collect::<Vec<u8>>();
    let (ne, rgb) = &ints["image_rgb"];
    Golden {
        name: path.file_stem().unwrap().to_string_lossy().into_owned(),
        width: ne[1] as u32,
        height: ne[2] as u32,
        rgb: to_u8(rgb),
        rgb_1: ints.get("image_rgb_1").map(|(_, v)| to_u8(v)),
        max_tokens: ints["image_max_tokens"].1[0] as u32,
        flash_attn: ints["flash_attn"].1[0] != 0,
        tensors,
    }
}

/// Every capture in `dir`, smallest first.
fn goldens(dir: &Path) -> Vec<Golden> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("golden directory lists")
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "bin"))
        .collect();
    paths.sort_by_key(|path| std::fs::metadata(path).unwrap().len());
    assert!(!paths.is_empty(), "no captures in {}", dir.display());
    paths.iter().map(|path| read_golden(path)).collect()
}

fn preprocess(cfg: &MuseVisionConfig, g: &Golden) -> PreprocessedMuseImage {
    match &g.rgb_1 {
        Some(second) => muse_vision::preprocess_pair(cfg, &g.rgb, second, g.width, g.height),
        None => muse_vision::preprocess_image(cfg, &g.rgb, g.width, g.height, g.max_tokens),
    }
    .expect("golden input preprocesses")
}

/// The patches as llama.cpp's graph input: `[frame][c][y][x]`.
fn planar(cfg: &MuseVisionConfig, image: &PreprocessedMuseImage) -> Vec<f32> {
    let p = cfg.patch_size as usize;
    let (gw, gh) = (image.grid_w as usize, image.grid_h as usize);
    let (w, h) = (gw * p, gh * p);
    let elems = 3 * p * p;
    let mut out = vec![0.0f32; image.frames() * 3 * w * h];
    for f in 0..image.frames() {
        let frame = image.frame(f, elems);
        for (i, patch) in frame.chunks_exact(elems).enumerate() {
            let (px, py) = (i % gw, i / gw);
            for c in 0..3 {
                for ky in 0..p {
                    for kx in 0..p {
                        let (x, y) = (px * p + kx, py * p + ky);
                        out[((f * 3 + c) * h + y) * w + x] = patch[(c * p + ky) * p + kx];
                    }
                }
            }
        }
    }
    out
}

#[test]
fn token_counts_match_llama_cpp_over_a_sweep_of_sizes() {
    let Some(dir) = golden_dir() else { return };
    let cfg = MuseVisionConfig::muse_glimmer_1_5();
    let sweep = std::fs::read_to_string(dir.join("sizes.txt")).expect("sizes.txt reads");
    let mut checked = 0;
    for line in sweep.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let n = |i: usize| f[i].parse::<u32>().unwrap();
        let (w, h, max, tokens) = (n(1), n(2), n(3), n(6) as usize);
        let got = match f[0] {
            "image" => muse_vision::image_tokens(&cfg, w, h, max),
            "video" => muse_vision::pair_tokens(&cfg, w, h),
            other => panic!("sizes.txt: unknown kind {other}"),
        };
        assert_eq!(got, tokens, "{} {w}x{h} under {max} tokens", f[0]);
        checked += 1;
    }
    assert!(checked > 0, "sizes.txt is empty");
    println!("{checked} sizes agree with llama.cpp on the token count");
}

#[test]
fn preprocessing_matches_llama_cpp_bit_for_bit() {
    let Some(dir) = golden_dir() else { return };
    let cfg = MuseVisionConfig::muse_glimmer_1_5();
    for g in goldens(&dir) {
        let image = preprocess(&cfg, &g);
        let ours = planar(&cfg, &image);
        let theirs = &g.tensors["inp_raw"];
        assert_eq!(ours.len(), theirs.len(), "{}: canvas size", g.name);
        let differing = ours
            .iter()
            .zip(theirs)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let worst = ours
            .iter()
            .zip(theirs)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "{}: {}x{} -> {}x{} patches: {differing} of {} values differ, by at most {worst:.3e}",
            g.name,
            g.width,
            g.height,
            image.grid_w,
            image.grid_h,
            ours.len()
        );
        assert_eq!(differing, 0, "{}: preprocessed pixels differ", g.name);
    }
}

/// Max-abs relative to the largest value of `theirs`, and cosine.
fn measure(ours: &[f32], theirs: &[f32]) -> (f32, f32, f32, usize) {
    let r = compare(ours, theirs);
    let scale = theirs.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    (
        r.max_abs_error / scale,
        r.cosine_similarity,
        scale,
        r.non_finite_count,
    )
}

fn in_bound(m: (f32, f32, f32, usize), bound: Bound) -> bool {
    m.3 == 0 && m.0 <= bound.rel_max_abs && m.1 >= bound.min_cosine
}

/// Compare `ours` with `theirs` and report; returns whether it is in bound.
fn within(label: &str, ours: &[f32], theirs: &[f32], bound: Bound) -> bool {
    assert_eq!(ours.len(), theirs.len(), "{label}: size");
    let m = measure(ours, theirs);
    let ok = in_bound(m, bound);
    println!(
        "{label}: max-abs {:.3e} of largest {:.3e}, 1-cos {:.3e}{}",
        m.0,
        m.2,
        1.0 - f64::from(m.1),
        if ok { "" } else { "  <-- OUT OF BOUND" }
    );
    ok
}

#[test]
fn the_chained_encoder_stays_near_every_captured_tensor() {
    let Some(dir) = golden_dir() else { return };
    let Some(w) = weights() else { return };
    let cfg = MuseVisionConfig::muse_glimmer_1_5();
    // Set to print every tensor's figures rather than the worst per input.
    let trace = std::env::var_os("LLMCUDA_MUSE_VISION_TRACE").is_some();
    let mut failures = Vec::new();
    for g in goldens(&dir).iter().filter(|g| !g.flash_attn) {
        let image = preprocess(&cfg, g);
        let mut worst: Option<(String, f32, f32)> = None;
        let mut compared = 0;
        let started = std::time::Instant::now();
        let out = muse_vision::encode_tapped(
            &cfg,
            &w,
            &image,
            MuseVisionNumerics::LlamaCppCpu,
            &mut |name, value| {
                let Some(theirs) = g.tensors.get(name) else {
                    return;
                };
                assert_eq!(value.len(), theirs.len(), "{}: {name} size", g.name);
                let m = measure(value, theirs);
                compared += 1;
                if trace {
                    println!(
                        "{} {name}: max-abs {:.3e} of {:.3e}, 1-cos {:.3e}",
                        g.name,
                        m.0,
                        m.2,
                        1.0 - f64::from(m.1)
                    );
                }
                if !in_bound(m, CHAINED) {
                    failures.push(format!(
                        "{} {name}: max-abs {:.3e} of {:.3e}, cosine {}",
                        g.name, m.0, m.2, m.1
                    ));
                }
                if worst.as_ref().is_none_or(|w| m.0 > w.1) {
                    worst = Some((name.to_string(), m.0, m.1));
                }
            },
        );
        // Every node the capture holds must have been produced: all but
        // the graph input and the final output.
        assert_eq!(
            compared,
            g.tensors.len() - 2,
            "{}: the capture holds nodes the reference did not report",
            g.name
        );
        let (node, rel, cosine) = worst.unwrap();
        println!(
            "{}: {compared} tensors in {:.1} s; worst {node}: max-abs {rel:.3e} relative, 1-cos {:.3e}",
            g.name,
            started.elapsed().as_secs_f64(),
            1.0 - f64::from(cosine)
        );
        if !within(
            &format!("{} output (LlamaCppCpu)", g.name),
            &out,
            &g.tensors["output"],
            CHAINED_OUTPUT,
        ) {
            failures.push(format!("{} output", g.name));
        }
    }
    assert!(
        failures.is_empty(),
        "out of bound:\n{}",
        failures.join("\n")
    );
}

/// Bound and record one tap against the capture, if the capture holds it.
struct Checker<'a> {
    g: &'a Golden,
    bound: Bound,
    trace: bool,
    compared: usize,
    worst: Option<(String, f32, f32)>,
    failures: Vec<String>,
}

impl<'a> Checker<'a> {
    fn new(g: &'a Golden, bound: Bound) -> Self {
        Self {
            g,
            bound,
            trace: std::env::var_os("LLMCUDA_MUSE_VISION_TRACE").is_some(),
            compared: 0,
            worst: None,
            failures: Vec::new(),
        }
    }

    fn check(&mut self, name: &str, value: &[f32]) {
        let Some(theirs) = self.g.tensors.get(name) else {
            return;
        };
        assert_eq!(value.len(), theirs.len(), "{}: {name} size", self.g.name);
        let m = measure(value, theirs);
        self.compared += 1;
        if self.trace {
            println!(
                "{} {name}: max-abs {:.3e} of {:.3e}, 1-cos {:.3e}",
                self.g.name,
                m.0,
                m.2,
                1.0 - f64::from(m.1)
            );
        }
        if !in_bound(m, self.bound) {
            self.failures.push(format!(
                "{} {name}: max-abs {:.3e} of {:.3e}, cosine {}",
                self.g.name, m.0, m.2, m.1
            ));
        }
        if self.worst.as_ref().is_none_or(|w| m.0 > w.1) {
            self.worst = Some((name.to_string(), m.0, m.1));
        }
    }
}

#[test]
fn each_stage_matches_when_fed_llama_cpp_s_own_input() {
    let Some(dir) = golden_dir() else { return };
    let Some(w) = weights() else { return };
    let cfg = MuseVisionConfig::muse_glimmer_1_5();
    let hidden = cfg.hidden_size as usize;
    let numerics = MuseVisionNumerics::LlamaCppCpu;
    let mut failures = Vec::new();
    for g in goldens(&dir).iter().filter(|g| !g.flash_attn) {
        let image = preprocess(&cfg, g);
        let mut c = Checker::new(g, FED);
        let (_, order, lens) =
            muse_vision::embeddings(&cfg, &w, &image, numerics, &mut |n, v| c.check(n, v));
        let mut blocks = 0;
        for (il, b) in w.blocks.iter().enumerate() {
            // Block 0 reads the pre-LN of the regrouped embeddings; every
            // other block the previous block's output.
            let x = if il == 0 {
                llmcuda_kernels::inkling_vision::layer_norm_rows(
                    &g.tensors["after_sp_perm"],
                    hidden,
                    &w.pre_ln_w,
                    &w.pre_ln_b,
                    cfg.ln_eps,
                )
            } else if let Some(x) = g.tensors.get(&format!("layer_out-{}", il - 1)) {
                x.clone()
            } else {
                continue;
            };
            let window = (!cfg.is_global(il as u32)).then_some(lens.as_slice());
            muse_vision::block(
                &cfg,
                &w,
                b,
                &x,
                &order,
                image.grid_w,
                window,
                numerics,
                il,
                &mut |n, v| c.check(n, v),
            );
            blocks += 1;
        }
        let last = g.tensors[&format!("layer_out-{}", cfg.num_layers - 1)].clone();
        muse_vision::finish(
            &cfg,
            &w,
            &last,
            &order,
            image.grid_w,
            image.grid_h,
            image.video,
            numerics,
            &mut |n, v| c.check(n, v),
        );
        let (node, rel, cosine) = c.worst.clone().unwrap();
        println!(
            "{}: {blocks} blocks fed, {} tensors; worst {node}: max-abs {rel:.3e} relative, 1-cos {:.3e}",
            g.name,
            c.compared,
            1.0 - f64::from(cosine)
        );
        assert!(blocks > 1, "{}: no block after the first was fed", g.name);
        failures.extend(c.failures);
    }
    assert!(
        failures.is_empty(),
        "out of bound:\n{}",
        failures.join("\n")
    );
}

#[test]
fn final_embeddings_match_under_the_other_numerics() {
    let Some(dir) = golden_dir() else { return };
    let Some(w) = weights() else { return };
    let cfg = MuseVisionConfig::muse_glimmer_1_5();
    let mut failures = Vec::new();
    for g in goldens(&dir) {
        let image = preprocess(&cfg, &g);
        let mut check = |numerics: MuseVisionNumerics, bound: Bound| {
            let out = muse_vision::encode_tapped(&cfg, &w, &image, numerics, &mut |_, _| {});
            assert_eq!(out.len(), image.tokens(&cfg) * cfg.projection_dim as usize);
            let label = format!(
                "{} output ({numerics:?}, {} tokens)",
                g.name,
                image.tokens(&cfg)
            );
            if !within(&label, &out, &g.tensors["output"], bound) {
                failures.push(label);
            }
        };
        check(MuseVisionNumerics::Fp32, FP32_OUTPUT);
        if g.flash_attn {
            check(MuseVisionNumerics::LlamaCppCpuFlashAttn, FLASH_ATTN_OUTPUT);
        }
    }
    assert!(
        failures.is_empty(),
        "out of bound:\n{}",
        failures.join("\n")
    );
}
