//! Cross-implementation check of the `pixtral` tower's reference against
//! llama.cpp's own execution of the same mmproj file.
//!
//! `tools/oracle/capture_pixtral.cpp` drives llama.cpp's libmtmd on the CPU
//! over a few synthetic images and writes, per image, the bytes, the
//! preprocessed graph input, intermediate graph tensors and the final
//! embeddings. These tests rerun the reference on the stored bytes and
//! compare:
//!
//! - the grid of a sweep of image sizes under four ceilings, exactly;
//! - the preprocessed input, bit for bit, through the bicubic resize;
//! - every stage fed llama.cpp's own input: tight, so that a structural
//!   mistake cannot hide in rounding;
//! - every captured tensor of the whole tower run end to end, and its
//!   output;
//! - the rows llama.cpp puts between the grid's, against the file's.
//!
//! The captures are of the file with its Q8_0 matrices widened to F16
//! (`tools/oracle/widen_gguf.cpp`). Of the file as it is they say little:
//! llama.cpp rounds what it multiplies a Q8_0 matrix with to eight bits,
//! and that alone turns the output by 1e-4 to 1e-2.
//!
//! Captured goldens are never committed (AGENTS.md). The tests read
//! `LLMCUDA_PIXTRAL_GOLDEN_DIR` and SKIP without it, or without the mmproj
//! (`LLMCUDA_NEMOCHONK_MMPROJ`, default the in-tree model directory). A
//! skipped test is not a passing test. docs/ORACLE.md says how to capture.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::pixtral_vision::{self, PixtralWeights};
use llmcuda_kernels::quant::dequantize_tensor;
use llmcuda_kernels::vision::PreprocessedImage;
use llmcuda_model::PixtralConfig;

const CFG: PixtralConfig = PixtralConfig::nemochonk();

const DEFAULT_MMPROJ_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/NemoChonk-Nano-95B-A7B-Preview-GGUF/\
     mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
);

/// A bound on one comparison: largest absolute difference relative to the
/// tensor's largest value, and largest `1 - cosine`.
#[derive(Clone, Copy)]
struct Bound(f64, f64);

/// A tensor of a stage fed llama.cpp's own input.
const FED: Bound = Bound(3e-3, 1e-6);
/// A tensor of the tower run end to end. Its last blocks amplify what
/// llama.cpp rounds to binary16 on the way, and single elements far more than
/// the whole: in a smooth picture of 3,080 patches one is off by a quarter
/// of the largest where the output turns by 5e-4.
const CHAINED: Bound = Bound(0.4, 2e-3);

fn golden_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("LLMCUDA_PIXTRAL_GOLDEN_DIR").map(PathBuf::from);
    let dir = dir.filter(|d| d.is_dir());
    if dir.is_none() {
        println!("SKIPPED: LLMCUDA_PIXTRAL_GOLDEN_DIR is not a directory; see docs/ORACLE.md");
    }
    dir
}

fn mmproj() -> Option<GgufFile> {
    let path = std::env::var_os("LLMCUDA_NEMOCHONK_MMPROJ")
        .map_or_else(|| PathBuf::from(DEFAULT_MMPROJ_PATH), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no mmproj at {}", path.display());
        return None;
    }
    Some(GgufFile::open(&path).expect("mmproj parses"))
}

/// One capture: the `LLMCGOLD` container `capture_pixtral` writes.
struct Golden {
    name: String,
    image: PreprocessedImage,
    /// Graph tensors by node name, `[rows][channels]`; and as `rows` the
    /// output without what it has between the rows of the grid.
    tensors: HashMap<String, Vec<f32>>,
    /// That.
    between: Vec<f32>,
}

fn read_golden(path: &Path) -> Golden {
    let bytes = std::fs::read(path).expect("golden file reads");
    assert_eq!(&bytes[..8], b"LLMCGOLD", "{}: bad magic", path.display());
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    let (mut at, mut ints) = (16, HashMap::new());
    let mut tensors: HashMap<String, Vec<f32>> = HashMap::new();
    for _ in 0..u32_at(12) {
        let len = u32_at(at) as usize;
        let name = String::from_utf8(bytes[at + 4..at + 4 + len].to_vec()).unwrap();
        at += 4 + len;
        let (dtype, dims) = (u32_at(at), [u64_at(at + 12), u64_at(at + 20)]);
        let n = u64_at(at + 36) as usize;
        let payload = bytes[at + 44..at + 44 + 4 * n].as_chunks::<4>().0;
        at += 44 + 4 * n;
        if dtype == 0 {
            let values = payload.iter().map(|c| f32::from_le_bytes(*c)).collect();
            tensors.insert(name, values);
        } else {
            let values: Vec<i32> = payload.iter().map(|c| i32::from_le_bytes(*c)).collect();
            ints.insert(name, (dims, values));
        }
    }
    assert_eq!(at, bytes.len(), "{}: trailing bytes", path.display());
    let ([w, h], rgb) = &ints["image_rgb"];
    let rgb: Vec<u8> = rgb.iter().map(|&v| v as u8).collect();
    let max = ints["image_max_tokens"].1[0] as u32;
    let image = pixtral_vision::preprocess(&CFG, &rgb, *w as u32, *h as u32, max);
    let image = image.expect("the image preprocesses");
    // Each row of the grid but the last has one row more.
    let output = tensors.remove("output").expect("the output");
    let (columns, width) = (image.grid_w as usize / 2, CFG.projection_dim as usize);
    let (mut rows, mut between) = (Vec::new(), Vec::new());
    for (i, row) in output.chunks_exact(width).enumerate() {
        let to = if i % (columns + 1) == columns {
            &mut between
        } else {
            &mut rows
        };
        to.extend_from_slice(row);
    }
    tensors.insert("rows".to_owned(), rows);
    Golden {
        name: path.file_stem().unwrap().to_string_lossy().into_owned(),
        image,
        tensors,
        between,
    }
}

/// Every capture in `dir`, smallest first.
fn goldens(dir: &Path) -> impl Iterator<Item = Golden> {
    let entries = std::fs::read_dir(dir).expect("golden directory lists");
    let mut paths: Vec<PathBuf> = entries
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "bin"))
        .collect();
    paths.sort_by_key(|path| std::fs::metadata(path).unwrap().len());
    assert!(!paths.is_empty(), "no captures in {}", dir.display());
    paths.into_iter().map(|path| read_golden(&path))
}

/// Compares taps with a capture's tensors of the same names.
struct Checker<'a> {
    g: &'a Golden,
    bound: Bound,
    compared: usize,
    worst: (String, f64, f64),
    failures: Vec<String>,
}

impl<'a> Checker<'a> {
    fn new(g: &'a Golden, bound: Bound) -> Self {
        Self {
            g,
            bound,
            compared: 0,
            worst: (String::new(), 0.0, 0.0),
            failures: Vec::new(),
        }
    }

    fn check(&mut self, name: &str, ours: &[f32]) {
        let Some(theirs) = self.g.tensors.get(name) else {
            return;
        };
        assert_eq!(ours.len(), theirs.len(), "{}: {name} size", self.g.name);
        let r = compare(ours, theirs);
        let largest = theirs.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
        let off = f64::from(r.max_abs_error / largest);
        let turn = 1.0 - f64::from(r.cosine_similarity);
        self.compared += 1;
        if std::env::var_os("LLMCUDA_PIXTRAL_TRACE").is_some() {
            println!(
                "{} {name}: {off:.2e} of {largest:.2e}, {turn:.2e}",
                self.g.name
            );
        }
        if r.non_finite_count > 0 || off > self.bound.0 || turn > self.bound.1 {
            let line = format!(
                "{} {name}: {off:.2e} of {largest:.2e}, {turn:.2e}",
                self.g.name
            );
            self.failures.push(line);
        }
        if off > self.worst.1 {
            self.worst = (name.to_owned(), off, turn);
        }
    }

    fn report(self, what: &str) -> Vec<String> {
        let (node, off, turn) = self.worst;
        println!(
            "{} {what}: {} tensors, worst {node}: max-abs {off:.2e} of the largest, 1-cos {turn:.2e}",
            self.g.name, self.compared
        );
        self.failures
    }
}

fn none_failed(failures: &[String]) {
    assert!(
        failures.is_empty(),
        "out of bound:\n{}",
        failures.join("\n")
    );
}

#[test]
fn grids_match_llama_cpp_over_a_sweep_of_sizes() {
    let Some(dir) = golden_dir() else { return };
    let sweep = std::fs::read_to_string(dir.join("sizes.txt")).expect("sizes.txt reads");
    for line in sweep.lines() {
        let n: Vec<u32> = line
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        let &[w, h, max, cells_w, cells_h, rows] = &n[..] else {
            panic!("sizes.txt: {line}");
        };
        let (gw, gh) = pixtral_vision::image_grid(&CFG, w, h, max).expect("a grid");
        // llama.cpp names no grid for this projector: all its rows are one.
        assert_eq!(gw * gh + gh - 1, rows, "{w}x{h} under {max}: {gw}x{gh}");
        assert_eq!(cells_w * cells_h, rows, "{line}");
    }
    println!("{} sizes agree", sweep.lines().count());
    assert!(sweep.lines().count() > 50);
}

#[test]
fn preprocessing_matches_llama_cpp_bit_for_bit() {
    let Some(dir) = golden_dir() else { return };
    let p = CFG.patch_size as usize;
    for g in goldens(&dir) {
        let (gw, gh) = (g.image.grid_w as usize, g.image.grid_h as usize);
        // llama.cpp's graph input is planar: `[c][y][x]`.
        let theirs = &g.tensors["inp_raw"];
        assert_eq!(theirs.len(), g.image.patches.len(), "{}: size", g.name);
        for (i, &ours) in g.image.patches.iter().enumerate() {
            let (patch, at) = (i / (3 * p * p), i % (3 * p * p));
            let (x, y) = (patch % gw * p + at % p, patch / gw * p + at / p % p);
            let want = theirs[(at / (p * p) * gh * p + y) * gw * p + x];
            assert_eq!(ours.to_bits(), want.to_bits(), "{}: value {i}", g.name);
        }
        println!("{}: {gw}x{gh} patches, every bit", g.name);
    }
}

#[test]
fn each_stage_matches_when_fed_llama_cpp_s_own_input() {
    let (Some(dir), Some(file)) = (golden_dir(), mmproj()) else {
        return;
    };
    let w = PixtralWeights::from_gguf(&file, &CFG).expect("a pixtral tower");
    let last = CFG.num_layers as usize - 1;
    let (mut fed, mut failures) = (0, Vec::new());
    for g in goldens(&dir) {
        let Some(end) = g.tensors.get(&format!("layer_out-{last}")) else {
            continue;
        };
        let mut c = Checker::new(&g, FED);
        let grid = (g.image.grid_w, g.image.grid_h);
        for il in 0..=last {
            let x = match il {
                0 => &g.tensors["pre_ln"],
                il => &g.tensors[&format!("layer_out-{}", il - 1)],
            };
            let b = w.block(il).expect("the block reads");
            pixtral_vision::block(&CFG, &b, x, grid.0, il, &mut |n, v| c.check(n, v));
        }
        let out = pixtral_vision::finish(&CFG, &w, end, grid, &mut |n, v| c.check(n, v));
        c.check("rows", &out);
        failures.extend(c.report("fed"));
        fed += 1;
    }
    assert!(fed > 0, "no capture holds every layer");
    none_failed(&failures);
}

#[test]
fn the_chained_tower_stays_near_every_captured_tensor() {
    let (Some(dir), Some(file)) = (golden_dir(), mmproj()) else {
        return;
    };
    let w = PixtralWeights::from_gguf(&file, &CFG).expect("a pixtral tower");
    let between = file.tensor_bytes("v.token_embd.img_break").expect("there");
    let between = dequantize_tensor(GgmlType::F32, between).expect("fp32");
    let mut failures = Vec::new();
    for g in goldens(&dir) {
        let mut c = Checker::new(&g, CHAINED);
        let tap = &mut |n: &str, v: &[f32]| c.check(n, v);
        let out = pixtral_vision::encode_tapped(&CFG, &w, &g.image, tap);
        c.check("rows", &out.expect("encodes"));
        // All but the graph input.
        assert_eq!(c.compared, g.tensors.len() - 1, "{}", g.name);
        failures.extend(c.report("chained"));
        let grid_rows = g.image.grid_h as usize / 2;
        assert_eq!(
            g.between.len(),
            (grid_rows - 1) * between.len(),
            "{}",
            g.name
        );
        for row in g.between.chunks_exact(between.len()) {
            assert!(row == between, "{}: a row between the grid's", g.name);
        }
    }
    none_failed(&failures);
}
