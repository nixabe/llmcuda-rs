//! Cross-implementation check of the `hy_v4_flash` tower's reference against
//! llama.cpp's own execution of the same mmproj file.
//!
//! `tools/oracle/capture_hy4_vision.cpp` drives llama.cpp's libmtmd over
//! three synthetic images and writes, for each, its bytes, the preprocessed
//! graph input, the rows before the first block and after each, and the
//! final embeddings. These tests rerun the reference on the stored bytes and
//! compare:
//!
//! - the token grid of a sweep of image sizes, exactly;
//! - the preprocessed input, bit for bit, through the bicubic resize;
//! - each part of the tower on llama.cpp's own input, with its form of the
//!   activation ([`Gelu::Tanh`]): the embedding, the blocks one after
//!   another, the projector;
//! - the whole under the publisher's activation, [`Gelu::Exact`], which is
//!   what is served: it says what the two implementations differ by.
//!
//! The capture is of the published Q8_0 file with its matrices widened to
//! F32 (`tools/oracle/widen_gguf.cpp`), the same values: llama.cpp rounds
//! what it multiplies a Q8_0 or F16 matrix with. Against a capture of the
//! file as it is, on either of its backends, the blocks' rows are 2e-4 of
//! cosine apart at worst; against the widened one, a millionth of the
//! largest value. Its convolutions, the patches' and the projector's, are
//! in binary16 on a GPU whatever the file holds, which is a few thousandths.
//!
//! Captured goldens are never committed (AGENTS.md). The tests read
//! `LLMCUDA_HY4_VISION_GOLDEN_DIR` and SKIP without it, or without the
//! mmproj (`LLMCUDA_HY4_MMPROJ`, default the in-tree model directory). A
//! skipped test is not a passing test. To regenerate:
//!
//! ```sh
//! cd tools/oracle && make widen_gguf capture_hy4_vision
//! ./widen_gguf <mmproj-Hy4.1-flash-Q8_0.gguf> /dev/shm/mmproj-f32.gguf
//! CUDA_VISIBLE_DEVICES=1 ./capture_hy4_vision <Hy4.1-flash-*-00001-of-*.gguf> \
//!   /dev/shm/mmproj-f32.gguf $LLMCUDA_HY4_VISION_GOLDEN_DIR
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use llmcuda_gguf::GgufFile;
use llmcuda_kernels::compare::compare;
use llmcuda_kernels::hy4_vision::{
    Hy4VisionWeights, block, embed, encode, image_grid, preprocess, project,
};
use llmcuda_kernels::vision::cell_order_index;
use llmcuda_model::Hy4VisionConfig;
use llmcuda_model::hy4_vision::Gelu;

const MMPROJ: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Hy4.1-flash-GGUF/mmproj-Hy4.1-flash-Q8_0.gguf"
);

fn golden_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("LLMCUDA_HY4_VISION_GOLDEN_DIR").map(PathBuf::from);
    match dir {
        Some(dir) if dir.is_dir() => Some(dir),
        _ => {
            println!("SKIPPED: LLMCUDA_HY4_VISION_GOLDEN_DIR is not a directory of captures");
            None
        }
    }
}

fn weights() -> Option<Hy4VisionWeights> {
    let path = std::env::var_os("LLMCUDA_HY4_MMPROJ").map_or(MMPROJ.into(), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no mmproj at {}", path.display());
        return None;
    }
    let file = GgufFile::open(&path).expect("mmproj parses");
    Some(Hy4VisionWeights::from_gguf(&file, &Hy4VisionConfig::hy4_1_flash()).expect("the tower"))
}

/// One capture: the `LLMCGOLD` container.
struct Golden {
    name: String,
    width: u32,
    height: u32,
    rgb: Vec<u8>,
    /// Graph tensors by node name, `ne[0]` fastest.
    tensors: HashMap<String, Vec<f32>>,
}

fn read_golden(path: &Path) -> Golden {
    let bytes = std::fs::read(path).expect("golden file reads");
    assert_eq!(&bytes[..8], b"LLMCGOLD", "{}: bad magic", path.display());
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    let mut at = 16;
    let (mut ints, mut tensors) = (HashMap::new(), HashMap::new());
    for _ in 0..u32_at(12) {
        let len = u32_at(at) as usize;
        let name = String::from_utf8(bytes[at + 4..][..len].to_vec()).unwrap();
        at += 4 + len;
        let (dtype, shape) = (u32_at(at), [u64_at(at + 12), u64_at(at + 20)]);
        let n = u64_at(at + 36) as usize;
        let payload = bytes[at + 44..][..4 * n].as_chunks::<4>().0.iter();
        at += 44 + 4 * n;
        if dtype == 0 {
            tensors.insert(name, payload.map(|b| f32::from_le_bytes(*b)).collect());
        } else {
            let values: Vec<i32> = payload.map(|b| i32::from_le_bytes(*b)).collect();
            ints.insert(name, (shape, values));
        }
    }
    let (shape, rgb) = &ints["image_rgb"];
    Golden {
        name: path.file_stem().unwrap().to_string_lossy().into_owned(),
        width: shape[0] as u32,
        height: shape[1] as u32,
        rgb: rgb.iter().map(|&v| v as u8).collect(),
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

/// llama.cpp's planar graph input as patches in cell order.
fn cut(planar: &[f32], grid_h: u32, grid_w: u32) -> Vec<f32> {
    let (w, h) = (grid_w as usize * 16, grid_h as usize * 16);
    assert_eq!(planar.len(), 3 * w * h);
    let mut out = vec![0.0; planar.len()];
    for (i, &v) in planar.iter().enumerate() {
        let (c, y, x) = (i / (w * h), i / w % h, i % w);
        let patch = cell_order_index((x / 16) as u32, (y / 16) as u32, grid_w);
        out[patch * 768 + c * 256 + y % 16 * 16 + x % 16] = v;
    }
    out
}

/// llama.cpp's rows of patches in the reference's order.
fn cells(rows: &[f32], grid_h: u32, grid_w: u32) -> Vec<f32> {
    let mut out = vec![0.0; rows.len()];
    let patches = (0..grid_h).flat_map(|y| (0..grid_w).map(move |x| (x, y)));
    for ((x, y), row) in patches.zip(rows.as_chunks::<1152>().0) {
        out[cell_order_index(x, y, grid_w) * 1152..][..1152].copy_from_slice(row);
    }
    out
}

/// The largest difference, as a part of the largest value of `theirs`.
fn apart(ours: &[f32], theirs: &[f32]) -> f32 {
    let most = theirs.iter().fold(0.0f32, |most, v| most.max(v.abs()));
    compare(ours, theirs).max_abs_error / most
}

#[test]
fn image_sizes_are_llama_cpp_s() {
    let Some(dir) = golden_dir() else { return };
    let cfg = Hy4VisionConfig::hy4_1_flash();
    let text = std::fs::read_to_string(dir.join("sizes.txt")).expect("sizes.txt reads");
    for line in text.lines() {
        let n: Vec<u32> = line.split(' ').map(|v| v.parse().unwrap()).collect();
        let [w, h, columns, rows] = n[..] else {
            panic!("bad line {line}")
        };
        match image_grid(&cfg, w, h, 4096) {
            Ok((grid_h, grid_w)) => {
                assert_eq!(cfg.token_grid(grid_h, grid_w), (rows, columns), "{line}");
            }
            // llama.cpp serves an image no size fits; it is refused here.
            Err(why) => println!("{line}: refused, {why}"),
        }
    }
}

#[test]
fn patches_are_llama_cpp_s() {
    let Some(dir) = golden_dir() else { return };
    let cfg = Hy4VisionConfig::hy4_1_flash();
    for g in goldens(&dir) {
        let ours = preprocess(&cfg, &g.rgb, g.width, g.height, 4096).expect("served");
        let theirs = cut(&g.tensors["inp_raw"], ours.grid_h, ours.grid_w);
        assert_eq!(ours.patches, theirs, "{}", g.name);
    }
}

#[test]
fn the_tower_is_llama_cpp_s() {
    let (Some(dir), Some(w)) = (golden_dir(), weights()) else {
        return;
    };
    let served = Hy4VisionConfig::hy4_1_flash();
    let cfg = Hy4VisionConfig {
        gelu: Gelu::Tanh,
        ..served
    };
    for g in goldens(&dir) {
        let name = &g.name;
        let (h, wide) = image_grid(&cfg, g.width, g.height, 4096).expect("served");
        let theirs = |node: &str| cells(&g.tensors[node], h, wide);
        let patches = cut(&g.tensors["inp_raw"], h, wide);

        let mut x = theirs("pos_embed");
        let embedded = apart(&embed(&cfg, &w, &patches, h, wide), &x);
        let mut worst = 0.0f32;
        for (layer, weights) in w.blocks.iter().enumerate() {
            block(&cfg, weights, &mut x);
            worst = worst.max(apart(&x, &theirs(&format!("layer_out-{layer}"))));
        }
        let output = &g.tensors["output"];
        let projected = project(&cfg, &w, &theirs("layer_out-26"), wide);
        let projected = apart(&projected, output);
        let whole = compare(&encode(&served, &w, &patches, h, wide), output);
        println!(
            "{name}: embedding {embedded:.1e}, blocks {worst:.1e}, projector {projected:.1e}; \
             whole, as served, {whole}"
        );
        assert!(embedded < 5e-3, "{name}");
        assert!(worst < 2e-5, "{name}");
        assert!(projected < 5e-3, "{name}");
        assert!(whole.cosine_similarity > 0.9999, "{name}");
    }
}
