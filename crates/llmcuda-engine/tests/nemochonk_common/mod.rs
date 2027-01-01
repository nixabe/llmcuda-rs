//! Shared by the `nemochonk` tests: locating the model and its captures,
//! and reading the file as the CPU reference's weight source.
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::nemochonk::forward::Weights;
use llmcuda_kernels::quant;

#[path = "../golden.rs"]
pub mod golden;

use golden::Golden;

const DEFAULT_MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/NemoChonk-Nano-95B-A7B-Preview-GGUF/\
     NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf"
);
const DEFAULT_PROJECTOR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/NemoChonk-Nano-95B-A7B-Preview-GGUF/\
     mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
);
const DEFAULT_MTP: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/NemoChonk-Nano-95B-A7B-Preview-GGUF/\
     mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
);
const GOLDENS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.golden/");

/// `LLMCUDA_NEMOCHONK_MODEL`, by default the in-tree file, or `None` with a
/// `SKIPPED` line.
pub fn model() -> Option<GgufFile> {
    model_at().map(|(_, file)| file)
}

/// The same, and where it is.
pub fn model_at() -> Option<(PathBuf, GgufFile)> {
    let path = std::env::var_os("LLMCUDA_NEMOCHONK_MODEL")
        .map_or_else(|| PathBuf::from(DEFAULT_MODEL), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no nemochonk model at {}", path.display());
        return None;
    }
    let file = GgufFile::open(&path).expect("the model parses");
    Some((path, file))
}

/// The cards, for one test of several that have the model on them: two do not
/// fit, and while one's cards wait for each other nobody else may use either
/// (`llmcuda_cuda::comm`, "What else can hold a rank").
pub fn alone() -> MutexGuard<'static, ()> {
    static CARDS: Mutex<()> = Mutex::new(());
    CARDS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The cards to run the model in `file` on: `LLMCUDA_NEMOCHONK_CARDS`, or as
/// few of those there are as hold its weights with 10 GiB each to spare. Where
/// there are not enough, `None` with a `SKIPPED` line.
pub fn cards(file: &GgufFile) -> Option<Vec<usize>> {
    if !Cuda::available() {
        println!("SKIPPED: no CUDA driver on this host");
        return None;
    }
    let there = Cuda::device_count().expect("the driver counts its devices");
    let asked = std::env::var("LLMCUDA_NEMOCHONK_CARDS");
    let cards = match asked.as_deref().map(str::parse::<usize>) {
        Ok(cards) => cards.expect("a number of cards"),
        Err(_) if there == 0 => 1,
        Err(_) => {
            let card = Cuda::open(0).expect("device 0 opens");
            let room = Cuda::memory_info(&card).expect("its memory").total - (10 << 30);
            let weights = file.tensors().iter().map(|t| t.n_bytes);
            weights.sum::<u64>().div_ceil(room) as usize
        }
    };
    if cards > there {
        println!("SKIPPED: the model takes {cards} cards, and {there} are visible");
        return None;
    }
    Some((0..cards).collect())
}

/// Whether two cards are to have half of every layer each:
/// `LLMCUDA_NEMOCHONK_SPLIT=tensor`.
pub fn halves() -> bool {
    std::env::var("LLMCUDA_NEMOCHONK_SPLIT").is_ok_and(|split| split == "tensor")
}

/// The MTP block, `LLMCUDA_NEMOCHONK_MTP` or the in-tree one, or `None` with
/// a `SKIPPED` line.
pub fn mtp() -> Option<PathBuf> {
    let path = std::env::var_os("LLMCUDA_NEMOCHONK_MTP")
        .map_or_else(|| PathBuf::from(DEFAULT_MTP), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no MTP block at {}", path.display());
        return None;
    }
    Some(path)
}

/// The image projector, `LLMCUDA_NEMOCHONK_MMPROJ` or the in-tree one, or
/// `None` with a `SKIPPED` line.
pub fn projector() -> Option<PathBuf> {
    let path = std::env::var_os("LLMCUDA_NEMOCHONK_MMPROJ")
        .map_or_else(|| PathBuf::from(DEFAULT_PROJECTOR), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no mmproj at {}", path.display());
        return None;
    }
    Some(path)
}

/// The capture `variable` names, by default `file` in `.golden`, or `None`
/// with a `SKIPPED` line.
pub fn capture(variable: &str, file: &str) -> Option<Golden> {
    let path =
        std::env::var_os(variable).map_or_else(|| PathBuf::from(GOLDENS).join(file), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no nemochonk capture at {}", path.display());
        return None;
    }
    Some(Golden::load(path).expect("the capture loads"))
}

/// The capture of a short prompt, which every attention layer reads whole.
pub fn short() -> Option<Golden> {
    capture("LLMCUDA_NEMOCHONK_GOLDEN", "nemochonk-iq3s-golden.bin")
}

/// The capture of a prompt past the 2,048 positions the indexer keeps.
pub fn long() -> Option<Golden> {
    capture(
        "LLMCUDA_NEMOCHONK_LONG_GOLDEN",
        "nemochonk-iq3s-long-golden.bin",
    )
}

/// The streams after a layer as llama.cpp holds them, `[positions][n]
/// [streams]`, in the reference's order, `[positions][streams][n]`.
pub fn planar(interleaved: &[f32], n: usize, streams: usize) -> Vec<f32> {
    interleaved
        .chunks(n * streams)
        .flat_map(|row| (0..streams).flat_map(|s| row.iter().skip(s).step_by(streams).copied()))
        .collect()
}

type Parts = HashMap<(String, usize), Arc<Vec<f32>>>;

/// The file as fp32 tensors, widened on demand and memoized.
pub struct FileWeights<'a> {
    file: &'a GgufFile,
    whole: Mutex<HashMap<String, Arc<Vec<f32>>>>,
    parts: Mutex<Parts>,
}

impl<'a> FileWeights<'a> {
    pub fn new(file: &'a GgufFile) -> Self {
        Self {
            file,
            whole: Mutex::default(),
            parts: Mutex::default(),
        }
    }
}

impl Weights for FileWeights<'_> {
    fn tensor(&self, name: &str) -> Option<Arc<Vec<f32>>> {
        let mut whole = self.whole.lock().unwrap();
        if let Some(hit) = whole.get(name) {
            return Some(hit.clone());
        }
        let info = self.file.tensor(name)?;
        let bytes = self.file.tensor_bytes(name)?;
        let values =
            Arc::new(quant::dequantize_tensor(info.ggml_type, bytes).expect("whole blocks"));
        // The reference asks for a layer's matrices at a time.
        if whole.len() >= 32 {
            whole.clear();
        }
        whole.insert(name.to_owned(), values.clone());
        Some(values)
    }

    fn part(&self, name: &str, index: usize, len: usize) -> Arc<Vec<f32>> {
        let key = (name.to_owned(), index);
        let mut parts = self.parts.lock().unwrap();
        if let Some(hit) = parts.get(&key) {
            return hit.clone();
        }
        let info = self
            .file
            .tensor(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        let ty = info.ggml_type;
        let block = ty.block_size() as usize;
        assert_eq!(len % block, 0, "{name}: a part must be whole blocks");
        let per = len / block * ty.type_size() as usize;
        let bytes = self.file.tensor_bytes(name).expect("tensor data");
        let values = Arc::new(
            quant::dequantize_tensor(ty, &bytes[index * per..][..per]).expect("whole blocks"),
        );
        // An expert matrix is 12 MB as fp32; keep a bounded number.
        if parts.len() >= 256 {
            parts.clear();
        }
        parts.insert(key, values.clone());
        values
    }
}
