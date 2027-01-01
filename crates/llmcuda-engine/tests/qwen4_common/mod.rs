//! Shared by the `qwen4exp` tests: locating the model and its capture, and
//! reading the file as the CPU reference's weight source.
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use llmcuda_gguf::GgufFile;
use llmcuda_kernels::quant;
use llmcuda_kernels::qwen4::{Hparams, Weights};

#[path = "../golden.rs"]
pub mod golden;

use golden::Golden;

const DEFAULT_GOLDEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../.golden/qwen4-q4km-golden.bin"
);

/// The model named by `LLMCUDA_QWEN4_MODEL` (the first shard), or `None`
/// with a `SKIPPED` line.
pub fn model() -> Option<GgufFile> {
    let Some(path) = std::env::var_os("LLMCUDA_QWEN4_MODEL").map(PathBuf::from) else {
        println!("SKIPPED: set LLMCUDA_QWEN4_MODEL to the first shard of a qwen4exp GGUF");
        return None;
    };
    Some(GgufFile::open(&path).expect("the model parses"))
}

/// Whether `file` has an MTP block to load, as a server asks; `false` with a
/// `SKIPPED` line. One that is there and does not load is a failure.
pub fn has_mtp(file: &GgufFile) -> bool {
    let config = llmcuda_model::ModelConfig::from_gguf(file).expect("a supported architecture");
    let there = config.mtp_available(file);
    if !there {
        println!("SKIPPED: the file has no MTP block");
    }
    there
}

/// The model and the capture taken from it, or `None` with a `SKIPPED` line.
pub fn model_and_golden() -> Option<(GgufFile, Golden)> {
    let file = model()?;
    let path = std::env::var_os("LLMCUDA_QWEN4_GOLDEN")
        .map_or_else(|| PathBuf::from(DEFAULT_GOLDEN), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no qwen4exp capture at {}", path.display());
        return None;
    }
    Some((file, Golden::load(path).expect("the capture loads")))
}

/// The reference's hyperparameters, from the file's own metadata.
pub fn hparams(file: &GgufFile) -> Hparams {
    let config = llmcuda_model::ModelConfig::from_gguf(file).expect("a supported architecture");
    let eps = file
        .get_f32(&config.hparam_key("attention.layer_norm_rms_epsilon"))
        .expect("the RMS epsilon");
    let rope_base = file
        .get_f32(&config.hparam_key("rope.freq_base"))
        .expect("the rotary base");
    let sections = file
        .get_uint_array(&config.hparam_key("rope.dimension_sections"))
        .expect("the rotary sections");
    Hparams {
        config,
        eps,
        rope_base,
        rope_sections: [sections[0] as u32, sections[1] as u32, sections[2] as u32],
    }
}

type Parts = HashMap<(String, usize), Arc<Vec<f32>>>;

/// The file as fp32 tensors, widened on demand and memoized.
pub struct FileWeights<'a> {
    file: &'a GgufFile,
    whole: Mutex<HashMap<String, Arc<Vec<f32>>>>,
    parts: Mutex<Parts>,
}

impl<'a> FileWeights<'a> {
    /// Read from `file`.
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
        let values = Arc::new(
            quant::dequantize_tensor(info.ggml_type, self.file.tensor_bytes(name)?)
                .expect("whole blocks"),
        );
        // A layer's projections are ~100 MB as fp32; the reference asks for
        // them a layer at a time.
        if whole.len() >= 24 {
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
        let bytes_per = len / block * ty.type_size() as usize;
        let bytes = self.file.tensor_bytes(name).expect("tensor data");
        let values = Arc::new(
            quant::dequantize_tensor(ty, &bytes[index * bytes_per..(index + 1) * bytes_per])
                .expect("whole blocks"),
        );
        // An expert matrix is 4 MB as fp32; keep a bounded number.
        if parts.len() >= 512 {
            parts.clear();
        }
        parts.insert(key, values.clone());
        values
    }
}
