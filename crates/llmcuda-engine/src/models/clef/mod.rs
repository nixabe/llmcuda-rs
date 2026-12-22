//! `clef` (Clef-Flash): a decision head on a `qwen35` trunk, on
//! `qwen35moe`'s runtime.

use std::path::Path;

use llmcuda_gguf::GgufFile;
use llmcuda_model::{ModelConfig, clef};

use super::ModelSpec;
use super::images::ImageInput;
use super::qwen35moe::{self, resident_bytes};
use crate::DeviceWeights;

pub(super) struct Clef;

impl ModelSpec for Clef {
    fn architecture(&self) -> &'static str {
        clef::ARCHITECTURE
    }

    fn image_input(
        &self,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<Box<dyn ImageInput>, String> {
        qwen35moe::images::image_input(file, config)
    }

    fn weight_bytes(
        &self,
        _path: &Path,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<u64, String> {
        Ok(resident_bytes(file, config, DeviceWeights::required_bytes)? + head_bytes(file))
    }
}

/// The decision head's weights as they sit on the device: every
/// `decision.*`, `dec.blk.*` and `token_types` tensor, dequantized to f32 at
/// load. Its workspace scales with `--decision-max-tokens` and is reported
/// when the head is bound.
fn head_bytes(file: &GgufFile) -> u64 {
    file.tensors()
        .iter()
        .filter(|t| {
            t.name.starts_with("decision.")
                || t.name.starts_with("dec.blk.")
                || t.name.starts_with("token_types")
        })
        .map(|t| t.n_elements * 4)
        .sum()
}
