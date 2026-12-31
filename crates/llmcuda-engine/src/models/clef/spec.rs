//! What the server asks of it before it is loaded.

use std::path::Path;

use llmcuda_gguf::GgufFile;
use llmcuda_model::{DeviceBackend, ModelConfig, clef};

use crate::DeviceWeights;
use crate::models::ModelSpec;
use crate::models::images::ImageInput;
use crate::models::qwen35moe::input;
use crate::models::qwen35moe::spec::resident_bytes;

pub(crate) struct Clef;

impl ModelSpec for Clef {
    fn architecture(&self) -> &'static str {
        clef::ARCHITECTURE
    }

    fn image_input(
        &self,
        _backend: DeviceBackend,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<Box<dyn ImageInput>, String> {
        input::image_input(file, config, false)
    }

    fn weight_bytes(
        &self,
        _backend: DeviceBackend,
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
