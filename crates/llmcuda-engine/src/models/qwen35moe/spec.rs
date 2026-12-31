//! What the server asks of it before it is loaded.

use std::path::Path;

use llmcuda_gguf::GgufFile;
use llmcuda_model::{DeviceBackend, Directory, ModelConfig, WeightSchema};

use crate::DeviceWeights;
use crate::models::ModelSpec;
use crate::models::images::ImageInput;

pub(crate) struct Qwen35Moe;

impl ModelSpec for Qwen35Moe {
    fn architecture(&self) -> &'static str {
        "qwen35moe"
    }

    fn image_input(
        &self,
        _backend: DeviceBackend,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<Box<dyn ImageInput>, String> {
        super::input::image_input(file, config, false)
    }

    fn weight_bytes(
        &self,
        _backend: DeviceBackend,
        _path: &Path,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<u64, String> {
        resident_bytes(file, config, DeviceWeights::required_bytes)
    }
}

/// Weights on the device by `size`, from the file's own tensor directory: a
/// constant an architecture would over-reserve a small file and
/// under-reserve a larger one.
pub(crate) fn resident_bytes(
    file: &GgufFile,
    config: &ModelConfig,
    size: impl Fn(&Directory<'_>) -> u64,
) -> Result<u64, String> {
    let schema = WeightSchema::new(config);
    let directory = schema.resolve(file).map_err(|e| format!("{e:?}"))?;
    Ok(size(&directory))
}
