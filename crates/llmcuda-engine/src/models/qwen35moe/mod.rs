//! `qwen35moe` (Qwen3.6-35B-A3B), and what its siblings on the same runtime
//! share.

pub(super) mod images;
#[cfg(feature = "qwen")]
pub mod runtime;
#[cfg(feature = "qwen")]
pub mod state;

#[cfg(feature = "qwen")]
use std::path::Path;

#[cfg(feature = "qwen")]
use llmcuda_gguf::GgufFile;
#[cfg(feature = "qwen")]
use llmcuda_model::{Directory, ModelConfig, WeightSchema};

#[cfg(feature = "qwen")]
use super::ModelSpec;
#[cfg(feature = "qwen")]
use super::images::ImageInput;
#[cfg(feature = "qwen")]
use crate::DeviceWeights;

#[cfg(feature = "qwen")]
pub(super) struct Qwen35Moe;

#[cfg(feature = "qwen")]
impl ModelSpec for Qwen35Moe {
    fn architecture(&self) -> &'static str {
        "qwen35moe"
    }

    fn image_input(
        &self,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<Box<dyn ImageInput>, String> {
        images::image_input(file, config)
    }

    fn weight_bytes(
        &self,
        _path: &Path,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<u64, String> {
        resident_bytes(file, config, DeviceWeights::required_bytes)
    }
}

#[cfg(feature = "qwen")]
/// Weights on the device by `size`, from the file's own tensor directory: a
/// constant an architecture would over-reserve a small file and
/// under-reserve a larger one.
pub(super) fn resident_bytes(
    file: &GgufFile,
    config: &ModelConfig,
    size: impl Fn(&Directory<'_>) -> u64,
) -> Result<u64, String> {
    let schema = WeightSchema::new(config);
    let directory = schema.resolve(file).map_err(|e| format!("{e:?}"))?;
    Ok(size(&directory))
}
