//! `qwen35moe` (Qwen3.6-35B-A3B), and what its siblings on the same runtime
//! share.

use std::path::Path;

use llmcuda_gguf::GgufFile;
use llmcuda_model::{Directory, ModelConfig, WeightSchema};

use super::ModelSpec;
use crate::DeviceWeights;

pub(super) struct Qwen35Moe;

impl ModelSpec for Qwen35Moe {
    fn architecture(&self) -> &'static str {
        "qwen35moe"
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
