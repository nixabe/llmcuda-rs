//! `qwen35` (Qwen3.8-27B): the dense sibling, on `qwen35moe`'s runtime.

use std::path::Path;

use llmcuda_gguf::GgufFile;
use llmcuda_model::ModelConfig;

use super::ModelSpec;
use super::qwen35moe::resident_bytes;
use crate::DeviceWeights;

pub(super) struct Qwen35;

impl ModelSpec for Qwen35 {
    fn architecture(&self) -> &'static str {
        "qwen35"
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
