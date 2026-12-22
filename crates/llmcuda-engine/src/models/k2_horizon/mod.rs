//! `k2-horizon` (K2-Horizon-MoVA-36B-A4B), on `qwen35moe`'s runtime.

use std::path::Path;

use llmcuda_gguf::GgufFile;
use llmcuda_model::{ModelConfig, k2};

use super::ModelSpec;
use super::qwen35moe::resident_bytes;
use crate::DeviceWeights;

pub(super) struct K2Horizon;

impl ModelSpec for K2Horizon {
    fn architecture(&self) -> &'static str {
        k2::ARCHITECTURE
    }

    fn weight_bytes(
        &self,
        _path: &Path,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<u64, String> {
        resident_bytes(file, config, DeviceWeights::k2_required_bytes)
    }
}
