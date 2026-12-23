//! What the server asks of it before it is loaded.

use std::path::Path;

use llmcuda_gguf::GgufFile;
use llmcuda_model::{DeviceBackend, ModelConfig, k2};

use crate::DeviceWeights;
use crate::models::ModelSpec;
use crate::models::images::ImageInput;
use crate::models::qwen35moe::spec::resident_bytes;

pub(crate) struct K2Horizon;

impl ModelSpec for K2Horizon {
    fn architecture(&self) -> &'static str {
        k2::ARCHITECTURE
    }

    fn image_input(
        &self,
        _backend: DeviceBackend,
        _file: &GgufFile,
        _config: &ModelConfig,
    ) -> Result<Box<dyn ImageInput>, String> {
        Err("k2-horizon reads no images".to_owned())
    }

    fn weight_bytes(
        &self,
        _backend: DeviceBackend,
        _path: &Path,
        file: &GgufFile,
        config: &ModelConfig,
    ) -> Result<u64, String> {
        resident_bytes(file, config, DeviceWeights::k2_required_bytes)
    }
}
