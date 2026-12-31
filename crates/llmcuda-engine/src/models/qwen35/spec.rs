//! What the server asks of it before it is loaded.

use std::path::Path;

use llmcuda_gguf::GgufFile;
use llmcuda_model::{DeviceBackend, ModelConfig};

use crate::DeviceWeights;
use crate::models::ModelSpec;
use crate::models::images::ImageInput;
use crate::models::qwen35moe::input;
use crate::models::qwen35moe::spec::resident_bytes;

pub(crate) struct Qwen35;

impl ModelSpec for Qwen35 {
    fn architecture(&self) -> &'static str {
        "qwen35"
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
        resident_bytes(file, config, DeviceWeights::required_bytes)
    }
}
