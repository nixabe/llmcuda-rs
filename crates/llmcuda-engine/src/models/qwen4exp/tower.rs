//! The vision tower `qwen4exp`'s serving runtime encodes a request's images
//! with: the Qwen3.6 family's (`qwen3vl_merger`, [`crate::models::qwen35moe::vision`]), whose
//! rows are as wide as this model's hidden state and stand in for a token's
//! embedding one a position.
//!
//! Resident, it holds its weights and buffers on the device for as long as
//! the server runs. On demand, it is built for a request's images and
//! freed after them: the card this model is sized for has no room to spare,
//! and a request with images pays the upload instead.

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::GgufFile;
use llmcuda_model::{ModelConfig, VisionConfig};

use crate::image::SequenceImage;
use crate::models::qwen35moe::vision::{VisionForward, load_vision_weights};
use crate::serving::runtime::RuntimeError;

// One a runtime: nothing is saved by boxing the larger.
#[allow(clippy::large_enum_variant)]
pub(super) enum Tower {
    Resident(Box<VisionForward>),
    OnDemand {
        file: GgufFile,
        config: VisionConfig,
        patches: usize,
    },
}

fn failed(e: impl std::fmt::Display) -> RuntimeError {
    RuntimeError::Vision(e.to_string())
}

fn build(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    file: &GgufFile,
    config: &VisionConfig,
    patches: usize,
) -> Result<VisionForward, RuntimeError> {
    let weights = load_vision_weights(file, config).map_err(failed)?;
    VisionForward::new(ctx, Arc::clone(stream), config, &weights, patches).map_err(failed)
}

impl Tower {
    /// Read the projector at `path` for `model`, for images of up to
    /// `max_patches` patches. Its configuration is checked here either way.
    pub(super) fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        path: &Path,
        model: &ModelConfig,
        max_patches: usize,
        on_demand: bool,
    ) -> Result<Self, RuntimeError> {
        let file = GgufFile::open(path).map_err(failed)?;
        let config = VisionConfig::from_gguf(&file, model).map_err(failed)?;
        let merge = config.merge_factor() as usize;
        let patches = max_patches.next_multiple_of(merge).max(merge);
        if on_demand {
            Ok(Self::OnDemand {
                file,
                config,
                patches,
            })
        } else {
            Ok(Self::Resident(Box::new(build(
                ctx, stream, &file, &config, patches,
            )?)))
        }
    }

    /// Encode `images` into one device buffer, their rows end to end in
    /// order, `[tokens][projection]`.
    pub(super) fn encode(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        images: &[SequenceImage],
    ) -> Result<CudaSlice<f32>, RuntimeError> {
        let mut built;
        let tower = match self {
            Self::Resident(tower) => &mut **tower,
            Self::OnDemand {
                file,
                config,
                patches,
            } => {
                built = build(ctx, stream, file, config, *patches)?;
                &mut built
            }
        };
        let merge = tower.config().spatial_merge;
        let hidden = tower.config().projection_dim as usize;
        let total: usize = images.iter().map(|i| i.placement.tokens()).sum();
        let mut rows = Cuda::alloc_zeros::<f32>(stream, total * hidden)?;
        let mut row = 0usize;
        for image in images {
            let (mh, mw) = (image.image.grid_h / merge, image.image.grid_w / merge);
            if (image.placement.grid_h, image.placement.grid_w) != (mh, mw) {
                return Err(RuntimeError::ImagePlacement(format!(
                    "placement grid {}x{} does not match the preprocessed {mh}x{mw}",
                    image.placement.grid_h, image.placement.grid_w
                )));
            }
            let out = tower.encode(&image.image).map_err(failed)?;
            let tokens = image.placement.tokens();
            Cuda::copy(stream, out, 0, &mut rows, row * hidden, tokens * hidden)?;
            row += tokens;
        }
        // The rows are whole before an on-demand tower's buffers go.
        Cuda::synchronize(stream)?;
        Ok(rows)
    }
}
