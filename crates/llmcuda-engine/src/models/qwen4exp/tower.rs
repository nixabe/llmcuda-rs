//! The vision tower `qwen4exp`'s serving runtime encodes a request's images
//! with: the Qwen3.6 family's (`qwen3vl_merger`, [`crate::models::qwen35moe::vision`]), whose
//! rows are as wide as this model's hidden state and stand in for a token's
//! embedding one a position. Two frames of a video are encoded as an image
//! is, but for a slice of the patch embedding each.
//!
//! Resident, it holds its weights and buffers on the device for as long as
//! the server runs. On demand, it is built for a request's images and
//! freed after them: the card this model is sized for has no room to spare,
//! and a request with images pays the upload instead.

use std::path::Path;
use std::sync::Arc;

use super::device::{BACKEND, Buffer, Context, Device, Stream};
use llmcuda_backend::Backend;
use llmcuda_gguf::GgufFile;
use llmcuda_model::{ModelConfig, VisionConfig, qwen4};

use super::vision::{VisionForward, load_vision_weights};
use crate::image::SequenceImage;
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

/// Whether the model takes video on this backend.
fn video() -> bool {
    qwen4::features(BACKEND).is_some_and(|features| features.video)
}

fn failed(e: impl std::fmt::Display) -> RuntimeError {
    RuntimeError::Vision(e.to_string())
}

fn build(
    ctx: &Arc<Context>,
    stream: &Arc<Stream>,
    file: &GgufFile,
    config: &VisionConfig,
    patches: usize,
) -> Result<VisionForward, RuntimeError> {
    let weights = load_vision_weights(file, config, video()).map_err(failed)?;
    VisionForward::new(ctx, Arc::clone(stream), config, &weights, patches).map_err(failed)
}

impl Tower {
    /// Read the projector at `path` for `model`, for images of up to
    /// `max_patches` patches. Its configuration is checked here either way.
    pub(super) fn load(
        ctx: &Arc<Context>,
        stream: &Arc<Stream>,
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

    /// The rows of `image` in host memory, `[tokens][projection]`, from a
    /// tower that is resident.
    pub(super) fn encode_ahead(
        &mut self,
        image: &SequenceImage,
    ) -> Result<Option<Arc<[f32]>>, RuntimeError> {
        let Self::Resident(tower) = self else {
            return Ok(None);
        };
        check(image, tower.config().spatial_merge)?;
        let rows = tower.encode_to_host(&image.image).map_err(failed)?;
        Ok(Some(rows.into()))
    }

    /// The rows of those of `images` that a prefill from `read` reads, end to
    /// end in order in one device buffer, `[tokens][projection]`, encoded
    /// where they were not before. `None` if it reads none.
    pub(super) fn encode(
        &mut self,
        ctx: &Arc<Context>,
        stream: &Arc<Stream>,
        images: &[SequenceImage],
        read: usize,
    ) -> Result<Option<Buffer<f32>>, RuntimeError> {
        let needed = || images.iter().filter(|i| i.is_read_from(read));
        let total: usize = needed().map(|i| i.placement.tokens()).sum();
        if total == 0 {
            return Ok(None);
        }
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
        let mut rows = Device::alloc_zeros::<f32>(stream, total * hidden)?;
        let mut row = 0usize;
        for image in needed() {
            check(image, merge)?;
            let tokens = image.placement.tokens();
            match &image.rows {
                Some(known) => Device::copy_from_host(stream, known, &mut rows, row * hidden)?,
                None => {
                    let out = tower.encode(&image.image).map_err(failed)?;
                    Device::copy(stream, out, 0, &mut rows, row * hidden, tokens * hidden)?;
                }
            }
            row += tokens;
        }
        // The rows are whole before an on-demand tower's buffers go.
        Device::synchronize(stream)?;
        Ok(Some(rows))
    }
}

/// That `image` has the place its patches make, `merge` to a token's edge.
fn check(image: &SequenceImage, merge: u32) -> Result<(), RuntimeError> {
    let (mh, mw) = (image.image.grid_h / merge, image.image.grid_w / merge);
    if (image.placement.grid_h, image.placement.grid_w) != (mh, mw) {
        return Err(RuntimeError::ImagePlacement(format!(
            "placement grid {}x{} does not match the preprocessed {mh}x{mw}",
            image.placement.grid_h, image.placement.grid_w
        )));
    }
    Ok(())
}
