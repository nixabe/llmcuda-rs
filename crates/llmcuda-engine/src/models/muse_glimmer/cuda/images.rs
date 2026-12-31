//! The serving runtime's images and video on the CUDA forward: the
//! perception encoder ([`MuseVisionForward`]) and the rows it made for a
//! request, held in binary16 on the device until the prefill has read them.
//! The HIP forward's module of this name has the same API.

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use half::f16;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::muse_vision::{MuseVisionWeights, PreprocessedMuseImage};
use llmcuda_model::{ModelConfig, MuseVisionConfig};
use smallvec::SmallVec;

use super::vision::MuseVisionForward;
use super::{EmbedRows, MuseError, MuseModel, MusePass, MuseState, Tap};
use crate::image::SequenceImage;
use crate::serving::runtime::RuntimeError;

fn failed(e: impl core::fmt::Display) -> RuntimeError {
    RuntimeError::Vision(e.to_string())
}

/// The perception encoder, and where a piece's image rows are widened for
/// the pass.
pub(crate) struct MuseImages {
    encoder: MuseVisionForward,
    /// Whether its weights are on the card only while a request's images are
    /// encoded.
    on_demand: bool,
    scratch: CudaSlice<f32>,
}

/// A request's encoded images: spans of the prompt still to prefill, and
/// the rows they read.
pub(crate) struct EncodedImages {
    /// `(start, tokens, first row)` in `rows`, ascending.
    spans: SmallVec<[(usize, usize, usize); 2]>,
    /// `[..][hidden]` binary16.
    rows: CudaSlice<f16>,
}

impl EncodedImages {
    /// Forget the images wholly before position `end`. Whether any is left.
    pub(crate) fn keep_from(&mut self, end: usize) -> bool {
        self.spans
            .retain(|&mut (start, tokens, _)| start + tokens > end);
        !self.spans.is_empty()
    }
}

impl MuseImages {
    /// Load the encoder in `path` for images of up to `max_patches` patches
    /// and prefill pieces of up to `width` rows; and what it is, for the
    /// log.
    pub(crate) fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        path: &Path,
        config: &ModelConfig,
        max_patches: usize,
        width: usize,
    ) -> Result<(Self, String), RuntimeError> {
        let on_demand = config
            .get::<llmcuda_model::MuseConfig>()
            .copied()
            .is_some_and(|m| m.vision_on_demand);
        let projector = GgufFile::open(path).map_err(failed)?;
        let cfg = MuseVisionConfig::from_gguf(&projector, config).map_err(failed)?;
        let weights = MuseVisionWeights::from_gguf(&projector, &cfg).map_err(failed)?;
        // An image's patches under the server's ceiling, or a frame pair's,
        // whichever is more.
        let pair = (cfg.video_pair_tokens * cfg.merge_factor() * 4) as usize;
        let patches = max_patches
            .max(pair)
            .next_multiple_of(cfg.merge_factor() as usize);
        let build = if on_demand {
            MuseVisionForward::on_demand
        } else {
            MuseVisionForward::new
        };
        let encoder = build(ctx, stream.clone(), &cfg, &weights, patches, true).map_err(failed)?;
        let scratch = Cuda::alloc_zeros::<f32>(stream, width * config.hidden_size as usize)?;
        let what = format!(
            "perception encoder: up to {patches} patches a frame, images and video{}",
            if on_demand {
                "; its weights only while it encodes"
            } else {
                ""
            },
        );
        let images = Self {
            encoder,
            on_demand,
            scratch,
        };
        Ok((images, what))
    }

    /// The rows of `image` in host memory, `[tokens][hidden]`, from an
    /// encoder that is resident. The binary16 they were made in is widened,
    /// which loses nothing.
    pub(crate) fn encode_ahead(
        &mut self,
        _stream: &Arc<CudaStream>,
        image: &SequenceImage,
    ) -> Result<Option<Arc<[f32]>>, RuntimeError> {
        if self.on_demand {
            return Ok(None);
        }
        let pre = self.patches_of(image)?;
        let rows = self.encoder.encode_to_host(&pre).map_err(failed)?;
        Ok(Some(rows.into()))
    }

    /// `image`'s patches as the encoder takes them, which must be of as many
    /// tokens as its placement.
    fn patches_of(&self, image: &SequenceImage) -> Result<PreprocessedMuseImage, RuntimeError> {
        let pre = PreprocessedMuseImage {
            patches: image.image.patches.clone(),
            grid_w: image.image.grid_w,
            grid_h: image.image.grid_h,
            video: image.video,
        };
        let (tokens, made) = (image.placement.tokens(), pre.tokens(self.encoder.config()));
        if made != tokens {
            return Err(RuntimeError::ImagePlacement(format!(
                "a placement of {tokens} tokens for an input of {made}"
            )));
        }
        Ok(pre)
    }

    /// The rows of the images a prefill from `prefilled` reads, in prompt
    /// order, encoded where they were not before. `None` if it reads none.
    pub(crate) fn encode(
        &mut self,
        stream: &Arc<CudaStream>,
        images: &[SequenceImage],
        prefilled: usize,
    ) -> Result<Option<EncodedImages>, RuntimeError> {
        let needed: SmallVec<[&SequenceImage; 2]> = images
            .iter()
            .filter(|image| image.is_read_from(prefilled))
            .collect();
        if needed.is_empty() {
            return Ok(None);
        }
        let hidden = self.encoder.config().projection_dim as usize;
        let total: usize = needed.iter().map(|i| i.placement.tokens()).sum();
        let mut rows = Cuda::alloc_zeros::<f16>(stream, total * hidden)?;
        let mut spans = SmallVec::new();
        let mut row = 0usize;
        for image in needed {
            let tokens = image.placement.tokens();
            if let Some(known) = &image.rows {
                // They were binary16 before they were kept: the same again.
                let half: Vec<f16> = known.iter().map(|&v| f16::from_f32(v)).collect();
                Cuda::copy_from_host(stream, &half, &mut rows, row * hidden)?;
            } else {
                let pre = self.patches_of(image)?;
                let out = self.encoder.encode_half(&pre).map_err(failed)?;
                Cuda::copy(stream, out, 0, &mut rows, row * hidden, tokens * hidden)?;
            }
            spans.push((image.placement.start, tokens, row));
            row += tokens;
        }
        Cuda::synchronize(stream)?;
        self.encoder.release();
        Ok(Some(EncodedImages { spans, rows }))
    }

    /// The prefill piece `tokens`, whose first row is prompt position
    /// `from`, with `images`' rows in place of their positions' embeddings.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill(
        &mut self,
        pass: &mut MusePass,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        state: &mut MuseState,
        tokens: &[u32],
        images: &EncodedImages,
        from: usize,
        logits: bool,
        tap: Option<Tap<'_>>,
    ) -> Result<(), RuntimeError> {
        let hidden = model.config().hidden_size as usize;
        let end = from + tokens.len();
        // The rows of the images this piece overlaps, widened into the
        // scratch at their rows of the piece.
        let mut spans: SmallVec<[(usize, usize); 2]> = SmallVec::new();
        for &(start, count, row) in &images.spans {
            let (lo, hi) = (start.max(from), (start + count).min(end));
            if lo >= hi {
                continue;
            }
            let at = lo - from;
            self.encoder
                .widen(
                    &images.rows,
                    (row + lo - start) * hidden,
                    &mut self.scratch,
                    at * hidden,
                    (hi - lo) * hidden,
                )
                .map_err(failed)?;
            spans.push((at, hi - lo));
        }
        let given: SmallVec<[EmbedRows<'_>; 2]> = spans
            .into_iter()
            .map(|(at, count)| EmbedRows {
                row: at,
                count,
                src: &self.scratch,
                src_row: at,
            })
            .collect();
        pass.prefill_with_rows(stream, model, state, tokens, &given, logits, tap)
            .map_err(|e: MuseError| e.into())
    }
}
