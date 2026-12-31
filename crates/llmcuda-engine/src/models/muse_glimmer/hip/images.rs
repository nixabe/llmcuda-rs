//! The serving runtime's images on the HIP forward: the vision tower
//! ([`MuseVision`]) and the rows it made for a request, held on the host
//! until the prefill has read them. The CUDA forward's module of this name
//! has the same API; this tower takes no video.

use std::path::Path;
use std::sync::Arc;

use llmcuda_gguf::GgufFile;
use llmcuda_hip::{HipDevice, HipStream};
use llmcuda_model::ModelConfig;

use super::vision::MuseVision;
use super::{MuseError, MuseModel, MusePass, MuseState, Tap};
use crate::image::SequenceImage;
use crate::serving::runtime::RuntimeError;

/// The vision tower.
pub(crate) struct MuseImages {
    tower: MuseVision,
}

/// A request's encoded images still to prefill: each one's first prompt
/// position and its rows, `[tokens][hidden]`.
pub(crate) struct EncodedImages {
    images: Vec<(usize, Arc<[f32]>)>,
    hidden: usize,
}

impl EncodedImages {
    /// Forget the images wholly before position `end`. Whether any is left.
    pub(crate) fn keep_from(&mut self, end: usize) -> bool {
        let hidden = self.hidden;
        self.images
            .retain(|(start, rows)| start + rows.len() / hidden > end);
        !self.images.is_empty()
    }
}

impl MuseImages {
    /// Load the tower in `path` for images of up to `max_patches` patches;
    /// and what it is, for the log. `_width` is the CUDA forward's.
    pub(crate) fn load(
        ctx: &Arc<HipDevice>,
        stream: &Arc<HipStream>,
        path: &Path,
        config: &ModelConfig,
        max_patches: usize,
        _width: usize,
    ) -> Result<(Self, String), RuntimeError> {
        let file = GgufFile::open(path)?;
        let tower = MuseVision::load(ctx, stream, &file, max_patches)?;
        if tower.config().out != config.hidden_size as usize {
            return Err(RuntimeError::Vision(
                "a projector whose rows are not the model's width".into(),
            ));
        }
        let what = format!(
            "vision tower: {} layers, images up to {} patches ({} rows), weights {:.0} MiB",
            tower.config().layers,
            tower.max_patches(),
            tower.max_patches() / 4,
            tower.weight_bytes() as f64 / (1u64 << 20) as f64,
        );
        Ok((Self { tower }, what))
    }

    /// The rows of `image`, `[tokens][hidden]`.
    pub(crate) fn encode_ahead(
        &mut self,
        stream: &Arc<HipStream>,
        image: &SequenceImage,
    ) -> Result<Option<Arc<[f32]>>, RuntimeError> {
        if image.video {
            return Err(RuntimeError::Vision(
                "video on the HIP forward, whose tower takes images only".into(),
            ));
        }
        let (tokens, hidden) = (image.placement.tokens(), self.tower.config().out);
        let mut rows = Vec::new();
        self.tower.encode(stream, &image.image, &mut rows)?;
        if rows.len() != tokens * hidden {
            return Err(RuntimeError::ImagePlacement(format!(
                "a placement of {tokens} tokens for an image of {} rows",
                rows.len() / hidden
            )));
        }
        Ok(Some(rows.into()))
    }

    /// The rows of the images a prefill from `prefilled` reads, encoded where
    /// they were not before. `None` if it reads none.
    pub(crate) fn encode(
        &mut self,
        stream: &Arc<HipStream>,
        images: &[SequenceImage],
        prefilled: usize,
    ) -> Result<Option<EncodedImages>, RuntimeError> {
        let hidden = self.tower.config().out;
        let mut encoded = Vec::new();
        for image in images.iter().filter(|i| i.is_read_from(prefilled)) {
            let rows = match &image.rows {
                Some(known) => Some(Arc::clone(known)),
                None => self.encode_ahead(stream, image)?,
            };
            encoded.extend(rows.map(|rows| (image.placement.start, rows)));
        }
        Ok((!encoded.is_empty()).then_some(EncodedImages {
            images: encoded,
            hidden,
        }))
    }

    /// The prefill piece `tokens`, whose first row is prompt position
    /// `from`, with `images`' rows in place of their positions' embeddings.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill(
        &mut self,
        pass: &mut MusePass,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        state: &mut MuseState,
        tokens: &[u32],
        images: &EncodedImages,
        from: usize,
        logits: bool,
        tap: Option<Tap<'_>>,
    ) -> Result<(), RuntimeError> {
        let hidden = images.hidden;
        let to = from + tokens.len();
        let mut rows: Vec<(usize, &[f32])> = Vec::new();
        for (start, values) in &images.images {
            let end = start + values.len() / hidden;
            for p in (*start).max(from)..end.min(to) {
                rows.push((
                    p - from,
                    &values[(p - start) * hidden..(p - start + 1) * hidden],
                ));
            }
        }
        pass.prefill_with_rows(stream, model, state, tokens, &rows, logits, tap)
            .map_err(|e: MuseError| e.into())
    }
}
