//! What both forwards check of a sequence's images before taking them.
//!
//! An image's rows replace token embeddings and its positions rotate in
//! three sections, the Qwen3.6 family's; how a pass uploads those
//! positions and where it rotates them is each forward's
//! (`cuda/images.rs`, `hip/images.rs`).

use llmcuda_kernels::mrope::QWEN3_6_SECTIONS;

use super::{Qwen4Error, Qwen4Model, Qwen4State, err};
use crate::image::ImagePlacement;

/// The model's rotary sections: Qwen3.6's, which the file repeats
/// (`rope.dimension_sections`).
pub(super) const SECTIONS: [u32; 3] = QWEN3_6_SECTIONS;

impl Qwen4State {
    /// Check images for this sequence against `model`: `placements`, and
    /// `rows` floats of the vision tower's output for those of them that end
    /// after position `read`, the first of which is returned. `None` without
    /// a placement; with one, the MTP block is retired from the sequence,
    /// which is not given image rows.
    pub(super) fn accept_images(
        &mut self,
        model: &Qwen4Model,
        placements: &[ImagePlacement],
        read: usize,
        rows: usize,
    ) -> Result<Option<usize>, Qwen4Error> {
        let pairs = SECTIONS.iter().sum::<u32>() as usize;
        let (attention, indexer) = (
            model.config().attention.rope_dim as usize,
            model.indexer().rope_dim,
        );
        if attention != 2 * pairs || indexer != 2 * pairs {
            return Err(err(format!(
                "images need {pairs} rotary pairs: the attention rotates {attention} dimensions \
                 and the indexer {indexer}"
            )));
        }
        let first = placements.partition_point(|image| image.end() <= read);
        let unread = placements[first..].iter();
        let tokens: usize = unread.map(ImagePlacement::tokens).sum();
        let hidden = model.streams().hidden;
        if rows != tokens * hidden {
            return Err(err(format!(
                "{rows} floats of image rows for {tokens} image positions of {hidden}"
            )));
        }
        if placements.is_empty() {
            return Ok(None);
        }
        self.retire_mtp();
        Ok(Some(first))
    }
}
