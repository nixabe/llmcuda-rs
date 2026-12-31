//! A request's images, from its patches to what its passes read.

use std::sync::Arc;

use super::super::cuda::HyImages;
use super::load::HyFlashRuntime;
use crate::image::{ImagePlacement, SequenceImage, validate_placements};
use crate::serving::runtime::RuntimeError;

impl HyFlashRuntime {
    /// Where the images of a prompt of `prompt_len` tokens are, if they can
    /// be served: a projector was loaded, and each has the rows its patches
    /// make and is no larger than the tower was loaded for.
    pub(super) fn place_images(
        &self,
        images: &[SequenceImage],
        prompt_len: usize,
    ) -> Result<Vec<ImagePlacement>, RuntimeError> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let vision = self.vision.as_ref().ok_or(RuntimeError::VisionNotEnabled)?;
        let refuse = |why: String| Err(RuntimeError::ImagePlacement(why));
        for SequenceImage {
            placement,
            image,
            video,
            ..
        } in images
        {
            let (grid_h, grid_w) = (image.grid_h, image.grid_w);
            let made = vision.config.token_grid(grid_h, grid_w);
            if *video || (placement.grid_h, placement.grid_w) != made {
                return refuse(format!(
                    "{} by {} tokens for an image of {grid_h} by {grid_w} patches",
                    placement.grid_h, placement.grid_w
                ));
            }
            if (grid_h * grid_w) as usize > vision.max_patches {
                return refuse(format!(
                    "an image of {grid_h} by {grid_w} patches, of {} at most",
                    vision.max_patches
                ));
            }
        }
        let places: Vec<ImagePlacement> = images.iter().map(|i| i.placement).collect();
        validate_placements(&places, prompt_len).map_err(RuntimeError::ImagePlacement)?;
        Ok(places)
    }

    /// Encode what of `images` is not wholly among the first `read`
    /// positions of the prompt, which the caches have.
    pub(super) fn encode_images(
        &mut self,
        images: &[SequenceImage],
        read: usize,
    ) -> Result<HyImages, RuntimeError> {
        let mut encoded = Vec::with_capacity(images.len());
        for image in images {
            let rows: Arc<[f32]> = match &image.rows {
                _ if !image.is_read_from(read) => Arc::from([]),
                Some(rows) => Arc::clone(rows),
                None => self.model.encode(&image.image)?,
            };
            encoded.push((image.placement, rows));
        }
        Ok(HyImages::new(encoded))
    }
}
