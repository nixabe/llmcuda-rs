//! Image placements: where a request's images sit in its token stream.
//!
//! The prompt keeps the real `<|image_pad|>` token id in every image slot —
//! the vocabulary check, the tokenizer round-trip and the embed kernel all
//! keep working untouched — and this side channel carries what those slots
//! *mean*: which image, what merged grid, and a content hash that makes the
//! prefix cache image-aware (see the `prefix` module).

use std::sync::Arc;

use llmcuda_kernels::vision::PreprocessedImage;

pub mod recent;

/// One image's placement inside a prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImagePlacement {
    /// Index of the image's first embedding token in the prompt.
    pub start: usize,
    /// Merged grid height — rows of language-model tokens.
    pub grid_h: u32,
    /// Merged grid width. A projector whose rows end in a token of their own
    /// ([`ImageMarkup::row_ends`](crate::models::images::ImageMarkup)) has it
    /// as a last column.
    pub grid_w: u32,
    /// Hash of the *preprocessed* image content (patches and grid), not the
    /// container bytes: two files that decode and resize identically are
    /// the same image to the cache, and the same file at a different
    /// `--image-max-tokens` is not.
    pub content_hash: u64,
}

impl ImagePlacement {
    /// Language-model tokens this image occupies.
    pub fn tokens(&self) -> usize {
        (self.grid_h * self.grid_w) as usize
    }

    /// One past the last token index.
    pub fn end(&self) -> usize {
        self.start + self.tokens()
    }

    /// The hash lane substituted for the `<|image_pad|>` at `start + offset`
    /// when naming cache blocks.
    ///
    /// Each slot gets an independent 32-bit digest of `(content_hash,
    /// offset)`, so any block overlapping an image span by even one token
    /// carries at least 32 bits of that image's identity, and a block
    /// overlapping by `k` tokens carries `32k` — the SGLang scheme
    /// (`_compute_pad_value`, `sglang/srt/managers/schedule_batch.py`)
    /// strengthened from one shared lane per image to one per slot.
    pub fn lane(&self, offset: usize) -> u32 {
        use std::hash::{Hash, Hasher};
        let mut hasher = rustc_hash::FxHasher::default();
        self.content_hash.hash(&mut hasher);
        offset.hash(&mut hasher);
        let mixed = hasher.finish();
        (mixed >> 32) as u32 ^ mixed as u32
    }
}

/// One image ready for admission: its placement plus its preprocessed
/// pixels. The patches travel to the runtime, which encodes them through
/// the vision tower before its prompt is read; only the embeddings survive
/// after that.
#[derive(Debug, Clone)]
pub struct SequenceImage {
    /// Where the image's tokens sit in the prompt.
    pub placement: ImagePlacement,
    /// Normalized patches in cell order (see `llmcuda_kernels::vision`),
    /// shared with whoever keeps them for the next time the image comes.
    pub image: Arc<PreprocessedImage>,
    /// Whether `image` is two consecutive video frames rather than one
    /// image: their patches one frame after the other, `grid_h × grid_w`
    /// each. Which models' encoders take them is
    /// [`Features::video`](llmcuda_model::Features).
    pub video: bool,
    /// What the tower made of it, `[tokens][hidden]`, if that is known: a
    /// runtime then reads these and does not encode it.
    pub rows: Option<Arc<[f32]>>,
}

impl SequenceImage {
    /// An image at `placement`, still to encode.
    pub fn new(placement: ImagePlacement, image: impl Into<Arc<PreprocessedImage>>) -> Self {
        Self {
            placement,
            image: image.into(),
            video: false,
            rows: None,
        }
    }

    /// Two frames of a video at `placement`, still to encode.
    pub fn frames(placement: ImagePlacement, image: impl Into<Arc<PreprocessedImage>>) -> Self {
        Self {
            video: true,
            ..Self::new(placement, image)
        }
    }

    /// Whether a prefill that begins at prompt position `read` reads any of
    /// its rows.
    pub fn is_read_from(&self, read: usize) -> bool {
        self.placement.end() > read
    }
}

/// The rotary-base offset in force at prompt position `pos`.
///
/// Every image span before `pos` advances rope "time" by `max(grid_h,
/// grid_w)` while occupying `grid_h * grid_w` tokens, so the base falls
/// behind the token index by their difference, accumulated. Inside a span
/// the delta of the span's *start* applies (the per-token components are
/// taken from [`fill_mrope_triples`] there, not from this scalar).
pub fn rope_delta_at(images: &[ImagePlacement], pos: usize) -> i32 {
    let mut delta = 0i64;
    for img in images {
        if img.end() <= pos {
            let advance = i64::from(img.grid_h.max(img.grid_w));
            delta += advance - img.tokens() as i64;
        }
    }
    delta as i32
}

/// Whether the chunk `[start, start + width)` contains any image token.
pub fn chunk_overlaps_images(images: &[ImagePlacement], start: usize, width: usize) -> bool {
    images
        .iter()
        .any(|img| img.start < start + width && start < img.end())
}

/// Fill `(t, h, w)` triples for the chunk `[start, start + width)` into
/// `out` (cleared first) — the per-token rotary positions the imrope
/// kernel consumes on image-overlapping chunks.
///
/// Matches `llmcuda_kernels::mrope::assign_positions` over the whole
/// sequence, restricted to the chunk, computed in O(width + images);
/// asserted equal in the tests below.
pub fn fill_mrope_triples(
    images: &[ImagePlacement],
    start: usize,
    width: usize,
    out: &mut Vec<i32>,
) {
    out.clear();
    out.reserve(3 * width);
    for pos in start..start + width {
        if let Some(img) = images
            .iter()
            .find(|img| pos >= img.start && pos < img.end())
        {
            let base = img.start as i32 + rope_delta_at(images, img.start);
            let k = (pos - img.start) as u32;
            out.push(base);
            out.push(base + (k / img.grid_w) as i32);
            out.push(base + (k % img.grid_w) as i32);
        } else {
            let q = pos as i32 + rope_delta_at(images, pos);
            out.push(q);
            out.push(q);
            out.push(q);
        }
    }
}

/// Validate placements against a prompt: sorted, non-overlapping, in range.
///
/// Returns the first violation as a human-readable reason.
pub fn validate_placements(placements: &[ImagePlacement], prompt_len: usize) -> Result<(), String> {
    let mut previous_end = 0usize;
    for (i, p) in placements.iter().enumerate() {
        if p.grid_h == 0 || p.grid_w == 0 {
            return Err(format!("image {i} has an empty grid"));
        }
        if p.start < previous_end {
            return Err(format!("image {i} overlaps its predecessor"));
        }
        if p.end() > prompt_len {
            return Err(format!(
                "image {i} spans tokens {}..{} of a {prompt_len}-token prompt",
                p.start,
                p.end()
            ));
        }
        previous_end = p.end();
    }
    Ok(())
}

#[cfg(test)]
mod tests;
