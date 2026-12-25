//! The serving side of image input: decoding what the wire carries,
//! preprocessing it, and expanding image markers into the token spans the
//! engine consumes.
//!
//! Images arrive as base64 — an OpenAI `image_url` data URI, an Anthropic
//! `image` source block, or a Responses `input_image` — and every dialect
//! folds them into the same [`DecodedImage`]. Rendering inserts one
//! [`IMAGE_MARKER`] per image into the prompt text; after tokenization,
//! [`expand_images`] preprocesses each image, replaces its single
//! `<|image_pad|>` token with one pad per merged patch, and derives the
//! [`ImagePlacement`]s the engine's M-RoPE and prefix cache need.
//!
//! Everything here is gated on `--mmproj`: without it, a request that
//! carries images is refused with a 400 that names the flag, and a request
//! without images never touches this module past the empty-images early
//! return.

use base64::Engine as _;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use llmcuda_engine::image::{ImagePlacement, SequenceImage};
use llmcuda_engine::models::images::{ImageInput, PreprocessedImage, VideoInput};

use super::error::{ApiError, Dialect};
use super::video::{self, EncodedVideo};

/// The markup one image renders as, exactly as the model's chat template
/// spells it. The middle token is the one [`expand_images`] expands.
pub(crate) const IMAGE_MARKER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// The token of it that is expanded, as a refusal names it.
const IMAGE_PAD: &str = "<|image_pad|>";

/// Decoded pixels cap. A compressed image expands ~3 bytes per pixel here;
/// this bounds a small upload from decompressing into gigabytes of RGB.
const MAX_DECODED_PIXELS: u64 = 8192 * 8192;

/// What `--mmproj` and `--image-max-tokens` configure, before the tokenizer
/// exists.
#[derive(Debug, Clone)]
pub struct VisionServingConfig {
    /// How the loaded projector reads an image.
    pub images: Arc<dyn ImageInput>,
    /// The most language-model tokens one image may occupy; larger images
    /// are resized down to fit.
    pub max_tokens: u32,
}

/// Tokenizes text, special tokens read as such.
pub(crate) type Tokenize = Arc<dyn Fn(&str) -> Vec<u32> + Send + Sync>;

/// The tokens a video expands into, for a tower that takes video,
/// and the tokenizer for the text between its pairs.
pub(crate) struct VideoMarkup {
    /// What the template renders a video as.
    pub(crate) pad: u32,
    pub(crate) start: u32,
    pub(crate) end: u32,
    /// Tokenize a pair's `Time: X.Xs`, special tokens read as such.
    pub(crate) stamp: Tokenize,
}

impl std::fmt::Debug for VideoMarkup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoMarkup")
            .field("pad", &self.pad)
            .field("start", &self.start)
            .field("end", &self.end)
            .finish_non_exhaustive()
    }
}

/// The resolved serving state: the configuration plus the pad token id the
/// expansion matches on.
#[derive(Debug)]
pub(crate) struct VisionServing {
    pub(crate) images: Arc<dyn ImageInput>,
    pub(crate) max_tokens: u32,
    pub(crate) image_pad: u32,
    /// Tokens the expansion puts before and after an image's pads, for a
    /// tower whose template renders the pad alone.
    pub(crate) wrap: Option<(u32, u32)>,
    /// Tokens that end a row of the image's grid: every one but the last,
    /// and the last.
    pub(crate) row_ends: Option<(u32, u32)>,
    /// For a tower that takes video.
    pub(crate) video: Option<VideoMarkup>,
}

/// An image decoded to interleaved RGB8, dialect differences already gone;
/// or a video, still encoded (`video`, and no pixels here), which is
/// decoded when it is expanded, where the tower that sizes its frames is
/// known.
#[derive(Debug, Clone)]
pub(crate) struct DecodedImage {
    pub(crate) rgb: Vec<u8>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) video: Option<EncodedVideo>,
}

impl DecodedImage {
    /// A video part.
    pub(crate) fn video(video: EncodedVideo) -> Self {
        Self {
            rgb: Vec::new(),
            width: 0,
            height: 0,
            video: Some(video),
        }
    }
}

fn decode_bytes(bytes: &[u8]) -> Result<DecodedImage, String> {
    let decoded = image::load_from_memory(bytes)
        .map_err(|failure| format!("the image could not be decoded: {failure}"))?;
    let (width, height) = (decoded.width(), decoded.height());
    if u64::from(width) * u64::from(height) > MAX_DECODED_PIXELS {
        return Err(format!(
            "the image decodes to {width}x{height} pixels, over the {MAX_DECODED_PIXELS} \
             pixel limit"
        ));
    }
    let rgb = decoded.into_rgb8();
    Ok(DecodedImage {
        rgb: rgb.into_raw(),
        width,
        height,
        video: None,
    })
}

/// Decode a base64 payload, as Anthropic's `source.data` carries it.
pub(crate) fn decode_base64_image(data: &str) -> Result<DecodedImage, String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data.trim())
        .map_err(|failure| format!("the image payload is not valid base64: {failure}"))?;
    decode_bytes(&bytes)
}

/// Decode an image URL. Only `data:` URIs are accepted: this server does
/// not fetch remote content on a caller's behalf.
pub(crate) fn decode_image_url(url: &str) -> Result<DecodedImage, String> {
    let Some(rest) = url.strip_prefix("data:") else {
        let scheme = url.split(':').next().unwrap_or("").to_owned();
        return Err(format!(
            "only `data:` image URLs are supported — this server does not fetch remote \
             images (got a `{scheme}:` URL); send the image inline as base64"
        ));
    };
    let Some((metadata, payload)) = rest.split_once(',') else {
        return Err(
            "a `data:` URL needs a comma between its media type and its payload".to_owned(),
        );
    };
    if !metadata.ends_with(";base64") {
        return Err("only base64 `data:` URLs are supported".to_owned());
    }
    decode_base64_image(payload)
}

/// The 400 a request with images gets on a server that has no vision tower.
fn vision_disabled(dialect: Dialect) -> ApiError {
    ApiError::bad_request(
        dialect,
        "this request carries images, but the server was started without a vision \
         projector; restart it with --mmproj <path> to enable image input",
    )
}

/// Hash the *preprocessed* content — patches and grid — so two files that
/// decode and resize identically name the same cache entries, and the same
/// file under a different token ceiling does not (see
/// [`ImagePlacement::content_hash`]).
fn content_hash(image: &llmcuda_kernels::vision::PreprocessedImage) -> u64 {
    let mut hasher = rustc_hash::FxHasher::default();
    image.grid_h.hash(&mut hasher);
    image.grid_w.hash(&mut hasher);
    for &value in &image.patches {
        value.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

/// Expand each `<|image_pad|>` token into one pad per merged patch and pair
/// it with its preprocessed image.
///
/// The rendered prompt carries exactly one pad per image (see
/// [`IMAGE_MARKER`]), in message order, so pads and `images` zip
/// positionally. A pad without an image means the caller typed the literal
/// marker into a message that also carries real images — refused, because
/// guessing which pad is decorative would misplace every span after it.
pub(crate) fn expand_images(
    vision: Option<&VisionServing>,
    dialect: Dialect,
    tokens: Vec<u32>,
    images: &[DecodedImage],
) -> Result<(Vec<u32>, Vec<SequenceImage>), ApiError> {
    expand_images_with(vision, dialect, tokens, images, |vision, image| {
        vision
            .images
            .preprocess(&image.rgb, image.width, image.height, vision.max_tokens)
    })
}

/// [`expand_images`] with the preprocessing chosen by the caller — the
/// decision endpoint sizes images as its model's reference processor does
/// (`llmcuda_kernels::vision::preprocess_hf`). A refusal is a 400 naming the
/// image's index.
pub(crate) fn expand_images_with(
    vision: Option<&VisionServing>,
    dialect: Dialect,
    tokens: Vec<u32>,
    images: &[DecodedImage],
    preprocess: impl Fn(&VisionServing, &DecodedImage) -> Result<PreprocessedImage, String>,
) -> Result<(Vec<u32>, Vec<SequenceImage>), ApiError> {
    if images.is_empty() {
        return Ok((tokens, Vec::new()));
    }
    let Some(vision) = vision else {
        return Err(vision_disabled(dialect));
    };
    let video_markup = video_markup(vision, dialect, images)?;
    let mut expanded = Vec::with_capacity(tokens.len());
    let mut sequence_images = Vec::with_capacity(images.len());
    let mut next = 0usize;
    for &token in &tokens {
        let is_video = video_markup.is_some_and(|(markup, _)| token == markup.pad);
        if token != vision.image_pad && !is_video {
            expanded.push(token);
            continue;
        }
        let Some(image) = images.get(next) else {
            return Err(ApiError::bad_request(
                dialect,
                format!(
                    "the prompt contains more `{IMAGE_PAD}` markers than images ({} sent); \
                     literal `{IMAGE_PAD}` text is not supported alongside image parts",
                    images.len()
                ),
            ));
        };
        match (&image.video, video_markup) {
            (None, _) if !is_video => {}
            (Some(clip), Some((markup, input))) if is_video => {
                let pairs = video::decode(input, clip)
                    .map_err(|e| ApiError::bad_request(dialect, format!("video {next}: {e}")))?;
                next += 1;
                let cell = input.merge();
                expanded.push(markup.start);
                for pair in pairs {
                    expanded.extend((markup.stamp)(&pair.stamp));
                    let preprocessed = pair.image;
                    let placement = ImagePlacement {
                        start: expanded.len(),
                        grid_h: preprocessed.grid_h / cell,
                        grid_w: preprocessed.grid_w / cell,
                        content_hash: content_hash(&preprocessed),
                    };
                    expanded.extend(std::iter::repeat_n(vision.image_pad, placement.tokens()));
                    sequence_images.push(SequenceImage {
                        placement,
                        image: preprocessed,
                        video: true,
                    });
                }
                expanded.push(markup.end);
                continue;
            }
            _ => {
                return Err(ApiError::bad_request(
                    dialect,
                    "the rendered prompt's image and video placeholders are not in the order \
                     of the request's images and videos; literal placeholder text is not \
                     supported alongside media parts",
                ));
            }
        }
        let preprocessed = preprocess(vision, image)
            .map_err(|e| ApiError::bad_request(dialect, format!("image {next}: {e}")))?;
        next += 1;
        let (grid_h, grid_w) = vision
            .images
            .token_grid(preprocessed.grid_h, preprocessed.grid_w);
        if let Some((start, _)) = vision.wrap {
            expanded.push(start);
        }
        let placement = ImagePlacement {
            start: expanded.len(),
            grid_h,
            grid_w,
            content_hash: content_hash(&preprocessed),
        };
        expanded.extend(std::iter::repeat_n(token, placement.tokens()));
        if let Some((between, end)) = vision.row_ends {
            let rows = expanded[placement.start..].chunks_exact_mut(placement.grid_w as usize);
            for row in rows {
                row[placement.grid_w as usize - 1] = between;
            }
            expanded[placement.end() - 1] = end;
        }
        if let Some((_, end)) = vision.wrap {
            expanded.push(end);
        }
        sequence_images.push(SequenceImage {
            placement,
            image: preprocessed,
            video: false,
        });
    }
    // An image whose placeholder never reached the token stream would be
    // left out of the prompt without a word: the template did not render
    // it, or rendered it as something the tokenizer split.
    if next != images.len() {
        return Err(ApiError::internal(
            dialect,
            format!(
                "the rendered prompt holds {next} image placeholders for {} images",
                images.len()
            ),
        ));
    }
    Ok((expanded, sequence_images))
}

/// The video markup and encoder geometry of a request that carries a
/// video; `None` for one that carries none. A video on a tower that does
/// not take video is a 400.
fn video_markup<'a>(
    vision: &'a VisionServing,
    dialect: Dialect,
    images: &[DecodedImage],
) -> Result<Option<(&'a VideoMarkup, &'a dyn VideoInput)>, ApiError> {
    if images.iter().all(|image| image.video.is_none()) {
        return Ok(None);
    }
    match (&vision.video, vision.images.video()) {
        (Some(markup), Some(input)) => Ok(Some((markup, input))),
        _ => Err(ApiError::bad_request(
            dialect,
            "this request carries a video, but this model's vision tower takes images \
             only",
        )),
    }
}

/// The token count [`expand_images`] would produce, without preprocessing
/// any pixels — what `count_tokens` prices a prompt with. A video is
/// probed (`ffprobe`), not decoded.
pub(crate) fn expanded_token_count(
    vision: Option<&VisionServing>,
    dialect: Dialect,
    token_count: usize,
    images: &[DecodedImage],
) -> Result<usize, ApiError> {
    if images.is_empty() {
        return Ok(token_count);
    }
    let Some(vision) = vision else {
        return Err(vision_disabled(dialect));
    };
    let video_markup = video_markup(vision, dialect, images)?;
    let mut count = token_count;
    for (index, image) in images.iter().enumerate() {
        if let (Some(clip), Some((markup, input))) = (&image.video, video_markup) {
            let plan = video::Plan::of(input, clip)
                .map_err(|e| ApiError::bad_request(dialect, format!("video {index}: {e}")))?;
            let stamps: usize = (0..plan.pairs())
                .map(|p| (markup.stamp)(&plan.stamp(p)).len())
                .sum();
            // The one pad becomes the start, the stamps, every pair's
            // rows and the end.
            count += 1 + stamps + plan.pairs() * plan.pair_tokens(input);
            continue;
        }
        // The single rendered pad becomes one pad per merged patch.
        let tokens = vision
            .images
            .tokens(image.width, image.height, vision.max_tokens)
            .map_err(|e| ApiError::bad_request(dialect, format!("image {index}: {e}")))?;
        count += tokens.saturating_sub(1) + if vision.wrap.is_some() { 2 } else { 0 };
    }
    Ok(count)
}

#[cfg(test)]
mod tests;
