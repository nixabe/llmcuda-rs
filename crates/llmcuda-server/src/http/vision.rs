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

use llmcuda_engine::image::{ImagePlacement, SequenceImage};
use llmcuda_kernels::vision::{PreprocessedImage, preprocess_bounded, smart_resize_bounded};
use llmcuda_model::{InklingVisionConfig, MuseVisionConfig, VisionConfig};

use super::error::{ApiError, Dialect};
use super::video::{self, EncodedVideo};

/// The markup one image renders as, exactly as the model's chat template
/// spells it. The middle token is the one [`expand_images`] expands.
pub(crate) const IMAGE_MARKER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// The vocabulary spellings resolved against the tokenizer at startup.
pub(crate) const IMAGE_PAD: &str = "<|image_pad|>";
pub(crate) const VISION_START: &str = "<|vision_start|>";
pub(crate) const VISION_END: &str = "<|vision_end|>";

/// Decoded pixels cap. A compressed image expands ~3 bytes per pixel here;
/// this bounds a small upload from decompressing into gigabytes of RGB.
const MAX_DECODED_PIXELS: u64 = 8192 * 8192;

/// The placeholder an `inkling2v` image renders as, and the token the
/// template puts before it: `<|content_image|><|unused_200054|>`.
pub(crate) const INKLING_IMAGE_PAD: &str = "<|unused_200054|>";
pub(crate) const INKLING_IMAGE_BLOCK: &str = "<|content_image|>";
/// The placeholder a `muse-glimmer-1.5` image renders as in its template,
/// and the tokens llama.cpp puts around the image's rows in its place
/// (`tools/mtmd/mtmd.cpp`): `<|image_start|>`, a row a position,
/// `<|image_end|>`.
pub(crate) const MUSE_IMAGE_PAD: &str = "<|patch|>";
pub(crate) const MUSE_IMAGE_START: &str = "<|image_start|>";
pub(crate) const MUSE_IMAGE_END: &str = "<|image_end|>";

/// Which vision tower the projector file holds: its geometry, and with it
/// how an image is sized and laid out.
#[derive(Debug, Clone)]
pub enum VisionTower {
    /// `qwen3vl_merger`.
    Qwen(VisionConfig),
    /// `inkling2v`.
    Inkling(InklingVisionConfig),
    /// `muse-glimmer-1.5`.
    Muse(MuseVisionConfig),
}

impl VisionTower {
    /// Patches along one edge of the cell that becomes one token.
    fn spatial_merge(&self) -> u32 {
        match self {
            Self::Qwen(config) => config.spatial_merge,
            Self::Inkling(config) => config.spatial_merge,
            Self::Muse(config) => config.spatial_merge,
        }
    }

    /// Patches that become one token.
    pub fn merge_factor(&self) -> u32 {
        self.spatial_merge() * self.spatial_merge()
    }

    /// The `qwen3vl_merger` geometry, for the paths only that tower has.
    pub(crate) fn qwen(&self) -> Option<&VisionConfig> {
        match self {
            Self::Qwen(config) => Some(config),
            Self::Inkling(_) | Self::Muse(_) => None,
        }
    }
}

/// What `--mmproj` and `--image-max-tokens` configure, before the tokenizer
/// exists.
#[derive(Debug, Clone)]
pub struct VisionServingConfig {
    /// The vision tower's geometry — patch size, merge factor, pixel
    /// normalization.
    pub config: VisionTower,
    /// The most language-model tokens one image may occupy; larger images
    /// are resized down to fit.
    pub max_tokens: u32,
}

/// Tokenizes text, special tokens read as such.
pub(crate) type Tokenize = std::sync::Arc<dyn Fn(&str) -> Vec<u32> + Send + Sync>;

/// The tokens a video expands into, for a tower that takes video
/// (`muse-glimmer`), and the tokenizer for the text between its pairs.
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
    pub(crate) config: VisionTower,
    pub(crate) max_tokens: u32,
    pub(crate) image_pad: u32,
    /// Tokens the expansion puts before and after an image's pads, for a
    /// tower whose template renders the pad alone (`muse-glimmer`).
    pub(crate) wrap: Option<(u32, u32)>,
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
        match &vision.config {
            VisionTower::Qwen(config) => Ok(preprocess_bounded(
                config,
                &image.rgb,
                image.width,
                image.height,
                vision.max_tokens,
            )),
            // Raster patches under the same type: the Inkling runtime knows
            // what its own tower was given.
            VisionTower::Inkling(config) => llmcuda_kernels::inkling_vision::preprocess(
                config,
                &image.rgb,
                image.width,
                image.height,
                vision.max_tokens,
            )
            .map(|pre| PreprocessedImage {
                patches: pre.patches,
                grid_h: pre.grid_h,
                grid_w: pre.grid_w,
            })
            .map_err(|e| e.to_string()),
            // Raster patches too, one frame.
            VisionTower::Muse(config) => llmcuda_kernels::muse_vision::preprocess_image(
                config,
                &image.rgb,
                image.width,
                image.height,
                vision.max_tokens,
            )
            .map(|pre| PreprocessedImage {
                patches: pre.patches,
                grid_h: pre.grid_h,
                grid_w: pre.grid_w,
            })
            .map_err(|e| e.to_string()),
        }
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
            (Some(clip), Some((markup, cfg))) if is_video => {
                let pairs = video::decode(cfg, clip)
                    .map_err(|e| ApiError::bad_request(dialect, format!("video {next}: {e}")))?;
                next += 1;
                let cell = cfg.video_cell() / cfg.patch_size;
                expanded.push(markup.start);
                for pair in pairs {
                    expanded.extend((markup.stamp)(&pair.stamp));
                    let preprocessed = PreprocessedImage {
                        patches: pair.image.patches,
                        grid_h: pair.image.grid_h,
                        grid_w: pair.image.grid_w,
                    };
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
        let merge = vision.config.spatial_merge();
        if let Some((start, _)) = vision.wrap {
            expanded.push(start);
        }
        let placement = ImagePlacement {
            start: expanded.len(),
            grid_h: preprocessed.grid_h / merge,
            grid_w: preprocessed.grid_w / merge,
            content_hash: content_hash(&preprocessed),
        };
        expanded.extend(std::iter::repeat_n(token, placement.tokens()));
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
) -> Result<Option<(&'a VideoMarkup, &'a MuseVisionConfig)>, ApiError> {
    if images.iter().all(|image| image.video.is_none()) {
        return Ok(None);
    }
    match (&vision.video, &vision.config) {
        (Some(markup), VisionTower::Muse(cfg)) => Ok(Some((markup, cfg))),
        _ => Err(ApiError::bad_request(
            dialect,
            "this request carries a video, but this model's vision tower takes images \
             only; video input is served for muse-glimmer",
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
        if let (Some(clip), Some((markup, cfg))) = (&image.video, video_markup) {
            let plan = video::Plan::of(cfg, clip)
                .map_err(|e| ApiError::bad_request(dialect, format!("video {index}: {e}")))?;
            let stamps: usize = (0..plan.pairs())
                .map(|p| (markup.stamp)(&plan.stamp(p)).len())
                .sum();
            // The one pad becomes the start, the stamps, every pair's
            // rows and the end.
            count += 1 + stamps + plan.pairs() * plan.pair_tokens(cfg);
            continue;
        }
        // The single rendered pad becomes one pad per merged patch.
        let tokens = match &vision.config {
            VisionTower::Qwen(config) => {
                let (width, height) =
                    smart_resize_bounded(config, image.width, image.height, vision.max_tokens);
                let patch = config.patch_size;
                config.output_tokens(height / patch, width / patch) as usize
            }
            VisionTower::Inkling(config) => llmcuda_kernels::inkling_vision::token_count(
                config,
                image.width,
                image.height,
                vision.max_tokens,
            )
            .map_err(|e| ApiError::bad_request(dialect, format!("image {index}: {e}")))?,
            VisionTower::Muse(config) => llmcuda_kernels::muse_vision::image_tokens(
                config,
                image.width,
                image.height,
                vision.max_tokens,
            ),
        };
        count += tokens.saturating_sub(1) + if vision.wrap.is_some() { 2 } else { 0 };
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn serving() -> VisionServing {
        VisionServing {
            config: VisionTower::Qwen(VisionConfig::qwen3_6_35b_a3b()),
            max_tokens: 1024,
            image_pad: 7,
            wrap: None,
            video: None,
        }
    }

    /// The `muse-glimmer-1.5` tower's geometry, as its projector holds it.
    fn muse() -> VisionServing {
        VisionServing {
            config: VisionTower::Muse(MuseVisionConfig::muse_glimmer_1_5()),
            max_tokens: 1024,
            image_pad: 7,
            wrap: Some((100, 101)),
            video: None,
        }
    }

    #[test]
    fn a_muse_image_is_its_rows_between_its_start_and_end() {
        // 640 x 420 is 23 x 15 cells of 28 pixels (llama.cpp's
        // `muse_glimmer_grid_size`: 15 x 23 is nearer the aspect than 15 x
        // 22): 345 rows.
        let serving = muse();
        let image = gray(640, 420);
        let (tokens, images) = expand_images(
            Some(&serving),
            Dialect::OpenAi,
            vec![1, 7, 2],
            std::slice::from_ref(&image),
        )
        .expect("expands");
        assert_eq!(tokens.len(), 3 + 345 + 1);
        assert_eq!(&tokens[..2], &[1, 100]);
        assert!(tokens[2..2 + 345].iter().all(|&t| t == 7));
        assert_eq!(&tokens[2 + 345..], &[101, 2]);
        let placement = images[0].placement;
        assert_eq!((placement.start, placement.tokens()), (2, 345));
        assert_eq!((images[0].image.grid_w, images[0].image.grid_h), (46, 30));
        assert_eq!(images[0].image.patches.len(), 46 * 30 * 588);
        assert_eq!(
            expanded_token_count(Some(&serving), Dialect::OpenAi, 3, &[image]).unwrap(),
            tokens.len()
        );
    }

    fn gray(width: u32, height: u32) -> DecodedImage {
        DecodedImage {
            rgb: vec![128u8; (width * height * 3) as usize],
            width,
            height,
            video: None,
        }
    }

    #[test]
    fn expansion_replaces_one_pad_with_the_merged_token_span() {
        let serving = serving();
        // 96x96 -> 6x6 patches -> 3x3 merged tokens.
        let (tokens, images) = expand_images(
            Some(&serving),
            Dialect::OpenAi,
            vec![1, 2, 7, 3],
            &[gray(96, 96)],
        )
        .expect("one marker, one image");
        assert_eq!(tokens, vec![1, 2, 7, 7, 7, 7, 7, 7, 7, 7, 7, 3]);
        assert_eq!(images.len(), 1);
        let placement = images[0].placement;
        assert_eq!(placement.start, 2);
        assert_eq!((placement.grid_h, placement.grid_w), (3, 3));
        assert_eq!(placement.tokens(), 9);
    }

    #[test]
    fn two_identical_images_hash_identically_and_two_different_do_not() {
        let serving = serving();
        let (_, images) = expand_images(
            Some(&serving),
            Dialect::OpenAi,
            vec![7, 0, 7],
            &[gray(96, 96), gray(96, 96)],
        )
        .expect("two markers, two images");
        assert_eq!(
            images[0].placement.content_hash,
            images[1].placement.content_hash
        );
        let mut red = gray(96, 96);
        for pixel in red.rgb.as_chunks_mut::<3>().0 {
            pixel[0] = 255;
        }
        let (_, unequal) = expand_images(
            Some(&serving),
            Dialect::OpenAi,
            vec![7, 0, 7],
            &[gray(96, 96), red],
        )
        .expect("two markers, two images");
        assert_ne!(
            unequal[0].placement.content_hash,
            unequal[1].placement.content_hash
        );
    }

    #[test]
    fn images_without_a_vision_tower_are_refused() {
        let refused = expand_images(None, Dialect::OpenAi, vec![7], &[gray(96, 96)])
            .expect_err("no --mmproj means no images");
        assert!(refused.message().contains("--mmproj"), "{refused:?}");
        assert!(
            expanded_token_count(None, Dialect::OpenAi, 4, &[gray(96, 96)]).is_err(),
            "counting must refuse what serving refuses"
        );
    }

    #[test]
    fn a_literal_pad_beyond_the_sent_images_is_refused() {
        let serving = serving();
        let refused = expand_images(Some(&serving), Dialect::OpenAi, vec![7, 7], &[gray(96, 96)])
            .expect_err("two markers, one image");
        assert!(refused.message().contains("more"), "{refused:?}");
    }

    #[test]
    fn no_images_passes_tokens_through_even_with_pads_present() {
        // Literal marker text in a text-only request is just text; nothing
        // expands and nothing is refused, with or without a tower.
        let (tokens, images) =
            expand_images(None, Dialect::OpenAi, vec![7, 7], &[]).expect("no images, no work");
        assert_eq!(tokens, vec![7, 7]);
        assert!(images.is_empty());
    }

    #[test]
    fn the_count_matches_a_real_expansion() {
        let serving = serving();
        let images = [gray(96, 96), gray(640, 480)];
        let (expanded, _) = expand_images(
            Some(&serving),
            Dialect::OpenAi,
            vec![1, 7, 2, 7, 3],
            &images,
        )
        .expect("expands");
        assert_eq!(
            expanded_token_count(Some(&serving), Dialect::OpenAi, 5, &images).expect("counts"),
            expanded.len()
        );
    }

    #[test]
    fn the_token_ceiling_bounds_every_expansion() {
        let serving = VisionServing {
            max_tokens: 64,
            ..serving()
        };
        let (_, images) = expand_images(
            Some(&serving),
            Dialect::OpenAi,
            vec![7],
            &[gray(1920, 1080)],
        )
        .expect("expands");
        assert!(
            images[0].placement.tokens() <= 64,
            "{} tokens",
            images[0].placement.tokens()
        );
    }

    #[test]
    fn data_uris_decode_and_remote_urls_are_refused() {
        // A 1x1 red PNG.
        const PNG_1X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4\
                               2mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
        let image = decode_image_url(&format!("data:image/png;base64,{PNG_1X1}"))
            .expect("a data URI decodes");
        assert_eq!((image.width, image.height), (1, 1));
        assert_eq!(image.rgb.len(), 3);

        let refused =
            decode_image_url("https://example.com/cat.png").expect_err("remote fetch is refused");
        assert!(refused.contains("does not fetch"), "{refused}");
        assert!(decode_image_url("data:image/png,plain").is_err());
        assert!(decode_base64_image("!!!").is_err());
        assert!(
            decode_base64_image(PNG_1X1).is_ok(),
            "bare base64 decodes without a data: wrapper"
        );
    }
}
