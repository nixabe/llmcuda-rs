//! The serving side of image input: reading what the wire carries,
//! preprocessing it, and expanding image markers into the token spans the
//! engine consumes.
//!
//! Images arrive as base64 — an OpenAI `image_url` data URI, an Anthropic
//! `image` source block, or a Responses `input_image` — or as the name of
//! one that is somewhere else, which [`super::media`] brings in; every
//! dialect folds them into the same [`EncodedImage`], of which only the
//! header has been read. Rendering inserts one [`IMAGE_MARKER`] per image into the
//! prompt text; after tokenization, [`expand_images`] decodes and
//! preprocesses each image, replaces its single `<|image_pad|>` token with
//! one pad per merged patch, and derives the [`ImagePlacement`]s the engine's
//! M-RoPE and prefix cache need.
//!
//! **What a picture costs here** is some tens of milliseconds of one core —
//! 1920 × 1080 as PNG about 80 — and a conversation sends all of its
//! pictures again with every turn. So they are read several at once, off the
//! threads that serve connections ([`expand`]), and what was read of one is
//! kept for the next turn ([`VisionServing::recent`]).
//!
//! Everything here is gated on `--mmproj`: without it, a request that
//! carries images is refused with a 400 that names the flag, and a request
//! without images never touches this module past the empty-images early
//! return.

use base64::Engine as _;
use std::hash::{Hash, Hasher};
use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use llmcuda_engine::image::recent::Recent;
use llmcuda_engine::image::{ImagePlacement, SequenceImage};
use llmcuda_engine::models::images::{ImageInput, PreprocessedImage, VideoInput};

use tracing::info;

use super::error::{ApiError, Dialect};
use super::media::{Kind, Named};
use super::video::{self, EncodedVideo};

/// The markup one image renders as, exactly as the model's chat template
/// spells it. The middle token is the one [`expand_images`] expands.
pub(crate) const IMAGE_MARKER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// The token of it that is expanded, as a refusal names it.
const IMAGE_PAD: &str = "<|image_pad|>";

/// Decoded pixels cap. A compressed image expands ~3 bytes per pixel here;
/// this bounds a small upload from decompressing into gigabytes of RGB.
pub(super) const MAX_DECODED_PIXELS: u64 = 8192 * 8192;

/// The most images of one request read at once: each takes a core, and the
/// host has other requests.
const READERS: usize = 8;

/// What `--mmproj` and `--image-max-tokens` configure, before the tokenizer
/// exists.
#[derive(Debug, Clone)]
pub struct VisionServingConfig {
    /// How the loaded projector reads an image.
    pub images: Arc<dyn ImageInput>,
    /// The most language-model tokens one image may occupy; larger images
    /// are resized down to fit.
    pub max_tokens: u32,
    /// Bytes of host memory for images lately read.
    pub recent_bytes: usize,
}

/// Tokenizes text, special tokens read as such.
pub(crate) type Tokenize = Arc<dyn Fn(&str) -> Vec<u32> + Send + Sync>;

/// The tokens a video expands into, for a tower that takes video
/// ([`llmcuda_engine::models::images::VideoMarkup`]), and the tokenizer for
/// the text between its pairs.
pub(crate) struct VideoMarkup {
    /// What the template renders a video as.
    pub(crate) pad: u32,
    pub(crate) dropped: Option<(u32, u32)>,
    pub(crate) around: Option<(u32, u32)>,
    pub(crate) wrap: Option<(u32, u32)>,
    pub(crate) row: u32,
    /// Tokenize a pair's stamp, special tokens read as such.
    pub(crate) stamp: Tokenize,
}

impl std::fmt::Debug for VideoMarkup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoMarkup")
            .field("pad", &self.pad)
            .field("around", &self.around)
            .field("wrap", &self.wrap)
            .finish_non_exhaustive()
    }
}

impl VideoMarkup {
    /// Put a clip's pairs in the place of its pad: `expanded` ends before it,
    /// and `next` is the token after it. True if that one goes too.
    fn expand(
        &self,
        input: &dyn VideoInput,
        pairs: Vec<video::Pair>,
        next: Option<u32>,
        expanded: &mut Vec<u32>,
        images: &mut Vec<SequenceImage>,
    ) -> bool {
        let dropped = self
            .dropped
            .is_some_and(|(before, after)| expanded.last() == Some(&before) && next == Some(after));
        if dropped {
            expanded.pop();
        }
        let of = |pair: Option<(u32, u32)>| (pair.map(|p| p.0), pair.map(|p| p.1));
        let ((start, end), (before, after)) = (of(self.around), of(self.wrap));
        expanded.extend(start);
        for pair in pairs {
            expanded.extend((self.stamp)(&pair.stamp));
            expanded.extend(before);
            let placement = ImagePlacement {
                start: expanded.len(),
                grid_h: pair.image.grid_h / input.merge(),
                grid_w: pair.image.grid_w / input.merge(),
                content_hash: content_hash(&pair.image),
            };
            expanded.extend(std::iter::repeat_n(self.row, placement.tokens()));
            images.push(SequenceImage::frames(placement, pair.image));
            expanded.extend(after);
        }
        expanded.extend(end);
        dropped
    }

    /// How many tokens [`Self::expand`] makes of a clip whose pad, and what
    /// goes with it, are counted already: how many more.
    fn tokens(&self, input: &dyn VideoInput, plan: &video::Plan) -> usize {
        let two = |pair: Option<(u32, u32)>| if pair.is_some() { 2 } else { 0 };
        let stamps: usize = (0..plan.pairs())
            .map(|p| (self.stamp)(&plan.stamp(input, p)).len())
            .sum();
        let pair = plan.pair_tokens(input) + two(self.wrap);
        let all = two(self.around) + stamps + plan.pairs() * pair;
        // A clip has a pair at least.
        all - 1 - two(self.dropped)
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
    /// Images lately read, by what was sent. The whole of it is the key, so
    /// that no two are ever taken for each other.
    pub(crate) recent: Mutex<RecentImages>,
}

type RecentImages = Recent<(Sizing, Arc<[u8]>), ReadImage>;

impl VisionServing {
    /// Room for `bytes` of images lately read.
    pub(crate) fn recent(bytes: usize) -> Mutex<RecentImages> {
        Mutex::new(Recent::new(bytes))
    }
}

/// Whose rule an image's size follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Sizing {
    /// The projector's, as llama.cpp has it.
    Generation,
    /// The reference processor of a decision model
    /// (`llmcuda_kernels::vision::preprocess_hf`).
    Decision,
}

/// An image as its tower takes it.
#[derive(Debug, Clone)]
pub(crate) struct ReadImage {
    image: Arc<PreprocessedImage>,
    content_hash: u64,
}

/// An image as it was sent, dialect differences already gone, and its size by
/// its header; or a video (`video`, and nothing else here). Either is decoded
/// when it is expanded, where the tower that sizes it is known. Until
/// [`super::media::Media::bring`] has brought it in, it may be a name alone.
#[derive(Debug, Clone)]
pub(crate) struct EncodedImage {
    bytes: Arc<[u8]>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) video: Option<EncodedVideo>,
    pub(crate) named: Option<Named>,
}

impl EncodedImage {
    /// An image file, of a format this server reads and no larger than it
    /// takes. The rest of the file may still turn out to be damaged.
    pub(crate) fn new(bytes: Vec<u8>) -> Result<Self, String> {
        let undecodable = |why| format!("the image could not be decoded: {why}");
        let header = image::ImageReader::new(Cursor::new(&bytes)).with_guessed_format();
        let header = header.map_err(|why| undecodable(why.into()))?;
        let (width, height) = header.into_dimensions().map_err(undecodable)?;
        if u64::from(width) * u64::from(height) > MAX_DECODED_PIXELS {
            return Err(format!(
                "the image decodes to {width}x{height} pixels, over the {MAX_DECODED_PIXELS} \
                 pixel limit"
            ));
        }
        Ok(Self {
            bytes: bytes.into(),
            width,
            height,
            video: None,
            named: None,
        })
    }

    /// A video part.
    pub(crate) fn video(video: EncodedVideo) -> Self {
        Self {
            bytes: Arc::new([]),
            width: 0,
            height: 0,
            video: Some(video),
            named: None,
        }
    }

    /// An image or a video that is still to be brought in.
    pub(crate) fn named(named: Named) -> Self {
        Self {
            bytes: Arc::new([]),
            width: 0,
            height: 0,
            video: None,
            named: Some(named),
        }
    }

    pub(crate) fn is_video(&self) -> bool {
        let named = self.named.as_ref();
        self.video.is_some() || named.is_some_and(|named| named.kind == Kind::Video)
    }

    /// Decode it and cut it as `vision`'s tower takes it.
    fn read(&self, vision: &VisionServing, sizing: Sizing) -> Result<ReadImage, String> {
        let decoded = image::load_from_memory(&self.bytes)
            .map_err(|why| format!("the image could not be decoded: {why}"))?;
        let rgb = decoded.into_rgb8();
        let (width, height) = rgb.dimensions();
        let (images, most) = (&vision.images, vision.max_tokens);
        let image = match sizing {
            Sizing::Generation => images.preprocess(&rgb, width, height, most),
            Sizing::Decision => images.preprocess_for_decision(&rgb, width, height, most),
        }?;
        Ok(ReadImage {
            content_hash: content_hash(&image),
            image: Arc::new(image),
        })
    }
}

/// Every image of `images`, read: from before, or now and several at once. A
/// video has nothing here.
fn read_all(
    vision: &VisionServing,
    images: &[EncodedImage],
    sizing: Sizing,
) -> Vec<OnceLock<Result<ReadImage, String>>> {
    let started = Instant::now();
    let read: Vec<OnceLock<_>> = images.iter().map(|_| OnceLock::new()).collect();
    let key = |image: &EncodedImage| (sizing, Arc::clone(&image.bytes));
    let mut left = Vec::new();
    {
        let mut recent = vision.recent.lock().expect("no holder panics");
        for (at, image) in images.iter().enumerate() {
            if image.video.is_some() {
                continue;
            }
            match recent.get(&key(image)) {
                Some(known) => drop(read[at].set(Ok(known))),
                None => left.push(at),
            }
        }
    }
    let next = AtomicUsize::new(0);
    let work = || {
        while let Some(&at) = left.get(next.fetch_add(1, Ordering::Relaxed)) {
            // Each is one thread's.
            let _ = read[at].set(images[at].read(vision, sizing));
        }
    };
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        for _ in 1..left.len().min(cores).min(READERS) {
            scope.spawn(work);
        }
        work();
    });
    let mut recent = vision.recent.lock().expect("no holder panics");
    for &at in &left {
        if let Some(Ok(made)) = read[at].get() {
            let bytes = size_of_val(&*made.image.patches) + images[at].bytes.len();
            recent.keep(key(&images[at]), made.clone(), bytes);
        }
    }
    drop(recent);
    let stills = images.iter().filter(|image| image.video.is_none()).count();
    info!(
        "images: {stills} read in {} ms, {} of them from before",
        started.elapsed().as_millis(),
        stills - left.len()
    );
    read
}

/// Decode a base64 payload, as Anthropic's `source.data` carries it, to the
/// file it is of.
pub(crate) fn decode_base64_image(data: &str) -> Result<EncodedImage, String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data.trim())
        .map_err(|failure| format!("the image payload is not valid base64: {failure}"))?;
    EncodedImage::new(bytes)
}

/// Read an image URL: a `data:` URI, or one to be fetched.
pub(crate) fn decode_image_url(url: &str) -> Result<EncodedImage, String> {
    if let Some(named) = Named::by_url(url, Kind::Image) {
        return Ok(EncodedImage::named(named));
    }
    decode_base64_image(super::media::payload(url, Kind::Image)?)
}

/// The 400 a request with images gets on a server that has no vision tower.
pub(super) fn vision_disabled(dialect: Dialect) -> ApiError {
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

/// That nothing of `images` is a name alone. One that is was forgotten here,
/// and no caller can do anything about it.
fn brought_in(dialect: Dialect, images: &[EncodedImage]) -> Result<(), ApiError> {
    match images.iter().position(|image| image.named.is_some()) {
        None => Ok(()),
        Some(at) => Err(ApiError::internal(
            dialect,
            format!("image {at} was not brought in before its prompt was built"),
        )),
    }
}

/// Expand each `<|image_pad|>` token into one pad per merged patch and pair
/// it with its preprocessed image.
///
/// The rendered prompt carries exactly one pad per image (see
/// [`IMAGE_MARKER`]), in message order, so pads and `images` zip
/// positionally. A pad without an image means the caller typed the literal
/// marker into a message that also carries real images — refused, because
/// guessing which pad is decorative would misplace every span after it.
///
/// `sizing` says how large each is made. A refusal is a 400 naming the
/// image's index.
pub(crate) fn expand_images(
    vision: Option<&VisionServing>,
    dialect: Dialect,
    tokens: Vec<u32>,
    images: &[EncodedImage],
    sizing: Sizing,
) -> Result<(Vec<u32>, Vec<SequenceImage>), ApiError> {
    if images.is_empty() {
        return Ok((tokens, Vec::new()));
    }
    let Some(vision) = vision else {
        return Err(vision_disabled(dialect));
    };
    let video_markup = video_markup(vision, dialect, images)?;
    brought_in(dialect, images)?;
    let mut read = read_all(vision, images, sizing).into_iter();
    let mut expanded = Vec::with_capacity(tokens.len());
    let mut sequence_images = Vec::with_capacity(images.len());
    let mut next = 0usize;
    let mut tokens = tokens.into_iter().peekable();
    while let Some(token) = tokens.next() {
        let is_video = video_markup.is_some_and(|(markup, _)| token == markup.pad);
        if token != vision.image_pad && !is_video {
            expanded.push(token);
            continue;
        }
        let (Some(image), Some(read)) = (images.get(next), read.next()) else {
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
                let pairs = video::decode(input, clip, vision.max_tokens)
                    .map_err(|e| ApiError::bad_request(dialect, format!("video {next}: {e}")))?;
                next += 1;
                let after = tokens.peek().copied();
                let images = &mut sequence_images;
                if markup.expand(input, pairs, after, &mut expanded, images) {
                    tokens.next();
                }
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
        let ReadImage {
            image: preprocessed,
            content_hash,
        } = read
            .into_inner()
            .expect("every image was read")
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
            content_hash,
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
        sequence_images.push(SequenceImage::new(placement, preprocessed));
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

/// [`expand_images`] for a request that generates, off the threads that serve
/// connections. One without images does not leave them.
pub(crate) async fn expand(
    vision: Option<Arc<VisionServing>>,
    dialect: Dialect,
    tokens: Vec<u32>,
    images: Vec<EncodedImage>,
) -> Result<(Vec<u32>, Vec<SequenceImage>), ApiError> {
    if images.is_empty() {
        return Ok((tokens, Vec::new()));
    }
    let work = move || {
        let vision = vision.as_deref();
        expand_images(vision, dialect, tokens, &images, Sizing::Generation)
    };
    off_the_connections(dialect, work).await
}

/// Do `work` on a thread that may be kept busy.
pub(crate) async fn off_the_connections<T: Send + 'static>(
    dialect: Dialect,
    work: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    let done = tokio::task::spawn_blocking(work).await;
    done.unwrap_or_else(|why| {
        Err(ApiError::internal(
            dialect,
            format!("the images could not be read: {why}"),
        ))
    })
}

/// Refuse images this server's model does not take, whatever is in them.
pub(super) fn refuse_unseen(
    vision: Option<&VisionServing>,
    dialect: Dialect,
    images: &[EncodedImage],
) -> Result<(), ApiError> {
    match vision {
        _ if images.is_empty() => Ok(()),
        None => Err(vision_disabled(dialect)),
        Some(vision) => video_markup(vision, dialect, images).map(|_| ()),
    }
}

/// The video markup and encoder geometry of a request that carries a
/// video; `None` for one that carries none. A video on a tower that does
/// not take video is a 400.
fn video_markup<'a>(
    vision: &'a VisionServing,
    dialect: Dialect,
    images: &[EncodedImage],
) -> Result<Option<(&'a VideoMarkup, &'a dyn VideoInput)>, ApiError> {
    if !images.iter().any(EncodedImage::is_video) {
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

/// The token count [`expand_images`] would produce, without decoding any
/// pixels — what `count_tokens` prices a prompt with. A video is
/// probed (`ffprobe`), not decoded.
pub(crate) fn expanded_token_count(
    vision: Option<&VisionServing>,
    dialect: Dialect,
    token_count: usize,
    images: &[EncodedImage],
) -> Result<usize, ApiError> {
    if images.is_empty() {
        return Ok(token_count);
    }
    let Some(vision) = vision else {
        return Err(vision_disabled(dialect));
    };
    let video_markup = video_markup(vision, dialect, images)?;
    brought_in(dialect, images)?;
    let mut count = token_count;
    for (index, image) in images.iter().enumerate() {
        if let (Some(clip), Some((markup, input))) = (&image.video, video_markup) {
            let plan = video::Plan::of(input, clip, vision.max_tokens)
                .map_err(|e| ApiError::bad_request(dialect, format!("video {index}: {e}")))?;
            count += markup.tokens(input, &plan);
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
pub(crate) mod tests;
