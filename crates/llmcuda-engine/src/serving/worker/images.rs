//! A request's images, encoded before the request begins.
//!
//! An encode is some tenths of a second in which the card does nothing else,
//! and a request may bring dozens. Encoded as it is admitted they were one
//! pause for every other sequence on the card: 3.75 s for ten pictures of
//! 1920 × 1080 on `nemochonk`, whose sequences otherwise wait 14 ms. So one
//! image is encoded a step, the request waiting where it is, and what decodes
//! has its share of the time in between as it has beside a prompt.
//!
//! Only what the request will read is encoded: not an image that ends before
//! where it resumes. And one that was lately encoded is not encoded again:
//! a conversation whose kept sequence gave way to another's sends every
//! picture it ever had.

use std::sync::Arc;
use std::time::{Duration, Instant};

use llmcuda_model::DeviceBackend;
use llmcuda_sched::request::RequestId;
use tracing::info;

use super::host::{PendingSequence, Worker};
use crate::cache::Prompt;
use crate::image::recent::Recent;
use crate::image::{ImagePlacement, SequenceImage};
use crate::serving::runtime::RuntimeError;

/// Which image an encoder's rows are of, and which backend's encoder: two of
/// them agree to a tolerance and not to the bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct RowsOf {
    content: u64,
    grid: (u32, u32),
    video: bool,
    backend: DeviceBackend,
}

impl RowsOf {
    fn new(image: &SequenceImage, backend: DeviceBackend) -> Self {
        Self {
            content: image.placement.content_hash,
            grid: (image.placement.grid_h, image.placement.grid_w),
            video: image.video,
            backend,
        }
    }
}

/// The rows of images lately encoded, in host memory, for every worker of an
/// engine: each has the same model.
pub(crate) type RecentRows = parking_lot::Mutex<Recent<RowsOf, Arc<[f32]>>>;

/// How a request's images have fared.
#[derive(Debug, Clone, Copy)]
pub(super) struct Encoding {
    /// When the request came.
    came: Instant,
    /// Whether the runtime encodes what is left as it admits the request.
    at_admission: bool,
    encoded: usize,
    took: Duration,
    remembered: usize,
}

impl Encoding {
    pub(super) fn new() -> Self {
        Self {
            came: Instant::now(),
            at_admission: false,
            encoded: 0,
            took: Duration::ZERO,
            remembered: 0,
        }
    }

    /// Say what became of the `images` of request `id`, which has begun.
    /// `admitting` is what its admission took.
    pub(super) fn log(&self, id: RequestId, images: usize, admitting: Duration) {
        if images == 0 {
            return;
        }
        let (id, waited) = (id.0, self.came.elapsed().as_millis());
        if self.at_admission {
            let took = admitting.as_millis();
            info!("request {id}: images {images}, admitted in {took} ms; began after {waited} ms");
            return;
        }
        let (encoded, remembered) = (self.encoded, self.remembered);
        let resumed = images.saturating_sub(encoded + remembered);
        let took = self.took.as_millis();
        info!(
            "request {id}: images {images}, {encoded} encoded in {took} ms, {remembered} from \
             before, {resumed} already read; began after {waited} ms"
        );
    }
}

impl Worker {
    /// Keep the rows of what this worker encodes in `rows`, and look there
    /// first.
    pub(crate) fn share_image_rows(&mut self, rows: Arc<RecentRows>) {
        self.image_rows = rows;
    }

    /// Encode the next image that pending request `id` will read, and say how
    /// long that took; `None` if there is none left, and the request can
    /// begin.
    pub(super) fn encode_next(&mut self, id: RequestId) -> Result<Option<Duration>, RuntimeError> {
        let runtime = self.runtime.as_ref().ok_or(RuntimeError::RuntimeStopped)?;
        let pending = self.pending.get_mut(&id).expect("the caller saw it");
        let PendingSequence {
            request,
            prompt,
            images,
            snapshot,
            encoding,
            ..
        } = pending;
        if images.is_empty() || encoding.at_admission {
            return Ok(None);
        }
        // Asked every time: another request may have taken the kept sequence.
        let resumes = match (snapshot, runtime.kept_here()) {
            (Some(hold), _) => hold.snapshot().position(),
            (None, Some(kept)) => {
                let placements: Vec<ImagePlacement> = images.iter().map(|i| i.placement).collect();
                let asked = Prompt {
                    tokens: prompt,
                    images: &placements,
                    blocks: &[],
                };
                kept.held(asked, request.full_seq_len() as usize).resume
            }
            (None, None) => 0,
        };
        let backend = self.devices.first().backend;
        for image in images.iter_mut() {
            if image.rows.is_some() || !image.is_read_from(resumes) {
                continue;
            }
            let key = RowsOf::new(image, backend);
            if let Some(rows) = self.image_rows.lock().get(&key) {
                image.rows = Some(rows);
                encoding.remembered += 1;
                continue;
            }
            let started = Instant::now();
            let Some(rows) = runtime.encode_image(image.clone())? else {
                encoding.at_admission = true;
                return Ok(None);
            };
            // In a prompt they would leave it without a likeliest token.
            if !rows.iter().all(|value| value.is_finite()) {
                let why = "an image came out of it with values that are not numbers";
                return Err(RuntimeError::Vision(why.to_owned()));
            }
            let bytes = size_of_val(&*rows);
            self.image_rows.lock().keep(key, Arc::clone(&rows), bytes);
            image.rows = Some(rows);
            let took = started.elapsed();
            encoding.encoded += 1;
            encoding.took += took;
            return Ok(Some(took));
        }
        Ok(None)
    }
}
