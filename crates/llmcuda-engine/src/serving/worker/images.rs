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
//! where it resumes.

use std::time::{Duration, Instant};

use llmcuda_sched::request::RequestId;
use tracing::info;

use super::host::{PendingSequence, Worker};
use crate::cache::Prompt;
use crate::image::ImagePlacement;
use crate::serving::runtime::RuntimeError;

/// How a request's images have fared.
#[derive(Debug, Clone, Copy)]
pub(super) struct Encoding {
    /// When the request came.
    came: Instant,
    /// Whether the runtime encodes what is left as it admits the request.
    at_admission: bool,
    encoded: usize,
    took: Duration,
}

impl Encoding {
    pub(super) fn new() -> Self {
        Self {
            came: Instant::now(),
            at_admission: false,
            encoded: 0,
            took: Duration::ZERO,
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
        let encoded = self.encoded;
        let resumed = images.saturating_sub(encoded);
        let took = self.took.as_millis();
        info!(
            "request {id}: images {images}, {encoded} encoded in {took} ms, {resumed} already \
             read; began after {waited} ms"
        );
    }
}

impl Worker {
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
        for image in images.iter_mut() {
            if image.rows.is_some() || !image.is_read_from(resumes) {
                continue;
            }
            let started = Instant::now();
            let Some(rows) = runtime.encode_image(image.clone())? else {
                encoding.at_admission = true;
                return Ok(None);
            };
            image.rows = Some(rows);
            let took = started.elapsed();
            encoding.encoded += 1;
            encoding.took += took;
            return Ok(Some(took));
        }
        Ok(None)
    }
}
