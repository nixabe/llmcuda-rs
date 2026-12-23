//! Image rows and their positions in place of token embeddings.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;

use super::error::ForwardError;
use super::model::Forward;

impl Forward {
    /// Publish `(t, h, w)` rotary triples for the next (single-sequence,
    /// uncaptured) pass, which will rotate by them instead of the scalar.
    ///
    /// `triples` holds exactly `3 * tokens` values in token order. The flag
    /// sticks until [`Self::clear_mrope`], so a caller that publishes for an
    /// image chunk must clear before the next text chunk.
    pub fn publish_mrope(
        &mut self,
        stream: &Arc<CudaStream>,
        triples: &[i32],
    ) -> Result<(), ForwardError> {
        if triples.len() != 3 * self.tokens {
            return Err(ForwardError::WrongTokenCount {
                expected: 3 * self.tokens,
                got: triples.len(),
            });
        }
        Cuda::copy_from_host(stream, triples, &mut self.d_mrope, 0)?;
        self.mrope_active = true;
        Ok(())
    }

    /// Return the next pass to scalar rotary positions.
    pub fn clear_mrope(&mut self) {
        self.mrope_active = false;
    }

    /// Pre-allocate the image-row staging buffer (`tokens * hidden` f32).
    ///
    /// Called once at load when vision serving is enabled, per AGENTS.md
    /// rule 6 — [`Self::stage_image_rows`] on a pass without this is an
    /// error, never a lazy allocation.
    pub fn enable_image_injection(&mut self, stream: &Arc<CudaStream>) -> Result<(), ForwardError> {
        if self.image_stage.is_none() {
            self.image_stage = Some(Cuda::alloc_zeros::<f32>(stream, self.tokens * self.hidden)?);
        }
        Ok(())
    }

    /// Queue `n_rows` embedding rows for injection at chunk token
    /// `dst_token` on the next pass, copying them device-to-device from
    /// `src` starting at its row `src_row` (rows are `hidden` floats).
    ///
    /// The copy into staging happens now; the copy into the residual
    /// stream happens inside `body`, after the embedding gather
    /// has written the placeholder rows this replaces.
    pub fn stage_image_rows(
        &mut self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<f32>,
        src_row: usize,
        dst_token: usize,
        n_rows: usize,
    ) -> Result<(), ForwardError> {
        let stage = self
            .image_stage
            .as_mut()
            .ok_or(ForwardError::ImageInjectionNotEnabled)?;
        if dst_token + n_rows > self.tokens
            || self.stage_used + n_rows > self.tokens
            || (src_row + n_rows) * self.hidden > src.len()
        {
            return Err(ForwardError::WrongTokenCount {
                expected: self.tokens,
                got: dst_token + n_rows,
            });
        }
        let h = self.hidden;
        // SAFETY: both views are inside their buffers by the checks above.
        let src_view = unsafe {
            crate::device::cuda::viewslice::subslice(stream, src, src_row * h, n_rows * h)
        };
        let mut dst_view = unsafe {
            crate::device::cuda::viewslice::subslice(stream, stage, self.stage_used * h, n_rows * h)
        };
        Cuda::copy_all(stream, &*src_view, &mut *dst_view)?;
        self.staged_rows.push((dst_token, self.stage_used, n_rows));
        self.stage_used += n_rows;
        Ok(())
    }

    /// Drop any queued image rows without running them.
    pub fn clear_staged_image_rows(&mut self) {
        self.staged_rows.clear();
        self.stage_used = 0;
    }
}
