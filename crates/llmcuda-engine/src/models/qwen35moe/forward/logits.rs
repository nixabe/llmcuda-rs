//! The head's output: read back, or its argmax taken on the device.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DriverError};
use llmcuda_backend::Backend;
use llmcuda_cuda::kernels::lm_head::HeadTensor;
use llmcuda_cuda::{Cuda, CudaHostBuffer};

use super::error::ForwardError;
use super::model::Forward;

/// One vocabulary row of logits on the host, in page-locked memory.
///
/// A sampled or grammar-masked token needs its whole logits row on the host:
/// 993 KiB per sequence per token. Into pageable memory the driver stages
/// that copy through a buffer of its own; page-locked, it lands directly.
/// Allocated once, when the runtime is built, and reused for every row.
#[derive(Default)]
pub struct HostLogits {
    row: Option<CudaHostBuffer<f32>>,
}

impl HostLogits {
    /// A buffer for rows of `vocab` logits.
    pub fn new(stream: &Arc<CudaStream>, vocab: usize) -> Result<Self, DriverError> {
        // SAFETY: only ever read after a device copy has filled every
        // element — `Self::row` hands the buffer to that copy and nothing
        // else writes or reads it first.
        let row = unsafe { Cuda::alloc_host::<f32>(Cuda::stream_device(stream), vocab)? };
        Ok(Self { row: Some(row) })
    }

    /// The buffer to copy a `vocab`-wide row into, allocating it if this is
    /// a default value or was sized for another vocabulary. A serving
    /// runtime builds it with [`Self::new`], so that branch is a test's.
    fn row(
        &mut self,
        stream: &Arc<CudaStream>,
        vocab: usize,
    ) -> Result<&mut CudaHostBuffer<f32>, DriverError> {
        if self
            .row
            .as_ref()
            .is_none_or(|row| Cuda::host_len(row) != vocab)
        {
            *self = Self::new(stream, vocab)?;
        }
        Ok(self.row.as_mut().expect("allocated above"))
    }

    /// The row last copied in; empty before the first copy.
    pub fn as_mut_slice(&mut self) -> Result<&mut [f32], DriverError> {
        match self.row.as_mut() {
            Some(row) => Cuda::host_slice_mut(row),
            None => Ok(&mut []),
        }
    }
}

impl Forward {
    /// `h_nextn`: the final output norm over **all** positions.
    pub fn final_norm(&self) -> &CudaSlice<f32> {
        &self.final_norm
    }

    /// The untied output embedding as the file stores it — what a decision
    /// head gathers its lexical option vectors from.
    pub fn lm_head_tensor(&self) -> HeadTensor<'_> {
        HeadTensor {
            bytes: &self.w_lm_head,
            format: self.lm_head_format,
        }
    }

    /// `result_output`: the logits for the last position, `[vocab]`.
    pub fn logits(&self) -> &CudaSlice<f32> {
        &self.logits
    }

    /// `[tokens][vocab]` logits from the last [`Self::run_batch_decode`], one
    /// row per sequence in that call's `states` order. `None` until
    /// [`Self::enable_batch_decode`] has been called.
    pub fn batch_logits(&self) -> Option<&CudaSlice<f32>> {
        self.batch_logits.as_ref()
    }

    /// Greedy sampling: the id of the largest logit, ties to the lower id.
    ///
    /// Synchronizes the stream, because the caller needs the token before it
    /// can decide what to feed back in — the round-trip is unavoidable in an
    /// autoregressive loop. What is avoidable is its *width*: reducing on the
    /// device makes the transfer four bytes instead of the 993 KiB a
    /// 248,320-entry logit vector occupies, and it moves the scan itself off
    /// a single CPU core. That was worth about 4% of a decode step.
    ///
    /// The tie-break matches `llmcuda_kernels::gemv::argmax` exactly, which is
    /// what `tests/lm_head_differential.rs` asserts. A near-tie between two
    /// logits is the one place a kernel can be well inside every tolerance
    /// and still emit a different token.
    pub fn sample_argmax(&mut self, stream: &Arc<CudaStream>) -> Result<i32, ForwardError> {
        self.launch_argmax(stream)?;
        self.read_sampled(stream)
    }

    /// The two argmax kernels, without the read-back.
    ///
    /// Separate from [`Self::read_sampled`] so the reduction can live inside a
    /// captured step while the four-byte transfer, which needs host memory and
    /// a synchronize, stays outside it.
    pub(super) fn launch_argmax(&mut self, stream: &Arc<CudaStream>) -> Result<(), ForwardError> {
        let vocab = self.vocab;
        self.lm_head.argmax(
            stream,
            &self.logits,
            vocab,
            &mut self.argmax_values,
            &mut self.argmax_indices,
            &mut self.argmax_out,
        )?;
        Ok(())
    }

    /// Read the token id the last [`Self::launch_argmax`] chose.
    ///
    /// Synchronizes: an autoregressive step is not finished until the host
    /// knows what to feed back in.
    pub(super) fn read_sampled(&self, stream: &Arc<CudaStream>) -> Result<i32, ForwardError> {
        let host = Cuda::download(stream, &self.argmax_out)?;
        Cuda::synchronize(stream)?;
        Ok(host[0])
    }

    /// Copy the last position's logits to `host`, for host-side sampling.
    ///
    /// Synchronizes, exactly as [`Self::sample_argmax`] does and for the same
    /// reason: the caller is about to choose the next token from these
    /// values. `host` is caller-owned so a serving runtime can pre-allocate
    /// it once and reuse it (AGENTS.md rule 6).
    pub fn read_logits_into(
        &self,
        stream: &Arc<CudaStream>,
        host: &mut HostLogits,
    ) -> Result<(), ForwardError> {
        Cuda::copy_to_pinned(
            stream,
            &self.logits,
            0,
            host.row(stream, self.vocab)?,
            0,
            self.vocab,
        )?;
        Cuda::synchronize(stream)?;
        Ok(())
    }

    /// Copy one sequence's logits row from the last batched decode step to
    /// `host`, for host-side sampling.
    ///
    /// `row` indexes the `states` order of that step. The batched step's
    /// argmax has already run on the device by the time a caller wants this,
    /// so reading the row is purely additive: the greedy path is untouched
    /// and pays nothing.
    pub fn read_batch_logits_row_into(
        &self,
        stream: &Arc<CudaStream>,
        row: usize,
        host: &mut HostLogits,
    ) -> Result<(), ForwardError> {
        let logits = self
            .batch_logits
            .as_ref()
            .ok_or(ForwardError::BatchDecodeNotEnabled)?;
        if row >= self.tokens {
            return Err(ForwardError::BatchWidth {
                expected: self.tokens,
                got: row,
                what: "logits row",
            });
        }
        let vocab = self.vocab;
        // SAFETY: `row < self.tokens` and `batch_logits` is
        // `self.tokens * vocab` elements, allocated by `enable_batch_decode`,
        // so the view is in bounds and outlived by the buffer.
        Cuda::copy_to_pinned(
            stream,
            logits,
            row * vocab,
            host.row(stream, vocab)?,
            0,
            vocab,
        )?;
        Cuda::synchronize(stream)?;
        Ok(())
    }
}
