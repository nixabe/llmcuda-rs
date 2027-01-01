//! What is read of a matrix's blocks as numbers: a token's embedding, and
//! rows in binary16.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::kernels::{MAX_ROW, MuseKernels, ROW_THREADS};
use super::shape::MuseWeight;
use crate::dev::{Cuda, CudaSlice, CudaStream};

impl MuseKernels {
    /// `h[r] = rms_norm(dequantize(table[tokens[r]]), eps)` with no weight:
    /// the embedding lookup and its norm. `table` is Q4_K `[vocab][n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn embed(
        &self,
        stream: &Arc<CudaStream>,
        table: &CudaSlice<u8>,
        tokens: &CudaSlice<i32>,
        h: &mut CudaSlice<f32>,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), InklingError> {
        if !n.is_multiple_of(256) || n > MAX_ROW {
            return Err(InklingError::Shape("an embedding row of whole Q4_K blocks"));
        }
        need("embed tokens", tokens.len(), rows)?;
        need("embed h", h.len(), rows * n)?;
        if rows == 0 {
            return Ok(());
        }
        let (n_i, eps_f) = (n as i32, eps);
        let mut l = Cuda::launch(stream, &self.embed);
        l.arg(table).arg(tokens).arg(&mut *h).arg(&n_i).arg(&eps_f);
        // SAFETY: a block a row below `rows`; it reads the table row of its
        // token, which the caller keeps inside the vocabulary (the table's
        // length is the vocabulary's rows), and writes its row of `h`.
        unsafe { l.launch(cfg((rows, 1, 1), ROW_THREADS, 0)) }?;
        Ok(())
    }

    /// `out[r] = dequantize(table[tokens[r]])` for `rows` rows, `table` Q4_K
    /// `[vocab][n]`: the embedding as the table has it, to the bits of
    /// `llmcuda_kernels::quant::dequantize_q4_k`.
    ///
    /// # Safety
    /// `tokens` (on the device) must be rows of the table.
    pub unsafe fn gather(
        &self,
        stream: &Arc<CudaStream>,
        table: &CudaSlice<u8>,
        tokens: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        n: usize,
    ) -> Result<(), InklingError> {
        if !n.is_multiple_of(256) {
            return Err(InklingError::Shape("an embedding row of whole Q4_K blocks"));
        }
        need("gather tokens", tokens.len(), rows)?;
        need("gather out", out.len(), rows * n)?;
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let n_i = n as i32;
        let mut l = Cuda::launch(stream, &self.gather);
        l.arg(table).arg(tokens).arg(&mut *out).arg(&n_i);
        // SAFETY: a thread an element of a row below `rows`, which it writes
        // inside the length checked above from the row of the table its
        // token is, as the caller vouches.
        unsafe { l.launch(cfg((n / 256, rows, 1), 256, 0)) }?;
        Ok(())
    }

    /// Rows `row0 .. row0 + n_rows` of a matrix `w` `[..][k]` as binary16
    /// `out` `[n_rows][k]`: the values the tensor-core GEMM (`hgemm`)
    /// stages them as, for a library GEMM to contract. `k` is a multiple
    /// of 256.
    #[allow(clippy::too_many_arguments)]
    pub fn half<'a>(
        &self,
        stream: &Arc<CudaStream>,
        w: impl Into<MuseWeight<'a>>,
        row0: usize,
        out: &mut CudaSlice<u16>,
        n_rows: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        let (w, format, block) = w.into().parts();
        if !k.is_multiple_of(256) {
            return Err(InklingError::Shape("a row of whole superblocks"));
        }
        need("half w", w.len(), (row0 + n_rows) * k / 256 * block)?;
        need("half out", out.len(), n_rows * k)?;
        let subblocks = n_rows * k / 32;
        if subblocks == 0 {
            return Ok(());
        }
        let (row0_i, sub_i, k_i) = (row0 as i64, subblocks as i64, k as i32);
        let mut l = Cuda::launch(stream, &self.half[format]);
        l.arg(w).arg(&mut *out).arg(&row0_i).arg(&sub_i).arg(&k_i);
        // SAFETY: a thread a sub-block below `subblocks`, each reading its
        // superblock of rows `row0 ..` and writing its 32 outputs, inside the
        // lengths checked above.
        unsafe { l.launch(cfg((subblocks.div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }
}
