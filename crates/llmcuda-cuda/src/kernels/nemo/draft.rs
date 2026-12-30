//! What the MTP block needs beside the layers' own kernels.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::kernels::NemoKernels;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// Logits a [`SurePart`] is of. Mirrors `NEMO_SURE_PART`.
pub const SURE_PART: usize = 2048;

/// Of some of a row's logits: the bits of the largest, its place in the row,
/// and the bits of the sum of `exp(logit - largest)`; and nothing. Mirrors
/// `NemoSure`.
pub type SurePart = [u32; 4];

/// The likeliest token of a row, the first among equals, and its share of
/// the row's softmax, from the row's parts.
pub fn surest(parts: &[SurePart]) -> (u32, f32) {
    let float = |bits| f64::from(f32::from_bits(bits));
    let mut best = (f64::NEG_INFINITY, 0);
    for &[most, at, ..] in parts {
        if float(most) > best.0 {
            best = (float(most), at);
        }
    }
    let share = |&[most, _, sum, _]: &SurePart| (float(most) - best.0).exp() * float(sum);
    let total: f64 = parts.iter().map(share).sum();
    (best.1, (1.0 / total) as f32)
}

impl NemoKernels {
    /// The two inputs of `rows` rows of the MTP block as streams `h`
    /// `[rows][3][n]`: the embeddings `x` `[rows][n]`, then the trunk's rows
    /// one position before each, then zeros. Of the trunk's, `trunk` has some
    /// buffers' first ones, so many of each, one buffer's after another's.
    #[allow(clippy::too_many_arguments)]
    pub fn pair(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        trunk: &[(&CudaSlice<f32>, usize)],
        h: &mut CudaSlice<f32>,
        rows: usize,
        n: usize,
    ) -> Result<(), InklingError> {
        need("pair x", x.len(), rows * n)?;
        need("pair h", h.len(), 3 * rows * n)?;
        if trunk.iter().map(|of| of.1).sum::<usize>() != rows {
            return Err(InklingError::Shape("a row of the trunk for each token"));
        }
        let (x, h) = (Cuda::address(x, stream), Cuda::address(&*h, stream));
        let (mut from, n_i) = (0, n as i32);
        for &(of, count) in trunk.iter().filter(|of| of.1 > 0) {
            need("pair trunk", of.len(), count * n)?;
            let x = x.element::<f32>(from * n).raw();
            let h = h.element::<f32>(3 * from * n).raw();
            let count_i = count as i64;
            let mut l = Cuda::launch(stream, &self.pair);
            l.arg(&x).arg(of).arg(&h).arg(&count_i).arg(&n_i);
            // SAFETY: a thread an element below `count * n`; `x` and `h` have
            // as many behind the rows before, all lengths checked above, and
            // are borrowed until the launch is on `stream`, which orders it.
            unsafe { l.launch(cfg(((count * n).div_ceil(256), 1, 1), 256, 0)) }?;
            from += count;
        }
        Ok(())
    }

    /// The parts [`surest`] reads of each of `rows` rows of `logits`
    /// `[rows][n]`, `n.div_ceil(SURE_PART)` a row, into `out`.
    pub fn sure(
        &self,
        stream: &Arc<CudaStream>,
        logits: &CudaSlice<f32>,
        out: &mut CudaSlice<u32>,
        rows: usize,
        n: usize,
    ) -> Result<(), InklingError> {
        let parts = rows * n.div_ceil(SURE_PART);
        need("sure logits", logits.len(), rows * n)?;
        need("sure out", out.len(), 4 * parts)?;
        if parts == 0 {
            return Ok(());
        }
        let n_i = n as i32;
        let mut l = Cuda::launch(stream, &self.sure);
        l.arg(logits).arg(&mut *out).arg(&n_i);
        // SAFETY: a block a part of the rows, reading its own logits and
        // writing its four words, inside the lengths checked above.
        unsafe { l.launch(cfg((parts, 1, 1), 256, 0)) }?;
        Ok(())
    }
}
