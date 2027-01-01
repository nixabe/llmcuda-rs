//! Rows of floats from one card to another that works on the same narrow pass.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::super::muse::Act22;
use super::kernels::NemoKernels;
use super::products::int;
use crate::comm::{WireIn, WireOut};
use crate::dev::{Cuda, CudaSlice, CudaStream};

impl NemoKernels {
    /// Leave the first `count` of `x` for the other card.
    ///
    /// # Safety
    /// The message is from this stream's card, and as long.
    pub unsafe fn leave(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        to: WireOut,
        count: usize,
    ) -> Result<(), InklingError> {
        need("rows left", x.len(), count)?;
        if count == 0 {
            return Ok(());
        }
        let count_i = count as i64;
        let mut l = Cuda::launch(stream, &self.leave);
        l.arg(x).value(&to).arg(&count_i);
        // SAFETY: a thread four elements below `count`, which `x` has; the
        // message is the caller's to vouch for.
        unsafe { l.launch(cfg((count.div_ceil(1024), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// Rows `[positions][k]` that the other card sends into the planes, as
    /// [`Self::quantize`] those of an array.
    ///
    /// # Safety
    /// The message is to this stream's card, and as long.
    pub unsafe fn take_planes(
        &self,
        stream: &Arc<CudaStream>,
        from: WireIn,
        planes: &mut Act22,
        positions: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        need("taken planes", planes.elements, positions * k)?;
        if !k.is_multiple_of(32) {
            return Err(InklingError::Shape("rows of whole blocks of 32"));
        }
        if positions == 0 {
            return Ok(());
        }
        let k_i = int(k)?;
        let mut l = Cuda::launch(stream, &self.take_planes);
        l.value(&from)
            .arg(&planes.hi)
            .arg(&planes.mid)
            .arg(&planes.lo)
            .arg(&planes.d)
            .arg(&planes.sum)
            .arg(&k_i);
        // SAFETY: a warp a block of 32 below `k`, a row of blocks a row, the
        // planes' lengths checked above; the message is the caller's to
        // vouch for.
        unsafe { l.launch(cfg((k.div_ceil(256), positions, 1), 256, 0)) }?;
        Ok(())
    }
}
