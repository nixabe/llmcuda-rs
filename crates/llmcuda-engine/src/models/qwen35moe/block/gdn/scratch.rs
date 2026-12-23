//! The buffers a pass works in, sized for its rows.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;

use super::error::GdnBlockError;
use super::state::GdnGeometry;

/// Scratch for one token count.
///
/// Sized to the live tokens rather than to a maximum, because
/// [`LayerOpsKernels`] checks `rows * width == len` exactly. Rebuilt only when
/// the token count changes.
pub(super) struct Scratch {
    pub(super) tokens: usize,
    pub(super) normed: CudaSlice<f32>,
    pub(super) qkv: CudaSlice<f32>,
    pub(super) conv_raw: CudaSlice<f32>,
    pub(super) conv_silu: CudaSlice<f32>,
    pub(super) q: CudaSlice<f32>,
    pub(super) k: CudaSlice<f32>,
    pub(super) v: CudaSlice<f32>,
    pub(super) z: CudaSlice<f32>,
    pub(super) alpha: CudaSlice<f32>,
    pub(super) beta_raw: CudaSlice<f32>,
    pub(super) a_softplus: CudaSlice<f32>,
    pub(super) log_decay: CudaSlice<f32>,
    pub(super) beta: CudaSlice<f32>,
    pub(super) core: CudaSlice<f32>,
    pub(super) core_norm: CudaSlice<f32>,
    pub(super) final_output: CudaSlice<f32>,
    pub(super) projected: CudaSlice<f32>,
}

impl Scratch {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        g: &GdnGeometry,
        tokens: usize,
    ) -> Result<Self, GdnBlockError> {
        let hidden = tokens * g.hidden;
        let conv = tokens * g.conv_dim();
        let heads = tokens * g.value_heads;
        let value = tokens * g.value_dim();
        // q and k are half the width of v: 16 query/key heads against 32 value
        // heads.
        let key = tokens * g.key_dim();
        Ok(Self {
            tokens,
            normed: Cuda::alloc_zeros::<f32>(stream, hidden)?,
            qkv: Cuda::alloc_zeros::<f32>(stream, conv)?,
            conv_raw: Cuda::alloc_zeros::<f32>(stream, conv)?,
            conv_silu: Cuda::alloc_zeros::<f32>(stream, conv)?,
            q: Cuda::alloc_zeros::<f32>(stream, key)?,
            k: Cuda::alloc_zeros::<f32>(stream, key)?,
            v: Cuda::alloc_zeros::<f32>(stream, value)?,
            z: Cuda::alloc_zeros::<f32>(stream, value)?,
            alpha: Cuda::alloc_zeros::<f32>(stream, heads)?,
            beta_raw: Cuda::alloc_zeros::<f32>(stream, heads)?,
            a_softplus: Cuda::alloc_zeros::<f32>(stream, heads)?,
            log_decay: Cuda::alloc_zeros::<f32>(stream, heads)?,
            beta: Cuda::alloc_zeros::<f32>(stream, heads)?,
            core: Cuda::alloc_zeros::<f32>(stream, value)?,
            core_norm: Cuda::alloc_zeros::<f32>(stream, value)?,
            final_output: Cuda::alloc_zeros::<f32>(stream, value)?,
            projected: Cuda::alloc_zeros::<f32>(stream, hidden)?,
        })
    }

    /// The first `tokens` rows of every buffer, as exact-length views: a
    /// shorter pass run through scratch built for a longer one, with every
    /// length check in the block still exact. Nothing is allocated or copied.
    ///
    /// # Safety
    ///
    /// `tokens <= self.tokens`, and the result must not outlive `self`. It
    /// comes back in a `ManuallyDrop` and must stay there: its slices do not
    /// own their memory, and dropping them would free `self`'s.
    pub(super) unsafe fn view(
        &self,
        stream: &Arc<CudaStream>,
        tokens: usize,
    ) -> std::mem::ManuallyDrop<Self> {
        let rows = |b: &CudaSlice<f32>| {
            let len = b.len() / self.tokens * tokens;
            // SAFETY: `len <= b.len()` by the caller's `tokens <= self.tokens`,
            // and the whole result is sealed in a `ManuallyDrop` below.
            std::mem::ManuallyDrop::into_inner(unsafe {
                crate::device::cuda::viewslice::subslice(stream, b, 0, len)
            })
        };
        std::mem::ManuallyDrop::new(Self {
            tokens,
            normed: rows(&self.normed),
            qkv: rows(&self.qkv),
            conv_raw: rows(&self.conv_raw),
            conv_silu: rows(&self.conv_silu),
            q: rows(&self.q),
            k: rows(&self.k),
            v: rows(&self.v),
            z: rows(&self.z),
            alpha: rows(&self.alpha),
            beta_raw: rows(&self.beta_raw),
            a_softplus: rows(&self.a_softplus),
            log_decay: rows(&self.log_decay),
            beta: rows(&self.beta),
            core: rows(&self.core),
            core_norm: rows(&self.core_norm),
            final_output: rows(&self.final_output),
            projected: rows(&self.projected),
        })
    }
}
