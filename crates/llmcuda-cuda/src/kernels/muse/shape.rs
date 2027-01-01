//! What a launch is told: shapes, weights, and the activation formats.

use std::sync::Arc;

use llmcuda_backend::{Backend, PushArg};

use super::super::inkling::{InklingError, need};
use super::attention::PREFILL_HEADS;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// Bytes of shared memory the product stages a row of activations in.
/// Mirrors `muse_mma_stage_bytes`.
pub(super) const MMA_STAGE_ROW: usize = 3 * 288 + 64;

/// Activations as [`MuseKernels::gemv`](super::kernels::MuseKernels::gemv) reads them: 22-bit integers in
/// three byte planes, and each block of 32's scale and scaled sum.
pub struct Act22 {
    pub(in crate::kernels) hi: CudaSlice<u8>,
    pub(in crate::kernels) mid: CudaSlice<u8>,
    pub(in crate::kernels) lo: CudaSlice<u8>,
    pub(in crate::kernels) d: CudaSlice<f32>,
    pub(in crate::kernels) sum: CudaSlice<f32>,
    pub(in crate::kernels) elements: usize,
}

impl Act22 {
    /// Its planes from the high one, its scales and its sums, on the device:
    /// `MUSE_Q22_PARAMS`' order.
    pub(in crate::kernels) fn addresses(&self, stream: &Arc<CudaStream>) -> [u64; 5] {
        let planes = [&self.hi, &self.mid, &self.lo].map(|p| Cuda::address(p, stream).raw());
        let [d, sum] = [&self.d, &self.sum].map(|p| Cuda::address(p, stream).raw());
        [planes[0], planes[1], planes[2], d, sum]
    }

    /// Room for `elements` activations, a multiple of 32.
    pub fn new(stream: &Arc<CudaStream>, elements: usize) -> Result<Self, InklingError> {
        let blocks = elements.div_ceil(32);
        let n = blocks * 32;
        Ok(Self {
            hi: Cuda::alloc_zeros::<u8>(stream, n.max(1))?,
            mid: Cuda::alloc_zeros::<u8>(stream, n.max(1))?,
            lo: Cuda::alloc_zeros::<u8>(stream, n.max(1))?,
            d: Cuda::alloc_zeros::<f32>(stream, blocks.max(1))?,
            sum: Cuda::alloc_zeros::<f32>(stream, blocks.max(1))?,
            elements: n,
        })
    }

    /// The first `elements` activations, from the device: what a test
    /// compares with `llmcuda_kernels::muse::quantize22`.
    pub fn download(
        &self,
        stream: &Arc<CudaStream>,
        elements: usize,
    ) -> Result<Act22Host, InklingError> {
        need("planes", self.elements, elements)?;
        let blocks = elements.div_ceil(32);
        let mut hi = vec![0u8; elements];
        let mut mid = vec![0u8; elements];
        let mut lo = vec![0u8; elements];
        let mut d = vec![0.0f32; blocks];
        let mut sum = vec![0.0f32; blocks];
        Cuda::copy_to_host(stream, &self.hi, 0, &mut hi)?;
        Cuda::copy_to_host(stream, &self.mid, 0, &mut mid)?;
        Cuda::copy_to_host(stream, &self.lo, 0, &mut lo)?;
        Cuda::copy_to_host(stream, &self.d, 0, &mut d)?;
        Cuda::copy_to_host(stream, &self.sum, 0, &mut sum)?;
        Ok(Act22Host {
            hi: hi.into_iter().map(|b| b as i8).collect(),
            mid,
            lo,
            d,
            sum,
        })
    }
}

/// [`Act22`] on the host, as [`Act22::download`] returns it.
#[derive(Debug, Clone, PartialEq)]
pub struct Act22Host {
    pub hi: Vec<i8>,
    pub mid: Vec<u8>,
    pub lo: Vec<u8>,
    pub d: Vec<f32>,
    pub sum: Vec<f32>,
}

/// Where the fused attention projection's output keeps each part: a row of
/// `stride` floats with queries at `q`, keys at `k`, values at `v`.
#[derive(Debug, Clone, Copy)]
pub struct QkvLayout {
    /// Floats a row.
    pub stride: usize,
    /// First query float.
    pub q: usize,
    /// First key float.
    pub k: usize,
    /// First value float.
    pub v: usize,
}

/// A head-norm, rotation and cache-append launch's geometry.
#[derive(Debug, Clone, Copy)]
pub struct QkShape {
    /// Query heads.
    pub q_heads: usize,
    /// KV heads.
    pub kv_heads: usize,
    /// Rotate (a sliding layer) or not.
    pub rope: bool,
    /// Rotary base.
    pub base: f32,
    /// Head-norm epsilon.
    pub eps: f32,
    /// Slot mask of the layer's caches: ring rows - 1, or -1.
    pub mask: i32,
}

/// Attention geometry shared by the prefill and decode launches.
#[derive(Debug, Clone, Copy)]
pub struct AttnShape {
    /// Query heads.
    pub q_heads: usize,
    /// KV heads.
    pub kv_heads: usize,
    /// Sliding window in keys, 0 for none.
    pub window: usize,
    /// Slot mask of the caches: ring rows - 1, or -1.
    pub mask: i32,
    /// Score scale.
    pub scale: f32,
}

impl AttnShape {
    pub(super) fn check(&self) -> Result<(), InklingError> {
        if self.kv_heads == 0
            || !self.q_heads.is_multiple_of(self.kv_heads)
            || !self.q_heads.is_multiple_of(PREFILL_HEADS)
            || !(self.q_heads / self.kv_heads).is_multiple_of(PREFILL_HEADS)
        {
            return Err(InklingError::Shape(
                "query heads in whole groups of eight a KV head",
            ));
        }
        Ok(())
    }
}

/// The output gate the attention epilogue applies: `sigmoid` of the fused
/// projection's gate part, `[rows][stride]` floats from `offset`.
pub struct Gate<'a> {
    /// The projection output.
    pub buf: &'a CudaSlice<f32>,
    /// Floats a row.
    pub stride: usize,
    /// First gate float of a row.
    pub offset: usize,
}

/// A matrix the decode and verify products and [`MuseKernels::half`](super::kernels::MuseKernels::half) take,
/// by format. A bare byte slice is a Q4_K matrix.
#[derive(Debug, Clone, Copy)]
pub enum MuseWeight<'a> {
    /// Q4_K `[rows][k]`, the file's layout (144 bytes per 256 weights).
    Q4K(&'a CudaSlice<u8>),
    /// IQ4_XS `[rows][k]` (136 bytes per 256 weights) with each
    /// sub-block's indices in sequence order
    /// ([`super::super::hgemm::iq4xs_sequential`]).
    Iq4Xs(&'a CudaSlice<u8>),
}

impl<'a> From<&'a CudaSlice<u8>> for MuseWeight<'a> {
    fn from(bytes: &'a CudaSlice<u8>) -> Self {
        Self::Q4K(bytes)
    }
}

/// Where a kernel set that comes by format has Q4_K's and IQ4_XS's.
const Q4K: usize = 0;
pub(super) const IQ4: usize = 1;

impl<'a> MuseWeight<'a> {
    /// The bytes, the format and a superblock's bytes.
    pub(super) fn parts(self) -> (&'a CudaSlice<u8>, usize, usize) {
        match self {
            Self::Q4K(b) => (b, Q4K, 144),
            Self::Iq4Xs(b) => (b, IQ4, super::super::hgemm::IQ4_XS_BYTES),
        }
    }
}

pub(super) fn opt_out<'a, T>(o: &'a Option<&mut CudaSlice<T>>, null: &'a u64) -> OptArg<'a, T> {
    match o {
        Some(s) => OptArg::Buf(s),
        None => OptArg::Null(null),
    }
}

pub(super) enum OptArg<'a, T> {
    Buf(&'a CudaSlice<T>),
    Null(&'a u64),
}

/// The GEMV's planes as a producer's five arguments, or five nulls.
pub(in crate::kernels) fn push_planes<'a>(
    l: &mut crate::backend::CudaLaunch<'a>,
    q: &'a Option<&mut Act22>,
    null: &'a u64,
) {
    match q {
        Some(a) => {
            l.arg(&a.hi).arg(&a.mid).arg(&a.lo).arg(&a.d).arg(&a.sum);
        }
        None => {
            for _ in 0..5 {
                l.arg(null);
            }
        }
    }
}

/// Room in `q` for `elements` activations of rows `k` wide: `k` a multiple
/// of 32, so a warp of a producer is a block of the planes.
pub(in crate::kernels) fn need_planes(
    q: &Option<&mut Act22>,
    elements: usize,
    k: usize,
) -> Result<(), InklingError> {
    if let Some(a) = q {
        if !k.is_multiple_of(32) {
            return Err(InklingError::Shape("planes for rows a multiple of 32 wide"));
        }
        need("planes", a.elements, elements)?;
    }
    Ok(())
}

pub(super) fn push<'a, T>(l: &mut crate::backend::CudaLaunch<'a>, a: OptArg<'a, T>) {
    match a {
        OptArg::Buf(b) => {
            l.arg(b);
        }
        OptArg::Null(n) => {
            l.arg(n);
        }
    }
}
