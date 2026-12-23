//! One layer's keys and values, in either format, and their copies to host memory.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::attention::{KvFormat, KvFormats};
use llmcuda_model::config::{KvCacheType, ModelConfig};

use super::error::AttentionBlockError;
use crate::cache::snapshots::{HostKvPrefix, StateError};

/// One attention layer's key/value cache for one sequence.
///
/// This is the memory that makes decode cheaper than re-prefilling: without
/// it, emitting token `n` costs a pass over all `n` positions, and generation
/// is quadratic in the length of what it has already said.
///
/// # Why it is a plain slab and not the paged pool
///
/// `llmcuda-cache` owns a two-group pager built for many concurrent sequences
/// sharing a pool, and that is the right structure for the server. This type
/// is the single-sequence case, allocated once for `max_seq` positions and
/// filled in order. Wiring the pager to the device is milestone 07's job; a
/// contiguous cache is what lets the decode path be measured before that
/// lands, and the kernel's absolute-position indexing is the same either way.
///
/// # Size
///
/// `2 * kv_heads * head_dim * 2` bytes per position per layer at binary16 — 2 KiB for
/// Qwen3.6, whose 2 KV heads are the entire reason a 256-wide head dimension
/// is affordable. Ten attention layers of forty makes 40 KiB per token, so a
/// 32,768-token sequence costs 1.25 GiB. The other thirty layers are Gated
/// DeltaNet and carry a fixed-size recurrent state instead, which is what
/// [`GdnState`](crate::models::qwen35moe::block::gdn::GdnState) holds and why this model's cache does not grow the way a
/// forty-layer dense model's would.
///
/// Each half is binary16 or, for K2 with `--cache-type-k/-v q8_0`, q8_0 rows
/// (`KvFormat`): still a `u16` buffer, `row_words` words per position, so the
/// pointer plumbing is unchanged and only the kernels that know the format
/// read it.
pub struct KvCache {
    pub(crate) k: CudaSlice<u16>,
    pub(crate) v: CudaSlice<u16>,
    pub(super) formats: KvFormats,
    /// `u16` words one position occupies in each half.
    pub(super) k_row: usize,
    pub(super) v_row: usize,
    pub(crate) max_seq: usize,
}

/// The kernel crate's view of a model's cache formats.
pub fn kv_formats(config: &ModelConfig) -> KvFormats {
    let format = |t| match t {
        KvCacheType::F16 => KvFormat::F16,
        KvCacheType::Q8_0 => KvFormat::Q8_0,
    };
    KvFormats {
        k: format(config.kv_cache.k),
        v: format(config.kv_cache.v),
    }
}

impl KvCache {
    /// Allocate a zeroed cache for `max_seq` positions of one attention layer.
    ///
    /// Zeroed rather than uninitialised because the value is read back for
    /// positions the kernel is allowed to reach, and a NaN left in an
    /// unwritten slot would propagate through the softmax rather than being
    /// masked away.
    pub fn new(
        stream: &Arc<CudaStream>,
        config: &ModelConfig,
        max_seq: usize,
    ) -> Result<Self, AttentionBlockError> {
        let kv_dim = config.attention.kv_heads as usize * config.attention.head_dim as usize;
        Self::with_formats(stream, kv_dim, max_seq, kv_formats(config))
    }

    /// [`Self::new`] for a cache whose per-token width is not the target
    /// model's — the DFlash drafter's layers cache `8 heads × 128` where the
    /// target caches `2 × 256`.
    pub fn with_kv_dim(
        stream: &Arc<CudaStream>,
        kv_dim: usize,
        max_seq: usize,
    ) -> Result<Self, AttentionBlockError> {
        Self::with_formats(stream, kv_dim, max_seq, KvFormats::F16)
    }

    /// A cache of `max_seq` positions of `kv_dim` elements in `formats`.
    ///
    /// Zeroed in either format: a zero q8_0 code with a zero scale reads back
    /// as +0, the same value a zeroed binary16 slot holds.
    pub fn with_formats(
        stream: &Arc<CudaStream>,
        kv_dim: usize,
        max_seq: usize,
        formats: KvFormats,
    ) -> Result<Self, AttentionBlockError> {
        let (k_row, v_row) = (formats.k.row_words(kv_dim), formats.v.row_words(kv_dim));
        Ok(Self {
            k: Cuda::alloc_zeros::<u16>(stream, max_seq * k_row)?,
            v: Cuda::alloc_zeros::<u16>(stream, max_seq * v_row)?,
            formats,
            k_row,
            v_row,
            max_seq,
        })
    }

    /// The format each half is stored in.
    pub fn formats(&self) -> KvFormats {
        self.formats
    }

    /// `u16` words per position in the key and value halves.
    pub fn row_words(&self) -> (usize, usize) {
        (self.k_row, self.v_row)
    }

    /// Positions this cache can hold.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Device bytes held, both halves.
    ///
    /// binary16 by default, which is 20 KiB per token at Qwen3.6's geometry
    /// rather than 40 — 2.53 GiB at 131,072 positions instead of 5.06, and the
    /// dtype llama.cpp's cache uses. A q8_0 half is 17/32 of its binary16
    /// size; `ModelConfig::kv_cache_bytes_per_token` is the planner's side of
    /// the same arithmetic.
    pub fn bytes(&self) -> u64 {
        (self.max_seq * (self.k_row + self.v_row) * size_of::<u16>()) as u64
    }

    /// The cached keys, `[max_seq][kv_heads][head_dim]` at binary16 (or that
    /// row's q8_0 codes and scales), rotary already applied. Positions at or
    /// above the sequence length are zero.
    pub fn keys(&self) -> &CudaSlice<u16> {
        &self.k
    }

    /// The cached values, same layout, not normed and not rotated.
    pub fn values(&self) -> &CudaSlice<u16> {
        &self.v
    }

    /// Both cache halves mutably, for a caller appending through
    /// `AttentionKernels::append_kv` directly rather than through
    /// [`GatedAttentionBlock`] — the DFlash drafter, whose injection path
    /// writes projected context K/V here.
    pub(crate) fn kv_mut(&mut self) -> (&mut CudaSlice<u16>, &mut CudaSlice<u16>) {
        (&mut self.k, &mut self.v)
    }

    pub(crate) fn snapshot_range_into(
        &self,
        stream: &Arc<CudaStream>,
        start: usize,
        positions: usize,
        prefix: &mut HostKvPrefix,
    ) -> Result<(), StateError> {
        assert!(start <= positions);
        assert!(positions <= self.max_seq);
        for (device, host, row) in [
            (&self.k, &mut prefix.k, self.k_row),
            (&self.v, &mut prefix.v, self.v_row),
        ] {
            // Whole rows: a q8_0 position's codes and scales are contiguous.
            let (first, elements) = (start * row, (positions - start) * row);
            assert!(elements <= host.len());
            // A deferred copy: nothing here waits on the host. The buffer's
            // own record of it is what a later reader or restore waits on.
            Cuda::copy_to_pinned(stream, device, first, host.on_mut::<Cuda>()?, 0, elements)?;
        }
        Ok(())
    }

    pub(crate) fn restore_prefix(
        &mut self,
        stream: &Arc<CudaStream>,
        prefix: &HostKvPrefix,
        start: usize,
        positions: usize,
    ) -> Result<(), StateError> {
        assert!(start <= positions);
        assert!(positions <= self.max_seq);
        for (device, host, row) in [
            (&mut self.k, &prefix.k, self.k_row),
            (&mut self.v, &prefix.v, self.v_row),
        ] {
            let (first, elements) = (start * row, (positions - start) * row);
            assert!(elements <= host.len());
            // Capture initialized exactly this prefix. The host buffer
            // orders this read after that capture, including across
            // streams, and records it in turn.
            Cuda::copy_from_pinned(stream, host.on::<Cuda>()?, 0, device, first, elements)?;
        }
        Ok(())
    }
}
