//! Gated Attention (flash-attention style) on sm_75.
//!
//! Ten of Qwen3.6's forty layers plus the MTP head. Geometry is 16 query heads
//! against 2 KV heads (GQA ratio 8), head dimension 256, partial rotary over
//! the leading 64 dimensions, binary16 K/V cache. The reference is
//! `llmcuda_kernels::attention::causal_attention_streaming`.
//!
//! # The kernel set, and what selects it
//!
//! | Shape | Kernel | Why this one |
//! | --- | --- | --- |
//! | prefill, `n_query >= 16` | `attn_flash_causal_mma` | `m16n8k8` tensor cores, fp32 accumulate; eight query heads share one staged K/V tile |
//! | prefill, narrower | `attn_flash_causal_gqa` | same GQA-shared staging, scalar fp32 |
//! | prefill, one row | `attn_flash_causal_t1` | no query tile to amortize |
//! | decode, depth >= 16,384 | `attn_flash_decode_mma` | tiled softmax on the tensor cores; wins only where the per-key loop dominates |
//! | decode, shallower | `attn_flash_decode_warp` + `_combine` | per-key online softmax, key axis split 96 ways |
//!
//! [`AttentionKernels::uses_tensor_cores`] and `active_decode_mma` are the
//! dispatch rules, exposed so a differential test picks its tolerance from the
//! kernel that will actually run rather than from a hardcoded copy of the rule.
//!
//! # Invariants a change here must not break
//!
//! **The packed query/gate layout.** `blk.N.attn_q.weight` is `[2048, 8192]`
//! and interleaves the query and its output gate *per head*:
//! `[q_h0, gate_h0, q_h1, gate_h1, ...]`. Confirmed against upstream's
//! `ggml_view_3d(.., stride = head_dim*2, ..)` in `src/models/qwen35moe.cpp`,
//! not inferred from the dimensions. Splitting the tensor into two contiguous
//! halves is arithmetically valid, produces plausible activations, and is a
//! different model — query heads 8..15 would be fed the gates of heads 0..7.
//! [`attn_packed_query_offset`] / [`attn_packed_gate_offset`] state it once so
//! the host and the kernel cannot drift.
//!
//! **The gate is deinterleaved here and applied elsewhere.** There is no CPU
//! reference for the gating nonlinearity in `llmcuda-kernels`, so applying it
//! here would put arithmetic in this module that the differential harness
//! cannot check.
//!
//! **Causal bound.** Query row `i` sits at absolute position `key_offset + i`
//! and attends to `key_offset + i + 1` keys. `key_offset` is a *device*
//! scalar, which is what lets one decode step be recorded as a CUDA graph and
//! replayed at every later position, and what makes chunked prefill and decode
//! the same kernel. The bound appears exactly once, as the loop limit
//! `n_visible`, so there is no separate mask to get off by one against.
//!
//! **`ATTN_MAXD` bounds head_dim at 256.** The query tile lives in registers
//! only while every index folds to a constant, so wider head dimensions are
//! rejected at construction rather than silently spilled to local memory.
//!
//! **Softmax reductions stay serial and ascending within a row.** The
//! normalizer is a floating-point sum; a warp butterfly would reassociate it,
//! and the differential test gates on that exactness.
//!
//! **The decode split count is a numerics parameter, not a scheduling one.**
//! Each split reduces its own key range, so widening the splits lengthens that
//! reduction: 96 passes the deep-window 1e-5 gate and 48 does not. The *block*
//! count is the scheduling knob and is free — blocks grid-stride the splits,
//! so no reduction boundary moves and the partials are bit-identical at any
//! block count.
//!
//! Where the time actually goes, and the levers that were tried and rejected
//! on this kernel family, are in `docs/BENCHMARKS.md`.

use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use std::sync::Arc;

mod build;
mod decode;
mod kv;
mod policy;
mod prefill;
mod rope;
#[cfg(test)]
mod tests;

/// Offset of query head `head`'s slice within one token's packed
/// `attn_q.weight` row.
///
/// The row is `[q_h0, gate_h0, q_h1, gate_h1, ...]`, so the per-head stride is
/// `2 * head_dim` and the query is the first slice of each pair. A halves
/// split would compute `head * head_dim` instead, which is the same value only
/// for head 0.
pub const fn attn_packed_query_offset(head: usize, head_dim: usize) -> usize {
    2 * head * head_dim
}

/// Offset of query head `head`'s **output gate** slice within one token's
/// packed `attn_q.weight` row. See [`attn_packed_query_offset`].
pub const fn attn_packed_gate_offset(head: usize, head_dim: usize) -> usize {
    (2 * head + 1) * head_dim
}

/// Keys one warp scores between barriers in the flash kernel.
///
/// Mirrors `ATTN_KT`. The block rescales its running softmax once per
/// `n_warps * KEYS_PER_WARP` keys, so this trades a little shared memory and a
/// longer serial sweep per trip against a quarter of the barriers.
const KEYS_PER_WARP: usize = 4;

/// Query rows one block carries. Mirrors `ATTN_QT`.
///
/// The product `QUERY_TILE * KEYS_PER_WARP` must be 32, which is what makes
/// `QUERY_TILE * keys_per_tile()` equal the block width at every head
/// dimension: `head_dim/32` warps times `KEYS_PER_WARP` keys times
/// `QUERY_TILE` rows is `head_dim` threads exactly.
const QUERY_TILE: usize = 8;

/// Tokens one rotary block carries: the tile `attn_rope_partial_neox` walks.
///
/// The rotary frequency depends on the head dimension and nothing else, so a
/// block per token would recompute a double-precision `pow` for every (token,
/// head, dimension) triple to get one of 32 distinct values. A band hoists it
/// out.
const ROPE_TOKENS: u32 = 16;

/// Head dimensions one lane reduces over, at most. Mirrors `ATTN_MAXD`.
///
/// The query tile lives in registers as `qr[ATTN_QT][ATTN_MAXD]`, and an array
/// indexed by anything the compiler cannot fold to a constant is spilled to
/// local memory — which would cost more than the tiling saves. So the bound is
/// a compile-time constant and `head_dim` is rejected above `32 * ATTN_MAXD`.
const ATTN_MAXD: usize = 8;

/// Query heads per KV head the warp-per-split decode kernel carries. Mirrors
/// `DEC_MAXG`.
///
/// One warp owns every head of its KV head so that a key it has loaded is
/// reused `gqa` times out of registers rather than re-read from shared. The
/// cost is `2 * this * ATTN_MAXD` registers of query and accumulator, which is
/// what bounds it.
const DECODE_MAX_GQA: usize = 8;

/// Query rows one GQA-shared block carries. Mirrors `GQA_QT`.
///
/// This is exactly the factor by which that kernel divides K/V traffic, so
/// bigger is better right up to the register wall — see the kernel's own
/// comment for why 4 is where it stops.
const GQA_QUERY_TILE: usize = 4;

/// Query rows one tensor-core block carries. Mirrors `MMA_QT`.
///
/// Fixed by the `m16n8k8` shape: the A operand is 16 rows and there is nothing
/// to gain from using fewer.
pub(crate) const MMA_QUERY_TILE: usize = 16;

/// Query heads one tensor-core block serves. Mirrors `MMA_HPB`.
///
/// All of them sit under the same KV head, so one staged K/V tile feeds all
/// eight warps. DRAM traffic is one pass over the visible window per block and
/// blocks are `n_query/MMA_QUERY_TILE * q_heads/this`, so this is the direct
/// lever on the traffic the launch issues. The output accumulator's register
/// demand is the opposing constraint.
pub(crate) const MMA_HEADS_PER_BLOCK: usize = 8;

/// Warps serving one query head. Mirrors `MMA_WPH`.
///
/// The block is eight warps and they divide evenly among the heads, so this is
/// `8 / MMA_HEADS_PER_BLOCK` and not an independent choice. Within a group the
/// warps split the output head dimension, so fewer warps per head is a larger
/// output accumulator: `head_dim / (8 * this)` tiles of four floats each.
const MMA_WARPS_PER_HEAD: usize = 8 / MMA_HEADS_PER_BLOCK;

/// Key octets each `Q K^T` warp sweeps per staged tile. Mirrors `MMA_KOCT`.
/// One is the measured optimum at head_dim 256; see the device comment.
const MMA_KEY_OCTETS: usize = 1;

/// Keys the tensor-core kernel stages per trip. Mirrors `MMA_KT`.
///
/// `MMA_KEY_OCTETS` octets per `Q K^T` warp of a head group, so this is
/// pinned to `8 * MMA_WARPS_PER_HEAD * MMA_KEY_OCTETS`: every warp busy,
/// every octet covered once per trip.
const MMA_KEY_TILE: usize = 8 * MMA_WARPS_PER_HEAD * MMA_KEY_OCTETS;

/// Output accumulator tiles a warp can hold. Mirrors `MMA_MAXT`.
///
/// The unroll bound on `o[MMA_MAXT][4]`, so it is four registers apiece whether
/// or not a geometry uses them all. `head_dim / (8 * MMA_WARPS_PER_HEAD)` must
/// not exceed it; at head_dim 256 and one warp per head it is exactly 32.
const MMA_MAX_TILES: usize = 256 / (8 * MMA_WARPS_PER_HEAD);

/// Padding of `v_sh`, in words. Mirrors `MMA_VSTRIDE`.
///
/// The value fragment is read at `dim * this + 4*oct + tig` with `dim`
/// carrying `g`, which lands the 32 lanes of a warp on 32 distinct banks
/// exactly when `gcd(this, 32) == 4`. This is the smallest such stride that
/// still holds `MMA_KEY_TILE / 2` words.
const MMA_VALUE_STRIDE: usize = 4 + 8 * (MMA_KEY_TILE / 2 - 4).div_ceil(8);

/// Dynamic shared memory one tensor-core block needs at a head dimension.
///
/// The staged K and V tiles in fp16. Q, scores, and online softmax state
/// remain in registers. K carries four words of padding per row; the V
/// stride keeps its fragment reads conflict-free.
///
/// Free-standing rather than a method so a unit test can check the budget
/// without a device to build an [`AttentionKernels`] against — the launch does
/// fail loudly past the ceiling, but it fails at the first long prefill rather
/// than at `cargo test`.
pub(crate) const fn mma_shared_bytes(head_dim: usize) -> usize {
    let qstride = head_dim / 2 + 4;
    let vstride = MMA_VALUE_STRIDE;
    // No query tile: Q lives in registers, one head per warp. See the kernel.
    let words = MMA_KEY_TILE * qstride + head_dim * vstride;
    words * size_of::<u32>()
}

/// Dynamic shared memory the tensor-core kernel is allowed to opt in to.
///
/// A block gets 48 KiB without asking; Turing allows up to 64 KiB when the
/// function opts in. This ceiling is shared with the decode variants; the
/// prefill K/V tile fits below the default limit. The opt-in happens once at
/// construction through `cuFuncSetAttribute`, not per launch.
pub(crate) const MMA_SHARED_CEILING: usize = 64 * 1024;

/// Key slices the scalar warp decode uses. Mirrors `DEC_WARP_SPLITS`.
const WARP_DECODE_SPLITS: usize = 96;
const K2_WARP_DECODE_SPLITS: usize = 32;
/// Shared bytes of the staged K2 prefill kernel: 32 keys of K at a 68-word
/// stride and 128 dimensions of V at a 20-word stride. Mirrors `K2S_*`.
const K2_STAGED_SHARED_BYTES: usize = (32 * 68 + 128 * 20) * 4;

/// Key slices the tensor-core decode uses by default.
///
/// NOT pure launch geometry: the slice boundaries are the partial layout
/// and the combine's reduction shape, so the deep-window differential gate
/// must pass at whatever ships here (72 and 96 both have; 48 and 36 both
/// failed it at 2.28e-5, docs/BENCHMARKS.md).
/// `LLMCUDA_DEC_MMA_SPLITS` overrides at construction. The wave arithmetic,
/// at 228 registers per thread and 64-thread blocks (4 resident blocks/SM,
/// 288 block slots on 72 SMs): the N=3 serving shape runs three concurrent
/// sequence-local calls of `blocks * kv_heads` blocks each. 96 splits at
/// the batch capture's 48 blocks is 288 — exactly one wave, every block
/// grid-striding exactly two splits — and measured 151.2/153.2 tok/s
/// against 72 splits at 36 blocks' 149.5/148.3 at 32K N=3 (two interleaved
/// pairs).
const MMA_DECODE_SPLITS: usize = 96;

/// Largest partial count either decode path can write, used for scratch.
const DECODE_SPLITS: usize = WARP_DECODE_SPLITS;

/// Depth, in cached keys, at and above which [`AttentionKernels::decode`]
/// prefers the tensor-core kernel over `attn_flash_decode_warp` when the
/// tensor-core lever is left at its default (`Auto`).
///
/// From an interleaved `bench_attention` sweep at `LLMCUDA_ATTN_CHUNK=1`
/// (three rounds, CUDA events): the two kernels are within noise of each
/// other at 16,384 keys (0.1917 ms warp vs 0.1910 ms wpo2, ~1.00x) after the
/// tensor-core kernel loses at every shallower depth measured (0.79x at
/// 2,048; 0.92x at 8,192; 0.96x at 12,288) and wins at every deeper one
/// (1.03x at 20,480, climbing to 1.28x at 131,072). 16,384 is the last point
/// before the win becomes consistent, so `decode()` takes it as the
/// threshold rather than a point further out that would strand real
/// win-region depth on the slower kernel. See `docs/BENCHMARKS.md`.
const DECODE_MMA_DEPTH_THRESHOLD: usize = 16_384;

/// Keys the flash-decoding split pass stages per trip. Mirrors `DEC_KT`.
///
/// Capped at 32 because the exponential phase gives one key slot to one lane.
const DECODE_KEY_TILE: usize = 8;

/// Keys the GQA-shared kernel stages in shared memory per trip. Mirrors
/// `GQA_KT`.
///
/// Sets both the shared footprint (`2 * GQA_KEY_TILE * head_dim` floats) and
/// how often the running softmax is rescaled. Capped at 32 because the
/// exponential phase gives one key slot to one lane.
const GQA_KEY_TILE: usize = 8;

/// CUDA C++ baseline exposed for differential CUDA-event benchmarks.
pub const ATTENTION_SRC: &str = concat!(
    "\n",
    include_str!("prelude.cuh"),
    include_str!("flash.cuh"),
    include_str!("causal_mma_body.cuh"),
    include_str!("causal_mma_entries.cuh"),
    include_str!("causal_gqa.cuh"),
    include_str!("decode.cuh"),
    include_str!("decode_mma.cuh"),
    include_str!("causal_t1.cuh"),
    include_str!("k2.cuh"),
);

/// Threads per block for [`AttentionKernels::append_kv`].
const APPEND_THREADS: u32 = 256;

/// Sequences one `attn_decode_rope_append_batch` launch carries: the
/// kernel's pointer-slot count.
pub const STEP_SLOTS: usize = 8;

/// Element format of one half of the KV cache, as the kernels address it.
///
/// `Q8_0` is the row layout `ATTENTION_SRC` documents beside
/// `kvq8_row_bytes`: a position's `n` codes, then its `n / 32` binary16
/// scales. This crate does not see `llmcuda_model::KvCacheType`; the engine
/// maps one onto the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvFormat {
    #[default]
    F16,
    Q8_0,
}

impl KvFormat {
    /// `u16` words one position's row of `elements` values occupies.
    /// `elements` must be a multiple of 32 for `Q8_0`.
    pub const fn row_words(self, elements: usize) -> usize {
        match self {
            Self::F16 => elements,
            Self::Q8_0 => (elements + elements / 16) / 2,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }
}

/// The K and V halves' formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvFormats {
    pub k: KvFormat,
    pub v: KvFormat,
}

impl KvFormats {
    pub const F16: Self = Self {
        k: KvFormat::F16,
        v: KvFormat::F16,
    };

    pub const fn is_quantized(self) -> bool {
        !matches!(self.k, KvFormat::F16) || !matches!(self.v, KvFormat::F16)
    }
}

/// Something went wrong compiling or launching an attention kernel.
#[derive(Debug)]
pub enum AttentionError {
    /// NVRTC rejected the source, or the module failed to load.
    Compile(String),
    /// The driver failed.
    Driver(DriverError),
    /// A head dimension the kernel cannot service.
    ///
    /// One thread per head dimension, reduced with warp shuffles, so it must
    /// be a whole number of warps and fit in one block.
    UnsupportedHeadDim { head_dim: usize },
    /// Query heads are not a whole multiple of KV heads.
    UnevenGqaGrouping { q_heads: usize, kv_heads: usize },
    /// `rope_dim` is odd or wider than `head_dim`.
    UnsupportedRopeDim { rope_dim: usize, head_dim: usize },
    /// A buffer is not the size the declared geometry implies.
    ///
    /// Rejected rather than clamped: a short K buffer would be read past its
    /// end for every query deep enough to reach the missing rows, and the
    /// result would still look like attention.
    ///
    /// For `key` and `value`, `expected` is a lower bound rather than an exact
    /// size — see [`AttentionKernels::forward`] on why a cache is allowed to be
    /// longer than its filled window.
    BufferShape {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    /// The query rows would run past the end of the key window.
    ///
    /// Query row `i` reads keys `[0, key_offset + i]`, so `key_offset +
    /// n_query` must not exceed `n_keys`.
    QueryPastKeys {
        key_offset: usize,
        n_query: usize,
        n_keys: usize,
    },
    /// A KV cache format this kernel set or path cannot read or write.
    UnsupportedKvFormat { kv: KvFormats, what: &'static str },
}

impl std::fmt::Display for AttentionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(m) => write!(f, "kernel compilation failed: {m}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::UnsupportedHeadDim { head_dim } => write!(
                f,
                "head_dim {head_dim} must be a positive multiple of 32 and at most 1024",
            ),
            Self::UnevenGqaGrouping { q_heads, kv_heads } => write!(
                f,
                "{q_heads} query heads do not divide evenly among {kv_heads} kv heads",
            ),
            Self::UnsupportedRopeDim { rope_dim, head_dim } => write!(
                f,
                "rope_dim {rope_dim} must be even and at most head_dim {head_dim}",
            ),
            Self::BufferShape {
                what,
                expected,
                actual,
            } => write!(
                f,
                "{what} holds {actual} floats, but this geometry needs {expected}",
            ),
            Self::QueryPastKeys {
                key_offset,
                n_query,
                n_keys,
            } => write!(
                f,
                "query rows at offset {key_offset}..{} run past the {n_keys}-key window",
                key_offset + n_query,
            ),
            Self::UnsupportedKvFormat { kv, what } => {
                write!(f, "KV cache K={} V={}: {what}", kv.k.name(), kv.v.name(),)
            }
        }
    }
}

impl std::error::Error for AttentionError {}

impl From<DriverError> for AttentionError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

/// Per-slice partials for the flash-decoding path.
///
/// Preallocated because [`AGENTS.md` rule 6] forbids allocating mid-forward,
/// and shared by every attention layer because they run in sequence on one
/// stream and nothing crosses a layer boundary. Roughly 1 MiB at this model's
/// geometry, which is why it is not worth a shape-dependent lifetime.
pub struct AttnDecodeScratch {
    /// `[DECODE_SPLITS][q_heads][head_dim]`, each slice's unnormalized sum.
    acc: CudaSlice<f32>,
    /// `[DECODE_SPLITS][q_heads]`, each slice's running maximum.
    m: CudaSlice<f32>,
    /// `[DECODE_SPLITS][q_heads]`, each slice's softmax normalizer.
    l: CudaSlice<f32>,
}

impl AttnDecodeScratch {
    /// Allocate for one head geometry.
    pub fn new(
        stream: &Arc<CudaStream>,
        q_heads: usize,
        head_dim: usize,
    ) -> Result<Self, AttentionError> {
        Ok(Self {
            acc: Cuda::alloc_zeros::<f32>(stream, DECODE_SPLITS * q_heads * head_dim)?,
            m: Cuda::alloc_zeros::<f32>(stream, DECODE_SPLITS * q_heads)?,
            l: Cuda::alloc_zeros::<f32>(stream, DECODE_SPLITS * q_heads)?,
        })
    }

    /// Allocate independent partials for a fixed decode batch at startup.
    pub fn new_batch(
        stream: &Arc<CudaStream>,
        q_heads: usize,
        head_dim: usize,
        sequences: usize,
    ) -> Result<Self, AttentionError> {
        Ok(Self {
            acc: Cuda::alloc_zeros::<f32>(stream, sequences * DECODE_SPLITS * q_heads * head_dim)?,
            m: Cuda::alloc_zeros::<f32>(stream, sequences * DECODE_SPLITS * q_heads)?,
            l: Cuda::alloc_zeros::<f32>(stream, sequences * DECODE_SPLITS * q_heads)?,
        })
    }

    /// Bytes held, for the VRAM accounting the engine prints.
    pub fn bytes(&self) -> usize {
        (self.acc.len() + self.m.len() + self.l.len()) * size_of::<f32>()
    }

    /// The partial sums, maxima and normalizers, for a split read that is
    /// not one of [`AttentionKernels`]' to write and
    /// [`AttentionKernels::decode_combine_batch`] to merge.
    pub fn partials_mut(
        &mut self,
    ) -> (
        &mut CudaSlice<f32>,
        &mut CudaSlice<f32>,
        &mut CudaSlice<f32>,
    ) {
        (&mut self.acc, &mut self.m, &mut self.l)
    }
}

/// Compiled Gated Attention kernels for one head geometry.
pub struct AttentionKernels {
    split: CudaFunction,
    rope: CudaFunction,
    rope_imrope: CudaFunction,
    flash: CudaFunction,
    flash_gqa: CudaFunction,
    /// `attn_row_positions`, for the row-at-a-time decode path.
    row_positions: CudaFunction,
    flash_mma: CudaFunction,
    /// `attn_flash_causal_mma_h4`: the same body in a four-head block, for
    /// the geometries with four query heads a KV head.
    flash_mma_h4: CudaFunction,
    /// Whether the four-head block may be dispatched. On unless
    /// `LLMCUDA_ATTN_MMA_H4=0`, which restores the fp32 GQA kernel for A/B.
    mma_h4: bool,
    flash_mma_k2: CudaFunction,
    flash_mma_k2s: CudaFunction,
    decode_split: CudaFunction,
    decode_warp: CudaFunction,
    decode_warp_k2_batch: CudaFunction,
    decode_warp_k2_128: CudaFunction,
    decode_warp_k2_128_batch: CudaFunction,
    decode_combine_k2_batch: CudaFunction,
    decode_mma_wpo4: CudaFunction,
    decode_mma_wpo2: CudaFunction,
    decode_mma_k2_batch_wpo2: CudaFunction,
    decode_mma_k2_batch_wpo4: CudaFunction,
    k2_mma_decode_splits: usize,
    decode_mma_k2_128_wpo2: CudaFunction,
    decode_mma_k2_128_wpo4: CudaFunction,
    decode_mma_k2_wpo2: CudaFunction,
    decode_mma_k2_wpo4: CudaFunction,
    decode_combine: CudaFunction,
    flash_t1: CudaFunction,
    append: CudaFunction,
    /// `attn_kv_append_kv8`, the append when either half is q8_0.
    append_kv8: CudaFunction,
    /// `attn_decode_rope_append_batch`: rope q, rope k and the cache append
    /// for every sequence of a decode step under one grid.
    rope_append_batch: CudaFunction,
    /// The cache formats this kernel set was compiled to read and write.
    kv: KvFormats,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    /// Which decode path `decode()` takes: `0` for `Auto` (the default --
    /// depth-aware dispatch against `DECODE_MMA_DEPTH_THRESHOLD`, see
    /// [`Self::active_decode_mma`]), `1` to force `attn_flash_decode_warp`'s
    /// per-key online softmax at every depth, or `2`/`4` to force the
    /// tensor-core kernel at that occupancy width at every depth. For the
    /// forced cases the discriminant doubling as the width is what lets
    /// [`Self::active_decode_mma`] use it directly with no enum to convert;
    /// `Auto` and `ForceWarp` fall out as the two discriminants (`0`, `1`)
    /// no real occupancy width can be. See [`Self::disable_decode_mma`] and
    /// [`Self::set_decode_mma_wpo`].
    ///
    /// An atomic, not a plain field: `GatedAttentionBlock` holds its
    /// `AttentionKernels` behind an `Arc` shared across every layer of the
    /// same geometry, so toggling this lever cannot go through `&mut self`
    /// -- and unlike a `Cell`, this keeps `AttentionKernelSet` `Sync`, which
    /// `Arc<AttentionKernelSet>` already promises callers across threads.
    decode_mma: std::sync::atomic::AtomicU8,
    k2_single_tile: std::sync::atomic::AtomicBool,
    /// Runtime override for the tensor-core decode's launch block count,
    /// `0` meaning "one block per split". Same atomic-behind-`Arc` shape as
    /// `decode_mma`, and set the same way: by the engine right before a
    /// graph capture, so each captured width bakes its own scheduling. The
    /// partials are bit-identical at any value (the kernel grid-strides its
    /// logical splits), so this is a pure wave-shape knob — see
    /// [`MMA_DECODE_SPLITS`] for the arithmetic and docs/BENCHMARKS.md for
    /// the measurement (+0.4--1.6% at 32K N=3 with 36; -13% at N=1, which is
    /// why it must be per width and not global).
    decode_mma_blocks: std::sync::atomic::AtomicUsize,
    /// Logical key slices per tensor-core decode call — the slice
    /// boundaries and partial layout the combine merges. Defaults to
    /// [`MMA_DECODE_SPLITS`]; `LLMCUDA_DEC_MMA_SPLITS` overrides it at
    /// construction (numerics-affecting: 48 was measured and rejected at
    /// the deep-window gate). Capped at [`DECODE_SPLITS`], which is what
    /// the partial buffers are sized for.
    mma_decode_splits: usize,
    /// Blocks the tensor-core decode launches over those splits. The kernel
    /// grid-strides `split = blockIdx.x .. n_splits`, so this is pure
    /// scheduling and the partials are **bit-identical at any value**;
    /// fewer blocks than splits exists for the N=3 wave shape (three
    /// concurrent 144-block calls are 1.5 waves of the 288 resident-block
    /// budget; 36 blocks per call is exactly one wave).
    /// `LLMCUDA_DEC_MMA_BLOCKS` overrides at construction; defaults to the
    /// logical split count, i.e. one split per block.
    mma_decode_blocks: usize,
}
