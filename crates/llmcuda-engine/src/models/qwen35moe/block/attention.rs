//! Gated Attention: 10 of Qwen3.6's 40 layers, plus the MTP head at block 40.
//!
//! Every layer whose index mod `pattern_period` equals `attention_offset` —
//! 3, 7, 11, ... 39 — is this shape. Geometry is 16 query heads against 2 KV
//! heads (GQA 8:1), head dimension 256, and **partial** rotary over the
//! leading 64 of those 256 dimensions.
//!
//! The order of operations is transcribed from
//! `llama.cpp/src/models/qwen35moe.cpp`, `llama_model_qwen35moe::graph::
//! build_layer_attn`, which comments it as *"joint QG projection, QG split, Q
//! norm, KV projection, K norm, RoPE, attention"*:
//!
//! | Step | This module | Golden node |
//! | --- | --- | --- |
//! | RMSNorm over the residual stream | [`LayerOpsKernels::rms_norm`] | `attn_norm-N` |
//! | packed query+gate projection | [`LmHeadKernels::forward`] | `Qcur_full-N` |
//! | deinterleave query from gate | [`AttentionKernels::split_query_and_gate`] | `Qcur_reshaped-N` / `gate_reshaped-N` |
//! | per-head RMSNorm on the query | [`LayerOpsKernels::rms_norm`] | `Qcur_normed-N` |
//! | key and value projections | [`LmHeadKernels::forward`] | `Kcur-N` / `Vcur-N` (first) |
//! | per-head RMSNorm on the key | [`LayerOpsKernels::rms_norm`] | `Kcur_normed-N` |
//! | partial rotary on query and key | [`AttentionKernels::rope`] | `Qcur-N` / `Kcur-N` (second) |
//! | append roped keys and raw values to the cache | [`KvCache`] | — |
//! | causal GQA attention | [`AttentionKernels::forward`] | `attn_pregate-N` |
//! | `sigmoid(gate)` and its product | [`LayerOpsKernels::sigmoid_gate`] | `gate_sigmoid-N` / `attn_gated-N` |
//! | output projection | [`LmHeadKernels::forward`] | `attn_output-N` |
//! | residual add | [`LayerOpsKernels::add`] | `attn_residual-N` |
//!
//! Every one of those tensors is exposed by an accessor on
//! [`GatedAttentionBlock`] after [`GatedAttentionBlock::forward`], because
//! that is what makes a wrong block *bisectable* against the capture rather
//! than merely wrong — see `crates/llmcuda-engine/tests/attention_block.rs`.
//!
//! # The trap: `attn_q.weight` is interleaved, not halved
//!
//! `blk.N.attn_q.weight` is `[2048, 8192]` — twice the query width — and
//! packs each head's query immediately followed by that head's **output
//! gate**: `[q_h0, gate_h0, q_h1, gate_h1, ...]`, per-head stride
//! `2 * head_dim`. Upstream reads the query with `ggml_view_3d(..., stride =
//! n_embd_head * 2, ...)` and the gate with the same view at byte offset
//! `n_embd_head`.
//!
//! Splitting the tensor into two contiguous halves instead is arithmetically
//! valid, produces finite plausible activations, and is a **different model**:
//! query heads 8..15 would be fed the gates of heads 0..7. The two readings
//! agree exactly on head 0, so a spot check passes. This module never does
//! the split itself — [`AttentionKernels::split_query_and_gate`] owns it, and
//! `docs/ORACLE.md` §6.4 proves the layout from the capture (72,960 of 77,824
//! elements disagree under the halves reading).
//!
//! # IMRoPE reduces to NEOX here, and that was checked rather than assumed
//!
//! `qwen35moe.cpp` applies `ggml_rope_multi` with `rope_type =
//! LLAMA_ROPE_TYPE_IMROPE` and the file's `rope.dimension_sections`, which is
//! `[11, 11, 10, 0]` for this model — three sections summing to 32, which is
//! `rope.dimension_count / 2`. Interleaved M-RoPE assigns pair `s` to the
//! t/h/w position channel by `s % 3`, and falls through to a **fourth**
//! channel only when `s` runs past `3 * sections[c]` for its own class. With
//! `[11, 11, 10, 0]` no pair in `0..32` falls through, and for a text batch
//! llama.cpp sets the t/h/w channels to the token position (and only the
//! unused fourth to 0, see `llm_graph_input_pos::set_input`). So every
//! rotated dimension is rotated by the token's ordinary position, at
//! `theta_base^(-2i/rope_dim)` — plain NEOX partial rotary, which is what
//! [`AttentionKernels::rope`] implements.
//!
//! That reduction is asserted from the model file's own metadata in
//! `tests/attention_block.rs`, so a model whose sections do not collapse this
//! way fails loudly instead of being silently rotated wrong.
//!
//! # Fixed token count, and the KV cache that works with it
//!
//! A block is constructed for exactly `tokens` positions per call.
//! [`LmHeadKernels::forward`] and [`AttentionKernels::forward`] both validate
//! buffer lengths against the declared geometry *exactly* rather than
//! accepting a prefix, and the two disagree about what that geometry is
//! (`max_tokens` versus `n_query`), so one buffer cannot serve both at two
//! different lengths. Chunked prefill and decode therefore need either a
//! block per shape or a prefix-tolerant length check in those two kernels.
//! This is a property of their validation, not of the arithmetic here.
//!
//! **A block per shape is the option taken**, and it is the one that keeps
//! `AGENTS.md` rule 5: every launch shape stays a function of the declared
//! geometry, so a decode block built at `tokens = 1` has identical launch
//! dimensions on every step and is capturable in a CUDA graph. A prefix
//! tolerance would have made the grid depend on a host value and given that
//! up for the entire pass.
//!
//! What is *not* duplicated per shape is the state. [`KvCache`] and
//! [`GdnState`](crate::models::qwen35moe::block::gdn::GdnState) are owned by the caller and passed in, so a prefill block at
//! `tokens = 19` and a decode block at `tokens = 1` write to and read from the
//! same cache — which is what makes the second of those a continuation of the
//! first rather than a separate sequence. The weights are not duplicated
//! either: [`GatedAttentionBlock::new`] uploads a layer's four projections
//! from the file and its norms out of [`DeviceWeights`] into a shared `Arc`,
//! and [`crate::models::qwen35moe::forward::Forward`] hands that same `Arc` — with its lazy
//! split-layout repack — to every shape it builds, so a second full-model
//! shape adds only shape-local kernels and scratch. The projections come
//! from the file rather than the arena so the arena need not hold them at
//! all (`crate::models::qwen35moe::forward::arena_holds_entry`); the block's copy is the only
//! one.

use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex};

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DriverError};

use llmcuda_cuda::arena::ArenaError;
use llmcuda_cuda::kernels::attention::{
    AttentionError, AttentionKernels, AttnDecodeScratch, KvFormat, KvFormats,
};
use llmcuda_cuda::kernels::hgemm::{HalfWeight, HgemmError, bf16_half_exponent};
use llmcuda_cuda::kernels::layer_ops::{GateShape, LayerOpsError, LayerOpsKernels};
use llmcuda_cuda::kernels::lm_head::{
    HeadFormat, HeadTensor, LmHeadError, LmHeadGeometry, LmHeadKernels,
};
use llmcuda_cuda::kernels::mma::{MMA_SPLIT_TOKENS, MmaError, MmaKernels};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::K2Config;
use llmcuda_model::config::{KvCacheType, ModelConfig};
use llmcuda_model::weights::{Directory, Role};

use crate::cache::snapshots::{HostKvPrefix, StateError};
use crate::models::qwen35moe::weights::DeviceWeights;

/// Something went wrong building or running a Gated Attention block.
#[derive(Debug)]
pub enum AttentionBlockError {
    /// The driver failed.
    Driver(DriverError),
    /// A reserved arena range could not be read back.
    Arena(ArenaError),
    /// One of the mixer kernels rejected a launch.
    Attention(AttentionError),
    /// The integer tensor-core path rejected a repack, a quantization, or a
    /// projection launch.
    Mma(MmaError),
    /// A sparse read's cache gather rejected a launch.
    Sparse(llmcuda_cuda::kernels::qwen4::Qwen4Error),
    /// The fp16 tensor-core path rejected a staging or projection launch.
    Half(HgemmError),
    /// RMSNorm rejected a launch.
    LayerOps(LayerOpsError),
    /// A projection rejected a launch.
    Projection(LmHeadError),
    /// K2-Horizon loading or routing rejected a tensor.
    K2(super::moe::MoeBlockError),
    /// The device weights do not carry a tensor this block needs.
    ///
    /// A missing projection is not recoverable by falling back to something
    /// else: the block would produce finite, plausible, wrong activations.
    MissingWeight { role: Role, layer: u32 },
    /// A weight is not the element type this block unpacks.
    WrongQuant {
        role: Role,
        layer: u32,
        found: GgmlType,
    },
    /// A weight is not the shape the model geometry implies.
    WrongShape {
        role: Role,
        layer: u32,
        expected: Vec<u64>,
        found: Vec<u64>,
    },
    /// The layer index is not a Gated Attention layer for this config.
    NotAnAttentionLayer { layer: u32 },
    /// A buffer is not the length the declared geometry requires.
    BufferShape {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    /// The sequence would run past the end of its key/value cache.
    ///
    /// The cache is allocated once for the longest sequence a worker admits,
    /// so this is admission control having failed upstream rather than a
    /// recoverable condition. Rejected rather than wrapped: overwriting
    /// position 0 would silently answer from a different prompt.
    CacheExhausted {
        position: usize,
        tokens: usize,
        max_seq: usize,
    },
}

impl std::fmt::Display for AttentionBlockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Arena(e) => write!(f, "{e}"),
            Self::Attention(e) => write!(f, "{e}"),
            Self::Mma(e) => write!(f, "{e}"),
            Self::Sparse(e) => write!(f, "sparse read: {e}"),
            Self::Half(e) => write!(f, "{e}"),
            Self::LayerOps(e) => write!(f, "{e}"),
            Self::Projection(e) => write!(f, "{e}"),
            Self::K2(e) => write!(f, "{e}"),
            Self::MissingWeight { role, layer } => {
                write!(f, "block {layer} has no resident `{role}` tensor")
            }
            Self::WrongQuant { role, layer, found } => write!(
                f,
                "blk.{layer} `{role}` is {found:?}; this block unpacks Q8_0, bf16, f16, \
                 Q4_0, Q4_K, Q5_K and Q6_K projections and f32 norms only",
            ),
            Self::WrongShape {
                role,
                layer,
                expected,
                found,
            } => write!(
                f,
                "blk.{layer} `{role}` has dims {found:?}, the model geometry implies {expected:?}",
            ),
            Self::NotAnAttentionLayer { layer } => write!(
                f,
                "layer {layer} is not a Gated Attention layer under this ModelConfig",
            ),
            Self::BufferShape {
                what,
                expected,
                actual,
            } => write!(
                f,
                "{what} holds {actual} floats, but this geometry needs {expected}",
            ),
            Self::CacheExhausted {
                position,
                tokens,
                max_seq,
            } => write!(
                f,
                "{tokens} tokens at position {position} would need {} cache slots, but the cache holds {max_seq}",
                position + tokens,
            ),
        }
    }
}

impl std::error::Error for AttentionBlockError {}

impl From<DriverError> for AttentionBlockError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}
impl From<ArenaError> for AttentionBlockError {
    fn from(e: ArenaError) -> Self {
        Self::Arena(e)
    }
}
impl From<HgemmError> for AttentionBlockError {
    fn from(e: HgemmError) -> Self {
        Self::Half(e)
    }
}

impl From<MmaError> for AttentionBlockError {
    fn from(e: MmaError) -> Self {
        Self::Mma(e)
    }
}

impl From<AttentionError> for AttentionBlockError {
    fn from(e: AttentionError) -> Self {
        Self::Attention(e)
    }
}
impl From<LayerOpsError> for AttentionBlockError {
    fn from(e: LayerOpsError) -> Self {
        Self::LayerOps(e)
    }
}
impl From<LmHeadError> for AttentionBlockError {
    fn from(e: LmHeadError) -> Self {
        Self::Projection(e)
    }
}

fn expect_len(
    what: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), AttentionBlockError> {
    if actual == expected {
        Ok(())
    } else {
        Err(AttentionBlockError::BufferShape {
            what,
            expected,
            actual,
        })
    }
}

/// Kernels shared by every Gated Attention block in a model.
///
/// Compiled once and shared: NVRTC compilation is a per-module cost, and ten
/// text-stack blocks plus the MTP head would otherwise pay it forty-four
/// times at startup. Everything here depends only on the geometry, never on
/// which layer it is.
pub struct AttentionKernelSet {
    mixer: AttentionKernels,
    ops: LayerOpsKernels,
    /// hidden -> `2 * q_heads * head_dim`, the packed query+gate projection.
    qgate: LmHeadKernels,
    /// hidden -> `kv_heads * head_dim`. Shared by the key and the value —
    /// they have identical geometry, so one compile serves both.
    kv: LmHeadKernels,
    /// `q_heads * head_dim` -> hidden.
    out: LmHeadKernels,
}

impl AttentionKernelSet {
    /// Compile every kernel a Gated Attention block launches, for `tokens`
    /// positions per call.
    pub fn new(
        ctx: &Arc<CudaContext>,
        config: &ModelConfig,
        tokens: usize,
    ) -> Result<Self, AttentionBlockError> {
        let a = config.attention;
        let hidden = config.hidden_size as usize;
        let head_dim = a.head_dim as usize;
        let q_dim = a.q_heads as usize * head_dim;
        let kv_dim = a.kv_heads as usize * head_dim;

        Ok(Self {
            mixer: AttentionKernels::new(ctx, a.q_heads as usize, a.kv_heads as usize, head_dim)?,
            ops: LayerOpsKernels::new(ctx)?,
            qgate: LmHeadKernels::new(
                ctx,
                LmHeadGeometry {
                    hidden,
                    vocab: 2 * q_dim,
                    max_tokens: tokens,
                },
            )?,
            kv: LmHeadKernels::new(
                ctx,
                LmHeadGeometry {
                    hidden,
                    vocab: kv_dim,
                    max_tokens: tokens,
                },
            )?,
            out: LmHeadKernels::new(
                ctx,
                LmHeadGeometry {
                    hidden: q_dim,
                    vocab: hidden,
                    max_tokens: tokens,
                },
            )?,
        })
    }
}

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
    formats: KvFormats,
    /// `u16` words one position occupies in each half.
    k_row: usize,
    v_row: usize,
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

/// One Gated Attention block's weights, scratch, and forward pass.
pub struct GatedAttentionBlock {
    kernels: Arc<AttentionKernelSet>,
    layer: u32,
    tokens: usize,
    hidden: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    rms_eps: f32,
    rope_theta: f32,

    weights: Arc<AttentionLayerWeights>,

    /// The four Q8_0 projections repacked into the split layout the integer
    /// tensor cores can load, plus the handle that drives them.
    ///
    /// `None` below [`MMA_SPLIT_TOKENS`]. The MMA path pays a fixed cost — a
    /// quantization sweep over the activations and a grid quantized to 8-token
    /// tiles — that a short batch cannot amortize, and a decode step of one
    /// token would pay all of it to fill an eighth of a fragment.
    int8: Option<Arc<AttnInt8>>,

    /// Keep every projection off both the integer and fp16 tensor cores; see
    /// [`Self::disable_tensor_cores`].
    no_tensor_cores: bool,

    /// Speculative verification must retain one-token arithmetic even when
    /// its total rows or per-sequence window reach a prefill threshold.
    exact_decode_regime: bool,

    /// Side streams and events for the batch-prefill per-sequence fan-out.
    ///
    /// The flattened pass runs the shared projections batch-wide, but rope,
    /// the KV append and the causal attention itself are per-sequence: their
    /// launches touch disjoint scratch slices and each sequence's own cache,
    /// and at deep KV the attention launch alone is several partial waves
    /// (512 blocks over 72 SMs at the 128K cells) whose scheduling tail is
    /// paid once per launch. Running the three sequences' chains serially
    /// pays that tail three times per layer per chunk; forking them merges
    /// the blocks into one occupancy pool with a single tail. Two side
    /// streams, one fork event recorded after the last shared input is
    /// written, and one join event each before the batch-wide gate resumes
    /// on the main stream. `None` when `LLMCUDA_ATTN_PREFILL_SERIAL=1`
    /// keeps the serial order for A/B.
    batch_fork: Option<(Vec<Arc<CudaStream>>, CudaEvent, Vec<CudaEvent>)>,
}

/// Shape-independent device weights for one Gated Attention layer.
///
/// The ordinary and split-layout copies are shared by every fixed-token
/// shape. `int8` is populated while a shape is built, never in a forward
/// pass, so lazy construction does not put an allocation on the hot path.
pub(crate) struct AttentionLayerWeights {
    /// `None` on `qwen4exp`, whose stream mixer hands the block an input
    /// that is already normalized.
    w_input_norm: Option<CudaSlice<f32>>,
    w_q_norm: CudaSlice<f32>,
    w_k_norm: CudaSlice<f32>,
    w_qgate: CudaSlice<u8>,
    w_k: CudaSlice<u8>,
    w_v: CudaSlice<u8>,
    w_out: CudaSlice<u8>,
    formats: ProjectionFormats,
    /// Per projection (qgate, k, v, out), the power of two a bf16 tensor is
    /// scaled by on its way to fp16 — see [`bf16_half_exponent`]. Zero for
    /// every other format.
    bf16_exponents: [i32; 4],
    int8: Mutex<Option<Arc<AttnInt8>>>,
}

impl AttentionLayerWeights {
    /// Whether any projection of this layer is stored in a format that reaches
    /// tensor cores only through [`AttnScratch::enable_half_gemm`] (bf16 or
    /// K-quants).
    pub(crate) fn has_non_q8_half_projection(&self) -> bool {
        let f = self.formats;
        [f.qgate, f.k, f.v, f.out].iter().any(|fmt| {
            matches!(
                fmt,
                HeadFormat::Bf16 | HeadFormat::Q6K | HeadFormat::Q5K | HeadFormat::Q4K
            )
        })
    }
}

/// How each of the four projections is stored, read from the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ProjectionFormats {
    qgate: HeadFormat,
    k: HeadFormat,
    v: HeadFormat,
    out: HeadFormat,
}

impl ProjectionFormats {
    /// Whether *any* of the four is Q8_0, which is what makes a repack worth
    /// building at all.
    ///
    /// `AttnInt8::repack` reads Q8_0 blocks and splits them into int8 quants
    /// and fp16 scales; there is nothing for it to split in a bf16 tensor,
    /// and converting one *would* be a weight requantization — a change to
    /// the model, not a change to its layout. So a bf16 projection stays on
    /// the GEMV path.
    ///
    /// What it does **not** do any more is take its neighbours with it. This
    /// predicate used to be `all`, and the difference was expensive: the
    /// `qwen35` file stores `attn_q`/`attn_k`/`attn_v` as bf16 and
    /// `attn_output` as Q8_0, so one `all` put the whole attention block on
    /// the fp32 path at prefill width. `qwen35moe` stores all four Q8_0 and
    /// is unaffected either way — every projection was on the integer path
    /// before and still is. See `docs/BENCHMARKS.md`.
    fn any_q8_0(self) -> bool {
        if all_or_nothing_int8() {
            return [self.qgate, self.k, self.v, self.out]
                .iter()
                .all(|f| *f == HeadFormat::Q8_0);
        }
        [self.qgate, self.k, self.v, self.out].contains(&HeadFormat::Q8_0)
    }
}

/// `LLMCUDA_ATTN_INT8_ALL_OR_NOTHING=1` restores the predicate this block used
/// before per-projection gating: the integer path is taken only when all four
/// projections are Q8_0, and one bf16 tensor puts the whole layer on the GEMV.
///
/// It exists to A/B the change on a mixed-format file. On `qwen35moe`, where
/// every projection is Q8_0, the two predicates agree and the flag is a
/// no-op — which is the property this knob is there to let you verify rather
/// than assert. Read once per layer at construction, never on a forward pass.
fn all_or_nothing_int8() -> bool {
    std::env::var_os("LLMCUDA_ATTN_INT8_ALL_OR_NOTHING").is_some()
}

/// Query rows below this run one at a time through the flash-decode split.
///
/// Sixteen because that is the widest speculative verify pass the serving
/// target builds — `(drafts + 1) * sequences`, four times three, with room —
/// and because the crossover is well above it: the row loop costs `t` decode
/// launches of about 13 us against the GQA-shared kernel's flat ~433 us, so
/// it stays ahead until roughly thirty rows. A real prefill chunk is 512 and
/// never takes this path.
const ROW_DECODE_MAX_QUERY: usize = 16;

/// The per-pass buffers every Gated Attention layer needs, owned once.
///
/// These are pure scratch: each is written and consumed inside a single
/// layer's [`GatedAttentionBlock::forward`] and carries nothing across layers.
/// The ten layers run strictly in sequence, so one set serves all of them, and
/// holding one set instead of ten is the difference between 1.68 MB and
/// 0.17 MB of VRAM per token of context.
///
/// That is not a micro-optimization at this geometry. `q_dim` is 4,096 —
/// sixteen heads of 256 — and seven of these buffers are that wide, so a
/// private copy per layer would be the single largest consumer of per-token
/// memory in the engine, larger than the Gated DeltaNet block and the MoE
/// dispatch put together. `GdnBlock` is shared across its thirty layers the
/// same way.
pub struct AttnScratch {
    tokens: usize,
    pub(crate) normed: CudaSlice<f32>,
    packed: CudaSlice<f32>,
    pub(crate) query: CudaSlice<f32>,
    pub(crate) gate: CudaSlice<f32>,
    query_normed: CudaSlice<f32>,
    pub(crate) query_roped: CudaSlice<f32>,
    pub(crate) key: CudaSlice<f32>,
    key_normed: CudaSlice<f32>,
    pub(crate) key_roped: CudaSlice<f32>,
    pub(crate) value: CudaSlice<f32>,
    pub(crate) pregate: CudaSlice<f32>,
    gate_sigmoid: CudaSlice<f32>,
    pub(crate) gated: CudaSlice<f32>,
    pub(crate) projected: CudaSlice<f32>,
    /// Activations quantized once per contraction width and reused by every
    /// projection that shares it. Allocated on first use, then kept.
    xq: Option<(CudaSlice<i8>, CudaSlice<f32>)>,
    /// The fp16 tensor-core operand, when [`Self::enable_half_gemm`] was
    /// called: a prefill-width pass then stages here instead of `xq`.
    half: Option<crate::models::qwen35moe::block::half::HalfStage>,
    /// Per-slice partials for the flash-decoding path. Sized by the head
    /// geometry rather than by `tokens`, and used only at `n_query == 1`, but
    /// held here because this is the struct with a stream to allocate from and
    /// the one already shared by all ten attention layers.
    pub(crate) decode: Vec<AttnDecodeScratch>,
    /// One absolute position per row, for [`ROW_DECODE_MAX_QUERY`].
    row_positions: CudaSlice<i32>,
    pub(crate) k2: Option<crate::models::k2_horizon::block::K2ValueScratch>,
}

/// An [`AttnScratch`] narrowed by [`AttnScratch::narrowed`].
pub(crate) struct NarrowedScratch<'a> {
    sc: &'a mut AttnScratch,
    full: Option<FullScratch>,
}

/// The buffers a [`NarrowedScratch`] swapped out, to swap back.
struct FullScratch {
    tokens: usize,
    f32s: [CudaSlice<f32>; 14],
    row_positions: CudaSlice<i32>,
}

impl NarrowedScratch<'_> {
    /// The narrowed scratch.
    pub(crate) fn scratch(&mut self) -> &mut AttnScratch {
        self.sc
    }
}

impl Drop for NarrowedScratch<'_> {
    fn drop(&mut self) {
        let Some(full) = self.full.take() else { return };
        for (slot, original) in self.sc.token_buffers().into_iter().zip(full.f32s) {
            // The view does not own its memory: forgetting it is what keeps
            // the original allocation from being freed twice.
            std::mem::forget(std::mem::replace(slot, original));
        }
        std::mem::forget(std::mem::replace(
            &mut self.sc.row_positions,
            full.row_positions,
        ));
        self.sc.tokens = full.tokens;
    }
}

impl AttnScratch {
    /// Run the tensor-core-width projections of every block using this
    /// scratch on the fp16 tensor cores, bf16 tensors included. See
    /// [`crate::models::qwen35moe::block::half`].
    pub fn enable_half_gemm(
        &mut self,
        ctx: &Arc<CudaContext>,
        config: &ModelConfig,
    ) -> Result<(), AttentionBlockError> {
        let hidden = config.hidden_size as usize;
        let a = &config.attention;
        let q_dim = a.q_heads as usize * a.head_dim as usize;
        let kv_dim = a.kv_heads as usize * a.head_dim as usize;
        let stream = Cuda::default_stream(ctx);
        let mut half = crate::models::qwen35moe::block::half::HalfStage::new(ctx)?;
        for (n, k) in [(2 * q_dim, hidden), (kv_dim, hidden), (hidden, q_dim)] {
            half.reserve(&stream, self.tokens, n, k)?;
        }
        self.half = Some(half);
        Ok(())
    }

    /// Allocate for a fixed token count, once per [`crate::models::qwen35moe::forward::Forward`].
    pub fn new(
        stream: &Arc<CudaStream>,
        config: &ModelConfig,
        tokens: usize,
    ) -> Result<Self, AttentionBlockError> {
        let hidden = config.hidden_size as usize;
        let a = &config.attention;
        let q_dim = a.q_heads as usize * a.head_dim as usize;
        let kv_dim = a.kv_heads as usize * a.head_dim as usize;
        // K2-Horizon's mixer (`block::k2`) projects query and gate separately
        // and norms in place, so it never reads these four; at its 2048-token
        // pass they were 136 MiB.
        let gated_attention_only = |len: usize| {
            if config.has::<K2Config>() { 1 } else { len }
        };
        Ok(Self {
            k2: if config.has::<K2Config>() {
                Some(crate::models::k2_horizon::block::K2ValueScratch::new(
                    stream, config, tokens,
                )?)
            } else {
                None
            },
            tokens,
            normed: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            packed: Cuda::alloc_zeros::<f32>(stream, gated_attention_only(tokens * 2 * q_dim))?,
            query: Cuda::alloc_zeros::<f32>(stream, tokens * q_dim)?,
            gate: Cuda::alloc_zeros::<f32>(stream, tokens * q_dim)?,
            query_normed: Cuda::alloc_zeros::<f32>(stream, gated_attention_only(tokens * q_dim))?,
            query_roped: Cuda::alloc_zeros::<f32>(stream, tokens * q_dim)?,
            key: Cuda::alloc_zeros::<f32>(stream, tokens * kv_dim)?,
            key_normed: Cuda::alloc_zeros::<f32>(stream, gated_attention_only(tokens * kv_dim))?,
            key_roped: Cuda::alloc_zeros::<f32>(stream, tokens * kv_dim)?,
            value: Cuda::alloc_zeros::<f32>(stream, tokens * kv_dim)?,
            pregate: Cuda::alloc_zeros::<f32>(stream, tokens * q_dim)?,
            gate_sigmoid: Cuda::alloc_zeros::<f32>(stream, gated_attention_only(tokens * q_dim))?,
            gated: Cuda::alloc_zeros::<f32>(stream, tokens * q_dim)?,
            projected: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            xq: None,
            half: None,
            // Prefill uses only entry zero; batched decode needs one entry per
            // independent sequence. The engine serves three and the isolated
            // width sweep exercises up to eight.
            // Allocating one ~4.6 MiB split-K arena per prefill token made a
            // 2,048-row pass reserve roughly 9.5 GiB for scratch it never
            // indexed. Keep the fixed serving maximum instead.
            decode: (0..tokens.min(8))
                .map(|_| AttnDecodeScratch::new(stream, a.q_heads as usize, a.head_dim as usize))
                .collect::<Result<Vec<_>, _>>()?,
            row_positions: Cuda::alloc_zeros::<i32>(stream, tokens.max(1))?,
        })
    }

    /// The token count this scratch was sized for.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Every buffer sized by the token count, in one fixed order.
    fn token_buffers(&mut self) -> [&mut CudaSlice<f32>; 14] {
        [
            &mut self.normed,
            &mut self.packed,
            &mut self.query,
            &mut self.gate,
            &mut self.query_normed,
            &mut self.query_roped,
            &mut self.key,
            &mut self.key_normed,
            &mut self.key_roped,
            &mut self.value,
            &mut self.pregate,
            &mut self.gate_sigmoid,
            &mut self.gated,
            &mut self.projected,
        ]
    }

    /// This scratch as if it had been built for `rows` tokens: every
    /// token-sized buffer is swapped for an exact-length view of its first
    /// `rows` rows until the guard drops, which swaps the full buffers back
    /// (on unwind too). Nothing is allocated or copied, and every length
    /// check that holds for a `rows`-token scratch holds here.
    ///
    /// The quantized-activation mirror (`xq`) is left alone, so a narrowed
    /// pass must stage through the fp16 operand (`half`) — which checks its
    /// buffers as lower bounds — or allocate a mirror of its own width.
    ///
    /// # Panics
    ///
    /// If `rows` is zero or more than [`Self::tokens`].
    pub(crate) fn narrowed(
        &mut self,
        stream: &Arc<CudaStream>,
        rows: usize,
    ) -> NarrowedScratch<'_> {
        let tokens = self.tokens;
        assert!(
            (1..=tokens).contains(&rows),
            "narrowing a {tokens}-token attention scratch to {rows} rows"
        );
        let view = |b: &CudaSlice<f32>| {
            let len = b.len() / tokens * rows;
            // SAFETY: `len <= b.len()`, and the view never outlives `b`: the
            // guard swaps `b` back in, and forgets the view, before it lets go
            // of `self`.
            ManuallyDrop::into_inner(unsafe {
                crate::device::cuda::viewslice::subslice(stream, b, 0, len)
            })
        };
        let f32s = self.token_buffers().map(|b| {
            let v = view(b);
            std::mem::replace(b, v)
        });
        // SAFETY: as above; `row_positions` holds `tokens.max(1) >= rows`
        // entries, one per row.
        let rows_view = ManuallyDrop::into_inner(unsafe {
            crate::device::cuda::viewslice::subslice(stream, &self.row_positions, 0, rows)
        });
        let row_positions = std::mem::replace(&mut self.row_positions, rows_view);
        self.tokens = rows;
        NarrowedScratch {
            sc: self,
            full: Some(FullScratch {
                tokens,
                f32s,
                row_positions,
            }),
        }
    }

    /// `attn_norm-N`: the input RMSNorm, `[tokens][hidden]`.
    pub fn normed_input(&self) -> &CudaSlice<f32> {
        &self.normed
    }
    /// `Qcur_full-N`: the packed query+gate projection, `[tokens][2*q_dim]`.
    pub fn packed_query_gate(&self) -> &CudaSlice<f32> {
        &self.packed
    }
    /// `Qcur_reshaped-N`: the deinterleaved query, `[tokens][q_heads][head_dim]`.
    pub fn query(&self) -> &CudaSlice<f32> {
        &self.query
    }
    /// `gate_reshaped-N`: the deinterleaved output gate, same shape.
    pub fn gate(&self) -> &CudaSlice<f32> {
        &self.gate
    }
    /// `Qcur_normed-N`: the query after its per-head RMSNorm.
    pub fn query_normed(&self) -> &CudaSlice<f32> {
        &self.query_normed
    }
    /// `Qcur-N`: the query after partial rotary.
    pub fn query_roped(&self) -> &CudaSlice<f32> {
        &self.query_roped
    }
    /// `Kcur-N` (first record): the raw key projection, `[tokens][kv_dim]`.
    pub fn key(&self) -> &CudaSlice<f32> {
        &self.key
    }
    /// `Kcur_normed-N`: the key after its per-head RMSNorm.
    pub fn key_normed(&self) -> &CudaSlice<f32> {
        &self.key_normed
    }
    /// `Kcur-N` (second record): the key after partial rotary.
    pub fn key_roped(&self) -> &CudaSlice<f32> {
        &self.key_roped
    }
    /// `Vcur-N`: the value projection. Neither normed nor rotated.
    pub fn value(&self) -> &CudaSlice<f32> {
        &self.value
    }
    /// `attn_pregate-N`: attention output before the gate.
    pub fn pregate(&self) -> &CudaSlice<f32> {
        &self.pregate
    }
    /// `gate_sigmoid-N`: `sigmoid(gate)`.
    pub fn gate_sigmoid(&self) -> &CudaSlice<f32> {
        &self.gate_sigmoid
    }
    /// `attn_gated-N`: the gated attention output.
    pub fn gated(&self) -> &CudaSlice<f32> {
        &self.gated
    }
    /// `attn_output-N`: the output projection, before the residual add.
    pub fn projected(&self) -> &CudaSlice<f32> {
        &self.projected
    }
}

/// One attention layer's Q8_0 projections in the split int8 layout.
///
/// Q8_0 interleaves a 2-byte scale with every 32 quants, so a 34-byte stride
/// puts every operand load off a 4-byte boundary and the tensor-core fragment
/// load faults. Splitting the quants from the scales into two arrays is what
/// makes the load legal, and it is worth about 12x over assembling the
/// operands byte by byte in place.
///
/// Costs about 29.0 MB per layer on top of the Q8_0 the block already holds —
/// the same quants and the same fp16 scale per 32, moved into two aligned
/// arrays. The repack is a re-layout at Q8_0's own 1.0625 bytes an element,
/// not a widening; see [`MmaKernels::repack_q8_0_half`] for what widening it
/// used to cost.
struct AttnInt8 {
    mma: MmaKernels,
    qgate: Option<Int8Projection>,
    k: Option<Int8Projection>,
    v: Option<Int8Projection>,
    out: Option<Int8Projection>,
}

/// One projection repacked into split int8 quants and fp16 scales.
type Int8Projection = (CudaSlice<i8>, CudaSlice<u16>);

impl AttnInt8 {
    /// Whether any projection reading `normed` is on the integer path.
    ///
    /// Steps 2 and 5 share one quantization of the RMSNormed residual
    /// stream, so it is worth paying for if *any* of the three takes it and
    /// wasted if none do.
    fn any_from_normed(&self) -> bool {
        self.qgate.is_some() || self.k.is_some() || self.v.is_some()
    }
}

fn shared_or_try_init<T, E>(
    slot: &Mutex<Option<Arc<T>>>,
    build: impl FnOnce() -> Result<T, E>,
) -> Result<Arc<T>, E> {
    let mut cached = slot.lock().expect("attention repack mutex poisoned");
    if let Some(value) = cached.as_ref() {
        return Ok(Arc::clone(value));
    }
    let value = Arc::new(build()?);
    *cached = Some(Arc::clone(&value));
    Ok(value)
}

/// One of the block's four projections, for [`GatedAttentionBlock::project_one`].
#[derive(Clone, Copy)]
enum Proj {
    /// hidden -> `2 * q_dim`, the packed query+gate.
    QGate,
    /// hidden -> `kv_dim`.
    K,
    /// hidden -> `kv_dim`.
    V,
    /// `q_dim` -> hidden.
    Out,
}

/// Which scratch buffer [`GatedAttentionBlock::quantize_activations`] reads.
///
/// The quantizer needs `&mut self` for the destination and `&self` for the
/// source, and both are fields of the same block. Naming the source instead of
/// passing it sidesteps the borrow rather than working around it with a clone.
#[derive(Clone, Copy)]
enum ScratchPick {
    /// `normed` — the RMSNormed residual stream, shared by q+gate, k and v.
    Normed,
    /// `gated` — the sigmoid-gated core output, read only by the output
    /// projection, which contracts over `q_dim` rather than `hidden`.
    Gated,
}

impl AttnInt8 {
    /// Repack this layer's four Q8_0 projections into the split layout.
    ///
    /// Runs once, at construction. The element counts are passed rather than
    /// derived because `qgate` is `hidden x 2*q_dim` and `out` is
    /// `q_dim x hidden` — deriving them here would duplicate the shape
    /// reasoning that `new` already did against the file's directory.
    #[allow(clippy::too_many_arguments)]
    fn repack(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        formats: ProjectionFormats,
        w_qgate: &CudaSlice<u8>,
        w_k: &CudaSlice<u8>,
        w_v: &CudaSlice<u8>,
        w_out: &CudaSlice<u8>,
        qgate_elems: usize,
        kv_elems: usize,
        out_elems: usize,
    ) -> Result<Self, AttentionBlockError> {
        let mma = MmaKernels::new(ctx)?;
        // Per projection, not per layer. A tensor this repack cannot read
        // stays `None` and its projection runs the GEMV; the ones beside it
        // keep the tensor cores.
        let one = |format: HeadFormat,
                   src: &CudaSlice<u8>,
                   elements: usize|
         -> Result<Option<Int8Projection>, AttentionBlockError> {
            if format != HeadFormat::Q8_0 {
                return Ok(None);
            }
            let mut q = Cuda::alloc_zeros::<i8>(stream, elements)?;
            let mut sc = Cuda::alloc_zeros::<u16>(stream, elements / 32)?;
            mma.repack_q8_0_half(stream, src, &mut q, &mut sc, elements)?;
            Ok(Some((q, sc)))
        };
        Ok(Self {
            qgate: one(formats.qgate, w_qgate, qgate_elems)?,
            k: one(formats.k, w_k, kv_elems)?,
            v: one(formats.v, w_v, kv_elems)?,
            out: one(formats.out, w_out, out_elems)?,
            mma,
        })
    }
}

/// Where the rotary angle for one chunk comes from.
///
/// The cache-slot / causal position stays a scalar in every case — only the
/// *rotary* position ever needs three components, and only on prefill
/// chunks that overlap an image span. Text sequences and every decode step
/// use `Scalar`, whose value equals the slot position plus the sequence's
/// rope delta (0 for text-only — the byte-identical path).
#[derive(Clone, Copy)]
pub enum RopeSource<'a> {
    /// One device scalar; token `i` rotates by `*base + i`.
    Scalar(&'a CudaSlice<i32>),
    /// `(t, h, w)` i32 triples, one per token of the chunk — interleaved
    /// M-RoPE per `llmcuda_kernels::mrope::apply_imrope`, sections
    /// [`llmcuda_kernels::mrope::QWEN3_6_SECTIONS`].
    PerToken(&'a CudaSlice<i32>),
}

/// What a sparse attention read needs: which blocks each query row reads,
/// and somewhere to lay their cache rows out. See
/// [`GatedAttentionBlock::forward_sparse`].
pub struct SparseRead<'a> {
    pub kernels: &'a llmcuda_cuda::kernels::qwen4::Qwen4Kernels,
    pub indexer: llmcuda_cuda::kernels::qwen4::Indexer,
    /// `[rows][keep]`: each query row's selected blocks, ascending.
    pub blocks: &'a CudaSlice<i32>,
    /// `[rows]`: each query row's place in its own gathered run, which is
    /// the rows it reads less one.
    pub last_row: &'a CudaSlice<i32>,
    /// The gathered key and value rows, each
    /// [`Indexer::max_rows_read`](llmcuda_cuda::kernels::qwen4::Indexer::max_rows_read)
    /// rows in the cache's own format.
    pub keys: &'a mut CudaSlice<u16>,
    pub values: &'a mut CudaSlice<u16>,
    /// The one-launch read a pass of at least a query tile takes instead of
    /// gathering, when the caller built it.
    pub masked: Option<MaskedRead<'a>>,
    /// The narrower pass's read, its rows a launch together in place of a
    /// gather and a read each, when the caller built it.
    pub read: Option<BatchRead<'a>>,
}

/// The masked tensor-core read's kernels and its bitmap scratch,
/// `[rows][words]`. See [`llmcuda_cuda::kernels::qwen4_attn`].
pub struct MaskedRead<'a> {
    pub kernels: &'a llmcuda_cuda::kernels::qwen4_attn::MaskedAttention,
    pub mask: &'a mut CudaSlice<u32>,
    /// Bitmap words a row.
    pub words: usize,
    /// How the keys before a query tile's open block are walked.
    pub walk: llmcuda_cuda::kernels::qwen4_attn::Walk,
}

/// A batched decode step's sparse reads: which of its sequences read
/// sparsely, and what each of those reads. See
/// [`GatedAttentionBlock::forward_batch_decode_sparse`].
pub struct SparseBatch<'a> {
    pub kernels: &'a llmcuda_cuda::kernels::qwen4::Qwen4Kernels,
    pub indexer: llmcuda_cuda::kernels::qwen4::Indexer,
    /// `[sequences]`: whether that sequence's query chooses its blocks.
    pub sparse: &'a [bool],
    /// `[sequences][keep]`: a sparse sequence's selected blocks, ascending.
    pub blocks: &'a CudaSlice<i32>,
    /// `[sequences]`: a sparse sequence's place in its gathered run.
    pub last_row: &'a CudaSlice<i32>,
    /// The gathered rows, reused by one sequence after another.
    pub keys: &'a mut CudaSlice<u16>,
    pub values: &'a mut CudaSlice<u16>,
    /// Every sequence's read in one launch, in place of a gather and a read
    /// a sequence, when the caller built it.
    pub read: Option<BatchRead<'a>>,
}

/// The one-launch read of several query rows, each over the rows of a
/// cache its block list names
/// ([`Qwen4SelectKernels::read_batch_raw`](llmcuda_cuda::kernels::qwen4_step::Qwen4SelectKernels::read_batch_raw)):
/// its kernels, what each row reads, and partials for a launch of them. The
/// rows are a batched step's sequences, each with its own cache, or the
/// rows of one sequence's narrow pass. Offer it only where
/// [`GatedAttentionBlock::batch_read_geometry`] says the block takes it.
pub struct BatchRead<'a> {
    pub kernels: &'a llmcuda_cuda::kernels::qwen4_step::Qwen4SelectKernels,
    /// `[rows][3]`: the cache rows a row's block list names, the cache row
    /// the rest of its run starts at, and the rows it reads. A row that
    /// reads densely names none and starts at zero.
    pub shape: &'a CudaSlice<i32>,
    /// `[rows a launch][splits][q_heads]` partials, for as many rows as a
    /// launch carries
    /// ([`BATCH_SLOTS`](llmcuda_cuda::kernels::qwen4_step::BATCH_SLOTS)) or
    /// the pass has.
    pub partials: &'a mut AttnDecodeScratch,
}

impl GatedAttentionBlock {
    /// Whether a batch of `tokens` is wide enough to be worth the integer
    /// tensor-core path. Shared with [`crate::models::qwen35moe::block::gdn::GdnBlock`] so the
    /// two mixers never disagree about which arithmetic a pass is using.
    pub fn uses_tensor_cores(tokens: usize) -> bool {
        tokens >= MMA_SPLIT_TOKENS
    }

    /// Drop this block's repacked int8 weights and keep it off the fp16 tensor
    /// cores, forcing its four projections back to the fp32 kernels. See
    /// [`crate::models::qwen35moe::forward::Forward::disable_tensor_cores`].
    pub fn disable_tensor_cores(&mut self) {
        // Deliberately leave `weights.int8` intact: another shape may still
        // use it, and disabling this block is a shape-local A/B decision.
        self.int8 = None;
        self.no_tensor_cores = true;
    }

    pub(crate) fn enable_exact_decode(&mut self) {
        self.disable_tensor_cores();
        self.exact_decode_regime = true;
    }

    /// Whether this block has any repacked int8 weight resident.
    ///
    /// Per-projection: this is true when at least one of the four is on the
    /// integer path, not when all are. For
    /// `qwen35moe`, where every projection is Q8_0, the two readings agree.
    pub fn tensor_cores_enabled(&self) -> bool {
        self.int8.is_some()
    }

    /// This layer's repacked `w_qgate`, if that tensor is Q8_0 and this shape
    /// wants the tensor cores. `None` puts step 2 on the GEMV without
    /// touching the projections beside it.
    fn int8_qgate(&self) -> Option<(&MmaKernels, &CudaSlice<i8>, &CudaSlice<u16>)> {
        let i8w = self.int8.as_ref()?;
        let (q, s) = i8w.qgate.as_ref()?;
        Some((&i8w.mma, q, s))
    }

    /// This layer's repacked `w_k`. See [`Self::int8_qgate`].
    fn int8_k(&self) -> Option<(&MmaKernels, &CudaSlice<i8>, &CudaSlice<u16>)> {
        let i8w = self.int8.as_ref()?;
        let (q, s) = i8w.k.as_ref()?;
        Some((&i8w.mma, q, s))
    }

    /// This layer's repacked `w_v`. See [`Self::int8_qgate`].
    fn int8_v(&self) -> Option<(&MmaKernels, &CudaSlice<i8>, &CudaSlice<u16>)> {
        let i8w = self.int8.as_ref()?;
        let (q, s) = i8w.v.as_ref()?;
        Some((&i8w.mma, q, s))
    }

    /// This layer's repacked `w_out`. See [`Self::int8_qgate`].
    fn int8_out(&self) -> Option<(&MmaKernels, &CudaSlice<i8>, &CudaSlice<u16>)> {
        let i8w = self.int8.as_ref()?;
        let (q, s) = i8w.out.as_ref()?;
        Some((&i8w.mma, q, s))
    }

    /// Whether quantizing `normed` will be read by anything.
    ///
    /// Steps 2 and 5 share one quantization, so it is paid when any of
    /// qgate/k/v is on the integer path and skipped — along with its `xq`
    /// allocation — when none is.
    fn quantizes_normed(&self) -> bool {
        self.int8.as_ref().is_some_and(|i8w| i8w.any_from_normed())
    }

    /// Whether quantizing `gated` will be read by anything: step 11 alone.
    fn quantizes_gated(&self) -> bool {
        self.int8.as_ref().is_some_and(|i8w| i8w.out.is_some())
    }

    /// Force this block's decode step off the tensor-core split-precision
    /// kernel and back onto `attn_flash_decode_warp`'s per-key online
    /// softmax. See [`crate::models::qwen35moe::forward::Forward::disable_decode_mma`].
    pub fn disable_decode_mma(&mut self) {
        self.kernels.mixer.disable_decode_mma();
    }

    /// Select which occupancy width this block's tensor-core decode kernel
    /// uses. See [`crate::models::qwen35moe::forward::Forward::set_decode_mma_wpo`].
    pub fn set_decode_mma_wpo(&mut self, wpo: usize) {
        self.kernels.mixer.set_decode_mma_wpo(wpo);
    }

    /// Set how many blocks this block's tensor-core decode launches over
    /// its logical splits — `0` restores one block per split. Bit-identical
    /// scheduling knob; see the mixer's own doc and
    /// `docs/BENCHMARKS.md` for the wave arithmetic.
    pub fn set_decode_mma_blocks(&mut self, blocks: usize) {
        self.kernels.mixer.set_decode_mma_blocks(blocks);
    }

    /// Whether this pass stages fp16 operands rather than int8 ones: a
    /// tensor-core shape whose scratch carries the half stage and whose tensor
    /// cores have not been disabled.
    fn half_active(&self, sc: &AttnScratch) -> bool {
        !self.no_tensor_cores && Self::uses_tensor_cores(self.tokens) && sc.half.is_some()
    }

    /// Whether steps 2 and 5 need `normed` staged. On the half path every
    /// projection reads the staged operand, bf16 ones included.
    fn stages_normed(&self, sc: &AttnScratch) -> bool {
        self.half_active(sc) || self.quantizes_normed()
    }

    /// Whether step 11 needs `gated` staged. See [`Self::stages_normed`].
    fn stages_gated(&self, sc: &AttnScratch) -> bool {
        self.half_active(sc) || self.quantizes_gated()
    }

    /// Stage one scratch buffer as the tensor-core operand: rounded to fp16
    /// on the half path, quantized to int8 on the integer one.
    fn stage_activations(
        &self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        pick: ScratchPick,
        tokens: usize,
        k_dim: usize,
    ) -> Result<(), AttentionBlockError> {
        if !self.half_active(sc) {
            return self.quantize_activations(stream, sc, pick, tokens, k_dim);
        }
        let src = match pick {
            ScratchPick::Normed => &sc.normed,
            ScratchPick::Gated => &sc.gated,
        };
        let half = sc.half.as_mut().expect("half_active checked");
        half.stage(stream, src, tokens * k_dim)?;
        Ok(())
    }

    /// One of the four projections into `out`, by whichever path this shape
    /// and this tensor take: the fp16 tensor cores when the half stage is
    /// active (Q8_0 through its split repack, bf16 directly), else the
    /// integer tensor cores for a repacked Q8_0 tensor, else the GEMV over
    /// the stored format reading `src` in fp32.
    #[allow(clippy::too_many_arguments)]
    fn project_one(
        &self,
        k: &AttentionKernelSet,
        stream: &Arc<CudaStream>,
        half: Option<&mut crate::models::qwen35moe::block::half::HalfStage>,
        xq: Option<&(CudaSlice<i8>, CudaSlice<f32>)>,
        src: &CudaSlice<f32>,
        which: Proj,
        out: &mut CudaSlice<f32>,
        t: usize,
    ) -> Result<(), AttentionBlockError> {
        let q_dim = self.q_heads * self.head_dim;
        let kv_dim = self.kv_heads * self.head_dim;
        let w = &self.weights;
        let (k_dim, n_rows, bytes, format, exponent, int8, head) = match which {
            Proj::QGate => (
                self.hidden,
                2 * q_dim,
                &w.w_qgate,
                w.formats.qgate,
                w.bf16_exponents[0],
                self.int8_qgate(),
                &k.qgate,
            ),
            Proj::K => (
                self.hidden,
                kv_dim,
                &w.w_k,
                w.formats.k,
                w.bf16_exponents[1],
                self.int8_k(),
                &k.kv,
            ),
            Proj::V => (
                self.hidden,
                kv_dim,
                &w.w_v,
                w.formats.v,
                w.bf16_exponents[2],
                self.int8_v(),
                &k.kv,
            ),
            Proj::Out => (
                q_dim,
                self.hidden,
                &w.w_out,
                w.formats.out,
                w.bf16_exponents[3],
                self.int8_out(),
                &k.out,
            ),
        };
        if let Some(h) =
            half.filter(|_| !self.no_tensor_cores && Self::uses_tensor_cores(self.tokens))
        {
            let hw = match (int8, format) {
                (Some((_, q, scales)), _) => Some(HalfWeight::Q8_0 { q, scales }),
                (None, HeadFormat::Bf16) => Some(HalfWeight::Bf16 { bytes, exponent }),
                (None, HeadFormat::Q6K) if llmcuda_cuda::kernels::hgemm::K_QUANTS => {
                    Some(HalfWeight::Q6K { bytes })
                }
                (None, HeadFormat::Q5K) if llmcuda_cuda::kernels::hgemm::K_QUANTS => {
                    Some(HalfWeight::Q5K { bytes })
                }
                (None, HeadFormat::Q4K) if llmcuda_cuda::kernels::hgemm::K_QUANTS => {
                    Some(HalfWeight::Q4K { bytes })
                }
                _ => None,
            };
            if let Some(hw) = hw {
                h.project(stream, hw, out, k_dim, n_rows, t)?;
                return Ok(());
            }
        }
        if let Some((mma, wq, ws)) = int8 {
            let (xq, xs) = xq.expect("quantized before the first projection");
            mma.q8_0_proj_split_half(stream, wq, ws, xq, xs, out, k_dim, n_rows, t)?;
            return Ok(());
        }
        head.forward(stream, HeadTensor { bytes, format }, src, t, out)?;
        Ok(())
    }

    /// Quantize one scratch buffer to int8 for the projections that read it.
    ///
    /// Called twice per pass: once over `normed` for the three projections
    /// that contract over `hidden`, once over `gated` for the output
    /// projection that contracts over `q_dim`. The buffer is allocated once at
    /// the wider of the two so the second call cannot reallocate mid-pass,
    /// which `AGENTS.md` rule 6 forbids.
    fn quantize_activations(
        &self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        pick: ScratchPick,
        tokens: usize,
        k_dim: usize,
    ) -> Result<(), AttentionBlockError> {
        let widest = tokens * self.hidden.max(self.q_heads * self.head_dim);
        let need = tokens * k_dim;
        debug_assert!(need <= widest);
        if !sc.xq.as_ref().is_some_and(|(q, _)| q.len() >= need) {
            sc.xq = Some((
                Cuda::alloc_zeros::<i8>(stream, widest)?,
                Cuda::alloc_zeros::<f32>(stream, widest / 32)?,
            ));
        }
        let src = match pick {
            ScratchPick::Normed => &sc.normed,
            ScratchPick::Gated => &sc.gated,
        };
        let i8w = self.int8.as_ref().expect("caller checked");
        let (q, sc) = sc.xq.as_mut().expect("just allocated");
        i8w.mma.quantize_rows(stream, src, q, sc, tokens, k_dim)?;
        Ok(())
    }

    /// Resolve layer `layer`'s weights out of `weights` and allocate scratch.
    ///
    /// `rms_eps` is the file's `*.attention.layer_norm_rms_epsilon` and
    /// `rope_theta` its `*.rope.freq_base`; neither is in [`ModelConfig`], and
    /// guessing either produces a block that is finite and wrong, so both are
    /// arguments rather than constants.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kernels: Arc<AttentionKernelSet>,
        stream: &Arc<CudaStream>,
        weights: &DeviceWeights,
        file: &GgufFile,
        directory: &Directory<'_>,
        config: &ModelConfig,
        layer: u32,
        tokens: usize,
        rms_eps: f32,
        rope_theta: f32,
    ) -> Result<Self, AttentionBlockError> {
        let shared = Arc::new(Self::load_weights(
            stream, weights, file, directory, config, layer, false,
        )?);
        Self::from_shared(
            kernels, stream, shared, config, layer, tokens, rms_eps, rope_theta,
        )
    }

    /// [`Self::new`], with every projection the file holds in a quantized
    /// format other than Q8_0 encoded again as Q8_0 at load: for a layer
    /// whose exact values the caller gives up for the Q8_0 kernels, as
    /// `qwen4exp`'s draft block is (`qwen4exp/cuda/mtp.rs`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_as_q8_0(
        kernels: Arc<AttentionKernelSet>,
        stream: &Arc<CudaStream>,
        weights: &DeviceWeights,
        file: &GgufFile,
        directory: &Directory<'_>,
        config: &ModelConfig,
        layer: u32,
        tokens: usize,
        rms_eps: f32,
        rope_theta: f32,
    ) -> Result<Self, AttentionBlockError> {
        let shared = Arc::new(Self::load_weights(
            stream, weights, file, directory, config, layer, true,
        )?);
        Self::from_shared(
            kernels, stream, shared, config, layer, tokens, rms_eps, rope_theta,
        )
    }

    /// The three norms come out of the arena, the four projections out of
    /// the file: `directory` must have been resolved against `file`, and
    /// the arena need not hold the projections at all.
    fn load_weights(
        stream: &Arc<CudaStream>,
        weights: &DeviceWeights,
        file: &GgufFile,
        directory: &Directory<'_>,
        config: &ModelConfig,
        layer: u32,
        as_q8_0: bool,
    ) -> Result<AttentionLayerWeights, AttentionBlockError> {
        let a = config.attention;
        let hidden = config.hidden_size as usize;
        let head_dim = a.head_dim as usize;
        let q_heads = a.q_heads as usize;
        let kv_heads = a.kv_heads as usize;
        let q_dim = q_heads * head_dim;
        let kv_dim = kv_heads * head_dim;

        let h = hidden as u64;
        // Absent from the schema the directory was resolved against, on an
        // architecture with no layer norm.
        let w_input_norm = match directory.find(Role::InputNorm, Some(layer)) {
            Some(_) => Some(f32_weight(weights, stream, Role::InputNorm, layer, &[h])?),
            None => None,
        };
        let w_q_norm = f32_weight(weights, stream, Role::AttnQNorm, layer, &[head_dim as u64])?;
        let w_k_norm = f32_weight(weights, stream, Role::AttnKNorm, layer, &[head_dim as u64])?;
        let projection = |role: Role, dims: &[u64]| {
            projection_weight(file, directory, stream, role, layer, dims, as_q8_0)
        };
        let (w_qgate, f_qgate, e_qgate) = projection(Role::AttnQGate, &[h, 2 * q_dim as u64])?;
        let (w_k, f_k, e_k) = projection(Role::AttnK, &[h, kv_dim as u64])?;
        let (w_v, f_v, e_v) = projection(Role::AttnV, &[h, kv_dim as u64])?;
        let (w_out, f_out, e_out) = projection(Role::AttnOut, &[q_dim as u64, h])?;

        Ok(AttentionLayerWeights {
            w_input_norm,
            w_q_norm,
            w_k_norm,
            w_qgate,
            w_k,
            w_v,
            w_out,
            formats: ProjectionFormats {
                qgate: f_qgate,
                k: f_k,
                v: f_v,
                out: f_out,
            },
            bf16_exponents: [e_qgate, e_k, e_v, e_out],
            int8: Mutex::new(None),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_shared(
        kernels: Arc<AttentionKernelSet>,
        stream: &Arc<CudaStream>,
        weights: Arc<AttentionLayerWeights>,
        config: &ModelConfig,
        layer: u32,
        tokens: usize,
        rms_eps: f32,
        rope_theta: f32,
    ) -> Result<Self, AttentionBlockError> {
        let a = config.attention;
        let hidden = config.hidden_size as usize;
        let head_dim = a.head_dim as usize;
        let q_heads = a.q_heads as usize;
        let kv_heads = a.kv_heads as usize;
        let q_dim = q_heads * head_dim;
        let kv_dim = kv_heads * head_dim;

        // Build on demand at shape construction, not on the hot path. The
        // mutex makes concurrent reshape construction share the same repack.
        let int8 = if Self::uses_tensor_cores(tokens) && weights.formats.any_q8_0() {
            Some(shared_or_try_init(&weights.int8, || {
                let repacked = AttnInt8::repack(
                    Cuda::stream_device(stream),
                    stream,
                    weights.formats,
                    &weights.w_qgate,
                    &weights.w_k,
                    &weights.w_v,
                    &weights.w_out,
                    hidden * 2 * q_dim,
                    hidden * kv_dim,
                    q_dim * hidden,
                )?;
                // Publish the cache entry only after its producing stream has
                // finished. Concurrent shape construction may use another
                // stream, which otherwise has no dependency on these writes.
                Cuda::synchronize(stream)?;
                Ok::<_, AttentionBlockError>(repacked)
            })?)
        } else {
            None
        };

        Ok(Self {
            kernels,
            layer,
            tokens,
            hidden,
            q_heads,
            kv_heads,
            head_dim,
            rope_dim: a.rope_dim as usize,
            rms_eps,
            rope_theta,
            weights,
            int8,
            no_tensor_cores: false,
            exact_decode_regime: false,
            batch_fork: if std::env::var_os("LLMCUDA_ATTN_PREFILL_SERIAL").is_some() {
                None
            } else {
                let ctx = Cuda::stream_device(stream);
                Some((
                    vec![Cuda::new_stream(ctx)?, Cuda::new_stream(ctx)?],
                    Cuda::new_event(ctx, EventKind::Marker)?,
                    vec![
                        Cuda::new_event(ctx, EventKind::Marker)?,
                        Cuda::new_event(ctx, EventKind::Marker)?,
                    ],
                ))
            },
        })
    }

    pub(crate) fn shared_weights(&self) -> Arc<AttentionLayerWeights> {
        Arc::clone(&self.weights)
    }

    /// Which block this is.
    pub fn layer(&self) -> u32 {
        self.layer
    }

    /// Positions this block was sized for. See the module docs on why it is
    /// fixed.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Run the block over one self-contained window of `tokens` positions.
    ///
    /// `hidden_state` and `out` are both `[tokens][hidden]`, token-major, and
    /// may not alias — the residual add reads `hidden_state` after every
    /// projection has run, but `out` is written by a separate launch and
    /// aliasing would make the ordering a race rather than a dependency.
    ///
    /// `pos_offset` is the absolute position of token 0, which is what the
    /// rotary embedding rotates by and where this batch's keys and values are
    /// appended to `cache`. Query row `i` therefore attends to every key in
    /// `[0, pos_offset + i]` — this batch's own keys and every key the cache
    /// already held. `pos_offset == 0` is a cold prefill and `n_query == 1`
    /// with `pos_offset == n - 1` is a decode step; they are the same code.
    ///
    /// The keys written to the cache are the *roped* keys, and the values are
    /// the raw projections. That asymmetry is not an oversight: rotary is a
    /// function of absolute position, so a key rotated once at write time is
    /// correct for every later query, whereas rotating on read would redo the
    /// same work for the whole window on every step. Values are never rotated
    /// at all.
    /// Eight plain arguments rather than a config struct, for the reason the
    /// rest of this workspace gives: every one is a distinct per-call tensor or
    /// position, not related configuration.
    ///
    /// # Fewer rows than the block was built for
    ///
    /// `hidden_state` may hold fewer than [`Self::tokens`] rows — a prompt
    /// piece run through a wider pass (`Forward::run_prefix`). The block runs
    /// over exactly those rows, with `sc` narrowed to them for the call, so
    /// every length check below stays exact.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
        rope: RopeSource<'_>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), AttentionBlockError> {
        let t = hidden_state.len() / self.hidden;
        if t == 0 || t > self.tokens {
            expect_len("block input", hidden_state.len(), self.tokens * self.hidden)?;
        }
        if t == self.tokens || sc.tokens != self.tokens {
            return self.forward_rows(
                stream,
                sc,
                hidden_state,
                cache,
                pos_offset,
                positions,
                rope,
                out,
                t,
                None,
            );
        }
        let mut narrowed = sc.narrowed(stream, t);
        self.forward_rows(
            stream,
            narrowed.scratch(),
            hidden_state,
            cache,
            pos_offset,
            positions,
            rope,
            out,
            t,
            None,
        )
    }

    /// The geometry [`BatchRead`]'s kernel reads at, when it is the read
    /// this block otherwise makes a row at a time: a binary16 cache in the
    /// shape the split warp read takes, at every depth a row of `ix` reads
    /// — its gathered run, or all of a sequence still short of its budget.
    pub fn batch_read_geometry(
        &self,
        ix: llmcuda_cuda::kernels::qwen4::Indexer,
    ) -> Option<llmcuda_cuda::kernels::qwen4_step::ReadGeometry> {
        use llmcuda_cuda::kernels::qwen4_step::{Qwen4SelectKernels, ReadGeometry};
        let mixer = &self.kernels.mixer;
        let splits = mixer.warp_decode_splits(ix.max_rows_read())?;
        let geometry = ReadGeometry {
            q_heads: self.q_heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            scale: mixer.scale(),
            splits,
        };
        Qwen4SelectKernels::reads(ix, geometry).then_some(geometry)
    }

    /// [`Self::forward`], with each query row reading only the cache rows
    /// `sparse` names for it instead of every earlier position (`qwen4exp`
    /// past its indexer's budget).
    ///
    /// Everything but the attention read itself is [`Self::forward`]: the
    /// pass's keys and values are appended to `cache` as there. Then each
    /// row's selected rows are gathered into a dense run and the row attends
    /// over that run alone — one gather a cache half and one decode-shaped
    /// attention launch a row, so a wide pass pays a launch a row here where
    /// the dense read is one tile.
    ///
    /// `hidden_state` may hold fewer than [`Self::tokens`] rows, as
    /// [`Self::forward`]'s may.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_sparse(
        &mut self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
        rope: RopeSource<'_>,
        out: &mut CudaSlice<f32>,
        sparse: SparseRead<'_>,
    ) -> Result<(), AttentionBlockError> {
        let t = hidden_state.len() / self.hidden;
        if t == 0 || t > self.tokens {
            expect_len("block input", hidden_state.len(), self.tokens * self.hidden)?;
        }
        if t == self.tokens || sc.tokens != self.tokens {
            return self.forward_rows(
                stream,
                sc,
                hidden_state,
                cache,
                pos_offset,
                positions,
                rope,
                out,
                t,
                Some(sparse),
            );
        }
        let mut narrowed = sc.narrowed(stream, t);
        self.forward_rows(
            stream,
            narrowed.scratch(),
            hidden_state,
            cache,
            pos_offset,
            positions,
            rope,
            out,
            t,
            Some(sparse),
        )
    }

    /// The cache half of [`Self::forward`] alone: the rows' keys and values
    /// projected, the keys normed and rotated, and both appended to `cache`
    /// at the rows' positions — steps 1, 5, 6, 7 (for the key) and 8, each
    /// the launch [`Self::forward`] makes for it, so the rows written are
    /// the rows it would write. Nothing is read from the cache and no
    /// output is made.
    ///
    /// For a layer whose output over these rows nothing reads and whose
    /// cache something later does: `qwen4exp`'s draft block given the
    /// positions its trunk has kept (`qwen4exp/cuda/mtp.rs`).
    ///
    /// `hidden_state` may hold fewer than [`Self::tokens`] rows, as
    /// [`Self::forward`]'s may.
    #[allow(clippy::too_many_arguments)]
    pub fn write_cache(
        &mut self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
        rope: RopeSource<'_>,
    ) -> Result<(), AttentionBlockError> {
        let t = hidden_state.len() / self.hidden;
        if t == 0 || t > self.tokens {
            expect_len("block input", hidden_state.len(), self.tokens * self.hidden)?;
        }
        if t == self.tokens || sc.tokens != self.tokens {
            return self.write_cache_rows(
                stream,
                sc,
                hidden_state,
                cache,
                pos_offset,
                positions,
                rope,
                t,
            );
        }
        let mut narrowed = sc.narrowed(stream, t);
        self.write_cache_rows(
            stream,
            narrowed.scratch(),
            hidden_state,
            cache,
            pos_offset,
            positions,
            rope,
            t,
        )
    }

    /// [`Self::write_cache`] over `t` rows, against scratch sized for
    /// exactly `t`.
    #[allow(clippy::too_many_arguments)]
    fn write_cache_rows(
        &mut self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
        rope: RopeSource<'_>,
        t: usize,
    ) -> Result<(), AttentionBlockError> {
        expect_len("block input", hidden_state.len(), t * self.hidden)?;
        if pos_offset + t > cache.max_seq {
            return Err(AttentionBlockError::CacheExhausted {
                position: pos_offset,
                tokens: t,
                max_seq: cache.max_seq,
            });
        }
        let k = Arc::clone(&self.kernels);
        self.normalize_input(&k, stream, hidden_state, &mut sc.normed, t)?;
        if self.stages_normed(sc) {
            self.stage_activations(stream, sc, ScratchPick::Normed, t, self.hidden)?;
        }
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::K,
            &mut sc.key,
            t,
        )?;
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::V,
            &mut sc.value,
            t,
        )?;
        k.ops.rms_norm(
            stream,
            &sc.key,
            &self.weights.w_k_norm,
            &mut sc.key_normed,
            t * self.kv_heads,
            self.head_dim,
            self.rms_eps,
        )?;
        match rope {
            RopeSource::Scalar(base) => k.mixer.rope(
                stream,
                &sc.key_normed,
                &mut sc.key_roped,
                t,
                self.kv_heads,
                self.rope_dim,
                base,
                self.rope_theta,
            )?,
            RopeSource::PerToken(mrope) => k.mixer.rope_imrope(
                stream,
                &sc.key_normed,
                &mut sc.key_roped,
                t,
                self.kv_heads,
                self.rope_dim,
                mrope,
                llmcuda_kernels::mrope::QWEN3_6_SECTIONS,
                self.rope_theta,
            )?,
        }
        k.mixer.append_kv(
            stream,
            &sc.key_roped,
            &sc.value,
            &mut cache.k,
            &mut cache.v,
            t,
            cache.max_seq,
            positions,
        )?;
        Ok(())
    }

    /// Step 1 of every pass: RMSNorm over the block input, or a copy of it
    /// where the architecture has no input norm.
    fn normalize_input(
        &self,
        k: &AttentionKernelSet,
        stream: &Arc<CudaStream>,
        input: &CudaSlice<f32>,
        normed: &mut CudaSlice<f32>,
        t: usize,
    ) -> Result<(), AttentionBlockError> {
        match &self.weights.w_input_norm {
            Some(w) => k
                .ops
                .rms_norm(stream, input, w, normed, t, self.hidden, self.rms_eps)?,
            None => Cuda::copy(stream, input, 0, normed, 0, t * self.hidden)?,
        }
        Ok(())
    }

    /// [`Self::forward`] over `t` rows, against scratch sized for exactly
    /// `t`.
    #[allow(clippy::too_many_arguments)]
    fn forward_rows(
        &mut self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
        rope: RopeSource<'_>,
        out: &mut CudaSlice<f32>,
        t: usize,
        sparse: Option<SparseRead<'_>>,
    ) -> Result<(), AttentionBlockError> {
        let hidden_elems = t * self.hidden;
        let q_dim = self.q_heads * self.head_dim;
        expect_len("block input", hidden_state.len(), hidden_elems)?;
        expect_len("block output", out.len(), hidden_elems)?;
        if pos_offset + t > cache.max_seq {
            return Err(AttentionBlockError::CacheExhausted {
                position: pos_offset,
                tokens: t,
                max_seq: cache.max_seq,
            });
        }

        // Cloned rather than borrowed: `quantize_activations` needs `&mut
        // self`, and an outstanding `&self.kernels` would make that a conflict
        // for the whole pass. The clone is one atomic increment on an `Arc`.
        let k = Arc::clone(&self.kernels);

        // 1. RMSNorm over the residual stream.
        self.normalize_input(&k, stream, hidden_state, &mut sc.normed, t)?;

        // 2. The packed query+gate projection.
        //
        // Steps 2 and 5 all read `normed` and all contract over `hidden`, so
        // one quantization serves three projections.
        if self.stages_normed(sc) {
            self.stage_activations(stream, sc, ScratchPick::Normed, t, self.hidden)?;
        }
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::QGate,
            &mut sc.packed,
            t,
        )?;

        // 3. Deinterleave. See the module docs: this is the step that is a
        //    different model if it is done as a halves split.
        k.mixer
            .split_query_and_gate(stream, &sc.packed, &mut sc.query, &mut sc.gate, t)?;

        // 4. Per-head RMSNorm on the query.
        k.ops.rms_norm(
            stream,
            &sc.query,
            &self.weights.w_q_norm,
            &mut sc.query_normed,
            t * self.q_heads,
            self.head_dim,
            self.rms_eps,
        )?;

        // 5. Key and value projections, off the same normed input — and off
        //    the same quantization of it that step 2 already paid for.
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::K,
            &mut sc.key,
            t,
        )?;
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::V,
            &mut sc.value,
            t,
        )?;

        // 6. Per-head RMSNorm on the key. The value is not normed.
        k.ops.rms_norm(
            stream,
            &sc.key,
            &self.weights.w_k_norm,
            &mut sc.key_normed,
            t * self.kv_heads,
            self.head_dim,
            self.rms_eps,
        )?;

        // 7. Partial rotary, on the query and the key only, before the GQA
        //    broadcast — hence two head counts.
        for (src, dst, heads) in [
            (&sc.query_normed, &mut sc.query_roped, self.q_heads),
            (&sc.key_normed, &mut sc.key_roped, self.kv_heads),
        ] {
            match rope {
                RopeSource::Scalar(base) => k.mixer.rope(
                    stream,
                    src,
                    dst,
                    t,
                    heads,
                    self.rope_dim,
                    base,
                    self.rope_theta,
                )?,
                RopeSource::PerToken(mrope) => k.mixer.rope_imrope(
                    stream,
                    src,
                    dst,
                    t,
                    heads,
                    self.rope_dim,
                    mrope,
                    llmcuda_kernels::mrope::QWEN3_6_SECTIONS,
                    self.rope_theta,
                )?,
            }
        }

        // 8. Append this batch's keys and values to the cache, at the absolute
        //    positions they belong to. One kernel for both halves, reading the
        //    position from the device — two `cuMemcpyDtoDAsync` calls into
        //    host-computed slices would be the same traffic but bake a
        //    host-chosen destination address into the launch, which cannot be
        //    replayed from a CUDA graph.
        k.mixer.append_kv(
            stream,
            &sc.key_roped,
            &sc.value,
            &mut cache.k,
            &mut cache.v,
            t,
            cache.max_seq,
            positions,
        )?;

        // 9. Causal GQA attention over the whole cached window, not just this
        //    batch. `n_keys` is the filled length; the cache buffer itself is
        //    longer and the kernel reads none of the tail.
        //
        //    A few query rows go one at a time through the flash-decode
        //    split instead of together through a prefill tile. The prefill
        //    kernels take their parallelism from the query axis: at twelve
        //    rows the GQA-shared kernel launches `kv_heads` blocks — two, on
        //    a 72-SM card — and scans the whole window with them, measuring
        //    433 us a layer where twelve decode launches take about 13 us
        //    each. The split shape carries its own parallelism in the key
        //    axis, which is the axis a verify pass actually has.
        //
        //    Row `i` sits at `pos_offset + i` and attends to `pos_offset + i
        //    + 1` keys, which is the same causal bound the tiled kernels
        //    apply; step 8 has already appended every row's K and V, so the
        //    window each row reads is complete.
        let masked = sparse.as_ref().is_some_and(|s| {
            use llmcuda_cuda::kernels::qwen4_attn::{MIN_ROWS, MaskedAttention};
            s.masked.is_some()
                && t >= MIN_ROWS
                && MaskedAttention::serves(s.indexer)
                && !self.exact_decode_regime
        });
        if masked {
            // One launch for the pass: every row scans the window the dense
            // kernel scans and keeps the blocks its bitmap names.
            let sparse = sparse.expect("checked above");
            let read = sparse.masked.expect("checked above");
            read.kernels.build_mask(
                stream,
                sparse.indexer,
                sparse.blocks,
                read.mask,
                positions,
                t,
                read.words,
                read.walk,
            )?;
            read.kernels.forward(
                stream,
                sparse.indexer,
                &sc.query_roped,
                &cache.k,
                &cache.v,
                &mut sc.pregate,
                read.mask,
                read.words,
                t,
                cache.max_seq,
                positions,
                read.walk,
            )?;
        } else if let Some(SparseRead {
            indexer,
            blocks,
            read: Some(read),
            ..
        }) = sparse
        {
            // A launch for as many rows as it carries, each reading this
            // cache through its own block list, and one for their merges.
            use llmcuda_cuda::kernels::qwen4_step::BATCH_SLOTS;
            let ix = indexer;
            let geometry =
                self.batch_read_geometry(ix)
                    .ok_or(AttentionBlockError::BufferShape {
                        what: "attention geometry for the one-launch read",
                        expected: 0,
                        actual: self.head_dim,
                    })?;
            let (k_at, v_at) = (
                Cuda::address(&cache.k, stream).raw(),
                Cuda::address(&cache.v, stream).raw(),
            );
            for first in (0..t).step_by(BATCH_SLOTS) {
                let n = (t - first).min(BATCH_SLOTS);
                // SAFETY: rows `first..first + n` of the `[t][q_dim]` query
                // and output, of `[t][keep]` and of `[t][3]`, which the
                // scratch sizes or the kernel's own length checks cover.
                let (q_n, mut pregate_n, blocks_n, shape_n) = unsafe {
                    (
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &sc.query_roped,
                            first * q_dim,
                            n * q_dim,
                        ),
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &sc.pregate,
                            first * q_dim,
                            n * q_dim,
                        ),
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            blocks,
                            first * ix.keep,
                            n * ix.keep,
                        ),
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            read.shape,
                            first * 3,
                            n * 3,
                        ),
                    )
                };
                let (acc, m, l) = read.partials.partials_mut();
                // SAFETY: the one cache, live and binary16, a slot a row;
                // the rows its shapes and block lists name are at or below
                // the pass's own positions, appended above.
                unsafe {
                    read.kernels.read_batch_raw(
                        stream,
                        ix,
                        geometry,
                        &q_n,
                        acc,
                        m,
                        l,
                        &blocks_n,
                        &shape_n,
                        &[k_at; BATCH_SLOTS][..n],
                        &[v_at; BATCH_SLOTS][..n],
                    )
                }
                .map_err(AttentionBlockError::Sparse)?;
                k.mixer.decode_combine_batch(
                    stream,
                    read.partials,
                    &mut pregate_n,
                    n,
                    geometry.splits,
                )?;
            }
        } else if let Some(sparse) = sparse {
            let ix = sparse.indexer;
            for i in 0..t {
                let p = pos_offset + i;
                let (blocks, rows) = (ix.blocks_read(p), ix.rows_read(p));
                // SAFETY: row `i` of `[t][keep]`, of `[t]`, and of the
                // `[t][q_dim]` query and output, all checked by the kernels'
                // own length checks or sized by the scratch.
                let chosen = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        sparse.blocks,
                        i * ix.keep,
                        ix.keep,
                    )
                };
                let last = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, sparse.last_row, i, 1)
                };
                for (src, dst, words) in [
                    (&cache.k, &mut *sparse.keys, cache.k_row),
                    (&cache.v, &mut *sparse.values, cache.v_row),
                ] {
                    sparse
                        .kernels
                        .gather_rows(
                            stream,
                            src,
                            dst,
                            &chosen,
                            words,
                            blocks,
                            ix.block,
                            ix.tail_start(p),
                            rows,
                        )
                        .map_err(AttentionBlockError::Sparse)?;
                }
                let q_i = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &sc.query_roped,
                        i * q_dim,
                        q_dim,
                    )
                };
                let mut pregate_i = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &sc.pregate, i * q_dim, q_dim)
                };
                // The query is the last row of its own run: it attends to
                // `rows` keys, as a decode step at position `rows - 1`.
                k.mixer.forward(
                    stream,
                    &mut sc.decode[0],
                    &q_i,
                    sparse.keys,
                    sparse.values,
                    &mut pregate_i,
                    1,
                    ix.max_rows_read(),
                    rows,
                    &last,
                )?;
            }
        } else if t > 1
            && (self.exact_decode_regime
                || (t <= ROW_DECODE_MAX_QUERY && k.mixer.decode_split_is_available()))
        {
            k.mixer
                .row_positions(stream, positions, &mut sc.row_positions, t)?;
            for i in 0..t {
                let q_i = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &sc.query_roped,
                        i * q_dim,
                        q_dim,
                    )
                };
                let pos_i = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &sc.row_positions, i, 1)
                };
                let mut pregate_i = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &sc.pregate, i * q_dim, q_dim)
                };
                k.mixer.forward(
                    stream,
                    &mut sc.decode[0],
                    &q_i,
                    &cache.k,
                    &cache.v,
                    &mut pregate_i,
                    1,
                    cache.max_seq,
                    pos_offset + i + 1,
                    &pos_i,
                )?;
            }
        } else {
            k.mixer.forward(
                stream,
                &mut sc.decode[0],
                &sc.query_roped,
                &cache.k,
                &cache.v,
                &mut sc.pregate,
                t,
                cache.max_seq,
                pos_offset + t,
                positions,
            )?;
        }

        // 10. The output gate.
        k.ops.sigmoid_gate(
            stream,
            &sc.pregate,
            &sc.gate,
            &mut sc.gate_sigmoid,
            &mut sc.gated,
            t,
            q_dim,
            GateShape::Elementwise,
        )?;

        // 11. Output projection. Contracts over `q_dim`, not `hidden`, and
        //     reads the gated core output — so it re-quantizes rather than
        //     reusing what step 2 produced.
        if self.stages_gated(sc) {
            self.stage_activations(stream, sc, ScratchPick::Gated, t, q_dim)?;
        }
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.gated,
            Proj::Out,
            &mut sc.projected,
            t,
        )?;

        // 12. Residual.
        k.ops
            .add(stream, hidden_state, &sc.projected, out, hidden_elems)?;

        Ok(())
    }

    /// Batched decode: `caches.len()` independent one-token sequences,
    /// advanced by amortizing every weight-bound projection across all of
    /// them and looping only the steps that read a **position** or a
    /// **sequence's own cache** — [`Self::forward`]'s steps 7, 8 and 9.
    ///
    /// # Why this split, and not [`Self::forward`] called `caches.len()` times
    ///
    /// Steps 1, 2, 4, 5, 6, 10, 11 and 12 have no notion of position or
    /// state at all: the input norm, the four Q8_0 projections, the
    /// deinterleave and the two per-head norms are a pure function of that
    /// token's own activations, contracting the same weight regardless of
    /// which sequence the token belongs to or where in its sequence it sits.
    /// Batching them the way a multi-token prefill chunk already does reads
    /// `w_qgate`, `w_k`, `w_v` and `w_out` once for the whole batch instead
    /// of once per sequence — measured, calling [`Self::forward`] per
    /// sequence instead paid the full ~29 MB per-layer weight read
    /// `caches.len()` times over, which was the largest single cost the
    /// batched-decode benchmark found. See
    /// `docs/BENCHMARKS.md`.
    ///
    /// Rotary position, the key/value append and the causal attention read
    /// cannot batch the same way: rotary needs each token's own absolute
    /// position and the mixer kernels' `positions` argument is one scalar a
    /// launch rotates *every* token in the call by (correct for a prefill
    /// chunk, where every token is a later position of the *same* sequence,
    /// and wrong for `N` different sequences at `N` unrelated positions).
    /// Those three steps loop once per sequence instead, each a one-token
    /// call against that sequence's own cache and its own device-resident
    /// position — exactly [`Self::forward`]'s own decode shape, just run
    /// `caches.len()` times rather than folded into the batch. None of the
    /// three touches a weight, so the loop costs small fixed-size launches,
    /// not weight re-reads.
    ///
    /// `hidden_state` and `out` are `[caches.len()][hidden]`, token `i`
    /// belonging to `caches[i]`. `pos_offsets[i]` and `positions[i]` are that
    /// sequence's own absolute position, host value and device scalar
    /// respectively — see [`Self::forward`]'s docs on what each is for.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_decode(
        &mut self,
        stream: &Arc<CudaStream>,
        secondary_streams: &[Arc<CudaStream>],
        fork: &CudaEvent,
        joins: &[CudaEvent],
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        caches: &mut [&mut KvCache],
        pos_offsets: &[usize],
        positions: &[&CudaSlice<i32>],
        rope_positions: &[&CudaSlice<i32>],
        out: &mut CudaSlice<f32>,
    ) -> Result<(), AttentionBlockError> {
        self.batch_decode(
            stream,
            secondary_streams,
            Some(fork),
            joins,
            sc,
            hidden_state,
            caches,
            pos_offsets,
            positions,
            rope_positions,
            out,
            None,
        )
    }

    /// [`Self::forward_batch_decode`] on one stream, with the sequences
    /// `sparse` marks reading only the cache rows it names for them
    /// (`qwen4exp` past its indexer's budget): their rows are gathered and
    /// attended over as [`Self::forward_sparse`] does for a row of a pass,
    /// one sequence after another through the same gathered scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_decode_sparse(
        &mut self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        caches: &mut [&mut KvCache],
        pos_offsets: &[usize],
        positions: &[&CudaSlice<i32>],
        rope_positions: &[&CudaSlice<i32>],
        out: &mut CudaSlice<f32>,
        sparse: SparseBatch<'_>,
    ) -> Result<(), AttentionBlockError> {
        self.batch_decode(
            stream,
            &[],
            None,
            &[],
            sc,
            hidden_state,
            caches,
            pos_offsets,
            positions,
            rope_positions,
            out,
            Some(sparse),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn batch_decode(
        &mut self,
        stream: &Arc<CudaStream>,
        secondary_streams: &[Arc<CudaStream>],
        fork: Option<&CudaEvent>,
        joins: &[CudaEvent],
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        caches: &mut [&mut KvCache],
        pos_offsets: &[usize],
        positions: &[&CudaSlice<i32>],
        rope_positions: &[&CudaSlice<i32>],
        out: &mut CudaSlice<f32>,
        mut sparse: Option<SparseBatch<'_>>,
    ) -> Result<(), AttentionBlockError> {
        let n = caches.len();
        let t = self.tokens;
        if t != n {
            return Err(AttentionBlockError::BufferShape {
                what: "batch decode caches",
                expected: t,
                actual: n,
            });
        }
        if pos_offsets.len() != n || positions.len() != n {
            return Err(AttentionBlockError::BufferShape {
                what: "batch decode positions",
                expected: n,
                actual: pos_offsets.len().min(positions.len()),
            });
        }
        let hidden_elems = t * self.hidden;
        let q_dim = self.q_heads * self.head_dim;
        let kv_dim = self.kv_heads * self.head_dim;
        expect_len("block input", hidden_state.len(), hidden_elems)?;
        expect_len("block output", out.len(), hidden_elems)?;
        for (i, cache) in caches.iter().enumerate() {
            if pos_offsets[i] + 1 > cache.max_seq {
                return Err(AttentionBlockError::CacheExhausted {
                    position: pos_offsets[i],
                    tokens: 1,
                    max_seq: cache.max_seq,
                });
            }
        }

        let k = Arc::clone(&self.kernels);

        // 1. RMSNorm over the residual stream. No position, no state: batches
        //    over every sequence's row in one launch.
        self.normalize_input(&k, stream, hidden_state, &mut sc.normed, t)?;

        // 2. The packed query+gate projection. See the method docs: this is
        //    the weight read batching exists to amortize.
        if self.stages_normed(sc) {
            self.stage_activations(stream, sc, ScratchPick::Normed, t, self.hidden)?;
        }
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::QGate,
            &mut sc.packed,
            t,
        )?;

        // 3. Deinterleave. No position, no state: batches.
        k.mixer
            .split_query_and_gate(stream, &sc.packed, &mut sc.query, &mut sc.gate, t)?;

        // 4. Per-head RMSNorm on the query. Batches.
        k.ops.rms_norm(
            stream,
            &sc.query,
            &self.weights.w_q_norm,
            &mut sc.query_normed,
            t * self.q_heads,
            self.head_dim,
            self.rms_eps,
        )?;

        // 5. Key and value projections. The other half of the weight read
        //    batching exists to amortize.
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::K,
            &mut sc.key,
            t,
        )?;
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::V,
            &mut sc.value,
            t,
        )?;

        // 6. Per-head RMSNorm on the key. Batches.
        k.ops.rms_norm(
            stream,
            &sc.key,
            &self.weights.w_k_norm,
            &mut sc.key_normed,
            t * self.kv_heads,
            self.head_dim,
            self.rms_eps,
        )?;

        // 7. Rotary on the query and the key, and the cache append, for
        //    every sequence in one launch — three launches per sequence
        //    become one per step, on the main stream before the fork. Each
        //    sequence's positions and caches ride in as pointer slots, the
        //    idiom the GDN step kernels use, so the captured graph sees
        //    stable pointers. Above the slot count the per-sequence launches
        //    below carry it, same arithmetic.
        let batched_rope_append = n <= llmcuda_cuda::kernels::attention::STEP_SLOTS;
        if batched_rope_append {
            let row = kv_dim;
            for cache in caches.iter() {
                if cache.k.len() < cache.max_seq * row || cache.v.len() < cache.max_seq * row {
                    return Err(AttentionBlockError::BufferShape {
                        what: "batch decode kv cache",
                        expected: cache.max_seq * row,
                        actual: cache.k.len().min(cache.v.len()),
                    });
                }
            }
            let rope_ptrs: Vec<u64> = rope_positions
                .iter()
                .map(|p| Cuda::address(p, stream).raw())
                .collect();
            let pos_ptrs: Vec<u64> = positions
                .iter()
                .map(|p| Cuda::address(p, stream).raw())
                .collect();
            let k_ptrs: Vec<u64> = caches
                .iter()
                .map(|c| Cuda::address(&c.k, stream).raw())
                .collect();
            let v_ptrs: Vec<u64> = caches
                .iter()
                .map(|c| Cuda::address(&c.v, stream).raw())
                .collect();
            // SAFETY: each position pointer is a live one-element `i32`
            // buffer held by the caller for this call; each cache pointer is
            // a live `max_seq * kv_dim` cache checked just above, held
            // mutably through `caches` and distinct per sequence; the
            // activation buffers are `[t][width]` with `t == n`, checked by
            // `AttnScratch::new`.
            unsafe {
                k.mixer.rope_append_batch_raw(
                    stream,
                    &sc.query_normed,
                    &mut sc.query_roped,
                    &sc.key_normed,
                    &mut sc.key_roped,
                    &sc.value,
                    &rope_ptrs,
                    &pos_ptrs,
                    &k_ptrs,
                    &v_ptrs,
                    self.rope_dim,
                    self.rope_theta,
                )?;
            }
        }

        // 9, for `qwen4exp`'s batched step: every sequence's read in one
        // launch and their merges in another, each sequence a plane of the
        // grid reading its own cache through its block list. A gather and a
        // read a sequence, one after another, is what follows otherwise;
        // the partials and so the output are the same.
        let mut read_all = false;
        if let Some(sp) = sparse.as_mut()
            && let Some(read) = sp.read.as_mut()
        {
            let geometry = self
                .batch_read_geometry(sp.indexer)
                .filter(|_| batched_rope_append && secondary_streams.is_empty())
                .ok_or(AttentionBlockError::BufferShape {
                    what: "sequences the one-launch read carries",
                    expected: llmcuda_cuda::kernels::attention::STEP_SLOTS,
                    actual: n,
                })?;
            let k_ptrs: Vec<u64> = caches
                .iter()
                .map(|c| Cuda::address(&c.k, stream).raw())
                .collect();
            let v_ptrs: Vec<u64> = caches
                .iter()
                .map(|c| Cuda::address(&c.v, stream).raw())
                .collect();
            let (acc, m, l) = read.partials.partials_mut();
            // SAFETY: each cache pointer is a live binary16 cache of
            // `max_seq` rows, held mutably through `caches` for this call
            // and checked above; the caller's shapes and block lists name
            // rows up to the sequence's position, which the step's append
            // has just written.
            unsafe {
                read.kernels.read_batch_raw(
                    stream,
                    sp.indexer,
                    geometry,
                    &sc.query_roped,
                    acc,
                    m,
                    l,
                    sp.blocks,
                    read.shape,
                    &k_ptrs,
                    &v_ptrs,
                )
            }
            .map_err(AttentionBlockError::Sparse)?;
            k.mixer.decode_combine_batch(
                stream,
                read.partials,
                &mut sc.pregate,
                n,
                geometry.splits,
            )?;
            read_all = true;
        }

        debug_assert!(secondary_streams.is_empty() || secondary_streams.len() == n - 1);
        debug_assert_eq!(joins.len(), secondary_streams.len());
        if let Some(fork) = fork.filter(|_| !secondary_streams.is_empty() && !read_all) {
            Cuda::record_event(fork, stream)?;
            for secondary in secondary_streams {
                Cuda::wait_event(secondary, fork)?;
            }
        }

        // Queue auxiliary rows first so they are ready to issue as soon as
        // the main stream reaches the fork. Row zero is submitted last on
        // the already-busy main stream.
        for i in (0..if read_all { 0 } else { n }).rev() {
            let sequence_stream = if i == 0 || secondary_streams.is_empty() {
                stream
            } else {
                &secondary_streams[i - 1]
            };
            // SAFETY: `i < n = t`; `self.q_heads * self.head_dim` and
            // `self.kv_heads * self.head_dim` are `sc.query_normed`'s/
            // `sc.query_roped`'s and `sc.key_normed`'s/`sc.key_roped`'s own
            // per-token widths, and `kv_dim` is `sc.value`'s, all checked by
            // `AttnScratch::new` against `tokens * width`.
            let mut q_roped_i = unsafe {
                crate::device::cuda::viewslice::subslice(
                    sequence_stream,
                    &sc.query_roped,
                    i * q_dim,
                    q_dim,
                )
            };
            if !batched_rope_append {
                let q_normed_i = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        sequence_stream,
                        &sc.query_normed,
                        i * q_dim,
                        q_dim,
                    )
                };
                k.mixer.rope(
                    sequence_stream,
                    &q_normed_i,
                    &mut q_roped_i,
                    1,
                    self.q_heads,
                    self.rope_dim,
                    rope_positions[i],
                    self.rope_theta,
                )?;

                let k_normed_i = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        sequence_stream,
                        &sc.key_normed,
                        i * kv_dim,
                        kv_dim,
                    )
                };
                let mut k_roped_i = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        sequence_stream,
                        &sc.key_roped,
                        i * kv_dim,
                        kv_dim,
                    )
                };
                k.mixer.rope(
                    sequence_stream,
                    &k_normed_i,
                    &mut k_roped_i,
                    1,
                    self.kv_heads,
                    self.rope_dim,
                    rope_positions[i],
                    self.rope_theta,
                )?;

                let value_i = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        sequence_stream,
                        &sc.value,
                        i * kv_dim,
                        kv_dim,
                    )
                };
                k.mixer.append_kv(
                    sequence_stream,
                    &k_roped_i,
                    &value_i,
                    &mut caches[i].k,
                    &mut caches[i].v,
                    1,
                    caches[i].max_seq,
                    positions[i],
                )?;
            }

            let mut pregate_i = unsafe {
                crate::device::cuda::viewslice::subslice(
                    sequence_stream,
                    &sc.pregate,
                    i * q_dim,
                    q_dim,
                )
            };
            if let Some(sp) = sparse.as_mut().filter(|sp| sp.sparse[i]) {
                let ix = sp.indexer;
                let p = pos_offsets[i];
                let (blocks, rows) = (ix.blocks_read(p), ix.rows_read(p));
                // SAFETY: row `i` of `[n][keep]` and of `[n]`, both sized by
                // the caller for `n` sequences.
                let chosen = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        sequence_stream,
                        sp.blocks,
                        i * ix.keep,
                        ix.keep,
                    )
                };
                let last = unsafe {
                    crate::device::cuda::viewslice::subslice(sequence_stream, sp.last_row, i, 1)
                };
                for (src, dst, words) in [
                    (&caches[i].k, &mut *sp.keys, caches[i].k_row),
                    (&caches[i].v, &mut *sp.values, caches[i].v_row),
                ] {
                    sp.kernels
                        .gather_rows(
                            sequence_stream,
                            src,
                            dst,
                            &chosen,
                            words,
                            blocks,
                            ix.block,
                            ix.tail_start(p),
                            rows,
                        )
                        .map_err(AttentionBlockError::Sparse)?;
                }
                // The query is the last row of its own gathered run.
                k.mixer.forward(
                    sequence_stream,
                    &mut sc.decode[i],
                    &q_roped_i,
                    sp.keys,
                    sp.values,
                    &mut pregate_i,
                    1,
                    ix.max_rows_read(),
                    rows,
                    &last,
                )?;
            } else {
                k.mixer.forward(
                    sequence_stream,
                    &mut sc.decode[i],
                    &q_roped_i,
                    &caches[i].k,
                    &caches[i].v,
                    &mut pregate_i,
                    1,
                    caches[i].max_seq,
                    pos_offsets[i] + 1,
                    positions[i],
                )?;
            }
            if !secondary_streams.is_empty() && i > 0 {
                Cuda::record_event(&joins[i - 1], sequence_stream)?;
            }
        }
        for join in joins.iter().filter(|_| !read_all) {
            Cuda::wait_event(stream, join)?;
        }

        // 10. The output gate. No position, no state: batches.
        k.ops.sigmoid_gate(
            stream,
            &sc.pregate,
            &sc.gate,
            &mut sc.gate_sigmoid,
            &mut sc.gated,
            t,
            q_dim,
            GateShape::Elementwise,
        )?;

        // 11. Output projection. The third weight read batching amortizes.
        if self.stages_gated(sc) {
            self.stage_activations(stream, sc, ScratchPick::Gated, t, q_dim)?;
        }
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.gated,
            Proj::Out,
            &mut sc.projected,
            t,
        )?;

        // 12. Residual. Batches.
        k.ops
            .add(stream, hidden_state, &sc.projected, out, hidden_elems)?;

        Ok(())
    }

    /// Batched prefill for independent equal-length chunks. Weight-bound
    /// projections run over the flattened sequence-major rows; rotary, KV
    /// append, and attention remain sequence-local.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_prefill(
        &mut self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        caches: &mut [&mut KvCache],
        chunk_tokens: usize,
        pos_offsets: &[usize],
        positions: &[&CudaSlice<i32>],
        rope_positions: &[&CudaSlice<i32>],
        out: &mut CudaSlice<f32>,
    ) -> Result<(), AttentionBlockError> {
        let n = caches.len();
        if n == 0 || chunk_tokens == 0 || n * chunk_tokens != self.tokens {
            return Err(AttentionBlockError::BufferShape {
                what: "batch prefill tokens",
                expected: self.tokens,
                actual: n * chunk_tokens,
            });
        }
        if pos_offsets.len() != n || positions.len() != n {
            return Err(AttentionBlockError::BufferShape {
                what: "batch prefill positions",
                expected: n,
                actual: pos_offsets.len().min(positions.len()),
            });
        }
        let total = self.tokens;
        let hidden_elems = total * self.hidden;
        let q_dim = self.q_heads * self.head_dim;
        let kv_dim = self.kv_heads * self.head_dim;
        expect_len("block input", hidden_state.len(), hidden_elems)?;
        expect_len("block output", out.len(), hidden_elems)?;
        for (i, c) in caches.iter().enumerate() {
            if pos_offsets[i] + chunk_tokens > c.max_seq {
                return Err(AttentionBlockError::CacheExhausted {
                    position: pos_offsets[i],
                    tokens: chunk_tokens,
                    max_seq: c.max_seq,
                });
            }
            // The attention kernels take the sequence's starting position as
            // one device scalar and add the row index internally.
            expect_len("batch prefill position", positions[i].len(), 1)?;
        }
        let k = Arc::clone(&self.kernels);
        self.normalize_input(&k, stream, hidden_state, &mut sc.normed, total)?;
        if self.stages_normed(sc) {
            self.stage_activations(stream, sc, ScratchPick::Normed, total, self.hidden)?;
        }
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::QGate,
            &mut sc.packed,
            total,
        )?;
        k.mixer
            .split_query_and_gate(stream, &sc.packed, &mut sc.query, &mut sc.gate, total)?;
        k.ops.rms_norm(
            stream,
            &sc.query,
            &self.weights.w_q_norm,
            &mut sc.query_normed,
            total * self.q_heads,
            self.head_dim,
            self.rms_eps,
        )?;
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::K,
            &mut sc.key,
            total,
        )?;
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::V,
            &mut sc.value,
            total,
        )?;
        k.ops.rms_norm(
            stream,
            &sc.key,
            &self.weights.w_k_norm,
            &mut sc.key_normed,
            total * self.kv_heads,
            self.head_dim,
            self.rms_eps,
        )?;
        // The per-sequence chains below — rope, the cache append, the causal
        // attention — touch disjoint scratch slices and each sequence's own
        // cache, so they are forked onto side streams and rejoined before the
        // batch-wide gate. See the `batch_fork` field for why. The fork event
        // orders them after the last shared input written above
        // (`key_normed`); each join orders the main stream after that
        // sequence's `pregate` slice is complete.
        let fork_streams = match self.batch_fork.as_ref() {
            Some((streams, fork, _)) if n > 1 => {
                Cuda::record_event(fork, stream)?;
                for side in streams.iter().take(n - 1) {
                    Cuda::wait_event(side, fork)?;
                }
                Some(streams)
            }
            _ => None,
        };
        for i in 0..n {
            // Sequence 0 stays on the main stream; the rest round-robin the
            // side streams (two cover the N=3 serving shape exactly, wider
            // batches share them and serialize pairwise, still correct).
            let seq_stream: &Arc<CudaStream> = match (i, fork_streams) {
                (0, _) | (_, None) => stream,
                (_, Some(streams)) => &streams[(i - 1) % streams.len()],
            };
            let base = i * chunk_tokens;
            let qn = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.query_normed,
                    base * q_dim,
                    chunk_tokens * q_dim,
                )
            };
            let mut qr = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.query_roped,
                    base * q_dim,
                    chunk_tokens * q_dim,
                )
            };
            let kn = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.key_normed,
                    base * kv_dim,
                    chunk_tokens * kv_dim,
                )
            };
            let mut kr = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.key_roped,
                    base * kv_dim,
                    chunk_tokens * kv_dim,
                )
            };
            k.mixer.rope(
                seq_stream,
                &qn,
                &mut qr,
                chunk_tokens,
                self.q_heads,
                self.rope_dim,
                rope_positions[i],
                self.rope_theta,
            )?;
            k.mixer.rope(
                seq_stream,
                &kn,
                &mut kr,
                chunk_tokens,
                self.kv_heads,
                self.rope_dim,
                rope_positions[i],
                self.rope_theta,
            )?;
            let val = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.value,
                    base * kv_dim,
                    chunk_tokens * kv_dim,
                )
            };
            k.mixer.append_kv(
                seq_stream,
                &kr,
                &val,
                &mut caches[i].k,
                &mut caches[i].v,
                chunk_tokens,
                caches[i].max_seq,
                positions[i],
            )?;
            let mut pg = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &sc.pregate,
                    base * q_dim,
                    chunk_tokens * q_dim,
                )
            };
            // A narrow chunk is a speculative verify window, not a
            // prefill: see step 9 of `forward` for why those rows go one at
            // a time through the flash-decode split. `sc.decode[i]`, not
            // `[0]` — these sequences may be on side streams, and the split
            // path is the one that writes that scratch. A batch wider than
            // the scratch (which is capped at the serving maximum) takes the
            // tiled kernel for its tail rather than sharing a slot.
            if chunk_tokens > 1
                && i < sc.decode.len()
                && (self.exact_decode_regime
                    || (chunk_tokens <= ROW_DECODE_MAX_QUERY
                        && k.mixer.decode_split_is_available()))
            {
                let mut rows = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &sc.row_positions,
                        base,
                        chunk_tokens,
                    )
                };
                k.mixer
                    .row_positions(seq_stream, positions[i], &mut rows, chunk_tokens)?;
                for j in 0..chunk_tokens {
                    let q_j = unsafe {
                        crate::device::cuda::viewslice::subslice(stream, &qr, j * q_dim, q_dim)
                    };
                    let pos_j =
                        unsafe { crate::device::cuda::viewslice::subslice(stream, &rows, j, 1) };
                    let mut pg_j = unsafe {
                        crate::device::cuda::viewslice::subslice(stream, &pg, j * q_dim, q_dim)
                    };
                    k.mixer.forward(
                        seq_stream,
                        &mut sc.decode[i],
                        &q_j,
                        &caches[i].k,
                        &caches[i].v,
                        &mut pg_j,
                        1,
                        caches[i].max_seq,
                        pos_offsets[i] + j + 1,
                        &pos_j,
                    )?;
                }
            } else {
                k.mixer.forward(
                    seq_stream,
                    &mut sc.decode[0],
                    &qr,
                    &caches[i].k,
                    &caches[i].v,
                    &mut pg,
                    chunk_tokens,
                    caches[i].max_seq,
                    pos_offsets[i] + chunk_tokens,
                    positions[i],
                )?;
            }
        }
        if let (Some(streams), Some((_, _, joins))) = (fork_streams, self.batch_fork.as_ref()) {
            for (side, join) in streams.iter().zip(joins).take(n - 1) {
                Cuda::record_event(join, side)?;
                Cuda::wait_event(stream, join)?;
            }
        }
        k.ops.sigmoid_gate(
            stream,
            &sc.pregate,
            &sc.gate,
            &mut sc.gate_sigmoid,
            &mut sc.gated,
            total,
            q_dim,
            GateShape::Elementwise,
        )?;
        if self.stages_gated(sc) {
            self.stage_activations(stream, sc, ScratchPick::Gated, total, q_dim)?;
        }
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.gated,
            Proj::Out,
            &mut sc.projected,
            total,
        )?;
        k.ops
            .add(stream, hidden_state, &sc.projected, out, hidden_elems)?;
        Ok(())
    }
}

/// Upload a projection into a typed buffer, keeping its format.
///
/// The two model files do not agree on that format: `qwen35moe` stores all
/// four projections Q8_0, while `qwen35` stores `attn_q`, `attn_k` and
/// `attn_v` as bf16 and only `attn_output` as Q8_0. Reading it out of the
/// placement rather than assuming it is what lets one block serve both — and
/// what makes a third format fail by name instead of being unpacked as
/// something it is not.
///
/// Uploaded straight from the mapped file: this is the tensor's only copy
/// on the device, so the arena is not consulted and need not hold it.
///
/// With `as_q8_0`, a tensor in any other quantized format is encoded again
/// as Q8_0 on its way up (`llmcuda_kernels::quant::requantize_q8_0`), so
/// that it takes the tensor cores at prefill width: a change to its values,
/// which only a caller that has decided to give them up asks for.
fn projection_weight(
    file: &GgufFile,
    directory: &Directory<'_>,
    stream: &Arc<CudaStream>,
    role: Role,
    layer: u32,
    dims: &[u64],
    as_q8_0: bool,
) -> Result<(CudaSlice<u8>, HeadFormat, i32), AttentionBlockError> {
    let entry = directory
        .find(role, Some(layer))
        .ok_or(AttentionBlockError::MissingWeight { role, layer })?;
    let found = entry.info.ggml_type;
    if as_q8_0 && !matches!(found, GgmlType::Q8_0 | GgmlType::Bf16 | GgmlType::F16) {
        if entry.info.dims != dims {
            return Err(AttentionBlockError::WrongShape {
                role,
                layer,
                expected: dims.to_vec(),
                found: entry.info.dims.clone(),
            });
        }
        let bytes = file
            .tensor_bytes(&entry.spec.name)
            .ok_or(AttentionBlockError::MissingWeight { role, layer })?;
        let q8 = llmcuda_kernels::quant::requantize_q8_0(found, bytes)
            .map_err(|_| AttentionBlockError::WrongQuant { role, layer, found })?;
        return Ok((Cuda::upload(stream, q8.as_slice())?, HeadFormat::Q8_0, 0));
    }
    let format = match entry.info.ggml_type {
        GgmlType::Q8_0 => HeadFormat::Q8_0,
        GgmlType::Bf16 => HeadFormat::Bf16,
        GgmlType::Q6K => HeadFormat::Q6K,
        GgmlType::F16 => HeadFormat::F16,
        // The projection kernels' fallback body reads these as it reads
        // Q6_K: in fp32 at every width, with no tensor-core form.
        GgmlType::Q4_0 => HeadFormat::Q4_0,
        GgmlType::Q4K => HeadFormat::Q4K,
        GgmlType::Q5K => HeadFormat::Q5K,
        found => {
            return Err(AttentionBlockError::WrongQuant { role, layer, found });
        }
    };
    if entry.info.dims != dims {
        return Err(AttentionBlockError::WrongShape {
            role,
            layer,
            expected: dims.to_vec(),
            found: entry.info.dims.clone(),
        });
    }
    let bytes = file
        .tensor_bytes(&entry.spec.name)
        .ok_or(AttentionBlockError::MissingWeight { role, layer })?;
    // Only the bf16 tensors take a scale on their way to fp16; reading the
    // max of every other format here would be load time for nothing.
    let exponent = if format == HeadFormat::Bf16 {
        bf16_half_exponent(bytes)
    } else {
        0
    };
    Ok((Cuda::upload(stream, bytes)?, format, exponent))
}

/// Copy a resident f32 norm vector into a typed buffer.
fn f32_weight(
    weights: &DeviceWeights,
    stream: &Arc<CudaStream>,
    role: Role,
    layer: u32,
    dims: &[u64],
) -> Result<CudaSlice<f32>, AttentionBlockError> {
    let placement = weights
        .find(role, Some(layer))
        .ok_or(AttentionBlockError::MissingWeight { role, layer })?;
    if placement.ggml_type != GgmlType::F32 {
        return Err(AttentionBlockError::WrongQuant {
            role,
            layer,
            found: placement.ggml_type,
        });
    }
    if placement.dims != dims {
        return Err(AttentionBlockError::WrongShape {
            role,
            layer,
            expected: dims.to_vec(),
            found: placement.dims.clone(),
        });
    }
    let bytes = weights.arena().read(stream, &placement.alloc)?;
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    Ok(Cuda::upload(stream, values.as_slice())?)
}

/// Layers of `config` that are this block shape.
///
/// Derived from the pattern rather than listed, so a config change cannot
/// leave a hardcoded list behind. For Qwen3.6 this is 3, 7, ... 39.
pub fn attention_layers(config: &ModelConfig) -> impl Iterator<Item = u32> + '_ {
    (0..config.num_layers).filter(move |&l| l % config.pattern_period == config.attention_offset)
}

impl From<super::moe::MoeBlockError> for AttentionBlockError {
    fn from(e: super::moe::MoeBlockError) -> Self {
        Self::K2(e)
    }
}
impl From<llmcuda_cuda::kernels::moe::MoeError> for AttentionBlockError {
    fn from(e: llmcuda_cuda::kernels::moe::MoeError) -> Self {
        Self::K2(e.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::pinned::Pinned;
    use llmcuda_model::config::LayerKind;

    #[test]
    fn snapshots_copy_each_half_in_its_own_row_width() {
        if !llmcuda_cuda::device::driver_available() {
            println!("SKIPPED: no CUDA driver present");
            return;
        }
        let Ok(ctx) = Cuda::open(0) else {
            println!("SKIPPED: could not create CUDA context");
            return;
        };
        let stream = Cuda::default_stream(&ctx);
        // One q8_0 block per position: 32 codes and one scale are 17 words,
        // against 32 for the binary16 half.
        let formats = KvFormats {
            k: KvFormat::Q8_0,
            v: KvFormat::F16,
        };
        let (kv_dim, max_seq) = (32, 8);
        let mut source = KvCache::with_formats(&stream, kv_dim, max_seq, formats).unwrap();
        let mut destination = KvCache::with_formats(&stream, kv_dim, max_seq, formats).unwrap();
        assert_eq!(source.row_words(), (17, 32));
        assert_eq!(source.bytes(), (max_seq * (17 + 32) * 2) as u64);
        let keys: Vec<u16> = (0..max_seq * 17).map(|i| i as u16 + 7).collect();
        let values: Vec<u16> = (0..max_seq * 32).map(|i| i as u16 + 3000).collect();
        Cuda::copy_from_host(&stream, &keys, &mut source.k, 0).unwrap();
        Cuda::copy_from_host(&stream, &values, &mut source.v, 0).unwrap();
        // SAFETY: snapshot_range_into writes every element that is read.
        let mut prefix = unsafe {
            HostKvPrefix {
                k: Pinned::new::<Cuda>(&ctx, max_seq * 17).unwrap(),
                v: Pinned::new::<Cuda>(&ctx, max_seq * 32).unwrap(),
            }
        };
        let (start, positions) = (2, 7);
        source
            .snapshot_range_into(&stream, start, positions, &mut prefix)
            .unwrap();
        destination
            .restore_prefix(&stream, &prefix, start, positions)
            .unwrap();
        for (device, expected, row) in [(&destination.k, &keys, 17), (&destination.v, &values, 32)]
        {
            let actual = Cuda::download(&stream, device).unwrap();
            let live = start * row..positions * row;
            assert_eq!(&actual[live.clone()], &expected[live.clone()]);
            assert!(actual[..live.start].iter().all(|&w| w == 0));
            assert!(actual[live.end..].iter().all(|&w| w == 0));
        }
    }

    #[test]
    fn partial_snapshot_copies_only_live_kv_and_keeps_cross_stream_ordering() {
        if !llmcuda_cuda::device::driver_available() {
            println!("SKIPPED: no CUDA driver present");
            return;
        }
        let ctx = match Cuda::open(0) {
            Ok(ctx) => ctx,
            Err(error) => {
                println!("SKIPPED: could not create CUDA context: {error}");
                return;
            }
        };
        let capture = Cuda::new_stream(&ctx).unwrap();
        let restore = Cuda::new_stream(&ctx).unwrap();
        let mut source = KvCache::with_kv_dim(&capture, 8, 8).unwrap();
        let mut destination = KvCache::with_kv_dim(&restore, 8, 8).unwrap();
        let keys: Vec<u16> = (0..64).map(|i| i + 10).collect();
        let values: Vec<u16> = (0..64).map(|i| i + 1000).collect();
        Cuda::copy_from_host(&capture, &keys, &mut source.k, 0).unwrap();
        Cuda::copy_from_host(&capture, &values, &mut source.v, 0).unwrap();
        // SAFETY: initialize all host elements before any access or transfer.
        let mut prefix = unsafe {
            HostKvPrefix {
                k: Pinned::new::<Cuda>(&ctx, 64).unwrap(),
                v: Pinned::new::<Cuda>(&ctx, 64).unwrap(),
            }
        };
        for (start, positions) in [(0, 0), (1, 4), (0, 8)] {
            Cuda::host_slice_mut(prefix.k.on_mut::<Cuda>().unwrap())
                .unwrap()
                .fill(0x5a5a);
            Cuda::host_slice_mut(prefix.v.on_mut::<Cuda>().unwrap())
                .unwrap()
                .fill(0x5a5a);
            Cuda::copy_from_host(&restore, &[0xcdabu16; 64], &mut destination.k, 0).unwrap();
            Cuda::copy_from_host(&restore, &[0xcdabu16; 64], &mut destination.v, 0).unwrap();
            source
                .snapshot_range_into(&capture, start, positions, &mut prefix)
                .unwrap();
            // No host synchronization between capture and restoration: the
            // pinned event must carry the dependency to the second stream.
            destination
                .restore_prefix(&restore, &prefix, start, positions)
                .unwrap();
            Cuda::synchronize(&restore).unwrap();
            let first = start * 8;
            let elements = (positions - start) * 8;
            for (host, device, expected) in [
                (&prefix.k, &destination.k, &keys),
                (&prefix.v, &destination.v, &values),
            ] {
                let host = Cuda::host_slice(host.on::<Cuda>().unwrap()).unwrap();
                assert_eq!(&host[..elements], &expected[first..first + elements]);
                assert!(host[elements..].iter().all(|&v| v == 0x5a5a));
                let actual = Cuda::download(&restore, device).unwrap();
                Cuda::synchronize(&restore).unwrap();
                assert_eq!(
                    &actual[first..first + elements],
                    &expected[first..first + elements]
                );
                assert!(actual[..first].iter().all(|&v| v == 0xcdab));
                assert!(actual[first + elements..].iter().all(|&v| v == 0xcdab));
            }
        }
    }
    #[test]
    fn the_attention_layers_are_the_ten_the_pattern_implies() {
        let config = ModelConfig::qwen3_6_35b_a3b();
        let layers: Vec<u32> = attention_layers(&config).collect();
        assert_eq!(layers, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
        assert_eq!(layers.len(), 10);
        for &l in &layers {
            assert_eq!(config.layer_kind(l), LayerKind::GatedAttention);
        }
        // And nothing else is.
        for l in 0..config.num_layers {
            assert_eq!(
                layers.contains(&l),
                config.layer_kind(l) == LayerKind::GatedAttention,
                "layer {l} disagrees with ModelConfig::layer_kind",
            );
        }
    }

    #[test]
    fn a_lazy_repack_is_built_once_and_shared() {
        let slot = Mutex::new(None);
        let first = shared_or_try_init(&slot, || Ok::<_, ()>(17)).unwrap();
        let second = shared_or_try_init(&slot, || Ok::<_, ()>(99)).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(*second, 17);
    }

    #[test]
    fn a_failed_lazy_repack_can_be_retried() {
        let slot = Mutex::new(None);
        assert!(shared_or_try_init::<u32, _>(&slot, || Err("failed")).is_err());
        let recovered = shared_or_try_init(&slot, || Ok::<_, &str>(23)).unwrap();
        assert_eq!(*recovered, 23);
    }
}
