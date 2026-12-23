//! The head's shape and the weight formats it reads.

use cudarc::driver::CudaSlice;

use super::kernels::{MAX_BATCH_TILE, SM_COUNT, WARPS_PER_SM};

/// Elements per Q8_0 block, and serialized bytes per block.
///
/// Duplicated from [`super::super::dequant`] rather than imported for the same
/// reason [`super::super::moe`] duplicates them: a change there must not silently
/// alter this module's alignment validation.
pub(super) const QK8_0: usize = 32;

pub(super) const BLOCK_Q8_0_BYTES: usize = 34;

/// Elements per k-quant superblock, and serialized bytes per Q6_K superblock.
/// Duplicated for the same reason as the Q8_0 pair above.
pub(super) const QK_K: usize = 256;

pub(super) const BLOCK_Q6_K_BYTES: usize = 210;

/// The remaining block geometries, same provenance: `ggml-common.h`'s
/// `block_q4_0`, `block_q4_K` and `block_q5_K` static asserts.
pub(super) const QK4_0: usize = 32;

pub(super) const BLOCK_Q4_0_BYTES: usize = 18;

pub(super) const BLOCK_Q4_K_BYTES: usize = 144;

pub(super) const BLOCK_Q5_K_BYTES: usize = 176;

/// How a tensor this kernel family reads is stored in the GGUF.
///
/// Both models put their per-layer projections and their LM head through this
/// same GEMV, and the two files do not agree on the format:
/// `Qwen3.6-35B-A3B-UD-Q6_K_XL` stores all of them Q8_0, while
/// `Qwen3.8-27B-UD-Q8_K_XL` stores `output.weight`, every `attn_q`/`attn_k`/
/// `attn_v` and `nextn.eh_proj` as bf16 and everything else Q8_0. So the
/// format travels with the pointer, read out of the file's own tensor
/// directory, rather than being a property of the kernel or of the model.
///
/// Neither shipped file uses Q6_K here; the ordinary *uniform* community
/// quant of either architecture does, for every tensor including the head,
/// and that is who [`Self::Q6K`] is for. It takes the fallback body — no
/// staging, no row tile — and it does not reach the split-int8 tensor-core
/// repack at all, so a file quantized that way trades prefill throughput for
/// loading. See `docs/MODEL.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadFormat {
    /// 32 quants and one fp16 delta per 34-byte block.
    Q8_0,
    /// A dense 2-byte truncated fp32. Widening is a shift, so it is exact.
    Bf16,
    /// "K-quant" 6-bit: 256 quants, 16 int8 group scales and one fp16
    /// super-scale per 210-byte superblock.
    Q6K,
    /// A dense IEEE half. Unlike bf16 the widening is a real conversion, so
    /// it needs `cvt.f32.f16` rather than a shift.
    F16,
    /// Legacy 4-bit: 32 codes and one fp16 delta per 18-byte block, centred
    /// by -8. The two nibbles of a byte are elements `j` and `j + 16`.
    Q4_0,
    /// "K-quant" 4-bit, **affine**: 256 codes over eight 32-element groups,
    /// each with a packed 6-bit scale *and min*, over two fp16 super-scales.
    Q4K,
    /// "K-quant" 5-bit: as [`Self::Q4K`] plus a separate high-bit plane.
    Q5K,
}

impl HeadFormat {
    /// The format a GGUF type code names, or `None` if this kernel family
    /// does not read it.
    pub const fn from_ggml(name: &str) -> Option<Self> {
        // `GgmlType` lives in `llmcuda-gguf`, which `llmcuda-cuda` does not depend
        // on, so the mapping is by name at the one call site that has both.
        match name.as_bytes() {
            b"q8_0" => Some(Self::Q8_0),
            b"bf16" => Some(Self::Bf16),
            b"q6_K" => Some(Self::Q6K),
            b"f16" => Some(Self::F16),
            b"q4_0" => Some(Self::Q4_0),
            b"q4_K" => Some(Self::Q4K),
            b"q5_K" => Some(Self::Q5K),
            _ => None,
        }
    }
}

/// A weight tensor for [`LmHeadKernels::forward`](super::kernels::LmHeadKernels::forward), with its storage format.
#[derive(Clone, Copy)]
pub struct HeadTensor<'a> {
    /// The tensor exactly as it appears in the file.
    pub bytes: &'a CudaSlice<u8>,
    /// How to unpack it.
    pub format: HeadFormat,
}

impl<'a> HeadTensor<'a> {
    /// A Q8_0 tensor — the common case, and what every `qwen35moe` tensor is.
    pub fn q8_0(bytes: &'a CudaSlice<u8>) -> Self {
        Self {
            bytes,
            format: HeadFormat::Q8_0,
        }
    }
}

/// The LM head shape this instance is compiled and sized for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmHeadGeometry {
    /// Residual stream width (2048).
    pub hidden: usize,
    /// Output vocabulary (248,320, and untied from the input embedding).
    pub vocab: usize,
    /// Largest token count any single step may present.
    ///
    /// Sizes the caller's `hidden_states` and `logits` buffers; the launch
    /// shape itself depends only on `vocab`.
    pub max_tokens: usize,
}

impl LmHeadGeometry {
    /// The real Qwen3.6 LM head, for `max_tokens` per step.
    pub const fn qwen3_6(max_tokens: usize) -> Self {
        Self {
            hidden: 2048,
            vocab: 248_320,
            max_tokens,
        }
    }

    /// Serialized bytes per vocabulary row **at Q8_0** (2,176 at the real
    /// geometry).
    ///
    /// Qwen3.6's head is Q8_0; Qwen3.8's is bf16, for which the figure is
    /// `hidden * 2` — a GB/s number computed with the wrong one is off by
    /// 1.88x.
    pub const fn row_bytes(&self) -> usize {
        self.hidden / QK8_0 * BLOCK_Q8_0_BYTES
    }

    /// Serialized bytes of the whole head at Q8_0 (540,344,320 at the real
    /// geometry). See [`Self::row_bytes`].
    pub const fn weight_bytes(&self) -> usize {
        self.vocab * self.row_bytes()
    }

    /// Weight elements (508,559,360 at the real geometry).
    pub const fn elements(&self) -> usize {
        self.vocab * self.hidden
    }

    /// How many times the grid oversubscribes the card's resident warps.
    ///
    /// One warp per row against 72 SMs x 32 resident warps. This is the
    /// number that makes split-K pointless here; see the module docs.
    pub const fn occupancy_surplus(&self) -> usize {
        self.vocab / (SM_COUNT * WARPS_PER_SM)
    }

    /// Passes over the weight tensor a batch of `tokens` costs.
    ///
    /// There is a compiled entry point for every tile from 1 to
    /// [`MAX_BATCH_TILE`], so [`LmHeadKernels::forward`](super::kernels::LmHeadKernels::forward)'s decomposition is
    /// simply `ceil(tokens / MAX_BATCH_TILE)`: 37 prefill tokens cost five
    /// passes over the 540 MB tensor rather than thirty-seven.
    pub const fn weight_passes(&self, tokens: usize) -> usize {
        tokens.div_ceil(MAX_BATCH_TILE)
    }

    /// Weight bytes a batch of `tokens` actually pulls across the bus.
    ///
    /// The denominator of any honest GB/s figure for this kernel: it is
    /// [`Self::weight_bytes`] times [`Self::weight_passes`], not times the
    /// token count.
    pub const fn weight_bytes_read(&self, tokens: usize) -> usize {
        self.weight_passes(tokens) * self.weight_bytes()
    }
}
