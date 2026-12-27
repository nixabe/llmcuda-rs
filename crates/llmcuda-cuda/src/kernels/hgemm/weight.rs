//! The weight formats it reads.

use super::low_bit::LowBit;
use crate::dev::CudaSlice;

/// The power of two a bf16 tensor is scaled by before its fp16 conversion:
/// the largest that keeps its max-abs `amax` under 2^15, so every value at
/// least 2^-30 of the max stays an fp16 normal and converts exactly. Zero
/// for an all-zero tensor.
pub fn bf16_half_exponent(bf16: &[u8]) -> i32 {
    let amax = bf16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16).abs())
        .filter(|v| v.is_finite())
        .fold(0.0f32, f32::max);
    if amax == 0.0 {
        return 0;
    }
    14 - amax.log2().floor() as i32
}

/// Which stored format a weight operand is in.
#[derive(Debug, Clone, Copy)]
pub enum HalfWeight<'a> {
    /// Split Q8_0: int8 `[N][K]` and fp16 scales `[N][K/32]`.
    Q8_0 {
        q: &'a CudaSlice<i8>,
        scales: &'a CudaSlice<u16>,
    },
    /// Q8_0 in records ([`q8_records`](super::tiles::q8_records)): the values of [`Self::Q8_0`],
    /// laid out a tile of sixteen rows at a time. Contracted where
    /// [`Q8_RECORDS`](super::tiles::Q8_RECORDS) says so, by [`HgemmKernels::gemm`](super::kernels::HgemmKernels::gemm) and the dense
    /// decode GEMM; the result is that of [`Self::Q8_0`] bit for bit.
    Q8Records {
        q: &'a CudaSlice<i8>,
        scales: &'a CudaSlice<u16>,
    },
    /// bf16 `[N][K]` as raw bytes, converted at `2^exponent` (see
    /// [`bf16_half_exponent`]) and rescaled in the epilogue.
    Bf16 {
        bytes: &'a CudaSlice<u8>,
        exponent: i32,
    },
    /// NVFP4 `[N][K]`: `K / 64` blocks of 36 bytes a row. The staged
    /// weights are the stored values exactly; `scale` (a per-matrix factor,
    /// such as an expert's) multiplies the fp32 result.
    ///
    /// `partner` is 0 for rows as ggml stores them, or the row distance
    /// between tile partners of a stack repacked by [`nv4_tile_major`](super::tiles::nv4_tile_major)
    /// (grouped launches only).
    Nvfp4 {
        bytes: &'a CudaSlice<u8>,
        scale: f32,
        partner: usize,
    },
    /// IQ2_S `[N][K]`, tile-major ([`iq2s_tile_major`](super::tiles::iq2s_tile_major)) with partners
    /// `partner` rows apart; `grid` is the format's codebook, 1,024 entries
    /// of eight magnitude bytes. Staged as `fp16(code * fp16(step))`, the
    /// step being the sub-block's `d * (2 ls + 1) / 8`. Grouped and decode
    /// launches only.
    Iq2S {
        bytes: &'a CudaSlice<u8>,
        grid: &'a CudaSlice<u64>,
        scale: f32,
        partner: usize,
    },
    /// Q2_0 `[N][K]`, tile-major ([`q2_0_tile_major`](super::tiles::q2_0_tile_major)) with partners
    /// `partner` rows apart; the staged weights are the stored values
    /// exactly. Grouped and decode launches only.
    Q2_0 {
        bytes: &'a CudaSlice<u8>,
        scale: f32,
        partner: usize,
    },
    /// Raw GGUF Q6_K `[N][K]` (210 bytes per 256 elements, `K % 256 == 0`).
    /// Dense launches only, on backends where [`K_QUANTS`](super::kernels::K_QUANTS) is true.
    Q6K { bytes: &'a CudaSlice<u8> },
    /// Raw GGUF Q5_K `[N][K]` (176 bytes per 256 elements, `K % 256 == 0`).
    /// Dense launches only, on backends where [`K_QUANTS`](super::kernels::K_QUANTS) is true.
    Q5K { bytes: &'a CudaSlice<u8> },
    /// Raw GGUF Q4_K `[N][K]` (144 bytes per 256 elements, `K % 256 == 0`).
    /// Dense launches only, on backends where [`K_QUANTS`](super::kernels::K_QUANTS) is true.
    Q4K { bytes: &'a CudaSlice<u8> },
    /// IQ4_XS `[N][K]` (136 bytes per 256 elements, `K % 256 == 0`) with
    /// each sub-block's indices in sequence order ([`iq4xs_sequential`](super::tiles::iq4xs_sequential)).
    /// Staged as `fp16(value * fp16(step))`, the step being the
    /// sub-block's `d * (ls - 32)`. Dense launches only, on backends where
    /// [`K_QUANTS`](super::kernels::K_QUANTS) is true.
    Iq4Xs { bytes: &'a CudaSlice<u8> },
    /// IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S or Q6_K `[N][K]`, sorted by field
    /// ([`LowBit::planes`], `K % 256 == 0`), with the codebooks of
    /// [`LowBit::codebooks`]. The staged weights are the correctly rounded
    /// fp16 of the stored value less its power of two
    /// ([`LowBit::unit`]), which multiplies the fp32 result; Q6_K's are
    /// rounded twice, the step first, as [`Self::Q6K`]'s. Dense launches
    /// only, on backends where [`K_QUANTS`](super::kernels::K_QUANTS) is
    /// true.
    LowBit {
        format: LowBit,
        bytes: &'a CudaSlice<u8>,
        codebooks: &'a CudaSlice<u64>,
    },
}
