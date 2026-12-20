//! Weight-only GEMM on Turing's fp16 tensor cores, for prefill-width
//! projections whose weights are Q8_0 or bf16.
//!
//! `out[m][n] (+)= alpha * sum_k half(x[m][k]) * half(w[n][k])`, fp32
//! accumulate, where `half(w)` is the correctly rounded fp16 of the stored
//! weight: `q * d` for the split-int8 Q8_0 layout `MmaKernels::repack_q8_0_half`
//! produces (`wq` `[N][K]` int8, `ws` `[N][K/32]` fp16 bits), or the bf16 value
//! times a per-tensor power of two for a bf16 tensor, undone by `alpha`.
//!
//! # Why not the integer tensor cores
//!
//! `mma_q8_0_proj_split` feeds `m8n8k16` int8 MMAs, but Q8_0 carries a scale
//! per 32 weights and the activation carries one per 32 values, so every 8x8
//! accumulator is converted to float and rescaled after every two
//! instructions. Measured at the 27B's prefill shapes it reaches ~44 TOP/s;
//! cuBLASLt's fp16 GEMM over the same shapes sustains 62-83 TFLOP/s on the
//! same card (`bench_hgemm`). Dequantizing the *weights* to fp16 once per staged
//! tile moves the scale out of the contraction: each staged weight is reused
//! by every token in the block's tile, and the `m16n8k8` fp16 MMA accumulates
//! a whole K in fp32 with no epilogue until the end. It is also the more
//! accurate path — activations are rounded to fp16 (11-bit significand)
//! instead of quantized to int8 against a block absmax.
//!
//! A bf16 tensor has no tensor-core path on Turing at all; converting its
//! values to fp16 is exact once they are scaled into fp16's normal range, and
//! a power-of-two scale chosen from the tensor's own max-abs
//! ([`bf16_half_exponent`]) does that for all but a few subnormal-tiny values
//! of the shipped files.
//!
//! # Tiling
//!
//! 128 tokens by `4 * WN` weight rows per block, eight warps as 2 (tokens) x 4
//! (rows), 64 x `WN` per warp; `WN` is 64 for wide outputs and 32 where a
//! 256-row tile would leave the card's SMs idle. K advances 32 at a time
//! through two shared stages, XOR-swizzled rather than padded, with the next
//! stage prefetched into registers while the current one is consumed — Turing
//! has no `cp.async` — so a k-step costs one barrier. Blocks walk the output
//! in column groups of four so neighbours share weight tiles in L2, and a
//! grid that would leave the card's last wave mostly idle splits the
//! contraction across `blockIdx.z` into fp32 partials summed in a fixed order
//! ([`HgemmKernels::plan`]).

use super::hgemm_library::{Library, LibraryError};
use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use std::sync::Arc;

/// Tokens per block tile.
pub const HGEMM_BM: usize = 128;

/// Token slots a tile of [`HgemmKernels::gemm_grouped_packed`] may hold on
/// this backend. [`HGEMM_BM`] is always one of them.
pub const GROUPED_TILES: &[usize] = crate::dev::GROUPED_TILES;
/// Contraction elements per stage; also the Q8_0 block, so one scale a row.
pub const HGEMM_BK: usize = 32;
/// Whether this backend contracts [`HalfWeight::Q8Records`]. Where it does,
/// a dense Q8_0 matrix is better held that way ([`q8_records`]).
pub const Q8_RECORDS: bool = crate::dev::Q8_RECORDS;
/// Whether this backend contracts raw GGUF K-quants (`Q6_K`, `Q5_K`, `Q4_K`),
/// and IQ4_XS in sequence order, through [`HgemmKernels::gemm`].
pub const K_QUANTS: bool = crate::dev::K_QUANTS;
/// Rows of a tile of [`HalfWeight::Q8Records`].
pub const Q8_RECORD_ROWS: usize = 16;

const HGEMM_SRC: &str = concat!(
    "\n",
    include_str!("helpers.cuh"),
    include_str!("../iq4.cuh"),
    include_str!("gemm.cuh"),
);

/// Errors from the weight-only GEMM.
#[derive(Debug)]
pub enum HgemmError {
    /// NVRTC rejected the source.
    Compile(String),
    /// A launch or allocation failed.
    Driver(DriverError),
    /// `k` is not a multiple of [`HGEMM_BK`].
    RaggedContraction { k: usize },
    /// A buffer is shorter than the shape it is launched with.
    Length {
        what: &'static str,
        need: usize,
        got: usize,
    },
    /// `ldo` is narrower than the output rows it must hold, or misaligned.
    Stride { ldo: usize, n: usize },
    /// cuBLASLt refused a call of the library path ([`HgemmKernels::enable_library`]).
    Library(LibraryError),
    /// A weight format this launch has no kernel for.
    Unsupported(&'static str),
}

impl core::fmt::Display for HgemmError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Compile(e) => write!(f, "fp16 GEMM compile: {e}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Library(e) => write!(f, "cuBLASLt: {e:?}"),
            Self::RaggedContraction { k } => {
                write!(f, "contraction {k} is not a multiple of {HGEMM_BK}")
            }
            Self::Length { what, need, got } => {
                write!(f, "{what}: need {need} elements, buffer has {got}")
            }
            Self::Stride { ldo, n } => write!(f, "output stride {ldo} for {n} columns"),
            Self::Unsupported(what) => write!(f, "{what}"),
        }
    }
}

impl core::error::Error for HgemmError {}

impl From<DriverError> for HgemmError {
    fn from(value: DriverError) -> Self {
        Self::Driver(value)
    }
}

pub(super) fn need(what: &'static str, got: usize, need: usize) -> Result<(), HgemmError> {
    if got < need {
        return Err(HgemmError::Length { what, need, got });
    }
    Ok(())
}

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
    /// Q8_0 in records ([`q8_records`]): the values of [`Self::Q8_0`],
    /// laid out a tile of sixteen rows at a time. Contracted where
    /// [`Q8_RECORDS`] says so, by [`HgemmKernels::gemm`] and the dense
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
    /// between tile partners of a stack repacked by [`nv4_tile_major`]
    /// (grouped launches only).
    Nvfp4 {
        bytes: &'a CudaSlice<u8>,
        scale: f32,
        partner: usize,
    },
    /// IQ2_S `[N][K]`, tile-major ([`iq2s_tile_major`]) with partners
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
    /// Q2_0 `[N][K]`, tile-major ([`q2_0_tile_major`]) with partners
    /// `partner` rows apart; the staged weights are the stored values
    /// exactly. Grouped and decode launches only.
    Q2_0 {
        bytes: &'a CudaSlice<u8>,
        scale: f32,
        partner: usize,
    },
    /// Raw GGUF Q6_K `[N][K]` (210 bytes per 256 elements, `K % 256 == 0`).
    /// Dense launches only, on backends where [`K_QUANTS`] is true.
    Q6K { bytes: &'a CudaSlice<u8> },
    /// Raw GGUF Q5_K `[N][K]` (176 bytes per 256 elements, `K % 256 == 0`).
    /// Dense launches only, on backends where [`K_QUANTS`] is true.
    Q5K { bytes: &'a CudaSlice<u8> },
    /// Raw GGUF Q4_K `[N][K]` (144 bytes per 256 elements, `K % 256 == 0`).
    /// Dense launches only, on backends where [`K_QUANTS`] is true.
    Q4K { bytes: &'a CudaSlice<u8> },
    /// IQ4_XS `[N][K]` (136 bytes per 256 elements, `K % 256 == 0`) with
    /// each sub-block's indices in sequence order ([`iq4xs_sequential`]).
    /// Staged as `fp16(value * fp16(step))`, the step being the
    /// sub-block's `d * (ls - 32)`. Dense launches only, on backends where
    /// [`K_QUANTS`] is true.
    Iq4Xs { bytes: &'a CudaSlice<u8> },
}

/// Split Q8_0 (`q` int8 `[rows][k]`, `scales` `[rows][k / 32]`) as
/// records, for [`HalfWeight::Q8Records`]: `[tiles][k / 32][16][32]` codes
/// and `[tiles][k / 32][16]` scales, `tiles` being `rows` over
/// [`Q8_RECORD_ROWS`] rounded up, the rows past the last zero. Within a
/// row's 32 codes the two middle groups of eight change places.
///
/// A tile's part of a contraction step is then one run of memory where
/// row-major it is sixteen, one a row; and a half-row's operands at the two
/// steps of a k-block are adjacent, which is the order the prefill GEMM's
/// lanes hold them in.
///
/// # Panics
///
/// If `k` is not whole blocks of 32 or a slice is shorter than the shape.
pub fn q8_records(q: &[i8], scales: &[u16], rows: usize, k: usize) -> (Vec<i8>, Vec<u16>) {
    assert!(k.is_multiple_of(HGEMM_BK), "{k} is not whole Q8_0 blocks");
    let kb = k / HGEMM_BK;
    let tiles = rows.div_ceil(Q8_RECORD_ROWS);
    let mut codes = vec![0i8; tiles * Q8_RECORD_ROWS * k];
    let mut steps = vec![0u16; tiles * Q8_RECORD_ROWS * kb];
    for (n, (row, row_scales)) in q[..rows * k]
        .chunks_exact(k)
        .zip(scales[..rows * kb].chunks_exact(kb))
        .enumerate()
    {
        let (tile, line) = (n / Q8_RECORD_ROWS, n % Q8_RECORD_ROWS);
        let blocks = row.as_chunks::<HGEMM_BK>().0;
        for (b, (src, &scale)) in blocks.iter().zip(row_scales).enumerate() {
            let record = tile * kb + b;
            let dst =
                &mut codes[record * Q8_RECORD_ROWS * HGEMM_BK + line * HGEMM_BK..][..HGEMM_BK];
            dst[..8].copy_from_slice(&src[..8]);
            dst[8..16].copy_from_slice(&src[16..24]);
            dst[16..24].copy_from_slice(&src[8..16]);
            dst[24..].copy_from_slice(&src[24..]);
            steps[record * Q8_RECORD_ROWS + line] = scale;
        }
    }
    (codes, steps)
}

/// Bytes of one IQ2_S superblock (256 elements).
pub const IQ2S_BLOCK_BYTES: usize = 82;
/// Bytes of one Q2_0 block (64 elements).
pub const Q2_0_BLOCK_BYTES: usize = 18;

/// The row of slot `(g, hb)` of tile `tile`: eight rows and, `partner` rows
/// on, their partners.
fn tile_row(tile: usize, g: usize, hb: usize, partner: usize) -> usize {
    if partner == 8 {
        tile * 16 + hb * 8 + g
    } else {
        tile * 8 + g + hb * partner
    }
}

/// One IQ2_S matrix `[rows][k]`, as ggml stores it, repacked tile-major
/// into `dst` (the same length), for the lanes of the tensor-core GEMMs.
///
/// A tile is sixteen rows, as in [`nv4_tile_major`], and a lane `g * 4 + t`
/// owns elements `[16 t, 16 t + 16)` of each 64-element chunk of row `g`
/// and of its partner. For each 256-element superblock of a tile, 1,312
/// bytes: per chunk, thirty-two 8-byte records — the lane's two index
/// bytes and two sign bytes for row `g`, then the same for the partner —
/// then per chunk thirty-two 2-byte records, one byte a row, holding the
/// lane's 4-bit sub-block scale low and its two groups' index high bits
/// above it; then the sixteen superblock scales, `g * 2 + hb`.
pub fn iq2s_tile_major(src: &[u8], dst: &mut [u8], rows: usize, k: usize, partner: usize) {
    let blocks = k / 256;
    assert!(k.is_multiple_of(256) && nv4_tiles_fit(rows, partner));
    assert_eq!(src.len(), rows * blocks * IQ2S_BLOCK_BYTES);
    assert_eq!(dst.len(), src.len());
    for (tile, out) in dst.chunks_exact_mut(blocks * 1312).enumerate() {
        for (b, out) in out.as_chunks_mut::<1312>().0.iter_mut().enumerate() {
            for g in 0..8 {
                for hb in 0..2 {
                    let row = tile_row(tile, g, hb, partner);
                    let blk = &src[(row * blocks + b) * IQ2S_BLOCK_BYTES..][..IQ2S_BLOCK_BYTES];
                    let (qs, signs) = blk[2..66].split_at(32);
                    let (qh, scales) = blk[66..].split_at(8);
                    out[1280 + (g * 2 + hb) * 2..][..2].copy_from_slice(&blk[..2]);
                    for c in 0..4 {
                        for t in 0..4 {
                            let lane = g * 4 + t;
                            let ib32 = c * 2 + t / 2;
                            let l = (t & 1) * 2;
                            let group = ib32 * 4 + l;
                            out[c * 256 + lane * 8 + hb * 4..][..4].copy_from_slice(&[
                                qs[group],
                                qs[group + 1],
                                signs[group],
                                signs[group + 1],
                            ]);
                            let nibble = (scales[ib32] >> (4 * (t & 1))) & 0xF;
                            let high = (qh[ib32] >> (2 * l)) & 0xF;
                            out[1024 + c * 64 + lane * 2 + hb] = nibble | high << 4;
                        }
                    }
                }
            }
        }
    }
}

/// One Q2_0 matrix `[rows][k]`, as ggml stores it, repacked tile-major into
/// `dst` (the same length). For each 64-element chunk of a tile, 288 bytes:
/// thirty-two 8-byte records, lane `g * 4 + t`'s four code bytes of row `g`
/// and then of its partner, and the sixteen block scales, `g * 2 + hb`.
pub fn q2_0_tile_major(src: &[u8], dst: &mut [u8], rows: usize, k: usize, partner: usize) {
    let chunks = k / 64;
    assert!(k.is_multiple_of(64) && nv4_tiles_fit(rows, partner));
    assert_eq!(src.len(), rows * chunks * Q2_0_BLOCK_BYTES);
    assert_eq!(dst.len(), src.len());
    for (tile, out) in dst.chunks_exact_mut(chunks * 288).enumerate() {
        for (c, out) in out.as_chunks_mut::<288>().0.iter_mut().enumerate() {
            for g in 0..8 {
                for hb in 0..2 {
                    let row = tile_row(tile, g, hb, partner);
                    let blk = &src[(row * chunks + c) * Q2_0_BLOCK_BYTES..][..Q2_0_BLOCK_BYTES];
                    out[256 + (g * 2 + hb) * 2..][..2].copy_from_slice(&blk[..2]);
                    for t in 0..4 {
                        out[(g * 4 + t) * 8 + hb * 4..][..4]
                            .copy_from_slice(&blk[2 + t * 4..][..4]);
                    }
                }
            }
        }
    }
}

/// Whether `rows` rows cut into whole sixteen-row tiles of partners
/// `partner` apart: `partner` is 8 (a tile is sixteen consecutive rows) or
/// half the rows (eight rows and the eight `rows / 2` after them).
pub fn nv4_tiles_fit(rows: usize, partner: usize) -> bool {
    rows.is_multiple_of(16) && (partner == 8 || partner * 2 == rows)
}

/// One NVFP4 matrix `[rows][k]`, as ggml stores it, repacked tile-major for
/// the decode GEMM, into `dst` (the same length).
///
/// A tile is sixteen rows: eight rows `g` and their partners `partner`
/// rows on. For each 64-element chunk of a tile, 576 bytes: thirty-two
/// 16-byte records, record `g * 4 + t` holding sub-block `t`'s eight data
/// bytes of row `g` and then of its partner, and after them thirty-two
/// 2-byte records of the two scale bytes. A decode lane's whole operand
/// for a chunk is one 16-byte load and one 2-byte load, and a warp walking
/// chunks reads one contiguous stream, where rows as stored are sixteen
/// streams of 36-byte blocks, three loads a row: measured 364 against 501
/// GB/s of gate/up weights (bench_inkling_dg).
pub fn nv4_tile_major(src: &[u8], dst: &mut [u8], rows: usize, k: usize, partner: usize) {
    let chunks = k / 64;
    assert!(k.is_multiple_of(64) && nv4_tiles_fit(rows, partner));
    assert_eq!(src.len(), rows * chunks * 36);
    assert_eq!(dst.len(), src.len());
    for (tile, out) in dst.chunks_exact_mut(chunks * 576).enumerate() {
        for (c, out) in out.as_chunks_mut::<576>().0.iter_mut().enumerate() {
            for g in 0..8 {
                for hb in 0..2 {
                    let row = if partner == 8 {
                        tile * 16 + hb * 8 + g
                    } else {
                        tile * 8 + g + hb * partner
                    };
                    let blk = &src[(row * chunks + c) * 36..][..36];
                    for t in 0..4 {
                        let rec = g * 4 + t;
                        out[rec * 16 + hb * 8..][..8].copy_from_slice(&blk[4 + t * 8..][..8]);
                        out[512 + rec * 2 + hb] = blk[t];
                    }
                }
            }
        }
    }
}

/// Bytes of an IQ4_XS superblock of 256 weights.
pub const IQ4_XS_BYTES: usize = 136;

/// IQ4_XS superblocks, as the file stores them, into the order the
/// kernels read (`iq4.cuh`), in place: within each sub-block's 16 index
/// bytes, byte `b` comes to hold elements `2 b` and `2 b + 1` (low nibble
/// first) where the file's holds `b` and `b + 16`. The scales are untouched
/// and the length is the same, so a matrix stays `[rows][k / 256]`
/// superblocks.
///
/// # Panics
///
/// If `bytes` is not whole superblocks.
pub fn iq4xs_sequential(bytes: &mut [u8]) {
    assert!(
        bytes.len().is_multiple_of(IQ4_XS_BYTES),
        "{} bytes are not whole IQ4_XS superblocks",
        bytes.len()
    );
    // Eight bytes each holding one index in its low nibble, packed in
    // order two to a byte.
    fn pack(v: u64) -> u32 {
        let t = (v | (v >> 4)) & 0x00FF_00FF_00FF_00FF;
        let t = (t | (t >> 8)) & 0x0000_FFFF_0000_FFFF;
        (t | (t >> 16)) as u32
    }
    const LOW: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    for block in bytes.as_chunks_mut::<IQ4_XS_BYTES>().0 {
        for sub in block[8..].as_chunks_mut::<16>().0 {
            let a = u64::from_le_bytes(sub[..8].try_into().expect("eight bytes"));
            let b = u64::from_le_bytes(sub[8..].try_into().expect("eight bytes"));
            // Elements 0..15 are the low nibbles, 16..31 the high.
            let words = [
                pack(a & LOW),
                pack(b & LOW),
                pack((a >> 4) & LOW),
                pack((b >> 4) & LOW),
            ];
            for (o, w) in sub.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                *o = w.to_le_bytes();
            }
        }
    }
}

/// How one launch is shaped: the weight-row tile and the split-K factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HgemmPlan {
    /// 256 weight rows a block (one block an SM) rather than 128 (two).
    pub wide: bool,
    /// Contraction splits. Above one, each split writes fp32 partials to a
    /// workspace and a second launch sums them in split order.
    pub splits: usize,
}

/// The compiled GEMM module.
pub struct HgemmKernels {
    q8_256: CudaFunction,
    q8_128: CudaFunction,
    bf16_256: CudaFunction,
    bf16_128: CudaFunction,
    nv_256: CudaFunction,
    nv_128: CudaFunction,
    /// Q8_0 in records, `[wide]`, where the backend has the entries.
    q8_records: Option<[CudaFunction; 2]>,
    /// Raw GGUF K-quants and IQ4_XS, `[Q6_K, Q5_K, Q4_K, IQ4_XS][wide]`,
    /// where [`K_QUANTS`] is true.
    k_quants: Option<[[CudaFunction; 2]; 4]>,
    /// Grouped entries, `[format][wide]`: Q8_0, bf16, NVFP4, IQ2_S, Q2_0.
    grouped: [[CudaFunction; 2]; 5],
    to_half: CudaFunction,
    reduce: CudaFunction,
    q8_to_half_w: CudaFunction,
    sms: usize,
    /// cuBLASLt over resident fp16 weights, when enabled. See
    /// [`Self::enable_library`].
    library: Option<std::sync::Mutex<Library>>,
}

/// Most splits a plan uses. Each one costs a `[tokens][n]` fp32 partial
/// written and read back, so past a few the reduction eats the wave gain.
const MAX_SPLITS: usize = 4;

impl HgemmKernels {
    /// Compile for the context's device.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, HgemmError> {
        let ptx = Cuda::compile(ctx, crate::dev::source("hgemm", HGEMM_SRC), "hgemm")
            .map_err(HgemmError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let rust = super::load_rust_kernels(ctx)?;
        let sms = Cuda::describe(ctx)?.compute_units as usize;
        Ok(Self {
            q8_256: Cuda::kernel(&module, "hg_q8_256")?,
            q8_128: Cuda::kernel(&module, "hg_q8_128")?,
            bf16_256: Cuda::kernel(&module, "hg_bf16_256")?,
            bf16_128: Cuda::kernel(&module, "hg_bf16_128")?,
            nv_256: Cuda::kernel(&module, "hg_nv_256")?,
            nv_128: Cuda::kernel(&module, "hg_nv_128")?,
            q8_records: if Q8_RECORDS {
                Some([
                    Cuda::kernel(&module, "hg_q8r_128")?,
                    Cuda::kernel(&module, "hg_q8r_256")?,
                ])
            } else {
                None
            },
            k_quants: if K_QUANTS {
                Some([
                    [
                        Cuda::kernel(&module, "hg_q6k_128")?,
                        Cuda::kernel(&module, "hg_q6k_256")?,
                    ],
                    [
                        Cuda::kernel(&module, "hg_q5k_128")?,
                        Cuda::kernel(&module, "hg_q5k_256")?,
                    ],
                    [
                        Cuda::kernel(&module, "hg_q4k_128")?,
                        Cuda::kernel(&module, "hg_q4k_256")?,
                    ],
                    [
                        Cuda::kernel(&module, "hg_iq4xs_128")?,
                        Cuda::kernel(&module, "hg_iq4xs_256")?,
                    ],
                ])
            } else {
                None
            },
            grouped: [
                [
                    Cuda::kernel(&module, "hg_q8_g128")?,
                    Cuda::kernel(&module, "hg_q8_g256")?,
                ],
                [
                    Cuda::kernel(&module, "hg_bf16_g128")?,
                    Cuda::kernel(&module, "hg_bf16_g256")?,
                ],
                [
                    Cuda::kernel(&module, "hg_nv_g128")?,
                    Cuda::kernel(&module, "hg_nv_g256")?,
                ],
                [
                    Cuda::kernel(&module, "hg_iq2s_g128")?,
                    Cuda::kernel(&module, "hg_iq2s_g256")?,
                ],
                [
                    Cuda::kernel(&module, "hg_q2_g128")?,
                    Cuda::kernel(&module, "hg_q2_g256")?,
                ],
            ],
            to_half: Cuda::kernel(&rust, "hg_to_half")?,
            reduce: Cuda::kernel(&rust, "hg_splitk_reduce")?,
            q8_to_half_w: Cuda::kernel(&rust, "hg_q8_to_half_w")?,
            sms,
            library: None,
        })
    }

    /// Whether `LLMCUDA_LT_GEMM=1` asks for the library path.
    pub fn library_requested() -> bool {
        std::env::var("LLMCUDA_LT_GEMM").as_deref() == Ok("1")
    }

    /// Route Q8_0 contractions through cuBLASLt's fp16 GEMM over a resident
    /// fp16 copy of each weight, instead of `hg_q8_*` over the split int8.
    ///
    /// The operands are the same values: the copy is made by the conversion
    /// the GEMM stages with (`hg_dequant4`), the activations are the staged
    /// fp16, and the output is fp32 from an fp32 accumulation. What differs is
    /// the summation order, which is cuBLASLt's and may change with the token
    /// count, so a row is not promised bit-identical across batch widths.
    ///
    /// **It doubles the weight's footprint**: two bytes an element beside
    /// the 1.0625 of the split int8, which stays resident for the paths that
    /// read it. The copy is made on a weight's first contraction, so the
    /// first pass allocates; that is why this is opt-in and not a default.
    /// Copies are keyed by the int8 weight's device address and shared by
    /// every object given that weight, so the weights passed to
    /// [`Self::gemm`] must outlive every such object and not be replaced in
    /// place.
    ///
    /// `chunk` caps the tokens of one library call (zero for no cap).
    pub fn enable_library(
        &mut self,
        stream: &Arc<CudaStream>,
        chunk: usize,
    ) -> Result<(), HgemmError> {
        self.library = Some(std::sync::Mutex::new(Library::open(stream, chunk)?));
        Ok(())
    }

    /// Bytes of fp16 weight copies this object reads so far. Copies are
    /// shared between objects given the same weight, so the sum over objects
    /// overstates what is resident.
    pub fn library_resident_bytes(&self) -> usize {
        self.library
            .as_ref()
            .map_or(0, |l| l.lock().expect("library lock").resident_bytes())
    }

    /// Round `n` fp32 values to fp16 bits.
    pub fn to_half(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<u16>,
        n: usize,
    ) -> Result<(), HgemmError> {
        need("to_half x", x.len(), n)?;
        need("to_half y", y.len(), n)?;
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchDims {
            grid_dim: ((n as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_i = n as i64;
        let mut b = Cuda::launch(stream, &self.to_half);
        b.arg(x).arg(&mut *y).arg(&n_i);
        // SAFETY: both buffers hold at least `n` elements (checked above) and
        // the grid masks every index past `n`.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    /// Whether a grouped launch of the stack `w` over tiles of `tile` slots
    /// is better given the block of 256 weight rows than the one of 128:
    /// the `wide` of [`Self::gemm_grouped_packed`], as measured on this
    /// backend.
    pub fn grouped_wide(w: &HalfWeight<'_>, tile: usize) -> bool {
        crate::dev::grouped_wide(matches!(w, HalfWeight::Iq2S { .. }), tile)
    }

    /// The launch shape for `tokens x n_rows x k`, from wave arithmetic.
    ///
    /// A 256-row tile halves the activation traffic per weight but runs one
    /// block an SM; the 128-row tile runs two and hides more latency. Measured
    /// at the 27B's shapes (512 tokens, clocks warmed), the narrow tile wins
    /// up to about two and a half waves of the wide one — 10,240 rows at 2.2
    /// waves runs 0.98 ms narrow against 1.06 wide — and loses above it:
    /// 12,288 rows at 2.7 waves is 1.11 ms wide against 1.20 narrow.
    ///
    /// Then the split. A grid of `b` blocks over `slots` resident ones takes
    /// `ceil(b / slots)` rounds, so 160 blocks on 144 slots cost two rounds
    /// for 1.1 rounds of work; splitting the contraction `s` ways makes that
    /// `ceil(s * b / slots) / s` rounds of a full-K block, plus the partials'
    /// round trip, priced at 8% of a round per extra split. Only a grid under
    /// 1.25 waves is considered at all: above it the tail is cheaper than the
    /// model says and every split measured slower (10,240 rows: 0.98 ms whole,
    /// 1.02 / 1.11 / 1.15 split 2 / 3 / 4). Below it the 27B's FFN down
    /// projection goes 1.87 -> 1.61 ms and its 1,024-row k/v 0.20 -> 0.13.
    pub fn plan(&self, tokens: usize, n_rows: usize, k: usize) -> HgemmPlan {
        let m_tiles = tokens.div_ceil(HGEMM_BM);
        let wide = 2 * n_rows.div_ceil(256) * m_tiles >= 5 * self.sms;
        let (blocks, slots) = if wide {
            (n_rows.div_ceil(256) * m_tiles, self.sms)
        } else {
            (n_rows.div_ceil(128) * m_tiles, 2 * self.sms)
        };
        let kblocks = k / HGEMM_BK;
        // Splits start on a scale8 boundary and the partials are stored in
        // pairs; anything else runs whole.
        if blocks == 0
            || 4 * blocks >= 5 * slots
            || !kblocks.is_multiple_of(8)
            || !n_rows.is_multiple_of(2)
        {
            return HgemmPlan { wide, splits: 1 };
        }
        let cost =
            |s: usize| (s * blocks).div_ceil(slots) as f64 / s as f64 + 0.08 * (s - 1) as f64;
        let splits = (1..=MAX_SPLITS)
            .map(|s| Self::effective_splits(kblocks, s))
            .min_by(|&a, &b| cost(a).total_cmp(&cost(b)).then(a.cmp(&b)))
            .unwrap_or(1);
        HgemmPlan { wide, splits }
    }

    /// The split count `s` requested becomes, once each split is rounded up
    /// to a whole number of 8-block scale groups.
    fn effective_splits(kblocks: usize, s: usize) -> usize {
        kblocks.div_ceil(Self::kps(kblocks, s))
    }

    /// K-blocks per split: a multiple of 8, at least 8.
    fn kps(kblocks: usize, splits: usize) -> usize {
        kblocks.div_ceil(splits).next_multiple_of(8).max(8)
    }

    /// The fp32 workspace, in elements, that [`Self::gemm`] needs to split
    /// any `tokens <= max_tokens` launch of this shape: allocate it once at
    /// construction and the forward pass never has to.
    pub fn workspace_elems(&self, max_tokens: usize, n_rows: usize, k: usize) -> usize {
        (1..=max_tokens.div_ceil(HGEMM_BM))
            .map(|m_tiles| {
                let t = (m_tiles * HGEMM_BM).min(max_tokens);
                let p = self.plan(t, n_rows, k);
                if p.splits > 1 {
                    p.splits * t * n_rows
                } else {
                    0
                }
            })
            .max()
            .unwrap_or(0)
    }

    /// `out[m][n] (+)= sum_k x[m][k] * half(w)[n][k]` for `m < tokens`,
    /// `n < n_rows`; `out` rows are `ldo` apart. With `accumulate` the result
    /// is added to what `out` holds (a residual), otherwise it overwrites it.
    ///
    /// Shaped by [`Self::plan`]. A split needs `workspace`; without one, or
    /// with one too short, the launch runs whole — slower, same arithmetic
    /// class, never wrong.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        workspace: Option<&mut CudaSlice<f32>>,
        tokens: usize,
        n_rows: usize,
        k: usize,
        ldo: usize,
        accumulate: bool,
    ) -> Result<(), HgemmError> {
        if let (Some(library), HalfWeight::Q8_0 { q, scales }) = (self.library.as_ref(), w)
            && !accumulate
            && ldo == n_rows
            && tokens > 0
            && n_rows > 0
        {
            need("gemm x", x.len(), tokens * k)?;
            need("gemm out", out.len(), tokens * n_rows)?;
            need("gemm q8_0 weights", q.len(), n_rows * k)?;
            need("gemm q8_0 scales", scales.len(), n_rows * k / 32)?;
            return library.lock().expect("library lock").gemm(
                &self.q8_to_half_w,
                stream,
                q,
                scales,
                x,
                out,
                tokens,
                n_rows,
                k,
            );
        }
        let mut plan = self.plan(tokens, n_rows, k);
        if matches!(w, HalfWeight::Q8Records { .. }) && plan.wide {
            // A tile of records is one run of memory whichever block reads
            // it, so the wide block's saving, half the activation traffic a
            // weight, is not what bounds it, and the narrow block's waves
            // hold half the operands: 0.51 ms against 0.68 for 8,608 rows
            // of 2,304 at 1,024 tokens on a Radeon RX 9070 (`hip_hgemm`).
            plan = HgemmPlan {
                wide: false,
                splits: 1,
            };
        }
        if workspace
            .as_ref()
            .is_none_or(|ws| ws.len() < plan.splits * tokens * n_rows)
        {
            plan.splits = 1;
        }
        self.gemm_with_plan(
            stream, w, x, out, workspace, tokens, n_rows, k, ldo, accumulate, plan,
        )
    }

    /// [`Self::gemm`] with the shape chosen by the caller. Each output's
    /// contraction is the same products in the same per-split order whatever
    /// the tile; a split changes where the fp32 sum is broken, which is why
    /// the differential test covers every plan rather than trusting one.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_with_plan(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        workspace: Option<&mut CudaSlice<f32>>,
        tokens: usize,
        n_rows: usize,
        k: usize,
        ldo: usize,
        accumulate: bool,
        plan: HgemmPlan,
    ) -> Result<(), HgemmError> {
        if !k.is_multiple_of(HGEMM_BK) {
            return Err(HgemmError::RaggedContraction { k });
        }
        if ldo < n_rows || !ldo.is_multiple_of(2) {
            return Err(HgemmError::Stride { ldo, n: n_rows });
        }
        need("gemm x", x.len(), tokens * k)?;
        need(
            "gemm out",
            out.len(),
            tokens.saturating_sub(1) * ldo + n_rows,
        )?;
        match w {
            HalfWeight::Q8_0 { q, scales } => {
                need("gemm q8_0 weights", q.len(), n_rows * k)?;
                need("gemm q8_0 scales", scales.len(), n_rows * k / 32)?;
            }
            HalfWeight::Q8Records { q, scales } => {
                if self.q8_records.is_none() {
                    return Err(HgemmError::Unsupported(
                        "Q8_0 in records is not contracted on this backend",
                    ));
                }
                let padded = n_rows.next_multiple_of(Q8_RECORD_ROWS);
                need("gemm q8_0 records", q.len(), padded * k)?;
                need("gemm q8_0 record scales", scales.len(), padded * k / 32)?;
            }
            HalfWeight::Bf16 { bytes, .. } => {
                need("gemm bf16 weights", bytes.len(), n_rows * k * 2)?
            }
            HalfWeight::Nvfp4 { bytes, .. } => {
                if !k.is_multiple_of(64) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                need("gemm nvfp4 weights", bytes.len(), n_rows * k / 64 * 36)?
            }
            HalfWeight::Iq2S { .. } | HalfWeight::Q2_0 { .. } => {
                return Err(HgemmError::Unsupported(
                    "IQ2_S and Q2_0 weights are contracted by the grouped and decode GEMMs only",
                ));
            }
            HalfWeight::Q6K { bytes } => {
                if self.k_quants.is_none() {
                    return Err(HgemmError::Unsupported(
                        "K-quant hgemm is not contracted on this backend",
                    ));
                }
                if !k.is_multiple_of(256) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                need("gemm q6_k weights", bytes.len(), n_rows * (k / 256) * 210)?;
            }
            HalfWeight::Q5K { bytes } => {
                if self.k_quants.is_none() {
                    return Err(HgemmError::Unsupported(
                        "K-quant hgemm is not contracted on this backend",
                    ));
                }
                if !k.is_multiple_of(256) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                need("gemm q5_k weights", bytes.len(), n_rows * (k / 256) * 176)?;
            }
            HalfWeight::Q4K { bytes } => {
                if self.k_quants.is_none() {
                    return Err(HgemmError::Unsupported(
                        "K-quant hgemm is not contracted on this backend",
                    ));
                }
                if !k.is_multiple_of(256) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                need("gemm q4_k weights", bytes.len(), n_rows * (k / 256) * 144)?;
            }
            HalfWeight::Iq4Xs { bytes } => {
                if self.k_quants.is_none() {
                    return Err(HgemmError::Unsupported(
                        "IQ4_XS hgemm is not contracted on this backend",
                    ));
                }
                if !k.is_multiple_of(256) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                need(
                    "gemm iq4_xs weights",
                    bytes.len(),
                    n_rows * (k / 256) * IQ4_XS_BYTES,
                )?;
            }
        }
        if tokens == 0 || n_rows == 0 {
            return Ok(());
        }
        let kblocks = k / HGEMM_BK;
        let split = plan.splits > 1;
        if split && (!kblocks.is_multiple_of(8) || !n_rows.is_multiple_of(2)) {
            return Err(HgemmError::Stride { ldo, n: n_rows });
        }
        let kps = if split {
            Self::kps(kblocks, plan.splits)
        } else {
            kblocks
        };
        let splits = kblocks.div_ceil(kps);
        let mut workspace = if split {
            let ws = workspace.ok_or(HgemmError::Length {
                what: "gemm split-K workspace",
                need: splits * tokens * n_rows,
                got: 0,
            })?;
            need("gemm split-K workspace", ws.len(), splits * tokens * n_rows)?;
            Some(ws)
        } else {
            None
        };

        let m_tiles = tokens.div_ceil(HGEMM_BM);
        let bn = if plan.wide { 256 } else { 128 };
        let (func, exponent) = match (w, plan.wide) {
            (HalfWeight::Q8_0 { .. }, true) => (&self.q8_256, 0),
            (HalfWeight::Q8_0 { .. }, false) => (&self.q8_128, 0),
            (HalfWeight::Q8Records { .. }, wide) => match &self.q8_records {
                Some(entries) => (&entries[usize::from(wide)], 0),
                None => unreachable!("rejected above"),
            },
            (HalfWeight::Bf16 { exponent, .. }, true) => (&self.bf16_256, exponent),
            (HalfWeight::Bf16 { exponent, .. }, false) => (&self.bf16_128, exponent),
            (HalfWeight::Nvfp4 { .. }, true) => (&self.nv_256, 0),
            (HalfWeight::Nvfp4 { .. }, false) => (&self.nv_128, 0),
            (HalfWeight::Q6K { .. }, wide) => match &self.k_quants {
                Some(entries) => (&entries[0][usize::from(wide)], 0),
                None => unreachable!("rejected above"),
            },
            (HalfWeight::Q5K { .. }, wide) => match &self.k_quants {
                Some(entries) => (&entries[1][usize::from(wide)], 0),
                None => unreachable!("rejected above"),
            },
            (HalfWeight::Q4K { .. }, wide) => match &self.k_quants {
                Some(entries) => (&entries[2][usize::from(wide)], 0),
                None => unreachable!("rejected above"),
            },
            (HalfWeight::Iq4Xs { .. }, wide) => match &self.k_quants {
                Some(entries) => (&entries[3][usize::from(wide)], 0),
                None => unreachable!("rejected above"),
            },
            (HalfWeight::Iq2S { .. } | HalfWeight::Q2_0 { .. }, _) => {
                unreachable!("rejected above")
            }
        };
        let cfg = LaunchDims {
            grid_dim: (n_rows.div_ceil(bn) as u32, m_tiles as u32, splits as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (m_i, n_i, k_i, l_i, a_i, kps_i) = (
            tokens as i32,
            n_rows as i32,
            k as i32,
            ldo as i32,
            i32::from(accumulate),
            kps as i32,
        );
        let wscale = 2f32.powi(exponent);
        let alpha = match w {
            HalfWeight::Nvfp4 { scale, .. } => scale,
            _ => 2f32.powi(-exponent),
        };
        {
            let mut b = Cuda::launch(stream, func);
            match w {
                HalfWeight::Q8_0 { q, scales } | HalfWeight::Q8Records { q, scales } => {
                    b.arg(q).arg(scales)
                }
                // The bf16 entry points never read `ws`; any device pointer
                // will do.
                HalfWeight::Bf16 { bytes, .. }
                | HalfWeight::Nvfp4 { bytes, .. }
                | HalfWeight::Iq2S { bytes, .. }
                | HalfWeight::Q2_0 { bytes, .. }
                | HalfWeight::Q6K { bytes }
                | HalfWeight::Q5K { bytes }
                | HalfWeight::Q4K { bytes }
                | HalfWeight::Iq4Xs { bytes } => b.arg(bytes).arg(x),
            };
            b.arg(x).arg(&mut *out);
            // Unsplit launches never touch `part`; any device pointer will do.
            match workspace.as_mut() {
                Some(ws) => b.arg(&mut **ws),
                None => b.arg(x),
            };
            b.arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .arg(&l_i)
                .arg(&a_i)
                .arg(&alpha)
                .arg(&wscale)
                .arg(&kps_i);
            // SAFETY: every buffer was length-checked against the launch shape
            // above — the workspace against `splits * tokens * n_rows` — the
            // kernel masks rows past `tokens` and columns past `n_rows`, and
            // `kps` whole k-blocks per split cover `k` exactly once.
            unsafe { b.launch(cfg) }?;
        }
        if let Some(ws) = workspace {
            let pairs = (tokens * n_rows / 2) as u32;
            let cfg = LaunchDims {
                grid_dim: (pairs.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let s_i = splits as i32;
            let mut b = Cuda::launch(stream, &self.reduce);
            b.arg(&*ws)
                .arg(&mut *out)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&l_i)
                .arg(&s_i)
                .arg(&a_i);
            // SAFETY: `ws` holds `splits * tokens * n_rows` partials, `n_rows`
            // is even so every pair is in one row, and `out` holds `tokens`
            // rows of stride `ldo >= n_rows`; the grid stops at the last pair.
            unsafe { b.launch(cfg) }?;
        }
        Ok(())
    }

    /// One contraction per 128-token tile, each against the matrix its
    /// owner names in a stack of `stack` equally shaped ones:
    /// `out[m][n] = scale(owner) * sum_k x[m][k] * half(w[owner])[n][k]` for
    /// the rows `m` of every tile whose `owners` entry is not negative.
    /// Rows of other tiles are left as they were.
    ///
    /// `w` is the whole stack in one of the formats [`Self::gemm`] takes;
    /// an [`HalfWeight::Nvfp4`] `scale` applies to every matrix, on top of
    /// `scales[owner]` when that is given. The launch covers `owners.len()`
    /// tiles whatever they hold, so nothing about it depends on the routing.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_grouped(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        stack: usize,
        owners: &CudaSlice<i32>,
        scales: Option<&CudaSlice<f32>>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        n_rows: usize,
        k: usize,
        wide: bool,
    ) -> Result<(), HgemmError> {
        self.grouped(
            stream, w, stack, owners, None, scales, x, out, n_rows, k, wide,
        )
    }

    /// [`Self::gemm_grouped`] for tiles filled from the front, as a dispatch
    /// leaves them: `slots[m]` is `empty` where slot `m` of `x` holds no
    /// row, and within a tile no filled slot follows an empty one.
    ///
    /// A tile holds `slots.len() / owners.len()` slots, which has to be one
    /// of [`GROUPED_TILES`]: [`HGEMM_BM`] on every backend, and whatever
    /// narrower tile a backend has a block for.
    ///
    /// The rows of filled slots are what [`Self::gemm_grouped`] gives them,
    /// bit for bit. The rows of empty slots are the backend's: it may
    /// contract them like any other, from whatever `x` holds there, or
    /// leave them as they were. A tile of a small pass is mostly empty
    /// (sixteen pairs an expert at 256 rows of eight over 128 experts), and
    /// a backend that can skip what holds nothing does half the work.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_grouped_packed(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        stack: usize,
        owners: &CudaSlice<i32>,
        slots: &CudaSlice<i32>,
        empty: i32,
        scales: Option<&CudaSlice<f32>>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        n_rows: usize,
        k: usize,
        wide: bool,
    ) -> Result<(), HgemmError> {
        self.grouped(
            stream,
            w,
            stack,
            owners,
            Some((slots, empty)),
            scales,
            x,
            out,
            n_rows,
            k,
            wide,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn grouped(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        stack: usize,
        owners: &CudaSlice<i32>,
        slots: Option<(&CudaSlice<i32>, i32)>,
        scales: Option<&CudaSlice<f32>>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        n_rows: usize,
        k: usize,
        wide: bool,
    ) -> Result<(), HgemmError> {
        if !k.is_multiple_of(HGEMM_BK) {
            return Err(HgemmError::RaggedContraction { k });
        }
        let tiles = owners.len();
        let tile = match slots {
            Some((table, _)) if tiles > 0 => {
                let tile = table.len() / tiles;
                if table.len() != tiles * tile || !GROUPED_TILES.contains(&tile) {
                    return Err(HgemmError::Unsupported(
                        "a grouped GEMM tile of a size this backend has no block for",
                    ));
                }
                tile
            }
            _ => HGEMM_BM,
        };
        let tokens = tiles * tile;
        need("grouped gemm x", x.len(), tokens * k)?;
        need("grouped gemm out", out.len(), tokens * n_rows)?;
        if let Some(s) = scales {
            need("grouped gemm scales", s.len(), stack)?;
        }
        let (format, exponent, factor, wstride, wsstride) = match w {
            HalfWeight::Q8Records { .. } => {
                return Err(HgemmError::Unsupported(
                    "Q8_0 in records has no grouped GEMM",
                ));
            }
            HalfWeight::Q8_0 { q, scales } => {
                need("grouped gemm q8_0 weights", q.len(), stack * n_rows * k)?;
                need(
                    "grouped gemm q8_0 scales",
                    scales.len(),
                    stack * n_rows * k / 32,
                )?;
                (0, 0, 1.0, n_rows * k, n_rows * k / 32)
            }
            HalfWeight::Bf16 { bytes, exponent } => {
                need(
                    "grouped gemm bf16 weights",
                    bytes.len(),
                    stack * n_rows * k * 2,
                )?;
                (1, exponent, 1.0, n_rows * k * 2, 0)
            }
            HalfWeight::Nvfp4 {
                bytes,
                scale,
                partner,
            } => {
                if !k.is_multiple_of(64) || (partner != 0 && !nv4_tiles_fit(n_rows, partner)) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                let per = n_rows * k / 64 * 36;
                need("grouped gemm nvfp4 weights", bytes.len(), stack * per)?;
                // The kernel reads the partner distance where the Q8_0
                // entries read a scale stride.
                (2, 0, scale, per, partner)
            }
            HalfWeight::Iq2S {
                bytes,
                grid,
                scale,
                partner,
            } => {
                if !k.is_multiple_of(256) || !nv4_tiles_fit(n_rows, partner) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                let per = n_rows * k / 256 * IQ2S_BLOCK_BYTES;
                need("grouped gemm iq2_s weights", bytes.len(), stack * per)?;
                need("iq2_s codebook", grid.len(), 1024)?;
                (3, 0, scale, per, partner)
            }
            HalfWeight::Q2_0 {
                bytes,
                scale,
                partner,
            } => {
                if !k.is_multiple_of(64) || !nv4_tiles_fit(n_rows, partner) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                let per = n_rows * k / 64 * Q2_0_BLOCK_BYTES;
                need("grouped gemm q2_0 weights", bytes.len(), stack * per)?;
                (4, 0, scale, per, partner)
            }
            HalfWeight::Q6K { .. }
            | HalfWeight::Q5K { .. }
            | HalfWeight::Q4K { .. }
            | HalfWeight::Iq4Xs { .. } => {
                return Err(HgemmError::Unsupported(
                    "K-quant and IQ4_XS weights have no grouped hgemm",
                ));
            }
        };
        if tiles == 0 || n_rows == 0 {
            return Ok(());
        }
        let bn = if wide { 256 } else { 128 };
        let cfg = LaunchDims {
            grid_dim: (n_rows.div_ceil(bn) as u32, tiles as u32, 1),
            block_dim: (crate::dev::grouped_block_threads(tile), 1, 1),
            shared_mem_bytes: 0,
        };
        let (m_i, n_i, k_i) = (tokens as i32, n_rows as i32, k as i32);
        let (wstride, wsstride) = (wstride as i64, wsstride as i64);
        let wscale = 2f32.powi(exponent);
        let alpha = 2f32.powi(-exponent) * factor;
        let null = 0u64;
        let mut b = Cuda::launch(stream, &self.grouped[format][usize::from(wide)]);
        match w {
            HalfWeight::Q8_0 { q, scales } | HalfWeight::Q8Records { q, scales } => {
                b.arg(q).arg(scales)
            }
            // The IQ2_S entry points read the codebook there.
            HalfWeight::Iq2S { bytes, grid, .. } => b.arg(bytes).arg(grid),
            // No other entry point reads `ws`.
            HalfWeight::Bf16 { bytes, .. }
            | HalfWeight::Nvfp4 { bytes, .. }
            | HalfWeight::Q2_0 { bytes, .. }
            | HalfWeight::Q6K { bytes }
            | HalfWeight::Q5K { bytes }
            | HalfWeight::Q4K { bytes }
            | HalfWeight::Iq4Xs { bytes } => b.arg(bytes).arg(x),
        };
        b.arg(x).arg(&mut *out).arg(owners);
        match scales {
            Some(s) => b.arg(s),
            None => b.arg(&null),
        };
        b.arg(&wstride)
            .arg(&wsstride)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&k_i)
            .arg(&alpha)
            .arg(&wscale);
        // Two more arguments where the backend's kernels have them: the
        // slot table and its empty mark, or null for every slot filled.
        let empty = slots.map_or(0, |(_, empty)| empty);
        if crate::dev::GROUPED_GEMM_TAKES_SLOTS {
            match slots {
                Some((table, _)) => b.arg(table),
                None => b.arg(&null),
            };
            b.arg(&empty);
        }
        // SAFETY: the stack was length-checked for every owner below `stack`
        // (the caller's routing names no other), `x` and `out` for every
        // tile, and the kernel masks columns past `n_rows`.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }
}

#[cfg(test)]
mod tile_major_tests {
    use super::{nv4_tile_major, nv4_tiles_fit};

    /// Every stored byte lands once, where the kernels' address map reads
    /// it: record `g * 4 + t` of the tile's chunk, the partner's half
    /// eight bytes on, scales after the thirty-two records.
    #[test]
    fn tile_major_is_a_permutation_the_address_map_inverts() {
        let (rows, k) = (32usize, 128usize);
        let chunks = k / 64;
        // A byte that names its own place: wraps, so compare by position.
        let src: Vec<u8> = (0..rows * chunks * 36)
            .map(|i| (i * 7 + i / 251) as u8)
            .collect();
        for partner in [8, rows / 2] {
            assert!(nv4_tiles_fit(rows, partner));
            let mut dst = vec![0u8; src.len()];
            nv4_tile_major(&src, &mut dst, rows, k, partner);
            let mut hist = [[0usize; 256]; 2];
            for (a, b) in src.iter().zip(&dst) {
                hist[0][*a as usize] += 1;
                hist[1][*b as usize] += 1;
            }
            assert_eq!(hist[0], hist[1], "partner {partner}: not a permutation");
            for n in 0..rows {
                let hb = if partner == 8 {
                    (n >> 3) & 1
                } else {
                    usize::from(n >= partner)
                };
                let r = if partner == 8 { n } else { n - hb * partner };
                let tile = if partner == 8 { n >> 4 } else { r >> 3 };
                for c in 0..chunks {
                    let blk = &src[(n * chunks + c) * 36..][..36];
                    let tb = &dst[(tile * chunks + c) * 576..][..576];
                    for sb in 0..4 {
                        let rec = (r & 7) * 4 + sb;
                        assert_eq!(tb[rec * 16 + hb * 8..][..8], blk[4 + sb * 8..][..8]);
                        assert_eq!(tb[512 + rec * 2 + hb], blk[sb]);
                    }
                }
            }
        }
        assert!(!nv4_tiles_fit(130, 8) && !nv4_tiles_fit(32, 4));
    }

    /// Element `e` of a sub-block, read where the file keeps it (byte `e %
    /// 16`, high nibble from 16), is the nibble `e` of the sequential
    /// layout (byte `e / 2`, high nibble if odd); the scales do not move.
    #[test]
    fn iq4xs_sequential_puts_each_index_at_its_element() {
        use super::{IQ4_XS_BYTES, iq4xs_sequential};
        let src: Vec<u8> = (0..3 * IQ4_XS_BYTES)
            .map(|i| (i * 97 + i / 13) as u8)
            .collect();
        let mut dst = src.clone();
        iq4xs_sequential(&mut dst);
        for (a, b) in src.chunks(IQ4_XS_BYTES).zip(dst.chunks(IQ4_XS_BYTES)) {
            assert_eq!(a[..8], b[..8]);
            for s in 0..8 {
                let (fa, fb) = (&a[8 + 16 * s..][..16], &b[8 + 16 * s..][..16]);
                for e in 0..32 {
                    let file = if e < 16 { fa[e] & 15 } else { fa[e - 16] >> 4 };
                    let seq = (fb[e / 2] >> (4 * (e % 2))) & 15;
                    assert_eq!(file, seq, "sub-block {s} element {e}");
                }
            }
        }
    }
}
