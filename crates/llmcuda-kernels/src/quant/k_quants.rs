//! The formats of 256 weights in super-blocks: Q4_K, Q5_K and Q6_K.

use half::f16;

use super::rows::{BlockSizeError, whole_blocks};

/// Superblock size shared by every "k-quant" format (`QK_K` in
/// `ggml-common.h`).
pub const QK_K: usize = 256;

/// A Q6_K superblock: 256 6-bit quants, 16 int8 per-group scales, one fp16
/// super-scale.
///
/// Layout matches `block_q6_K` in `ggml-common.h`: `{ uint8_t ql[QK_K/2];
/// uint8_t qh[QK_K/4]; int8_t scales[QK_K/16]; ggml_half d; }` — low 4 bits
/// of each 6-bit code live in `ql`, the high 2 bits live in `qh`, packed 4
/// codes per `qh` byte.
#[derive(Debug, Clone, Copy)]
pub struct BlockQ6K {
    pub ql: [u8; QK_K / 2],
    pub qh: [u8; QK_K / 4],
    pub scales: [i8; QK_K / 16],
    pub d: f16,
}

/// Dequantizes one Q6_K superblock.
///
/// Ported from `dequantize_row_q6_K` (`ggml-quants.c:1939`). The superblock
/// is processed as two 128-element halves; within each half, 32 positions
/// `l` each address four interleaved 6-bit codes (`q1..q4`, at flat offsets
/// `l`, `l+32`, `l+64`, `l+96`), and `is = l / 16` selects which of two
/// per-16-element int8 scales applies. Each code is `(low4 | high2<<4) -
/// 32`, i.e. an unsigned 6-bit value re-centered to `[-32, 31]`.
pub fn dequantize_q6_k(block: &BlockQ6K) -> [f32; QK_K] {
    let d = block.d.to_f32();
    let mut y = [0.0f32; QK_K];

    for half in 0..2 {
        let y_off = half * 128;
        let ql = &block.ql[half * 64..half * 64 + 64];
        let qh = &block.qh[half * 32..half * 32 + 32];
        let sc = &block.scales[half * 8..half * 8 + 8];

        for l in 0..32 {
            let is = l / 16;

            let raw1 = (ql[l] & 0xF) | ((qh[l] & 3) << 4);
            let raw2 = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            let raw3 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            let raw4 = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);

            let q1 = i32::from(raw1) - 32;
            let q2 = i32::from(raw2) - 32;
            let q3 = i32::from(raw3) - 32;
            let q4 = i32::from(raw4) - 32;

            y[y_off + l] = d * f32::from(sc[is]) * q1 as f32;
            y[y_off + l + 32] = d * f32::from(sc[is + 2]) * q2 as f32;
            y[y_off + l + 64] = d * f32::from(sc[is + 4]) * q3 as f32;
            y[y_off + l + 96] = d * f32::from(sc[is + 6]) * q4 as f32;
        }
    }

    y
}

/// Which of the 16 per-group scales (and which flat superblock positions)
/// a `(half, lane, is)` triple corresponds to, mirroring the indexing in
/// [`dequantize_q6_k`]. `lane` is 0..4 for the four interleaved codes
/// (`q1..q4`), `is` is 0..2. Returns `(scale_index, [16 flat positions])`.
pub(super) fn q6_k_group_positions(half: usize, lane: usize, is: usize) -> (usize, [usize; 16]) {
    let scale_index = half * 8 + lane * 2 + is;
    let y_off = half * 128 + lane * 32;
    let l_start = is * 16;
    let mut positions = [0usize; 16];
    for (k, pos) in positions.iter_mut().enumerate() {
        *pos = y_off + l_start + k;
    }
    (scale_index, positions)
}

/// Bytes of packed 6-bit sub-scales and sub-mins in a Q4_K / Q5_K superblock
/// (`K_SCALE_SIZE` in `ggml-common.h`).
pub const K_SCALE_SIZE: usize = 12;

/// Unpack the `j`th 6-bit scale/min pair from a Q4_K / Q5_K `scales` array.
///
/// A byte-for-byte port of `get_scale_min_k4` in `ggml-quants.c`. Eight
/// pairs are packed into twelve bytes, and the packing is *not* uniform: the
/// first four pairs are the low 6 bits of `q[j]` and `q[j+4]`, while the last
/// four are assembled from a low nibble in `q[j+4]` and a high bit-pair
/// borrowed from `q[j-4]` or `q[j]`. Getting the second branch wrong yields
/// scales that are plausible but too small by a factor of up to 4, which
/// shows up as a quietly duller model rather than as garbage — the exact
/// failure mode `AGENTS.md` calls the highest-likelihood risk here.
pub(crate) fn get_scale_min_k4(j: usize, q: &[u8; K_SCALE_SIZE]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Pack eight 6-bit scale/min pairs into the twelve bytes
/// [`get_scale_min_k4`] reads. The exact inverse, for the quantizers below.
pub(super) fn set_scale_min_k4(scales: &[u8; 8], mins: &[u8; 8]) -> [u8; K_SCALE_SIZE] {
    let mut q = [0u8; K_SCALE_SIZE];
    for j in 0..4 {
        q[j] = scales[j] & 63;
        q[j + 4] = mins[j] & 63;
    }
    for j in 4..8 {
        q[j + 4] = (scales[j] & 0x0F) | ((mins[j] & 0x0F) << 4);
        q[j - 4] |= (scales[j] >> 4) << 6;
        q[j] |= (mins[j] >> 4) << 6;
    }
    q
}

/// A Q4_K superblock: 256 4-bit quants in eight 32-element groups, each with
/// its own 6-bit scale and 6-bit min, over two fp16 super-scales.
///
/// Layout matches `block_q4_K` in `ggml-common.h`: `{ ggml_half d; ggml_half
/// dmin; uint8_t scales[K_SCALE_SIZE]; uint8_t qs[QK_K/2]; }`. Unlike Q6_K
/// this format is *affine* — it carries a min as well as a scale, so a value
/// is `d*sc*q - dmin*m` and not a pure product.
#[derive(Debug, Clone, Copy)]
pub struct BlockQ4K {
    pub d: f16,
    pub dmin: f16,
    pub scales: [u8; K_SCALE_SIZE],
    pub qs: [u8; QK_K / 2],
}

/// The affine minima for a Q4_K superblock's eight scale groups.
pub fn q4_k_minima(block: &BlockQ4K) -> [f32; 8] {
    std::array::from_fn(|g| block.dmin.to_f32() * f32::from(get_scale_min_k4(g, &block.scales).1))
}

/// Dequantizes one Q4_K superblock.
///
/// Ported from `dequantize_row_q4_K`. The superblock is four 64-element
/// passes; each pass takes 32 bytes of `qs` and emits the low nibbles of all
/// 32 (under sub-scale `2g`) followed by the high nibbles of all 32 (under
/// sub-scale `2g+1`). So byte `l` of a pass carries elements `64g + l` and
/// `64g + 32 + l` — again not adjacent outputs.
pub fn dequantize_q4_k(block: &BlockQ4K) -> [f32; QK_K] {
    let d = block.d.to_f32();
    let dmin = block.dmin.to_f32();
    let mut y = [0.0f32; QK_K];

    for g in 0..4 {
        let q = &block.qs[g * 32..g * 32 + 32];
        for sub in 0..2 {
            let (sc, m) = get_scale_min_k4(2 * g + sub, &block.scales);
            // `d1` and `m1` are formed once per group in the reference, and
            // the value is `d1 * q - m1`. Kept in that shape, operand for
            // operand, so a device kernel can be bit-identical to it.
            let d1 = d * f32::from(sc);
            let m1 = dmin * f32::from(m);
            for l in 0..32 {
                let code = if sub == 0 { q[l] & 0x0F } else { q[l] >> 4 };
                y[g * 64 + sub * 32 + l] = d1 * f32::from(code) - m1;
            }
        }
    }
    y
}

/// `q * d1 + m1` rounded once to binary16, to nearest with ties to even, as
/// `fma.rn.f16` does. Every binary16 is a whole number of its smallest step,
/// 2^-24, so the exact sum is one too, and it is rounded as an integer:
/// to `11` significant bits, or none lost below 2^-14. A zero is `-0` only
/// when both addends are.
pub(super) fn fma_f16(q: u8, d1: f16, m1: f16) -> f16 {
    assert!(
        d1.is_finite() && m1.is_finite(),
        "a Q4_K scale is not finite"
    );
    let units = |h: f16| (f64::from(h.to_f32()) * 16_777_216.0) as i64;
    let n = i64::from(q) * units(d1) + units(m1);
    if n == 0 {
        let negative = d1.is_sign_negative() && m1.is_sign_negative();
        return if negative { f16::NEG_ZERO } else { f16::ZERO };
    }
    let mag = n.unsigned_abs();
    let shift = (64 - mag.leading_zeros()).saturating_sub(11);
    let mut kept = mag >> shift;
    if shift > 0 {
        let rest = mag & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        if rest > half || (rest == half && kept & 1 == 1) {
            kept += 1;
        }
    }
    // A binary16 value, so exact in f32 and through the conversion.
    let value = (kept << shift) as f64 / 16_777_216.0;
    let h = f16::from_f32((if n < 0 { -value } else { value }) as f32);
    assert!(h.is_finite(), "a Q4_K value overflows binary16");
    h
}

/// A whole Q4_K row as the binary16 values the tensor-core GEMMs stage it
/// as: each 32-element group's `d * sc` and `-dmin * m` formed in fp32 and
/// rounded to binary16, then `q * d1 + m1` as one binary16 fused
/// multiply-add — one rounding of the exact value.
pub fn half_row_q4_k(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    whole_blocks(bytes, BLOCK_Q4_K_BYTES, "q4_K row")?;
    let mut out = Vec::with_capacity(bytes.len() / BLOCK_Q4_K_BYTES * QK_K);
    for raw in bytes.as_chunks::<BLOCK_Q4_K_BYTES>().0 {
        let block = BlockQ4K::from_bytes(raw)?;
        let (d, dmin) = (block.d.to_f32(), block.dmin.to_f32());
        let mut y = [0.0f32; QK_K];
        for g in 0..4 {
            let q = &block.qs[g * 32..g * 32 + 32];
            for sub in 0..2 {
                let (sc, m) = get_scale_min_k4(2 * g + sub, &block.scales);
                let d1 = f16::from_f32(d * f32::from(sc));
                let m1 = f16::from_f32(-dmin * f32::from(m));
                for l in 0..32 {
                    let code = if sub == 0 { q[l] & 0x0F } else { q[l] >> 4 };
                    y[g * 64 + sub * 32 + l] = fma_f16(code, d1, m1).to_f32();
                }
            }
        }
        out.extend_from_slice(&y);
    }
    Ok(out)
}

/// A Q5_K superblock: as Q4_K plus one extra high bit per element, in a
/// separate 32-byte plane.
///
/// Layout matches `block_q5_K` in `ggml-common.h`: `{ ggml_half d; ggml_half
/// dmin; uint8_t scales[K_SCALE_SIZE]; uint8_t qh[QK_K/8]; uint8_t
/// qs[QK_K/2]; }`. Note `qh` precedes `qs`, which is the opposite of the
/// order the dequant loop reads them in.
#[derive(Debug, Clone, Copy)]
pub struct BlockQ5K {
    pub d: f16,
    pub dmin: f16,
    pub scales: [u8; K_SCALE_SIZE],
    pub qh: [u8; QK_K / 8],
    pub qs: [u8; QK_K / 2],
}

/// Dequantizes one Q5_K superblock.
///
/// Ported from `dequantize_row_q5_K`. Identical to Q4_K except that each
/// code gains a fifth bit from `qh`, giving a 0..=31 range instead of
/// 0..=15. **`qh` is not advanced between passes**: all four passes index the
/// same 32 bytes by `l`, and it is the *bit position* that moves, `2g + sub`.
/// The reference spells this as two masks `u1`/`u2` shifted left by two each
/// pass, which is the same thing said less directly.
pub fn dequantize_q5_k(block: &BlockQ5K) -> [f32; QK_K] {
    let d = block.d.to_f32();
    let dmin = block.dmin.to_f32();
    let mut y = [0.0f32; QK_K];

    for g in 0..4 {
        let q = &block.qs[g * 32..g * 32 + 32];
        for sub in 0..2 {
            let (sc, m) = get_scale_min_k4(2 * g + sub, &block.scales);
            let d1 = d * f32::from(sc);
            let m1 = dmin * f32::from(m);
            let bit = 2 * g + sub;
            for l in 0..32 {
                let low = if sub == 0 { q[l] & 0x0F } else { q[l] >> 4 };
                let high = (block.qh[l] >> bit) & 1;
                let code = low + (high << 4);
                y[g * 64 + sub * 32 + l] = d1 * f32::from(code) - m1;
            }
        }
    }
    y
}

/// Serialized size of one Q6_K superblock: `ql` + `qh` + `scales` +
/// `ggml_half`.
pub const BLOCK_Q6_K_BYTES: usize = QK_K / 2 + QK_K / 4 + QK_K / 16 + 2;

/// Serialized size of one Q4_K superblock: two `ggml_half` + `scales` + `qs`.
pub const BLOCK_Q4_K_BYTES: usize = 4 + K_SCALE_SIZE + QK_K / 2;

/// Serialized size of one Q5_K superblock: as Q4_K plus the `qh` bit plane.
pub const BLOCK_Q5_K_BYTES: usize = 4 + K_SCALE_SIZE + QK_K / 8 + QK_K / 2;

impl BlockQ6K {
    /// Parse one superblock from its on-disk representation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BlockSizeError> {
        if bytes.len() != BLOCK_Q6_K_BYTES {
            return Err(BlockSizeError {
                format: "q6_K",
                expected: BLOCK_Q6_K_BYTES,
                found: bytes.len(),
            });
        }
        const QL: usize = QK_K / 2;
        const QH: usize = QK_K / 4;
        const SC: usize = QK_K / 16;

        let mut ql = [0u8; QL];
        ql.copy_from_slice(&bytes[..QL]);
        let mut qh = [0u8; QH];
        qh.copy_from_slice(&bytes[QL..QL + QH]);
        let mut scales = [0i8; SC];
        for (s, &b) in scales.iter_mut().zip(&bytes[QL + QH..QL + QH + SC]) {
            *s = b as i8;
        }
        let d_off = QL + QH + SC;
        let d = f16::from_le_bytes([bytes[d_off], bytes[d_off + 1]]);
        Ok(Self { ql, qh, scales, d })
    }

    /// Write this superblock in its on-disk representation.
    ///
    /// The exact inverse of [`Self::from_bytes`]; see
    /// [`BlockQ8_0::to_bytes`](super::linear::BlockQ8_0::to_bytes) for why the harness needs it.
    pub fn to_bytes(&self) -> [u8; BLOCK_Q6_K_BYTES] {
        const QL: usize = QK_K / 2;
        const QH: usize = QK_K / 4;
        const SC: usize = QK_K / 16;

        let mut out = [0u8; BLOCK_Q6_K_BYTES];
        out[..QL].copy_from_slice(&self.ql);
        out[QL..QL + QH].copy_from_slice(&self.qh);
        for (b, &sc) in out[QL + QH..QL + QH + SC].iter_mut().zip(&self.scales) {
            *b = sc as u8;
        }
        out[QL + QH + SC..].copy_from_slice(&self.d.to_le_bytes());
        out
    }
}

impl BlockQ4K {
    /// Parse one superblock from its on-disk representation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BlockSizeError> {
        if bytes.len() != BLOCK_Q4_K_BYTES {
            return Err(BlockSizeError {
                format: "q4_K",
                expected: BLOCK_Q4_K_BYTES,
                found: bytes.len(),
            });
        }
        let d = f16::from_le_bytes([bytes[0], bytes[1]]);
        let dmin = f16::from_le_bytes([bytes[2], bytes[3]]);
        let mut scales = [0u8; K_SCALE_SIZE];
        scales.copy_from_slice(&bytes[4..4 + K_SCALE_SIZE]);
        let mut qs = [0u8; QK_K / 2];
        qs.copy_from_slice(&bytes[4 + K_SCALE_SIZE..]);
        Ok(Self {
            d,
            dmin,
            scales,
            qs,
        })
    }

    /// Write this superblock in its on-disk representation.
    pub fn to_bytes(&self) -> [u8; BLOCK_Q4_K_BYTES] {
        let mut out = [0u8; BLOCK_Q4_K_BYTES];
        out[..2].copy_from_slice(&self.d.to_le_bytes());
        out[2..4].copy_from_slice(&self.dmin.to_le_bytes());
        out[4..4 + K_SCALE_SIZE].copy_from_slice(&self.scales);
        out[4 + K_SCALE_SIZE..].copy_from_slice(&self.qs);
        out
    }
}

impl BlockQ5K {
    /// Parse one superblock from its on-disk representation.
    ///
    /// `qh` comes *before* `qs` on disk, which is the opposite of the order
    /// the dequant loop uses them in; see [`BlockQ5K`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BlockSizeError> {
        if bytes.len() != BLOCK_Q5_K_BYTES {
            return Err(BlockSizeError {
                format: "q5_K",
                expected: BLOCK_Q5_K_BYTES,
                found: bytes.len(),
            });
        }
        const QH_OFF: usize = 4 + K_SCALE_SIZE;
        const QS_OFF: usize = QH_OFF + QK_K / 8;

        let d = f16::from_le_bytes([bytes[0], bytes[1]]);
        let dmin = f16::from_le_bytes([bytes[2], bytes[3]]);
        let mut scales = [0u8; K_SCALE_SIZE];
        scales.copy_from_slice(&bytes[4..QH_OFF]);
        let mut qh = [0u8; QK_K / 8];
        qh.copy_from_slice(&bytes[QH_OFF..QS_OFF]);
        let mut qs = [0u8; QK_K / 2];
        qs.copy_from_slice(&bytes[QS_OFF..]);
        Ok(Self {
            d,
            dmin,
            scales,
            qh,
            qs,
        })
    }

    /// Write this superblock in its on-disk representation.
    pub fn to_bytes(&self) -> [u8; BLOCK_Q5_K_BYTES] {
        const QH_OFF: usize = 4 + K_SCALE_SIZE;
        const QS_OFF: usize = QH_OFF + QK_K / 8;

        let mut out = [0u8; BLOCK_Q5_K_BYTES];
        out[..2].copy_from_slice(&self.d.to_le_bytes());
        out[2..4].copy_from_slice(&self.dmin.to_le_bytes());
        out[4..QH_OFF].copy_from_slice(&self.scales);
        out[QH_OFF..QS_OFF].copy_from_slice(&self.qh);
        out[QS_OFF..].copy_from_slice(&self.qs);
        out
    }
}
