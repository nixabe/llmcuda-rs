//! Weights into Q4_K, Q5_K and Q6_K.

use half::f16;

use super::k_quants::{BlockQ4K, BlockQ5K, BlockQ6K, QK_K, q6_k_group_positions, set_scale_min_k4};

/// Quantizes 256 values into a Q4_K superblock.
///
/// Not a port of llama.cpp's search-based `quantize_row_q4_K_impl`: this
/// fits each 32-element group with the affine map that spans its own
/// `[min, max]`, then quantizes the two per-group parameters to the 6 bits
/// the format gives them. Correct rather than optimal — see the module docs.
pub fn quantize_q4_k(x: &[f32; QK_K]) -> BlockQ4K {
    quantize_k_affine::<15>(x).into_q4_k()
}

/// Quantizes 256 values into a Q5_K superblock. As [`quantize_q4_k`], with
/// codes in `0..=31`.
pub fn quantize_q5_k(x: &[f32; QK_K]) -> BlockQ5K {
    quantize_k_affine::<31>(x).into_q5_k()
}

/// The affine k-quant fit shared by Q4_K and Q5_K.
///
/// Both formats differ only in the code range and in where the extra bit is
/// stored, so the search runs once and the caller decides how to pack it.
struct KAffine {
    pub(super) d: f32,
    pub(super) dmin: f32,
    pub(super) scales: [u8; 8],
    pub(super) mins: [u8; 8],
    codes: [u8; QK_K],
}

fn quantize_k_affine<const MAX_CODE: u8>(x: &[f32; QK_K]) -> KAffine {
    // Per-group scale and min, in float, before either is quantized.
    let mut gs = [0.0f32; 8];
    let mut gm = [0.0f32; 8];
    for g in 0..8 {
        let group = &x[g * 32..g * 32 + 32];
        let lo = group.iter().fold(f32::INFINITY, |a, &v| a.min(v));
        let hi = group.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
        // The format stores `-min` as an unsigned magnitude, so a group whose
        // values are all positive gets min 0 rather than a negative one.
        let lo = lo.min(0.0);
        gs[g] = (hi - lo) / f32::from(MAX_CODE);
        gm[g] = -lo;
    }

    // The two super-scales quantize the per-group parameters to 6 bits.
    let smax = gs.iter().fold(0.0f32, |a, &v| a.max(v));
    let mmax = gm.iter().fold(0.0f32, |a, &v| a.max(v));
    let d = smax / 63.0;
    let dmin = mmax / 63.0;

    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    for g in 0..8 {
        scales[g] = if d > 0.0 {
            (gs[g] / d).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        mins[g] = if dmin > 0.0 {
            (gm[g] / dmin).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
    }

    // Encode against the *quantized* parameters, not the float ones, so the
    // round trip sees the error the format actually has.
    let mut codes = [0u8; QK_K];
    for g in 0..8 {
        let d1 = d * f32::from(scales[g]);
        let m1 = dmin * f32::from(mins[g]);
        for l in 0..32 {
            let i = g * 32 + l;
            let c = if d1 > 0.0 { (x[i] + m1) / d1 } else { 0.0 };
            codes[i] = c.round().clamp(0.0, f32::from(MAX_CODE)) as u8;
        }
    }

    KAffine {
        d,
        dmin,
        scales,
        mins,
        codes,
    }
}

impl KAffine {
    /// Scatter the flat codes into the format's group-of-64 nibble layout.
    ///
    /// Element `64g + sub*32 + l` lives in the `sub` nibble of `qs[32g + l]`,
    /// which is the read pattern [`dequantize_q4_k`] documents, written
    /// backwards.
    fn pack_nibbles(&self) -> [u8; QK_K / 2] {
        let mut qs = [0u8; QK_K / 2];
        for g in 0..4 {
            for l in 0..32 {
                let lo = self.codes[g * 64 + l] & 0x0F;
                let hi = self.codes[g * 64 + 32 + l] & 0x0F;
                qs[g * 32 + l] = lo | (hi << 4);
            }
        }
        qs
    }

    fn into_q4_k(self) -> BlockQ4K {
        BlockQ4K {
            d: f16::from_f32(self.d),
            dmin: f16::from_f32(self.dmin),
            scales: set_scale_min_k4(&self.scales, &self.mins),
            qs: self.pack_nibbles(),
        }
    }

    fn into_q5_k(self) -> BlockQ5K {
        // The fifth bit of element `64g + sub*32 + l` is bit `2g + sub` of
        // `qh[l]` — one plane reused by all four passes, as the dequant docs
        // spell out.
        let mut qh = [0u8; QK_K / 8];
        for (l, slot) in qh.iter_mut().enumerate() {
            for g in 0..4 {
                for sub in 0..2 {
                    let code = self.codes[g * 64 + sub * 32 + l];
                    *slot |= ((code >> 4) & 1) << (2 * g + sub);
                }
            }
        }
        BlockQ5K {
            d: f16::from_f32(self.d),
            dmin: f16::from_f32(self.dmin),
            scales: set_scale_min_k4(&self.scales, &self.mins),
            qh,
            qs: self.pack_nibbles(),
        }
    }
}

/// Quantizes 256 values into a Q6_K superblock.
///
/// Not a port of llama.cpp's search-based quantizer (see module docs): this
/// picks each group's int8 scale directly from that group's max magnitude,
/// relative to a per-superblock fp16 delta derived from the overall max
/// magnitude, then rounds each element to the nearest representable code
/// in `[-32, 31]`.
pub fn quantize_q6_k(x: &[f32; QK_K]) -> BlockQ6K {
    let global_amax = x.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    // Choose d so that a group scale of 127 (the largest representable
    // int8) together with a code of 32 (the largest representable
    // magnitude) can reach the block's largest element.
    let d = if global_amax > 0.0 {
        global_amax / (32.0 * 127.0)
    } else {
        0.0
    };

    let mut scales = [0i8; QK_K / 16];
    let mut ql = [0u8; QK_K / 2];
    let mut qh = [0u8; QK_K / 4];

    for half in 0..2 {
        for lane in 0..4 {
            for is in 0..2 {
                let (scale_index, positions) = q6_k_group_positions(half, lane, is);

                let group_amax = positions.iter().fold(0.0f32, |acc, &p| acc.max(x[p].abs()));
                let sc = if d > 0.0 {
                    (group_amax / (d * 32.0)).round().clamp(0.0, 127.0) as i8
                } else {
                    0
                };
                scales[scale_index] = sc;

                let denom = d * f32::from(sc);
                let l_start = is * 16;
                for (k, &pos) in positions.iter().enumerate() {
                    let l = l_start + k;
                    let code = if denom != 0.0 {
                        (x[pos] / denom).round().clamp(-32.0, 31.0) as i32
                    } else {
                        0
                    };
                    let raw = (code + 32) as u8; // 0..=63

                    let qh_byte_index = half * 32 + l;
                    let shift = (lane as u32) * 2;
                    qh[qh_byte_index] |= (raw >> 4) << shift;

                    // lanes 0 and 2 pack into the low/high nibble of
                    // ql[l], lanes 1 and 3 into ql[l + 32], matching the
                    // dequant read pattern (ql[l]&0xF / ql[l]>>4 for
                    // lanes 0/2, ql[l+32]&0xF / ql[l+32]>>4 for lanes 1/3).
                    let (ql_index, nibble_high) = match lane {
                        0 => (l, false),
                        1 => (l + 32, false),
                        2 => (l, true),
                        3 => (l + 32, true),
                        _ => unreachable!(),
                    };
                    let low4 = raw & 0xF;
                    let ql_byte_index = half * 64 + ql_index;
                    if nibble_high {
                        ql[ql_byte_index] |= low4 << 4;
                    } else {
                        ql[ql_byte_index] |= low4;
                    }
                }
            }
        }
    }

    BlockQ6K {
        ql,
        qh,
        scales,
        d: f16::from_f32(d),
    }
}
