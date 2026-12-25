//! The codebook formats of two and three bits, laid out for loads.
//!
//! ggml packs one of their superblocks (256 weights) as an fp16 scale and
//! then its fields in turn, which leaves every field two bytes past an
//! aligned address. [`LowBit::planes`] sorts a whole matrix by field
//! instead: all of its codebook indices, then all of its signs, and so on,
//! each plane `[rows][..]` and in sequence order along a row. No bit is
//! added, so a matrix is the size it has in the file, and every field a
//! kernel wants is one aligned load.
//!
//! | format | indices | signs | high bits | sub-block scales | `d` |
//! | --- | --- | --- | --- | --- | --- |
//! | IQ2_XXS | K / 8 | K / 8, with the scales | | | K / 128 |
//! | IQ2_S | K / 8 | K / 8 | K / 32 | K / 32 | K / 128 |
//! | IQ3_XXS | K / 4 | K / 8, with the scales | | | K / 128 |
//! | IQ3_S | K / 4 | K / 8 | K / 32 | K / 64 | K / 128 |
//!
//! (bytes a row of K weights). `low_bit.cuh` reads it. A weight is a
//! codebook magnitude, a sign, the sub-block's odd multiplier `2 s + 1`,
//! `d`, and the format's own power of two ([`LowBit::unit`]).

/// A codebook format of two or three bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LowBit {
    Iq2Xxs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
}

/// Words of the codebooks [`LowBit::codebooks`] concatenates.
pub const CODEBOOK_WORDS: usize = 1024 + 256 + 256 + 128;

impl LowBit {
    pub const ALL: [Self; 4] = [Self::Iq2Xxs, Self::Iq2S, Self::Iq3Xxs, Self::Iq3S];

    /// Bytes of a superblock, in the file and in the planes.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Iq2Xxs => 66,
            Self::Iq2S => 82,
            Self::Iq3Xxs => 98,
            Self::Iq3S => 110,
        }
    }

    /// The power of two in every weight of the format: ggml's scales are
    /// `(s + 1/2) / 4`, `(2 s + 1) / 8`, `(s + 1/2) / 2` and `2 s + 1`.
    pub const fn unit(self) -> f32 {
        match self {
            Self::Iq2Xxs | Self::Iq2S => 0.125,
            Self::Iq3Xxs => 0.25,
            Self::Iq3S => 1.0,
        }
    }

    /// The fields of a ggml superblock after `d`, in the planes' order: the
    /// first byte, the bytes, and how many of them are one group of 32
    /// weights' (zero where a byte is two groups').
    const fn fields(self) -> &'static [(usize, usize)] {
        match self {
            // Eight pairs of (four indices, signs and scale); see `planes`.
            Self::Iq2Xxs => &[(2, 32), (34, 32)],
            // qs[32], signs[32], qh[8], scales[8].
            Self::Iq2S => &[(2, 32), (34, 32), (66, 8), (74, 8)],
            // qs[64], signs and scales[32].
            Self::Iq3Xxs => &[(2, 64), (66, 32)],
            // qs[64], qh[8], signs[32], scales[4]: signs before high bits.
            Self::Iq3S => &[(2, 64), (74, 32), (66, 8), (106, 4)],
        }
    }

    /// A matrix `[rows][k]` of ggml superblocks, sorted by field.
    ///
    /// # Panics
    ///
    /// If `k` is not whole superblocks or `bytes` is not the matrix.
    pub fn planes(self, bytes: &[u8], rows: usize, k: usize) -> Vec<u8> {
        assert!(k.is_multiple_of(256), "{k} is not whole superblocks");
        let blocks = rows * (k / 256);
        let size = self.block_bytes();
        assert_eq!(bytes.len(), blocks * size, "not a matrix of the format");
        let mut out = Vec::with_capacity(bytes.len());
        for (plane, &(at, len)) in self.fields().iter().enumerate() {
            for block in bytes.chunks_exact(size) {
                if self == Self::Iq2Xxs {
                    // ggml alternates a word of indices and one of signs.
                    for pair in block[2..].as_chunks::<8>().0 {
                        out.extend_from_slice(&pair[4 * plane..][..4]);
                    }
                } else {
                    out.extend_from_slice(&block[at..][..len]);
                }
            }
        }
        for block in bytes.chunks_exact(size) {
            out.extend_from_slice(&block[..2]);
        }
        out
    }

    /// The four codebooks as `low_bit.cuh` addresses them, from ggml's
    /// tables: `iq2s_grid`, `iq2xxs_grid`, `iq3s_grid`, `iq3xxs_grid`.
    pub fn codebooks(
        iq2s: &[u64; 1024],
        iq2xxs: &[u64; 256],
        iq3s: &[u32; 512],
        iq3xxs: &[u32; 256],
    ) -> Vec<u64> {
        let pairs = |table: &[u32]| -> Vec<u64> {
            let pairs = table.as_chunks::<2>().0.iter();
            pairs
                .map(|p| u64::from(p[0]) | u64::from(p[1]) << 32)
                .collect()
        };
        let words = [&iq2s[..], &iq2xxs[..], &pairs(iq3s), &pairs(iq3xxs)].concat();
        debug_assert_eq!(words.len(), CODEBOOK_WORDS);
        words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two rows of two superblocks whose every byte says where it was.
    #[test]
    fn planes_hold_every_field_in_sequence_order() {
        for format in LowBit::ALL {
            let size = format.block_bytes();
            let bytes: Vec<u8> = (0..4 * size)
                .map(|i| (i / size * 64 + i % size % 61) as u8)
                .collect();
            let planes = format.planes(&bytes, 2, 512);
            assert_eq!(planes.len(), bytes.len());
            // The last plane is each superblock's `d`.
            for b in 0..4 {
                assert_eq!(planes[4 * size - 8 + 2 * b..][..2], bytes[b * size..][..2]);
            }
            // Indices of the second superblock follow the first's.
            let indices = format.fields()[0].1;
            let at = |i: usize| match format {
                LowBit::Iq2Xxs => 2 + i / 4 * 8 + i % 4,
                _ => 2 + i,
            };
            for i in 0..indices {
                assert_eq!(planes[indices + i], bytes[size + at(i)], "{format:?} {i}");
            }
            let mut sorted = (planes.clone(), bytes.clone());
            sorted.0.sort_unstable();
            sorted.1.sort_unstable();
            assert_eq!(sorted.0, sorted.1, "{format:?} lost a byte");
        }
    }
}
