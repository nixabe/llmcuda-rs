//! One superblock of a file, as the kernels' four records of it.
//!
//! What a low-bit weight costs to contract is mostly integer instructions
//! to take it out of its superblock, so the bits are put where that takes
//! fewest:
//!
//! - **A record is what a thread loads**: a quarter of a row's superblock,
//!   64 weights in a row, in one to four aligned loads. A quarter, because
//!   `mma.m16n8k8` takes a row's eight columns from four threads
//!   (`wide.cuh`).
//! - **Indices are end to end.** IQ2_S and IQ3_S keep the top bits of an
//!   index apart from its byte; joined, an index is one shift and one mask.
//! - **Signs are where they are used.** IQ3's bit `8 b + 7 - k` is the sign
//!   of element `4 k + b`: one shift puts the signs of any four neighbours at
//!   the tops of four bytes, and of any two a pair apart at the tops of two
//!   halves. IQ2's bit `4 b + m` is that of element `8 m + b`: one shift
//!   puts an index's eight signs over the eight codes it reads (`ml_dot`).
//! - **A scale where a sign is implied.** IQ2_XXS and IQ3_XXS store seven
//!   signs of eight; the scale takes the eighth's four places, IQ2's a
//!   nibble, IQ3's in the order one multiplication joins.
//!
//! - **A code that is signed as it is taken out.** Q6_K's six bits less 32
//!   are their own two's complement with the upper bit turned over; in the
//!   top of a byte there is no sign to extend (`ml_values`).
//!
//! Nothing is added or dropped: a superblock is the file's bytes in number,
//! and each step can be undone.

use super::LowFormat;

/// Rows a tile holds side by side. Mirrors `ML_TILE`.
pub(super) const TILE: usize = 32;

/// Bit `b` of a byte at bit `at[b]`.
const fn spread(at: [u32; 8]) -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut b = 0;
        while b < 8 {
            table[byte] |= ((byte >> b) as u32 & 1) << at[b];
            b += 1;
        }
        byte += 1;
    }
    table
}

/// Eight signs, elements `8 g ..`, as they stand in a sign word before the
/// shift that makes room for the other groups': by `g` up in IQ2's, by
/// `2 g` down in IQ3's.
const IQ2_SIGNS: [u32; 256] = spread([0, 4, 8, 12, 16, 20, 24, 28]);
const IQ3_SIGNS: [u32; 256] = spread([7, 15, 23, 31, 6, 14, 22, 30]);

fn iq2_signs(bytes: [u8; 4]) -> u32 {
    (0..4).fold(0, |w, g| w | IQ2_SIGNS[usize::from(bytes[g])] << g)
}

fn iq3_signs(bytes: [u8; 4]) -> u32 {
    (0..4).fold(0, |w, g| w | IQ3_SIGNS[usize::from(bytes[g])] >> (2 * g))
}

/// Seven signs a group and a four-bit scale, as the files have them in a
/// word: the signs a byte a group, and the scale.
fn signs_and_scale(aux: u32) -> ([u8; 4], u32) {
    (
        core::array::from_fn(|g| ((aux >> (7 * g)) & 127) as u8),
        aux >> 28,
    )
}

fn iq2_signs_with_scale(aux: u32) -> u32 {
    let (signs, scale) = signs_and_scale(aux);
    iq2_signs(signs) | scale << 28
}

fn iq3_signs_with_scale(aux: u32) -> u32 {
    let (signs, scale) = signs_and_scale(aux);
    [24, 28, 26, 30]
        .into_iter()
        .enumerate()
        .fold(iq3_signs(signs), |w, (i, at)| w | ((scale >> i) & 1) << at)
}

/// Indices of `bits` bits, end to end from the foot of the first word.
struct Stream {
    words: [u32; 5],
    at: usize,
}

impl Stream {
    fn new() -> Self {
        Self {
            words: [0; 5],
            at: 0,
        }
    }

    fn push(&mut self, index: u32, bits: usize) {
        let (i, b) = (self.at / 32, self.at % 32);
        self.words[i] |= index << b;
        if b + bits > 32 {
            self.words[i + 1] |= index >> (32 - b);
        }
        self.at += bits;
    }
}

/// Writes fields of a tile's superblock: planes in turn, each `[4][32]`
/// records or `[32]` rows of one width.
struct Planes<'a> {
    out: &'a mut [u8],
    row: usize,
    at: usize,
}

impl Planes<'_> {
    /// The next plane, of `N` bytes a record: `of` a quarter.
    fn records<const N: usize>(&mut self, of: impl Fn(usize) -> [u8; N]) {
        for q in 0..4 {
            let at = self.at + (q * TILE + self.row) * N;
            self.out[at..at + N].copy_from_slice(&of(q));
        }
        self.at += 4 * TILE * N;
    }

    /// The next plane, of `N` words a record.
    fn words<const N: usize, const B: usize>(&mut self, of: impl Fn(usize) -> [u32; N]) {
        const { assert!(B == 4 * N) };
        self.records::<B>(|q| {
            let words = of(q);
            core::array::from_fn(|b| words[b / 4].to_le_bytes()[b % 4])
        });
    }

    fn rows(&mut self, header: &[u8]) {
        let at = self.at + self.row * header.len();
        self.out[at..at + header.len()].copy_from_slice(header);
        self.at += TILE * header.len();
    }
}

/// Code `i` of a Q6_K superblock less 32, as six bits of two's complement
/// (`dequantize_row_q6_K`, `ggml-quants.c`).
fn q6_signed(sb: &[u8], i: usize) -> u32 {
    let (half, group, at) = (i / 128, i / 32 % 4, i % 32);
    let low = sb[64 * half + 32 * (group % 2) + at] >> (4 * (group / 2)) & 15;
    let high = sb[128 + 32 * half + at] >> (2 * group) & 3;
    u32::from(low | (high ^ 2) << 4)
}

fn word(bytes: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(core::array::from_fn(|b| bytes[4 * i + b]))
}

/// Packs superblock `sb` of the file as row `row` of the tile's superblock
/// `out`, 32 superblocks long.
pub(super) fn pack_superblock(format: LowFormat, sb: &[u8], row: usize, out: &mut [u8]) {
    let mut planes = Planes { out, row, at: 0 };
    match format {
        LowFormat::Iq2Xxs => {
            // Two words a sub-block: four indices, then signs and a scale.
            let body = |i| word(&sb[2..66], i);
            planes.words::<4, 16>(|q| {
                let signs = |i: usize| iq2_signs_with_scale(body(4 * q + 2 * i + 1));
                [body(4 * q), body(4 * q + 2), signs(0), signs(1)]
            });
            planes.rows(&sb[..2]);
        }
        LowFormat::Iq2S => {
            let (index, signs, high, scales) = (&sb[2..34], &sb[34..66], &sb[66..74], &sb[74..82]);
            let streams: [_; 4] = core::array::from_fn(|q| {
                let mut stream = Stream::new();
                for n in 8 * q..8 * q + 8 {
                    let top = u32::from(high[n / 4] >> (2 * (n % 4))) & 3;
                    stream.push(u32::from(index[n]) | top << 8, 10);
                }
                stream.words
            });
            planes.words::<4, 16>(|q| {
                let signs = |i: usize| iq2_signs(word(signs, 2 * q + i).to_le_bytes());
                [streams[q][0], streams[q][1], signs(0), signs(1)]
            });
            planes.words::<1, 4>(|q| {
                let scales = u16::from_le_bytes([scales[2 * q], scales[2 * q + 1]]);
                [streams[q][2] | u32::from(scales) << 16]
            });
            planes.rows(&sb[..2]);
        }
        LowFormat::Iq3Xxs => {
            planes.words::<4, 16>(|q| core::array::from_fn(|i| word(&sb[2..66], 4 * q + i)));
            planes.words::<2, 8>(|q| {
                core::array::from_fn(|i| iq3_signs_with_scale(word(&sb[66..98], 2 * q + i)))
            });
            planes.rows(&sb[..2]);
        }
        LowFormat::Iq3S => {
            let (index, high, signs, scales) = (&sb[2..66], &sb[66..74], &sb[74..106], &sb[106..]);
            let streams: [_; 4] = core::array::from_fn(|q| {
                let mut stream = Stream::new();
                for n in 16 * q..16 * q + 16 {
                    let top = u32::from(high[n / 8] >> (n % 8)) & 1;
                    stream.push(u32::from(index[n]) | top << 8, 9);
                }
                stream.words
            });
            planes.words::<4, 16>(|q| core::array::from_fn(|i| streams[q][i]));
            planes.words::<2, 8>(|q| {
                core::array::from_fn(|i| iq3_signs(word(signs, 2 * q + i).to_le_bytes()))
            });
            planes.records(|q| (streams[q][4] as u16).to_le_bytes());
            planes.records(|q| [scales[q]]);
            planes.rows(&sb[..2]);
        }
        LowFormat::Iq4Xs | LowFormat::Mxfp4 => {
            // Byte `k` of a sub-block's sixteen holds elements `k` and
            // `k + 16`; here element `i` is nibble `i`. IQ4_XS has eight
            // bytes of scales before the eight sub-blocks, MXFP4 a byte of
            // its own before each.
            let mx = format == LowFormat::Mxfp4;
            let first = |j: usize| if mx { 17 * j + 1 } else { 8 + 16 * j };
            let nibble =
                |j: usize, i: usize| u32::from(sb[first(j) + i % 16] >> (4 * (i / 16)) & 15);
            for i in 0..2 {
                planes.words::<4, 16>(|q| {
                    core::array::from_fn(|w| {
                        (0..8).fold(0, |x, n| x | nibble(2 * q + i, 8 * w + n) << (4 * n))
                    })
                });
            }
            let scales: [u8; 8] = core::array::from_fn(|j| sb[if mx { 17 * j } else { j }]);
            planes.rows(&scales);
        }
        LowFormat::Q4K => {
            // Byte `n` of a quarter's 32 holds element `n` of its first
            // sub-block and of its second; here byte `b` of word `w` holds
            // elements `8 w + b` and `8 w + 4 + b`.
            for i in 0..2 {
                planes.words::<4, 16>(|q| {
                    let nibble = |n: usize| u32::from(sb[16 + 32 * q + n] >> (4 * i) & 15);
                    core::array::from_fn(|w| {
                        (0..4).fold(0, |x, b| {
                            let (low, high) = (nibble(8 * w + b), nibble(8 * w + 4 + b));
                            x | (low | high << 4) << (8 * b)
                        })
                    })
                });
            }
            planes.rows(&sb[..16]);
        }
        LowFormat::Q6K => {
            // The low nibbles as Q4_K's codes; then byte `b` of word `w` of
            // the high bits has elements `16 w + 4 f + b`, two bits each.
            let codes: [u32; 256] = core::array::from_fn(|i| q6_signed(sb, i));
            for i in 0..2 {
                planes.words::<4, 16>(|q| {
                    let low = |n: usize| codes[64 * q + 32 * i + n] & 15;
                    core::array::from_fn(|w| {
                        (0..4).fold(0, |x, b| {
                            x | (low(8 * w + b) | low(8 * w + 4 + b) << 4) << (8 * b)
                        })
                    })
                });
            }
            planes.words::<4, 16>(|q| {
                core::array::from_fn(|w| {
                    (0..16).fold(0, |x, n| {
                        x | (codes[64 * q + 16 * w + n] >> 4) << (8 * (n % 4) + 2 * (n / 4))
                    })
                })
            });
            planes.records::<4>(|q| core::array::from_fn(|i| sb[192 + 4 * q + i]));
            planes.rows(&sb[208..]);
        }
    }
}
