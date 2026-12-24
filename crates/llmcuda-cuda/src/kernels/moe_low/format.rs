//! The formats, and how a stack is laid out on the device.

use std::ops::Range;

use super::LowError;

/// Weights in a superblock of every format here.
pub(super) const SUPERBLOCK: usize = 256;

/// A format these kernels read an expert stack in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LowFormat {
    /// IQ2_XXS, 2.06 bits a weight.
    Iq2Xxs,
    /// IQ2_S, 2.56 bits.
    Iq2S,
    /// IQ3_XXS, 3.06 bits.
    Iq3Xxs,
    /// IQ3_S, 3.44 bits.
    Iq3S,
    /// IQ4_XS, 4.25 bits.
    Iq4Xs,
    /// Q4_K, 4.5 bits.
    Q4K,
}

impl LowFormat {
    /// Every format, in the order of the kernels' format codes.
    pub const ALL: [Self; 6] = [
        Self::Iq2Xxs,
        Self::Iq2S,
        Self::Iq3Xxs,
        Self::Iq3S,
        Self::Iq4Xs,
        Self::Q4K,
    ];

    /// The format of a ggml tensor type name as GGUF tools print it
    /// (`IQ3_S`, in either case), when these kernels read it.
    pub fn of_ggml_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|f| f.name().eq_ignore_ascii_case(name))
    }

    /// ggml's name for it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2S => "IQ2_S",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq3S => "IQ3_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::Q4K => "Q4_K",
        }
    }

    /// Bytes of 256 weights, in the file and on the device alike.
    pub const fn superblock_bytes(self) -> usize {
        match self {
            Self::Iq2Xxs => 66,
            Self::Iq2S => 82,
            Self::Iq3Xxs => 98,
            Self::Iq3S => 110,
            Self::Iq4Xs => 136,
            Self::Q4K => 144,
        }
    }

    /// Bytes of a `[experts][rows][cols]` stack.
    pub const fn stack_bytes(self, experts: usize, rows: usize, cols: usize) -> usize {
        experts * rows * (cols / SUPERBLOCK) * self.superblock_bytes()
    }

    /// The kernels' code for it. Mirrors `ML_IQ2XXS` and the rest.
    pub(super) const fn code(self) -> usize {
        self as usize
    }

    /// Bytes a superblock has in each plane, widest alignment first.
    /// Mirrors `ml_plane`.
    const fn planes(self) -> &'static [usize] {
        match self {
            // Index bytes and sign words as the file interleaves them; d.
            Self::Iq2Xxs => &[64, 2],
            // An index word and a sign word a sub-block; high index bits
            // and scales, a byte each a sub-block; d.
            Self::Iq2S => &[64, 16, 2],
            // Indices; signs and scale; d.
            Self::Iq3Xxs => &[64, 32, 2],
            // Indices; signs; high index bits; scales; d.
            Self::Iq3S => &[64, 32, 8, 4, 2],
            // Table indices, element `i` of a sub-block in nibble `i`; the
            // file's eight header bytes.
            Self::Iq4Xs => &[128, 8],
            // Codes, elements `8 w + b` and `8 w + 4 + b` of a sub-block in
            // the low and high nibble of byte `b` of word `w`; the file's
            // sixteen header bytes.
            Self::Q4K => &[128, 16],
        }
    }

    /// One file superblock's bytes, dealt to `planes`.
    fn deal(self, sb: &[u8], planes: [&mut [u8]; 5]) {
        let [p0, p1, p2, p3, p4] = planes;
        match self {
            Self::Iq2Xxs => {
                p0.copy_from_slice(&sb[2..66]);
                p1.copy_from_slice(&sb[..2]);
            }
            Self::Iq2S => {
                let (index, signs) = sb[2..66].split_at(32);
                for j in 0..8 {
                    p0[8 * j..8 * j + 4].copy_from_slice(&index[4 * j..4 * j + 4]);
                    p0[8 * j + 4..8 * j + 8].copy_from_slice(&signs[4 * j..4 * j + 4]);
                    p1[2 * j] = sb[66 + j];
                    p1[2 * j + 1] = sb[74 + j];
                }
                p2.copy_from_slice(&sb[..2]);
            }
            Self::Iq3Xxs => {
                p0.copy_from_slice(&sb[2..66]);
                p1.copy_from_slice(&sb[66..98]);
                p2.copy_from_slice(&sb[..2]);
            }
            Self::Iq3S => {
                p0.copy_from_slice(&sb[2..66]);
                p1.copy_from_slice(&sb[74..106]);
                p2.copy_from_slice(&sb[66..74]);
                p3.copy_from_slice(&sb[106..110]);
                p4.copy_from_slice(&sb[..2]);
            }
            Self::Iq4Xs => {
                // Byte `k` of a sub-block's sixteen holds elements `k` and
                // `k + 16`.
                for (src, dst) in sb[8..]
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(p0.as_chunks_mut::<16>().0)
                {
                    for k in 0..8 {
                        dst[k] = (src[2 * k] & 15) | (src[2 * k + 1] << 4);
                        dst[8 + k] = (src[2 * k] >> 4) | (src[2 * k + 1] & 0xF0);
                    }
                }
                p1.copy_from_slice(&sb[..8]);
            }
            Self::Q4K => {
                // Byte `i` of a pair's 32 holds element `i` of its first
                // sub-block and of its second.
                for (src, dst) in sb[16..]
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(p0.as_chunks_mut::<32>().0)
                {
                    for w in 0..4 {
                        for b in 0..4 {
                            let (lo, hi) = (src[8 * w + b], src[8 * w + 4 + b]);
                            dst[4 * w + b] = (lo & 15) | (hi << 4);
                            dst[16 + 4 * w + b] = (lo >> 4) | (hi & 0xF0);
                        }
                    }
                }
                p1.copy_from_slice(&sb[..16]);
            }
        }
    }
}

/// The part of an expert stack one card holds, and its lay-out for the
/// kernels.
///
/// The file has a stack as `[experts][rows][cols]` weights, `cols` fastest,
/// in superblocks of 256 `cols`. The device has the same bytes, an expert
/// after another, with each expert's superblocks taken apart into planes:
/// every expert's first plane, then its second. No field of a 66-, 82-, 98-
/// or 110-byte superblock is aligned past two bytes in the file; in planes
/// each is aligned to its own width, so a thread loads a sub-block's
/// indices as one word where the file's order takes it five.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackLayout {
    /// Format of the stack.
    pub format: LowFormat,
    /// Output rows of an expert's matrix in the file.
    pub rows: usize,
    /// Its contraction in the file.
    pub cols: usize,
    /// The rows kept.
    pub keep_rows: Range<usize>,
    /// The part of the contraction kept, whole superblocks.
    pub keep_cols: Range<usize>,
}

impl StackLayout {
    /// A stack kept whole.
    pub fn whole(format: LowFormat, rows: usize, cols: usize) -> Self {
        Self {
            format,
            rows,
            cols,
            keep_rows: 0..rows,
            keep_cols: 0..cols,
        }
    }

    /// Bytes of one expert in the file.
    pub fn file_expert_bytes(&self) -> usize {
        self.format.stack_bytes(1, self.rows, self.cols)
    }

    /// Bytes of one expert's kept part on the device.
    pub fn device_expert_bytes(&self) -> usize {
        self.format
            .stack_bytes(1, self.keep_rows.len(), self.keep_cols.len())
    }

    fn check(&self) -> Result<(), LowError> {
        let whole = |n: usize| n.is_multiple_of(SUPERBLOCK);
        let inside = |r: &Range<usize>, n: usize| r.start < r.end && r.end <= n;
        if !whole(self.cols)
            || !whole(self.keep_cols.start)
            || !whole(self.keep_cols.end)
            || !self.keep_rows.len().is_multiple_of(32)
            || !inside(&self.keep_cols, self.cols)
            || !inside(&self.keep_rows, self.rows)
        {
            return Err(LowError::Layout(Box::new(self.clone())));
        }
        Ok(())
    }

    /// One expert's kept part, from its [`Self::file_expert_bytes`] in the
    /// file into `device`, [`Self::device_expert_bytes`] long.
    pub fn pack_expert(&self, file: &[u8], device: &mut [u8]) -> Result<(), LowError> {
        self.check()?;
        if file.len() != self.file_expert_bytes() || device.len() != self.device_expert_bytes() {
            return Err(LowError::StackBytes {
                expected: self.file_expert_bytes(),
                found: file.len(),
            });
        }
        let sb_bytes = self.format.superblock_bytes();
        let row_bytes = self.cols / SUPERBLOCK * sb_bytes;
        let kept = self.keep_rows.len() * (self.keep_cols.len() / SUPERBLOCK);
        let cut = self.keep_cols.start / SUPERBLOCK * sb_bytes
            ..self.keep_cols.end / SUPERBLOCK * sb_bytes;

        let widths = self.format.planes();
        let mut rest = device;
        let mut planes: [&mut [u8]; 5] = Default::default();
        for (plane, width) in planes.iter_mut().zip(widths) {
            (*plane, rest) = rest.split_at_mut(kept * width);
        }
        let superblocks = file
            .chunks_exact(row_bytes)
            .skip(self.keep_rows.start)
            .take(self.keep_rows.len())
            .flat_map(|row| row[cut.clone()].chunks_exact(sb_bytes));
        for (at, sb) in superblocks.enumerate() {
            let mut p = 0;
            let fields = planes.each_mut().map(|plane| {
                let width = widths.get(p).copied().unwrap_or(0);
                p += 1;
                &mut plane[at * width..(at + 1) * width]
            });
            self.format.deal(sb, fields);
        }
        Ok(())
    }

    /// Every expert of `file`, a whole stack, on as many threads as the host
    /// has. Holds the packed stack in host memory: a loader short of that
    /// takes [`Self::pack_expert`] an expert at a time.
    pub fn pack(&self, file: &[u8]) -> Result<Vec<u8>, LowError> {
        self.check()?;
        let (from, to) = (self.file_expert_bytes(), self.device_expert_bytes());
        if file.is_empty() || !file.len().is_multiple_of(from) {
            return Err(LowError::StackBytes {
                expected: from,
                found: file.len(),
            });
        }
        let experts = file.len() / from;
        let mut out = vec![0u8; experts * to];
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(experts);
        let per = experts.div_ceil(threads);
        std::thread::scope(|scope| {
            let workers: Vec<_> = out
                .chunks_mut(per * to)
                .zip(file.chunks(per * from))
                .map(|(dst, src)| {
                    scope.spawn(move || {
                        dst.chunks_exact_mut(to)
                            .zip(src.chunks_exact(from))
                            .try_for_each(|(d, s)| self.pack_expert(s, d))
                    })
                })
                .collect();
            workers
                .into_iter()
                .try_for_each(|w| w.join().expect("packing does not panic"))
        })?;
        Ok(out)
    }
}
