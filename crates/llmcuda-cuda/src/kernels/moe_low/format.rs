//! The formats, and how a stack is laid out on the device.

use std::ops::Range;

use super::LowError;
use super::pack::{TILE, pack_superblock};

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
    /// MXFP4, 4.25 bits: E2M1 values, a power of two for every 32.
    Mxfp4,
    /// Q6_K, 6.56 bits.
    Q6K,
}

impl LowFormat {
    /// Every format, in the order of the kernels' format codes.
    pub const ALL: [Self; 8] = [
        Self::Iq2Xxs,
        Self::Iq2S,
        Self::Iq3Xxs,
        Self::Iq3S,
        Self::Iq4Xs,
        Self::Q4K,
        Self::Mxfp4,
        Self::Q6K,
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
            Self::Mxfp4 => "MXFP4",
            Self::Q6K => "Q6_K",
        }
    }

    /// Bytes of 256 weights, in the file and on the device alike.
    pub const fn superblock_bytes(self) -> usize {
        match self {
            Self::Iq2Xxs => 66,
            Self::Iq2S => 82,
            Self::Iq3Xxs => 98,
            Self::Iq3S => 110,
            Self::Iq4Xs | Self::Mxfp4 => 136,
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }

    /// Bytes of a `[experts][rows][cols]` stack.
    pub const fn stack_bytes(self, experts: usize, rows: usize, cols: usize) -> usize {
        experts * rows * (cols / SUPERBLOCK) * self.superblock_bytes()
    }

    /// Whether its weights are read out of a table. Mirrors `ml_coded`.
    pub(super) const fn has_codebook(self) -> bool {
        !matches!(self, Self::Iq4Xs | Self::Q4K | Self::Mxfp4 | Self::Q6K)
    }

    /// The kernels' code for it. Mirrors `ML_IQ2XXS` and the rest.
    pub(super) const fn code(self) -> usize {
        self as usize
    }
}

/// The part of an expert stack one card holds, and its lay-out for the
/// kernels.
///
/// The file has a stack as `[experts][rows][cols]` weights, `cols` fastest,
/// in superblocks of 256 `cols`. The device has the same bytes as
/// `[experts][rows / 32][cols / 256]` tiles: superblock `c` of 32 rows side
/// by side, which are what a warp or four contract at a time, so a launch
/// reads whole cache lines and leaves none half used for another block to
/// fetch again. Inside a tile the superblocks are taken apart and their bits
/// put where unpacking them takes the fewest instructions.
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
            || !self.keep_rows.len().is_multiple_of(TILE)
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
        let cut = self.keep_cols.start / SUPERBLOCK * sb_bytes
            ..self.keep_cols.end / SUPERBLOCK * sb_bytes;

        let superblocks = cut.len() / sb_bytes;
        for (tile, rows) in file
            .chunks_exact(row_bytes)
            .skip(self.keep_rows.start)
            .take(self.keep_rows.len())
            .collect::<Vec<_>>()
            .chunks(TILE)
            .enumerate()
        {
            let out = &mut device[tile * superblocks * TILE * sb_bytes..];
            for (c, out) in out
                .chunks_exact_mut(TILE * sb_bytes)
                .take(superblocks)
                .enumerate()
            {
                for (r, row) in rows.iter().enumerate() {
                    let sb = &row[cut.start + c * sb_bytes..][..sb_bytes];
                    pack_superblock(self.format, sb, r, out);
                }
            }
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
