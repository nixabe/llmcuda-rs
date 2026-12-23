//! The shapes a launch is told.

use llmcuda_backend::LaunchDims;

use super::engram::BLOCK_IQ4_NL_BYTES;
use super::error::Qwen4Error;

/// Largest block the row kernels launch: one thread per element up to this,
/// a strided walk beyond it.
pub(super) const MAX_BLOCK: usize = 1024;

/// One block per row, a thread per element up to [`MAX_BLOCK`], and one float
/// of shared memory per warp for the block reduction.
pub(super) fn row_cfg(rows: usize, width: usize) -> LaunchDims {
    let block = width.next_multiple_of(32).clamp(32, MAX_BLOCK);
    LaunchDims {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (block as u32, 1, 1),
        shared_mem_bytes: (block.div_ceil(32) * size_of::<f32>()) as u32,
    }
}

/// A grid-stride launch over `n` elements, capped so the shape does not
/// track a host-side length (`AGENTS.md` rule 5).
pub(super) fn elementwise_cfg(n: usize) -> LaunchDims {
    const BLOCK: usize = 256;
    LaunchDims {
        grid_dim: (n.div_ceil(BLOCK).clamp(1, 1024) as u32, 1, 1),
        block_dim: (BLOCK as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// The residual's geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Streams {
    /// Width of one stream, the model's hidden size.
    pub hidden: usize,
    /// Parallel streams.
    pub streams: usize,
    /// Bottleneck width of the mixers.
    pub rank: usize,
}

impl Streams {
    /// Width of the residual: every stream side by side.
    pub const fn wide(&self) -> usize {
        self.hidden * self.streams
    }

    /// Length of one position's bottleneck row for a mixer that feeds its
    /// block's output back: the bottleneck, then one weight per stream.
    pub const fn bottleneck_row(&self) -> usize {
        self.rank + self.streams
    }
}

/// The n-gram embedding's geometry at its layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramShape {
    /// Width of one table row.
    pub row_dim: usize,
    /// Hash heads, the rows one position gathers.
    pub heads: usize,
    /// Taps of the convolution.
    pub kernel: usize,
    /// Positions between taps: the n-gram size.
    pub dilation: usize,
}

impl EngramShape {
    /// Width of one position's gathered embedding.
    pub const fn embedding(&self) -> usize {
        self.row_dim * self.heads
    }

    /// Positions of convolution history a sequence carries.
    pub const fn history(&self) -> usize {
        (self.kernel - 1) * self.dilation
    }

    /// Bytes of one IQ4_NL table row.
    pub const fn row_bytes(&self) -> usize {
        self.row_dim / 32 * BLOCK_IQ4_NL_BYTES
    }
}

/// The sparse-attention indexer's geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Indexer {
    /// Query heads, over one shared key head.
    pub heads: usize,
    /// Width of a head.
    pub dim: usize,
    /// Positions per block.
    pub block: usize,
    /// Most blocks a query reads whole.
    pub keep: usize,
    /// Rotated dimensions of a head, even and at most `dim`.
    pub rope_dim: usize,
    /// Rotary base.
    pub theta: f32,
    /// RMSNorm epsilon.
    pub eps: f32,
}

impl Indexer {
    /// Complete blocks visible to the query at `position`.
    pub const fn visible(&self, position: usize) -> usize {
        (position + 1) / self.block
    }

    /// Whole blocks the query at `position` reads.
    pub const fn blocks_read(&self, position: usize) -> usize {
        let visible = self.visible(position);
        if visible < self.keep {
            visible
        } else {
            self.keep
        }
    }

    /// First position of the open block the query at `position` reads to
    /// its own position.
    pub const fn tail_start(&self, position: usize) -> usize {
        self.visible(position) * self.block
    }

    /// Positions the query at `position` reads.
    pub const fn rows_read(&self, position: usize) -> usize {
        self.blocks_read(position) * self.block + position + 1 - self.tail_start(position)
    }

    /// Most positions any query reads.
    pub const fn max_rows_read(&self) -> usize {
        (self.keep + 1) * self.block - 1
    }

    /// Whether the query at `position` reads every position before it.
    pub const fn is_dense(&self, position: usize) -> bool {
        self.visible(position) <= self.keep
    }

    pub(super) fn check(&self) -> Result<(), Qwen4Error> {
        for (what, value, ok) in [
            ("indexer head width", self.dim, self.dim > 0),
            ("indexer heads", self.heads, self.heads > 0),
            ("indexer block", self.block, self.block > 0),
            ("indexer blocks kept", self.keep, self.keep > 0),
            (
                "indexer rotary width",
                self.rope_dim,
                self.rope_dim.is_multiple_of(2) && self.rope_dim <= self.dim,
            ),
        ] {
            if !ok {
                return Err(Qwen4Error::UnsupportedShape { what, value });
            }
        }
        Ok(())
    }
}
