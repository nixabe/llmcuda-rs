//! What outlives a pass: the caches' formats and sizes, and the per-head
//! weights.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, DeviceAddress};

use super::{Hy4Error, INDEX_DIM, POOL, ROPE, ROW};
use crate::backend::Cuda;

/// How a latent cache stores its rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowFormat {
    /// Binary16, 1,152 bytes a row.
    Half,
    /// llama.cpp's `q8_0` arithmetic, 612 bytes a row: a scale a block of 32.
    /// Four rows are one record, their codes and then their scales, so that
    /// a record is a multiple of sixteen bytes.
    Q8_0,
}

impl RowFormat {
    /// Bytes a cache of `positions` rows takes. Rows are laid out a pool at
    /// a time, so it holds whole pools.
    pub const fn bytes(self, positions: usize) -> usize {
        let pools = positions.div_ceil(POOL);
        match self {
            Self::Half => pools * POOL * ROW * 2,
            Self::Q8_0 => pools * POOL * (ROW + ROW / 32 * 2),
        }
    }
}

/// Pools whose keys lie together, in an order of the kernels' own
/// (`hy_pool_at`).
const KEY_POOLS: usize = 8;

/// Bytes of the pool keys of a sequence of up to `positions`: 128 binary16
/// a complete pool, whole eights of pools.
pub const fn pool_key_bytes(positions: usize) -> usize {
    (positions / POOL).next_multiple_of(KEY_POOLS) * INDEX_DIM * 2
}

/// Where element `element` of pool `pool`'s key is among a sequence's pool
/// keys, in binary16.
pub const fn pool_key_place(pool: usize, element: usize) -> usize {
    let (quarter, stretch) = (element / 32, element / 8 % 4);
    pool / KEY_POOLS * KEY_POOLS * INDEX_DIM
        + stretch * 256
        + pool % KEY_POOLS * 32
        + quarter * 8
        + element % 8
}

/// Positions the ring of indexer members holds.
pub const OPEN_RING: usize = 32;

/// Bytes of that ring: a value, a gate and a rotation a position, fp32.
pub const OPEN_RING_BYTES: usize = OPEN_RING * (2 * INDEX_DIM + ROPE) * 4;

/// Most rows one sequence may bring for its pools' keys and its ring to be
/// written by one launch: past it a new member can take the place of one the
/// pass's first pool still reads.
pub(super) const OPEN_RING_ROWS: usize = OPEN_RING - POOL;

/// Whether a sparse layer can go back to `length` positions after having
/// held `most`: the members of the pool open at `length` must still be in
/// the ring.
///
/// `most` is the largest length reached since the ring last held every
/// member down to `length`'s pool. A rollback of up to
/// `OPEN_RING - POOL + 1` rows is always in reach.
pub const fn open_ring_reaches(length: usize, most: usize) -> bool {
    length.is_multiple_of(POOL) || length / POOL * POOL + OPEN_RING >= most
}

/// Positions a window layer's ring needs for passes of up to `pass_rows`
/// rows a sequence, going back up to `rollback` rows: the window of the
/// first row of a pass must outlive the pass's own writes, and that of a
/// rolled-back length the writes it undoes.
///
/// `reach` is the most positions a row reads: [`WINDOW`](super::WINDOW) for
/// text, more over images (see [`window_starts`](super::window_starts)).
pub const fn window_ring(reach: usize, pass_rows: usize, rollback: usize) -> usize {
    let past = if pass_rows > rollback {
        pass_rows
    } else {
        rollback
    };
    (reach - 1 + past).next_multiple_of(POOL)
}

/// One sequence's caches at one layer. A window layer has only the first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slot {
    /// [`RowFormat::bytes`], sixteen-byte aligned.
    pub latent: DeviceAddress,
    /// [`pool_key_bytes`].
    pub pools: DeviceAddress,
    /// [`OPEN_RING_BYTES`].
    pub open: DeviceAddress,
}

impl Slot {
    /// A window layer's.
    pub const fn window(latent: DeviceAddress) -> Self {
        let none = DeviceAddress::from_raw(0);
        Self {
            latent,
            pools: none,
            open: none,
        }
    }
}

/// A layer's slots as the device reads them, `[sequences][3]`.
pub fn slot_table(slots: &[Slot]) -> Vec<u64> {
    slots
        .iter()
        .flat_map(|s| [s.latent.raw(), s.pools.raw(), s.open.raw()])
        .collect()
}

/// A matrix a head, `[heads][output][input]`, Q8_0 with the codes and the
/// binary16 scales apart.
pub struct HeadStack {
    pub(super) quants: CudaSlice<i8>,
    pub(super) scales: CudaSlice<u16>,
    pub(super) heads: usize,
    pub(super) output: usize,
    pub(super) input: usize,
}

impl HeadStack {
    /// Upload a stack from its GGUF bytes: `heads * output` rows of
    /// `input / 32` blocks of a binary16 scale and 32 codes. A card that
    /// holds some of the heads passes their rows alone.
    pub fn upload(
        stream: &Arc<CudaStream>,
        q8_0: &[u8],
        heads: usize,
        output: usize,
        input: usize,
    ) -> Result<Self, Hy4Error> {
        if !input.is_multiple_of(64) || !output.is_multiple_of(16) {
            return Err(Hy4Error::Shape("a per-head matrix's sides"));
        }
        let blocks = heads * output * input / 32;
        if q8_0.len() != blocks * 34 {
            return Err(Hy4Error::TooShort {
                what: "per-head Q8_0 bytes",
                needed: blocks * 34,
                got: q8_0.len(),
            });
        }
        let mut quants = Vec::with_capacity(blocks * 32);
        let mut scales = Vec::with_capacity(blocks);
        for block in q8_0.as_chunks::<34>().0 {
            scales.push(u16::from_le_bytes([block[0], block[1]]));
            quants.extend(block[2..].iter().map(|&q| q as i8));
        }
        Ok(Self {
            quants: Cuda::upload(stream, &quants)?,
            scales: Cuda::upload(stream, &scales)?,
            heads,
            output,
            input,
        })
    }

    /// Heads it holds a matrix for.
    pub fn heads(&self) -> usize {
        self.heads
    }

    /// Device bytes it holds.
    pub fn bytes(&self) -> usize {
        self.quants.len() + self.scales.len() * 2
    }
}
