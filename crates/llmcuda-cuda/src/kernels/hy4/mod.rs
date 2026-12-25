//! Hy4.1-flash (`hy_v4_flash`) attention: from the outputs of a layer's
//! query, key and indexer projections to the input of its output gate.
//!
//! Every layer keeps one row a position, [`ROW`] wide, that all query heads
//! read for their keys and their values. A window layer reads the last
//! [`WINDOW`] positions, of rotary time ([`window_starts`]); a sparse one its own pool of [`POOL`] and the
//! [`PICKS`] complete pools before it that an indexer scores best. The
//! references are `llmcuda_kernels::hy4`, whose module documentation has the
//! model.
//!
//! What a caller holds:
//!
//! - a [`Pass`], what a launch's rows are: any number of sequences, each
//!   with any number of consecutive positions. Its table and the two
//!   rotation tables ([`Hy4Kernels::turns`]) are uploaded and made once a
//!   pass and read by every layer;
//! - for every sequence and layer a [`Slot`] of caches, sized by
//!   [`RowFormat::bytes`], [`pool_key_bytes`] and [`OPEN_RING_BYTES`]. A
//!   layer's slots are a device table of three addresses a sequence, which
//!   changes only with who is resident;
//! - one [`Hy4Scratch`] a device, for the widest pass;
//! - a layer's weights: [`HeadStack`]s for `k_b` and `v_b`, the rest fp32.
//!
//! [`Hy4Kernels::window_layer`] and [`Hy4Kernels::sparse_layer`] run a
//! layer; the kernels are also there one at a time.
//!
//! **Going back.** Nothing is counted on the device: a pass says where its
//! rows start, and everything past that is as if never written. A latent
//! cache goes back to any length whose rows it still holds
//! ([`window_ring`]); a complete pool's key never changes and one past the
//! length is never read; the open pool's members are in a ring of
//! [`OPEN_RING`] positions ([`open_ring_reaches`]). A checkpoint at a length
//! that is a multiple of [`POOL`] needs no ring at all.
//!
//! **Heads** are a parameter. A card of a tensor-parallel set gives its own
//! run of them, with the matching slices of `q`, the stacks and the sinks,
//! over whole cache rows.
//!
//! CUDA C++, compiled at load.

mod band;
mod cache;
mod front;
mod kernels;
mod layer;
mod pass;
mod read;
mod select;
mod sift;
#[cfg(test)]
mod tests;

pub use cache::{
    HeadStack, OPEN_RING, OPEN_RING_BYTES, RowFormat, Slot, open_ring_reaches, pool_key_bytes,
    pool_key_place, slot_table, window_ring,
};
pub(in crate::kernels) use kernels::ExpandAt;
pub use kernels::{Hy4Kernels, NARROW_ROWS};
pub use layer::{
    AttentionOutput, Hy4Limits, Hy4Scratch, IndexerInputs, IndexerWeights, LayerCaches,
    LayerWeights, PassView, Reads,
};
pub use pass::{Pass, RUN_ROWS, Segment, window_starts};

use crate::dev::DriverError;

/// Width of a cache row: the latent, then the rotated key.
pub const ROW: usize = LATENT + ROPE;
/// Width of the latent, the values' whole and the keys' front.
pub const LATENT: usize = 512;
/// Width of what is rotated of a query and a key.
pub const ROPE: usize = 64;
/// Width of a query head as projected, its last [`ROPE`] rotated here.
pub const QUERY: usize = 256;
/// The unrotated part of it, which `k_b` takes to the latent.
pub const NOPE: usize = QUERY - ROPE;
/// Width of an output head.
pub const VALUE: usize = 256;
/// Positions a window layer reads.
pub const WINDOW: usize = 512;
/// Positions a pool holds.
pub const POOL: usize = 4;
/// Most pools a sparse layer reads besides the query's own.
pub const PICKS: usize = 511;
/// Heads of the indexer.
pub const INDEX_HEADS: usize = 16;
/// Width of an indexer head.
pub const INDEX_DIM: usize = 128;

/// Something went wrong loading or launching a Hy4 kernel.
#[derive(Debug)]
pub enum Hy4Error {
    /// The driver failed.
    Driver(DriverError),
    /// The kernels did not compile.
    Compile(String),
    /// Another card did not have its part of the picks.
    Exchange(String),
    /// A shape the kernels cannot service.
    Shape(&'static str),
    /// A buffer is shorter than the pass requires.
    TooShort {
        what: &'static str,
        needed: usize,
        got: usize,
    },
}

impl std::fmt::Display for Hy4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Compile(e) => write!(f, "hy4 kernels did not compile: {e}"),
            Self::Exchange(e) => write!(f, "sharing the picks: {e}"),
            Self::Shape(what) => write!(f, "unsupported shape: {what}"),
            Self::TooShort { what, needed, got } => {
                write!(f, "{what} must hold {needed} elements, holds {got}")
            }
        }
    }
}

impl std::error::Error for Hy4Error {}

impl From<DriverError> for Hy4Error {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

fn need(what: &'static str, got: usize, needed: usize) -> Result<(), Hy4Error> {
    if got >= needed {
        Ok(())
    } else {
        Err(Hy4Error::TooShort { what, needed, got })
    }
}
