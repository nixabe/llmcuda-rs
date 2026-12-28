//! What two cards with half of every layer each have between them.

use std::rc::Rc;
use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Collective;
use llmcuda_cuda::comm::{Pair, Swaps};
use llmcuda_cuda::kernels::nemo::{Between, GEMV_MAX_ROWS};
use llmcuda_cuda::{Comm, CommConfig, CommPath};

use super::{Res, err};
use crate::device::cuda::library;

/// Both ends of it.
pub(in crate::models::nemochonk) struct Joints {
    /// For wide passes, whose sums and rows go in launches of their own.
    pair: Pair,
    /// For narrow ones, whose parts are left and taken by the kernels that
    /// read the sums.
    swaps: Rc<Swaps>,
}

/// One end, which a card's passes have.
pub(super) struct Joint {
    pub(super) comm: Comm,
    swaps: Rc<Swaps>,
}

impl Joints {
    /// For passes of up to `width` rows of `hidden`.
    pub(super) fn new(ends: [&Arc<CudaStream>; 2], width: usize, hidden: usize) -> Res<Self> {
        let words = GEMV_MAX_ROWS * hidden;
        Ok(Self {
            pair: Pair::new(ends, &Self::config(width, hidden)).map_err(err)?,
            swaps: Rc::new(Swaps::new(ends, words, CommPath::Auto).map_err(err)?),
        })
    }

    fn config(width: usize, hidden: usize) -> CommConfig {
        CommConfig::tensor().with_runs(library::most_run_rows(width) * hidden)
    }

    /// Device bytes of it on either card.
    pub(in crate::models::nemochonk) fn bytes_for(width: usize, hidden: usize) -> u64 {
        let swaps = Swaps::bytes_for(GEMV_MAX_ROWS * hidden) as u64;
        Self::config(width, hidden).mailbox_bytes(0, 2) + swaps
    }

    pub(super) fn end(&self, card: usize) -> Joint {
        Joint {
            comm: self.pair.end(card).clone(),
            swaps: Rc::clone(&self.swaps),
        }
    }

    /// Whether every part has come so far.
    pub(super) fn check(&self) -> Res<()> {
        for card in 0..2 {
            self.pair.end(card).check().map_err(err)?;
        }
        self.swaps.check().map_err(err)
    }

    /// Have what waits give up, now and until [`Self::reset`].
    pub(super) fn halt(&self) {
        self.pair.halt();
        self.swaps.halt();
    }

    /// Start over once both cards are idle.
    pub(super) fn reset(&self) -> Res<()> {
        self.halt();
        self.pair.reset().map_err(err)?;
        self.swaps.reset().map_err(err)
    }
}

impl Joint {
    /// The next sum of a narrow pass, of `words` words: this card's part to
    /// leave, and the other's to add. Both cards ask in the same order.
    pub(super) fn between(&self, words: usize) -> Between {
        let (take, part) = self.swaps.next(self.comm.rank(), words);
        Between {
            take,
            part,
            ..Between::NONE
        }
    }
}
