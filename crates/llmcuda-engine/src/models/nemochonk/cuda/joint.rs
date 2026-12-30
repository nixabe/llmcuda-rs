//! What two cards with half of every layer each have between them.

use std::rc::Rc;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Collective;
use llmcuda_cuda::comm::{Pair, Swaps};
use llmcuda_cuda::kernels::nemo::{Between, GEMV_MAX_ROWS, HalfWalk, NemoKernels};
use llmcuda_cuda::{Comm, CommConfig, CommPath};

use super::{Res, err};
use crate::device::cuda::divided::Divided;
use crate::device::cuda::library;

/// Both ends of it.
pub(in crate::models::nemochonk) struct Joints {
    /// For wide passes, whose sums and rows go in launches of their own.
    pair: Pair,
    /// For narrow ones, whose parts are left and taken by the kernels that
    /// read the sums.
    swaps: Rc<Swaps>,
    /// For what each finds in its half of the positions an attention picks
    /// from.
    picks: Rc<Swaps>,
    sizes: Sizes,
}

/// What the messages are for.
#[derive(Clone, Copy)]
struct Sizes {
    /// Rows of the widest pass.
    width: usize,
    hidden: usize,
    /// What the routed experts read of a row.
    latent: usize,
}

/// One end, which a card's passes have.
pub(super) struct Joint {
    pub(super) comm: Comm,
    swaps: Rc<Swaps>,
    picks: Rc<Swaps>,
    sizes: Sizes,
    /// Whether the rows of a long pass are divided ([`Self::divided`]).
    pub(super) divides: bool,
}

impl Joints {
    /// For passes of up to `width` rows of `hidden`, whose routed experts
    /// read `latent` of each.
    pub(super) fn new(
        ends: [&Arc<CudaStream>; 2],
        width: usize,
        (hidden, latent): (usize, usize),
    ) -> Res<Self> {
        let words = GEMV_MAX_ROWS * hidden;
        Ok(Self {
            pair: Pair::new(ends, &Self::config(width, hidden)).map_err(err)?,
            swaps: Rc::new(Swaps::new(ends, words, CommPath::Auto).map_err(err)?),
            picks: Rc::new(
                Swaps::new(ends, NemoKernels::picks_words(), CommPath::Auto).map_err(err)?,
            ),
            sizes: Sizes {
                width,
                hidden,
                latent,
            },
        })
    }

    fn config(width: usize, hidden: usize) -> CommConfig {
        CommConfig::tensor().with_runs(library::most_run_rows(width) * hidden)
    }

    /// Device bytes of it on either card.
    pub(in crate::models::nemochonk) fn bytes_for(width: usize, hidden: usize) -> u64 {
        let swaps = [GEMV_MAX_ROWS * hidden, NemoKernels::picks_words()];
        let swaps: usize = swaps.into_iter().map(Swaps::bytes_for).sum();
        Self::config(width, hidden).mailbox_bytes(0, 2) + swaps as u64
    }

    pub(super) fn end(&self, card: usize) -> Joint {
        Joint {
            comm: self.pair.end(card).clone(),
            swaps: Rc::clone(&self.swaps),
            picks: Rc::clone(&self.picks),
            sizes: self.sizes,
            divides: true,
        }
    }

    /// Whether every part has come so far.
    pub(super) fn check(&self) -> Res<()> {
        for card in 0..2 {
            self.pair.end(card).check().map_err(err)?;
        }
        self.swaps.check().map_err(err)?;
        self.picks.check().map_err(err)
    }

    /// Have what waits give up, now and until [`Self::reset`].
    pub(super) fn halt(&self) {
        self.pair.halt();
        self.swaps.halt();
        self.picks.halt();
    }

    /// Start over once both cards are idle.
    pub(super) fn reset(&self) -> Res<()> {
        self.halt();
        self.pair.reset().map_err(err)?;
        self.swaps.reset().map_err(err)?;
        self.picks.reset().map_err(err)
    }
}

impl Joint {
    /// Which of a pass's `rows` are this card's, of one long enough for the
    /// two to divide them: whose streams it has, and which it routes and
    /// attends with.
    pub(super) fn divided(&self, rows: usize) -> Option<Divided> {
        /// Fewer are done before what they save is.
        const FEW: usize = 256;
        let Sizes {
            width,
            hidden,
            latent,
        } = self.sizes;
        // The picks go in whole sixteens of bytes, which may be a row more
        // than there are.
        if !self.divides || rows <= FEW || rows.next_multiple_of(2) > width {
            return None;
        }
        let cut = rows.div_ceil(2).next_multiple_of(8);
        let latents = cut * latent * size_of::<f32>() <= self.comm.run_room() * size_of::<u16>();
        let divided = Divided::new(&self.comm, rows, cut, hidden);
        divided.filter(|_| latents)
    }

    /// Take the other card's rows of `x`, `n` to a row, sent in
    /// [`Divided::pieces`].
    pub(super) fn take_others(
        &self,
        divided: &Divided,
        x: &mut CudaSlice<u16>,
        n: usize,
    ) -> Res<()> {
        for some in Divided::pieces(&divided.other(), self.comm.run_room() / n) {
            (self.comm).take_rows(x, some.start * n, some.len() * n)?;
        }
        Ok(())
    }

    /// This card's half of the next picks that the two make together. Both
    /// ask in the same order.
    pub(super) fn half_walk(&self) -> HalfWalk {
        let rank = self.comm.rank();
        let (take, leave) = self.picks.next(rank, NemoKernels::picks_words());
        HalfWalk {
            second: rank == 1,
            take,
            leave,
        }
    }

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
