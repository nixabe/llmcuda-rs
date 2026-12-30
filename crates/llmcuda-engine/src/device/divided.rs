//! A wide pass's rows, divided between two cards that each have a part of
//! every sum.
//!
//! What lies between two blocks of a layer is of one row at a time: no heads
//! or inner widths to divide, so cards that divide those both do all of it.
//! With the rows divided as well each does its own, and what the two
//! exchange is as much as before. Of a block's output, which they have in
//! parts, each sends the other's rows and adds up its own; of the next
//! block's input, which every product wants whole, each sends the rows it
//! made.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Collective;
use llmcuda_cuda::comm::{Comm, CommError, RUNS_AHEAD};
use smallvec::SmallVec;

use super::library::{Halves, LibraryGemm, runs_of};

pub(crate) type Rows = SmallVec<[Range<usize>; 4]>;

/// Which of a pass's rows each of the two cards has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Divided {
    rows: usize,
    /// The first of the second card's.
    cut: usize,
    /// Whether this card is the first.
    first: bool,
}

impl Divided {
    /// The first `cut` of a pass's `rows` to the first card, and the others
    /// to the second. `None` for another number of cards, and where a card's
    /// are of more pieces than can be on their way, a row being `hidden`
    /// halves of a word.
    pub(crate) fn new(comm: &Comm, rows: usize, cut: usize, hidden: usize) -> Option<Self> {
        let divided = Self {
            rows,
            cut,
            first: comm.rank() == 0,
        };
        let most = 2 * (comm.run_room() / hidden);
        let fits = |of: Range<usize>| {
            let runs = divided.runs_with(&of).len();
            !of.is_empty() && of.len() <= most && runs <= RUNS_AHEAD as usize
        };
        (comm.size() == 2 && fits(0..cut) && fits(cut..rows)).then_some(divided)
    }

    /// This card's.
    pub(crate) fn own(&self) -> Range<usize> {
        self.of(self.first)
    }

    /// The other card's.
    pub(crate) fn other(&self) -> Range<usize> {
        self.of(!self.first)
    }

    fn of(&self, first: bool) -> Range<usize> {
        match first {
            true => 0..self.cut,
            false => self.cut..self.rows,
        }
    }

    /// The runs of a product that have rows `of` one card, in the order the
    /// other makes them: the one with rows of both comes last.
    fn runs_with(&self, of: &Range<usize>) -> Rows {
        let runs = runs_of(self.rows);
        let some = |run: &Range<usize>| run.start < of.end && of.start < run.end;
        match of.start {
            0 => runs.filter(some).collect(),
            _ => runs.rev().filter(some).collect(),
        }
    }

    /// The pieces that a card's rows `of` are made and sent in, where a run
    /// has room for `room`. The next block waits for the last of them to
    /// cross, so that is a short one.
    pub(crate) fn pieces(of: &Range<usize>, room: usize) -> [Range<usize>; 2] {
        let last = (of.len() / 3).max(of.len().saturating_sub(room));
        let cut = of.end - last;
        [of.start..cut, cut..of.end]
    }

    /// `x w^T` through the library, a block's last product: this card's part
    /// of all the rows, by way of `parts`, and of its own in `out` the sum
    /// with the other's. `w` and `(n, k)` are as
    /// [`LibraryGemm::project_runs`]'s, which has the matrix planned.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project(
        &self,
        stream: &Arc<CudaStream>,
        comm: &Comm,
        library: &mut LibraryGemm,
        w: Halves<'_, impl FnOnce(Range<usize>, &mut CudaSlice<u16>) -> Result<(), String>>,
        x: &CudaSlice<u16>,
        parts: &mut CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        (n, k): (usize, usize),
    ) -> Result<(), String> {
        let (own, other) = (self.own(), self.other());
        let (sent, taken) = (self.runs_with(&other), self.runs_with(&own));
        // The other card's first, so that they cross while this one makes
        // its own.
        let last = taken.iter().filter(|r| !sent.contains(r));
        let each: Rows = sent.iter().chain(last).cloned().collect();
        let text = |e: CommError| e.to_string();
        library.project_runs(stream, w, x, parts, each, (n, k), |parts, some| {
            let rows = both(&some, &other);
            match rows.is_empty() {
                true => Ok(()),
                false => comm.send_run(parts, rows.start * n, rows.len() * n),
            }
            .map_err(text)
        })?;
        // As many each way.
        for _ in sent.len()..taken.len() {
            comm.send_run(parts, 0, 0).map_err(text)?;
        }
        for i in 0..sent.len().max(taken.len()) {
            let rows = taken.get(i).map_or(0..0, |some| both(some, &own));
            let (at, len) = (rows.start * n, rows.len() * n);
            comm.take_run(parts, at, out, at, len).map_err(text)?;
        }
        Ok(())
    }
}

/// The rows two ranges have in common.
fn both(a: &Range<usize>, b: &Range<usize>) -> Range<usize> {
    let start = a.start.max(b.start);
    start..a.end.min(b.end).max(start)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever the cut, each row's parts cross once and in the order they
    /// are taken in, no run is made twice, and what a card sends of its rows
    /// is all of them in pieces the mailbox has room for.
    #[test]
    fn every_row_crosses_once() {
        for rows in [300, 1024, 1500, 1537, 2048] {
            for cut in [rows / 4, 3 * rows / 7, rows / 2, 3 * rows / 4] {
                let [first, second] = [true, false].map(|first| Divided { rows, cut, first });
                assert_eq!((first.own(), first.other()), (second.other(), second.own()));
                assert_eq!(
                    first.runs_with(&first.other()),
                    second.runs_with(&second.own()),
                    "{cut} of {rows}"
                );
                for card in [&first, &second] {
                    let (own, other) = (card.own(), card.other());
                    let runs = card.runs_with(&other);
                    let mut parts: Vec<_> = runs.iter().map(|run| both(run, &other)).collect();
                    parts.sort_unstable_by_key(|r| r.start);
                    let all: Vec<usize> = parts.into_iter().flatten().collect();
                    assert_eq!(all, other.collect::<Vec<_>>());
                    let pieces = Divided::pieces(&own, 768);
                    assert!(pieces.iter().all(|r| r.len() <= 768));
                    let all: Vec<usize> = pieces.into_iter().flatten().collect();
                    assert_eq!(all, own.collect::<Vec<_>>());
                }
            }
        }
    }
}
