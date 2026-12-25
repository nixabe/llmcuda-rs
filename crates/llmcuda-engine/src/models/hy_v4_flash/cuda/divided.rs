//! A wide pass over two cards that each have the streams of a part of it.
//!
//! What lies between two blocks, the turn, is of one row at a time: the
//! output's norm, its write to the four streams, the gate's products with
//! them, the read and its norm. With a pass's streams on both cards both do
//! all of it. Here a card has the streams of its own rows and turns those,
//! and what the cards exchange is as much as before: of a block's output,
//! which they have in parts, each sends the other's rows and adds up its own;
//! of the next block's input, which every product wants whole, each sends the
//! rows it made.
//!
//! The rows' values are those of a pass that is not divided, to the last
//! bit: a turn's row knows nothing of the others, and the products are cut
//! into the same runs.

use std::ops::Range;

use cudarc::driver::CudaSlice;
use llmcuda_backend::Collective;
use llmcuda_cuda::comm::{Comm, CommError, RUNS_AHEAD, Rank};
use llmcuda_cuda::kernels::hy4_dfly::BLOCK;
use llmcuda_cuda::kernels::hy4_trunk::{Activations, Gate, Output, Read, Run, Write};
use smallvec::SmallVec;

use super::kernels::{Kernels, Products};
use super::scratch::{Acts, MAX_OUTPUTS};
use super::steps::{Card, Owed};
use super::weights::HeadWeights;
use super::{Res, err};
use crate::device::cuda::library;

/// Rows at a pass's end whose hidden states every card needs: those with
/// logits, and those a drafter reads.
const TAIL: usize = if MAX_OUTPUTS > BLOCK {
    MAX_OUTPUTS
} else {
    BLOCK
};

type Rows = SmallVec<[Range<usize>; 4]>;

/// Which of a pass's rows each of the two cards has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Divided {
    /// This card's.
    own: Range<usize>,
    other: Range<usize>,
}

impl Divided {
    /// The first half of a pass's `rows` to the first card, and the others to
    /// the second. `None` for another number of cards, and where a half is of
    /// more pieces than can be on their way.
    pub fn new(comm: &Comm, rows: usize) -> Option<Self> {
        let (first, second) = (0..rows / 2, rows / 2..rows);
        let divided = match (comm.size(), comm.rank()) {
            (2, 0) => Self {
                own: first,
                other: second,
            },
            (2, 1) => Self {
                own: second,
                other: first,
            },
            _ => return None,
        };
        let fits = |of: &Range<usize>| {
            of.len() >= TAIL && divided.runs_with(of).len() <= RUNS_AHEAD as usize
        };
        (fits(&divided.own) && fits(&divided.other)).then_some(divided)
    }

    fn rows(&self) -> usize {
        self.own.end.max(self.other.end)
    }

    /// The runs of a product that have rows `of` one card, in the order the
    /// other makes them: the one with rows of both comes last.
    fn runs_with(&self, of: &Range<usize>) -> Rows {
        let runs = library::runs_of(self.rows());
        let some = |run: &Range<usize>| run.start < of.end && of.start < run.end;
        match of.start {
            0 => runs.filter(some).collect(),
            _ => runs.rev().filter(some).collect(),
        }
    }

    /// What a card's rows are turned and sent in. The next block waits for
    /// the last of them to cross, so that is a short one.
    fn turned(of: &Range<usize>, room: usize) -> [Range<usize>; 2] {
        let last = (of.len() / 3).max(of.len().saturating_sub(room));
        let cut = of.end - last;
        [of.start..cut, cut..of.end]
    }
}

/// The rows two ranges have in common.
fn both(a: &Range<usize>, b: &Range<usize>) -> Range<usize> {
    let start = a.start.max(b.start);
    start..a.end.min(b.end).max(start)
}

impl Kernels {
    /// A block's last product, whose rows are its output: this card's part of
    /// all of them, and of its own the sum.
    pub(super) fn multiply_divided(
        &self,
        rank: &Rank,
        x: &Acts,
        run: Run<'_>,
        products: &mut Products,
        divided: &Divided,
    ) -> Res<()> {
        let (stream, comm, n) = (&rank.stream, &rank.comm, run.w.rows);
        let (library, parts) = products.by_runs().ok_or_else(|| err("no runs"))?;
        let Divided { own, other } = divided;
        let sent = divided.runs_with(other);
        let taken = divided.runs_with(own);
        // The other card's first, so that they cross while this one makes
        // its own.
        let last = taken.iter().filter(|r| !sent.contains(r));
        let each: Rows = sent.iter().chain(last).cloned().collect();
        let text = |e: CommError| e.to_string();
        library
            .project_runs(
                stream,
                |some, to| {
                    let done = self.trunk.dense_half(stream, run.w, some, to);
                    done.map_err(|e| e.to_string())
                },
                &x.half,
                parts,
                each,
                (n, run.w.k),
                |parts, some| {
                    let rows = both(&some, other);
                    match rows.is_empty() {
                        true => Ok(()),
                        false => comm.send_run(parts, rows.start * n, rows.len() * n),
                    }
                    .map_err(text)
                },
            )
            .map_err(err)?;
        // As many each way.
        for _ in sent.len()..taken.len() {
            comm.send_run(parts, 0, 0)?;
        }
        for i in 0..sent.len().max(taken.len()) {
            let rows = taken.get(i).map_or(0..0, |some| both(some, own));
            let (at, len) = (rows.start * n, rows.len() * n);
            comm.take_run(parts, at, run.to, at, len)?;
        }
        Ok(())
    }
}

impl Card<'_> {
    /// [`Card::turn`] for this card's rows, and the next block's input for
    /// all.
    pub(super) fn turn_divided(
        &mut self,
        divided: &Divided,
        owed: Owed<'_>,
        next: Option<(&Gate, &CudaSlice<f32>)>,
    ) -> Res<()> {
        let (comm, hidden) = (&self.rank.comm, self.hidden);
        if next.is_none() {
            return self.turn_some(divided.own.clone(), owed, None);
        }
        let room = comm.run_room() / hidden;
        for rows in Divided::turned(&divided.own, room) {
            self.turn_some(rows.clone(), owed, next)?;
            comm.send_run(&self.s.x.half, rows.start * hidden, rows.len() * hidden)?;
        }
        for rows in Divided::turned(&divided.other, room) {
            let half = &mut self.s.x.half;
            comm.take_rows(half, rows.start * hidden, rows.len() * hidden)?;
        }
        self.s.gates.swap(0, 1);
        Ok(())
    }

    fn turn_some(
        &mut self,
        rows: Range<usize>,
        owed: Owed<'_>,
        next: Option<(&Gate, &CudaSlice<f32>)>,
    ) -> Res<()> {
        let s = &mut *self.s;
        let [current, following] = &mut s.gates;
        let turned = self.kernels.trunk.turn_rows(
            &self.rank.stream,
            &mut s.streams,
            owed.map(|norm| Write {
                output: Output::Whole(&s.out),
                norm,
                weights: current,
            }),
            next.map(|(gate, norm)| Read {
                gate,
                norm,
                input: s.x.to(self.rows),
                weights: Some(following),
                gate_eps: self.hy.stream_eps(),
                magnitude: self.hy.stream_magnitude(),
            }),
            self.hidden,
            rows,
            self.eps,
            &mut s.turn,
        );
        turned.map_err(err)
    }

    /// [`Card::head_turn`] for this card's rows, and the hidden states of the
    /// pass's last [`TAIL`] for both.
    pub(super) fn head_turn_divided(
        &mut self,
        divided: &Divided,
        owed: Owed<'_>,
        head: &HeadWeights,
    ) -> Res<()> {
        let s = &mut *self.s;
        let turned = self.kernels.trunk.turn_rows(
            &self.rank.stream,
            &mut s.streams,
            owed.map(|norm| Write {
                output: Output::Whole(&s.out),
                norm,
                weights: &s.gates[0],
            }),
            Some(Read {
                gate: &head.gate,
                norm: &head.norm,
                input: Activations {
                    full: Some(&mut s.x.full),
                    half: None,
                },
                weights: None,
                gate_eps: self.hy.stream_eps(),
                magnitude: self.hy.stream_magnitude(),
            }),
            self.hidden,
            divided.own.clone(),
            self.eps,
            &mut s.turn,
        );
        turned.map_err(err)?;
        // The last rows of each, of which the second card's are asked for.
        let (comm, len) = (&self.rank.comm, TAIL * self.hidden);
        let last = |of: &Range<usize>| (of.end - TAIL) * self.hidden;
        comm.send_rows(&s.x.full, last(&divided.own), len)?;
        comm.take_rows(&mut s.x.full, last(&divided.other), len)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cards(rows: usize, low: usize) -> [Divided; 2] {
        let (first, second) = (0..low, low..rows);
        [
            Divided {
                own: first.clone(),
                other: second.clone(),
            },
            Divided {
                own: second,
                other: first,
            },
        ]
    }

    /// Whatever the cut, each row's parts cross once and in the order they
    /// are taken in, no run is made twice, and what a turn sends is all of
    /// a card's rows in pieces the mailbox has room for.
    #[test]
    fn every_row_crosses_once() {
        for rows in [1024, 1500, 1537, 2048] {
            for low in [rows / 4, 700, rows / 2, 3 * rows / 4] {
                let [first, second] = cards(rows, low);
                assert_eq!(
                    first.runs_with(&first.other),
                    second.runs_with(&second.own),
                    "{low} of {rows}"
                );
                for card in [&first, &second] {
                    let mut parts: Vec<_> = card
                        .runs_with(&card.other)
                        .iter()
                        .map(|run| both(run, &card.other))
                        .collect();
                    parts.sort_unstable_by_key(|r| r.start);
                    let all: Vec<usize> = parts.into_iter().flatten().collect();
                    assert_eq!(all, card.other.clone().collect::<Vec<_>>());
                    let turned = Divided::turned(&card.own, 768);
                    assert!(turned.iter().all(|r| r.len() <= 768));
                    let all: Vec<usize> = turned.into_iter().flatten().collect();
                    assert_eq!(all, card.own.clone().collect::<Vec<_>>());
                }
            }
        }
    }
}
