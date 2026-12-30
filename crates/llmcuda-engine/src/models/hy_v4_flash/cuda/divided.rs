//! A wide pass over two cards that each have the streams of a part of it
//! ([`Divided`]).
//!
//! What lies between two blocks here is the turn: the output's norm, its
//! write to the four streams, the gate's products with them, the read and
//! its norm. A card turns its own rows.
//!
//! The rows' values are those of a pass that is not divided, to the last
//! bit: a turn's row knows nothing of the others, and the products are cut
//! into the same runs.

use std::ops::Range;

use cudarc::driver::CudaSlice;
use llmcuda_cuda::comm::{Comm, Rank};
use llmcuda_cuda::kernels::hy4_dfly::BLOCK;
use llmcuda_cuda::kernels::hy4_trunk::{Activations, Gate, Output, Read, Run, Write};

use super::kernels::{Kernels, Products};
use super::scratch::{Acts, MAX_OUTPUTS};
use super::steps::{Card, Owed};
use super::weights::HeadWeights;
use super::{Res, err};
pub(super) use crate::device::cuda::divided::Divided;
use crate::device::cuda::library::Halves;

/// Rows at a pass's end whose hidden states every card needs: those with
/// logits, and those a drafter reads.
const TAIL: usize = if MAX_OUTPUTS > BLOCK {
    MAX_OUTPUTS
} else {
    BLOCK
};

/// The first half of a pass's `rows` of `hidden` to the first of two cards,
/// and the others to the second, if they can be and each has a [`TAIL`].
pub(super) fn in_halves(comm: &Comm, rows: usize, hidden: usize) -> Option<Divided> {
    let divided = Divided::new(comm, rows, rows / 2, hidden);
    divided.filter(|d| d.own().len().min(d.other().len()) >= TAIL)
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
        let stream = &rank.stream;
        let (library, parts) = products.by_runs().ok_or_else(|| err("no runs"))?;
        let half = |some: Range<usize>, to: &mut CudaSlice<u16>| {
            let done = self.trunk.dense_half(stream, run.w, some, to);
            done.map_err(|e| e.to_string())
        };
        let shape = (run.w.rows, run.w.k);
        divided
            .project(
                stream,
                &rank.comm,
                library,
                Halves::Made(half),
                &x.half,
                parts,
                run.to,
                shape,
            )
            .map_err(err)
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
            return self.turn_some(divided.own(), owed, None);
        }
        let room = comm.run_room() / hidden;
        for rows in Divided::pieces(&divided.own(), room) {
            self.turn_some(rows.clone(), owed, next)?;
            comm.send_run(&self.s.x.half, rows.start * hidden, rows.len() * hidden)?;
        }
        for rows in Divided::pieces(&divided.other(), room) {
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
            divided.own(),
            self.eps,
            &mut s.turn,
        );
        turned.map_err(err)?;
        // The last rows of each, of which the second card's are asked for.
        let (comm, len) = (&self.rank.comm, TAIL * self.hidden);
        let last = |of: &Range<usize>| (of.end - TAIL) * self.hidden;
        comm.send_rows(&s.x.full, last(&divided.own()), len)?;
        comm.take_rows(&mut s.x.full, last(&divided.other()), len)?;
        Ok(())
    }
}
