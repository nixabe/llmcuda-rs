//! The sums that two cards with half of every layer each make of their parts,
//! and which of a wide pass's rows are whose.

use core::ops::Range;

use llmcuda_backend::{Backend, Collective};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::comm::RUNS_AHEAD;
use llmcuda_cuda::kernels::nemo::LastProduct;
use smallvec::SmallVec;

use super::joint::Joint;
use super::scratch::Part;
use super::weights::{Blocks, Input, Matrix, Products, by_library, is_narrow, to_half};
use super::{Res, err};
use crate::device::cuda::divided::Divided;
use crate::device::cuda::library;

/// The rows of `rows` that one of two cards attends with, the `second` or the
/// first, which has one more of an odd number.
pub(super) fn half_of(rows: usize, second: bool) -> Range<usize> {
    let middle = rows.div_ceil(2);
    if second { middle..rows } else { 0..middle }
}

impl<'a> Products<'a> {
    /// With another card, if there is one: the two each have half of every
    /// layer.
    pub(super) fn join(&mut self, joint: Option<&'a Joint>) {
        self.joint = joint;
        self.divided = joint.and_then(|joint| joint.divided(self.rows));
    }
}

impl Products<'_> {
    /// [`Self::run`] for the last product of a block, with [`Self::sum`]. A
    /// long pass is summed on the way, a run of rows at a time: one goes to
    /// the other card while the next is computed. Of a pass whose rows the
    /// cards divide a card has the sums of its own.
    pub(super) fn run_to_sum(&mut self, w: &Matrix, x: &Input, out: &Part<f32>) -> Res<()> {
        if !self.is_later(w, x)? && !self.sum_by_runs(w, x, out)? {
            self.run(w, x, out)?;
            self.sum(out, w.rows)?;
        }
        Ok(())
    }

    /// Whether the last product of a block is one that the step which takes it
    /// is to launch: it is left for that then ([`Self::later`]).
    pub(super) fn is_later(&self, w: &Matrix, x: &Input) -> Res<bool> {
        let Some(later) = self.later.filter(|_| is_narrow(self.rows)) else {
            return Ok(false);
        };
        let Some(Blocks::Nemo(q)) = w.format.blocks(self.model) else {
            return Ok(false);
        };
        later.set(LastProduct::new(
            self.stream,
            q,
            &x.planes,
            self.rows,
            w.rows,
            w.k,
        )?);
        Ok(later.get().is_some())
    }

    /// Whether the pass and the matrix are for it, and it is done.
    ///
    /// No more runs than may be sent ahead: this card takes the first when
    /// the last is sent, and is given nothing more before the other has sent
    /// its own.
    fn sum_by_runs(&mut self, w: &Matrix, x: &Input, out: &Part<f32>) -> Res<bool> {
        let rows = self.rows;
        let runs: SmallVec<[Range<usize>; 8]> = library::runs_of(rows).collect();
        let few = rows >= library::RUNS_FROM && runs.len() <= RUNS_AHEAD as usize;
        // Or one run, of which the cards still send each other their rows.
        let one = library::MIN_ROWS..=library::most_run_rows(library::RUNS_FROM);
        let few = few || self.divided.is_some() && one.contains(&rows);
        let Some(joint) = self.joint.filter(|_| few) else {
            return Ok(false);
        };
        let shape = by_library((w.rows, w.k)).filter(|&(.., parts)| parts == 1);
        let (model, stream, n) = (self.model, self.stream, w.rows);
        let (Some(library), Some(blocks), Some(_)) =
            (&mut *self.library, w.format.blocks(model), shape)
        else {
            return Ok(false);
        };
        let get = |part| self.scratch.get(stream, part);
        let (half, mut parts) = (get(&x.half), get(&self.parts.summed));
        let mut out = self.scratch.get(stream, out);
        let comm = &joint.comm;
        let halves = w.halves(|some, to| to_half(stream, model, blocks, some, to, (n, w.k)));
        if let Some(divided) = &self.divided {
            let shape = (n, w.k);
            divided
                .project(
                    stream, comm, library, halves, &half, &mut parts, &mut out, shape,
                )
                .map_err(err)?;
            return Ok(true);
        }
        library
            .project_runs(
                stream,
                halves,
                &half,
                &mut parts,
                runs.iter().cloned(),
                (n, w.k),
                |parts, some| {
                    let done = comm.send_run(parts, some.start * n, some.len() * n);
                    done.map_err(|e| e.to_string())
                },
            )
            .map_err(err)?;
        for some in runs {
            let at = some.start * n;
            comm.take_run(&parts, at, &mut out, at, some.len() * n)
                .map_err(err)?;
        }
        Ok(true)
    }

    /// Add to a wide pass's rows `out` `[rows][n]` what the other card has
    /// made of its half of the layer, if there is one: both have the sum
    /// then, to the bit. A narrow pass's are added up by what reads them, and
    /// of one whose rows they divide each has its own rows' sums.
    pub(super) fn sum(&self, out: &Part<f32>, n: usize) -> Res<()> {
        if let (Some(joint), Some(divided)) = (self.joint, &self.divided) {
            return self.sum_own(joint, divided, out, n);
        }
        match self.joint.filter(|_| !is_narrow(self.rows)) {
            // The products come of binary16 activations and weights.
            Some(joint) => {
                let (mut out, len) = (self.get(out), self.rows * n);
                joint.comm.all_reduce_sum_half(&mut out, 0, len)
            }
            None => Ok(()),
        }
        .map_err(err)
    }

    /// [`Self::sum`] of this card's own rows: the parts of the other's go
    /// there, in binary16 as those of any sum.
    fn sum_own(&self, joint: &Joint, divided: &Divided, out: &Part<f32>, n: usize) -> Res<()> {
        let (stream, comm) = (self.stream, &joint.comm);
        let (mut out, parts) = (self.get(out), self.get(&self.parts.summed));
        let count = self.rows * n;
        if parts.len() < count {
            return Err(err("room for the parts of a sum"));
        }
        let to = Cuda::address(&*parts, stream).raw();
        // SAFETY: `parts` has room for every row, checked above, and what was
        // sent from it last has been taken: a card does before it goes on.
        unsafe { (self.model.nemo_kernels).put16(stream, &out, to, count) }?;
        let room = comm.run_room() / n;
        for some in Divided::pieces(&divided.other(), room) {
            comm.send_run(&parts, some.start * n, some.len() * n)
                .map_err(err)?;
        }
        for some in Divided::pieces(&divided.own(), room) {
            let (at, len) = (some.start * n, some.len() * n);
            comm.take_run(&parts, at, &mut out, at, len).map_err(err)?;
        }
        Ok(())
    }

    /// The rows of a wide pass that are this card's to attend with, where
    /// another has the caches too: half of them, the second card's the
    /// second. Of a few rows both do all.
    pub(super) fn own_rows(&self) -> Range<usize> {
        const FEW: usize = 64;
        if let Some(divided) = &self.divided {
            return divided.own();
        }
        match self.joint {
            Some(joint) if self.rows > FEW => half_of(self.rows, joint.comm.rank() == 1),
            _ => 0..self.rows,
        }
    }
}
