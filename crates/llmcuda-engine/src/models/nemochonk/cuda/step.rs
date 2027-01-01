//! From one block of a layer to the next: its output into the residual
//! streams, and what is read of them.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_cuda::comm::{WireIn, WireOut};
use llmcuda_cuda::kernels::muse::Act22;
use llmcuda_cuda::kernels::nemo::{Between, Made, StreamRead, StreamWrite};

use super::layer::{Reads, Then};
use super::model::{NemoModel, Read};
use super::pass::NemoPass;
use super::scratch::Part;
use super::share::Aid;
use super::weights::{Input, is_narrow};
use super::{Res, err};
use crate::device::cuda::divided::Divided;

/// A block's output, on its way into the streams.
#[derive(Clone, Copy)]
pub(super) struct Wrote<'a> {
    pub(super) write: &'a StreamWrite,
    /// With what its routed experts add.
    pub(super) experts: bool,
    /// What is here is this card's part of it, for a narrow pass: the step
    /// adds the other's.
    pub(super) part: bool,
}

/// What of a step is another card's that works on the pass.
pub(super) struct Wired {
    between: Between,
    /// Whether what is read first is wanted here too.
    here: bool,
}

impl NemoPass {
    /// What layer `l` reads of the streams as they stand.
    pub(super) fn enter(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        l: usize,
        rows: usize,
        aid: Option<&mut Aid<'_>>,
    ) -> Res<()> {
        let layer = Then::Layer(&model.layers[l]);
        self.step(stream, model, None, layer, rows, aid)
    }

    /// Write a block's output to the streams, with the routed experts'
    /// where it says so, and read what comes next.
    pub(super) fn step(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        wrote: Option<Wrote<'_>>,
        then: Then<'_>,
        rows: usize,
        aid: Option<&mut Aid<'_>>,
    ) -> Res<()> {
        let Some(aid) = aid else {
            if let Some(divided) = self.divided(rows) {
                return self.step_divided(stream, model, divided, wrote, then);
            }
            return self.exchange(stream, model, wrote, then.reads(), rows, None);
        };
        let (there, here) = aid.reads(&then);
        let sent = there.then(|| aid.there(rows * model.hidden()));
        let between = Between {
            take: aid.output().unwrap_or(WireIn::NONE),
            leave: sent.map_or(WireOut::NONE, |sent| sent.leave),
            part: WireOut::NONE,
        };
        let wired = Some(Wired { between, here });
        self.exchange(stream, model, wrote, then.reads(), rows, wired)?;
        match sent {
            Some(sent) => aid.begin(&then, sent.take),
            None => Ok(()),
        }
    }

    /// How this card and another divide the streams of a pass of `rows`, if
    /// they do.
    pub(super) fn divided(&self, rows: usize) -> Option<Divided> {
        self.joint.as_ref().and_then(|joint| joint.divided(rows))
    }

    /// [`Self::step`] of a pass whose streams two cards divide: of this
    /// card's rows. What the next block reads of them goes to the other, and
    /// that one's come here, for the products of either are with every row:
    /// at once, or when the layer has done what it does with its own
    /// ([`Then::own_first`]).
    fn step_divided(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        divided: Divided,
        wrote: Option<Wrote<'_>>,
        then: Then<'_>,
    ) -> Res<()> {
        let n = model.hidden();
        let joint = self.joint.as_ref().ok_or_else(|| err("no other card"))?;
        let (comm, room) = (&joint.comm, joint.comm.run_room() / n);
        let (mut half, mut full) = (
            self.scratch.get(stream, &self.x.half),
            self.scratch.get(stream, &self.x.full),
        );
        // The head's input is read in fp32 alone.
        let halves = matches!(then, Then::Layer(_) | Then::Caches(_) | Then::Block(_));
        for some in Divided::pieces(&divided.own(), room) {
            self.step_some(stream, model, wrote, then.reads(), some.clone())?;
            if halves {
                comm.send_run(&half, some.start * n, some.len() * n)?;
            }
        }
        if halves && !then.own_first() {
            joint.take_others(&divided, &mut half, n)?;
        }
        if !then.reads_all_fp32() {
            return Ok(());
        }
        // Twice as long, so in twice as many pieces: as many of either card's.
        let each = |of: Range<usize>| {
            let len = of.len().div_ceil(4);
            let at = move |i| of.end.min(of.start + i * len);
            (0..4).map(move |i| at(i)..at(i + 1))
        };
        for some in each(divided.own()) {
            comm.send_rows(&full, some.start * n, some.len() * n)?;
        }
        for some in each(divided.other()) {
            comm.take_rows(&mut full, some.start * n, some.len() * n)?;
        }
        Ok(())
    }

    /// The step of rows `some` of a wide pass.
    fn step_some(
        &self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        wrote: Option<Wrote<'_>>,
        [first, second]: Reads<'_>,
        some: Range<usize>,
    ) -> Res<()> {
        let n = model.hidden();
        let rows = |part: &Part<f32>, each: usize| {
            let part = part.past(some.start * each);
            self.scratch.get(stream, &part)
        };
        let (mut h, out, out2) = (
            rows(&self.parts.h, 3 * n),
            rows(&self.parts.out, n),
            rows(&self.parts.out2, n),
        );
        let floats = |x: &Input| {
            let half = x.half.past(some.start * n);
            (self.scratch.get(stream, &half), rows(&x.full, n))
        };
        let (mut x, mut routed) = (floats(&self.x), floats(&self.routed));
        let reads = [
            first.map(|r| read_wide(r, &mut x.0, &mut x.1)),
            second.map(|r| read_wide(r, &mut routed.0, &mut routed.1)),
        ];
        let write = wrote.map(|w| (w.write, &*out, w.experts.then_some(&*out2)));
        let (eps, k) = (model.nemo.rms_eps(), &model.nemo_kernels);
        k.step(stream, &mut h, write, reads, some.len(), n, eps)
            .map_err(err)
    }

    /// [`Self::step`], with what is read next.
    pub(super) fn exchange(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        wrote: Option<Wrote<'_>>,
        [first, second]: Reads<'_>,
        rows: usize,
        wired: Option<Wired>,
    ) -> Res<()> {
        let n = model.hidden();
        let narrow = is_narrow(rows);
        let get = |part| self.scratch.get(stream, part);
        let (mut h, out, out2) = (
            get(&self.parts.h),
            get(&self.parts.out),
            get(&self.parts.out2),
        );
        let part = self
            .joint
            .as_ref()
            .filter(|_| wrote.is_some_and(|w| w.part));
        let wired = match part {
            Some(joint) => Some(Wired {
                between: joint.between(rows * n),
                here: true,
            }),
            None => wired,
        };
        // Some of it is here if the other only adds to it.
        let taken = |w: &Wired| w.between.take != WireIn::NONE;
        let here = part.is_some() || !wired.as_ref().is_some_and(taken);
        let write = wrote.map(|w| (w.write, here.then_some(&*out), w.experts.then_some(&*out2)));
        let floats = |x: &Input| {
            let half = self.scratch.get(stream, &x.half);
            (half, self.scratch.get(stream, &x.full))
        };
        let (mut to, mut routed) = (floats(&self.x), floats(&self.routed));
        let (planes, routed_planes) = (&mut self.x.planes, &mut self.routed.planes);
        let mut reads = [
            first.map(|r| read_into(r, &mut to.0, &mut to.1, planes, narrow)),
            second.map(|r| read_into(r, &mut routed.0, &mut routed.1, routed_planes, narrow)),
        ];
        let (eps, k) = (model.nemo.rms_eps(), &model.nemo_kernels);
        if let Some(product) = self.later.take() {
            let wrote = wrote.ok_or_else(|| err("a product that no step takes"))?;
            let between = wired.map_or(Between::NONE, |wired| wired.between);
            let experts = || self.made.take().unwrap_or(Made::before(stream, &out2));
            let made = wrote.experts.then(experts);
            let write = wrote.write;
            // SAFETY: the product's matrix is the model's and its rows the
            // pass's, which nothing wrote since; the messages as below.
            let done = unsafe {
                k.last(
                    stream, product, &mut h, write, made, reads, rows, n, eps, between,
                )
            };
            return done.map_err(err);
        }
        let Some(wired) = wired else {
            let write = write.map(|(w, u, u2)| (w, u.expect("no other card has it"), u2));
            return k
                .step(stream, &mut h, write, reads, rows, n, eps)
                .map_err(err);
        };
        if let Some(read) = reads[0].as_mut().filter(|_| !wired.here) {
            (read.out32, read.planes) = (None, None);
        }
        // SAFETY: what is taken is a block's output, or the other's part of
        // it, which it leaves for this card; what is left are messages of a
        // pass's rows.
        unsafe { k.step_between(stream, &mut h, write, reads, rows, n, eps, wired.between) }
            .map_err(err)
    }
}

/// What a wide pass reads: in fp32 too only where it is asked for.
fn read_wide<'a>(
    (read, fp32): (&'a Read, bool),
    half: &'a mut CudaSlice<u16>,
    full: &'a mut CudaSlice<f32>,
) -> StreamRead<'a> {
    StreamRead {
        weight: read.weight,
        norm: &read.norm,
        out16: Some(half),
        out32: fp32.then_some(full),
        planes: None,
    }
}

fn read_into<'a>(
    (read, fp32): (&'a Read, bool),
    half: &'a mut CudaSlice<u16>,
    full: &'a mut CudaSlice<f32>,
    planes: &'a mut Act22,
    narrow: bool,
) -> StreamRead<'a> {
    StreamRead {
        weight: read.weight,
        norm: &read.norm,
        out16: (!narrow).then_some(half),
        out32: (narrow || fp32).then_some(full),
        planes: narrow.then_some(planes),
    }
}
