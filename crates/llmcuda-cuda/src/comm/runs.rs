//! A sum whose parts the cards' copy engines carry, a run of it at a time,
//! while the card computes the next.
//!
//! An exchange of `comm.cu`'s is a kernel, and a card that computes on all
//! its processors has no room for one: beside a tensor-core product it waits
//! for the product, or the product for it. Here a run of a card's part is
//! copied to the others by an engine of its own, on a second stream, with a
//! label behind it; and one kernel adds the parts up once the label is there
//! ([`Comm::send_run`], [`Comm::take_run`]).
//!
//! Two cards may also send each other different runs: each the other's rows
//! of a sum, whose own it does not need, or rows that it alone has made
//! ([`Comm::take_rows`]). They send as many as each other, if need be of no
//! elements.
//!
//! ## Why eight slots are enough
//!
//! Slot `j % 8` of a mailbox is written again for run `j`, when whoever
//! reads it must have taken run `j - 8`. A run is sent only once its sender
//! has taken the one four before ([`AHEAD`]), and to take a run is to have
//! seen it sent. So the sender of `j` has taken `j - 4`, which its reader
//! sent, having taken `j - 8`.

use std::cell::Cell;
use std::sync::Arc;

use cudarc::driver::{CudaEvent, CudaFunction, CudaSlice, CudaStream, PushKernelArg, sys};
use llmcuda_backend::{Backend, Collective, DeviceAddress, Element, EventKind};

use super::kernels::{Kernels, Links, grid, share};
use super::mailbox::{COUNT_STRIDE, RELAY_AT, RUN_LABELS_AT, THREADS};
use super::{Comm, CommError, MAX_RANKS};
use crate::backend::Cuda;

/// Runs a mailbox holds.
pub(super) const RUN_SLOTS: usize = 2 * AHEAD as usize;
/// Runs a card may have sent and not taken.
pub const AHEAD: u32 = 4;
/// Labels before they repeat: far more than there are slots.
const LABELS: usize = 4096;
/// Elements a thread takes at a time, sixteen bytes of them.
const STEP: usize = 8;

/// What a rank of a team that sums by runs has for it.
pub(super) struct Runs {
    beside: Arc<CudaStream>,
    made: CudaEvent,
    copied: CudaEvent,
    /// `1..=LABELS`, which a copy engine takes one of from.
    labels: CudaSlice<u32>,
    take: CudaFunction,
    take_rows: CudaFunction,
    links: Links,
    /// Elements a slot holds.
    room: usize,
    sent: Cell<u32>,
    taken: Cell<u32>,
}

impl Runs {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        kernels: &Kernels,
        links: Links,
        room: usize,
    ) -> Result<Self, CommError> {
        let context = stream.context();
        let labels: Vec<u32> = (1..=LABELS as u32).collect();
        Ok(Self {
            beside: Cuda::new_stream(context)?,
            made: Cuda::new_event(context, EventKind::Marker)?,
            copied: Cuda::new_event(context, EventKind::Marker)?,
            labels: Cuda::upload(stream, &labels)?,
            take: kernels.take_run.clone(),
            take_rows: kernels.take_rows.clone(),
            links,
            room,
            sent: Cell::new(0),
            taken: Cell::new(0),
        })
    }

    /// Wait until its copies are done.
    pub(super) fn synchronize(&self) -> Result<(), CommError> {
        Ok(self.beside.synchronize()?)
    }

    /// Count from zero again.
    pub(super) fn clear(&self) {
        self.sent.set(0);
        self.taken.set(0);
    }

    /// Where run `run` is in a mailbox, and its label: in bytes from the
    /// mailbox's start.
    fn at(&self, run: u32) -> (usize, usize) {
        let slot = run as usize % RUN_SLOTS;
        let bytes = self.room * size_of::<u16>();
        (RELAY_AT + slot * bytes, RUN_LABELS_AT + slot * COUNT_STRIDE)
    }
}

impl Comm {
    /// Elements one run may have: none for a team not made for them, and for
    /// a card by itself.
    pub fn run_room(&self) -> usize {
        let runs = self.joined.as_ref().and_then(|j| j.runs.as_ref());
        runs.map_or(0, |r| r.room)
    }

    fn runs(&self) -> Result<(&super::Joined, &Runs), CommError> {
        let joined = self.joined.as_deref();
        let runs = joined.and_then(|j| Some((j, j.runs.as_ref()?)));
        runs.ok_or_else(|| CommError::Unsupported("this team does not sum by runs".to_owned()))
    }

    /// Send the other cards this one's part of the next run, `part[from..]`
    /// of `len` elements in binary16, once what the stream has been given is
    /// done. It is copied while the stream goes on, so `part` stays as it is
    /// until every run sent has been asked for by [`Self::take_run`] or
    /// [`Self::take_rows`].
    ///
    /// Every card sends as many runs, no more than [`AHEAD`] ahead of what it
    /// has taken: the same ones in the same order, or with two cards what the
    /// other asks for next.
    pub fn send_run(
        &self,
        part: &CudaSlice<u16>,
        from: usize,
        len: usize,
    ) -> Result<(), CommError> {
        self.send_rows(part, from, len)
    }

    /// [`Self::send_run`] of elements of any kind, for [`Self::take_rows`].
    /// The mailboxes' room is in halves of a word.
    pub fn send_rows<T: Element>(
        &self,
        part: &CudaSlice<T>,
        from: usize,
        len: usize,
    ) -> Result<(), CommError> {
        self.check()?;
        let (joined, runs) = self.runs()?;
        let (run, bytes) = (runs.sent.get(), len * size_of::<T>());
        let room = runs.room * size_of::<u16>();
        if run.wrapping_sub(runs.taken.get()) >= AHEAD || bytes > room {
            return Err(CommError::Unsupported(format!(
                "run {run} of {bytes} bytes, with {} taken and room for {room}",
                runs.taken.get(),
            )));
        }
        assert!(from + len <= part.len(), "a run past its part");
        let part = Cuda::address(part, &joined.stream).element::<T>(from);
        let label = Cuda::address(&runs.labels, &joined.stream);
        let label = label.element::<u32>(run as usize % LABELS);
        let (to, label_to) = runs.at(run);
        Cuda::record_event(&runs.made, &joined.stream)?;
        Cuda::wait_event(&runs.beside, &runs.made)?;
        let copy = |to: u64, from: DeviceAddress, bytes: usize| {
            // SAFETY: the part and the label are as long as they are said to
            // be, the slot and its label are in a mailbox made for them,
            // and nobody reads or writes either now (the module's words).
            unsafe { sys::cuMemcpyAsync(to, from.raw(), bytes, runs.beside.cu_stream()) }.result()
        };
        for other in (0..joined.size).filter(|&p| p != joined.rank) {
            let mailbox = runs.links.out[other];
            if bytes > 0 {
                copy(mailbox + to as u64, part, bytes)?;
            }
            // Behind it on the stream, so there only once it is.
            copy(mailbox + label_to as u64, label, size_of::<u32>())?;
        }
        runs.sent.set(run.wrapping_add(1));
        Ok(())
    }

    /// Add up every card's part of the next run into `out[to..]`: `len`
    /// elements, a multiple of eight, of which this card's own are at
    /// `part[from..]`. Cards that all send the same run have the same bits.
    pub fn take_run(
        &self,
        part: &CudaSlice<u16>,
        from: usize,
        out: &mut CudaSlice<f32>,
        to: usize,
        len: usize,
    ) -> Result<(), CommError> {
        assert!(from + len <= part.len() && to + len <= out.len());
        if !from.is_multiple_of(STEP) {
            return Err(CommError::Unsupported(format!("a part from {from}")));
        }
        let me = self.rank() as u32;
        self.take(len, |joined, runs, run| {
            let stream = &joined.stream;
            let own = Cuda::address(part, stream).element::<u16>(from).raw();
            let out = Cuda::address(&*out, stream).element::<f32>(to).raw();
            let mut l = stream.launch_builder(&runs.take);
            l.arg(&own).arg(&out).arg(&run.count).arg(&run.per);
            l.arg(&run.at).arg(&run.label_at).arg(&run.label).arg(&me);
            l.arg(&runs.links);
            // SAFETY: `len` elements of each were checked above; `per` is
            // whole sixteens of bytes, so every address is as aligned as its
            // buffer's start and `from`, a multiple of eight.
            unsafe { l.launch(grid(run.blocks)) }?;
            Ok(())
        })
    }

    /// The other card's next run as it sent it, `len` elements to
    /// `out[to..]`, both whole sixteens of bytes. For two cards.
    pub fn take_rows<T: Element>(
        &self,
        out: &mut CudaSlice<T>,
        to: usize,
        len: usize,
    ) -> Result<(), CommError> {
        assert!(to + len <= out.len());
        let halves = |elements: usize| elements * size_of::<T>() / size_of::<u16>();
        if self.size() != 2 || !halves(to).is_multiple_of(STEP) {
            return Err(CommError::Unsupported(format!(
                "taking rows to {to} of one of {} cards",
                self.size()
            )));
        }
        let other = 1 - self.rank() as u32;
        self.take(halves(len), |joined, runs, run| {
            let stream = &joined.stream;
            let out = Cuda::address(&*out, stream).element::<T>(to).raw();
            let mut l = stream.launch_builder(&runs.take_rows);
            l.arg(&out).arg(&run.count).arg(&run.per);
            l.arg(&run.at)
                .arg(&run.label_at)
                .arg(&run.label)
                .arg(&other);
            l.arg(&runs.links);
            // SAFETY: as `take_run`'s, of `out` alone.
            unsafe { l.launch(grid(run.blocks)) }?;
            Ok(())
        })
    }

    /// Have `launch` take the next run, of `len` halves of a word.
    fn take(
        &self,
        len: usize,
        launch: impl FnOnce(&super::Joined, &Runs, &Run) -> Result<(), CommError>,
    ) -> Result<(), CommError> {
        self.check()?;
        let (joined, runs) = self.runs()?;
        let (run, sent) = (runs.taken.get(), runs.sent.get());
        if run == sent || !len.is_multiple_of(STEP) || len > runs.room {
            return Err(CommError::Unsupported(format!(
                "taking {len} elements, run {run} of {sent}"
            )));
        }
        let (blocks, per) = share(len, runs.room.next_multiple_of(STEP));
        let (at, label_at) = runs.at(run);
        let next = Run {
            // A run of nothing is waited for too.
            blocks: blocks.max(1),
            per,
            count: len as u32,
            at: at as u64,
            label_at: label_at as u64,
            label: (run as usize % LABELS) as u32 + 1,
        };
        launch(joined, runs, &next)?;
        runs.taken.set(run.wrapping_add(1));
        if runs.taken.get() == sent {
            // The parts are the caller's again.
            Cuda::record_event(&runs.copied, &runs.beside)?;
            Cuda::wait_event(&joined.stream, &runs.copied)?;
        }
        Ok(())
    }
}

/// What a kernel that takes a run is told of it.
struct Run {
    blocks: usize,
    per: u32,
    count: u32,
    at: u64,
    label_at: u64,
    label: u32,
}

const _: () = assert!(MAX_RANKS > 1 && THREADS * STEP == 2048);
