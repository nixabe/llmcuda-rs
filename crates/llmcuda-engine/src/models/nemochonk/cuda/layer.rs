//! One layer of a pass: what runs, over which rows, and in which parts.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_cuda::comm::WireOut;
use llmcuda_cuda::kernels::moe_low::LowExperts;
use llmcuda_cuda::kernels::nemo::GEMV_MAX_ROWS;
use smallvec::SmallVec;

use super::model::{Experts, FeedForward, Layer, Mixer, NemoModel, Read};
use super::pass::{NemoPass, Tap, Wanted};
use super::share::Aid;
use super::state::{LayerState, NemoState};
use super::step::Wrote;
use super::weights::{Products, is_narrow};
use super::{Res, err};

/// What follows a block's write to the streams.
#[derive(Clone, Copy)]
pub(super) enum Then<'a> {
    /// The mixer of a layer, and its routed experts.
    Layer(&'a Layer),
    /// The mixer of a layer that runs for its caches or its state alone.
    Caches(&'a Layer),
    /// The feed-forward block.
    Block(&'a FeedForward),
    /// The head.
    Head(&'a Read),
    /// The card after this one.
    Leave,
}

/// What is read of the streams into `x` and `routed`, and whether each is
/// wanted in fp32 of a wide pass too.
pub(super) type Reads<'a> = [Option<(&'a Read, bool)>; 2];

/// A sequence, and how many of a pass's rows are its next.
pub(super) struct Turn<'a> {
    pub(super) state: &'a mut NemoState,
    pub(super) rows: usize,
}

/// The same of one layer: what it keeps of the sequence, and the position of
/// the first of the rows.
pub(super) struct Share<'a> {
    pub(super) state: &'a mut LayerState,
    pub(super) first: usize,
    pub(super) rows: usize,
}

/// A pass's rows, one sequence's after another's. A wide pass has one.
pub(super) type Shares<'a> = SmallVec<[Share<'a>; GEMV_MAX_ROWS]>;

/// A layer to run: its weights, what it keeps of the sequences, and what
/// comes after it.
pub(super) struct Run<'a> {
    pub(super) layer: &'a Layer,
    pub(super) experts: &'a LowExperts,
    pub(super) shares: Shares<'a>,
    pub(super) then: Then<'a>,
    /// Which one it is, for a tap.
    pub(super) l: usize,
    /// Where among the kept states ([`DraftParts::kept`]) a recurrent layer
    /// leaves its own after each row.
    pub(super) kept: Option<usize>,
    /// Whether nobody reads what it writes to the streams, but only what it
    /// keeps of the sequence. Of a wide pass alone.
    pub(super) unread: bool,
}

/// The parts of a layer, cut where two cards that have half of it each need
/// what the other makes.
///
/// One thread gives both their work, and a kernel is loaded when it is first
/// launched, which waits for all that its card was given before. So a card
/// that waits for the other's half must be given nothing more until the other
/// has been given what makes it: the cards take turns at these, and none waits
/// but in its last launch. A wide pass waits to add up a block's output, a
/// narrow one in what reads it, and for the positions the other picks from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Phase {
    /// The routed experts, which read what the mixer does and nothing it
    /// makes: they begin here, on the second stream, and all up to
    /// [`Self::Sum`] runs beside them.
    Route,
    /// What the attention of a narrow pass does up to the positions it reads,
    /// of which two cards may look through half each.
    Seek,
    /// The mixer, up to its output.
    Mix,
    /// The streams' step to the feed-forward block.
    Enter,
    /// The MLP, up to its output.
    Feed,
    /// The end of the routed experts, and in a wide pass their sum.
    Sum,
    /// What they add, and the streams' step to the next layer.
    Leave,
}

impl Phase {
    pub(super) const ALL: [Self; 7] = [
        Self::Route,
        Self::Seek,
        Self::Mix,
        Self::Enter,
        Self::Feed,
        Self::Sum,
        Self::Leave,
    ];
}

impl<'a> Then<'a> {
    /// The inputs it reads, and whether a wide pass wants each in fp32 too.
    pub(super) fn reads(&self) -> Reads<'a> {
        match *self {
            Self::Layer(l) => {
                let routed = |e: &'a Experts| {
                    let fp32 = e.router.in_fp32() || e.narrow.in_fp32();
                    (&e.read, fp32)
                };
                let mixer = (&l.read, l.mixer.reads_fp32());
                [Some(mixer), l.experts().map(routed)]
            }
            Self::Caches(l) => [Some((&l.read, l.mixer.reads_all_fp32())), None],
            Self::Block(f) => [Some((&f.read, f.up.in_fp32())), None],
            // The head has the last rows only, and takes them from fp32.
            Self::Head(read) => [Some((read, true)), None],
            Self::Leave => [None, None],
        }
    }

    /// Whether a layer begins with a card's own rows of a wide pass that two
    /// divide: a router's, while the mixer's input is on its way between
    /// them. [`Phase::Route`] takes it then.
    pub(super) fn own_first(&self) -> bool {
        matches!(self, Self::Layer(l) if l.experts().is_some()) && !self.reads_all_fp32()
    }

    /// Whether the first is wanted in fp32 of every row of a wide pass whose
    /// streams two cards divide, and not of a card's own alone.
    pub(super) fn reads_all_fp32(&self) -> bool {
        match self {
            Self::Layer(l) | Self::Caches(l) => l.mixer.reads_all_fp32(),
            Self::Block(f) => f.up.in_fp32(),
            // For whoever has the head, or an MTP block.
            Self::Head(_) => true,
            Self::Leave => false,
        }
    }
}

impl<'a> Run<'a> {
    /// Layer `l` of those of the trunk that are here.
    pub(super) fn of(
        model: &'a NemoModel,
        shares: Shares<'a>,
        l: usize,
        kept: Option<usize>,
    ) -> Self {
        let wide = !is_narrow(shares.iter().map(|share| share.rows).sum());
        let last = model.last.as_ref().filter(|_| wide);
        Self {
            layer: &model.layers[l],
            experts: &model.experts,
            shares,
            then: match model.layers.get(l + 1) {
                Some(next) => Then::Layer(next),
                None => match model.head.as_ref().map(|head| &head.read).or(last) {
                    Some(read) => Then::Head(read),
                    None => Then::Leave,
                },
            },
            l: model.first + l,
            kept,
            unread: false,
        }
    }

    /// The same over the rows of `turns`, of which that is `wanted`.
    pub(super) fn of_turns(
        model: &'a NemoModel,
        turns: &'a mut [Turn<'_>],
        l: usize,
        kept: Option<usize>,
        wanted: Wanted,
    ) -> Self {
        let rows = turns.iter().map(|turn| turn.rows).sum();
        let shares = turns.iter_mut().map(|turn| Share {
            first: turn.state.position,
            state: &mut turn.state.layers[l],
            rows: turn.rows,
        });
        let mut run = Self::of(model, shares.collect(), l, kept);
        if wanted == Wanted::Cache && !is_narrow(rows) {
            // The model's last layer writes for the head alone.
            let unread = |l| l + 1 == model.layers.len() && model.has_end();
            run.unread = unread(l);
            if let Some(next) = model.layers.get(l + 1).filter(|_| unread(l + 1)) {
                run.then = Then::Caches(next);
            }
        }
        run
    }

    /// How many floats of recurrent states a sequence has of it.
    pub(super) fn recurrent_floats(&self) -> usize {
        self.shares[0].state.recurrent_floats()
    }
}

impl NemoPass {
    /// A layer whose inputs are read, and the inputs of what follows it.
    pub(super) fn layer(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        mut run: Run<'_>,
        rows: usize,
        tap: &mut Option<Tap<'_>>,
        mut aid: Option<&mut Aid<'_>>,
    ) -> Res<()> {
        for phase in Phase::ALL {
            self.phase(stream, model, &mut run, rows, phase, aid.as_deref_mut())?;
            let Some(tap) = tap else { continue };
            match phase {
                Phase::Mix => tap("read", run.l, &self.scratch.get(stream, &self.mixer.read))?,
                Phase::Leave => tap("l_out", run.l, &self.scratch.get(stream, &self.parts.h))?,
                Phase::Route | Phase::Seek | Phase::Enter | Phase::Feed | Phase::Sum => {}
            }
        }
        Ok(())
    }

    /// One part of a layer. Each is run once, in their order.
    pub(super) fn phase(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        run: &mut Run<'_>,
        rows: usize,
        phase: Phase,
        mut aid: Option<&mut Aid<'_>>,
    ) -> Res<()> {
        if run.unread {
            return match phase {
                Phase::Mix => self.remember(stream, model, run, rows),
                _ => Ok(()),
            };
        }
        let (layer, ffn) = (run.layer, run.layer.ffn.as_ref());
        // Of two cards with half of every layer each has a part of what a
        // block makes, but for an attention both do whole.
        let parts = self.joint.is_some() && is_narrow(rows);
        let mixed = Wrote {
            write: &layer.write,
            experts: false,
            part: parts && matches!(layer.mixer, Mixer::Recurrent(_)),
        };
        match (phase, ffn) {
            (Phase::Enter, Some(f)) => {
                return self.step(stream, model, Some(mixed), Then::Block(f), rows, aid);
            }
            (Phase::Leave, _) => {
                if let Some(aid) = &mut aid {
                    aid.go_on();
                }
                if let Some(e) = layer.experts() {
                    self.widen(stream, model, e, rows)?;
                }
                let wrote = ffn.map_or(mixed, |f| Wrote {
                    write: &f.write,
                    experts: f.experts.is_some(),
                    part: parts,
                });
                return self.step(stream, model, Some(wrote), run.then, rows, aid);
            }
            (Phase::Feed, Some(f)) => {
                return match aid {
                    Some(aid) if aid.has_block() => Ok(()),
                    aid => self.block(stream, model, f, rows, aid),
                };
            }
            _ => {}
        }
        let beside = Arc::clone(&self.beside);
        let (scratch, parts) = (&self.scratch, &self.parts);
        let library = &mut self.library;
        let mut p = Products::new(stream, model, scratch, library, parts, rows);
        p.join(self.joint.as_ref());
        match (phase, ffn) {
            (Phase::Seek, _) => match &layer.mixer {
                Mixer::Attention(w) if is_narrow(rows) => {
                    p.shared = aid.and_then(|aid| aid.products());
                    self.mixer.seek(&mut p, w, &mut run.shares, &self.x)
                }
                _ => Ok(()),
            },
            (Phase::Mix, _) => {
                p.later = aid.is_none().then_some(&self.later);
                p.shared = aid.and_then(|aid| aid.products());
                let (x, out, shares) = (&self.x, &self.parts.out, &mut run.shares);
                // A wide pass's experts begin with the recurrence, which would
                // have the card to itself.
                let routed = layer.experts().filter(|_| !is_narrow(rows));
                let experts = &mut self.experts;
                let mut meanwhile = |p: &mut Products<'_>| {
                    let Some(e) = routed else { return Ok(()) };
                    experts.take_picks(p, run.experts)?;
                    beside.fork(stream)?;
                    let mut p = p.on(&beside.stream);
                    beside.run(|_| experts.run(&mut p, (e, run.experts)))
                };
                match &layer.mixer {
                    Mixer::Recurrent(w) => {
                        let parts = self.drafts.as_mut().zip(run.kept);
                        let kept = parts.map(|(parts, at)| parts.kept_at(at));
                        self.mixer
                            .recurrent(&mut p, w, shares, (x, Some(out)), kept, meanwhile)
                    }
                    Mixer::Attention(w) => {
                        meanwhile(&mut p)?;
                        self.mixer.attention(&mut p, w, shares, x, out)
                    }
                }
            }
            (Phase::Route, Some(f)) => {
                let Some(e) = &f.experts else { return Ok(()) };
                if !is_narrow(rows) {
                    self.experts.pick(&mut p, (e, run.experts), &self.routed)?;
                    if let (Some(joint), Some(divided)) = (p.joint, p.divided) {
                        if Then::Layer(layer).own_first() {
                            joint.take_others(
                                &divided,
                                &mut p.get(&self.x.half),
                                model.hidden(),
                            )?;
                        }
                        self.experts.send_picks(&p, run.experts)?;
                    }
                    return Ok(());
                }
                beside.fork(stream)?;
                p.stream = &beside.stream;
                self.experts.pick(&mut p, (e, run.experts), &self.routed)?;
                beside.run(|_| self.experts.run(&mut p, (e, run.experts)))
            }
            (Phase::Sum, Some(f)) if f.experts.is_some() && !is_narrow(rows) => {
                beside.join(stream)?;
                self.experts.add_up(&p, run.experts)
            }
            _ => Ok(()),
        }
    }

    /// Of a layer in a wide pass only what later rows read.
    fn remember(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        run: &mut Run<'_>,
        rows: usize,
    ) -> Res<()> {
        let (scratch, parts) = (&self.scratch, &self.parts);
        let library = &mut self.library;
        let mut p = Products::new(stream, model, scratch, library, parts, rows);
        p.join(self.joint.as_ref());
        let (x, shares) = (&self.x, &mut run.shares);
        match &run.layer.mixer {
            Mixer::Recurrent(w) => {
                (self.mixer).recurrent(&mut p, w, shares, (x, None), None, |_| Ok(()))
            }
            Mixer::Attention(w) => self.mixer.remember(&mut p, w, shares, x),
        }
    }

    /// What the routed experts add, of their sums.
    fn widen(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        e: &Experts,
        rows: usize,
    ) -> Res<()> {
        let beside = Arc::clone(&self.beside);
        let narrow = is_narrow(rows);
        let (scratch, parts) = (&self.scratch, &self.parts);
        let library = &mut self.library;
        let on = if narrow { &beside.stream } else { stream };
        let mut p = Products::new(on, model, scratch, library, parts, rows);
        p.join(self.joint.as_ref());
        if !narrow {
            return self.experts.widen(&mut p, e, &self.parts.out2);
        }
        if self.later.get().is_some() {
            self.made = self.experts.widen_as_made(&p, e)?;
            if self.made.is_some() {
                return Ok(());
            }
        }
        beside.run(|_| self.experts.widen(&mut p, e, &self.parts.out2))?;
        Ok(beside.join(stream)?)
    }

    /// A block's MLP, some rows of its products another card's if there is an
    /// `aid` with them.
    fn block(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        f: &FeedForward,
        rows: usize,
        aid: Option<&mut Aid<'_>>,
    ) -> Res<()> {
        let (scratch, parts) = (&self.scratch, &self.parts);
        let library = &mut self.library;
        let mut p = Products::new(stream, model, scratch, library, parts, rows);
        p.join(self.joint.as_ref());
        p.later = aid.is_none().then_some(&self.later);
        let mut aid = aid.filter(|aid| aid.has_rest());
        let up = &self.parts.up;
        match &mut aid {
            Some(aid) => {
                let own = f.up.own();
                let sent = aid.there(rows * own);
                let rest = aid.dense_up(sent.take, own)?;
                p.run_shared(&self.x, &[(&f.up, up)], rest, sent.leave)?;
            }
            None => p.run(&f.up, &self.x, up)?,
        }
        let narrow = is_narrow(rows);
        let mut half = p.get(&self.inner.half);
        model
            .nemo_kernels
            .activate(
                stream,
                &p.get(up),
                (!narrow).then_some(&mut *half),
                None,
                narrow.then_some(&mut self.inner.planes),
                rows,
                f.up.rows,
            )
            .map_err(err)?;
        match aid {
            Some(aid) => {
                let rest = aid.dense_down(f.up.rows)?;
                p.run_shared(
                    &self.inner,
                    &[(&f.down, &self.parts.out)],
                    rest,
                    WireOut::NONE,
                )?;
            }
            None => p.run_to_sum(&f.down, &self.inner, &self.parts.out)?,
        }
        Ok(())
    }
}
