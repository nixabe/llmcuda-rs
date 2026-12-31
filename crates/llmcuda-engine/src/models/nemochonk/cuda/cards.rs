//! The model over one card, or over several that have some of its layers
//! each, and the passes that go through them.
//!
//! The cards of a layer split take turns at a pass, so one thread gives all
//! of them their work: a pass is submitted to the first card, then to the
//! next, which waits on its own queue for the streams the one before leaves
//! it ([`Link`](llmcuda_cuda::comm::Link)). Nothing waits on the host, so the
//! first card can begin a prompt's next piece while the next ones are at the
//! last. The embeddings, and an image's tower, belong to the first card; the
//! head, and the MTP block with its caches, to the last.
//!
//! On one card there is nothing between: its passes are
//! [`NemoPass`]'s own.

use core::ops::Range;
use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::nemo::GEMV_MAX_ROWS;
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::vision::PreprocessedImage;
use llmcuda_model::{KvCacheType, ModelConfig};
use smallvec::SmallVec;

use super::joint::Joints;
use super::layer::Turn;
use super::model::NemoModel;
use super::mtp::NemoMtp;
use super::pass::{Chosen, Given, NemoPass, Tap, Wanted};
use super::sequence::NemoSequence;
use super::share::{Aid, Sharing};
use super::verify::DRAFTED_TOGETHER;
use super::vision::{NemoVision, Place};
use super::{Res, err};
use crate::device::room::has_free;

/// One card's layers and the memory of passes over them.
pub(super) struct NemoCard {
    pub(super) stream: Arc<CudaStream>,
    pub(super) model: NemoModel,
    pub(super) pass: NemoPass,
}

/// Every card's.
pub struct NemoCards {
    pub(super) cards: Vec<NemoCard>,
    /// How far each card has got, [`Self::steps_ahead`] times.
    marks: Vec<Vec<<Cuda as Backend>::Event>>,
    /// Where two cards have half of every layer each.
    joints: Option<Joints>,
    /// For narrow passes that both of two cards work on.
    pub(super) sharing: Option<Sharing>,
    /// The end of the last wide pass on each card, until all have got there.
    wide: Vec<<Cuda as Backend>::Event>,
    under_way: bool,
}

impl Drop for NemoCards {
    fn drop(&mut self) {
        // A card that waits for another could not be freed.
        self.halt();
    }
}

/// A row of logits on the host, in page-locked memory.
pub struct HostRow(<Cuda as Backend>::HostBuffer<f32>);

/// Where row `row` of `held` logits begins, `vocab` to a row, if it is among
/// them and `room` on the host is for one row: of a longer one the rest would
/// be nobody's.
fn row_at(row: usize, vocab: usize, held: usize, room: usize) -> Res<usize> {
    if room != vocab {
        return Err(err(format!(
            "room for {room} logits, and a row has {vocab}"
        )));
    }
    let end = row.checked_add(1).and_then(|rows| rows.checked_mul(vocab));
    end.filter(|&end| end <= held)
        .map(|end| end - vocab)
        .ok_or_else(|| err(format!("no row {row} among {held} logits")))
}

/// Which rows a pass over several sequences has: so many of each, one's
/// after another's.
pub(super) struct Rows<'a, 'b> {
    pub(super) sequences: &'a mut [&'b mut NemoSequence],
    pub(super) each: &'a [usize],
}

impl NemoCards {
    /// The model in `file` over the devices of `streams`, the layers `ranges`
    /// names on each, for passes of up to `width` rows over sequences of up
    /// to `capacity` positions; with `drafts` for taking rows back too.
    pub fn load(
        streams: &[Arc<CudaStream>],
        file: &GgufFile,
        ranges: &[Range<usize>],
        width: usize,
        capacity: usize,
        drafts: bool,
    ) -> Res<Self> {
        let models = NemoModel::load_over(streams, file, ranges)?;
        let cards = streams.iter().zip(models).map(|(stream, model)| {
            let mut pass = NemoPass::new(stream, &model, width, capacity)?;
            if drafts {
                pass = pass.with_drafts(stream, &model)?;
            }
            Ok((Arc::clone(stream), model, pass))
        });
        Self::new(cards.collect::<Res<_>>()?)
    }

    /// Join the parts of one model, in the order of their layers, each with
    /// its device's stream and a pass over it.
    pub fn new(parts: Vec<(Arc<CudaStream>, NemoModel, NemoPass)>) -> Res<Self> {
        let card = |(stream, model, pass)| NemoCard {
            stream,
            model,
            pass,
        };
        let mut cards: Vec<NemoCard> = parts.into_iter().map(card).collect();
        if cards.is_empty() {
            return Err(err("a model on no card"));
        }
        let joints = match &mut cards[..] {
            [first, second] if first.model.half.is_some() => {
                let ends = [&first.stream, &second.stream];
                let of_row = (first.model.hidden(), first.model.nemo.latent as usize);
                let joints = Joints::new(ends, first.pass.width(), of_row)?;
                first.pass.joint = Some(joints.end(0));
                second.pass.joint = Some(joints.end(1));
                Some(joints)
            }
            _ => None,
        };
        let handed_on = if joints.is_none() { cards.len() } else { 1 };
        for i in 1..handed_on {
            let (before, after) = cards.split_at_mut(i);
            let (this, next) = (&mut before[i - 1], &mut after[0]);
            let hidden = this.model.hidden();
            (this.pass).lead_to(&this.stream, &mut next.pass, &next.stream, hidden)?;
        }
        let mut marks = Vec::new();
        if cards.len() > 1 {
            // The MTP block takes a prompt's embeddings too, and so does a
            // card with half of the first layer.
            let last = cards.len() - 1;
            for (i, card) in cards.iter_mut().enumerate() {
                let takes = joints.is_some() || card.pass.drafts.is_some();
                if i == 0 || i == last && takes {
                    card.pass.stage(&card.stream, card.model.hidden())?;
                }
            }
            for _ in 0..=cards.len() {
                marks.push(marks_of(&cards)?);
            }
        }
        Ok(Self {
            marks,
            joints,
            sharing: None,
            wide: marks_of(&cards)?,
            under_way: false,
            cards,
        })
    }

    /// Have both of two cards work on narrow passes, with copies on each of
    /// some of the other's weights from `file` (`share.rs`). Whether
    /// they do: not on one card or on more than two, nor on two that only
    /// meet in host memory.
    pub fn share(&mut self, file: &GgufFile) -> Res<bool> {
        if let [first, second] = &self.cards[..] {
            let ends = [first, second].map(|card| (&card.stream, &card.model));
            self.sharing = Sharing::load(file, ends)?;
        }
        Ok(self.sharing.is_some())
    }

    pub(super) fn all(&self) -> &[NemoCard] {
        &self.cards
    }

    /// The card the tokens enter by.
    pub(super) fn first(&self) -> &NemoCard {
        &self.cards[0]
    }

    /// The card the logits are on.
    fn last(&self) -> &NemoCard {
        &self.cards[self.cards.len() - 1]
    }

    fn last_mut(&mut self) -> &mut NemoCard {
        let last = self.cards.len() - 1;
        &mut self.cards[last]
    }

    /// The configuration the file describes.
    pub fn config(&self) -> &ModelConfig {
        self.first().model.config()
    }

    /// Vocabulary rows of the head.
    pub fn vocab(&self) -> usize {
        self.first().model.vocab()
    }

    pub(super) fn hidden(&self) -> usize {
        self.first().model.hidden()
    }

    /// Rows of the widest pass.
    pub fn width(&self) -> usize {
        self.first().pass.width()
    }

    /// A sequence of at most `capacity` positions, at its start, its keys and
    /// values held in `cache`; with what an MTP block keeps, if `drafted`.
    pub fn sequence(
        &self,
        capacity: usize,
        cache: KvCacheType,
        drafted: bool,
    ) -> Res<NemoSequence> {
        NemoSequence::new(self, capacity, cache, drafted)
    }

    /// Run `tokens` at the next positions of `sequence`, and leave the logits
    /// of the last `logits` of them.
    pub fn run(
        &mut self,
        sequence: &mut NemoSequence,
        tokens: &[u32],
        logits: usize,
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        self.run_given(sequence, tokens, &[], logits, tap)
    }

    /// [`Self::run`] with some rows' embeddings `given`.
    pub(super) fn run_given(
        &mut self,
        sequence: &mut NemoSequence,
        tokens: &[u32],
        given: &[Given<'_>],
        logits: usize,
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        let rows = Rows {
            sequences: &mut [sequence],
            each: &[tokens.len()],
        };
        self.advance(rows, tokens, given, Wanted::Rows(logits), tap, false)
    }

    /// Run `tokens`, a piece of a prompt, at the next positions of `sequence`
    /// for nothing but what the ones after them read. Neither
    /// [`Self::hidden_rows`] nor [`Self::follow`] has anything of them then.
    pub fn read(&mut self, sequence: &mut NemoSequence, tokens: &[u32]) -> Res<()> {
        self.read_given(sequence, tokens, &[])
    }

    /// [`Self::read`] with some rows' embeddings `given`.
    pub(super) fn read_given(
        &mut self,
        sequence: &mut NemoSequence,
        tokens: &[u32],
        given: &[Given<'_>],
    ) -> Res<()> {
        let rows = Rows {
            sequences: &mut [sequence],
            each: &[tokens.len()],
        };
        self.advance(rows, tokens, given, Wanted::Cache, None, false)
    }

    /// Run the next token of each of `sequences`, at most
    /// [`NemoPass::TOGETHER`], and leave their logits, a row each in the same
    /// order.
    pub fn run_together(&mut self, sequences: &mut [&mut NemoSequence], tokens: &[u32]) -> Res<()> {
        let each = [1; NemoPass::TOGETHER];
        let each = each.get(..sequences.len());
        let each = each.ok_or_else(|| err(format!("{} sequences together", sequences.len())))?;
        let rows = Rows { sequences, each };
        let wanted = Wanted::Rows(tokens.len());
        self.advance(rows, tokens, &[], wanted, None, false)
    }

    /// Run `tokens`, `each` so many of `sequences`, and leave every row's
    /// logits; any but the first of a sequence's may be taken back by
    /// [`Self::stand`].
    pub fn verify(
        &mut self,
        sequences: &mut [&mut NemoSequence],
        each: &[usize],
        tokens: &[u32],
    ) -> Res<()> {
        if self.cards.iter().any(|card| card.pass.drafts.is_none())
            || tokens.len() > GEMV_MAX_ROWS.min(each.len() + NemoPass::DRAFTED)
            || sequences.len() != each.len()
        {
            return Err(err("a pass that keeps no rows' states"));
        }
        let rows = Rows { sequences, each };
        let wanted = Wanted::Rows(tokens.len());
        self.advance(rows, tokens, &[], wanted, None, true)
    }

    /// Whether a narrow pass that begins now is to be shared: a card in the
    /// middle of a prompt's piece would be waited for.
    fn shares(&mut self) -> bool {
        if self.sharing.is_none() {
            return false;
        }
        if self.under_way {
            self.under_way = !self.wide.iter().all(|event| event.is_complete());
        }
        !self.under_way
    }

    /// The rows of `image` from `tower`, which is on the first of the cards or
    /// on both of two, worked out over what the last pass left in its scratch.
    pub(super) fn picture<'a>(
        &'a self,
        tower: &mut NemoVision,
        image: &PreprocessedImage,
    ) -> Res<Vec<f32>> {
        tower.takes(image)?;
        let place = |NemoCard { pass, .. }: &'a NemoCard| Place {
            scratch: pass.scratch(),
            comm: pass.joint.as_ref().map(|joint| &joint.comm),
        };
        let places = self.cards.iter().take(tower.cards()).map(place);
        let places: SmallVec<[Place<'a>; 2]> = places.collect();
        let Some(joints) = self.joints.as_ref().filter(|_| places.len() > 1) else {
            return tower.encode(&places, image, None);
        };
        // One that fails ends its own request, and no other's: a pass that is
        // still under way before it has to come to its end.
        let before = marks_of(&self.cards)?;
        for (card, event) in self.cards.iter().zip(&before) {
            Cuda::record_event(event, &card.stream).map_err(err)?;
        }
        let done = tower.encode(&places, image, None);
        let done = done.and_then(|rows| joints.check().map(|()| rows));
        if done.is_err() {
            let mut before = before.iter();
            before.try_for_each(|event| Cuda::synchronize_event(event).map_err(err))?;
            // If the cards have lost each other already, the pass has failed
            // too, and is to find that out.
            joints.check()?;
            joints.reset()?;
        }
        done
    }

    /// Have the cards give up waiting for each other.
    fn halt(&self) {
        self.sharing.iter().for_each(Sharing::halt);
        self.joints.iter().for_each(Joints::halt);
    }

    /// What the last pass or draft came to, `done`, once its results are
    /// waited for.
    fn settled<T>(&self, done: Res<T>) -> Res<T> {
        let done = done.and_then(|done| {
            self.sharing.as_ref().map_or(Ok(()), Sharing::check)?;
            self.joints.as_ref().map_or(Ok(()), Joints::check)?;
            Ok(done)
        });
        if done.is_err() {
            // A card may be waiting for what will not come, by either way.
            self.halt();
            self.sharing.as_ref().map_or(Ok(()), Sharing::reset)?;
            self.joints.as_ref().map_or(Ok(()), Joints::reset)?;
        }
        done
    }

    fn advance(
        &mut self,
        rows: Rows<'_, '_>,
        tokens: &[u32],
        given: &[Given<'_>],
        wanted: Wanted,
        mut tap: Option<Tap<'_>>,
        keep: bool,
    ) -> Res<()> {
        let narrow = tokens.len() <= GEMV_MAX_ROWS;
        let all = wanted.logits() == tokens.len();
        let shared = narrow && all && tap.is_none() && self.shares();
        if self.joints.is_some() {
            let done = self.advance_halves(rows, tokens, given, wanted, keep, shared);
            return self.passed(done, narrow);
        }
        for i in 0..self.cards.len() {
            let (card, other) = one_and_other(&mut self.cards, i);
            bind(card)?;
            let turns = rows.sequences.iter_mut().zip(rows.each);
            let turns = turns.map(|(sequence, &rows)| Turn {
                state: &mut sequence.parts[i],
                rows,
            });
            let mut turns: SmallVec<[Turn<'_>; GEMV_MAX_ROWS]> = turns.collect();
            let tap = tap.as_mut().map(|tap| &mut **tap as Tap<'_>);
            let (stream, model) = (&card.stream, &card.model);
            let sharing = self.sharing.as_mut().filter(|_| shared);
            let aid = sharing
                .zip(other)
                .map(|(sharing, other)| sharing.aid(i, other, tokens.len()));
            let done = (card.pass).advance(
                stream, model, &mut turns, tokens, given, wanted, tap, keep, aid,
            );
            if shared && done.is_err() {
                return self.settled(done);
            }
            done?;
        }
        self.passed(Ok(()), narrow)
    }

    /// Note that a pass was submitted.
    fn passed(&mut self, done: Res<()>, narrow: bool) -> Res<()> {
        if done.is_err() {
            return self.settled(done);
        }
        if !narrow && self.sharing.is_some() {
            for (card, event) in self.cards.iter().zip(&self.wide) {
                Cuda::record_event(event, &card.stream).map_err(err)?;
            }
            self.under_way = true;
        }
        Ok(())
    }

    /// Of the `rows` rows of the last pass that are `sequence`'s, from its row
    /// `from` on, only the first `stand` do.
    pub fn stand(
        &mut self,
        sequence: &mut NemoSequence,
        from: usize,
        rows: usize,
        stand: usize,
    ) -> Res<()> {
        for (card, part) in self.cards.iter_mut().zip(&mut sequence.parts) {
            card.pass.stand(&card.stream, part, from, rows, stand)?;
        }
        Ok(())
    }

    /// The likeliest token of each of the first `rows` rows of logits.
    pub fn greedy(&mut self, rows: usize) -> Res<Chosen> {
        let live = self.last().pass.logits_rows();
        if rows > live {
            return Err(err(format!(
                "asked for {rows} greedy rows, and the last pass left {live}"
            )));
        }
        let NemoCard {
            stream,
            model,
            pass,
        } = self.last_mut();
        let chosen = pass.greedy(stream, model, rows);
        self.settled(chosen)
    }

    /// Row `row` of the logits the last pass left.
    pub fn logits(&self, row: usize, into: &mut [f32]) -> Res<()> {
        let NemoCard { stream, pass, .. } = self.last();
        let logits = pass.logits(stream);
        let vocab = self.vocab();
        let held = pass.logits_rows().saturating_mul(vocab).min(logits.len());
        let at = row_at(row, vocab, held, into.len())?;
        let copied = Cuda::copy_to_host(stream, &logits, at, into).map_err(err);
        self.settled(copied)
    }

    /// Room on the host for a row of logits, to be had once and used again.
    pub fn host_row(&self) -> Res<HostRow> {
        let device = Cuda::stream_device(&self.last().stream);
        // SAFETY: any bits are a float, and nobody is given the row before
        // `logits_on_host` has filled it.
        let row = unsafe { Cuda::alloc_host::<f32>(device, self.vocab()) };
        Ok(HostRow(row.map_err(err)?))
    }

    /// [`Self::logits`] by way of page-locked memory: from there a sampler or
    /// a grammar reads it, and nothing is copied twice. `into` is of this
    /// model's [`Self::host_row`].
    pub fn logits_on_host<'a>(&self, row: usize, into: &'a mut HostRow) -> Res<&'a mut [f32]> {
        let NemoCard { stream, pass, .. } = self.last();
        let logits = pass.logits(stream);
        let (to, vocab) = (&mut into.0, self.vocab());
        let held = pass.logits_rows().saturating_mul(vocab).min(logits.len());
        let at = row_at(row, vocab, held, Cuda::host_len(to))?;
        let there = Cuda::copy_to_pinned(stream, &logits, at, to, 0, vocab)
            // For the stream and not for the buffer, which puts the
            // thread to sleep: a step is over before it has woken up.
            .and_then(|()| Cuda::synchronize(stream))
            .and_then(|()| Cuda::host_slice_mut(to))
            .map_err(err);
        self.settled(there)
    }

    /// The head's input of every row of the last pass, and in a wide pass
    /// what was left after them.
    pub fn hidden_rows(&self) -> Res<Vec<f32>> {
        let NemoCard { stream, pass, .. } = self.last();
        Cuda::download(stream, &pass.hidden(stream)).map_err(err)
    }

    /// [`NemoPass::head_of`].
    pub fn head_of(&mut self, hidden: &[f32]) -> Res<Vec<f32>> {
        let NemoCard {
            stream,
            model,
            pass,
        } = self.last_mut();
        pass.head_of(stream, model, hidden)
    }

    /// [`NemoPass::layer_from`], on the card with layer `l` of the model.
    pub fn layer_from(
        &mut self,
        sequence: &mut NemoSequence,
        l: usize,
        streams: &[f32],
        first: usize,
        tap: Option<Tap<'_>>,
    ) -> Res<Vec<f32>> {
        if self.joints.is_some() {
            return self.halves_from(sequence, l, streams, first);
        }
        let (card, l) = self.card_of(l)?;
        let NemoCard {
            stream,
            model,
            pass,
        } = &mut self.cards[card];
        let state = &mut sequence.parts[card];
        pass.layer_from(stream, model, state, l, streams, first, tap)
    }

    /// [`NemoPass::selected`], of the last attention layer run on the card
    /// with layer `l`, a wide pass's of `rows`.
    pub fn selected(&self, l: usize, rows: usize) -> Res<Vec<i32>> {
        if self.joints.is_some() {
            return self.halves_selected(rows);
        }
        let NemoCard { stream, pass, .. } = &self.cards[self.card_of(l)?.0];
        Cuda::download(stream, pass.selected()).map_err(err)
    }

    /// The card with layer `l`, and which of its own that is.
    fn card_of(&self, l: usize) -> Res<(usize, usize)> {
        if self.joints.is_some() {
            return Err(err("every layer is on two cards"));
        }
        let mut cards = self.cards.iter().enumerate();
        let found = cards.find_map(|(i, card)| {
            let own = l.checked_sub(card.model.first)?;
            (own < card.model.layers.len()).then_some((i, own))
        });
        found.ok_or_else(|| err(format!("layer {l} is on no card")))
    }

    /// Whether every card would give out `bytes` more as it stands.
    pub(super) fn have_free(&self, bytes: usize) -> bool {
        let mut cards = self.cards.iter();
        cards.all(|card| has_free::<Cuda>(&card.stream, bytes))
    }

    /// The most prompt steps to have with the cards at once: see
    /// [`ModelRuntime::steps_ahead`](crate::serving::ModelRuntime::steps_ahead).
    pub(super) fn steps_ahead(&self) -> usize {
        self.marks.len()
    }

    /// Note how far the cards' work goes now as mark `slot`.
    pub(super) fn mark(&self, slot: usize) -> Res<()> {
        let mut cards = self.cards.iter().zip(&self.marks[slot]);
        cards.try_for_each(|(card, event)| Cuda::record_event(event, &card.stream).map_err(err))
    }

    /// Wait for every card to get as far as mark `slot` was noted at.
    pub(super) fn reach(&self, slot: usize) -> Res<()> {
        let mut events = self.marks[slot].iter();
        events.try_for_each(|event| Cuda::synchronize_event(event).map_err(err))
    }

    /// Wait for every card to finish what it was given.
    pub fn synchronize(&self) -> Res<()> {
        let mut cards = self.cards.iter();
        cards.try_for_each(|card| Cuda::synchronize(&card.stream).map_err(err))
    }
}

/// What the MTP block does, on the last card.
impl NemoCards {
    /// Read the block in `file` for the model.
    pub fn load_mtp(&self, file: &GgufFile) -> Res<NemoMtp> {
        let NemoCard { stream, model, .. } = self.last();
        NemoMtp::load(Cuda::stream_device(stream), stream, file, model)
    }

    /// [`NemoPass::follow`].
    pub fn follow(&mut self, mtp: &NemoMtp, sequence: &mut NemoSequence, rows: usize) -> Res<()> {
        // It reads the embeddings the pass began with.
        if let [first, .., last] = &mut self.cards[..] {
            core::mem::swap(&mut first.pass.embeddings, &mut last.pass.embeddings);
        }
        let (card, state) = (self.last_mut(), sequence.last_mut());
        bind(card)?;
        (card.pass).follow(&card.stream, &card.model, mtp, state, rows)
    }

    /// [`NemoPass::note`].
    pub fn note(&mut self, sequence: &mut NemoSequence, from: usize, rows: usize) -> Res<()> {
        let (card, state) = (self.last_mut(), sequence.last_mut());
        card.pass.note(&card.stream, state, from, rows)
    }

    /// [`NemoPass::catch_up`].
    pub fn catch_up(
        &mut self,
        mtp: &NemoMtp,
        sequence: &mut NemoSequence,
        tokens: &[u32],
    ) -> Res<()> {
        let (card, state) = (self.last_mut(), sequence.last_mut());
        bind(card)?;
        (card.pass).catch_up(&card.stream, &card.model, mtp, state, tokens)
    }

    /// [`NemoPass::draft`].
    pub fn draft(
        &mut self,
        mtp: &NemoMtp,
        sequence: &mut NemoSequence,
        tokens: &[u32],
        more: impl FnMut(&[(u32, f32)]) -> bool,
        drafted: &mut Vec<(u32, f32)>,
    ) -> Res<()> {
        let (card, aid) = self.last_aided()?;
        let (stream, model, state) = (&card.stream, &card.model, sequence.last_mut());
        let done = (card.pass).draft_aided(stream, model, mtp, state, tokens, more, drafted, aid);
        self.settled(done)
    }

    /// The last card, and the other's help with its head.
    fn last_aided(&mut self) -> Res<(&mut NemoCard, Option<Aid<'_>>)> {
        let (shared, last) = (self.shares(), self.cards.len() - 1);
        let (card, other) = one_and_other(&mut self.cards, last);
        bind(card)?;
        let sharing = self.sharing.as_mut().filter(|_| shared);
        let aid = sharing.zip(other);
        Ok((
            card,
            aid.map(|(sharing, other)| sharing.aid(last, other, 1)),
        ))
    }

    /// [`NemoPass::draft_together`].
    pub fn draft_together(
        &mut self,
        mtp: &NemoMtp,
        sequences: &mut [&mut NemoSequence],
        tokens: &[&[u32]],
    ) -> Res<SmallVec<[(u32, f32); DRAFTED_TOGETHER]>> {
        let (card, aid) = self.last_aided()?;
        let states = sequences.iter_mut().map(|s| s.last_mut());
        let mut states: SmallVec<[_; DRAFTED_TOGETHER]> = states.collect();
        let (stream, model) = (&card.stream, &card.model);
        let done = (card.pass).draft_together_aided(stream, model, mtp, &mut states, tokens, aid);
        self.settled(done)
    }
}

/// Card `i` of `cards`, and of two the other's stream and kernels.
pub(super) fn one_and_other(
    cards: &mut [NemoCard],
    i: usize,
) -> (&mut NemoCard, Option<(&Arc<CudaStream>, &NemoModel)>) {
    if let [first, second] = cards {
        let (card, other) = if i == 0 {
            (first, second)
        } else {
            (second, first)
        };
        return (card, Some((&other.stream, &other.model)));
    }
    (&mut cards[i], None)
}

/// An event a card.
fn marks_of(cards: &[NemoCard]) -> Res<Vec<<Cuda as Backend>::Event>> {
    let events = cards.iter().map(|card| {
        let device = Cuda::stream_device(&card.stream);
        Cuda::new_event(device, EventKind::Marker).map_err(err)
    });
    events.collect()
}

/// Make `card`'s context the thread's: what goes straight to the driver or to
/// its libraries is submitted in whichever that is.
fn bind(card: &NemoCard) -> Res<()> {
    card.stream.context().bind_to_thread().map_err(err)
}

#[cfg(test)]
mod tests {
    use super::row_at;

    #[test]
    fn a_row_of_logits_is_one_the_pass_has_and_as_long_as_its_room() {
        const VOCAB: usize = 1000;
        assert_eq!(row_at(0, VOCAB, 6 * VOCAB, VOCAB).unwrap(), 0);
        assert_eq!(row_at(5, VOCAB, 6 * VOCAB, VOCAB).unwrap(), 5 * VOCAB);
        assert!(row_at(6, VOCAB, 6 * VOCAB, VOCAB).is_err(), "past the last");
        assert!(row_at(5, VOCAB, 6 * VOCAB - 1, VOCAB).is_err(), "cut short");
        for row in [usize::MAX, usize::MAX / VOCAB] {
            assert!(row_at(row, VOCAB, 6 * VOCAB, VOCAB).is_err(), "{row}");
        }
        // Another vocabulary's: the rest of the longer would be nobody's.
        for room in [0, VOCAB - 1, VOCAB + 1] {
            assert!(row_at(0, VOCAB, 6 * VOCAB, room).is_err(), "{room}");
        }
    }
}
