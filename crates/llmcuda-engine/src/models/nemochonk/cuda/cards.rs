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
use llmcuda_model::{KvCacheType, ModelConfig};
use smallvec::SmallVec;

use super::model::NemoModel;
use super::mtp::NemoMtp;
use super::pass::{Given, NemoPass, Tap, Turn};
use super::sequence::NemoSequence;
use super::verify::DRAFTED_TOGETHER;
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
    cards: Vec<NemoCard>,
    /// How far each card has got, [`Self::steps_ahead`] times.
    marks: Vec<Vec<<Cuda as Backend>::Event>>,
}

/// Which rows a pass over several sequences has: so many of each, one's
/// after another's.
struct Rows<'a, 'b> {
    sequences: &'a mut [&'b mut NemoSequence],
    each: &'a [usize],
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
        for i in 1..cards.len() {
            let (before, after) = cards.split_at_mut(i);
            let (this, next) = (&mut before[i - 1], &mut after[0]);
            let hidden = this.model.hidden();
            (this.pass).lead_to(&this.stream, &mut next.pass, &next.stream, hidden)?;
        }
        let mut marks = Vec::new();
        if cards.len() > 1 {
            // The MTP block takes a prompt's embeddings too.
            let last = cards.len() - 1;
            for (i, card) in cards.iter_mut().enumerate() {
                if i == 0 || i == last && card.pass.drafts.is_some() {
                    card.pass.stage(&card.stream, card.model.hidden())?;
                }
            }
            for _ in 0..=cards.len() {
                let events = cards.iter().map(|card| {
                    let device = Cuda::stream_device(&card.stream);
                    Cuda::new_event(device, EventKind::Marker).map_err(err)
                });
                marks.push(events.collect::<Res<_>>()?);
            }
        }
        Ok(Self { cards, marks })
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
        self.advance(rows, tokens, given, logits, tap, false)
    }

    /// Run the next token of each of `sequences`, at most
    /// [`NemoPass::TOGETHER`], and leave their logits, a row each in the same
    /// order.
    pub fn run_together(&mut self, sequences: &mut [&mut NemoSequence], tokens: &[u32]) -> Res<()> {
        let each = [1; NemoPass::TOGETHER];
        let each = each.get(..sequences.len());
        let each = each.ok_or_else(|| err(format!("{} sequences together", sequences.len())))?;
        let rows = Rows { sequences, each };
        self.advance(rows, tokens, &[], tokens.len(), None, false)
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
            || tokens.len() > GEMV_MAX_ROWS
            || sequences.len() != each.len()
        {
            return Err(err("a pass that keeps no rows' states"));
        }
        let rows = Rows { sequences, each };
        self.advance(rows, tokens, &[], tokens.len(), None, true)
    }

    fn advance(
        &mut self,
        rows: Rows<'_, '_>,
        tokens: &[u32],
        given: &[Given<'_>],
        logits: usize,
        mut tap: Option<Tap<'_>>,
        keep: bool,
    ) -> Res<()> {
        for (i, card) in self.cards.iter_mut().enumerate() {
            bind(card)?;
            let turns = rows.sequences.iter_mut().zip(rows.each);
            let turns = turns.map(|(sequence, &rows)| Turn {
                state: &mut sequence.parts[i],
                rows,
            });
            let mut turns: SmallVec<[Turn<'_>; GEMV_MAX_ROWS]> = turns.collect();
            let tap = tap.as_mut().map(|tap| &mut **tap as Tap<'_>);
            let (stream, model) = (&card.stream, &card.model);
            (card.pass).advance(stream, model, &mut turns, tokens, given, logits, tap, keep)?;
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
    pub fn greedy(&mut self, rows: usize) -> Res<Vec<i32>> {
        let NemoCard {
            stream,
            model,
            pass,
        } = self.last_mut();
        pass.greedy(stream, model, rows)
    }

    /// Row `row` of the logits the last pass left.
    pub fn logits(&self, row: usize, into: &mut [f32]) -> Res<()> {
        let NemoCard { stream, pass, .. } = self.last();
        let at = row * self.vocab();
        Cuda::copy_to_host(stream, &pass.logits(stream), at, into).map_err(err)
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
    /// with layer `l`.
    pub fn selected(&self, l: usize) -> Res<Vec<i32>> {
        let NemoCard { stream, pass, .. } = &self.cards[self.card_of(l)?.0];
        Cuda::download(stream, pass.selected()).map_err(err)
    }

    /// The card with layer `l`, and which of its own that is.
    fn card_of(&self, l: usize) -> Res<(usize, usize)> {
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
        let (card, state) = (self.last_mut(), sequence.last_mut());
        bind(card)?;
        (card.pass).draft(&card.stream, &card.model, mtp, state, tokens, more, drafted)
    }

    /// [`NemoPass::draft_together`].
    pub fn draft_together(
        &mut self,
        mtp: &NemoMtp,
        sequences: &mut [&mut NemoSequence],
        tokens: &[&[u32]],
    ) -> Res<SmallVec<[(u32, f32); DRAFTED_TOGETHER]>> {
        let card = self.last_mut();
        bind(card)?;
        let states = sequences.iter_mut().map(|s| s.last_mut());
        let mut states: SmallVec<[_; DRAFTED_TOGETHER]> = states.collect();
        (card.pass).draft_together(&card.stream, &card.model, mtp, &mut states, tokens)
    }
}

/// Make `card`'s context the thread's: what goes straight to the driver or to
/// its libraries is submitted in whichever that is.
fn bind(card: &NemoCard) -> Res<()> {
    card.stream.context().bind_to_thread().map_err(err)
}
