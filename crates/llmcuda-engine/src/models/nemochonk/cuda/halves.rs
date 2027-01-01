//! Two cards with half of every layer each, a tensor split.
//!
//! A card has half of the recurrent heads, with their states, and half of the
//! inner width of every feed-forward block, the routed experts' too. The
//! streams, the router, the norms and all that attention keeps are on both.
//! So what a card makes of its half is a part of a sum, which the two add up
//! three times a layer: the mixer's output, the routed experts' and the
//! MLP's.
//!
//! The rows of a long pass are divided as well ([`Divided`]): a card has the
//! streams of its own, for which it adds up those sums, routes and attends,
//! and has from the other what the next products read of the rest. In a
//! shorter one both have every sum, to the bit, and need no more of each
//! other. Of an attention layer, whose caches both have, a wide pass's rows
//! are divided; a narrow pass's each does whole, for its products are small,
//! but for the positions they are to read, of which each looks through half
//! where there are many. The head and the MTP block are on the second card,
//! with the rest of their rows on the first where narrow passes are shared
//! ([`super::share`]).

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::nemo::GEMV_MAX_ROWS;
use llmcuda_gguf::GgufFile;
use smallvec::{SmallVec, smallvec};

use super::cards::{NemoCards, Rows, one_and_other};
use super::layer::{Phase, Run, Share, Then, Turn};
use super::model::NemoModel;
use super::pass::{Given, NemoPass, Wanted};
use super::sequence::NemoSequence;
use super::{Res, err};

/// One card's part in a layer.
struct Half<'a> {
    stream: &'a Arc<CudaStream>,
    model: &'a NemoModel,
    pass: &'a mut NemoPass,
    run: Run<'a>,
}

/// Run a layer on both cards. They take turns at being given its phases, and
/// what one waits for of the other's is given next.
fn layer(halves: &mut [Half<'_>], rows: usize) -> Res<()> {
    for phase in Phase::ALL {
        for half in &mut *halves {
            bind(half.stream)?;
            (half.pass).phase(half.stream, half.model, &mut half.run, rows, phase, None)?;
        }
    }
    Ok(())
}

fn bind(stream: &Arc<CudaStream>) -> Res<()> {
    stream.context().bind_to_thread().map_err(err)
}

impl NemoCards {
    /// The model in `file` over the devices of two streams, half of every
    /// layer on each: what each makes of its half they add up on the way.
    pub fn load_halves(
        streams: &[Arc<CudaStream>; 2],
        file: &GgufFile,
        width: usize,
        capacity: usize,
        drafts: bool,
    ) -> Res<Self> {
        let models = NemoModel::load_halves(streams, file)?;
        let cards = streams.iter().zip(models).map(|(stream, model)| {
            let mut pass = NemoPass::new(stream, &model, width, capacity)?;
            if drafts {
                pass = pass.with_drafts(stream, &model)?;
            }
            Ok((Arc::clone(stream), model, pass))
        });
        Self::new(cards.collect::<Res<_>>()?)
    }

    /// Whether two cards that have half of every layer each divide the rows of
    /// a long pass between them too, as they do unless told not to: for what
    /// compares the two.
    pub fn divide_rows(&mut self, divide: bool) {
        for card in &mut self.cards {
            if let Some(joint) = &mut card.pass.joint {
                joint.divides = divide;
            }
        }
    }

    /// A pass over the two cards.
    pub(super) fn advance_halves(
        &mut self,
        rows: Rows<'_, '_>,
        tokens: &[u32],
        given: &[Given<'_>],
        wanted: Wanted,
        keep: bool,
        shared: bool,
    ) -> Res<()> {
        let (count, logits) = (tokens.len(), wanted.logits());
        let mut turns: SmallVec<[SmallVec<[Turn<'_>; GEMV_MAX_ROWS]>; 2]> = SmallVec::new();
        turns.resize_with(self.cards.len(), SmallVec::new);
        for (sequence, &rows) in rows.sequences.iter_mut().zip(rows.each) {
            for (turns, state) in turns.iter_mut().zip(&mut sequence.parts) {
                turns.push(Turn { state, rows });
            }
        }
        for (card, turns) in self.cards.iter_mut().zip(&turns) {
            card.pass.open(&card.model, turns, tokens, logits)?;
        }
        // Both enter with the same rows, which are read once.
        let first = &mut self.cards[0];
        first.pass.embed(&first.model, tokens, given)?;
        let embeddings = core::mem::take(&mut first.pass.embeddings);
        let begun = self.cards.iter_mut().try_for_each(|card| {
            bind(&card.stream)?;
            let (stream, model) = (&card.stream, &card.model);
            card.pass.begin(stream, model, &embeddings, count)?;
            card.pass.enter(stream, model, 0, count, None)
        });
        self.cards[0].pass.embeddings = embeddings;
        begun?;
        let mut at = 0;
        for l in 0..self.first().model.layers.len() {
            let kept = keep.then_some(at);
            let halves = self.cards.iter_mut().zip(&mut turns);
            let halves = halves.map(|(card, turns)| Half {
                stream: &card.stream,
                model: &card.model,
                pass: &mut card.pass,
                run: Run::of_turns(&card.model, turns, l, kept, wanted),
            });
            let mut halves: SmallVec<[_; 2]> = halves.collect();
            at += halves[0].run.recurrent_floats();
            layer(&mut halves, count)?;
        }
        for (i, turns) in turns.iter_mut().enumerate() {
            let (card, other) = one_and_other(&mut self.cards, i);
            bind(&card.stream)?;
            let sharing = self.sharing.as_mut().filter(|_| shared);
            let mut aid = sharing
                .zip(other)
                .map(|(sharing, other)| sharing.aid(i, other, count));
            let (stream, model) = (&card.stream, &card.model);
            (card.pass).close(stream, model, turns, count, logits, aid.as_mut())?;
        }
        Ok(())
    }

    /// [`Self::layer_from`]. Both cards have to end with the same streams, or
    /// each with its own rows'.
    pub(super) fn halves_from(
        &mut self,
        sequence: &mut NemoSequence,
        l: usize,
        streams: &[f32],
        first: usize,
    ) -> Res<Vec<f32>> {
        let mut halves: SmallVec<[_; 2]> = SmallVec::new();
        let mut rows = 0;
        for (card, state) in self.cards.iter_mut().zip(&mut sequence.parts) {
            bind(&card.stream)?;
            let (stream, model, pass) = (&card.stream, &card.model, &mut card.pass);
            rows = pass.enter_from(stream, model, state, l, streams, first)?;
            let state = &mut state.layers[l];
            let run = Run::of(model, smallvec![Share { state, first, rows }], l, None);
            // No layer comes after it: what the next reads would stay on its
            // way between the cards.
            let run = Run {
                then: Then::Leave,
                ..run
            };
            halves.push(Half {
                stream,
                model,
                pass,
                run,
            });
        }
        layer(&mut halves, rows)?;
        let after = halves.iter().map(|half| {
            let mut after = vec![0.0; streams.len()];
            let h = half.pass.streams(half.stream);
            Cuda::copy_to_host(half.stream, &h, 0, &mut after).map_err(err)?;
            Ok(after)
        });
        let mut after = after.collect::<Res<Vec<_>>>()?;
        if let Some(divided) = halves[0].pass.divided(rows) {
            let own = divided.own().len() * (streams.len() / rows);
            let rest = after.pop().ok_or_else(|| err("no second card"))?;
            let mut all = after.pop().ok_or_else(|| err("no first card"))?;
            all[own..].copy_from_slice(&rest[own..]);
            return Ok(all);
        }
        match after.pop() {
            Some(second) if after.iter().all(|first| *first == second) => Ok(second),
            _ => Err(err(format!("after layer {l} the cards' streams differ"))),
        }
    }

    /// [`Self::selected`] of a wide pass of `rows`: each card has those of
    /// its own.
    pub(super) fn halves_selected(&self, rows: usize) -> Res<Vec<i32>> {
        let mut all = Vec::new();
        let divided = self.first().pass.divided(rows);
        let first = divided.map_or(rows.div_ceil(2), |divided| divided.own().len());
        for (card, own) in self.cards.iter().zip([first, rows - first]) {
            let selected = card.pass.selected();
            let from = all.len();
            all.resize(from + own * card.model.budget(), 0);
            Cuda::copy_to_host(&card.stream, selected, 0, &mut all[from..]).map_err(err)?;
        }
        Ok(all)
    }
}
