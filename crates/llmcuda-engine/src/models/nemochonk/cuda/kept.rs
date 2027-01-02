//! Dense matrices kept in binary16 beside their blocks.
//!
//! The library contracts a wide pass's rows with binary16, and a matrix of
//! blocks is turned into that before each product. A card with memory left
//! over keeps what comes of it. Narrow passes go on reading the blocks, which
//! have fewer bytes.
//!
//! They are had in what nobody has asked for, and are the first to go when
//! somebody does. A server leaves what its slots were planned for
//! ([`NemoCards::keep_spare`]), and that is not all they may come to: a
//! request may have more of the context than its share, those beside it get
//! caches of a whole share each, and one that resumes a longer sequence has
//! that one's. So before the cards are asked for more than was planned the
//! matrices make way for it ([`NemoCards::make_way`]), on each card as many as
//! that one is short of. They are not had back before the server starts again,
//! so none goes for a request that would be refused all the same.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_model::KvCacheType;
use smallvec::SmallVec;

use super::cards::{NemoCard, NemoCards};
use super::model::{Layer, Mixer, NemoModel};
use super::state::NemoState;
use super::sums::half_of;
use super::weights::{Matrix, by_library, to_half};
use super::{Res, err};
use crate::device::cuda::library::MIN_ROWS;
use crate::device::room::{ROUNDING, has_free};

/// Whether an attention's matrices go through the library in the widest pass,
/// of `width` rows. Two cards that each have a `half` of every layer both have
/// the caches, and each attends with its own rows.
fn attends(width: usize, half: Option<usize>) -> bool {
    let rows = half.map_or(width, |half| half_of(width, half == 1).len());
    rows >= MIN_ROWS
}

impl Layer {
    /// The matrices whose rows a wide pass contracts with through the library,
    /// those of an attention if it `attends` with enough of them.
    fn dense(&self, attends: bool) -> impl Iterator<Item = &Matrix> {
        let mixer: [Option<&Matrix>; 5] = match &self.mixer {
            Mixer::Recurrent(w) => [&w.k, &w.v, &w.q, &w.gate, &w.out].map(Some),
            Mixer::Attention(w) if attends => [Some(&w.q), Some(&w.out), None, None, None],
            Mixer::Attention(_) => [None; 5],
        };
        let ffn = self.ffn.iter().flat_map(|f| [&f.up, &f.down]);
        let experts = self.experts().into_iter();
        let experts = experts.flat_map(|e| [&e.narrow, &e.widen]);
        mixer.into_iter().flatten().chain(ffn).chain(experts)
    }

    /// All that [`Self::dense`] may name, in the same order.
    fn dense_mut(&mut self) -> SmallVec<[&mut Matrix; 9]> {
        let mut all = SmallVec::new();
        match &mut self.mixer {
            Mixer::Recurrent(w) => {
                let w = &mut **w;
                all.extend([&mut w.k, &mut w.v, &mut w.q, &mut w.gate, &mut w.out]);
            }
            Mixer::Attention(w) => {
                let w = &mut **w;
                all.extend([&mut w.q, &mut w.out]);
            }
        }
        if let Some(f) = &mut self.ffn {
            all.extend([&mut f.up, &mut f.down]);
            let experts = f.experts.iter_mut();
            all.extend(experts.flat_map(|e| [&mut e.narrow, &mut e.widen]));
        }
        all
    }
}

impl NemoModel {
    /// Keep matrices in binary16 too, one after another for as long as there
    /// is `room` for them: the bytes it took. Those alone that a pass of up to
    /// `width` rows can have through the library.
    fn keep_halves(&self, stream: &Arc<CudaStream>, width: usize, room: usize) -> Res<usize> {
        let attends = attends(width, self.half);
        let mut taken = 0;
        for w in self.layers.iter().flat_map(|layer| layer.dense(attends)) {
            let blocks = w.format.blocks(self);
            let (Some(blocks), Some(_)) = (blocks, by_library((w.rows, w.k))) else {
                continue;
            };
            let bytes = size_of::<u16>() * w.rows * w.k;
            if w.kept.get().is_some() || taken + bytes > room {
                continue;
            }
            let mut kept = Cuda::alloc_zeros::<u16>(stream, w.rows * w.k).map_err(err)?;
            let shape = (w.rows, w.k);
            to_half(stream, self, blocks, 0..w.rows, &mut kept, shape).map_err(err)?;
            // Just seen to be empty, by the only one who fills it.
            let _ = w.kept.set(kept);
            taken += bytes;
        }
        Ok(taken)
    }

    /// Bytes of the matrices that are kept in binary16.
    fn kept_bytes(&self) -> usize {
        let dense = self.layers.iter().flat_map(|layer| layer.dense(true));
        let kept = dense.filter_map(|w| w.kept.get());
        kept.map(|kept| size_of::<u16>() * kept.len()).sum()
    }

    /// Give matrices that are kept back to the card, the last first, until
    /// `bytes` of them have gone or none is left: what that comes to. Nothing
    /// that reads them may be under way.
    fn drop_halves(&mut self, bytes: usize) -> usize {
        let layers = self.layers.iter_mut().rev();
        let mut given = 0;
        for w in layers.flat_map(|layer| layer.dense_mut().into_iter().rev()) {
            if given >= bytes {
                break;
            }
            given += size_of::<u16>() * w.kept.take().map_or(0, |kept| kept.len());
        }
        given
    }
}

/// Memory of a card that is left to whatever else may want some.
const LEFT: usize = 2 << 30;

/// How much of that is to be there still beside what a request asks for that
/// no slot was planned for.
const BESIDE: usize = LEFT / 2;

/// Matrices make way by so much at a time, and the card is asked again.
const AT_A_TIME: usize = 1 << 30;

impl NemoCard {
    /// Whether it has `bytes` for a request, and [`BESIDE`].
    fn has_room(&self, bytes: usize) -> Res<bool> {
        let wanted = bytes.saturating_add(BESIDE);
        let memory = Cuda::memory_info(Cuda::stream_device(&self.stream)).map_err(err)?;
        // The driver counts what the allocator holds on to as used, so its
        // word is taken for enough and not for too little.
        Ok(memory.free as usize >= wanted || has_free::<Cuda>(&self.stream, wanted))
    }
}

impl NemoCards {
    /// The device bytes of a sequence ([`Self::sequence`]) on each card.
    pub fn sequence_bytes(&self, capacity: usize, cache: KvCacheType, drafted: bool) -> Vec<usize> {
        let last = self.cards.len() - 1;
        let cards = self.cards.iter().enumerate();
        cards
            .map(|(i, card)| {
                NemoState::bytes_for(&card.model, capacity, cache, drafted && i == last)
            })
            .collect()
    }

    /// [`Self::keep_halves`] in what the cards have free, but for `later`
    /// bytes on each that the slots are planned to ask for, and [`LEFT`].
    pub(super) fn keep_spare(&self, later: impl IntoIterator<Item = usize>) -> Res<()> {
        let room = self.cards.iter().zip(later).map(|(card, later)| {
            let memory = Cuda::memory_info(Cuda::stream_device(&card.stream)).map_err(err)?;
            Ok((memory.free as usize).saturating_sub(later + LEFT))
        });
        self.keep_halves(&room.collect::<Res<Vec<_>>>()?)?;
        Ok(())
    }

    /// Keep matrices in binary16 beside their blocks, each card as many as
    /// there is `room` for on it: the bytes that takes. None where the passes
    /// are too narrow for the library, which alone reads them.
    pub fn keep_halves(&self, room: &[usize]) -> Res<Vec<usize>> {
        let cards = self.cards.iter().zip(room);
        cards
            .map(|(card, &room)| {
                if card.pass.library.is_none() {
                    return Ok(0);
                }
                card.stream.context().bind_to_thread().map_err(err)?;
                (card.model).keep_halves(&card.stream, card.pass.width(), room)
            })
            .collect()
    }

    /// Bytes of the matrices that each card keeps in binary16.
    pub fn kept_bytes(&self) -> Vec<usize> {
        let cards = self.cards.iter();
        cards.map(|card| card.model.kept_bytes()).collect()
    }

    /// Give matrices that are kept back to the cards, the last of each first,
    /// until as many `bytes` of a card's have gone or it has none left: what
    /// that comes to. Their products turn the blocks into binary16 each time
    /// again, to the same bits.
    pub fn drop_halves(&mut self, bytes: &[usize]) -> Res<Vec<usize>> {
        // None is dropped that a pass under way still reads. That is every
        // card's to say before the first is: one that divides its layers with
        // another is not through before that one is.
        for card in &self.cards {
            Cuda::synchronize_device(Cuda::stream_device(&card.stream)).map_err(err)?;
        }
        let cards = self.cards.iter_mut().zip(bytes);
        cards
            .map(|(card, &bytes)| {
                card.stream.context().bind_to_thread().map_err(err)?;
                Ok(card.model.drop_halves(bytes))
            })
            .collect()
    }

    /// Whether card `card` would give out `bytes` more for a sequence as it
    /// stands, or with the matrices gone that it keeps: no sequence goes for
    /// one of those.
    pub(super) fn has_free(&self, card: usize, bytes: usize) -> bool {
        let card = &self.cards[card];
        let bytes = bytes.saturating_add(ROUNDING);
        let bytes = bytes.saturating_sub(card.model.kept_bytes());
        has_free::<Cuda>(&card.stream, bytes)
    }

    /// Have the matrices that are kept make way for a sequence of up to
    /// `capacity` positions ([`Self::sequence`]): dropped until each card has
    /// its part of that and 1 GiB beside it, or none left to drop.
    ///
    /// `false` if a card, whichever, would not have its part with all of them
    /// gone either. None has gone then, from any.
    pub fn make_way(&mut self, capacity: usize, cache: KvCacheType, drafted: bool) -> Res<bool> {
        if self.kept_bytes().iter().all(|&kept| kept == 0) {
            // Nothing is lost by trying.
            return Ok(true);
        }
        let wanted = self.sequence_bytes(capacity, cache, drafted);
        let short = |cards: &Self| -> Res<Vec<bool>> {
            let cards = cards.cards.iter().zip(&wanted);
            cards
                .map(|(card, &bytes)| Ok(!card.has_room(bytes)?))
                .collect()
        };
        let mut are_short = short(self)?;
        if !are_short.contains(&true) {
            return Ok(true);
        }
        let mut each = wanted.iter().enumerate();
        if !each.all(|(card, &bytes)| self.has_free(card, bytes)) {
            return Ok(false);
        }
        let mut gone = vec![0; self.cards.len()];
        loop {
            let cards = are_short.iter().zip(self.kept_bytes());
            let some = cards.map(|(&short, kept)| if short { AT_A_TIME.min(kept) } else { 0 });
            let some: Vec<usize> = some.collect();
            if some.iter().all(|&bytes| bytes == 0) {
                break;
            }
            for (gone, more) in gone.iter_mut().zip(self.drop_halves(&some)?) {
                *gone += more;
            }
            are_short = short(self)?;
        }
        if gone.iter().any(|&bytes| bytes > 0) {
            let mib = |bytes: Vec<usize>| -> String {
                let each: Vec<_> = bytes.iter().map(|b| (b >> 20).to_string()).collect();
                each.join(" + ")
            };
            tracing::info!(
                "nemochonk: {} MiB of dense weights kept in binary16 made way for a request of \
                 {capacity} positions, {} are left",
                mib(gone),
                mib(self.kept_bytes()),
            );
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::{MIN_ROWS, attends};

    /// As wide as a pass is for the library is not enough where each card has
    /// half of its rows, and of an odd number the second has one fewer.
    #[test]
    fn an_attention_s_matrices_are_kept_for_as_many_rows_as_a_card_has() {
        for (width, kept) in [
            (MIN_ROWS - 1, [false, false, false]),
            (MIN_ROWS, [true, false, false]),
            (1022, [true, false, false]),
            (1023, [true, true, false]),
            (1024, [true, true, true]),
            (2048, [true, true, true]),
        ] {
            let got = [None, Some(0), Some(1)].map(|half| attends(width, half));
            assert_eq!(got, kept, "{width} rows: alone, the first and the second");
        }
    }
}
