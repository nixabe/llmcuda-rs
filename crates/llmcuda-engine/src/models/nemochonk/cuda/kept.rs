//! Dense matrices kept in binary16 beside their blocks.
//!
//! The library contracts a wide pass's rows with binary16, and a matrix of
//! blocks is turned into that before each product. A card with memory left
//! over keeps what comes of it. Narrow passes go on reading the blocks, which
//! have fewer bytes.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_model::KvCacheType;

use super::cards::NemoCards;
use super::model::{Layer, Mixer, NemoModel};
use super::state::NemoState;
use super::weights::{Matrix, by_library, to_half};
use super::{Res, err};
use crate::device::cuda::library::MIN_ROWS;

/// Whether an attention's matrices go through the library in the widest pass,
/// of `width` rows. Of two cards with `halves` of the layers, which both have
/// the caches, each attends with half of them.
const fn attends(width: usize, halves: bool) -> bool {
    let rows = if halves { width.div_ceil(2) } else { width };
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
}

impl NemoModel {
    /// Keep matrices in binary16 too, one after another for as long as there
    /// is `room` for them: the bytes it took. Those alone that a pass of up to
    /// `width` rows can have through the library.
    fn keep_halves(&self, stream: &Arc<CudaStream>, width: usize, room: usize) -> Res<usize> {
        let attends = attends(width, self.half.is_some());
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
}

/// Memory of a card that is left to whatever else may want some.
const LEFT: usize = 2 << 30;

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
    /// bytes on each that are still to be asked for, and [`LEFT`].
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
}

#[cfg(test)]
mod tests {
    use super::{MIN_ROWS, attends};

    /// As wide as a pass is for the library is not enough where each card has
    /// half of its rows.
    #[test]
    fn an_attention_s_matrices_are_kept_for_as_many_rows_as_it_has() {
        for (width, one, two) in [
            (MIN_ROWS - 1, false, false),
            (MIN_ROWS, true, false),
            (2 * MIN_ROWS - 2, true, false),
            (2 * MIN_ROWS - 1, true, true),
            (2 * MIN_ROWS, true, true),
        ] {
            let got = [false, true].map(|halves| attends(width, halves));
            assert_eq!(got, [one, two], "{width} rows");
        }
    }
}
