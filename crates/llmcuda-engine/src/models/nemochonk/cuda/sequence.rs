//! One sequence over the model's cards: what each keeps of it, moved on,
//! saved and put back together.

use llmcuda_model::KvCacheType;
use smallvec::SmallVec;

use super::cards::NemoCards;
use super::state::{NemoCheckpoint, NemoState};
use super::{NemoError, Res};
use crate::cache::buffer::Home;
use crate::cache::residents::Footprint;
use crate::cache::{Saved, SequenceSave};

/// Its state on each card, in the order of the layers.
pub struct NemoSequence {
    /// All at one position but while a pass goes through the cards.
    pub(super) parts: SmallVec<[NemoState; 2]>,
}

/// What resuming one at a position needs of every card, there and not on the
/// others.
pub struct NemoSave {
    parts: SmallVec<[NemoCheckpoint; 2]>,
}

impl NemoSequence {
    pub(super) fn new(
        cards: &NemoCards,
        capacity: usize,
        cache: KvCacheType,
        drafted: bool,
    ) -> Res<Self> {
        let last = cards.all().len() - 1;
        let part = |(i, card): (usize, &super::cards::NemoCard)| {
            let state = NemoState::new(&card.stream, &card.model, capacity, cache)?;
            match drafted && i == last {
                true => state.drafted(&card.stream, &card.model),
                false => Ok(state),
            }
        };
        Ok(Self {
            parts: cards
                .all()
                .iter()
                .enumerate()
                .map(part)
                .collect::<Res<_>>()?,
        })
    }

    /// The part an MTP block reads.
    pub(super) fn last_mut(&mut self) -> &mut NemoState {
        self.parts.last_mut().expect("a model is on some card")
    }

    /// Positions consumed.
    pub fn position(&self) -> usize {
        self.parts[0].position()
    }

    /// The last of them that an MTP block has still to read.
    pub fn unread(&self) -> usize {
        self.parts.last().map_or(0, NemoState::unread)
    }

    /// The most positions this sequence holds.
    pub fn capacity(&self) -> usize {
        self.parts[0].capacity()
    }

    /// Device bytes held, on all cards together.
    pub fn bytes(&self) -> usize {
        self.parts.iter().map(NemoState::bytes).sum()
    }

    /// Copy what resuming here needs into `into`.
    pub fn save(&self, cards: &NemoCards, into: &mut NemoSave) -> Res<()> {
        let parts = self.parts.iter().zip(&mut into.parts).zip(cards.all());
        for ((part, into), card) in parts {
            part.save(&card.stream, into)?;
        }
        Ok(())
    }

    /// Go to the position `from` was saved at, from this state or one that
    /// held the same tokens up to there.
    pub fn restore(&mut self, cards: &NemoCards, from: &NemoSave) -> Res<()> {
        let parts = self.parts.iter_mut().zip(&from.parts).zip(cards.all());
        for ((part, from), card) in parts {
            part.restore(&card.stream, from)?;
        }
        Ok(())
    }

    /// Start over at position zero.
    pub fn reset(&mut self, cards: &NemoCards) -> Res<()> {
        let mut parts = self.parts.iter_mut().zip(cards.all());
        parts.try_for_each(|(part, card)| part.reset(&card.stream))
    }
}

impl NemoSave {
    /// Room for one position of a sequence on `cards`, `drafted` for or not.
    pub fn new(cards: &NemoCards, home: Home, drafted: bool) -> Res<Self> {
        let count = cards.all().len();
        let part = |(i, card): (usize, &super::cards::NemoCard)| {
            let drafted = drafted && i + 1 == count;
            NemoCheckpoint::new(&card.stream, &card.model, home.over(count), drafted)
        };
        Ok(Self {
            parts: cards
                .all()
                .iter()
                .enumerate()
                .map(part)
                .collect::<Res<_>>()?,
        })
    }

    /// Bytes of one, on all cards together.
    pub fn bytes(cards: &NemoCards, drafted: bool) -> u64 {
        let last = cards.all().len() - 1;
        let parts = cards.all().iter().enumerate();
        let part = parts.map(|(i, card)| NemoCheckpoint::bytes(&card.model, drafted && i == last));
        part.sum()
    }
}

/// What the card with the most of it has, for a question every card has to
/// answer: whether there is room.
impl Footprint for NemoSequence {
    fn per_position(&self) -> usize {
        let parts = self.parts.iter().map(Footprint::per_position);
        parts.max().unwrap_or(0)
    }

    fn besides(&self) -> usize {
        self.parts.iter().map(Footprint::besides).max().unwrap_or(0)
    }
}

impl SequenceSave for NemoSequence {
    type With<'a> = &'a NemoCards;
    type Saved = NemoSave;
    type Error = NemoError;

    fn position(&self) -> usize {
        Self::position(self)
    }

    fn max_seq(&self) -> usize {
        self.capacity()
    }

    fn save(&self, cards: &NemoCards, into: &mut NemoSave) -> Res<()> {
        Self::save(self, cards, into)
    }

    fn restore(&mut self, cards: &NemoCards, from: &NemoSave) -> Res<()> {
        Self::restore(self, cards, from)
    }

    /// Only to where it stands: the recurrence keeps no earlier position.
    fn go_back(&mut self, _: &NemoCards, position: usize) -> Res<()> {
        match position == self.position() {
            true => Ok(()),
            false => Err(super::err(
                "a recurrent state cannot go back without a checkpoint",
            )),
        }
    }
}

impl Saved for NemoSave {
    fn position(&self) -> usize {
        self.parts[0].position()
    }
}
