//! One model on several cards: the ways of dividing it, and which layers go
//! where when it is divided by layer.

use core::ops::Range;

/// How the model lies on the cards of one worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SplitMode {
    /// Whole on one card; every further card is a further copy.
    #[default]
    None,
    /// Each card has some of the layers, and hands its hidden states on to
    /// the next.
    Layer,
    /// Every card has a part of each layer, and they sum what they make of
    /// it.
    Tensor,
}

impl SplitMode {
    pub const ALL: [Self; 3] = [Self::None, Self::Layer, Self::Tensor];

    /// What the command line calls it, as llama.cpp's does.
    pub const fn flag(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Layer => "layer",
            Self::Tensor => "tensor",
        }
    }

    /// Whether one copy of the model is on several cards.
    pub const fn is_split(self) -> bool {
        !matches!(self, Self::None)
    }
}

impl core::str::FromStr for SplitMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|mode| mode.flag() == s)
            .ok_or_else(|| format!("unknown split mode `{s}`"))
    }
}

impl core::fmt::Display for SplitMode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.flag())
    }
}

/// The ways one model can be split on one backend. Whole on a card is not
/// among them: every model takes that.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitModes {
    pub layer: bool,
    pub tensor: bool,
}

impl SplitModes {
    pub const NONE: Self = Self {
        layer: false,
        tensor: false,
    };
    pub const BOTH: Self = Self {
        layer: true,
        tensor: true,
    };

    /// Whether `mode` is one of them, or no split at all.
    pub const fn take(self, mode: SplitMode) -> bool {
        match mode {
            SplitMode::None => true,
            SplitMode::Layer => self.layer,
            SplitMode::Tensor => self.tensor,
        }
    }

    /// Whether there is any.
    pub const fn any(self) -> bool {
        self.layer || self.tensor
    }
}

/// Cards that may share one copy of a model.
pub const MAX_CARDS: usize = 8;

/// What the parts of a model take of a card, in bytes.
#[derive(Debug, Clone, Copy)]
pub struct LayerCosts<'a> {
    /// Each layer: its weights, and its caches over every position the
    /// worker holds.
    pub layers: &'a [u64],
    /// What the first card has beside its layers: the embedding.
    pub first: u64,
    /// What the last has: the head.
    pub last: u64,
}

impl LayerCosts<'_> {
    /// What card `card` of `cards` takes with the layers `range`.
    pub fn card(&self, card: usize, cards: usize, range: Range<usize>) -> u64 {
        let ends = [(0, self.first), (cards - 1, self.last)];
        let own = ends.iter().filter(|(at, _)| *at == card);
        self.layers[range].iter().sum::<u64>() + own.map(|(_, bytes)| bytes).sum::<u64>()
    }
}

/// The layers of each card, in order: contiguous ranges that leave the card
/// with the least room as much of it as can be. `capacities` is each card's
/// memory; cards alike may be given as equal numbers, whatever those are.
///
/// Every card has a layer, as long as there are enough. Of divisions that
/// are equally good, the one whose earlier cards have fewer layers is taken:
/// they are the ones that hold passes for the next.
///
/// # Panics
/// If there are no cards.
pub fn assign_layers(costs: LayerCosts<'_>, capacities: &[u64]) -> Vec<Range<usize>> {
    let cards = capacities.len();
    // How much more than its memory a card is asked for: the most negative
    // is the one with the most room.
    divide(costs.layers.len(), cards, |card, range| {
        costs.card(card, cards, range) as i128 - capacities[card] as i128
    })
}

/// The same for a prompt's speed: a pass follows the one before it by what
/// the slowest card takes, so the cards have as equal a number of layers as
/// leaves each of them `spare` bytes. [`assign_layers`]'s if none does.
///
/// # Panics
/// If there are no cards.
pub fn pace_layers(costs: LayerCosts<'_>, capacities: &[u64], spare: u64) -> Vec<Range<usize>> {
    let cards = capacities.len();
    let fits = |card: usize, range: Range<usize>| {
        costs.card(card, cards, range) + spare <= capacities[card]
    };
    let ranges = divide(costs.layers.len(), cards, |card, range| {
        let count = range.len() as i128;
        // More than any number of layers.
        count + if fits(card, range) { 0 } else { 1 << 32 }
    });
    match ranges.iter().cloned().enumerate().all(|(c, r)| fits(c, r)) {
        true => ranges,
        false => assign_layers(costs, capacities),
    }
}

/// `layers` layers over `cards` cards in contiguous ranges, by the least of
/// what `load` says of the most loaded card.
fn divide(
    layers: usize,
    cards: usize,
    load: impl Fn(usize, Range<usize>) -> i128,
) -> Vec<Range<usize>> {
    assert!(cards > 0, "layers need a card to be on");
    let least = usize::from(layers >= cards);
    // `best[end]`: the most loaded of the cards so far, holding the layers
    // before `end`, and where the last of them begins.
    let mut best: Vec<Option<i128>> = vec![None; layers + 1];
    best[0] = Some(i128::MIN);
    let mut begins = vec![vec![0usize; layers + 1]; cards];
    for (card, begins) in begins.iter_mut().enumerate() {
        let mut next = vec![None; layers + 1];
        for end in least..=layers {
            for (begin, before) in best[..=end - least].iter().enumerate() {
                let Some(before) = *before else { continue };
                let fullest = before.max(load(card, begin..end));
                if next[end].is_none_or(|other| fullest < other) {
                    next[end] = Some(fullest);
                    begins[end] = begin;
                }
            }
        }
        best = next;
    }
    let mut ranges = Vec::with_capacity(cards);
    let mut end = layers;
    for card in (0..cards).rev() {
        let begin = begins[card][end];
        ranges.push(begin..end);
        end = begin;
    }
    ranges.reverse();
    ranges
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn assigned(layers: &[u64], first: u64, last: u64, cards: &[u64]) -> Vec<Range<usize>> {
        let costs = LayerCosts {
            layers,
            first,
            last,
        };
        let ranges = assign_layers(costs, cards);
        assert_eq!(ranges.len(), cards.len());
        assert_eq!(ranges[0].start, 0);
        assert_eq!(ranges[cards.len() - 1].end, layers.len());
        assert!(ranges.windows(2).all(|w| w[0].end == w[1].start));
        ranges
    }

    #[test]
    fn equal_layers_are_shared_equally() {
        assert_eq!(assigned(&[5; 42], 0, 0, &[48; 2]), [0..21, 21..42]);
        assert_eq!(assigned(&[5; 42], 0, 0, &[48; 3]), [0..14, 14..28, 28..42]);
        assert_eq!(assigned(&[5; 7], 0, 0, &[48])[0], 0..7);
    }

    #[test]
    fn the_ends_count() {
        // A head worth four layers.
        assert_eq!(assigned(&[1; 20], 0, 4, &[48; 2]), [0..12, 12..20]);
        assert_eq!(assigned(&[1; 20], 4, 0, &[48; 2]), [0..8, 8..20]);
        // One card has both.
        assert_eq!(assigned(&[1; 20], 4, 4, &[48])[0], 0..20);
    }

    /// Leading dense layers are smaller than the routed ones behind them.
    #[test]
    fn uneven_layers_are_weighed_and_not_counted() {
        let mut layers = vec![GIB; 4];
        layers.extend([2 * GIB; 8]);
        assert_eq!(assigned(&layers, 0, 0, &[48 * GIB; 2]), [0..7, 7..12]);
    }

    #[test]
    fn a_smaller_card_has_fewer() {
        assert_eq!(
            assigned(&[GIB; 40], 0, 0, &[24 * GIB, 48 * GIB]),
            [0..8, 8..40]
        );
    }

    #[test]
    fn it_is_the_best_there_is() {
        // Against every division of twelve layers over three cards.
        let layers = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8];
        let (first, last, cards) = (7, 2, [30, 26, 28]);
        let costs = LayerCosts {
            layers: &layers,
            first,
            last,
        };
        let fullest = |ranges: &[Range<usize>]| {
            let over = |(card, range): (usize, &Range<usize>)| {
                costs.card(card, 3, range.clone()) as i64 - cards[card] as i64
            };
            ranges.iter().enumerate().map(over).max().unwrap()
        };
        let mut least = i64::MAX;
        for a in 1..11 {
            for b in a + 1..12 {
                least = least.min(fullest(&[0..a, a..b, b..12]));
            }
        }
        assert_eq!(fullest(&assigned(&layers, first, last, &cards)), least);
    }

    #[test]
    fn as_many_layers_a_card_as_memory_lets_it() {
        // The later layers are the larger.
        let layers: Vec<u64> = (0..42).map(|l| if l < 20 { 4 } else { 6 }).collect();
        let costs = LayerCosts {
            layers: &layers,
            first: 0,
            last: 2,
        };
        assert_eq!(assign_layers(costs, &[160; 2]), [0..24, 24..42]);
        let of = |capacity| pace_layers(costs, &[capacity; 2], 10);
        // Twenty-one each need 128 and the spare on the second.
        assert_eq!(of(160), [0..21, 21..42]);
        assert_eq!(of(138), [0..21, 21..42]);
        assert_eq!(of(137), [0..22, 22..42]);
        // With no room for the spare it is what fills them least.
        assert_eq!(of(116), [0..24, 24..42]);
    }

    #[test]
    fn every_card_has_a_layer_if_there_are_enough() {
        // The last card is full of the head, and still takes one.
        let ranges = assigned(&[1, 1, 1, 1], 0, 100, &[48; 3]);
        assert!(ranges.iter().all(|r| !r.is_empty()));
        let ranges = assigned(&[1, 1], 0, 0, &[48; 3]);
        assert_eq!(ranges.iter().map(ExactSizeIterator::len).sum::<usize>(), 2);
    }

    #[test]
    fn a_mode_is_spelled_as_the_command_line_spells_it() {
        for mode in SplitMode::ALL {
            assert_eq!(mode.to_string().parse(), Ok(mode));
        }
        assert!("row".parse::<SplitMode>().is_err());
        assert!(SplitModes::NONE.take(SplitMode::None) && !SplitModes::NONE.take(SplitMode::Layer));
        assert!(SplitModes::BOTH.take(SplitMode::Tensor) && !SplitModes::NONE.any());
    }
}
