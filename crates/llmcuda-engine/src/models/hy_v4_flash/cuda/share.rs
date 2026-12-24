//! What one card holds of the model.

use std::ops::Range;

use llmcuda_model::SplitMode;

/// Rows and columns are divided in runs of this many: a superblock of the
/// routed experts' formats, and one query head.
const UNIT: usize = 256;

/// One card's part: some of the layers whole, or a part of every layer.
///
/// A part of a layer is a run of its query heads, a run of the inner width
/// of its feed-forward blocks, and a run of the vocabulary. What those are
/// computed from and what they add up to — the streams, the cache rows, the
/// routing — every card has whole.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Share {
    /// Its layers.
    pub layers: Range<usize>,
    /// Which part of each of them it has, of how many.
    pub part: usize,
    pub parts: usize,
}

impl Share {
    /// The share of card `rank`, of the split by `mode` whose layers are
    /// `ranges`, a range a card.
    pub fn new(mode: SplitMode, rank: usize, ranges: &[Range<usize>]) -> Self {
        let layers = ranges[rank].clone();
        match mode {
            SplitMode::Tensor => Self {
                layers,
                part: rank,
                parts: ranges.len(),
            },
            SplitMode::None | SplitMode::Layer => Self {
                layers,
                part: 0,
                parts: 1,
            },
        }
    }

    /// Every layer, whole.
    pub fn whole(layers: usize) -> Self {
        Self {
            layers: 0..layers,
            part: 0,
            parts: 1,
        }
    }

    /// Its run of `total`, in whole multiples of `unit`.
    fn run(&self, total: usize, unit: usize) -> Range<usize> {
        debug_assert!(total.is_multiple_of(unit), "{total} in runs of {unit}");
        let at = |part: usize| total / unit * part / self.parts * unit;
        at(self.part)..at(self.part + 1)
    }

    /// Its query heads of a layer's `heads`. An even count: the output
    /// projection's columns, 256 a head, are contracted 512 at a time.
    pub fn heads(&self, heads: usize) -> Range<usize> {
        self.run(heads, 2)
    }

    /// Its channels of a feed-forward block `width` wide.
    pub fn ff(&self, width: usize) -> Range<usize> {
        self.run(width, UNIT)
    }

    /// Its tokens of the vocabulary, for the head.
    pub fn vocab(&self, vocab: usize) -> Range<usize> {
        self.run(vocab, 8)
    }

    /// Whether every card has a part of each layer, whose sums they share.
    pub fn is_partial(&self) -> bool {
        self.parts > 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_cover_every_row_once() {
        for parts in 1..=4 {
            let ranges = vec![0..42; parts];
            let shares: Vec<_> = (0..parts)
                .map(|rank| Share::new(SplitMode::Tensor, rank, &ranges))
                .collect();
            type Cut = fn(&Share, usize) -> Range<usize>;
            let cuts: [(&str, usize, Cut); 3] = [
                ("heads", 64, Share::heads),
                ("ff", 13_824, Share::ff),
                ("vocab", 120_832, Share::vocab),
            ];
            for (what, total, cut) in cuts {
                let mut end = 0;
                for share in &shares {
                    let run = cut(share, total);
                    assert_eq!(run.start, end, "{what} over {parts}");
                    assert!(!run.is_empty());
                    end = run.end;
                }
                assert_eq!(end, total, "{what} over {parts}");
            }
        }
    }

    #[test]
    fn a_layer_split_has_its_layers_whole() {
        let share = Share::new(SplitMode::Layer, 1, &[0..24, 24..42]);
        assert_eq!((share.layers.clone(), share.is_partial()), (24..42, false));
        assert_eq!(share.heads(32), 0..32);
        assert_eq!(share.ff(1536), 0..1536);
    }
}
