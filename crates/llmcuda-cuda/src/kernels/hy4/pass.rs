//! What the rows of a launch are.

use std::ops::Range;

use super::{PICKS, POOL};

/// Consecutive positions of one sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    /// Which entry of every layer's slot table the sequence is.
    pub sequence: u32,
    /// Its length before the pass: the position of its first new row.
    pub start: u32,
    /// How many rows it brings.
    pub rows: u32,
}

/// Fewest rows of a sequence that a window layer reads out of the latent:
/// they pay for the 512 keys before them as well.
pub const RUN_ROWS: usize = 448;
/// Fewest rows of a sequence that a sparse layer of many pools picks for by
/// way of int8: the pools are read and written once for them.
pub(super) const SIFT_ROWS: usize = 64;
/// Most runs of a pass that are known as such, all that 2,048 rows have; its
/// others are taken for short ones.
const RUNS: usize = 32;

/// The pass rows of the segments that have [`SIFT_ROWS`] or more.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Runs {
    ends: [(usize, usize); RUNS],
    count: usize,
}

impl Runs {
    fn push(&mut self, run: Range<usize>) {
        if run.len() >= SIFT_ROWS && self.count < RUNS {
            self.ends[self.count] = (run.start, run.end);
            self.count += 1;
        }
    }

    /// Those of `least` rows or more, in order.
    pub fn of(&self, least: usize) -> impl Iterator<Item = Range<usize>> {
        let runs = self.ends[..self.count].iter().map(|r| r.0..r.1);
        runs.filter(move |r| r.len() >= least)
    }
}

/// A pass: the segments' rows end to end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pass {
    table: Vec<i32>,
    pub(super) runs: Runs,
    pools: usize,
    longest: usize,
}

impl Pass {
    /// The pass of `segments`, in the order the pass's inputs have their
    /// rows. A sequence appears once.
    pub fn new(segments: &[Segment]) -> Self {
        let mut table = Vec::new();
        let mut runs = Runs::default();
        let (mut pools, mut longest) = (0, 0);
        for s in segments {
            let first = table.len() / 4;
            let end = first + s.rows as usize;
            runs.push(first..end);
            for i in 0..s.rows {
                table.extend([
                    (s.start + i) as i32,
                    s.sequence as i32,
                    first as i32,
                    end as i32,
                ]);
            }
            if s.rows > 0 {
                pools = pools.max((s.start + s.rows - 1) as usize / POOL);
                longest = longest.max(s.rows as usize);
            }
        }
        Self {
            table,
            runs,
            pools,
            longest,
        }
    }

    /// Rows in it.
    pub fn rows(&self) -> usize {
        self.table.len() / 4
    }

    /// The device's table, `[rows][4]`: position, sequence, and the pass
    /// rows the sequence's own start at and end before.
    pub fn table(&self) -> &[i32] {
        &self.table
    }

    /// Most complete pools any row sees before its own.
    pub fn pools(&self) -> usize {
        self.pools
    }

    /// Whether any row sees more pools than it may read.
    pub fn selects(&self) -> bool {
        self.pools > PICKS
    }

    /// Most rows one sequence brings.
    pub fn longest(&self) -> usize {
        self.longest
    }
}
