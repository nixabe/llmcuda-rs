//! How far a sequence has read, and how far back it can go in its rings.

use llmcuda_cuda::kernels::hy4::{self, open_ring_reaches};

/// Fewer rows than this taken back are a pass's drafts. The open pool's ring
/// has room for as many beside those of the next pass.
const FEW: usize = 8;

/// A sliding layer's ring has the last `ring` rows written, and a sparse
/// layer's the members of the last few pools, whichever text they were of. A
/// sequence that went back writes over the rows it left behind, one by one
/// as it goes on: so where it can go back to next depends on how far it has
/// got since, and, for a place before the last it went back to, on how far
/// any text ever got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Extent {
    position: usize,
    /// The furthest any pass has written.
    furthest: usize,
    /// Where the sequence last went back to by more than a pass's drafts, and
    /// the furthest it has written since. The rings held what `from` needs,
    /// and every row past it that is before `position` was written after.
    from: usize,
    since: usize,
    ring: usize,
}

impl Extent {
    /// Nothing read, over rings of `ring` rows.
    pub const fn new(ring: usize) -> Self {
        Self {
            position: 0,
            furthest: 0,
            from: 0,
            since: 0,
            ring,
        }
    }

    pub const fn position(&self) -> usize {
        self.position
    }

    /// `rows` more rows are written.
    pub fn advance(&mut self, rows: usize) {
        self.position += rows;
        self.since = self.since.max(self.position);
        self.furthest = self.furthest.max(self.position);
    }

    /// Everything up to `position` is there, by some other way than passes.
    pub fn assume(&mut self, position: usize) {
        *self = Self::new(self.ring);
        self.advance(position);
    }

    /// The rings were given back the window behind `position`, a whole number
    /// of pools. What is further back in them is what was.
    pub fn restored(&mut self, position: usize) {
        self.position = position;
        self.from = position;
        self.since = position;
        self.furthest = self.furthest.max(position);
    }

    /// Go back to `position`, or to the start of its pool where the rings
    /// have not its open pool's members. `false`, and nothing changed, where
    /// they have not the window before it either.
    pub fn back(&mut self, position: usize) -> bool {
        if position > self.position {
            return false;
        }
        let written = |to: usize| match to >= self.from {
            true => self.since,
            false => self.furthest,
        };
        let to = match open_ring_reaches(position, written(position)) {
            true => position,
            false => position / hy4::POOL * hy4::POOL,
        };
        if written(to) - to > self.ring - (hy4::WINDOW - 1) {
            return false;
        }
        self.position = to;
        // Drafts are taken back every few tokens. What is known from `from`
        // on stays true of a place after it, and is what a later request
        // that goes back to its prompt's end needs.
        if to < self.from || self.since - to >= FEW {
            self.from = to;
            self.since = to;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmcuda_cuda::kernels::hy4::{OPEN_RING, POOL, WINDOW};

    const RING: usize = 600;

    /// The rings themselves, each slot with the write that filled it, and
    /// which write each of the sequence's positions is.
    struct Rings {
        window: Vec<usize>,
        open: Vec<usize>,
        text: Vec<usize>,
        writes: usize,
        saved: Option<(usize, Vec<usize>)>,
    }

    impl Rings {
        fn new() -> Self {
            Self {
                window: vec![0; RING],
                open: vec![0; OPEN_RING],
                text: Vec::new(),
                writes: 0,
                saved: None,
            }
        }

        fn write(&mut self, rows: usize) {
            for _ in 0..rows {
                self.writes += 1;
                let at = self.text.len();
                self.window[at % RING] = self.writes;
                self.open[at % OPEN_RING] = self.writes;
                self.text.push(self.writes);
            }
        }

        /// Whether a pass from `at` reads the sequence's own rows.
        fn holds(&self, at: usize) -> bool {
            let window = at.saturating_sub(WINDOW - 1)..at;
            let open = at / POOL * POOL..at;
            window
                .clone()
                .all(|p| self.window[p % RING] == self.text[p])
                && open
                    .clone()
                    .all(|p| self.open[p % OPEN_RING] == self.text[p])
        }

        fn save(&mut self) {
            self.saved = Some((self.text.len(), self.text.clone()));
        }

        /// Put the saved window back, where the text still has it.
        fn restore(&mut self) -> Option<usize> {
            let (at, text) = self.saved.clone()?;
            if self.text.len() < at || self.text[..at] != text {
                return None;
            }
            self.text.truncate(at);
            for (p, &write) in text.iter().enumerate().skip(at.saturating_sub(WINDOW)) {
                self.window[p % RING] = write;
            }
            Some(at)
        }
    }

    /// Texts read, gone back in, saved and restored at random: wherever the
    /// extent says yes, the rings hold every row the next pass reads.
    #[test]
    fn a_place_gone_back_to_is_held() {
        let mut rng = llmcuda_kernels::rng::Xorshift64Star::new(71);
        let (mut near, mut far, mut refused) = (0, 0, 0);
        for _ in 0..200 {
            let (mut rings, mut extent) = (Rings::new(), Extent::new(RING));
            for _ in 0..200 {
                match rng.next_u32_below(8) {
                    0 => {
                        let rows = 1 + rng.next_u32_below(400) as usize;
                        rings.write(rows);
                        extent.advance(rows);
                    }
                    1 if extent.position().is_multiple_of(POOL) => rings.save(),
                    2 => {
                        if let Some(at) = rings.restore() {
                            extent.restored(at);
                        }
                    }
                    3 => {
                        let most = extent.position() + 2;
                        let to = rng.next_u32_below(most as u32) as usize;
                        match extent.back(to) {
                            true => far += 1,
                            false => refused += 1,
                        }
                    }
                    _ => {
                        // A pass of drafts, some of them taken back.
                        let rows = 1 + rng.next_u32_below(8) as usize;
                        rings.write(rows);
                        extent.advance(rows);
                        let kept = 1 + rng.next_u32_below(rows as u32) as usize;
                        let to = extent.position() - rows + kept;
                        assert!(extent.back(to), "to {to}: {extent:?}");
                        assert_eq!(extent.position(), to, "exactly there");
                        near += 1;
                    }
                }
                rings.text.truncate(extent.position());
                assert_eq!(rings.text.len(), extent.position());
                assert!(rings.holds(extent.position()), "{extent:?}");
            }
        }
        assert!(near > 1_000 && far > 100 && refused > 100);
    }

    /// The two that were wrong: a draft taken back in a sequence that had
    /// been longer, and a place before a checkpoint whose rows a longer text
    /// had written over.
    #[test]
    fn a_longer_past_is_remembered_and_does_not_get_in_the_way() {
        let mut extent = Extent::new(RING);
        extent.advance(80);
        assert!(extent.back(41));
        extent.advance(8);
        assert!(extent.back(43));
        assert_eq!(extent.position(), 43);

        let mut extent = Extent::new(RING);
        extent.advance(2_000);
        extent.restored(1_000);
        extent.advance(40);
        assert!(!extent.back(960));
        // Past the open pool's ring, to the start of the pool.
        assert!(extent.back(1_001));
        assert_eq!(extent.position(), 1_000);
    }

    /// A sequence that took over a longer one's rings and drafted goes back
    /// as far as one that did not draft.
    #[test]
    fn drafts_taken_back_leave_the_way_back_open() {
        let mut extent = Extent::new(RING);
        extent.advance(2_000);
        extent.restored(1_000);
        extent.advance(40);
        for _ in 0..10 {
            extent.advance(8);
            assert!(extent.back(extent.position() - 5));
        }
        assert_eq!(extent.position(), 1_070);
        assert!(extent.back(1_036));
        assert_eq!(extent.position(), 1_036);
    }
}
