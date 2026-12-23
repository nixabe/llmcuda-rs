//! What a decode step asks of a trained drafter, whichever it is.
//!
//! A drafted step is three moves: the drafter proposes tokens to follow
//! each sequence's last ([`Drafter::propose`]), the trunk runs over that
//! token and the drafts as one window of rows and chooses at each
//! ([`rows_kept`]), and the drafter is given the rows that stand
//! ([`Drafter::keep`]). Rolling back is not a call: a row the trunk did not
//! keep is never given, and what the drafter wrote for it while proposing is
//! written over by the rows that follow.
//!
//! Drafts are proposals. Nothing a drafter does can change what is emitted,
//! only how many rows of a window are kept.
//!
//! The n-gram drafters are not among these: they read a sequence's tokens on
//! the host, and are `llmcuda_sched::spec`'s.

use llmcuda_sched::request::RequestId;

use crate::serving::runtime::RuntimeError;

/// One sequence's part of `Drafter::propose`.
pub struct Wanted<'a, C> {
    /// What the drafter keeps of the sequence.
    pub context: &'a mut C,
    /// The committed token drafts are to follow.
    pub last: i32,
    /// Its position.
    pub position: usize,
    /// Tokens to draft at most; with none the sequence sits the pass out.
    pub most: usize,
    /// Where they go, in place of what was there.
    pub drafts: &'a mut Vec<i32>,
}

/// One sequence's part of `Drafter::keep`: a run of the trunk's pass.
pub struct Kept<'a, C> {
    /// What the drafter keeps of the sequence.
    pub context: &'a mut C,
    /// The run's first row in the pass.
    pub first: usize,
    /// Its rows; none gives nothing.
    pub rows: usize,
    /// The position of its first row.
    pub position: usize,
}

/// A trained drafter. Its calls are made once a step, never a layer.
pub(crate) trait Drafter {
    /// What it keeps of one sequence: caches of its own, or the trunk's
    /// state where it is a block of the trunk's file.
    type Context;
    /// What it reads beside itself: the stream, and the trunk's weights
    /// where it shares them.
    type Trunk<'a>;
    /// What a pass leaves for [`Self::keep`] to read, where the drafter did
    /// not take it in while the pass ran.
    type Rows<'a>;

    /// Draft for every sequence of `wanted`. A draft ends early where the
    /// drafter gives a token less than `p_min`, if it has a probability to
    /// give.
    fn propose(
        &mut self,
        trunk: Self::Trunk<'_>,
        wanted: &mut [Wanted<'_, Self::Context>],
        p_min: f32,
    ) -> Result<(), RuntimeError>;

    /// Take in the rows of a pass that are their sequences' for good.
    fn keep(
        &mut self,
        trunk: Self::Trunk<'_>,
        rows: Self::Rows<'_>,
        kept: &mut [Kept<'_, Self::Context>],
    ) -> Result<(), RuntimeError>;
}

/// How many rows of a verified window stand: row `j` is the trunk after
/// `window[..=j]`, and the row after it stands only if the choice there is
/// the token that row was fed. `choose` gives a row's choice and whether the
/// sequence ends at it.
pub(crate) fn rows_kept<E>(
    window: &[i32],
    mut choose: impl FnMut(usize) -> Result<(i32, bool), E>,
) -> Result<usize, E> {
    for row in 0..window.len() {
        let (chosen, ends) = choose(row)?;
        if ends || window.get(row + 1) != Some(&chosen) {
            return Ok(row + 1);
        }
    }
    Ok(window.len())
}

/// What drafting did for a sequence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DraftTally {
    /// Tokens drafted, and those the trunk chose too.
    pub(crate) drafted: u32,
    pub(crate) accepted: u32,
    /// Windows with a draft in them.
    pub(crate) windows: u32,
}

impl DraftTally {
    /// Count a window of `rows`, `kept` of which stood.
    pub(crate) fn add(&mut self, rows: usize, kept: usize) {
        self.drafted += (rows - 1) as u32;
        self.accepted += (kept - 1) as u32;
        self.windows += u32::from(rows > 1);
    }

    /// Say so as the sequence leaves, if anything was drafted for it.
    pub(crate) fn log(&self, model: &str, id: RequestId) {
        if self.drafted > 0 {
            tracing::info!(
                "{model}: request {} kept {} of {} drafted tokens in {} windows",
                id.0,
                self.accepted,
                self.drafted,
                self.windows,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rows of `window` that stand when the trunk chooses `choices`, and
    /// how many choices were made.
    fn kept(window: &[i32], choices: &[i32], end: i32) -> (usize, usize) {
        let mut made = 0;
        let kept = rows_kept::<()>(window, |row| {
            made += 1;
            Ok((choices[row], choices[row] == end))
        })
        .unwrap();
        (kept, made)
    }

    #[test]
    fn a_row_stands_while_the_choice_before_it_was_its_token() {
        let window = [5, 10, 11, 12];
        // Every draft right: the last row's choice is one more token.
        assert_eq!(kept(&window, &[10, 11, 12, 13], 0), (4, 4));
        // The second draft wrong: the row that says so stands, no later one
        // is looked at.
        assert_eq!(kept(&window, &[10, 99, 12, 13], 0), (2, 2));
        assert_eq!(kept(&window, &[99, 11, 12, 13], 0), (1, 1));
        // Nothing drafted.
        assert_eq!(kept(&[5], &[10], 0), (1, 1));
    }

    #[test]
    fn the_end_of_a_sequence_ends_its_window() {
        assert_eq!(kept(&[5, 10, 0, 12], &[10, 0, 12, 13], 0), (2, 2));
    }

    #[test]
    fn a_window_of_one_row_is_not_counted_as_drafted() {
        let mut tally = DraftTally::default();
        tally.add(1, 1);
        assert_eq!(tally, DraftTally::default());
        tally.add(4, 3);
        tally.add(4, 1);
        assert_eq!((tally.drafted, tally.accepted, tally.windows), (6, 2, 2));
    }
}
