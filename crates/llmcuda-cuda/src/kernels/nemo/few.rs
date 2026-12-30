//! The picks of a narrow pass's rows, each of the sequence it names, by one
//! walk over a sequence's keys for all of its rows, which two cards may share
//! (`few.cuh`).

use std::sync::Arc;

use cudarc::driver::DeviceRepr;
use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::attention::{INDEX_DIM, INDEX_HEADS, Seen};
use super::deep::{LEAST_STEP, LIST, LIST_WORDS, MOST_PICKS, SAMPLED, THREADS, floor_rank};
use super::each::{NOWHERE, RowAt, RowsArg};
use super::kernels::NemoKernels;
use super::products::GEMV_MAX_ROWS;
use crate::comm::{WireIn, WireOut};
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// Rows of one sequence that are scored together: sixteen heads of queries.
const SET_ROWS: usize = 4;
/// Warps of a scoring block.
const WARPS: usize = 4;
/// Warps that fill a card.
const FULL: usize = 1_152;
/// Positions of a pass's sequences together from which on two cards gain by
/// walking half of them each.
const WORTH_HALVES: usize = 3 << 15;

/// `NemoSets` of `few.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct SetsArg {
    index: [u64; GEMV_MAX_ROWS],
    first: [i32; GEMV_MAX_ROWS],
    rows: [i32; GEMV_MAX_ROWS],
    seen: [i32; GEMV_MAX_ROWS],
    from: [i32; GEMV_MAX_ROWS],
    to: [i32; GEMV_MAX_ROWS],
}

// SAFETY: `repr(C)`, with the field order and sizes of `few.cuh`'s
// `NemoSets`, whose addresses are 64-bit.
unsafe impl DeviceRepr for SetsArg {}

/// A card's half of the walk of a pass that two cards pick for, and the
/// messages in which each has the other's lists:
/// [`NemoKernels::picks_words`] words each way.
#[derive(Debug, Clone, Copy)]
pub struct HalfWalk {
    pub second: bool,
    pub take: WireIn,
    pub leave: WireOut,
}

/// The sets of `rows`, of those that see more than `budget`: how many, and
/// the most positions of one.
fn sets(rows: &[RowAt], budget: usize, half: Option<bool>) -> (SetsArg, usize, usize) {
    let (mut of, mut count, mut most) = (SetsArg::default(), 0usize, 0);
    for (r, row) in rows.iter().enumerate() {
        let seen = row.at + 1;
        if seen <= budget {
            continue;
        }
        most = most.max(seen);
        if let Some(set) = count.checked_sub(1) {
            let next = of.rows[set] as usize;
            if next < SET_ROWS
                && of.index[set] == row.kv.index
                && of.first[set] as usize + next == r
                && of.seen[set] as usize + next == seen
            {
                of.rows[set] += 1;
                continue;
            }
        }
        // A cut between two steps of a walk.
        let cut = (seen / 2).next_multiple_of(16) as i32;
        of.index[count] = row.kv.index;
        (of.first[count], of.rows[count], of.seen[count]) = (r as i32, 1, seen as i32);
        (of.from[count], of.to[count]) = match half {
            None => (0, i32::MAX),
            Some(false) => (0, cut),
            Some(true) => (cut, i32::MAX),
        };
        count += 1;
    }
    (of, count, most)
}

/// The places a warp walks, and the blocks of a set, where the longest of
/// `sets` has `places`.
fn grid(sets: usize, places: usize) -> (usize, usize) {
    let chunk = (places * sets).div_ceil(FULL).next_multiple_of(16).max(64);
    (chunk, places.div_ceil(chunk * WARPS))
}

impl NemoKernels {
    /// Words of the lists that two cards leave each other for a pass.
    pub fn picks_words() -> usize {
        GEMV_MAX_ROWS * LIST_WORDS
    }

    /// Whether two cards are to walk half of the positions of `rows` each.
    pub fn worth_halves(rows: &[RowAt], budget: usize) -> bool {
        let (of, count, _) = sets(rows, budget, None);
        let all: usize = of.seen[..count].iter().map(|&seen| seen as usize).sum();
        all >= WORTH_HALVES
    }

    /// [`Self::select`] for `rows`: the positions each of them that sees more
    /// than `budget` reads, into its row of `sel` `[rows][budget]`. The
    /// others' rows stay as they are.
    ///
    /// The scores are from queries rounded to binary16, and a row's picks are
    /// the same whatever rows are beside it. `lists` needs
    /// [`Self::few_lists`] floats. With a `half` the other card does the same
    /// for the same rows, and both have all the picks.
    ///
    /// # Safety
    ///
    /// Every row's `kv.index` must be the address of the index keys of its
    /// own position and all before it, on `stream`'s device. The messages of
    /// `half` are as [`super::Between`]'s.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn select_each(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        rows: &[RowAt],
        lists: &mut CudaSlice<f32>,
        sel: &mut CudaSlice<i32>,
        budget: usize,
        scale: f32,
        half: Option<HalfWalk>,
    ) -> Result<(), InklingError> {
        need("select q", q.len(), rows.len() * INDEX_HEADS * INDEX_DIM)?;
        need("select w", w.len(), rows.len() * INDEX_HEADS)?;
        need("select sel", sel.len(), rows.len() * budget)?;
        need("select lists", lists.len(), Self::few_lists(rows.len()))?;
        if budget > MOST_PICKS {
            return Err(InklingError::Shape("as many picks as a row's list has"));
        }
        let (arg, _) = RowsArg::new(rows)?;
        let (of, count, most) = sets(rows, budget, half.map(|half| half.second));
        if count == 0 {
            return Ok(());
        }
        let own = arg.seen.map(|seen| match seen as usize <= budget {
            true => 0,
            false => seen,
        });
        let seen = Seen { first: 0, own };
        let budget_i = budget as i32;
        // What has room in a list needs no floor. It is this card's alone then,
        // every position at its own place.
        let all = most <= LIST && half.is_none();
        if !all {
            let step = most.div_ceil(SAMPLED).max(LEAST_STEP);
            let (step_i, rank) = (step as i32, floor_rank(budget, step) as i32);
            let (chunk, blocks) = grid(count, most / step);
            let chunk = chunk as i32;
            let mut l = Cuda::launch(stream, &self.few_sample);
            l.arg(q).arg(w).arg(&NOWHERE).value(&of).arg(&mut *lists);
            l.arg(&chunk).arg(&step_i).arg(&scale);
            // SAFETY: places of keys the caller vouches for, and at most
            // `SAMPLED` scores a row, which its list has room for.
            unsafe { l.launch(cfg((blocks, count, 1), 32 * WARPS as u32, 0)) }?;
            let mut l = Cuda::launch(stream, &self.few_floor);
            l.arg(&mut *lists).value(&seen).arg(&step_i).arg(&rank);
            // SAFETY: a block a row, over the row's own words, here and below.
            unsafe { l.launch(cfg((rows.len(), 1, 1), THREADS, 0)) }?;
        }
        let all = i32::from(all);

        // A half is up to a step longer than the other.
        let places = most.div_ceil(1 + usize::from(half.is_some())) + 16;
        let (chunk, blocks) = grid(count, places);
        let chunk = chunk as i32;
        let mut l = Cuda::launch(stream, &self.few_scan);
        l.arg(q).arg(w).arg(&NOWHERE).value(&of).arg(&mut *lists);
        l.arg(&chunk).arg(&all).arg(&scale);
        // SAFETY: the caller's; a list's places are handed out by its count,
        // and none is written past its end.
        unsafe { l.launch(cfg((blocks, count, 1), 32 * WARPS as u32, 0)) }?;
        let (take, leave) = half.map_or((WireIn::NONE, WireOut::NONE), |h| (h.take, h.leave));
        let mut l = Cuda::launch(stream, &self.few_choose);
        l.arg(q).arg(w).arg(&NOWHERE).value(&arg);
        l.arg(&mut *lists).arg(sel).value(&seen);
        l.arg(&all).arg(&budget_i).arg(&scale);
        l.value(&take).value(&leave);
        // SAFETY: as above; the caller vouches for the messages.
        unsafe { l.launch(cfg((rows.len(), 1, 1), THREADS, 0)) }?;
        Ok(())
    }

    /// Floats of lists that [`Self::select_each`] needs for `rows` rows.
    pub fn few_lists(rows: usize) -> usize {
        rows * LIST_WORDS
    }
}

#[cfg(test)]
mod tests {
    use super::super::attention::{CacheRow, KeyValue};
    use super::*;

    fn row(index: u64, at: usize) -> RowAt {
        let kv = KeyValue {
            row: CacheRow::F16,
            keys: 0,
            values: 0,
            index,
            capacity: 1 << 20,
        };
        RowAt { kv, at }
    }

    #[test]
    fn neighbours_of_one_sequence_are_a_set_and_halves_meet() {
        let rows = [
            row(1, 5000),
            row(1, 5001),
            row(2, 5002),
            row(3, 7),
            row(3, 8),
            row(1, 9000),
        ];
        let (of, count, most) = sets(&rows, 2048, None);
        assert_eq!((count, most), (3, 9001));
        assert_eq!(of.first[..3], [0, 2, 5]);
        assert_eq!(of.rows[..3], [2, 1, 1]);
        assert_eq!(of.seen[..3], [5001, 5003, 9001]);
        // Six of one are more than a set holds.
        let six: Vec<RowAt> = (0..6).map(|i| row(4, 70_000 + i)).collect();
        let (first, count, _) = sets(&six, 2048, Some(false));
        let (second, _, _) = sets(&six, 2048, Some(true));
        assert_eq!((count, first.rows[0], first.rows[1]), (2, 4, 2));
        for set in 0..count {
            assert_eq!((first.from[set], second.to[set]), (0, i32::MAX));
            assert_eq!(first.to[set], second.from[set]);
            assert_eq!(first.to[set] % 16, 0);
        }
    }

    #[test]
    fn a_grid_covers_every_place() {
        for sets in 1..=GEMV_MAX_ROWS {
            for places in [1, 64, 2049, 16_384, 300_001, 1 << 20] {
                let (chunk, blocks) = grid(sets, places);
                assert!(chunk % 16 == 0 && chunk * WARPS * blocks >= places);
            }
        }
    }
}
