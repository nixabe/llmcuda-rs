//! The picks of a wide pass deep into a sequence, by floors and lists
//! instead of every score (`deep.cuh`, `choose.cuh`).

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::attention::{Attend, INDEX_DIM, INDEX_HEADS};
use super::kernels::NemoKernels;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// Threads of a block that makes a floor or a choice. Mirrors `NP_THREADS`.
pub(super) const THREADS: u32 = 512;
/// Positions of a row scored for its floor, at most. Mirrors `NP_SAMPLED`.
pub(super) const SAMPLED: usize = 16_384;
/// Positions to one of a sample at least: a floor from more is no better
/// than its list has room for.
pub(super) const LEAST_STEP: usize = 32;
/// Entries a row's list has room for. Mirrors `NP_LIST`.
pub(super) const LIST: usize = 8_184;
/// Words of a row's list. Mirrors `NP_LIST_WORDS`.
pub(super) const LIST_WORDS: usize = 16_384;
/// The most picks a row. Mirrors `NP_BUDGET`.
pub(super) const MOST_PICKS: usize = 2_048;
/// Warps of a scoring block, and rows of each.
const WARPS: usize = 8;
const WARP_ROWS: usize = 8;

/// The rank in a sample, one position of every `step`, that stands for at
/// least `budget` of them all: `r - 5 sqrt(r)` of the sample do, five
/// deviations of a count whose mean is `r`.
pub(super) fn floor_rank(budget: usize, step: usize) -> usize {
    let root = (5.0 + (25.0 + 4.0 * budget as f64 / step as f64).sqrt()) / 2.0;
    (root * root).ceil() as usize
}

/// The scoring kernels' grid over `rows` rows and `places` places, and the
/// places a warp walks: enough that it does not turn to new queries for
/// nothing, few enough that the blocks fill the card.
fn grid(rows: usize, places: usize) -> (LaunchDims, i32) {
    let groups = rows.div_ceil(WARPS * WARP_ROWS);
    let chunk = (places * groups)
        .div_ceil(288)
        .next_multiple_of(16)
        .clamp(64, 2_048);
    let dims = cfg((groups, places.div_ceil(chunk), 1), 32 * WARPS as u32, 0);
    (dims, chunk as i32)
}

/// Some rows of a pass, as addresses of what they are picked from: queries
/// `[rows][4][128]` and keys `[..][128]` in binary16, weights `[rows][4]`.
/// Row `r` sees `visible + r` positions.
#[derive(Clone, Copy)]
struct Tile {
    q: u64,
    w: u64,
    index: u64,
    visible: usize,
    rows: usize,
    scale: f32,
}

impl NemoKernels {
    /// Words of scratch a row takes in [`Self::select_deep`].
    pub(super) const DEEP_LIST: usize = LIST_WORDS;

    /// Whether [`Self::select_deep`] takes the rows of `at`, all of which
    /// must see more than the budget.
    pub(super) fn is_deep(at: Attend) -> bool {
        at.first + at.rows > SAMPLED && at.first >= at.budget && at.budget <= MOST_PICKS
    }

    /// [`Self::select`] for a wide pass at depth, from its queries in
    /// binary16: `lists` holds as many rows' lists as fit, one at least.
    ///
    /// # Safety
    ///
    /// `index` must be the address of `at.first + at.rows` binary16 rows of
    /// 128 on `stream`'s device.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn select_deep(
        &self,
        stream: &Arc<CudaStream>,
        q16: &CudaSlice<u16>,
        w: &CudaSlice<f32>,
        index: u64,
        lists: &mut CudaSlice<f32>,
        sel: &mut CudaSlice<i32>,
        at: Attend,
        scale: f32,
    ) -> Result<(), InklingError> {
        need("deep q16", q16.len(), at.rows * INDEX_HEADS * INDEX_DIM)?;
        need("deep w", w.len(), at.rows * INDEX_HEADS)?;
        need("deep sel", sel.len(), at.rows * at.budget)?;
        need("deep lists", lists.len(), LIST_WORDS)?;
        let fit = lists.len() / LIST_WORDS;
        for row in (0..at.rows).step_by(fit) {
            let tile = Tile {
                q: Cuda::address(q16, stream).raw() + (2 * row * INDEX_HEADS * INDEX_DIM) as u64,
                w: Cuda::address(w, stream).raw() + (4 * row * INDEX_HEADS) as u64,
                index,
                visible: at.first + row + 1,
                rows: fit.min(at.rows - row),
                scale,
            };
            let to = Cuda::address(&*sel, stream).raw() + (4 * row * at.budget) as u64;
            // SAFETY: the caller vouches for the keys; the queries, weights,
            // lists and picks hold the tile's rows, checked above, and are
            // borrowed to here.
            unsafe {
                self.make_floors(stream, tile, lists, at.budget)?;
                self.pick_listed(stream, tile, lists, to, at.budget)?;
            }
        }
        Ok(())
    }

    /// Give each row's list a floor that `budget` of its scores should
    /// reach, from a sample of them.
    ///
    /// # Safety
    ///
    /// `tile` must name memory on `stream`'s device that holds its rows and
    /// every position they see, and `lists` must hold a list for each row.
    unsafe fn make_floors(
        &self,
        stream: &Arc<CudaStream>,
        tile: Tile,
        lists: &mut CudaSlice<f32>,
        budget: usize,
    ) -> Result<(), InklingError> {
        let places = tile.visible + tile.rows - 1;
        let step = places.div_ceil(SAMPLED).max(LEAST_STEP);
        let rank = floor_rank(budget, step) as i32;
        let half = places / step <= SAMPLED / 2;
        let (visible, rows, step_i) = (tile.visible as i32, tile.rows as i32, step as i32);
        let (dims, chunk) = grid(tile.rows, places / step);
        let mut l = Cuda::launch(stream, &self.deep_sample);
        l.arg(&tile.q).arg(&tile.w).arg(&tile.index);
        l.arg(&mut *lists).arg(&visible).arg(&rows);
        l.arg(&chunk).arg(&step_i).arg(&tile.scale);
        // SAFETY: places of keys the caller vouches for, and at most
        // `SAMPLED` scores a row, which its list has room for.
        unsafe { l.launch(dims) }?;
        let mut l = Cuda::launch(stream, &self.deep_floor[usize::from(half)]);
        l.arg(&mut *lists).arg(&visible).arg(&step_i).arg(&rank);
        // SAFETY: a block a row, over the row's own words.
        unsafe { l.launch(cfg((tile.rows, 1, 1), THREADS, 0)) }?;
        Ok(())
    }

    /// The best `budget` of each row at address `to`, exactly, whatever the
    /// floors in `lists` are.
    ///
    /// # Safety
    ///
    /// As [`Self::make_floors`]; `to` must have room for `budget` picks a
    /// row, which nothing else uses before this is done.
    unsafe fn pick_listed(
        &self,
        stream: &Arc<CudaStream>,
        tile: Tile,
        lists: &mut CudaSlice<f32>,
        to: u64,
        budget: usize,
    ) -> Result<(), InklingError> {
        let (visible, rows, budget) = (tile.visible as i32, tile.rows as i32, budget as i32);
        let (dims, chunk) = grid(tile.rows, tile.visible + tile.rows - 1);
        let mut l = Cuda::launch(stream, &self.deep_scan);
        l.arg(&tile.q).arg(&tile.w).arg(&tile.index);
        l.arg(&mut *lists).arg(&visible).arg(&rows);
        l.arg(&chunk).arg(&tile.scale);
        // SAFETY: the caller's; a list's places are handed out by its count,
        // and none is written past its end.
        unsafe { l.launch(dims) }?;
        let mut l = Cuda::launch(stream, &self.deep_choose);
        l.arg(&tile.q).arg(&tile.w).arg(&tile.index);
        l.arg(&mut *lists).arg(&to).arg(&visible);
        l.arg(&budget).arg(&tile.scale);
        // SAFETY: a block a row, over the row's own list and picks.
        unsafe { l.launch(cfg((tile.rows, 1, 1), THREADS, 0)) }?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::driver_available;

    #[test]
    fn a_floors_rank_leaves_five_deviations_and_its_list_room() {
        for step in LEAST_STEP..=(1 << 20) / SAMPLED {
            let (rank, need) = (floor_rank(2048, step) as f64, 2048.0 / step as f64);
            assert!(rank - 5.0 * rank.sqrt() >= need, "step {step}");
            let most = (rank + 5.0 * rank.sqrt()) * step as f64;
            assert!(most < LIST as f64, "step {step} lists {most}");
        }
    }

    /// Halves of small whole numbers, so that many scores are equal.
    fn halves(n: usize, seed: u32) -> Vec<u16> {
        let mut x = seed;
        let next = |_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            [0xc000, 0xbc00, 0, 0, 0x3c00, 0x4000, 0x4200, 0x3800][(x >> 24) as usize % 8]
        };
        (0..n).map(next).collect()
    }

    #[test]
    fn a_floor_guessed_wrong_costs_nothing_but_time() {
        if !driver_available() {
            println!("skipped: no CUDA driver");
            return;
        }
        let ctx = Cuda::open(0).unwrap();
        let stream = Cuda::default_stream(&ctx);
        let k = NemoKernels::new(&ctx).unwrap();
        let (rows, budget, positions) = (37, 2048, 40_000);
        let q = Cuda::upload(&stream, &halves(rows * INDEX_HEADS * INDEX_DIM, 7)).unwrap();
        let keys = Cuda::upload(&stream, &halves(positions * INDEX_DIM, 8)).unwrap();
        let w = Cuda::upload(&stream, &vec![0.5f32; rows * INDEX_HEADS]).unwrap();
        let tile = Tile {
            q: Cuda::address(&q, &stream).raw(),
            w: Cuda::address(&w, &stream).raw(),
            index: Cuda::address(&keys, &stream).raw(),
            visible: positions + 1 - rows,
            rows,
            scale: 0.1,
        };
        let mut lists = Cuda::alloc_zeros::<f32>(&stream, rows * LIST_WORDS).unwrap();
        // The least floor and the greatest, and one of the scores of a row
        // that no other has.
        let picks = |floors: Option<fn(usize) -> (u32, u32)>, lists: &mut CudaSlice<f32>| {
            let sel = Cuda::alloc_zeros::<i32>(&stream, rows * budget).unwrap();
            let to = Cuda::address(&sel, &stream).raw();
            // SAFETY: every buffer was made for these rows and positions.
            unsafe {
                match floors {
                    None => k.make_floors(&stream, tile, lists, budget).unwrap(),
                    Some(of) => {
                        let mut heads = vec![0.0f32; rows * LIST_WORDS];
                        for (r, head) in heads.chunks_mut(LIST_WORDS).enumerate() {
                            head[1] = f32::from_bits(of(r).0);
                            head[2] = f32::from_bits(of(r).1);
                        }
                        Cuda::copy_from_host(&stream, &heads, lists, 0).unwrap();
                    }
                }
                k.pick_listed(&stream, tile, lists, to, budget).unwrap();
            }
            Cuda::download(&stream, &sel).unwrap()
        };
        let right = picks(None, &mut lists);
        for row in right.chunks(budget) {
            assert!(row.windows(2).all(|p| p[0] < p[1]), "not ascending");
        }
        let low = picks(Some(|_| (0, i32::MAX as u32)), &mut lists);
        assert!(low == right, "with every position listed");
        let high = picks(Some(|_| (u32::MAX, 0)), &mut lists);
        assert!(high == right, "with none listed");
        let mixed = picks(
            Some(|r| ((0x8000_0000 | (r as u32) << 23), 100)),
            &mut lists,
        );
        assert!(mixed == right, "with floors all over");
    }
}
