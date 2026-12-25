//! The picks of a long run of rows that see many pools, by way of int8.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg};
use llmcuda_backend::{Backend, DeviceAddress};

use super::kernels::Hy4Kernels;
use super::layer::{IndexerInputs, LayerCaches, PassView};
use super::select::{LIST_WORDS, Rows, floor_rank};
use super::{Hy4Error, PICKS};
use crate::backend::Cuda;

/// Rows of a block of the walk. Mirrors `HY_SIFT_ROWS * HY_SIFT_WARPS`.
pub(super) const ROWS: usize = 32;
/// Most pools a list's entry can name. Mirrors `HY_SIFT_POOL_BITS`.
pub(super) const NAMED: usize = 1 << 18;
/// Pools a sampled one stands for: with fewer a list is shorter, by a tenth
/// for half of them.
const STEP: usize = 16;
/// Pools of a block of `hy4_thin_pools`.
const THINNED: usize = 256;

/// Words of an octet of pools: 1,024 codes, and four floats a pool.
const OCTET_WORDS: usize = 256 + 32;
/// Pools a sequence may have for its rows to have lists of [`LIST_WORDS`]; if
/// it has more, twice that. On text of 131,072 positions the longest list of a
/// pass had 5,600 pools, and one is some 15% longer for twice the pools.
const SHORT: usize = 65_536;
/// Words of a row besides: 2,048 codes, two floats a head and the bound's two
/// sums.
const ROW_WORDS: usize = 512 + 32 + 2;
/// Words of `HyFrame`, to the next sixteen bytes.
const FRAME_WORDS: usize = 260;

/// `sift.cuh`'s `HySift`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Sift {
    index_q: DeviceAddress,
    index_w: DeviceAddress,
    turns: DeviceAddress,
    rows: DeviceAddress,
    slots: DeviceAddress,
    frame: DeviceAddress,
    codes: DeviceAddress,
    measures: DeviceAddress,
    queries: DeviceAddress,
    weights: DeviceAddress,
    bounds: DeviceAddress,
    lists: DeviceAddress,
    picks: DeviceAddress,
    left: DeviceAddress,
    row0: i32,
    count: i32,
    chunk: i32,
    step: i32,
    words: i64,
}

// SAFETY: `repr(C)` of plain numbers without padding, as the kernels declare
// it; a `DeviceAddress` is a 64-bit address.
unsafe impl DeviceRepr for Sift {}

/// How the scratch for the scores is laid out: lists, then the int8 copies.
struct Room {
    /// Rows picked for at a time.
    slice: usize,
    /// Words of a row's list.
    list: usize,
    octets: usize,
}

impl Room {
    /// None where `words` have no room for a fair number of the `rows`.
    fn new(words: usize, rows: usize, pools: usize) -> Option<Self> {
        // One more, for a walk that asks for the next before it knows.
        let octets = pools.div_ceil(8) + 1;
        if pools > NAMED {
            return None;
        }
        let list = LIST_WORDS << usize::from(pools > SHORT);
        let left = words.checked_sub(octets * OCTET_WORDS + FRAME_WORDS)?;
        let fits = left / (list + ROW_WORDS);
        // As many slices as it takes, and as even as blocks are.
        let slices = rows.div_ceil((fits / ROWS * ROWS).max(1));
        let slice = if fits < rows {
            rows.div_ceil(slices).next_multiple_of(ROWS)
        } else {
            rows
        };
        (fits >= rows.min(256)).then_some(Self {
            slice,
            list,
            octets,
        })
    }
}

impl Hy4Kernels {
    /// Picks for the pass rows `run`, which are one sequence's, and whether
    /// there was room to: `lists` is what [`Self::select`] has for scores.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_sifted(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        x: &IndexerInputs,
        run: Range<usize>,
        lists: &mut CudaSlice<f32>,
        picks: &mut CudaSlice<i32>,
    ) -> Result<bool, Hy4Error> {
        // The rows that are left are named at the end, past the lists that
        // are then made for them.
        let words = lists.len().saturating_sub(run.len() + 1);
        let Some(room) = Room::new(words, run.len(), pass.pools) else {
            return Ok(false);
        };
        let base = Cuda::address(lists, stream);
        let left = base.element::<f32>(words);
        let frame = base.element::<f32>(room.slice * room.list);
        let codes = frame.element::<f32>(FRAME_WORDS);
        let measures = codes.element::<f32>(room.octets * 256);
        let queries = measures.element::<f32>(room.octets * 32);
        let weights = queries.element::<f32>(room.slice * 512);
        let mut a = Sift {
            index_q: Cuda::address(x.queries, stream),
            index_w: Cuda::address(x.weights, stream),
            turns: Cuda::address(pass.sparse_turns, stream),
            rows: Cuda::address(pass.table, stream),
            slots: caches.slots,
            frame,
            codes,
            measures,
            queries,
            weights,
            bounds: weights.element::<f32>(room.slice * 32),
            lists: base,
            picks: Cuda::address(picks, stream),
            left,
            row0: run.start as i32,
            count: run.len() as i32,
            chunk: 0,
            step: 1,
            words: room.list as i64,
        };
        let launch = |kernel, a: &Sift, grid: (usize, usize), threads: u32| {
            let mut b = stream.launch_builder(kernel);
            b.arg(a);
            // SAFETY: `Room` and the callers' checks hold what a block
            // writes: its own octets' or rows' copies, its rows' lists, whose
            // places are handed out by their counts, or its row's picks.
            unsafe { b.launch(grid_of(grid, threads)) }.map(|_| ())
        };
        launch(&self.sift_frame, &a, (1, 1), 256)?;
        launch(&self.thin_pools, &a, (pass.pools.div_ceil(THINNED), 1), 256)?;
        for from in run.clone().step_by(room.slice) {
            let rows = room.slice.min(run.end - from);
            a.row0 = from as i32;
            a.count = rows as i32;
            launch(&self.thin_rows, &a, (rows, 1), 32)?;
            let groups = rows.div_ceil(ROWS);
            let grid = |places: usize| {
                let chunk = (places * groups)
                    .div_ceil(1_152)
                    .next_multiple_of(8)
                    .clamp(256, 4_096);
                (chunk as i32, (groups, places.div_ceil(chunk)))
            };
            let (chunk, sampled) = grid(pass.pools / STEP);
            let sample = Sift {
                chunk,
                step: STEP as i32,
                ..a
            };
            launch(&self.sift[0], &sample, sampled, 256)?;
            let rank = floor_rank(STEP) as i32;
            let mut b = stream.launch_builder(&self.sift_floor);
            b.arg(&sample).arg(&rank);
            // SAFETY: a block reads its row's sample and writes its list's
            // head.
            unsafe { b.launch(grid_of((rows, 1), 256)) }?;
            let (chunk, whole) = grid(pass.pools);
            launch(&self.sift[1], &Sift { chunk, ..a }, whole, 256)?;
            launch(&self.settle, &a, (rows, 1), 256)?;
        }
        // Launched for as many as there may be: a block past them ends at once.
        for from in (0..run.len()).step_by(words / LIST_WORDS) {
            let some = from..run.len().min(from + words / LIST_WORDS);
            let rows = Rows::named(left, some);
            self.select_deep(stream, pass, caches, x, rows, lists, picks)?;
        }
        debug_assert!(picks.len() >= run.end * PICKS);
        Ok(true)
    }
}

fn grid_of(grid: (usize, usize), threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (grid.0 as u32, grid.1 as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}
