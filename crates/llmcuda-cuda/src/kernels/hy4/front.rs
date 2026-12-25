//! What a decode step's layer does before its read, in one launch.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg};
use llmcuda_backend::{Backend, DeviceAddress};

use super::kernels::{HEADS_THREADS, Hy4Kernels, format_index, parts_of};
use super::layer::{
    Hy4Scratch, IndexerInputs, IndexerWeights, LayerCaches, LayerWeights, PassView,
};
use super::select::{ByPools, KEPT_POOLS, LIST_WORDS, SAMPLED, floor_rank, score_stride};
use super::{Hy4Error, LATENT, NOPE, PICKS, POOL, QUERY, ROW, need};
use crate::backend::Cuda;

/// Rows of a pass whose layers begin with this: as many as a narrow block of
/// `k_b` takes.
pub(super) const FRONT_ROWS: usize = 8;

/// Words a row of the board takes. Mirrors `HY_BOARD_WORDS`.
pub(super) const BOARD_WORDS: usize = 4_096 + 16;

/// Blocks of the launch a multiprocessor holds at a time, by its registers.
const RESIDENT: usize = 2;
/// Warps of a block.
const WARPS: usize = HEADS_THREADS as usize / 32;
/// Places a warp asks for the keys of at a time.
const CHUNK: usize = 32;

/// `front.cuh`'s `HyFront`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Front {
    quants: DeviceAddress,
    scales: DeviceAddress,
    q: DeviceAddress,
    absorbed: DeviceAddress,
    kv: DeviceAddress,
    norm: DeviceAddress,
    turns: DeviceAddress,
    rows: DeviceAddress,
    slots: DeviceAddress,
    raw: DeviceAddress,
    indexer: DeviceAddress,
    choice: Choice,
    eps: f32,
    indexer_eps: f32,
    heads: i32,
    row_count: i32,
    parts: i32,
    ring: i32,
}

/// `choice.cuh`'s `HyChoice`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Choice {
    index_q: DeviceAddress,
    index_w: DeviceAddress,
    scores: DeviceAddress,
    board: DeviceAddress,
    picks: DeviceAddress,
    stride: i64,
    chunk: i32,
    scorers: i32,
    step: i32,
    rank: i32,
}

impl Choice {
    const NONE: Self = {
        let null = DeviceAddress::from_raw(0);
        Self {
            index_q: null,
            index_w: null,
            scores: null,
            board: null,
            picks: null,
            stride: 0,
            chunk: 0,
            scorers: 0,
            step: 1,
            rank: 0,
        }
    };
}

// SAFETY: `repr(C)` of plain numbers without padding, as the kernels declare
// it; a `DeviceAddress` is a 64-bit address.
unsafe impl DeviceRepr for Front {}

/// What a launch has besides `k_b` and the cache rows, by its kernels' place
/// in [`Hy4Kernels::front`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum With {
    Nothing,
    Pools,
    Choice,
}

/// How much of a sparse layer's selection the launch did.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Chosen {
    /// None of it, or there is none to do.
    Nothing,
    /// The floors of the rows' lists.
    Floors,
    /// The picks.
    Picks,
}

impl Hy4Kernels {
    /// [`Self::append`], [`Self::absorb`] and, with an indexer,
    /// either [`Self::update_pools`] or as much of [`Self::select`] as does
    /// not need the whole card, for a pass of up to [`FRONT_ROWS`] rows. The
    /// pools are left out where every row is a sequence's own.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn front(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        turns: &CudaSlice<f32>,
        caches: &LayerCaches,
        w: &LayerWeights,
        q: &CudaSlice<f32>,
        kv: &CudaSlice<f32>,
        indexer: Option<(&IndexerWeights, &IndexerInputs)>,
        scratch: &mut Hy4Scratch,
    ) -> Result<Chosen, Hy4Error> {
        let rows = pass.rows;
        let heads = scratch.fits(w, &(0..rows))?;
        if (w.k_b.output, w.k_b.input) != (LATENT, NOPE) {
            return Err(Hy4Error::Shape("k_b is 192 by 512 a head"));
        }
        if !caches.ring.is_multiple_of(POOL) {
            return Err(Hy4Error::Shape("a ring holds whole pools"));
        }
        pass.check(turns)?;
        need("queries", q.len(), rows * heads * QUERY)?;
        need("latent keys", kv.len(), rows * ROW)?;
        need("latent norm", w.kv_norm.len(), LATENT)?;
        debug_assert!(rows <= FRONT_ROWS);
        if rows == 0 {
            return Ok(Chosen::Nothing);
        }
        let null = DeviceAddress::from_raw(0);
        let parts = parts_of(heads, rows);
        let mut blocks = heads * parts + rows;
        let mut a = Front {
            quants: Cuda::address(&w.k_b.quants, stream),
            scales: Cuda::address(&w.k_b.scales, stream),
            q: Cuda::address(q, stream),
            absorbed: Cuda::address(&scratch.absorbed, stream),
            kv: Cuda::address(kv, stream),
            norm: Cuda::address(w.kv_norm, stream),
            turns: Cuda::address(turns, stream),
            rows: Cuda::address(pass.table, stream),
            slots: caches.slots,
            raw: null,
            indexer: null,
            choice: Choice::NONE,
            eps: w.eps,
            indexer_eps: 0.0,
            heads: heads as i32,
            row_count: rows as i32,
            parts: parts as i32,
            ring: caches.ring as i32,
        };
        let (mut with, mut chosen) = (With::Nothing, Chosen::Nothing);
        if let Some((weights, x)) = indexer {
            x.check(rows)?;
            if pass.longest > 1 {
                weights.check(x.keys, rows)?;
                a.raw = Cuda::address(x.keys, stream);
                a.indexer = Cuda::address(weights.tensors, stream);
                a.indexer_eps = weights.eps;
                with = With::Pools;
                blocks += rows;
            } else if let Some(choice) = self.choice(stream, pass, x, scratch, blocks) {
                chosen = if pass.pools > KEPT_POOLS {
                    Chosen::Floors
                } else {
                    Chosen::Picks
                };
                with = With::Choice;
                blocks += rows * (choice.scorers as usize + 1);
                a.choice = choice;
            }
        }
        let grid = LaunchConfig {
            grid_dim: (blocks as u32, 1, 1),
            block_dim: (HEADS_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = stream.launch_builder(&self.front[with as usize][format_index(caches.format)]);
        b.arg(&a);
        // SAFETY: lengths checked; a block writes its own head's rows, its
        // own cache row, its own pool, its own chunk of the scores or its
        // row's picks, and the slots' extents are the caller's contract. Only
        // a row's choice waits, for blocks before it that wait for nothing.
        unsafe {
            if with == With::Choice {
                b.launch_cooperative(grid)
            } else {
                b.launch(grid)
            }
        }?;
        Ok(chosen)
    }

    /// The launch's part in the selection of a pass that needs one, beside
    /// `blocks` others; `None` where the card or the scratch has no room.
    fn choice(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        x: &IndexerInputs,
        scratch: &Hy4Scratch,
        blocks: usize,
    ) -> Option<Choice> {
        let (step, stride, rank) = if pass.pools > KEPT_POOLS {
            let step = pass.pools.div_ceil(SAMPLED);
            (step, LIST_WORDS, floor_rank(step))
        } else {
            (1, score_stride(pass.pools), PICKS)
        };
        let places = pass.pools / step;
        let room = (RESIDENT * self.multiprocessors).saturating_sub(blocks + pass.rows);
        let scorers = (room / pass.rows).min(places.div_ceil(WARPS * CHUNK));
        let fits = scorers > 0 && scratch.scores.len() >= pass.rows * stride;
        let at = ByPools::new(pass, x, scratch.scores.len()).map_or(0, |by| by.own());
        (pass.pools > PICKS && fits).then(|| Choice {
            index_q: Cuda::address(x.queries, stream),
            index_w: Cuda::address(x.weights, stream),
            scores: Cuda::address(&scratch.scores, stream).element::<f32>(at),
            board: Cuda::address(&scratch.board, stream),
            picks: Cuda::address(&scratch.picks, stream),
            stride: stride as i64,
            chunk: places.div_ceil(scorers * WARPS).next_multiple_of(CHUNK) as i32,
            scorers: scorers as i32,
            step: step as i32,
            rank: rank as i32,
        })
    }
}
