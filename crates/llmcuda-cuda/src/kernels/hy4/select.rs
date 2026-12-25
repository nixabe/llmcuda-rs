//! The indexer: a pass's pool keys, and which pools its rows read.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, Collective, DeviceAddress, KernelLaunch, LaunchDims, PushArg};

use super::cache::OPEN_RING_ROWS;
use super::kernels::{Hy4Kernels, dims};
use super::layer::{IndexerInputs, IndexerWeights, LayerCaches, PassView};
use super::pass::SIFT_ROWS;
use super::{Hy4Error, INDEX_DIM, PICKS, need};
use crate::backend::Cuda;
use crate::comm::Comm;

/// Threads of a selection block. Mirrors `HY_PICK_THREADS`.
const PICK_THREADS: u32 = 512;

/// Pools a row may see and have every score kept, to pick from in one
/// block's registers: `HY_PICK_THREADS * HY_HELD`.
pub(super) const KEPT_POOLS: usize = 8_192;

/// Words of the list of a row that sees more. Mirrors `HY_LIST_WORDS`.
pub(super) const LIST_WORDS: usize = 8_192;

/// Pools of a row scored for its floor, at most. Mirrors `HY_SAMPLED`.
pub(super) const SAMPLED: usize = 8_192;

/// The rank in a sample, one pool of every `step`, that stands for at least
/// 511 of all the pools: `r - 5 sqrt(r)` of the sample do, five deviations of
/// a count whose mean is `r`.
pub(super) fn floor_rank(step: usize) -> usize {
    let root = (5.0 + (25.0 + 4.0 * PICKS as f64 / step as f64).sqrt()) / 2.0;
    (root * root).ceil() as usize
}

/// Fewest rows of a pass whose selection cards share: fewer are over before
/// the picks have crossed.
const SHARED_ROWS: usize = 64;

/// Fewest pools a row of such a pass sees for the cards to share its scan, a
/// run of the pools each: here a row by itself gains a tenth of its layer, and
/// three rows as much as their lists take to cross.
const SHARED_POOLS: usize = 65_536;

/// Warps of a scoring block.
const SCORE_WARPS: usize = 4;

/// Rows to pick for: three arguments in this order, of which the kernels make
/// a `HyRows`.
#[derive(Clone, Copy)]
pub(super) struct Rows {
    /// None, or a list the device has made of the pass rows that are left:
    /// how many, and then they.
    named: DeviceAddress,
    /// The first and the end, of the pass or of those on the list.
    first: i32,
    end: i32,
}

impl From<Range<usize>> for Rows {
    fn from(run: Range<usize>) -> Self {
        Self::named(DeviceAddress::from_raw(0), run)
    }
}

impl Rows {
    pub(super) fn named(named: DeviceAddress, run: Range<usize>) -> Self {
        Self {
            named,
            first: run.start as i32,
            end: run.end as i32,
        }
    }

    /// At most as many as there are.
    fn len(self) -> usize {
        (self.end - self.first) as usize
    }
}

/// The scoring kernels' grid over `rows` rows and `pools` pools.
struct Grid {
    /// Which of the kernels: one row a warp, two, or two of those named.
    kernel: usize,
    warps: usize,
    groups: usize,
    /// Pools a warp walks: few enough that a narrow pass fills the card,
    /// enough that a wide one does not turn its queries for nothing.
    chunk: usize,
}

impl Grid {
    fn new(rows: Rows, pools: usize) -> Self {
        let (named, rows) = (rows.named.raw() != 0, rows.len());
        let pairs = named || rows > 2 * SCORE_WARPS;
        let warps = SCORE_WARPS.min(rows);
        let groups = rows.div_ceil(warps << usize::from(pairs));
        let chunk = (pools * groups)
            .div_ceil(288)
            .min(pools.div_ceil(4))
            .next_multiple_of(16)
            .clamp(64, 4_096);
        Self {
            kernel: usize::from(pairs) + usize::from(named),
            warps,
            groups,
            chunk,
        }
    }

    fn dims(&self, pools: usize) -> LaunchDims {
        dims(
            (self.groups, pools.div_ceil(self.chunk), 1),
            self.warps as u32 * 32,
        )
    }
}

/// The cards that each list a run of the pools for the rows of a pass, a
/// card's lists behind those of the ranks before it.
pub(super) struct ByPools<'a> {
    comm: &'a Comm,
    /// Words of a card's lists.
    each: usize,
}

impl<'a> ByPools<'a> {
    /// `None` where each lists all of them. `lists` is the words there are.
    pub(super) fn new(pass: &PassView, x: &IndexerInputs<'a>, lists: usize) -> Option<Self> {
        let comm = x.among.filter(|comm| comm.size() > 1)?;
        let each = pass.rows * LIST_WORDS;
        let fits = each * comm.size() <= lists;
        (fits && pass.rows < SHARED_ROWS && pass.pools >= SHARED_POOLS)
            .then_some(Self { comm, each })
    }

    /// Where this card's lists begin.
    pub(super) fn own(&self) -> usize {
        self.comm.rank() * self.each
    }

    /// This card's rank, and how many there are.
    fn cards(&self) -> (usize, usize) {
        (self.comm.rank(), self.comm.size())
    }
}

/// Entries a row of the scores takes for `pools` pools.
pub(super) const fn score_stride(pools: usize) -> usize {
    pools.next_multiple_of(8)
}

impl Hy4Kernels {
    /// Write the keys of the pools the pass completes, and its members to
    /// their sequences' rings. `raw` is `indexer_k`'s output,
    /// `[rows][128]`.
    pub fn update_pools(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        ix: &IndexerWeights,
        raw: &CudaSlice<f32>,
    ) -> Result<(), Hy4Error> {
        ix.check(raw, pass.rows)?;
        if pass.rows == 0 {
            return Ok(());
        }
        // Two launches where a wide pass's members would land on ones its
        // first pool still reads.
        let kernels: &[_] = if pass.longest <= OPEN_RING_ROWS {
            &[&self.pools_and_ring]
        } else {
            &[&self.pools, &self.ring]
        };
        for kernel in kernels {
            let mut b = Cuda::launch(stream, kernel);
            b.arg(raw)
                .arg(ix.tensors)
                .arg(pass.sparse_turns)
                .arg(pass.table)
                .arg(&caches.slots)
                .arg(&ix.eps);
            // SAFETY: lengths checked; a block a row, and one a pool writes;
            // the slots' extents are the caller's contract.
            unsafe { b.launch(dims((pass.rows, 1, 1), 2 * INDEX_DIM as u32)) }?;
        }
        Ok(())
    }

    /// Every score of the pass rows `run`, `[run][stride]`, `stride` being
    /// [`PassView::pools`] to the next multiple of eight. The scores of a
    /// row's own pool and later ones are not written, nor any of a row that
    /// sees no more than 511.
    ///
    /// The selection of a long sequence keeps no such thing; its scores are
    /// these, to the bit.
    pub fn score_pools(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        x: &IndexerInputs,
        run: Range<usize>,
        scores: &mut CudaSlice<f32>,
    ) -> Result<(), Hy4Error> {
        let stride = score_stride(pass.pools);
        self.score_places(stream, pass, caches, x, run.into(), (1, stride), scores, 0)
    }

    /// [`Self::score_pools`] at one pool of every `step`, `stride` a row from
    /// `at` on.
    #[allow(clippy::too_many_arguments)]
    fn score_places(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        x: &IndexerInputs,
        rows: Rows,
        (step, stride): (usize, usize),
        scores: &mut CudaSlice<f32>,
        at: usize,
    ) -> Result<(), Hy4Error> {
        x.check(pass.rows)?;
        need("pass rows", pass.rows, rows.end as usize)?;
        need("indexer scores", scores.len(), at + rows.len() * stride)?;
        let places = pass.pools / step;
        if rows.len() == 0 || places == 0 {
            return Ok(());
        }
        debug_assert!(places <= stride);
        let grid = Grid::new(rows, places);
        let (chunk, step, stride) = (grid.chunk as i32, step as i32, stride as i64);
        let scores = Cuda::address(scores, stream).element::<f32>(at);
        let mut b = Cuda::launch(stream, &self.score[grid.kernel]);
        b.arg(x.queries)
            .arg(x.weights)
            .arg(pass.sparse_turns)
            .arg(pass.table)
            .arg(&caches.slots)
            .arg(&scores)
            .arg(&rows.named)
            .arg(&rows.first)
            .arg(&rows.end)
            .arg(&chunk)
            .arg(&step)
            .arg(&stride);
        // SAFETY: lengths checked; a warp writes its own rows' chunk.
        unsafe { b.launch(grid.dims(places)) }?;
        Ok(())
    }

    /// The pools every row reads besides its own, `[rows][511]` ascending,
    /// exactly the best of the scores, ties to the earlier. A row that sees
    /// no more than 511 has nothing written, and nothing runs when none sees
    /// more.
    ///
    /// `scores` is scratch, for the scores of at least one row at
    /// [`PassView::pools`]; as many rows as fit are done at a time.
    ///
    /// Cards that share it ([`IndexerInputs::among`]) all call it alike and
    /// all have every row's picks; `picks` then has room for as many rows as
    /// the cards have in equal parts.
    pub fn select(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        x: &IndexerInputs,
        scores: &mut CudaSlice<f32>,
        picks: &mut CudaSlice<i32>,
    ) -> Result<(), Hy4Error> {
        if pass.pools <= PICKS || pass.rows == 0 {
            return Ok(());
        }
        x.check(pass.rows)?;
        need("indexer picks", picks.len(), pass.rows * PICKS)?;
        let others = |comm: &&Comm| comm.size() > 1 && pass.rows >= SHARED_ROWS;
        let Some(comm) = x.among.filter(others) else {
            return self.select_rows(stream, pass, caches, x, 0..pass.rows, scores, picks);
        };
        let each = pass.rows.div_ceil(comm.size());
        need("indexer picks", picks.len(), each * comm.size() * PICKS)?;
        let part = |rank: usize| (rank * each).min(pass.rows);
        let own = part(comm.rank())..part(comm.rank() + 1);
        self.select_rows(stream, pass, caches, x, own, scores, picks)?;
        comm.all_gather(picks, 0, each * PICKS)
            .map_err(|e| Hy4Error::Exchange(e.to_string()))
    }

    /// [`Self::select`] for the pass rows `rows`.
    #[allow(clippy::too_many_arguments)]
    fn select_rows(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        x: &IndexerInputs,
        rows: Range<usize>,
        scores: &mut CudaSlice<f32>,
        picks: &mut CudaSlice<i32>,
    ) -> Result<(), Hy4Error> {
        let stride = score_stride(pass.pools);
        need("indexer scores", scores.len(), stride)?;
        if pass.pools > KEPT_POOLS {
            let slice = scores.len() / LIST_WORDS;
            let deep = |rows: Range<usize>, scores: &mut _, picks: &mut _| {
                rows.clone().step_by(slice).try_for_each(|from| {
                    let run = from..rows.end.min(from + slice);
                    self.select_deep(stream, pass, caches, x, run.into(), scores, picks)
                })
            };
            let mut from = rows.start;
            for run in pass.runs.of(SIFT_ROWS) {
                let run = run.start.max(rows.start)..run.end.min(rows.end);
                if run.len() >= SIFT_ROWS
                    && self.select_sifted(stream, pass, caches, x, run.clone(), scores, picks)?
                {
                    deep(from..run.start, scores, picks)?;
                    from = run.end;
                }
            }
            return deep(from..rows.end, scores, picks);
        }
        // Whole blocks of pairs, where they fit.
        let fits = scores.len() / stride;
        let whole = fits / (2 * SCORE_WARPS) * (2 * SCORE_WARPS);
        let slice = if whole > 0 { whole } else { fits };
        for from in rows.clone().step_by(slice) {
            let run = from..rows.end.min(from + slice);
            self.score_pools(stream, pass, caches, x, run.clone(), scores)?;
            let (row0, stride) = (from as i32, stride as i64);
            let mut b = Cuda::launch(stream, &self.pick);
            b.arg(&*scores)
                .arg(pass.table)
                .arg(&mut *picks)
                .arg(&row0)
                .arg(&stride);
            // SAFETY: a block a row, writing that row's picks.
            unsafe { b.launch(dims((run.len(), 1, 1), PICK_THREADS)) }?;
        }
        Ok(())
    }

    /// [`Self::select`] for `rows`, with a list of [`LIST_WORDS`] a row in
    /// `lists` instead of its scores.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_deep(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        x: &IndexerInputs,
        rows: Rows,
        lists: &mut CudaSlice<f32>,
        picks: &mut CudaSlice<i32>,
    ) -> Result<(), Hy4Error> {
        let step = pass.pools.div_ceil(SAMPLED);
        let at = ByPools::new(pass, x, lists.len()).map_or(0, |by| by.own());
        self.score_places(stream, pass, caches, x, rows, (step, LIST_WORDS), lists, at)?;
        let (step, rank) = (step as i32, floor_rank(step) as i32);
        let own = Cuda::address(lists, stream).element::<f32>(at);
        let mut b = Cuda::launch(stream, &self.floor);
        b.arg(pass.table)
            .arg(&own)
            .arg(&rows.named)
            .arg(&rows.first)
            .arg(&rows.end)
            .arg(&step)
            .arg(&rank);
        // SAFETY: a block reads its row's sample and writes its list's head.
        unsafe { b.launch(dims((rows.len(), 1, 1), PICK_THREADS)) }?;
        self.select_listed(stream, pass, caches, x, rows, lists, picks)
    }

    /// The rest of it, for rows whose lists have their floors. Cards that
    /// share the scan ([`ByPools`]) list some of the pools each and give each
    /// other the lists.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_listed(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        x: &IndexerInputs,
        rows: Rows,
        lists: &mut CudaSlice<f32>,
        picks: &mut CudaSlice<i32>,
    ) -> Result<(), Hy4Error> {
        let by = ByPools::new(pass, x, lists.len());
        let (rank, cards) = by.as_ref().map_or((0, 1), ByPools::cards);
        let grid = Grid::new(rows, pass.pools.div_ceil(cards));
        let chunks = pass.pools.div_ceil(grid.chunk);
        let part = |rank: usize| (rank * chunks.div_ceil(cards)).min(chunks);
        let (first, beyond) = (part(rank), part(rank + 1));
        let own = Cuda::address(lists, stream).element::<f32>(by.as_ref().map_or(0, ByPools::own));
        let (chunk, first_chunk) = (grid.chunk as i32, first as i32);
        let mut b = Cuda::launch(stream, &self.scan[grid.kernel]);
        b.arg(x.queries)
            .arg(x.weights)
            .arg(pass.sparse_turns)
            .arg(pass.table)
            .arg(&caches.slots)
            .arg(&own)
            .arg(&rows.named)
            .arg(&rows.first)
            .arg(&rows.end)
            .arg(&chunk)
            .arg(&first_chunk);
        if beyond > first {
            // SAFETY: the callers check the lengths; a list's places are
            // handed out by its count, and none is written past its end.
            unsafe { b.launch(grid.dims((beyond - first) * grid.chunk)) }?;
        }
        if let Some(by) = &by {
            by.comm
                .all_gather(lists, 0, by.each)
                .map_err(|e| Hy4Error::Exchange(e.to_string()))?;
        }

        let (parts, apart) = (cards as i32, rows.len() as i32);
        let mut b = Cuda::launch(stream, &self.choose);
        b.arg(x.queries)
            .arg(x.weights)
            .arg(pass.sparse_turns)
            .arg(pass.table)
            .arg(&caches.slots)
            .arg(lists)
            .arg(picks)
            .arg(&rows.named)
            .arg(&rows.first)
            .arg(&rows.end)
            .arg(&parts)
            .arg(&apart);
        // SAFETY: a block a row, writing that row's list and picks.
        unsafe { b.launch(dims((rows.len(), 1, 1), PICK_THREADS)) }?;
        Ok(())
    }
}
