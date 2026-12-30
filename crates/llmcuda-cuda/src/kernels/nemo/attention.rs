//! Attention over the positions its indexer picks.

use std::sync::Arc;

use cudarc::driver::DeviceRepr;
use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::each::RowAt;
use super::kernels::NemoKernels;
use super::products::GEMV_MAX_ROWS;
use super::rows::MAX_ROW;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// The geometry the kernels are built for: query heads of 256 over one key
/// and value head, and indexer heads of 128 over one key.
pub const Q_HEADS: usize = 16;
pub const HEAD_DIM: usize = 256;
pub const INDEX_HEADS: usize = 4;
pub const INDEX_DIM: usize = 128;

/// Keys a window of the attention kernel reads. Mirrors `NA_KEYS`.
const WINDOW: usize = 16;
/// Blocks that the rows of a pass deal their keys to, and at most each row of
/// a narrow one, whatever rows are beside it.
const SPLITS: usize = 144;
const ROW_SPLITS: usize = 36;

/// The lowest bits of the digits a score is settled by, from the top.
/// `select.cuh` has their width.
const PICK_SHIFTS: [i32; 3] = [22, 11, 0];
/// The most blocks a tile's scores are dealt to, a row's at the most.
/// Mirrors `NS_SPLITS`.
const PICK_SPLITS: usize = 288;
/// The fewest scores worth a block.
const PICK_SPLIT_LEAST: usize = 1024;
/// Words a row is picked with. Mirrors `NS_STATE`.
pub(super) const PICK_WORDS: usize = 4 + (1 << 11) + 2 * PICK_SPLITS;

/// How a cache of keys or of values holds a row of [`HEAD_DIM`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheRow {
    /// Binary16.
    F16,
    /// llama.cpp's q8_0: the row's codes, then a binary16 scale for each 32.
    Q8_0,
}

impl CacheRow {
    /// Bytes of a row.
    pub const fn bytes(self) -> usize {
        match self {
            Self::F16 => 2 * HEAD_DIM,
            Self::Q8_0 => HEAD_DIM + HEAD_DIM / 16,
        }
    }
}

/// One attention layer's caches for one sequence, as device addresses: a
/// row a position, `[capacity]` of keys and of values in `row`, and
/// `[capacity][128]` of indexer keys in binary16.
#[derive(Debug, Clone, Copy)]
pub struct KeyValue {
    pub row: CacheRow,
    pub keys: u64,
    pub values: u64,
    pub index: u64,
    pub capacity: usize,
}

/// A pass's rows of one sequence: `rows` consecutive positions from
/// `first`, each reading at most `budget`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attend {
    pub first: usize,
    pub rows: usize,
    pub budget: usize,
}

impl Attend {
    /// Leading rows with no more than `budget` positions to read, which
    /// read them all.
    pub fn dense_rows(&self) -> usize {
        self.budget.saturating_sub(self.first).min(self.rows)
    }
}

/// How many scores each row of a tile picks among: `first` the first row's
/// and one more each after it, or `own` where that is zero. `NsSeen` of
/// `select.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct Seen {
    pub(super) first: i32,
    pub(super) own: [i32; GEMV_MAX_ROWS],
}

// SAFETY: `repr(C)`, with the field order and sizes of `select.cuh`'s.
unsafe impl DeviceRepr for Seen {}

impl NemoKernels {
    /// `(x - mean) / sqrt(var + eps) * w + b` a row of `[rows][n]`, into
    /// fp32 and/or binary16 (`nemochonk::layer_norm`).
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        out16: Option<&mut CudaSlice<u16>>,
        out32: Option<&mut CudaSlice<f32>>,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), InklingError> {
        if n > MAX_ROW {
            return Err(InklingError::Shape("a row the layer norm holds"));
        }
        need("layer norm x", x.len(), rows * n)?;
        need("layer norm w", w.len(), n)?;
        need("layer norm b", b.len(), n)?;
        let mut a16 = 0u64;
        let mut a32 = 0u64;
        if let Some(o) = &out16 {
            need("layer norm out16", o.len(), rows * n)?;
            a16 = Cuda::address(&**o, stream).raw();
        }
        if let Some(o) = &out32 {
            need("layer norm out32", o.len(), rows * n)?;
            a32 = Cuda::address(&**o, stream).raw();
        }
        if rows == 0 {
            return Ok(());
        }
        let n_i = n as i32;
        let mut l = Cuda::launch(stream, &self.layer_norm);
        l.arg(x)
            .arg(w)
            .arg(b)
            .arg(&a16)
            .arg(&a32)
            .arg(&n_i)
            .arg(&eps);
        // SAFETY: a block a row, lengths checked above; the outputs are
        // borrowed to here.
        unsafe { l.launch(cfg((rows, 1, 1), 1024, 0)) }?;
        Ok(())
    }

    /// The first `count` of `x` in binary16 at device address `to`.
    ///
    /// # Safety
    ///
    /// `to` must have room for `count` halves on `stream`'s device, which
    /// nothing else reads or writes before this launch is done.
    pub unsafe fn put16(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        to: u64,
        count: usize,
    ) -> Result<(), InklingError> {
        need("put16 x", x.len(), count)?;
        if count == 0 {
            return Ok(());
        }
        let count_i = count as i64;
        let mut l = Cuda::launch(stream, &self.put16);
        l.arg(x).arg(&to).arg(&count_i);
        // SAFETY: a thread an element below `count`; the caller vouches for
        // `to`.
        unsafe { l.launch(cfg((count.div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// `rows` of `x` `[rows][256]` into cache rows from device address `to`
    /// on.
    ///
    /// # Safety
    ///
    /// `to` must be 16-byte aligned, with room for `rows` rows of `row` on
    /// `stream`'s device, which nothing else reads or writes before this
    /// launch is done.
    pub unsafe fn append(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        row: CacheRow,
        to: u64,
        rows: usize,
    ) -> Result<(), InklingError> {
        need("append x", x.len(), rows * HEAD_DIM)?;
        if row == CacheRow::F16 {
            // SAFETY: the caller's, a row being so many halves.
            return unsafe { self.put16(stream, x, to, rows * HEAD_DIM) };
        }
        if rows == 0 {
            return Ok(());
        }
        let rows_i = rows as i32;
        let mut l = Cuda::launch(stream, &self.put_q8);
        l.arg(x).arg(&to).arg(&rows_i);
        let blocks = rows * HEAD_DIM / 32;
        // SAFETY: a thread a block of the `rows` rows `x` has; the caller
        // vouches for `to`.
        unsafe { l.launch(cfg((blocks.div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// The positions rows past the budget read, `at.budget` ascending a row
    /// of `sel` `[rows][budget]` (`nemochonk::sparse_selection` over
    /// `nemochonk::indexer_score`); the rows before keep what `sel` had.
    ///
    /// `q` is `[rows][4][128]`, `w` `[rows][4]`, to be scaled by `scale`.
    /// More than [`GEMV_MAX_ROWS`] rows are scored on the tensor cores, from
    /// queries rounded to binary16 in `q16`, as long as `q`; fewer as
    /// [`Self::select_each`] does, each row's scores the same whatever rows
    /// are beside it.
    /// The rows go through `scores` as many at a time as fit: it needs room
    /// for one row of every position. `work` is [`Self::pick_workspace`]
    /// words, zero before its first use and otherwise left alone.
    ///
    /// # Safety
    ///
    /// `kv.index` must be the address of `at.first + at.rows` binary16 rows
    /// of 128 on `stream`'s device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn select(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        q16: &mut CudaSlice<u16>,
        w: &CudaSlice<f32>,
        kv: KeyValue,
        scores: &mut CudaSlice<f32>,
        work: &mut CudaSlice<u32>,
        sel: &mut CudaSlice<i32>,
        at: Attend,
        scale: f32,
    ) -> Result<(), InklingError> {
        if at.rows <= GEMV_MAX_ROWS {
            let rows = RowAt::of(kv, at);
            let budget = at.budget;
            // SAFETY: the caller's, for each row.
            return unsafe {
                self.select_each(
                    stream,
                    q,
                    w,
                    &rows[..at.rows],
                    scores,
                    work,
                    sel,
                    budget,
                    scale,
                )
            };
        }
        need("select q", q.len(), at.rows * INDEX_HEADS * INDEX_DIM)?;
        need("select w", w.len(), at.rows * INDEX_HEADS)?;
        need("select sel", sel.len(), at.rows * at.budget)?;
        let stride = at.first + at.rows;
        let mut row = at.dense_rows();
        if row == at.rows {
            return Ok(());
        }
        need("select scores", scores.len(), stride)?;
        need("select work", work.len(), PICK_WORDS)?;
        let tile = (scores.len() / stride).min(work.len() / PICK_WORDS);
        let stride_i = stride as i32;
        let count = at.rows * INDEX_HEADS * INDEX_DIM;
        need("select q16", q16.len(), count)?;
        let to = Cuda::address(&*q16, stream).raw();
        // SAFETY: `q16` has the room, and is this call's.
        unsafe { self.put16(stream, q, to, count) }?;
        let index = kv.index;
        if Self::is_deep(at) && scores.len() >= Self::DEEP_LIST {
            // SAFETY: the caller's, for `index`.
            return unsafe { self.select_deep(stream, q16, w, index, scores, sel, at, scale) };
        }
        while row < at.rows {
            let rows = tile.min(at.rows - row);
            let seen = Seen {
                first: (at.first + row + 1) as i32,
                own: [0; GEMV_MAX_ROWS],
            };
            let rows_i = rows as i32;
            let qa = to + (2 * row * INDEX_HEADS * INDEX_DIM) as u64;
            let wa = Cuda::address(w, stream).raw() + (4 * row * INDEX_HEADS) as u64;
            let sa = Cuda::address(&*sel, stream).raw() + (4 * row * at.budget) as u64;
            let grid = (rows.div_ceil(32), stride.div_ceil(128), 1);
            let mut l = Cuda::launch(stream, &self.score_wide);
            l.arg(&qa)
                .arg(&wa)
                .arg(&index)
                .arg(&mut *scores)
                .arg(&rows_i)
                .arg(&stride_i)
                .arg(&scale);
            // SAFETY: keys below `stride`, which the caller vouches `index`
            // holds, and scores below it of rows below `rows`; the queries
            // and weights hold the rows from `row`, checked above, and are
            // borrowed to here.
            unsafe { l.launch(cfg(grid, 512, 0)) }?;
            // SAFETY: `sel` holds `rows` rows of `budget` at `sa`, checked
            // above, and `scores` a tile of `rows`.
            unsafe { self.pick(stream, scores, work, sa, rows, seen, stride, at.budget) }?;
            row += rows;
        }
        Ok(())
    }

    /// The best `budget` of the first scores of each row of `scores`
    /// `[rows][stride]`, as many as `seen` says, into `[rows][budget]` at
    /// `sel`. A row that sees none keeps what it has there.
    ///
    /// # Safety
    ///
    /// `sel` must have that room, a row must see more than `budget` or none,
    /// and `scores` and `work` must hold `rows` rows each.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn pick(
        &self,
        stream: &Arc<CudaStream>,
        scores: &CudaSlice<f32>,
        work: &mut CudaSlice<u32>,
        sel: u64,
        rows: usize,
        seen: Seen,
        stride: usize,
        budget: usize,
    ) -> Result<(), InklingError> {
        let splits = (PICK_SPLITS / rows).clamp(1, stride.div_ceil(PICK_SPLIT_LEAST));
        let by_split = cfg((splits, rows, 1), 256, 0);
        let (stride, budget) = (stride as i32, budget as i32);
        for shift in PICK_SHIFTS {
            let mut l = Cuda::launch(stream, &self.pick_digit);
            l.arg(scores)
                .arg(&mut *work)
                .value(&seen)
                .arg(&stride)
                .arg(&shift);
            // SAFETY: a block a split of a row's scores, which reads those
            // alone and counts into the row's own words; the caller vouches
            // for the rows, here and below.
            unsafe { l.launch(by_split) }?;
            let mut l = Cuda::launch(stream, &self.pick_settle);
            l.arg(&mut *work).arg(&budget).arg(&shift);
            // SAFETY: a block a row, over the row's own words.
            unsafe { l.launch(cfg((rows, 1, 1), 256, 0)) }?;
        }
        let mut l = Cuda::launch(stream, &self.pick_count);
        l.arg(scores).arg(&mut *work).value(&seen).arg(&stride);
        // SAFETY: as the digits', two words a split.
        unsafe { l.launch(by_split) }?;
        let mut l = Cuda::launch(stream, &self.pick_write);
        l.arg(scores)
            .arg(&*work)
            .arg(&sel)
            .value(&seen)
            .arg(&stride)
            .arg(&budget);
        // SAFETY: the splits' counts, just made, put `budget` picks a row
        // one after another.
        unsafe { l.launch(by_split) }?;
        Ok(())
    }

    /// Words [`Self::select`] works in to pick for up to `rows` rows at
    /// once.
    pub fn pick_workspace(rows: usize) -> usize {
        rows * PICK_WORDS
    }

    /// Splits of a row's keys that fill the card, for `at`: one once a
    /// pass has rows enough of its own, or keys too few to deal. In a pass of
    /// at most [`GEMV_MAX_ROWS`] these are the last row's, and a row before
    /// it takes no more than it would alone.
    pub fn attention_splits(at: Attend) -> usize {
        Self::splits_for((at.first + at.rows).min(at.budget), at.rows)
    }

    /// The same for a pass of `rows` rows of which none reads more than
    /// `keys`.
    pub(super) fn splits_for(keys: usize, rows: usize) -> usize {
        let most = match rows {
            0..=GEMV_MAX_ROWS => ROW_SPLITS,
            _ => SPLITS / rows,
        };
        most.clamp(1, keys.div_ceil(WINDOW).div_ceil(4).max(1))
    }

    /// Floats of the splits' sums that [`Self::attend`] needs for up to
    /// `rows` rows.
    pub fn attention_workspace(rows: usize) -> usize {
        // `rows * splits` is at most this for any shape.
        let splits = SPLITS.max(GEMV_MAX_ROWS * ROW_SPLITS).max(rows);
        splits * Q_HEADS * (HEAD_DIM + 2)
    }

    /// `softmax(q k^T * scale) v` for `at.rows` rows of [`Q_HEADS`] queries
    /// `[rows][16][256]`, binary16, over the positions `sel` lists (every
    /// one for the rows within the budget), into `out` `[rows][16][256]`. In
    /// a pass of at most [`GEMV_MAX_ROWS`], which goes through
    /// [`Self::attend_each`], a row's bits are those of a pass of that row
    /// alone.
    ///
    /// # Safety
    ///
    /// `kv` must name caches of `at.first + at.rows` positions on
    /// `stream`'s device, and `sel` positions below each row's own.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attend(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<u16>,
        kv: KeyValue,
        sel: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        part: &mut CudaSlice<f32>,
        at: Attend,
        scale: f32,
    ) -> Result<(), InklingError> {
        if (1..=GEMV_MAX_ROWS).contains(&at.rows) {
            let rows = RowAt::of(kv, at);
            let budget = at.budget;
            // SAFETY: the caller's, for each row.
            return unsafe {
                self.attend_each(stream, q, &rows[..at.rows], sel, out, part, budget, scale)
            };
        }
        let row = Q_HEADS * HEAD_DIM;
        need("attend q", q.len(), at.rows * row)?;
        need("attend out", out.len(), at.rows * row)?;
        need("attend positions", kv.capacity, at.first + at.rows)?;
        if at.dense_rows() < at.rows {
            need("attend sel", sel.len(), at.rows * at.budget)?;
        }
        if at.rows == 0 {
            return Ok(());
        }
        let splits = Self::attention_splits(at);
        if splits > 1 {
            let sums = at.rows * splits * Q_HEADS * (HEAD_DIM + 2);
            need("attend workspace", part.len(), sums)?;
        }
        let (first, budget, splits_i) = (at.first as i32, at.budget as i32, splits as i32);
        let kernel = match kv.row {
            CacheRow::F16 => &self.attn,
            CacheRow::Q8_0 => &self.attn_q8,
        };
        let mut l = Cuda::launch(stream, kernel);
        l.arg(q)
            .arg(&kv.keys)
            .arg(&kv.values)
            .arg(sel)
            .arg(&mut *out)
            .arg(&mut *part)
            .arg(&first)
            .arg(&budget)
            .arg(&scale);
        // SAFETY: a block a split of a row; the caller vouches for the
        // caches and the lists, and the rest is checked above.
        unsafe { l.launch(cfg((splits, at.rows, 1), 64, 0)) }?;
        if splits > 1 {
            let mut l = Cuda::launch(stream, &self.attn_combine);
            l.arg(&*part).arg(&mut *out).arg(&splits_i);
            // SAFETY: a block a head of a row over the sums just launched.
            unsafe { l.launch(cfg((Q_HEADS, at.rows, 1), HEAD_DIM as u32, 0)) }?;
        }
        Ok(())
    }
}
