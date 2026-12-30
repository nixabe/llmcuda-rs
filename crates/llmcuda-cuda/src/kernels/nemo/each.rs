//! Attention of a pass of at most [`GEMV_MAX_ROWS`] rows, each of which names
//! the caches it reads and writes and the position it is at in them: the next
//! rows of one sequence, a row each of several, or some of both. A row has
//! the bits it has in a pass of its own.
//!
//! The rows' addresses are arguments of a launch and not a table on the
//! device: a few rows need no more, and there is nothing to keep up to date.

use std::sync::Arc;

use cudarc::driver::DeviceRepr;
use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::attention::{
    Attend, CacheRow, HEAD_DIM, INDEX_DIM, INDEX_HEADS, KeyValue, PICK_WORDS, Q_HEADS, Seen,
};
use super::kernels::NemoKernels;
use super::products::GEMV_MAX_ROWS;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// A row of a narrow pass: its sequence's caches of the layer, and the
/// position in them that is its own.
#[derive(Debug, Clone, Copy)]
pub struct RowAt {
    pub kv: KeyValue,
    pub at: usize,
}

impl RowAt {
    /// The rows of `at`, of the one sequence `kv` is of, in front.
    pub(super) fn of(kv: KeyValue, at: Attend) -> [Self; GEMV_MAX_ROWS] {
        core::array::from_fn(|r| Self {
            kv,
            at: at.first + r,
        })
    }
}

/// The null pointer that a kernel adds the addresses of a [`RowsArg`] to
/// (`attn.cuh` says why).
pub(super) const NOWHERE: u64 = 0;

/// `NemoRows` of `attn.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct RowsArg {
    keys: [u64; GEMV_MAX_ROWS],
    values: [u64; GEMV_MAX_ROWS],
    index: [u64; GEMV_MAX_ROWS],
    seen: [i32; GEMV_MAX_ROWS],
}

// SAFETY: `repr(C)`, with the field order and sizes of `attn.cuh`'s
// `NemoRows`, whose addresses are 64-bit.
unsafe impl DeviceRepr for RowsArg {}

impl RowsArg {
    /// `rows` as the kernels take them, and how their caches hold a row.
    fn new(rows: &[RowAt]) -> Result<(Self, CacheRow), InklingError> {
        let Some(first) = rows.first().filter(|_| rows.len() <= GEMV_MAX_ROWS) else {
            return Err(InklingError::Shape("one row to a narrow pass's"));
        };
        let mut arg = Self::default();
        for (r, row) in rows.iter().enumerate() {
            if row.kv.row != first.kv.row {
                return Err(InklingError::Shape("rows of caches in one format"));
            }
            need("a row's cache", row.kv.capacity, row.at + 1)?;
            arg.keys[r] = row.kv.keys;
            arg.values[r] = row.kv.values;
            arg.index[r] = row.kv.index;
            arg.seen[r] = row.at as i32 + 1;
        }
        Ok((arg, first.kv.row))
    }
}

impl NemoKernels {
    /// The keys and the values of `rows`, `[rows][256]` each, into their
    /// places in the rows' caches: [`Self::append`]'s bytes.
    ///
    /// # Safety
    ///
    /// Every row's `kv` must name caches of its capacity on `stream`'s
    /// device, 16-byte aligned, in which nothing else reads or writes its
    /// position before this launch is done.
    pub unsafe fn append_each(
        &self,
        stream: &Arc<CudaStream>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        rows: &[RowAt],
    ) -> Result<(), InklingError> {
        need("append k", k.len(), rows.len() * HEAD_DIM)?;
        need("append v", v.len(), rows.len() * HEAD_DIM)?;
        let (arg, row) = RowsArg::new(rows)?;
        let (kernel, threads) = match row {
            CacheRow::F16 => (&self.put_each, HEAD_DIM),
            CacheRow::Q8_0 => (&self.put_q8_each, 32),
        };
        let mut l = Cuda::launch(stream, kernel);
        l.arg(k).arg(v).arg(&NOWHERE).value(&arg);
        // SAFETY: a block a row, which writes the row's own position, within
        // its capacity; the caller vouches for the caches.
        unsafe { l.launch(cfg((rows.len(), 1, 1), threads as u32, 0)) }?;
        Ok(())
    }

    /// The index key of each of `rows` into its place in the row's cache:
    /// [`Self::layer_norm`] of `x` `[rows][128]`, in binary16.
    ///
    /// # Safety
    ///
    /// As [`Self::append_each`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn index_each(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        rows: &[RowAt],
        eps: f32,
    ) -> Result<(), InklingError> {
        need("index x", x.len(), rows.len() * INDEX_DIM)?;
        need("index w", w.len(), INDEX_DIM)?;
        need("index b", b.len(), INDEX_DIM)?;
        let (arg, _) = RowsArg::new(rows)?;
        let mut l = Cuda::launch(stream, &self.index_each);
        l.arg(x).arg(w).arg(b).arg(&NOWHERE).value(&arg).arg(&eps);
        // SAFETY: as in `append_each`.
        unsafe { l.launch(cfg((rows.len(), 1, 1), 1024, 0)) }?;
        Ok(())
    }

    /// [`Self::select`] for `rows`, in fp32: the positions each of them that
    /// sees more than `budget` reads, into its row of `sel` `[rows][budget]`.
    /// The others' rows stay as they are.
    ///
    /// # Safety
    ///
    /// Every row's `kv.index` must be the address of the index keys of its
    /// own position and all before it, on `stream`'s device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn select_each(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        rows: &[RowAt],
        scores: &mut CudaSlice<f32>,
        work: &mut CudaSlice<u32>,
        sel: &mut CudaSlice<i32>,
        budget: usize,
        scale: f32,
    ) -> Result<(), InklingError> {
        need("select q", q.len(), rows.len() * INDEX_HEADS * INDEX_DIM)?;
        need("select w", w.len(), rows.len() * INDEX_HEADS)?;
        need("select sel", sel.len(), rows.len() * budget)?;
        let lists = |row: &&RowAt| row.at + 1 > budget;
        let Some(stride) = rows.iter().filter(lists).map(|row| row.at + 1).max() else {
            return Ok(());
        };
        need("select scores", scores.len(), stride)?;
        need("select work", work.len(), PICK_WORDS)?;
        let tile = (scores.len() / stride).min(work.len() / PICK_WORDS);
        let stride_i = stride as i32;
        for (i, rows) in rows.chunks(tile).enumerate() {
            let row = i * tile;
            let (mut arg, _) = RowsArg::new(rows)?;
            for (seen, row) in arg.seen.iter_mut().zip(rows) {
                if !lists(&row) {
                    *seen = 0;
                }
            }
            let from = (4 * row * INDEX_HEADS) as u64;
            let qa = Cuda::address(q, stream).raw() + from * INDEX_DIM as u64;
            let wa = Cuda::address(w, stream).raw() + from;
            let sa = Cuda::address(&*sel, stream).raw() + (4 * row * budget) as u64;
            let mut l = Cuda::launch(stream, &self.score);
            l.arg(&qa).arg(&wa).arg(&NOWHERE).value(&arg);
            l.arg(&mut *scores);
            l.arg(&stride_i).arg(&scale);
            // SAFETY: a row's keys up to its own, which the caller vouches
            // for, and scores below `stride` of rows of the tile; the queries
            // and weights hold the rows from `row`, checked above, and are
            // borrowed to here.
            unsafe { l.launch(cfg((stride.div_ceil(256), rows.len(), 1), 256, 0)) }?;
            let seen = Seen {
                first: 0,
                own: arg.seen,
            };
            // SAFETY: `sel` holds the tile's rows of `budget` at `sa`, and
            // `scores` and `work` a tile of them, checked above; a row has
            // more scores than `budget`, or none.
            unsafe { self.pick(stream, scores, work, sa, rows.len(), seen, stride, budget) }?;
        }
        Ok(())
    }

    /// [`Self::attend`] for `rows`: over every position up to a row's own
    /// while they are no more than `budget`, and over those its row of `sel`
    /// lists after that.
    ///
    /// # Safety
    ///
    /// Every row's `kv` must name caches that hold its own position and all
    /// before it, on `stream`'s device, and its list positions below that.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attend_each(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<u16>,
        rows: &[RowAt],
        sel: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        part: &mut CudaSlice<f32>,
        budget: usize,
        scale: f32,
    ) -> Result<(), InklingError> {
        let row = Q_HEADS * HEAD_DIM;
        need("attend q", q.len(), rows.len() * row)?;
        need("attend out", out.len(), rows.len() * row)?;
        let (arg, format) = RowsArg::new(rows)?;
        let most = rows.iter().map(|row| row.at + 1).max().unwrap_or(0);
        if most > budget {
            need("attend sel", sel.len(), rows.len() * budget)?;
        }
        // The longest row's: one with less to read takes no more of them than
        // it would alone.
        let splits = Self::splits_for(most.min(budget), rows.len());
        if splits > 1 {
            let sums = rows.len() * splits * Q_HEADS * (HEAD_DIM + 2);
            need("attend workspace", part.len(), sums)?;
        }
        let (budget, splits_i) = (budget as i32, splits as i32);
        let kernel = match format {
            CacheRow::F16 => &self.attn_each,
            CacheRow::Q8_0 => &self.attn_q8_each,
        };
        let mut l = Cuda::launch(stream, kernel);
        l.arg(q).arg(&NOWHERE).value(&arg).arg(sel);
        l.arg(&mut *out).arg(&mut *part);
        l.arg(&budget).arg(&scale);
        // SAFETY: a block a split of a row; the caller vouches for the caches
        // and the lists, and the rest is checked above.
        unsafe { l.launch(cfg((splits, rows.len(), 1), 64, 0)) }?;
        if splits > 1 {
            let mut l = Cuda::launch(stream, &self.attn_combine_each);
            l.arg(&*part).arg(&mut *out).arg(&splits_i);
            l.value(&arg).arg(&budget);
            // SAFETY: a block a head of a row over the sums just launched.
            unsafe { l.launch(cfg((Q_HEADS, rows.len(), 1), HEAD_DIM as u32, 0)) }?;
        }
        Ok(())
    }
}
