//! Attention over the positions its indexer picks.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::kernels::NemoKernels;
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

/// One attention layer's caches for one sequence, as device addresses:
/// binary16 rows by position, `[capacity][256]` of keys and of values and
/// `[capacity][128]` of indexer keys.
#[derive(Debug, Clone, Copy)]
pub struct KeyValue {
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

    /// The positions rows past the budget read, `at.budget` ascending a row
    /// of `sel` `[rows][budget]` (`nemochonk::sparse_selection` over
    /// `nemochonk::indexer_score`); the rows before keep what `sel` had.
    ///
    /// `q` is `[rows][4][128]`, `w` `[rows][4]`, to be scaled by `scale`.
    /// The rows go through `scores` as many at a time as fit: it needs room
    /// for one row of every position.
    ///
    /// # Safety
    ///
    /// `index` must be the address of `at.first + at.rows` binary16 rows of
    /// 128 on `stream`'s device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn select(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        index: u64,
        scores: &mut CudaSlice<f32>,
        sel: &mut CudaSlice<i32>,
        at: Attend,
        scale: f32,
    ) -> Result<(), InklingError> {
        need("select q", q.len(), at.rows * INDEX_HEADS * INDEX_DIM)?;
        need("select w", w.len(), at.rows * INDEX_HEADS)?;
        need("select sel", sel.len(), at.rows * at.budget)?;
        let stride = at.first + at.rows;
        let mut row = at.dense_rows();
        if row == at.rows {
            return Ok(());
        }
        need("select scores", scores.len(), stride)?;
        let tile = scores.len() / stride;
        let (stride_i, budget_i) = (stride as i32, at.budget as i32);
        while row < at.rows {
            let rows = tile.min(at.rows - row);
            let visible = (at.first + row + 1) as i32;
            let qa = Cuda::address(q, stream).raw() + (4 * row * INDEX_HEADS * INDEX_DIM) as u64;
            let wa = Cuda::address(w, stream).raw() + (4 * row * INDEX_HEADS) as u64;
            let sa = Cuda::address(&*sel, stream).raw() + (4 * row * at.budget) as u64;
            let mut l = Cuda::launch(stream, &self.score);
            l.arg(&qa)
                .arg(&wa)
                .arg(&index)
                .arg(&mut *scores)
                .arg(&visible)
                .arg(&stride_i)
                .arg(&scale);
            // SAFETY: a thread a key below its row's own position, which
            // the caller vouches `index` holds, and a score below `stride`
            // of a row below `rows`; `q` and `w` hold the rows from `row`,
            // checked above, and are borrowed to here.
            unsafe { l.launch(cfg((stride.div_ceil(256), rows, 1), 256, 0)) }?;
            let mut l = Cuda::launch(stream, &self.select);
            l.arg(&*scores)
                .arg(&sa)
                .arg(&visible)
                .arg(&stride_i)
                .arg(&budget_i);
            // SAFETY: a block a row, which writes `budget` positions of its
            // own row of `sel`: it has more to pick from, being past the
            // dense rows.
            unsafe { l.launch(cfg((rows, 1, 1), 1024, 0)) }?;
            row += rows;
        }
        Ok(())
    }

    /// Splits of a row's keys that fill the card, for `at`: one once a
    /// pass has rows enough of its own, or keys too few to deal.
    pub fn attention_splits(at: Attend) -> usize {
        let keys = (at.first + at.rows).min(at.budget);
        (144 / at.rows.max(1)).clamp(1, keys.div_ceil(WINDOW).div_ceil(4).max(1))
    }

    /// Floats of the splits' sums that [`Self::attend`] needs for up to
    /// `rows` rows.
    pub fn attention_workspace(rows: usize) -> usize {
        // `rows * splits` is at most this for any shape.
        144.max(rows) * Q_HEADS * (HEAD_DIM + 2)
    }

    /// `softmax(q k^T * scale) v` for `at.rows` rows of [`Q_HEADS`] queries
    /// `[rows][16][256]`, binary16, over the positions `sel` lists (every
    /// one for the rows within the budget), into `out` `[rows][16][256]`.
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
        let mut l = Cuda::launch(stream, &self.attn);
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
