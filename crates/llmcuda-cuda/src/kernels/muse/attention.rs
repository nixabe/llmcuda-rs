//! Attention over a piece's rows, and over one row of each of several sequences.

use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::kernels::{HEAD_DIM, MuseKernels};
use super::shape::{Act22, AttnShape, Gate, need_planes, opt_out, push, push_planes};
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// Query heads a KV head serves in the decode attention: one MMA tile.
pub const DECODE_GROUP: usize = 16;

/// Query rows a prefill attention block covers. Mirrors `MP_QT`.
const PREFILL_ROWS: usize = 16;

/// Query heads a prefill attention block covers. Mirrors `MP_HPB`.
pub(super) const PREFILL_HEADS: usize = 8;

/// Most runs a prefill attention block's keys are cut into.
pub const PREFILL_MAX_RUNS: usize = 4;

/// Floats one run leaves a row and head. Mirrors `MA_D + 2`.
const PREFILL_PART_FLOATS: usize = HEAD_DIM + 2;

/// Floats of prefill attention workspace for pieces of up to `rows` rows:
/// [`PREFILL_MAX_RUNS`] runs' parts.
pub const fn prefill_workspace(rows: usize, q_heads: usize) -> usize {
    PREFILL_MAX_RUNS * rows * q_heads * PREFILL_PART_FLOATS
}

/// Splits a decode attention block runs. Mirrors `MD_WARPS`.
const DECODE_WARPS: usize = 4;

/// Most splits a row's keys are cut into. Mirrors `MD_MAX_SPLITS`.
pub const DECODE_MAX_SPLITS: usize = 1024;

/// Floats one split leaves for its sixteen heads. Mirrors
/// `MD_SPLIT_FLOATS`.
const DECODE_SPLIT_FLOATS: usize = 16 * (HEAD_DIM + 2);

/// Keys one split of the decode attention takes at `visible` keys: a
/// function of the row's own depth only. Mirrors `muse_decode_chunk`.
pub const fn decode_chunk(visible: usize) -> usize {
    let c = visible.div_ceil(DECODE_MAX_SPLITS).next_multiple_of(64);
    if c < 64 { 64 } else { c }
}

/// Splits the decode attention cuts `visible` keys into.
pub const fn decode_splits(visible: usize) -> usize {
    visible.div_ceil(decode_chunk(visible))
}

/// The most splits a row of at most `most` visible keys is cut into: what a
/// workspace has to hold for every depth up to there.
///
/// Not [`decode_splits`]`(most)`. A split takes 64 more keys each time there
/// would be over [`DECODE_MAX_SPLITS`] of them, and the number of splits
/// falls there: 614,400 keys are 960, and 65,536 are 1,024.
pub const fn decode_splits_within(most: usize) -> usize {
    if most >= DECODE_MAX_SPLITS * 64 {
        DECODE_MAX_SPLITS
    } else {
        decode_splits(most)
    }
}

/// Floats of decode attention workspace for `rows` rows of at most
/// `max_splits` splits: a part of four splits, merged on the way out.
pub const fn decode_workspace(rows: usize, kv_heads: usize, max_splits: usize) -> usize {
    rows * kv_heads * max_splits.div_ceil(DECODE_WARPS) * DECODE_SPLIT_FLOATS
}

impl MuseKernels {
    /// Runs a prefill attention launch of `rows` rows at `first` cuts each
    /// block's keys into: what balances the card's waves, against what the
    /// merge costs. A function of the shape and the card only, so a piece
    /// gives the same bits wherever it is cut the same way.
    pub fn prefill_runs(&self, rows: usize, first: usize, shape: AttnShape) -> usize {
        let blocks = rows.div_ceil(PREFILL_ROWS) * (shape.q_heads / PREFILL_HEADS).max(1);
        let mean = first + rows / 2;
        let keys = if shape.window > 0 {
            mean.min(shape.window)
        } else {
            mean
        };
        let tiles = keys / 32 + 1;
        // In tiles a block works through: whole waves of one block an SM,
        // and the merge, whose traffic is about a tile of a wave for every
        // 32 rows a run.
        let cost = |runs: usize| {
            let waves = (blocks * runs).div_ceil(self.sms);
            let merge = if runs > 1 { runs * rows / 32 } else { 0 };
            waves * (tiles.div_ceil(runs) + 2) + merge
        };
        (1..=PREFILL_MAX_RUNS).min_by_key(|&r| cost(r)).unwrap_or(1)
    }

    /// Prefill attention for one sequence's `rows` rows at positions
    /// `first ..`, whose keys and values are already in the caches `k` and
    /// `v`. `q` is binary16 `[rows][q_heads][128]`; the output, `[rows]
    /// [q_heads * 128]`, is multiplied by `sigmoid` of `gate` when given.
    /// With `runs`, a workspace of [`prefill_workspace`] floats for at
    /// least `rows` and a count up to [`PREFILL_MAX_RUNS`] (what
    /// [`Self::prefill_runs`] picks), the keys are cut into that many runs,
    /// merged by a second launch.
    ///
    /// # Safety
    /// `k` and `v` must be live caches of `kv_heads * 128` binary16 a slot
    /// holding every slot `p & shape.mask` for `p` in `0 ..= first + rows -
    /// 1` the window reaches.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_prefill(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<u16>,
        k: DeviceAddress,
        v: DeviceAddress,
        gate: Option<Gate<'_>>,
        out16: Option<&mut CudaSlice<u16>>,
        out32: Option<&mut CudaSlice<f32>>,
        runs: Option<(&mut CudaSlice<f32>, usize)>,
        rows: usize,
        first: usize,
        shape: AttnShape,
    ) -> Result<(), InklingError> {
        shape.check()?;
        let width = shape.q_heads * HEAD_DIM;
        need("attn q", q.len(), rows * width)?;
        let (mut ws, runs) = match runs {
            Some((w, r)) => {
                if r == 0 || r > PREFILL_MAX_RUNS {
                    return Err(InklingError::Shape("between one run and the most"));
                }
                need(
                    "attn prefill ws",
                    w.len(),
                    prefill_workspace(rows, shape.q_heads),
                )?;
                (Some(w), r)
            }
            None => (None, 1),
        };
        if let Some(g) = &gate {
            need(
                "attn gate",
                g.buf.len(),
                (rows.max(1) - 1) * g.stride + g.offset + width,
            )?;
        }
        if let Some(o) = &out16 {
            need("attn out16", o.len(), rows * width)?;
        }
        if let Some(o) = &out32 {
            need("attn out32", o.len(), rows * width)?;
        }
        if rows == 0 {
            return Ok(());
        }
        let null = 0u64;
        let gate_addr = gate
            .as_ref()
            .map(|g| Cuda::address(g.buf, stream).byte_add(4 * g.offset));
        let gate_stride = gate.as_ref().map_or(0, |g| g.stride as i32);
        let ints = [
            rows as i32,
            first as i32,
            shape.q_heads as i32,
            shape.kv_heads as i32,
            shape.window as i32,
        ];
        let mut l = Cuda::launch(stream, &self.attn_prefill);
        l.arg(q).arg(&k).arg(&v);
        match &gate_addr {
            Some(a) => l.arg(a),
            None => l.arg(&null),
        };
        l.arg(&gate_stride);
        if runs > 1 {
            l.arg(&null).arg(&null);
            match &mut ws {
                Some(w) => l.arg(&mut **w),
                None => l.arg(&null),
            };
        } else {
            push(&mut l, opt_out(&out16, &null));
            push(&mut l, opt_out(&out32, &null));
            l.arg(&null);
        }
        l.arg(&ints[0])
            .arg(&ints[1])
            .arg(&ints[2])
            .arg(&ints[3])
            .arg(&ints[4])
            .arg(&shape.mask)
            .arg(&shape.scale);
        let grid = (
            rows.div_ceil(PREFILL_ROWS),
            shape.q_heads / PREFILL_HEADS,
            runs,
        );
        // SAFETY: a block a (16-row tile, eight heads, run of keys); it reads
        // its rows' queries and gates and writes their outputs, or its run's
        // part of `ws`, inside the lengths checked above, and reads cache
        // slots the caller vouches for.
        unsafe { l.launch(cfg(grid, 256, 0)) }?;
        if runs > 1 {
            let (runs_i, rows_i, heads_i) = (runs as i32, rows as i32, shape.q_heads as i32);
            let mut c = Cuda::launch(stream, &self.attn_prefill_combine);
            match &ws {
                Some(w) => c.arg(&**w),
                None => c.arg(&null),
            };
            c.arg(&runs_i);
            match &gate_addr {
                Some(a) => c.arg(a),
                None => c.arg(&null),
            };
            c.arg(&gate_stride);
            push(&mut c, opt_out(&out16, &null));
            push(&mut c, opt_out(&out32, &null));
            c.arg(&rows_i).arg(&heads_i);
            // SAFETY: a block a row and two heads, reading their parts of
            // `ws`, written above, and writing their output columns.
            unsafe { c.launch(cfg((rows, shape.q_heads / 2, 1), 256, 0)) }?;
        }
        Ok(())
    }

    /// Decode attention: row `r` is the query at `positions[r]` of the
    /// sequence whose caches are segment `r` of `kv` for `layer`, its key
    /// and value already appended. `ws` holds
    /// [`decode_workspace`]`(rows, kv_heads, max_splits)` floats, where
    /// `max_splits` is at least [`decode_splits`] of every row's visible
    /// keys. The output is that of [`Self::attn_prefill`], and with
    /// `planes` also the GEMV's planes of it.
    ///
    /// # Safety
    /// As [`Self::qk`] for the table, and `positions` (on the device) must
    /// hold the positions the host computed `max_splits` from.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_decode(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<u16>,
        kv: &CudaSlice<u64>,
        layer: usize,
        max_segments: usize,
        positions: &CudaSlice<i32>,
        ws: &mut CudaSlice<f32>,
        max_splits: usize,
        gate: Option<Gate<'_>>,
        out16: Option<&mut CudaSlice<u16>>,
        out32: Option<&mut CudaSlice<f32>>,
        planes: Option<&mut Act22>,
        rows: usize,
        shape: AttnShape,
    ) -> Result<(), InklingError> {
        shape.check()?;
        if shape.q_heads / shape.kv_heads != DECODE_GROUP {
            return Err(InklingError::Shape("sixteen query heads a KV head"));
        }
        if max_splits == 0 || max_splits > DECODE_MAX_SPLITS {
            return Err(InklingError::Shape("between one split and the most"));
        }
        let width = shape.q_heads * HEAD_DIM;
        need("attn q", q.len(), rows * width)?;
        need("attn kv", kv.len(), (layer + 1) * max_segments * 2)?;
        need("attn positions", positions.len(), rows)?;
        need(
            "attn ws",
            ws.len(),
            decode_workspace(rows, shape.kv_heads, max_splits),
        )?;
        if let Some(g) = &gate {
            need(
                "attn gate",
                g.buf.len(),
                (rows.max(1) - 1) * g.stride + g.offset + width,
            )?;
        }
        if let Some(o) = &out16 {
            need("attn out16", o.len(), rows * width)?;
        }
        if let Some(o) = &out32 {
            need("attn out32", o.len(), rows * width)?;
        }
        need_planes(&planes, rows * width, width)?;
        if rows == 0 {
            return Ok(());
        }
        if rows > max_segments {
            return Err(InklingError::Shape("a segment a decode row"));
        }
        let null = 0u64;
        let ints = [
            layer as i32,
            max_segments as i32,
            max_splits as i32,
            shape.q_heads as i32,
            shape.kv_heads as i32,
            shape.window as i32,
        ];
        let mut l = Cuda::launch(stream, &self.attn_decode);
        l.arg(q)
            .arg(kv)
            .arg(&ints[0])
            .arg(&ints[1])
            .arg(positions)
            .arg(&mut *ws)
            .arg(&ints[2])
            .arg(&ints[3])
            .arg(&ints[4])
            .arg(&ints[5])
            .arg(&shape.mask)
            .arg(&shape.scale);
        // Rows innermost: one sequence's rows of a verify pass read the
        // same keys, and blocks launched side by side share them in L2.
        let grid = (rows, max_splits.div_ceil(DECODE_WARPS), shape.kv_heads);
        // SAFETY: a warp a (row, split, KV head); a split past its row's
        // count exits. It reads its row's queries and cache slots up to
        // its position, and writes its own slice of `ws`, checked above.
        unsafe { l.launch(cfg(grid, 32 * DECODE_WARPS as u32, 0)) }?;

        let gate_addr = gate
            .as_ref()
            .map(|g| Cuda::address(g.buf, stream).byte_add(4 * g.offset));
        let gate_stride = gate.as_ref().map_or(0, |g| g.stride as i32);
        let mut c = Cuda::launch(stream, &self.attn_combine);
        c.arg(&*ws).arg(positions).arg(&ints[2]);
        match &gate_addr {
            Some(a) => c.arg(a),
            None => c.arg(&null),
        };
        c.arg(&gate_stride);
        push(&mut c, opt_out(&out16, &null));
        push(&mut c, opt_out(&out32, &null));
        push_planes(&mut c, &planes, &null);
        c.arg(&ints[3]).arg(&ints[4]).arg(&ints[5]);
        // SAFETY: a block a (head, row) and a thread a dimension; it reads
        // the splits its row wrote and writes its row's output, inside the
        // lengths checked above.
        unsafe { c.launch(cfg((shape.q_heads, rows, 1), HEAD_DIM as u32, 0)) }?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sequence is given its workspace once, for its longest, and passes
    /// every depth up to it.
    #[test]
    fn a_workspace_for_a_sequences_longest_holds_every_depth_before_it() {
        let mut most = 0;
        for visible in 1..=1usize << 20 {
            most = most.max(decode_splits(visible));
            assert_eq!(decode_splits_within(visible), most, "{visible} keys");
        }
        // Where the longest is not the depth with the most splits.
        assert_eq!(decode_splits(614_400), 960);
        assert_eq!(decode_splits(61_441), 961);
        assert_eq!(decode_splits_within(614_400), DECODE_MAX_SPLITS);
    }
}
