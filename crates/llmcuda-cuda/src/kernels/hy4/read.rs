//! The read of the latent cache: which kernel, and in how many splits.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg};
use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::kernels::{Hy4Kernels, NARROW_ROWS, dims, format_index};
use super::layer::LayerCaches;
use super::{Hy4Error, PICKS, POOL, RowFormat, WINDOW, need};
use crate::backend::Cuda;

/// Threads of a block. Mirrors `HY_ATTN_WARPS` and `HY_WIDE_WARPS`.
const THREADS: u32 = 256;
/// Most keys of a split `once.cuh` reads.
const ONCE_KEYS: usize = 64;

/// Runs a row's keys are cut into, a block each, in a pass of `rows` rows.
///
/// A narrow pass has only its keys to spread over the card; from a row a
/// multiprocessor on, a row is a block's work whole and there is nothing to
/// merge.
pub(super) const fn splits(rows: usize, window: bool) -> usize {
    match (rows, window) {
        (..=NARROW_ROWS, true) => 8,
        (..=NARROW_ROWS, false) => 32,
        (..72, true) => 2,
        (..72, false) => 4,
        _ => 1,
    }
}

/// Where a run of a pass's rows has its inputs, and its output.
pub(super) struct AttendAt {
    pub absorbed: DeviceAddress,
    pub q: DeviceAddress,
    pub turns: DeviceAddress,
    pub table: DeviceAddress,
    pub picks: DeviceAddress,
    /// Null without a table.
    pub window_from: DeviceAddress,
    pub out: DeviceAddress,
    pub tops: DeviceAddress,
    pub heads: usize,
    /// Rows of the run, and of the pass it is part of.
    pub rows: usize,
    pub pass_rows: usize,
    /// `indexer_k`'s output, the indexer's tensors and its norms' epsilon,
    /// where the launch is to write the pools of the pass as well.
    pub closing: Option<(DeviceAddress, DeviceAddress, f32)>,
}

/// `once.cuh`'s `HyOnce`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Once {
    absorbed: DeviceAddress,
    q: DeviceAddress,
    turns: DeviceAddress,
    rows: DeviceAddress,
    slots: DeviceAddress,
    picks: DeviceAddress,
    sinks: DeviceAddress,
    out: DeviceAddress,
    tops: DeviceAddress,
    raw: DeviceAddress,
    indexer: DeviceAddress,
    indexer_eps: f32,
    heads: i32,
    row_count: i32,
    splits: i32,
    window: i32,
    ring: i32,
}

// SAFETY: `repr(C)` of plain numbers without padding, as the kernels declare
// it; a `DeviceAddress` is a 64-bit address.
unsafe impl DeviceRepr for Once {}

impl Hy4Kernels {
    /// What every head of a run of rows reads, and how many splits it is in:
    /// `[rows][heads][splits][512]` of sixteen bits to `a.out`, and for more
    /// than one four floats each to `a.tops`, for [`Self::expand_at`]. The
    /// callers have room for the [`splits`] of the pass.
    pub(super) fn attend_at(
        &self,
        stream: &Arc<CudaStream>,
        a: &AttendAt,
        caches: &LayerCaches,
        sinks: &CudaSlice<f32>,
        window: usize,
    ) -> Result<usize, Hy4Error> {
        need("sinks", sinks.len(), a.heads)?;
        if a.pass_rows > NARROW_ROWS
            && window == WINDOW
            && caches.format == RowFormat::Half
            && a.window_from == DeviceAddress::from_raw(0)
        {
            self.attend_wide(stream, a, caches, sinks)?;
            return Ok(1);
        }
        let splits = splits(a.pass_rows, window > 0);
        // How many keys an image's window has is on the device.
        let known = window == 0 || a.window_from == DeviceAddress::from_raw(0);
        let longest = if window > 0 {
            window
        } else {
            (PICKS + 1) * POOL
        };
        if a.pass_rows <= NARROW_ROWS && known && longest <= splits * ONCE_KEYS {
            self.attend_once(stream, a, caches, sinks, window, splits)?;
            return Ok(splits);
        }
        debug_assert!(a.closing.is_none(), "every narrow sparse read is one step");
        // Sixteen heads a block over twice the keys a step, where the card
        // has multiprocessors to spare.
        let wide = usize::from(a.heads > 16 && a.pass_rows > NARROW_ROWS);
        let (h, w, ring) = (a.heads as i32, window as i32, caches.ring as i32);
        let mut b = Cuda::launch(stream, &self.attn[format_index(caches.format)][wide]);
        b.arg(&a.absorbed)
            .arg(&a.q)
            .arg(&a.turns)
            .arg(&a.table)
            .arg(&caches.slots)
            .arg(&a.picks)
            .arg(&a.window_from)
            .arg(sinks)
            .arg(&a.out)
            .arg(&a.tops)
            .arg(&h)
            .arg(&w)
            .arg(&ring);
        let grid = (a.heads.div_ceil(16 << wide), a.rows, splits);
        // SAFETY: the callers hold `rows` rows at every address; a block
        // writes its own row's heads, or its own split's partials.
        unsafe { b.launch(dims(grid, THREADS)) }?;
        Ok(splits)
    }

    /// [`Self::attend_at`] where no split has more than [`ONCE_KEYS`] keys,
    /// and with it the pools of `a.closing`.
    fn attend_once(
        &self,
        stream: &Arc<CudaStream>,
        a: &AttendAt,
        caches: &LayerCaches,
        sinks: &CudaSlice<f32>,
        window: usize,
        splits: usize,
    ) -> Result<(), Hy4Error> {
        let null = DeviceAddress::from_raw(0);
        let (raw, indexer, indexer_eps) = a.closing.unwrap_or((null, null, 0.0));
        let once = Once {
            absorbed: a.absorbed,
            q: a.q,
            turns: a.turns,
            rows: a.table,
            slots: caches.slots,
            picks: a.picks,
            sinks: Cuda::address(sinks, stream),
            out: a.out,
            tops: a.tops,
            raw,
            indexer,
            indexer_eps,
            heads: a.heads as i32,
            row_count: a.rows as i32,
            splits: splits as i32,
            window: window as i32,
            ring: caches.ring as i32,
        };
        let reads = a.heads.div_ceil(16) * a.rows * splits;
        let blocks = reads + if a.closing.is_some() { a.rows } else { 0 };
        let kernel = &self.once[usize::from(a.closing.is_some())][format_index(caches.format)];
        let mut b = stream.launch_builder(kernel);
        b.arg(&once);
        // SAFETY: the callers hold `rows` rows at every address; a block
        // writes its own split's partials, or its own row's pool, which no
        // row of the pass reads.
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (blocks as u32, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }?;
        Ok(())
    }

    /// [`Self::attend_at`] for a window layer's rows in a wide pass: a row's
    /// whole window at once.
    fn attend_wide(
        &self,
        stream: &Arc<CudaStream>,
        a: &AttendAt,
        caches: &LayerCaches,
        sinks: &CudaSlice<f32>,
    ) -> Result<(), Hy4Error> {
        let whole = usize::from(a.heads.is_multiple_of(64));
        let (h, w, ring) = (a.heads as i32, WINDOW as i32, caches.ring as i32);
        let mut b = Cuda::launch(stream, &self.wide[whole]);
        b.arg(&a.absorbed)
            .arg(&a.q)
            .arg(&a.turns)
            .arg(&a.table)
            .arg(&caches.slots)
            .arg(sinks)
            .arg(&a.out)
            .arg(&h)
            .arg(&w)
            .arg(&ring);
        let grid = (a.heads.div_ceil(32 << whole), a.rows, 1);
        // SAFETY: the callers hold `rows` rows at every address; a block
        // writes its own row's heads.
        unsafe { b.launch(dims(grid, THREADS)) }?;
        Ok(())
    }
}
