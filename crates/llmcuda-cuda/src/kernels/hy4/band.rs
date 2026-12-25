//! A window layer's long runs of one sequence, read out of the latent.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg};
use llmcuda_backend::{Backend, DeviceAddress};

use super::kernels::{Hy4Kernels, format_index};
use super::layer::{AttentionOutput, Hy4Scratch, LayerCaches, LayerWeights, PassView};
use super::{Hy4Error, LATENT, NOPE, POOL, QUERY, ROPE, VALUE, WINDOW, need};
use crate::backend::Cuda;

/// Rows of a block of the read. Mirrors `HY_BAND_ROWS`.
const ROWS: usize = 128;
/// Threads of a block of either launch.
const THREADS: u32 = 256;
/// Tiles a block of the keys and values makes. Mirrors `HY_UNFOLD_KEYS / 8`.
const UNFOLD_TILES: usize = 16;

/// Tiles of eight keys that `rows` consecutive rows read.
const fn tiles(rows: usize) -> usize {
    WINDOW / 8 + rows.div_ceil(ROWS) * (ROWS / 8)
}

/// Binary16 elements of the keys, the values and the turned part for the
/// longest run of a pass.
#[derive(Clone, Copy)]
pub(super) struct Unfolded {
    keys: usize,
    values: usize,
    ropes: usize,
}

impl Unfolded {
    pub const fn new(rows: usize, heads: usize) -> Self {
        let keys = tiles(rows) * 8;
        Self {
            keys: heads * keys * NOPE,
            values: heads * keys * VALUE,
            ropes: keys * ROPE,
        }
    }

    pub const fn elements(&self) -> usize {
        self.keys + self.values + self.ropes
    }
}

/// `band.cuh`'s `HyUnfold`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Unfold {
    k_quants: DeviceAddress,
    k_scales: DeviceAddress,
    v_quants: DeviceAddress,
    v_scales: DeviceAddress,
    rows: DeviceAddress,
    slots: DeviceAddress,
    keys: DeviceAddress,
    values: DeviceAddress,
    ropes: DeviceAddress,
    row0: i32,
    count: i32,
    tiles: i32,
    ring: i32,
}

/// `band.cuh`'s `HyBandRead`.
#[repr(C)]
#[derive(Clone, Copy)]
struct BandRead {
    q: DeviceAddress,
    turns: DeviceAddress,
    rows: DeviceAddress,
    keys: DeviceAddress,
    values: DeviceAddress,
    ropes: DeviceAddress,
    sinks: DeviceAddress,
    gate: DeviceAddress,
    out32: DeviceAddress,
    out16: DeviceAddress,
    heads: i32,
    row0: i32,
    count: i32,
    tiles: i32,
}

// SAFETY: `repr(C)` of plain numbers without padding, as the kernels declare
// them; a `DeviceAddress` is a 64-bit address.
unsafe impl DeviceRepr for Unfold {}
// SAFETY: as above.
unsafe impl DeviceRepr for BandRead {}

impl Hy4Kernels {
    /// A window layer's attention for the pass rows `run`, consecutive
    /// positions of one sequence, from their queries to the layer's output:
    /// what absorb, attend and expand do together.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn band(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        caches: &LayerCaches,
        w: &LayerWeights,
        q: &CudaSlice<f32>,
        scratch: &mut Hy4Scratch,
        out: &mut AttentionOutput,
        run: Range<usize>,
    ) -> Result<(), Hy4Error> {
        let heads = w.k_b.heads();
        if (w.k_b.output, w.k_b.input) != (LATENT, NOPE)
            || (w.v_b.output, w.v_b.input) != (VALUE, LATENT)
            || w.v_b.heads() != heads
        {
            return Err(Hy4Error::Shape("k_b and v_b of one layer"));
        }
        if !caches.ring.is_multiple_of(POOL) {
            return Err(Hy4Error::Shape("a ring holds whole pools"));
        }
        pass.check(pass.window_turns)?;
        need("pass rows", pass.rows, run.end)?;
        need("queries", q.len(), run.end * heads * QUERY)?;
        need("sinks", w.sinks.len(), heads)?;
        let parts = Unfolded::new(run.len(), heads);
        need("unfolded keys", scratch.unfolded.len(), parts.elements())?;
        let to = run.end * heads * VALUE;
        let null = DeviceAddress::from_raw(0);
        let (mut gate, mut full, mut half) = (null, null, null);
        if let Some(x) = out.gate {
            need("output gate", x.len(), to)?;
            gate = Cuda::address(x, stream);
        }
        if let Some(x) = &out.to.full {
            need("attention output", x.len(), to)?;
            full = Cuda::address(x, stream);
        }
        if let Some(x) = &out.to.half {
            need("attention output in binary16", x.len(), to)?;
            half = Cuda::address(x, stream);
        }
        let keys = Cuda::address(&scratch.unfolded, stream);
        let values = keys.element::<u16>(parts.keys);
        let ropes = values.element::<u16>(parts.values);
        let rows = Cuda::address(pass.table, stream);
        let (row0, count) = (run.start as i32, run.len() as i32);
        let tiles = tiles(run.len());
        let unfold = Unfold {
            k_quants: Cuda::address(&w.k_b.quants, stream),
            k_scales: Cuda::address(&w.k_b.scales, stream),
            v_quants: Cuda::address(&w.v_b.quants, stream),
            v_scales: Cuda::address(&w.v_b.scales, stream),
            rows,
            slots: caches.slots,
            keys,
            values,
            ropes,
            row0,
            count,
            tiles: tiles as i32,
            ring: caches.ring as i32,
        };
        let grid = |x: usize, y: usize| LaunchConfig {
            grid_dim: (x as u32, y as u32, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = stream.launch_builder(&self.unfold[format_index(caches.format)]);
        b.arg(&unfold);
        // SAFETY: lengths checked; a block writes its own head's tiles, and
        // the first head's the turned part of them.
        unsafe { b.launch(grid(tiles.div_ceil(UNFOLD_TILES), heads)) }?;
        let read = BandRead {
            q: Cuda::address(q, stream),
            turns: Cuda::address(pass.window_turns, stream),
            rows,
            keys,
            values,
            ropes,
            sinks: Cuda::address(w.sinks, stream),
            gate,
            out32: full,
            out16: half,
            heads: heads as i32,
            row0,
            count,
            tiles: tiles as i32,
        };
        let mut b = stream.launch_builder(&self.band);
        b.arg(&read);
        // SAFETY: lengths checked; a block writes its own head and rows.
        unsafe { b.launch(grid(run.len().div_ceil(ROWS), heads)) }?;
        Ok(())
    }
}
