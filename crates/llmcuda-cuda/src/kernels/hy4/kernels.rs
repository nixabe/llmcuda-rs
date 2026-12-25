//! [`Hy4Kernels`]: loading them, and the launches of a cache row, a query
//! and an attention.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, LaunchDims, PushArg};

use super::layer::{LayerCaches, PassView};
use super::{HeadStack, Hy4Error, LATENT, NOPE, POOL, ROPE, ROW, RowFormat, VALUE, WINDOW, need};
use crate::backend::Cuda;

pub(super) const SRC: &str = concat!(
    include_str!("prelude.cuh"),
    include_str!("heads.cuh"),
    include_str!("indexer.cuh"),
    include_str!("score.cuh"),
    include_str!("pick.cuh"),
    include_str!("deep.cuh"),
    include_str!("attn.cuh"),
    include_str!("wide.cuh"),
);

/// Threads of a per-head projection's block. Mirrors `HY_HEADS_WARPS`.
const HEADS_THREADS: u32 = 256;
/// Threads of an attention block. Mirrors `HY_ATTN_WARPS`.
const ATTN_THREADS: u32 = 256;
/// Threads of a wide window block. Mirrors `HY_WIDE_WARPS`.
const WIDE_THREADS: u32 = 256;
/// Floats of an attention partial.
pub(super) const PARTIAL: usize = LATENT + 2;

/// Rotary bases: the sparse layers' and the window layers'.
const BASES: [f64; 2] = [1.0e7, 1.0e4];

/// Passes of up to this many rows cut what a row reads the same way, so a
/// row's output has the same bits alone and beside others: a drafted token
/// is verified in the arithmetic it would have been decoded in.
pub const NARROW_ROWS: usize = 24;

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

/// The compiled kernels of one device.
pub struct Hy4Kernels {
    turns: CudaFunction,
    /// By [`RowFormat`]: binary16, q8_0.
    append: [CudaFunction; 2],
    /// Sixty-four pass rows a block, and eight.
    absorb: [CudaFunction; 2],
    /// Thirty-two, and eight.
    expand: [CudaFunction; 2],
    /// By [`RowFormat`], then sixteen heads a block or thirty-two.
    attn: [[CudaFunction; 2]; 2],
    merge: CudaFunction,
    /// Thirty-two heads a block, and sixty-four.
    wide: [CudaFunction; 2],
    pub(super) pools_and_ring: CudaFunction,
    pub(super) pools: CudaFunction,
    pub(super) ring: CudaFunction,
    /// One row a warp, and two.
    pub(super) score: [CudaFunction; 2],
    pub(super) pick: CudaFunction,
    pub(super) floor: CudaFunction,
    /// One row a warp, and two.
    pub(super) scan: [CudaFunction; 2],
    pub(super) choose: CudaFunction,
    freqs: CudaSlice<f64>,
}

const fn format_index(format: RowFormat) -> usize {
    match format {
        RowFormat::Half => 0,
        RowFormat::Q8_0 => 1,
    }
}

pub(super) fn dims(grid: (usize, usize, usize), threads: u32) -> LaunchDims {
    LaunchDims {
        grid_dim: (grid.0 as u32, grid.1 as u32, grid.2 as u32),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Hy4Kernels {
    /// Compile and load the kernels.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, Hy4Error> {
        let image = Cuda::compile(ctx, SRC, "hy4").map_err(|e| Hy4Error::Compile(e.to_string()))?;
        let module = Cuda::load(ctx, &image)?;
        let kernel = |name: &str| Cuda::kernel(&module, name);
        let freqs: Vec<f64> = BASES
            .iter()
            .flat_map(|base| (0..ROPE / 2).map(|i| base.powf(-2.0 * i as f64 / ROPE as f64)))
            .collect();
        Ok(Self {
            turns: kernel("hy4_turns")?,
            append: [kernel("hy4_append_half")?, kernel("hy4_append_q8")?],
            absorb: [kernel("hy4_absorb_n64")?, kernel("hy4_absorb_n8")?],
            expand: [kernel("hy4_expand_n32")?, kernel("hy4_expand_n8")?],
            attn: [
                [kernel("hy4_attn_u1_half")?, kernel("hy4_attn_u2_half")?],
                [kernel("hy4_attn_u1_q8")?, kernel("hy4_attn_u2_q8")?],
            ],
            merge: kernel("hy4_attn_merge")?,
            wide: [kernel("hy4_wide_u2")?, kernel("hy4_wide_u4")?],
            pools_and_ring: kernel("hy4_pools_and_ring")?,
            pools: kernel("hy4_pools")?,
            ring: kernel("hy4_ring")?,
            score: [kernel("hy4_score_r1")?, kernel("hy4_score_r2")?],
            pick: kernel("hy4_pick")?,
            floor: kernel("hy4_floor")?,
            scan: [kernel("hy4_scan_r1")?, kernel("hy4_scan_r2")?],
            choose: kernel("hy4_choose")?,
            freqs: Cuda::upload(&Cuda::default_stream(ctx), &freqs)?,
        })
    }

    /// The rotations of a pass's rows, `[rows][64]` each: cosine and sine of
    /// every pair at the sparse layers' base and at the window layers'.
    ///
    /// `positions` is `[rows][3]`, a row's time, row and column; a text
    /// token has all three equal.
    pub fn turns(
        &self,
        stream: &Arc<CudaStream>,
        positions: &CudaSlice<i32>,
        sparse: &mut CudaSlice<f32>,
        window: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<(), Hy4Error> {
        need("rotary positions", positions.len(), rows * 3)?;
        need("sparse rotations", sparse.len(), rows * ROPE)?;
        need("window rotations", window.len(), rows * ROPE)?;
        if rows == 0 {
            return Ok(());
        }
        let mut b = Cuda::launch(stream, &self.turns);
        b.arg(positions).arg(&self.freqs).arg(sparse).arg(window);
        // SAFETY: lengths checked; a block a row, a thread a pair.
        unsafe { b.launch(dims((rows, 1, 1), (ROPE / 2) as u32)) }?;
        Ok(())
    }

    /// Append a pass's cache rows: `kv` is `kv_a`'s output, `[rows][576]`,
    /// `norm` the latent's norm weight.
    #[allow(clippy::too_many_arguments)]
    pub fn append(
        &self,
        stream: &Arc<CudaStream>,
        pass: &PassView,
        turns: &CudaSlice<f32>,
        caches: &LayerCaches,
        kv: &CudaSlice<f32>,
        norm: &CudaSlice<f32>,
        eps: f32,
    ) -> Result<(), Hy4Error> {
        pass.check(turns)?;
        need("latent keys", kv.len(), pass.rows * ROW)?;
        need("latent norm", norm.len(), LATENT)?;
        if !caches.ring.is_multiple_of(POOL) {
            return Err(Hy4Error::Shape("a ring holds whole pools"));
        }
        if pass.rows == 0 {
            return Ok(());
        }
        let ring = caches.ring as i32;
        let mut b = Cuda::launch(stream, &self.append[format_index(caches.format)]);
        b.arg(kv)
            .arg(norm)
            .arg(turns)
            .arg(pass.table)
            .arg(&caches.slots)
            .arg(&eps)
            .arg(&ring);
        // SAFETY: lengths checked; each row writes its own cache row, and
        // the slots' extents are the caller's contract.
        unsafe { b.launch(dims((pass.rows, 1, 1), 160)) }?;
        Ok(())
    }

    /// `k_b` over the unrotated part of every query head: `[rows][heads]
    /// [512]` binary16 from `[rows][heads][256]`.
    pub(in crate::kernels) fn absorb_at(
        &self,
        stream: &Arc<CudaStream>,
        k_b: &HeadStack,
        q: DeviceAddress,
        out: DeviceAddress,
        rows: usize,
    ) -> Result<(), Hy4Error> {
        if (k_b.output, k_b.input) != (LATENT, NOPE) {
            return Err(Hy4Error::Shape("k_b is 192 by 512 a head"));
        }
        self.project_heads(stream, &self.absorb, 64, k_b, q, out, rows)
    }

    /// `v_b` over what every head read: `[rows][heads][256]` fp32 from
    /// `[rows][heads][512]` binary16.
    pub(in crate::kernels) fn expand_at(
        &self,
        stream: &Arc<CudaStream>,
        v_b: &HeadStack,
        latent: DeviceAddress,
        out: DeviceAddress,
        rows: usize,
    ) -> Result<(), Hy4Error> {
        if (v_b.output, v_b.input) != (VALUE, LATENT) {
            return Err(Hy4Error::Shape("v_b is 512 by 256 a head"));
        }
        self.project_heads(stream, &self.expand, 32, v_b, latent, out, rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn project_heads(
        &self,
        stream: &Arc<CudaStream>,
        kernels: &[CudaFunction; 2],
        wide: usize,
        w: &HeadStack,
        x: DeviceAddress,
        out: DeviceAddress,
        rows: usize,
    ) -> Result<(), Hy4Error> {
        let (kernel, tile) = if rows > 8 {
            (&kernels[0], wide)
        } else {
            (&kernels[1], 8)
        };
        // A narrow pass is a block a head: cut in two, it fills the card.
        let parts = if rows > 8 || w.heads > 36 { 1 } else { 2 };
        let (heads, count) = (w.heads as i32, rows as i32);
        let mut b = Cuda::launch(stream, kernel);
        b.arg(&w.quants)
            .arg(&w.scales)
            .arg(&x)
            .arg(&out)
            .arg(&heads)
            .arg(&count);
        // SAFETY: the callers hold `rows` rows of the stack's shapes at the
        // addresses; a block writes its own head and rows.
        unsafe { b.launch(dims((rows.div_ceil(tile), w.heads, parts), HEADS_THREADS)) }?;
        Ok(())
    }

    /// What every head of a run of rows reads: `[rows][heads][512]`
    /// binary16.
    pub(super) fn attend_at(
        &self,
        stream: &Arc<CudaStream>,
        a: &AttendAt,
        caches: &LayerCaches,
        sinks: &CudaSlice<f32>,
        part: &mut CudaSlice<f32>,
        window: usize,
    ) -> Result<(), Hy4Error> {
        need("sinks", sinks.len(), a.heads)?;
        let splits = splits(a.pass_rows, window > 0);
        if splits > 1 {
            let partials = a.rows * a.heads * splits;
            need("attention partials", part.len(), partials * PARTIAL)?;
        }
        if a.pass_rows > NARROW_ROWS
            && window == WINDOW
            && caches.format == RowFormat::Half
            && a.window_from == DeviceAddress::from_raw(0)
        {
            return self.attend_wide(stream, a, caches, sinks);
        }
        let wide = usize::from(a.heads > 16);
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
            .arg(&mut *part)
            .arg(&h)
            .arg(&w)
            .arg(&ring);
        let grid = (a.heads.div_ceil(16 << wide), a.rows, splits);
        // SAFETY: the callers hold `rows` rows at every address; a block
        // writes its own row's heads, or its own split's partials.
        unsafe { b.launch(dims(grid, ATTN_THREADS)) }?;
        if splits > 1 {
            let z = splits as i32;
            let mut b = Cuda::launch(stream, &self.merge);
            b.arg(&*part).arg(&a.out).arg(&h).arg(&z);
            // SAFETY: the partials were just written for this grid.
            unsafe { b.launch(dims((a.heads, a.rows, 1), 128)) }?;
        }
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
        unsafe { b.launch(dims(grid, WIDE_THREADS)) }?;
        Ok(())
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
    pub heads: usize,
    /// Rows of the run, and of the pass it is part of.
    pub rows: usize,
    pub pass_rows: usize,
}
