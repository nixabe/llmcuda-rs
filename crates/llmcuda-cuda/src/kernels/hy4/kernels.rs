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
    /// Thirty-two that go through the output gate or to binary16.
    expand_gated: CudaFunction,
    /// By [`RowFormat`], then sixteen heads a block or thirty-two.
    attn: [[CudaFunction; 2]; 2],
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
            expand_gated: kernel("hy4_expand_n32_gated")?,
            attn: [
                [kernel("hy4_attn_u1_half")?, kernel("hy4_attn_u2_half")?],
                [kernel("hy4_attn_u1_q8")?, kernel("hy4_attn_u2_q8")?],
            ],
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
        let (kernel, grid) = heads_grid(&self.absorb, 64, k_b.heads, rows);
        let (heads, count) = (k_b.heads as i32, rows as i32);
        let mut b = Cuda::launch(stream, kernel);
        b.arg(&k_b.quants)
            .arg(&k_b.scales)
            .arg(&q)
            .arg(&out)
            .arg(&heads)
            .arg(&count);
        // SAFETY: the callers hold `rows` rows of the stack's shapes at the
        // addresses; a block writes its own head and rows.
        unsafe { b.launch(dims(grid, HEADS_THREADS)) }?;
        Ok(())
    }

    /// `v_b` over what every head read, and the output gate where there is
    /// one: `[rows][heads][256]` from what [`Self::attend_at`] left.
    pub(in crate::kernels) fn expand_at(
        &self,
        stream: &Arc<CudaStream>,
        v_b: &HeadStack,
        a: &ExpandAt,
        rows: usize,
    ) -> Result<(), Hy4Error> {
        if (v_b.output, v_b.input) != (VALUE, LATENT) {
            return Err(Hy4Error::Shape("v_b is 512 by 256 a head"));
        }
        let (mut kernel, grid) = heads_grid(&self.expand, 32, v_b.heads, rows);
        let null = DeviceAddress::from_raw(0);
        if rows > 8 && (a.gate != null || a.half != null) {
            kernel = &self.expand_gated;
        }
        let (heads, count, splits) = (v_b.heads as i32, rows as i32, a.splits as i32);
        let mut b = Cuda::launch(stream, kernel);
        b.arg(&v_b.quants)
            .arg(&v_b.scales)
            .arg(&a.latent)
            .arg(&a.tops)
            .arg(&a.gate)
            .arg(&a.full)
            .arg(&a.half)
            .arg(&heads)
            .arg(&count)
            .arg(&splits);
        // SAFETY: the callers hold `rows` rows at every address that is not
        // null; a block writes its own head and rows.
        unsafe { b.launch(dims(grid, HEADS_THREADS)) }?;
        Ok(())
    }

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
        unsafe { b.launch(dims(grid, ATTN_THREADS)) }?;
        Ok(splits)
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

/// The kernel of `[narrow's, wide's]` a run of `rows` rows takes through a
/// matrix a head, and its grid; the wide one stages `wide` rows a block.
fn heads_grid(
    kernels: &[CudaFunction; 2],
    wide: usize,
    heads: usize,
    rows: usize,
) -> (&CudaFunction, (usize, usize, usize)) {
    let (kernel, tile) = if rows > 8 {
        (&kernels[0], wide)
    } else {
        (&kernels[1], 8)
    };
    (kernel, (rows.div_ceil(tile), heads, parts_of(heads, rows)))
}

/// Blocks a head's matrix is cut into. A narrow pass is a block a head: cut
/// in two, it fills the card.
const fn parts_of(heads: usize, rows: usize) -> usize {
    if rows > 8 || heads > 36 { 1 } else { 2 }
}

/// Where a run of rows has what its heads read, and where it goes. Null for
/// what there is not.
pub(in crate::kernels) struct ExpandAt {
    pub latent: DeviceAddress,
    pub tops: DeviceAddress,
    pub splits: usize,
    pub gate: DeviceAddress,
    pub full: DeviceAddress,
    pub half: DeviceAddress,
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
}
