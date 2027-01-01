//! A stacked weight times a few rows, and times many.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::kernels::MuseKernels;
use super::shape::{Act22, IQ4, MMA_STAGE_ROW, MuseWeight};
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// Most rows one decode GEMV launch contracts.
pub const GEMV_MAX_ROWS: usize = 8;

/// Output rows a warp of the GEMV takes, by rows of activations: what
/// `gemv.cuh` instantiates.
pub(super) const GEMV_TILES: [usize; GEMV_MAX_ROWS] = [4, 8, 8, 8, 8, 8, 8, 8];

/// Every count of output rows the GEMV takes is a multiple of this.
pub const GEMV_ROWS: usize = 8;

/// Warps a block of the GEMV. Mirrors `MUSE_IWARPS`.
const GEMV_WARPS: usize = 4;

/// Blocks a processor holds of the one-row IQ4_XS GEMV, and of the same with
/// its registers bounded (`gemv_entries.cuh`). The bound costs a matrix of
/// many waves 3%, and is worth 10% to one that fits on the card whole with it
/// and leaves a few blocks for a second wave without.
const GEMV_ONE_IQ4: [usize; 2] = [6, 8];

/// Most rows of activations [`MuseKernels::mma`] takes.
pub const MMA_MAX_ROWS: usize = 16;

/// Warps a block of the tensor-core product, eight output rows each: its
/// two forms (`mma.cuh`).
pub(super) const MMA_WARPS: [usize; 2] = [4, 8];

/// Past this many rows, a matrix of at least [`MMA_WIDE_OUTPUTS`] outputs
/// takes the wide block.
const MMA_WIDE_ROWS: usize = 4;

/// Outputs from which a matrix fills the card in wide blocks.
const MMA_WIDE_OUTPUTS: usize = 8192;

impl MuseKernels {
    /// `y[r][n] = sum_k x[r][k] w[n][k]` for `rows` (at most eight) rows of
    /// activations, as `planes` holds them (a producer's, or
    /// [`Self::quantize`]'s), and a matrix `w` `[n_rows][k]`, contracted on
    /// integer dot products (`gemv.cuh`). A row's result does not depend on
    /// the rows beside it. `n_rows` is a multiple of [`GEMV_ROWS`], and `k`
    /// of 256.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv<'a>(
        &self,
        stream: &Arc<CudaStream>,
        w: impl Into<MuseWeight<'a>>,
        planes: &Act22,
        y: &mut CudaSlice<f32>,
        rows: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        let (w, format, block) = w.into().parts();
        if rows > GEMV_MAX_ROWS || !k.is_multiple_of(256) || !n_rows.is_multiple_of(GEMV_ROWS) {
            return Err(InklingError::Shape(
                "at most eight rows against whole superblocks, a multiple of eight of them",
            ));
        }
        need("gemv w", w.len(), n_rows * (k / 256) * block)?;
        need("gemv planes", planes.elements, rows * k)?;
        need("gemv y", y.len(), rows * n_rows)?;
        if rows == 0 || n_rows == 0 {
            return Ok(());
        }
        let (n_i, k_i) = (n_rows as i32, k as i32);
        let (f, rpw) = &self.gemv[format][rows - 1];
        let blocks = n_rows.div_ceil(rpw * GEMV_WARPS);
        let [fewer, more] = GEMV_ONE_IQ4.map(|resident| resident * self.sms);
        let f = match (rows, format) {
            // A staged trip is two superblocks.
            (1, _) if !k.is_multiple_of(512) => &self.gemv_odd[format],
            (1, IQ4) if (fewer + 1..=more).contains(&blocks) => &self.gemv_whole,
            _ => f,
        };
        let mut l = Cuda::launch(stream, f);
        l.arg(w)
            .arg(&planes.hi)
            .arg(&planes.mid)
            .arg(&planes.lo)
            .arg(&planes.d)
            .arg(&planes.sum)
            .arg(&mut *y)
            .arg(&n_i)
            .arg(&k_i);
        // SAFETY: a warp `rpw` output rows below `n_rows`, a multiple of it;
        // it reads those rows of `w` and every activation row, and writes
        // their columns of `y`, inside the lengths checked above.
        unsafe { l.launch(cfg((blocks, 1, 1), 32 * GEMV_WARPS as u32, 0)) }?;
        Ok(())
    }

    /// `y[r][n] = sum_k x[r][k] w[n][k]` for `rows` (at most
    /// [`MMA_MAX_ROWS`]) rows of activations in `planes` and a matrix `w`
    /// `[n_rows][k]`, on integer tensor cores (`mma.cuh`):
    /// `llmcuda_kernels::muse::q4k_planes_product`, or
    /// `iq4xs_planes_product`, bit for bit, so a row's result does not
    /// depend on the rows beside it. `n_rows` is a multiple of eight and `k`
    /// of 256.
    #[allow(clippy::too_many_arguments)]
    pub fn mma<'a>(
        &self,
        stream: &Arc<CudaStream>,
        w: impl Into<MuseWeight<'a>>,
        planes: &Act22,
        y: &mut CudaSlice<f32>,
        rows: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        let (w, format, block) = w.into().parts();
        if rows > MMA_MAX_ROWS || !k.is_multiple_of(256) || !n_rows.is_multiple_of(8) {
            return Err(InklingError::Shape(
                "at most sixteen rows against whole superblocks, a multiple of eight of them",
            ));
        }
        need("mma w", w.len(), n_rows * (k / 256) * block)?;
        need("mma planes", planes.elements, rows * k)?;
        need("mma y", y.len(), rows * n_rows)?;
        if rows == 0 || n_rows == 0 {
            return Ok(());
        }
        let (rows_i, n_i, k_i) = (rows as i32, n_rows as i32, k as i32);
        // A function of the shape, never of the rows' contents.
        let form = usize::from(rows > MMA_WIDE_ROWS && n_rows >= MMA_WIDE_OUTPUTS);
        let warps = MMA_WARPS[form];
        let mut l = Cuda::launch(stream, &self.mma[format][form][rows.div_ceil(8) - 1]);
        l.arg(w)
            .arg(&planes.hi)
            .arg(&planes.mid)
            .arg(&planes.lo)
            .arg(&planes.d)
            .arg(&planes.sum)
            .arg(&mut *y)
            .arg(&rows_i)
            .arg(&n_i)
            .arg(&k_i);
        // SAFETY: a warp eight output rows, clamped to `n_rows` for reads
        // and bounded for writes; it reads activation rows below `rows`
        // only, into a stage of `rows` rows, and every length is checked
        // above.
        unsafe {
            l.launch(cfg(
                (n_rows.div_ceil(8 * warps), 1, 1),
                32 * warps as u32,
                (rows * MMA_STAGE_ROW) as u32,
            ))
        }?;
        Ok(())
    }
}
