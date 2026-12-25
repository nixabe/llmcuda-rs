//! Several weights times activations of their own in one launch.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::error::{HgemmError, need};
use super::kernels::HgemmKernels;
use super::tiles::{HGEMM_BK, HGEMM_BM, IQ2S_BLOCK_BYTES, Q2_0_BLOCK_BYTES, nv4_tiles_fit};
use super::weight::HalfWeight;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// Token slots a tile of [`HgemmKernels::gemm_grouped_packed`] may hold on
/// this backend. [`HGEMM_BM`] is always one of them.
pub const GROUPED_TILES: &[usize] = crate::dev::GROUPED_TILES;

impl HgemmKernels {
    /// Whether a grouped launch of the stack `w` over tiles of `tile` slots
    /// is better given the block of 256 weight rows than the one of 128:
    /// the `wide` of [`Self::gemm_grouped_packed`], as measured on this
    /// backend.
    pub fn grouped_wide(w: &HalfWeight<'_>, tile: usize) -> bool {
        crate::dev::grouped_wide(matches!(w, HalfWeight::Iq2S { .. }), tile)
    }

    /// One contraction per 128-token tile, each against the matrix its
    /// owner names in a stack of `stack` equally shaped ones:
    /// `out[m][n] = scale(owner) * sum_k x[m][k] * half(w[owner])[n][k]` for
    /// the rows `m` of every tile whose `owners` entry is not negative.
    /// Rows of other tiles are left as they were.
    ///
    /// `w` is the whole stack in one of the formats [`Self::gemm`] takes;
    /// an [`HalfWeight::Nvfp4`] `scale` applies to every matrix, on top of
    /// `scales[owner]` when that is given. The launch covers `owners.len()`
    /// tiles whatever they hold, so nothing about it depends on the routing.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_grouped(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        stack: usize,
        owners: &CudaSlice<i32>,
        scales: Option<&CudaSlice<f32>>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        n_rows: usize,
        k: usize,
        wide: bool,
    ) -> Result<(), HgemmError> {
        self.grouped(
            stream, w, stack, owners, None, scales, x, out, n_rows, k, wide,
        )
    }

    /// [`Self::gemm_grouped`] for tiles filled from the front, as a dispatch
    /// leaves them: `slots[m]` is `empty` where slot `m` of `x` holds no
    /// row, and within a tile no filled slot follows an empty one.
    ///
    /// A tile holds `slots.len() / owners.len()` slots, which has to be one
    /// of [`GROUPED_TILES`]: [`HGEMM_BM`] on every backend, and whatever
    /// narrower tile a backend has a block for.
    ///
    /// The rows of filled slots are what [`Self::gemm_grouped`] gives them,
    /// bit for bit. The rows of empty slots are the backend's: it may
    /// contract them like any other, from whatever `x` holds there, or
    /// leave them as they were. A tile of a small pass is mostly empty
    /// (sixteen pairs an expert at 256 rows of eight over 128 experts), and
    /// a backend that can skip what holds nothing does half the work.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_grouped_packed(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        stack: usize,
        owners: &CudaSlice<i32>,
        slots: &CudaSlice<i32>,
        empty: i32,
        scales: Option<&CudaSlice<f32>>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        n_rows: usize,
        k: usize,
        wide: bool,
    ) -> Result<(), HgemmError> {
        self.grouped(
            stream,
            w,
            stack,
            owners,
            Some((slots, empty)),
            scales,
            x,
            out,
            n_rows,
            k,
            wide,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn grouped(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        stack: usize,
        owners: &CudaSlice<i32>,
        slots: Option<(&CudaSlice<i32>, i32)>,
        scales: Option<&CudaSlice<f32>>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        n_rows: usize,
        k: usize,
        wide: bool,
    ) -> Result<(), HgemmError> {
        if !k.is_multiple_of(HGEMM_BK) {
            return Err(HgemmError::RaggedContraction { k });
        }
        let tiles = owners.len();
        let tile = match slots {
            Some((table, _)) if tiles > 0 => {
                let tile = table.len() / tiles;
                if table.len() != tiles * tile || !GROUPED_TILES.contains(&tile) {
                    return Err(HgemmError::Unsupported(
                        "a grouped GEMM tile of a size this backend has no block for",
                    ));
                }
                tile
            }
            _ => HGEMM_BM,
        };
        let tokens = tiles * tile;
        need("grouped gemm x", x.len(), tokens * k)?;
        need("grouped gemm out", out.len(), tokens * n_rows)?;
        if let Some(s) = scales {
            need("grouped gemm scales", s.len(), stack)?;
        }
        let (format, exponent, factor, wstride, wsstride) = match w {
            HalfWeight::Q8Records { .. } => {
                return Err(HgemmError::Unsupported(
                    "Q8_0 in records has no grouped GEMM",
                ));
            }
            HalfWeight::Q8_0 { q, scales } => {
                need("grouped gemm q8_0 weights", q.len(), stack * n_rows * k)?;
                need(
                    "grouped gemm q8_0 scales",
                    scales.len(),
                    stack * n_rows * k / 32,
                )?;
                (0, 0, 1.0, n_rows * k, n_rows * k / 32)
            }
            HalfWeight::Bf16 { bytes, exponent } => {
                need(
                    "grouped gemm bf16 weights",
                    bytes.len(),
                    stack * n_rows * k * 2,
                )?;
                (1, exponent, 1.0, n_rows * k * 2, 0)
            }
            HalfWeight::Nvfp4 {
                bytes,
                scale,
                partner,
            } => {
                if !k.is_multiple_of(64) || (partner != 0 && !nv4_tiles_fit(n_rows, partner)) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                let per = n_rows * k / 64 * 36;
                need("grouped gemm nvfp4 weights", bytes.len(), stack * per)?;
                // The kernel reads the partner distance where the Q8_0
                // entries read a scale stride.
                (2, 0, scale, per, partner)
            }
            HalfWeight::Iq2S {
                bytes,
                grid,
                scale,
                partner,
            } => {
                if !k.is_multiple_of(256) || !nv4_tiles_fit(n_rows, partner) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                let per = n_rows * k / 256 * IQ2S_BLOCK_BYTES;
                need("grouped gemm iq2_s weights", bytes.len(), stack * per)?;
                need("iq2_s codebook", grid.len(), 1024)?;
                (3, 0, scale, per, partner)
            }
            HalfWeight::Q2_0 {
                bytes,
                scale,
                partner,
            } => {
                if !k.is_multiple_of(64) || !nv4_tiles_fit(n_rows, partner) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                let per = n_rows * k / 64 * Q2_0_BLOCK_BYTES;
                need("grouped gemm q2_0 weights", bytes.len(), stack * per)?;
                (4, 0, scale, per, partner)
            }
            HalfWeight::Q6K { .. }
            | HalfWeight::Q5K { .. }
            | HalfWeight::Q4K { .. }
            | HalfWeight::Iq4Xs { .. }
            | HalfWeight::LowBit { .. } => {
                return Err(HgemmError::Unsupported(
                    "K-quant and IQ4_XS weights have no grouped hgemm",
                ));
            }
        };
        if tiles == 0 || n_rows == 0 {
            return Ok(());
        }
        let bn = if wide { 256 } else { 128 };
        let cfg = LaunchDims {
            grid_dim: (n_rows.div_ceil(bn) as u32, tiles as u32, 1),
            block_dim: (crate::dev::grouped_block_threads(tile), 1, 1),
            shared_mem_bytes: 0,
        };
        let (m_i, n_i, k_i) = (tokens as i32, n_rows as i32, k as i32);
        let (wstride, wsstride) = (wstride as i64, wsstride as i64);
        let wscale = 2f32.powi(exponent);
        let alpha = 2f32.powi(-exponent) * factor;
        let null = 0u64;
        let mut b = Cuda::launch(stream, &self.grouped[format][usize::from(wide)]);
        match w {
            HalfWeight::Q8_0 { q, scales } | HalfWeight::Q8Records { q, scales } => {
                b.arg(q).arg(scales)
            }
            // The IQ2_S entry points read the codebook there.
            HalfWeight::Iq2S { bytes, grid, .. } => b.arg(bytes).arg(grid),
            // No other entry point reads `ws`.
            HalfWeight::Bf16 { bytes, .. }
            | HalfWeight::Nvfp4 { bytes, .. }
            | HalfWeight::Q2_0 { bytes, .. }
            | HalfWeight::Q6K { bytes }
            | HalfWeight::Q5K { bytes }
            | HalfWeight::Q4K { bytes }
            | HalfWeight::Iq4Xs { bytes }
            | HalfWeight::LowBit { bytes, .. } => b.arg(bytes).arg(x),
        };
        b.arg(x).arg(&mut *out).arg(owners);
        match scales {
            Some(s) => b.arg(s),
            None => b.arg(&null),
        };
        b.arg(&wstride)
            .arg(&wsstride)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&k_i)
            .arg(&alpha)
            .arg(&wscale);
        // Two more arguments where the backend's kernels have them: the
        // slot table and its empty mark, or null for every slot filled.
        let empty = slots.map_or(0, |(_, empty)| empty);
        if crate::dev::GROUPED_GEMM_TAKES_SLOTS {
            match slots {
                Some((table, _)) => b.arg(table),
                None => b.arg(&null),
            };
            b.arg(&empty);
        }
        // SAFETY: the stack was length-checked for every owner below `stack`
        // (the caller's routing names no other), `x` and `out` for every
        // tile, and the kernel masks columns past `n_rows`.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }
}
