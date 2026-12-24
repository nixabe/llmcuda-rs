//! A matrix times a few rows.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::hgemm::{CODEBOOK_WORDS, LowBit};
use super::super::inkling::{InklingError, cfg, need};
use super::super::muse::Act22;
use super::kernels::NemoKernels;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// Most rows one launch contracts.
pub const GEMV_MAX_ROWS: usize = 4;

/// Output rows a warp takes, by rows of activations, and warps a block:
/// what `gemv.cuh` instantiates.
const TILES: [usize; GEMV_MAX_ROWS] = [4, 8, 8, 8];
const WARPS: usize = 4;

/// A matrix `[n_rows][k]` the decode products read.
#[derive(Debug, Clone, Copy)]
pub enum NemoWeight<'a> {
    /// A codebook format, sorted by field ([`LowBit::planes`]), and the
    /// codebooks ([`LowBit::codebooks`]).
    LowBit {
        format: LowBit,
        bytes: &'a CudaSlice<u8>,
        codebooks: &'a CudaSlice<u64>,
    },
    /// Split Q8_0: int8 `[n_rows][k]` and fp16 scales `[n_rows][k / 32]`.
    Q8_0 {
        q: &'a CudaSlice<i8>,
        scales: &'a CudaSlice<u16>,
    },
}

impl NemoKernels {
    /// `x` `[rows][k]` as the 22-bit planes [`Self::gemv`] reads
    /// (`llmcuda_kernels::muse::quantize22`).
    pub fn quantize(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        planes: &mut Act22,
        rows: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        need("quantize x", x.len(), rows * k)?;
        need("quantize planes", planes.elements, rows * k)?;
        if !k.is_multiple_of(32) {
            return Err(InklingError::Shape("rows of whole blocks of 32"));
        }
        if rows == 0 {
            return Ok(());
        }
        let k_i = k as i32;
        let mut l = Cuda::launch(stream, &self.quant22);
        l.arg(x)
            .arg(&planes.hi)
            .arg(&planes.mid)
            .arg(&planes.lo)
            .arg(&planes.d)
            .arg(&planes.sum)
            .arg(&k_i);
        // SAFETY: a warp a block of 32 below `k`, a row of blocks a row; both
        // lengths are checked above.
        unsafe { l.launch(cfg((k.div_ceil(256), rows, 1), 256, 0)) }?;
        Ok(())
    }

    /// `y[r][n] = sum_k x[r][k] w[n][k]` for `rows` (at most
    /// [`GEMV_MAX_ROWS`]) rows of activations. A row's result does not
    /// depend on the rows beside it. `n_rows` is a multiple of eight and `k`
    /// of 256.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv(
        &self,
        stream: &Arc<CudaStream>,
        w: NemoWeight<'_>,
        planes: &Act22,
        y: &mut CudaSlice<f32>,
        rows: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        if rows > GEMV_MAX_ROWS || !k.is_multiple_of(256) || !n_rows.is_multiple_of(8) {
            return Err(InklingError::Shape(
                "at most four rows against whole superblocks, a multiple of eight of them",
            ));
        }
        need("gemv planes", planes.elements, rows * k)?;
        need("gemv y", y.len(), rows * n_rows)?;
        let format = match w {
            NemoWeight::LowBit {
                format,
                bytes,
                codebooks,
            } => {
                let size = n_rows * (k / 256) * format.block_bytes();
                need("gemv low-bit weights", bytes.len(), size)?;
                need("gemv codebooks", codebooks.len(), CODEBOOK_WORDS)?;
                format as usize
            }
            NemoWeight::Q8_0 { q, scales } => {
                need("gemv q8_0 weights", q.len(), n_rows * k)?;
                need("gemv q8_0 scales", scales.len(), n_rows * k / 32)?;
                4
            }
        };
        if rows == 0 || n_rows == 0 {
            return Ok(());
        }
        let (n_i, k_i) = (n_rows as i32, k as i32);
        let mut l = Cuda::launch(stream, &self.gemv[format][rows - 1]);
        match w {
            NemoWeight::LowBit {
                bytes, codebooks, ..
            } => l.arg(bytes).arg(codebooks),
            NemoWeight::Q8_0 { q, scales } => l.arg(q).arg(scales),
        };
        l.arg(&planes.hi)
            .arg(&planes.mid)
            .arg(&planes.lo)
            .arg(&planes.d)
            .arg(&mut *y)
            .arg(&n_i)
            .arg(&k_i);
        let grid = n_rows.div_ceil(TILES[rows - 1] * WARPS);
        // SAFETY: a warp its tile of output rows below `n_rows`, a multiple
        // of it; it reads those rows of `w` and every activation row, and
        // writes their columns of `y`, inside the lengths checked above.
        unsafe { l.launch(cfg((grid, 1, 1), 32 * WARPS as u32, 0)) }?;
        Ok(())
    }

    /// The routed experts, a (token, expert) pair at a time:
    /// `y[p][n] = sum_k x[p / share][k] w[ids[p]][n][k]` for `pairs` pairs,
    /// `w` a stack of `count` matrices `[n_rows][k]` in a low-bit format,
    /// sorted by field as one matrix of `count * n_rows` rows. `n_rows` is a
    /// multiple of eight.
    #[allow(clippy::too_many_arguments)]
    pub fn pairs(
        &self,
        stream: &Arc<CudaStream>,
        w: NemoWeight<'_>,
        count: usize,
        planes: &Act22,
        ids: &CudaSlice<i32>,
        y: &mut CudaSlice<f32>,
        pairs: usize,
        share: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        let NemoWeight::LowBit {
            format,
            bytes,
            codebooks,
        } = w
        else {
            return Err(InklingError::Shape("experts in a low-bit format"));
        };
        if !k.is_multiple_of(256) || !n_rows.is_multiple_of(8) || share == 0 {
            return Err(InklingError::Shape(
                "whole superblocks, a multiple of eight of them",
            ));
        }
        let size = count * n_rows * (k / 256) * format.block_bytes();
        need("pairs weights", bytes.len(), size)?;
        need("pairs codebooks", codebooks.len(), CODEBOOK_WORDS)?;
        need("pairs planes", planes.elements, pairs.div_ceil(share) * k)?;
        need("pairs ids", ids.len(), pairs)?;
        need("pairs y", y.len(), pairs * n_rows)?;
        if pairs == 0 {
            return Ok(());
        }
        let (count_i, n_i, k_i, share_i) = (count as i32, n_rows as i32, k as i32, share as i32);
        let mut l = Cuda::launch(stream, &self.pairs[format as usize]);
        l.arg(bytes)
            .arg(codebooks)
            .arg(&planes.hi)
            .arg(&planes.mid)
            .arg(&planes.lo)
            .arg(&planes.d)
            .arg(ids)
            .arg(&mut *y)
            .arg(&count_i)
            .arg(&n_i)
            .arg(&k_i)
            .arg(&share_i);
        // SAFETY: a row of blocks a pair, a warp eight output rows; the
        // router keeps `ids` below `count`, and every length is checked
        // above.
        unsafe { l.launch(cfg((n_rows.div_ceil(8 * WARPS), pairs, 1), 128, 0)) }?;
        Ok(())
    }

    /// `y[r][n] = sum_k x[r][k] w[n][k]` in fp32, `w` a bf16 matrix as the
    /// file stores it. `k` is a multiple of 128.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_bf16(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        rows: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        need("gemv bf16 weights", w.len(), 2 * n_rows * k)?;
        self.float_gemv(stream, &self.gemv_bf16, w, x, y, rows, n_rows, k)
    }

    /// [`Self::gemv_bf16`] for an fp32 matrix.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_f32(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        rows: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        need("gemv f32 weights", w.len(), n_rows * k)?;
        self.float_gemv(stream, &self.gemv_f32, w, x, y, rows, n_rows, k)
    }

    #[allow(clippy::too_many_arguments)]
    fn float_gemv<T>(
        &self,
        stream: &Arc<CudaStream>,
        kernel: &crate::dev::CudaFunction,
        w: &CudaSlice<T>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        rows: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        if !k.is_multiple_of(128) {
            return Err(InklingError::Shape("a float GEMV over a multiple of 128"));
        }
        need("float gemv x", x.len(), rows * k)?;
        need("float gemv y", y.len(), rows * n_rows)?;
        if rows == 0 || n_rows == 0 {
            return Ok(());
        }
        let (n_i, k_i) = (n_rows as i32, k as i32);
        let mut l = Cuda::launch(stream, kernel);
        l.arg(w).arg(x).arg(&mut *y).arg(&n_i).arg(&k_i);
        // SAFETY: a warp an output row below `n_rows`, a row of blocks an
        // activation row, all inside the lengths checked above and by the
        // callers.
        unsafe { l.launch(cfg((n_rows.div_ceil(8), rows, 1), 256, 0)) }?;
        Ok(())
    }
}
