//! A matrix times a few rows.

use std::ops::Range;
use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::hgemm::{CODEBOOK_WORDS, LowBit};
use super::super::inkling::{InklingError, cfg, need};
use super::super::muse::Act22;
use super::kernels::NemoKernels;
use super::plain::is_plain_for;
use super::stack::{StackWeight, WiredRun};
use crate::comm::WireOut;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// Most rows one launch contracts, and so of a narrow pass. Mirrors
/// `NEMO_FEW`.
pub const GEMV_MAX_ROWS: usize = 6;
/// Most rows that a matrix by itself has a kernel for: more go where a stack
/// of matrices does.
pub(super) const SINGLE_ROWS: usize = 4;

/// Output rows a warp takes, and warps a block: what `gemv.cuh` instantiates.
pub(super) const TILE: usize = 4;
pub(super) const WARPS: usize = 4;

/// What a loop of a kernel steps past the end of a row by, at most.
const TRIP: usize = 512;

/// A side of a matrix as the kernels take it: an `int`, and one that they can
/// step past.
pub(super) fn int(side: usize) -> Result<i32, InklingError> {
    let past = side.checked_add(TRIP).map(i32::try_from);
    match (past, i32::try_from(side)) {
        (Some(Ok(_)), Ok(side)) => Ok(side),
        _ => Err(InklingError::Shape("a matrix whose sides an int counts")),
    }
}

/// A matrix `[n_rows][k]` the decode products read.
#[derive(Debug, Clone, Copy)]
pub enum NemoWeight<'a> {
    /// A codebook format or Q6_K, sorted by field ([`LowBit::planes`]), and
    /// the codebooks ([`LowBit::codebooks`]).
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

impl<'a> NemoWeight<'a> {
    /// The place of its kernels, once it is known to hold `[n_rows][k]`.
    pub(super) fn format(self, n_rows: usize, k: usize) -> Result<usize, InklingError> {
        match self {
            Self::LowBit {
                format,
                bytes,
                codebooks,
            } => {
                let size = n_rows * (k / 256) * format.block_bytes();
                need("low-bit weights", bytes.len(), size)?;
                need("codebooks", codebooks.len(), CODEBOOK_WORDS)?;
                Ok(format as usize)
            }
            Self::Q8_0 { q, scales } => {
                need("q8_0 weights", q.len(), n_rows * k)?;
                need("q8_0 scales", scales.len(), n_rows * k / 32)?;
                Ok(LowBit::ALL.len())
            }
        }
    }

    /// Its elements and what goes with them, on the device.
    pub(super) fn addresses(self, stream: &Arc<CudaStream>) -> [u64; 2] {
        match self {
            Self::LowBit {
                bytes, codebooks, ..
            } => [
                Cuda::address(bytes, stream).raw(),
                Cuda::address(codebooks, stream).raw(),
            ],
            Self::Q8_0 { q, scales } => [
                Cuda::address(q, stream).raw(),
                Cuda::address(scales, stream).raw(),
            ],
        }
    }

    fn push(self, l: &mut <Cuda as Backend>::Launch<'a>) {
        match self {
            Self::LowBit {
                bytes, codebooks, ..
            } => l.arg(bytes).arg(codebooks),
            Self::Q8_0 { q, scales } => l.arg(q).arg(scales),
        };
    }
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
        let k_i = int(k)?;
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
    /// depend on the rows beside it. `n_rows` is a multiple of four and `k`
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
        if rows > GEMV_MAX_ROWS || !k.is_multiple_of(256) || !n_rows.is_multiple_of(TILE) {
            return Err(InklingError::Shape(
                "a few rows against whole superblocks, a multiple of four of them",
            ));
        }
        need("gemv planes", planes.elements, rows * k)?;
        need("gemv y", y.len(), rows * n_rows)?;
        let format = w.format(n_rows, k)?;
        if rows == 0 || n_rows == 0 {
            return Ok(());
        }
        let plain = matches!(w, NemoWeight::Q8_0 { .. }) && is_plain_for(1, rows, k);
        if plain || rows > SINGLE_ROWS {
            let run = WiredRun {
                w: StackWeight::Nemo(w),
                rows: n_rows,
                some: n_rows,
                out: Cuda::address(&*y, stream).raw(),
                apart: n_rows,
                to: WireOut::NONE,
            };
            let run = core::iter::once(run);
            // SAFETY: the lengths are checked above, and `y` is borrowed until
            // the launch is on `stream`, which orders it.
            return unsafe {
                match plain {
                    true => self.plain(stream, planes, None, run, &[], rows, k),
                    false => self.stack_formats(stream, planes, None, run, &[], rows, k),
                }
            };
        }
        let (n_i, k_i) = (int(n_rows)?, int(k)?);
        let mut l = Cuda::launch(stream, &self.gemv[format][rows - 1]);
        w.push(&mut l);
        l.arg(&planes.hi)
            .arg(&planes.mid)
            .arg(&planes.lo)
            .arg(&planes.d)
            .arg(&mut *y)
            .arg(&n_i)
            .arg(&k_i);
        let grid = n_rows.div_ceil(TILE * WARPS);
        // SAFETY: a warp its tile of output rows below `n_rows`, a multiple
        // of it; it reads those rows of `w` and every activation row, and
        // writes their columns of `y`, inside the lengths checked above.
        unsafe { l.launch(cfg((grid, 1, 1), 32 * WARPS as u32, 0)) }?;
        Ok(())
    }

    /// Rows `rows` of a matrix `[n_rows][k]` as binary16, `[..][k]` from the
    /// start of `out`, each weight rounded once, for a library GEMM to
    /// contract. `k` is a multiple of 256.
    pub fn half(
        &self,
        stream: &Arc<CudaStream>,
        w: NemoWeight<'_>,
        rows: Range<usize>,
        out: &mut CudaSlice<u16>,
        n_rows: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        if !k.is_multiple_of(256) || rows.end > n_rows {
            return Err(InklingError::Shape("rows of whole superblocks it has"));
        }
        let format = w.format(n_rows, k)?;
        need("half out", out.len(), rows.len() * k)?;
        let count = rows.len() * k / 16;
        if count == 0 {
            return Ok(());
        }
        let (row0, count_i) = (rows.start as i64, count as i64);
        let (n_i, k_i) = (int(n_rows)?, int(k)?);
        let mut l = Cuda::launch(stream, &self.half[format]);
        w.push(&mut l);
        l.arg(&mut *out).arg(&row0).arg(&count_i);
        l.arg(&n_i).arg(&k_i);
        // SAFETY: a thread sixteen weights of the rows, which the matrix
        // has, and as many of `out`, both checked above.
        unsafe { l.launch(cfg((count.div_ceil(256), 1, 1), 256, 0)) }?;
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
        let (n_i, k_i) = (int(n_rows)?, int(k)?);
        let mut l = Cuda::launch(stream, kernel);
        l.arg(w).arg(x).arg(&mut *y).arg(&n_i).arg(&k_i);
        // SAFETY: a warp an output row below `n_rows`, a row of blocks an
        // activation row, all inside the lengths checked above and by the
        // callers.
        unsafe { l.launch(cfg((n_rows.div_ceil(8), rows, 1), 256, 0)) }?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_side_an_int_cannot_count_past_is_refused() {
        assert_eq!(int(0).unwrap(), 0);
        assert_eq!(int(12_288).unwrap(), 12_288);
        let most = i32::MAX as usize - TRIP;
        assert_eq!(int(most).unwrap() as usize, most);
        // The first whole superblocks whose last trip would wrap, what no
        // int holds, and what one would have been cut down from.
        for side in [
            most + 1,
            2_147_483_392,
            1 << 31,
            (1 << 32) + 256,
            usize::MAX,
        ] {
            assert!(int(side).is_err(), "{side}");
        }
    }
}
