//! Dense Q8_0 products, the router's in floats, and the embedding's rows.

use std::ops::Range;
use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::{Activations, Res, TrunkError, TrunkKernels, elementwise, grid, need};
use crate::backend::Cuda;
use crate::kernels::hgemm::bf16_half_exponent;
use cudarc::driver::{CudaSlice, CudaStream};

/// Most rows of activations [`TrunkKernels::gemv`] takes.
pub const GEMV_MAX_ROWS: usize = 8;

/// Most matrices one [`TrunkKernels::gemv`] multiplies by.
pub const MAX_RUNS: usize = 4;

/// A Q8_0 matrix on the device with its quants and scales apart: `[rows][k]`
/// int8, `[rows][k / 32]` binary16. The bits are the file's.
pub struct Dense {
    pub quants: CudaSlice<i8>,
    pub scales: CudaSlice<u16>,
    pub rows: usize,
    pub k: usize,
}

/// Warps of one matrix product, four a block and eight a processor. The
/// weights a warp has read or is reading are 8 KB, and past what the
/// processor's first cache holds of them more warps make it slower.
const WARPS: usize = 576;
/// Rows of a matrix a warp has at a time.
const ROWS_WARP: usize = 8;
const BLOCK_WARPS: usize = 4;

/// Blocks for `groups` groups of rows, of which a warp takes one after
/// another: no more than [`WARPS`], and so many that every warp has the
/// same number or one less. One group over would be a round of its own.
fn blocks(groups: usize) -> usize {
    let rounds = groups.div_ceil(WARPS).max(1);
    groups.div_ceil(rounds).div_ceil(BLOCK_WARPS)
}

impl Dense {
    /// Upload `rows` rows of `k`.
    pub fn upload(
        stream: &Arc<CudaStream>,
        quants: &[i8],
        scales: &[u16],
        rows: usize,
        k: usize,
    ) -> Res<Self> {
        if !k.is_multiple_of(512) || !rows.is_multiple_of(8) {
            return Err(TrunkError::Shape(
                "a dense matrix is whole eights of rows, k a multiple of 512",
            ));
        }
        need("dense quants", rows * k, quants.len())?;
        need("dense scales", rows * k / 32, scales.len())?;
        Ok(Self {
            quants: Cuda::upload(stream, &quants[..rows * k])?,
            scales: Cuda::upload(stream, &scales[..rows * k / 32])?,
            rows,
            k,
        })
    }

    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        self.quants.len() + 2 * self.scales.len()
    }
}

/// A matrix of floats on the device.
pub enum Floats {
    /// As the file has them.
    Full(CudaSlice<f32>),
    /// bf16, where that loses nothing. A converter writes a matrix that was
    /// trained in it as fp32, and half of what is then read is zeros.
    Brain {
        bytes: CudaSlice<u8>,
        /// The power of two that brings the values into binary16's range
        /// ([`bf16_half_exponent`]).
        exponent: i32,
    },
}

impl Floats {
    /// Upload `values` in the smaller form that has every one of them.
    pub fn upload(stream: &Arc<CudaStream>, values: &[f32]) -> Res<Self> {
        Ok(if values.iter().all(|v| v.to_bits() & 0xffff == 0) {
            let upper = |v: &f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
            let bytes: Vec<u8> = values.iter().flat_map(upper).collect();
            Self::Brain {
                exponent: bf16_half_exponent(&bytes),
                bytes: Cuda::upload(stream, &bytes)?,
            }
        } else {
            Self::Full(Cuda::upload(stream, values)?)
        })
    }

    /// Values held.
    pub fn len(&self) -> usize {
        match self {
            Self::Full(b) => b.len(),
            Self::Brain { bytes, .. } => bytes.len() / 2,
        }
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        match self {
            Self::Full(b) => 4 * b.len(),
            Self::Brain { bytes, .. } => bytes.len(),
        }
    }
}

/// One matrix of a [`TrunkKernels::gemv`] and where its products go:
/// `[positions][stride]` fp32, a position's from the start of its row.
pub struct Run<'a> {
    pub w: &'a Dense,
    pub to: &'a mut CudaSlice<f32>,
    pub stride: usize,
}

impl<'a> Run<'a> {
    /// Rows of products without a gap between them.
    pub fn new(w: &'a Dense, to: &'a mut CudaSlice<f32>) -> Self {
        let stride = w.rows;
        Self { w, to, stride }
    }
}

/// The activations of a [`TrunkKernels::gemv`]: `[positions][k]`, or one
/// position's from what they are made of, which saves the launch that makes
/// them. The bits are the same.
#[derive(Clone, Copy)]
pub enum Input<'a> {
    Rows(&'a CudaSlice<f32>),
    /// As [`TrunkKernels::norm`] makes them.
    Normed {
        x: &'a CudaSlice<f32>,
        weight: &'a CudaSlice<f32>,
        eps: f32,
    },
    /// As [`TrunkKernels::join`] does; `k` is its stride.
    Joined {
        gate_up: &'a CudaSlice<f32>,
        routed: &'a CudaSlice<f32>,
        hidden: usize,
        latent: usize,
    },
}

/// Most columns of a row made in the launch. Mirrors `H4_STAGED_MOST`.
const STAGED_MOST: usize = 3072;

impl Input<'_> {
    fn check(&self, positions: usize, k: usize) -> Res<()> {
        if !matches!(self, Self::Rows(_)) && (positions != 1 || k > STAGED_MOST) {
            return Err(TrunkError::Shape(
                "one position of up to 3,072 columns, made in the launch",
            ));
        }
        if let Self::Joined { hidden, latent, .. } = self
            && !(hidden.is_multiple_of(4) && latent.is_multiple_of(4) && hidden + latent <= k)
        {
            return Err(TrunkError::Shape("a joined row of whole fours, within k"));
        }
        match self {
            Self::Rows(x) => need("gemv x", positions * k, x.len()),
            Self::Normed { x, weight, .. } => {
                need("gemv x", k, x.len())?;
                need("gemv x's norm", k, weight.len())
            }
            Self::Joined {
                gate_up,
                routed,
                hidden,
                latent,
            } => {
                need("gemv x's gate and up", 2 * hidden, gate_up.len())?;
                need("gemv x's routed", *latent, routed.len())
            }
        }
    }
}

impl TrunkKernels {
    /// `runs[r].to[t][n] = sum_k runs[r].w[n][k] * x[t][k]` for up to
    /// [`GEMV_MAX_ROWS`] positions: every matrix that reads `x`, in one
    /// launch. A position's products are the same bits whatever positions
    /// and matrices are beside it.
    pub fn gemv(
        &self,
        stream: &Arc<CudaStream>,
        x: Input<'_>,
        runs: &mut [Run<'_>],
        positions: usize,
    ) -> Res<()> {
        if !(1..=MAX_RUNS).contains(&runs.len()) || !(1..=GEMV_MAX_ROWS).contains(&positions) {
            return Err(TrunkError::Shape(
                "one to four matrices, and one to eight positions",
            ));
        }
        let k = runs[0].w.k;
        x.check(positions, k)?;
        let (mut ends, mut strides) = ([i32::MAX; MAX_RUNS], [0i32; MAX_RUNS]);
        let mut rows_all = 0;
        for (i, r) in runs.iter().enumerate() {
            if r.w.k != k || r.stride < r.w.rows {
                return Err(TrunkError::Shape(
                    "matrices of one k, a row of products no longer than its stride",
                ));
            }
            rows_all += r.w.rows;
            ends[i] = rows_all as i32;
            strides[i] = r.stride as i32;
            need(
                "gemv out",
                (positions - 1) * r.stride + r.w.rows,
                r.to.len(),
            )?;
        }
        // Up to six positions share a read of the weights. More are two
        // tiles, each with half of them: eight in one take as long, for a
        // warp that has as many inputs to read reads little else.
        let tiles = positions.div_ceil(self.gemv.len());
        let tile = positions.div_ceil(tiles);
        let shape = [k as i32, rows_all as i32, positions as i32];
        let missing = runs.len()..MAX_RUNS;
        let widths = match x {
            Input::Joined { hidden, latent, .. } => [hidden as i32, latent as i32],
            _ => [0; 2],
        };
        let mut l = Cuda::launch(
            stream,
            match x {
                Input::Rows(_) => &self.gemv[tile - 1],
                Input::Normed { .. } => &self.gemv_normed,
                Input::Joined { .. } => &self.gemv_joined,
            },
        );
        match &x {
            Input::Rows(x) => l.arg(*x),
            Input::Normed { x, weight, eps } => l.arg(*x).arg(*weight).arg(eps),
            Input::Joined {
                gate_up, routed, ..
            } => {
                l.arg(*gate_up).arg(*routed);
                l.arg(&widths[0]).arg(&widths[1])
            }
        };
        for r in runs.iter() {
            l.arg(&r.w.quants);
        }
        for _ in missing.clone() {
            l.arg(&self.null);
        }
        for r in runs.iter() {
            l.arg(&r.w.scales);
        }
        for _ in missing.clone() {
            l.arg(&self.null);
        }
        for r in runs.iter_mut() {
            l.arg(&mut *r.to);
        }
        for _ in missing {
            l.arg(&self.null);
        }
        for v in ends.iter().chain(&strides).chain(&shape) {
            l.arg(v);
        }
        // SAFETY: four warps of eight rows a block cover every matrix,
        // whose length `upload` checked; one is whole eights of rows, so no
        // warp has rows of two; the input and every output were checked
        // against the launch above, and a missing matrix starts past the
        // last row.
        unsafe {
            l.launch(grid(
                blocks(rows_all / ROWS_WARP),
                tiles,
                32 * BLOCK_WARPS as u32,
            ))
        }?;
        Ok(())
    }

    /// The rows `some` of `w` as binary16 `[rows][k]` from the start of
    /// `out`: the values the tensor-core GEMM stages them as, for a library
    /// GEMM to contract.
    pub fn dense_half(
        &self,
        stream: &Arc<CudaStream>,
        w: &Dense,
        some: Range<usize>,
        out: &mut CudaSlice<u16>,
    ) -> Res<()> {
        if some.end > w.rows || some.is_empty() {
            return Err(TrunkError::Shape("some of a matrix's rows"));
        }
        let (from, len) = (some.start * w.k, some.len() * w.k);
        need("dense half", len, out.len())?;
        let q = Cuda::address(&w.quants, stream).element::<i8>(from);
        let d = Cuda::address(&w.scales, stream).element::<u16>(from / 32);
        let words = (len / 16) as i64;
        let mut l = Cuda::launch(stream, &self.dense_half);
        l.arg(&q).arg(&d).arg(out).arg(&words);
        // SAFETY: a thread sixteen codes of the rows, which `upload` checked
        // are there, their scale, and as many of `out`, checked above; `k` is
        // whole thirty-twos, so every address is as aligned as a buffer.
        unsafe { l.launch(grid(len.div_ceil(16 * 256), 1, 256)) }?;
        Ok(())
    }

    /// `out[t][n] = sum_k w[n][k] * x[t][k]` over a matrix of floats, `rows`
    /// by `k`, for any number of positions.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_float(
        &self,
        stream: &Arc<CudaStream>,
        w: &Floats,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        k: usize,
        positions: usize,
    ) -> Res<()> {
        if !k.is_multiple_of(256) || !rows.is_multiple_of(4) {
            return Err(TrunkError::Shape(
                "a matrix of floats of whole fours of rows, k a multiple of 256",
            ));
        }
        need("gemv_float w", rows * k, w.len())?;
        need("gemv_float x", positions * k, x.len())?;
        need("gemv_float out", positions * rows, out.len())?;
        if positions == 0 {
            return Ok(());
        }
        let (kernel, tile) = match positions {
            1 => (0, 1),
            2 => (1, 2),
            3..=4 => (2, 4),
            _ => (3, 8),
        };
        let kernels = match w {
            Floats::Full(_) => &self.gemv_f32,
            Floats::Brain { .. } => &self.gemv_bf16,
        };
        let (k_i, n_i, t_i) = (k as i32, rows as i32, positions as i32);
        let mut l = Cuda::launch(stream, &kernels[kernel]);
        match w {
            Floats::Full(b) => l.arg(b),
            Floats::Brain { bytes, .. } => l.arg(bytes),
        };
        l.arg(x).arg(out).arg(&k_i).arg(&n_i).arg(&t_i);
        // SAFETY: four warps of four rows a block, inside the lengths
        // checked above; positions past the last are skipped.
        unsafe { l.launch(grid(rows.div_ceil(16), positions.div_ceil(tile), 128)) }?;
        Ok(())
    }

    /// Rows of raw Q8_0 blocks, `n` elements each, as fp32 in `copies`
    /// streams: `out[t][s] = dequantize(rows[t])`.
    pub fn embed(
        &self,
        stream: &Arc<CudaStream>,
        rows: &CudaSlice<u8>,
        out: &mut CudaSlice<f32>,
        n: usize,
        copies: usize,
        positions: usize,
    ) -> Res<()> {
        need("embed rows", positions * n / 32 * 34, rows.len())?;
        need("embed out", positions * copies * n, out.len())?;
        if positions == 0 {
            return Ok(());
        }
        let (n_i, c_i) = (n as i32, copies as i32);
        let mut l = Cuda::launch(stream, &self.embed);
        l.arg(rows).arg(out).arg(&n_i).arg(&c_i);
        // SAFETY: a block a position below `positions`, inside the lengths
        // checked above.
        unsafe { l.launch(grid(positions, 1, 512)) }?;
        Ok(())
    }

    /// `out[t] = x[t] / rms(x[t]) * weight` over rows of `n`.
    #[allow(clippy::too_many_arguments)]
    pub fn norm(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        out: Activations<'_>,
        n: usize,
        positions: usize,
        eps: f32,
    ) -> Res<()> {
        need("norm x", positions * n, x.len())?;
        need("norm weight", n, weight.len())?;
        out.need("norm out", positions * n)?;
        if positions == 0 {
            return Ok(());
        }
        let n_i = n as i32;
        let null = &self.null;
        let mut l = Cuda::launch(stream, &self.norm);
        l.arg(x).arg(weight);
        match out.full {
            Some(b) => l.arg(b),
            None => l.arg(null),
        };
        match out.half {
            Some(b) => l.arg(b),
            None => l.arg(null),
        };
        l.arg(&n_i).arg(&eps);
        // SAFETY: a block a position below `positions`, inside the lengths
        // checked above; a missing output is null and not written.
        unsafe { l.launch(grid(positions, 1, 256)) }?;
        Ok(())
    }

    /// Round `n` values to binary16.
    pub fn to_half(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<u16>,
        n: usize,
    ) -> Res<()> {
        need("to_half x", n, x.len())?;
        need("to_half out", n, out.len())?;
        if n == 0 {
            return Ok(());
        }
        let n_i = n as i64;
        let mut l = Cuda::launch(stream, &self.to_half);
        l.arg(x).arg(out).arg(&n_i);
        // SAFETY: the grid-stride loop is bounded by `n`, checked above.
        unsafe { l.launch(elementwise(n)) }?;
        Ok(())
    }
}
