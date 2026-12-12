//! Turing integer tensor cores: `mma.sync.aligned.m8n8k16.s32.s8.s8.s32`.
//!
//! The instruction the prefill argument turns on. `docs/OPTIMIZATION.md` §4.1
//! shows llama.cpp's prefill throughput sitting at ~61% of this engine's
//! absolute *fp32* ceiling: fp32 cannot win prefill, and no amount of tuning
//! changes that. Integer tensor cores are the only path, and this module is
//! the primitive they are built on.
//!
//! # Why int8 and not fp16
//!
//! Measured on this card: `m8n8k16` s8 runs at ~198 TOP/s against `m16n8k8`
//! fp16's ~99 TFLOP/s and scalar fp32's ~17.9 TFLOP/s. Twice the fp16 rate is
//! the smaller reason. The larger one is that the weights are **already**
//! quantized — the model ships Q6_K and Q8_0, so an int8 operand is the native
//! format, while an fp16 operand would mean dequantizing to a type *wider*
//! than the data carries.
//!
//! # What is reachable, verified against SASS rather than NVRTC
//!
//! `m8n8k16.s32.s8.s8.s32` and `m16n8k8.f32.f16.f16.f32` both assemble at
//! `sm_75`. **`m16n8k16` does not**: NVRTC accepts it at `compute_75` and
//! emits PTX, then ptxas rejects it (`Feature '.m16n8k16' requires .target
//! sm_80 or higher`). NVRTC success is not evidence of reachability. Anything
//! wanting a wider K decomposes into `m8n8k16` steps sharing one accumulator,
//! which is what llama.cpp's `mma.cuh`, TurboMind's `core/mma.h` and vLLM's
//! `marlin_mma.h` all do.
//!
//! # The fragment layout, and why it is gated exactly
//!
//! A wrong fragment layout is *the* characteristic defect of a hand-written
//! MMA port: it produces finite, plausible, entirely wrong numbers, and no
//! tolerance separates it from arithmetic noise.
//!
//! So this kernel is gated on **bit-exact equality** with
//! `llmcuda_kernels::mma::int8_gemm` — possible only because integer addition
//! is associative, so the device and the reference may sum the same products
//! in different orders and must still agree to the last bit. Every fp32 kernel
//! in this workspace accepts a tolerance for exactly the reason this one does
//! not.
//!
//! Layout, from the PTX ISA, with lane `l` in `0..32`:
//!
//! ```text
//!   A (8x16 row-major)   row = l >> 2,  columns (l & 3) * 4 + {0,1,2,3}
//!   B (16x8 col-major)   col = l >> 2,  rows    (l & 3) * 4 + {0,1,2,3}
//!   C/D (8x8)            row = l >> 2,  columns (l & 3) * 2 + {0,1}
//! ```
//!
//! The accumulator's stride is 2 and the operands' is 4. Assuming they match
//! is the easy mistake, and `llmcuda_kernels::mma` spells all three in Rust so a
//! host test can check the tiling covers each element exactly once.

use super::q8_repack::{Q8Repack, Q8RepackError};
use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use std::sync::Arc;

/// Rows of the output tile, fixed by the instruction.
pub const MMA_M: usize = 8;
/// Columns of the output tile, fixed by the instruction.
pub const MMA_N: usize = 8;
/// Contraction elements consumed per instruction, fixed by the instruction.
pub const MMA_K: usize = 16;

const MMA_SRC: &str = concat!("\n", include_str!("mma.cuh"),);

/// Something went wrong compiling or launching the integer MMA kernel.
#[derive(Debug)]
pub enum MmaError {
    /// NVRTC rejected the source, or the module failed to load.
    ///
    /// On `sm_75` the likely cause is an instruction that needs `sm_80`. Note
    /// that such a failure surfaces here at *module load*, not at compile:
    /// NVRTC accepts `m16n8k16` and ptxas rejects it.
    Compile(String),
    /// The driver failed.
    Driver(DriverError),
    /// `k` is not a whole number of `MMA_K` steps.
    ///
    /// Rejected rather than padded: padding would need a masked tail load, and
    /// silently truncating would produce a plausible wrong product.
    RaggedContraction { k: usize },
    /// A buffer is not the size the declared shape implies.
    BufferShape {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
}

impl std::fmt::Display for MmaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(m) => write!(f, "integer MMA kernel compilation failed: {m}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::RaggedContraction { k } => write!(
                f,
                "contraction length {k} is not a multiple of {MMA_K}, which is the \
                 instruction's K and not a tunable",
            ),
            Self::BufferShape {
                what,
                expected,
                actual,
            } => write!(
                f,
                "{what} holds {actual} elements, the shape implies {expected}"
            ),
        }
    }
}

impl std::error::Error for MmaError {}

impl From<DriverError> for MmaError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

impl From<Q8RepackError> for MmaError {
    fn from(e: Q8RepackError) -> Self {
        match e {
            Q8RepackError::Driver(e) => Self::Driver(e),
            Q8RepackError::Ragged { elements } => Self::RaggedContraction { k: elements },
            Q8RepackError::BufferShape {
                what,
                expected,
                actual,
            } => Self::BufferShape {
                what,
                expected,
                actual,
            },
        }
    }
}

/// Output rows one warp accumulates.
///
/// Spelled here and as `MMA_ROWS` in the kernel; the two must agree.
pub const MMA_ROWS: usize = 64;

/// Tokens one warp accumulates — the instruction's M, not a tunable.
pub const MMA_TOKENS: usize = MMA_M;

/// Tokens one warp accumulates in the split-layout projection.
///
/// Unlike [`MMA_TOKENS`] this *is* a tunable. Together with [`MMA_ROWS`] it
/// sets both the arithmetic intensity — one B fragment feeds every token tile,
/// so extra tiles multiply the operations per weight byte without touching the
/// weight traffic — and the register pressure, which is
/// `(MMA_SPLIT_TOKS / 8) * (MMA_ROWS / 8) * 2` accumulators per thread.
///
/// # Why 32
///
/// The token tile divides the grid — `grid.y` is `tokens / MMA_SPLIT_TOKS`
/// and **every block in `y` re-reads the whole weight band** — which argues
/// for a wide tile. But each block stages the band in shared memory once,
/// with `uint4` loads, so that traffic is small, and what a wide tile costs
/// is register pressure: `(MMA_SPLIT_TOKS / 8) * (MMA_ROWS / 8) * 2`
/// accumulators per thread, 128 of them at 64 x 64, which pins ptxas at 255
/// registers and eight warps to an SM. Halving it to 64 roughly doubles the
/// resident warps.
///
/// Swept end to end with the staged tile, tok/s at n = 512:
///
/// | warps x tokens x rows | tok/s |
/// | --- | ---: |
/// | **4 x 32 x 64** | **2,255.68** |
/// | 2 x 32 x 64 | 2,239.56 |
/// | 4 x 16 x 64 | 2,212.23 |
/// | 8 x 16 x 64 | 2,152.69 |
/// | 4 x 64 x 64 | 2,142.98 |
/// | 4 x 32 x 32 | 2,123.91 |
/// | 4 x 32 x 128 | 2,085.36 |
/// | 8 x 64 x 64 | 2,077.50 |
///
/// A tuning result is only valid against the kernel structure it was measured
/// on: without the staged tile, 64 measured ahead. And the isolated
/// `bench_mma` benchmark points the wrong way here — a microbenchmark of a
/// kernel that re-reads a weight measures cache residency it will not have in
/// situ.
pub const MMA_SPLIT_TOKS: usize = 32;

/// Contraction the split projection stages per trip. Mirrors `PROJ_KC`.
pub const PROJ_KC: usize = 128;

/// Padded row stride of the staged weight tile, in bytes. Mirrors
/// `PROJ_WSTRIDE`.
///
/// 144 and not `PROJ_KC`: the fragment load is `row = lane >> 2` with four
/// consecutive bytes per lane, so at a 128-byte stride all eight rows of a
/// fragment land on the same bank and the read is an eight-way conflict. 144
/// bytes is 36 words and `36 mod 32 == 4`, which tiles the banks exactly.
const PROJ_WSTRIDE: usize = 144;

/// Shared bytes one split-projection block needs: the staged weight tile plus
/// its per-32 scales.
const fn proj_shared_bytes() -> u32 {
    (MMA_ROWS * PROJ_WSTRIDE + MMA_ROWS * (PROJ_KC / 32) * size_of::<f32>()) as u32
}

/// Batch width at or above which the engine's blocks route their projections
/// through the integer tensor cores.
///
/// Deliberately **not** [`MMA_SPLIT_TOKS`]. They answer different questions:
/// the tile is how much work one warp holds, and this is whether a batch is
/// wide enough to be worth quantizing activations for at all. A decode step
/// of one token would pay the whole fixed cost to fill an eighth of a
/// fragment.
pub const MMA_SPLIT_TOKENS: usize = 64;

/// The compiled integer tensor-core kernels.
pub struct MmaKernels {
    gemm: CudaFunction,
    quantize: CudaFunction,
    proj: CudaFunction,
    proj_split: CudaFunction,
    proj_split_h: CudaFunction,
    repack: Q8Repack,
}

impl MmaKernels {
    /// Compile for the context's device.
    ///
    /// A failure here on `sm_75` is the reachability signal that matters: the
    /// module is what ptxas has to accept, and ptxas is stricter than NVRTC.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, MmaError> {
        let ptx = Cuda::compile(ctx, MMA_SRC, "mma_int8").map_err(MmaError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let rust = super::load_rust_kernels(ctx)?;
        Ok(Self {
            gemm: Cuda::kernel(&module, "mma_int8_gemm")?,
            quantize: Cuda::kernel(&rust, "mma_quantize_rows_q8")?,
            proj: Cuda::kernel(&module, "mma_q8_0_proj")?,
            proj_split: Cuda::kernel(&module, "mma_q8_0_proj_split")?,
            proj_split_h: Cuda::kernel(&module, "mma_q8_0_proj_split_h")?,
            repack: Q8Repack::from_module(&rust)?,
        })
    }

    /// Quantize `x` (`[rows][k]` fp32) to int8 with one scale per 32 elements.
    ///
    /// `q` is `[rows][k]` and `scales` is `[rows][k / 32]`. This is the operand
    /// the model does not already ship: weights are Q8_0 and feed the tensor
    /// cores directly, activations are fp32 and must be narrowed to match.
    ///
    /// **This is the step that costs accuracy**, and it is the same step
    /// llama.cpp takes before its own int8 matmuls. `docs/ORACLE.md` §8 item 0
    /// measures llama.cpp's activation quantization as 1,000-10,000x less
    /// accurate than this engine's fp32 path on a single projection; adopting
    /// it here trades that advantage for the tensor cores it unlocks.
    pub fn quantize_rows(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        q: &mut CudaSlice<i8>,
        scales: &mut CudaSlice<f32>,
        rows: usize,
        k: usize,
    ) -> Result<(), MmaError> {
        if !k.is_multiple_of(32) {
            return Err(MmaError::RaggedContraction { k });
        }
        expect_at_least("quantize x", x.len(), rows * k)?;
        expect_at_least("quantize q", q.len(), rows * k)?;
        expect_at_least("quantize scales", scales.len(), rows * k / 32)?;
        if rows == 0 {
            return Ok(());
        }

        const WARPS: u32 = 4;
        let cfg = LaunchDims {
            grid_dim: (rows as u32, (k / 32).div_ceil(WARPS as usize) as u32, 1),
            block_dim: (32, WARPS, 1),
            shared_mem_bytes: 0,
        };
        let k_i = k as i32;
        let mut builder = Cuda::launch(stream, &self.quantize);
        builder.arg(x).arg(&mut *q).arg(&mut *scales).arg(&k_i);
        // SAFETY: one warp per (row, 32-element block) over a grid covering
        // every block and returning above it, so no lane touches an index
        // beyond `rows * k`, which all three buffers were checked against.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`Q8Repack::repack_q8_0_half`], whose result is what
    /// [`Self::q8_0_proj_split_half`] reads: the difference between the two
    /// layouts is 3.2x.
    pub fn repack_q8_0_half(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<u8>,
        q: &mut CudaSlice<i8>,
        scales: &mut CudaSlice<u16>,
        elements: usize,
    ) -> Result<(), MmaError> {
        Ok(self
            .repack
            .repack_q8_0_half(stream, src, q, scales, elements)?)
    }

    /// As [`Self::q8_0_proj`], over a weight layout with the scales split out.
    ///
    /// `wq` is `[n_rows][k]` int8 and `ws` is `[n_rows][k / 32]` fp32 — the
    /// same numbers a Q8_0 tensor carries, rearranged so every operand load is
    /// aligned and contiguous. See the kernel's comment for why that is worth
    /// a repack.
    #[allow(clippy::too_many_arguments)]
    pub fn q8_0_proj_split(
        &self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<f32>,
        xq: &CudaSlice<i8>,
        xs: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        k: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), MmaError> {
        // The staged weight tile is `PROJ_KC` wide, so the contraction has to
        // be a whole number of chunks and not merely of MMA steps.
        if !k.is_multiple_of(PROJ_KC) {
            return Err(MmaError::RaggedContraction { k });
        }
        expect_len("split wq", wq.len(), n_rows * k)?;
        expect_len("split ws", ws.len(), n_rows * k / 32)?;
        expect_at_least("split xq", xq.len(), tokens * k)?;
        expect_at_least("split xs", xs.len(), tokens * k / 32)?;
        expect_len("split out", out.len(), tokens * n_rows)?;
        if tokens == 0 || n_rows == 0 {
            return Ok(());
        }

        const WARPS: u32 = 4;
        let cfg = LaunchDims {
            grid_dim: (
                (n_rows as u32).div_ceil(MMA_ROWS as u32),
                (tokens as u32).div_ceil(WARPS * MMA_SPLIT_TOKS as u32),
                1,
            ),
            block_dim: (32, WARPS, 1),
            shared_mem_bytes: proj_shared_bytes(),
        };
        let (k_i, n_i, t_i) = (k as i32, n_rows as i32, tokens as i32);
        let mut builder = Cuda::launch(stream, &self.proj_split);
        builder
            .arg(wq)
            .arg(ws)
            .arg(xq)
            .arg(xs)
            .arg(&mut *out)
            .arg(&k_i)
            .arg(&n_i)
            .arg(&t_i);
        // SAFETY: as `q8_0_proj`, with both weight buffers checked against the
        // declared shape and every load and store guarded against `n_rows` and
        // `n_tokens`.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// As [`Self::q8_0_proj_split`], reading [`Self::repack_q8_0_half`]'s
    /// narrower scales.
    ///
    /// Same kernel body, same shared-memory staging — the scales are widened
    /// to fp32 on the way into shared, so only the global read differs and the
    /// mainloop is identical.
    #[allow(clippy::too_many_arguments)]
    pub fn q8_0_proj_split_half(
        &self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        xq: &CudaSlice<i8>,
        xs: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        k: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), MmaError> {
        if !k.is_multiple_of(PROJ_KC) {
            return Err(MmaError::RaggedContraction { k });
        }
        expect_len("split wq", wq.len(), n_rows * k)?;
        expect_len("split ws", ws.len(), n_rows * k / 32)?;
        expect_at_least("split xq", xq.len(), tokens * k)?;
        expect_at_least("split xs", xs.len(), tokens * k / 32)?;
        expect_len("split out", out.len(), tokens * n_rows)?;
        if tokens == 0 || n_rows == 0 {
            return Ok(());
        }

        const WARPS: u32 = 4;
        let cfg = LaunchDims {
            grid_dim: (
                (n_rows as u32).div_ceil(MMA_ROWS as u32),
                (tokens as u32).div_ceil(WARPS * MMA_SPLIT_TOKS as u32),
                1,
            ),
            block_dim: (32, WARPS, 1),
            shared_mem_bytes: proj_shared_bytes(),
        };
        let (k_i, n_i, t_i) = (k as i32, n_rows as i32, tokens as i32);
        let mut builder = Cuda::launch(stream, &self.proj_split_h);
        builder
            .arg(wq)
            .arg(ws)
            .arg(xq)
            .arg(xs)
            .arg(&mut *out)
            .arg(&k_i)
            .arg(&n_i)
            .arg(&t_i);
        // SAFETY: as `q8_0_proj_split`; the only difference is the width of
        // the scale array, which was length-checked against the same shape.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// `out[t][n] = sum_k weight[n][k] * x[t][k]` on integer tensor cores.
    ///
    /// `weight` is a Q8_0 GGUF tensor of `[n_rows][k]`; `xq` and `xs` are the
    /// output of [`Self::quantize_rows`] over `[tokens][k]`.
    ///
    /// The scales are applied after each 32-element block's int32
    /// accumulation, because they do not fit in int8 — which is where
    /// llama.cpp's MMQ applies them too.
    #[allow(clippy::too_many_arguments)]
    pub fn q8_0_proj(
        &self,
        stream: &Arc<CudaStream>,
        weight: &CudaSlice<u8>,
        xq: &CudaSlice<i8>,
        xs: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        k: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), MmaError> {
        if !k.is_multiple_of(32) {
            return Err(MmaError::RaggedContraction { k });
        }
        expect_len("proj weight", weight.len(), n_rows * k / 32 * 34)?;
        expect_len("proj xq", xq.len(), tokens * k)?;
        expect_len("proj xs", xs.len(), tokens * k / 32)?;
        expect_len("proj out", out.len(), tokens * n_rows)?;
        if tokens == 0 || n_rows == 0 {
            return Ok(());
        }

        const WARPS: u32 = 4;
        let cfg = LaunchDims {
            grid_dim: (
                (n_rows as u32).div_ceil(WARPS * MMA_ROWS as u32),
                (tokens as u32).div_ceil(MMA_TOKENS as u32),
                1,
            ),
            block_dim: (32, WARPS, 1),
            shared_mem_bytes: 0,
        };
        let (k_i, n_i, t_i) = (k as i32, n_rows as i32, tokens as i32);
        let mut builder = Cuda::launch(stream, &self.proj);
        builder
            .arg(weight)
            .arg(xq)
            .arg(xs)
            .arg(&mut *out)
            .arg(&k_i)
            .arg(&n_i)
            .arg(&t_i);
        // SAFETY: the grid covers `n_rows` in bands of `WARPS * MMA_ROWS` and
        // `tokens` in tiles of 8, and every operand load and every store is
        // guarded against both bounds. The weight's last byte for row
        // `n_rows - 1` is `(n_rows - 1) * (k/32) * 34 + 33`, which is the
        // length checked above.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// `d[m][n] = sum_k a[m][k] * b[n][k]`, exactly.
    ///
    /// `a` is `[m][k]` and `b` is `[n][k]`, both row-major and both int8.
    /// `d` is `[m][n]` int32. The result is **bit-exact** against
    /// `llmcuda_kernels::mma::int8_gemm` — integer addition is associative, so
    /// summation order cannot excuse a disagreement.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        stream: &Arc<CudaStream>,
        a: &CudaSlice<i8>,
        b: &CudaSlice<i8>,
        d: &mut CudaSlice<i32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), MmaError> {
        if !k.is_multiple_of(MMA_K) {
            return Err(MmaError::RaggedContraction { k });
        }
        expect_len("a", a.len(), m * k)?;
        expect_len("b", b.len(), n * k)?;
        expect_len("d", d.len(), m * n)?;

        let cfg = LaunchDims {
            grid_dim: (n.div_ceil(MMA_N) as u32, m.div_ceil(MMA_M) as u32, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let mut builder = Cuda::launch(stream, &self.gemm);
        builder
            .arg(a)
            .arg(b)
            .arg(&mut *d)
            .arg(&mi)
            .arg(&ni)
            .arg(&ki);
        // SAFETY: one warp per 8x8 output tile over a grid that covers `m` x
        // `n` and bounds-checks both axes; every operand load is guarded by
        // the same bounds and every buffer was checked against the declared
        // shape above. `k` is a whole number of 16-element steps, so the inner
        // loop reads exactly `k` elements per row.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}

/// Like [`expect_len`], for buffers a caller is allowed to over-allocate.
///
/// The activation scratch is sized once for the largest projection a block
/// runs and then reused by smaller ones, so "longer than needed" is its
/// ordinary state. Too small stays fatal: that is the read-past-the-end case.
fn expect_at_least(what: &'static str, actual: usize, needed: usize) -> Result<(), MmaError> {
    if actual >= needed {
        Ok(())
    } else {
        Err(MmaError::BufferShape {
            what,
            expected: needed,
            actual,
        })
    }
}

fn expect_len(what: &'static str, actual: usize, expected: usize) -> Result<(), MmaError> {
    if actual == expected {
        Ok(())
    } else {
        Err(MmaError::BufferShape {
            what,
            expected,
            actual,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_row_band_matches_the_kernel() {
        assert!(
            MMA_SRC.contains(&format!("#define MMA_ROWS {MMA_ROWS}\n")),
            "the kernel's row band must equal the host's, or the launch grid \
             stops covering the output rows",
        );
        assert!(
            MMA_SRC.contains(&format!("#define MMA_TOKS {MMA_SPLIT_TOKS}\n")),
            "the kernel's token tile must equal the host's, or the launch grid \
             stops covering the tokens",
        );
        assert_eq!(MMA_ROWS % MMA_N, 0, "the band must be whole 8-row tiles");
        assert_eq!(
            MMA_SPLIT_TOKENS % MMA_M,
            0,
            "the token tile must be whole 8-token MMA tiles",
        );
    }
}
