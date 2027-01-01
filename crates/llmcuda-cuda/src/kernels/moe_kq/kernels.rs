//! The kernels, and the experts over many positions.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::super::moe::MoeError;
use super::format::{DOWN_GEMV_FORMATS, GEMV_FORMATS, KqDispatch, KqFormat, KqShape, REC};
use super::gemv::SLOT_TILES;
use crate::backend::Cuda;

/// Fewest tokens a pass has before the routed experts take these kernels.
///
/// The tuned Q6_K path starts at eight. This one starts where the Gated
/// DeltaNet and attention projections start quantizing their activations
/// (`mma::MMA_SPLIT_TOKENS`), for the architecture it was written for:
/// `qwen4exp` feeds the experts a stream mixer's output rather than an
/// RMS-normalized residual, and through a 19-token pass of the shipped file
/// the int8 rounding of that input moved the logits to cosine 0.9978 of the
/// fp32 pass (0.9983 is llama.cpp's own distance from it). A pass narrower
/// than this — a decode step, a batch of them, a prompt's last rows — keeps
/// the fp32 kernels and the arithmetic every other narrow pass has.
pub(crate) const MIN_TOKENS: usize = 64;

/// Warps per block. Mirrors `KQ_WARPS`.
const WARPS: u32 = 8;

/// Weight rows one block contracts. Mirrors `KQ_ROWS`.
pub(crate) const ROWS: u32 = 64;

/// Contraction staged per trip. Mirrors `KQ_KC`.
const KC: usize = 128;

/// Bytes per staged weight or activation row. Mirrors `KQ_STRIDE`.
const STRIDE: usize = 144;

/// Shared memory of the gate/up kernel staging `m` slots: two weight tiles
/// and their records, the activation tile, its scales and sums, its rows.
pub(super) const fn ffn_shared_bytes(m: usize) -> u32 {
    let weights = 2 * (ROWS as usize) * (STRIDE + REC);
    let staged = weights + m * STRIDE + 2 * m * (KC / 32) * 4 + m * 4;
    // The epilogue reuses the allocation as an `[m][ROWS]` fp32 tile.
    let tile = m * (ROWS as usize) * 4;
    (if staged > tile { staged } else { tile }) as u32
}

/// Shared memory of the down kernel staging `m` slots: one weight tile and
/// its records, the activation tile, its scales and sums, rows and slots.
pub(super) const fn down_shared_bytes(m: usize) -> u32 {
    ((ROWS as usize) * (STRIDE + REC) + m * STRIDE + 2 * m * (KC / 32) * 4 + 2 * m * 4) as u32
}

/// Output rows a block covers in the fp16 tensor-core kernels (`fp16.cuh`).
/// Mirror `KQ_FP16_FFN_BN` and `KQ_FP16_DOWN_BN`.
const FP16_FFN_BN: u32 = 64;

const FP16_DOWN_BN: u32 = 128;

/// The parts of the source [`super::super::moe_low`]'s kernels are built from
/// too: the 22-bit integer dot products, and the fp16 tensor-core loads and
/// products.
pub(crate) const INT_PRIMS_SRC: &str = include_str!("int_prims.cuh");

pub(crate) const FP16_PRIMS_SRC: &str = include_str!("fp16_prims.cuh");

pub(crate) const MOE_KQ_SRC: &str = concat!(
    "\n",
    include_str!("stage.cuh"),
    include_str!("wide.cuh"),
    include_str!("fp16_prims.cuh"),
    include_str!("fp16.cuh"),
    include_str!("narrow.cuh"),
    include_str!("entries.cuh"),
    include_str!("int_prims.cuh"),
    include_str!("narrow_int.cuh"),
);

/// The compiled kernels.
pub(crate) struct MoeKqKernels {
    /// `[gate * 4 + up][slot tile]`.
    ffn: Vec<[CudaFunction; 2]>,
    pub(super) down: Vec<[CudaFunction; 2]>,
    /// Wide fp16 tensor-core kernels (`fp16.cuh`): activation cast, fused
    /// gate/up (`[format][m32, m64]` for matched gate/up + `ffn_fp16_dyn` for
    /// mixed pairs), and down (`[format][m32, m64]`).
    f32_to_f16: CudaFunction,
    ffn_fp16: Vec<[CudaFunction; 2]>,
    ffn_fp16_dyn: [CudaFunction; 2],
    down_fp16: Vec<[CudaFunction; 2]>,
    /// Whether wide K-quant passes use the fp16 tensor-core kernels.
    /// `LLMCUDA_KQ_INT8` keeps the int8 kernels for A/B comparison.
    fp16: bool,
    block_sums: CudaFunction,
    /// Which slot tile the geometry's `block_size` takes.
    tile: usize,
    /// The fp32 kernels of a narrow pass: `ffn_gemv` is `[gate * 3 + up]` over
    /// `[Q4_K, Q5_K, IQ4_XS]`, `down_gemv` is `[Q4_K, Q5_K, IQ4_XS, Q6_K]`.
    pub(super) ffn_gemv: Vec<CudaFunction>,
    pub(super) down_gemv: Vec<CudaFunction>,
    /// A narrow pass on integer dot products (`narrow_int.cuh`): the
    /// activation quantizer and the kernels, `ffn16` over `[gate * 3 + up]`
    /// and `down16` over `[Q4_K, Q5_K, IQ4_XS]`. Q6_K's down projection has
    /// none.
    pub(super) quant16: CudaFunction,
    /// The quantizer of the dispatch slots' rows.
    pub(super) quant16_slots: CudaFunction,
    /// The quantizer that also lays the dispatch table flat.
    pub(super) quant16_flat: CudaFunction,
    pub(super) ffn16: Vec<CudaFunction>,
    pub(super) down16: Vec<CudaFunction>,
    /// Whether a narrow pass takes them. `LLMCUDA_KQ_FP32` keeps it on the
    /// fp32 kernels, for the comparison.
    pub(super) integer: bool,
    /// Whether a narrow integer pass lays its dispatch table flat
    /// ([`Self::quantize_flat`]). `LLMCUDA_KQ_BUCKETED` keeps the sorted
    /// table, for the comparison.
    pub(super) flat: bool,
}

impl MoeKqKernels {
    /// Compile for dispatch blocks of `block_size` slots, which must not
    /// exceed the wide tile.
    pub(crate) fn new(ctx: &Arc<CudaContext>, block_size: usize) -> Result<Self, MoeError> {
        let ptx = Cuda::compile(ctx, MOE_KQ_SRC, "moe_kq").map_err(MoeError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let formats = [KqFormat::Q4K, KqFormat::Q5K, KqFormat::Q6K, KqFormat::Iq4Xs];
        let down_pair = |f: KqFormat| -> Result<[CudaFunction; 2], DriverError> {
            Ok([
                Cuda::kernel(&module, &format!("kq_down_{}_m32", f.name()))?,
                Cuda::kernel(&module, &format!("kq_down_{}_m64", f.name()))?,
            ])
        };
        let mut ffn = Vec::with_capacity(formats.len() * formats.len());
        for &fg in &formats {
            for &fu in &formats {
                ffn.push([
                    Cuda::kernel(&module, &format!("kq_ffn_{}_{}_m32", fg.name(), fu.name()))?,
                    Cuda::kernel(&module, &format!("kq_ffn_{}_{}_m64", fg.name(), fu.name()))?,
                ]);
            }
        }
        let mut ffn_gemv = Vec::with_capacity(GEMV_FORMATS.len() * GEMV_FORMATS.len());
        let mut ffn16 = Vec::with_capacity(GEMV_FORMATS.len() * GEMV_FORMATS.len());
        for &fg in &GEMV_FORMATS {
            for &fu in &GEMV_FORMATS {
                ffn_gemv.push(Cuda::kernel(
                    &module,
                    &format!("kq_ffn_gemv_{}_{}", fg.name(), fu.name()),
                )?);
                ffn16.push(Cuda::kernel(
                    &module,
                    &format!("kq16_ffn_{}_{}", fg.name(), fu.name()),
                )?);
            }
        }
        let mut ffn_fp16 = Vec::with_capacity(formats.len());
        for &f in &formats {
            ffn_fp16.push([
                Cuda::kernel(&module, &format!("kq_ffn_fp16_{}_m32", f.name()))?,
                Cuda::kernel(&module, &format!("kq_ffn_fp16_{}_m64", f.name()))?,
            ]);
        }
        let ffn_fp16_dyn = [
            Cuda::kernel(&module, "kq_ffn_fp16_dyn_m32")?,
            Cuda::kernel(&module, "kq_ffn_fp16_dyn_m64")?,
        ];
        let mut down_fp16 = Vec::with_capacity(formats.len());
        for &f in &formats {
            down_fp16.push([
                Cuda::kernel(&module, &format!("kq_down_fp16_{}_m32", f.name()))?,
                Cuda::kernel(&module, &format!("kq_down_fp16_{}_m64", f.name()))?,
            ]);
        }
        Ok(Self {
            ffn,
            down: formats
                .iter()
                .map(|&f| down_pair(f))
                .collect::<Result<_, _>>()?,
            f32_to_f16: Cuda::kernel(&module, "kq_f32_to_f16")?,
            ffn_fp16,
            ffn_fp16_dyn,
            down_fp16,
            fp16: std::env::var_os("LLMCUDA_KQ_INT8").is_none(),
            block_sums: Cuda::kernel(&module, "kq_block_sums")?,
            tile: usize::from(block_size > SLOT_TILES[0]),
            ffn_gemv,
            down_gemv: DOWN_GEMV_FORMATS
                .iter()
                .map(|f| Cuda::kernel(&module, &format!("kq_down_gemv_{}", f.name())))
                .collect::<Result<_, _>>()?,
            quant16: Cuda::kernel(&module, "kq_quant16")?,
            quant16_slots: Cuda::kernel(&module, "kq_quant16_slots")?,
            ffn16,
            down16: GEMV_FORMATS
                .iter()
                .map(|f| Cuda::kernel(&module, &format!("kq16_down_{}", f.name())))
                .collect::<Result<_, _>>()?,
            integer: std::env::var_os("LLMCUDA_KQ_FP32").is_none(),
            flat: std::env::var_os("LLMCUDA_KQ_BUCKETED").is_none(),
            quant16_flat: Cuda::kernel(&module, "kq_quant16_flat")?,
        })
    }

    /// Whether wide K-quant passes use the fp16 tensor-core kernels.
    pub(crate) fn uses_fp16(&self) -> bool {
        self.fp16
    }

    /// Convert `n` fp32 activations to fp16 (`n` a multiple of 4).
    pub(crate) fn f32_to_f16(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<f32>,
        dst: &mut CudaSlice<u16>,
        n: usize,
    ) -> Result<(), DriverError> {
        assert!(n.is_multiple_of(4) && src.len() >= n && dst.len() >= n);
        if n == 0 {
            return Ok(());
        }
        let n4 = (n / 4) as i64;
        let cfg = LaunchDims {
            grid_dim: ((n / 4).div_ceil(256).clamp(1, 2048) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.f32_to_f16);
        builder.arg(src).arg(dst).arg(&n4);
        // SAFETY: grid-stride walk over `n4` float4/uint2 elements, checked
        // against `src` and `dst` above.
        unsafe { builder.launch(cfg) }
    }

    /// Fused gate + up + SwiGLU on the fp16 tensor cores, writing fp16
    /// intermediates into `ih` (one row per dispatch slot).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ffn_fp16(
        &self,
        stream: &Arc<CudaStream>,
        gate_format: KqFormat,
        up_format: KqFormat,
        shape: KqShape,
        gate: &CudaSlice<u8>,
        up: &CudaSlice<u8>,
        xh: &CudaSlice<u16>,
        dispatch: &KqDispatch<'_>,
        ih: &mut CudaSlice<u16>,
    ) -> Result<(), DriverError> {
        let fg = gate_format.index() as i32;
        let fu = up_format.index() as i32;
        let cfg = LaunchDims {
            grid_dim: (
                (shape.intermediate as u32).div_ceil(FP16_FFN_BN),
                shape.expert_blocks,
                1,
            ),
            block_dim: (WARPS * 32, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = if gate_format == up_format {
            &self.ffn_fp16[gate_format.index()][self.tile]
        } else {
            &self.ffn_fp16_dyn[self.tile]
        };
        let mut builder = Cuda::launch(stream, func);
        builder
            .arg(gate)
            .arg(up)
            .arg(&fg)
            .arg(&fu)
            .arg(xh)
            .arg(dispatch.sorted_token_ids)
            .arg(dispatch.expert_ids)
            .arg(dispatch.valid_tokens)
            .arg(&shape.top_k)
            .arg(&shape.block_size)
            .arg(&shape.hidden)
            .arg(&shape.intermediate)
            .arg(ih);
        // SAFETY: same buffer and dispatch invariants as `Self::ffn`, with
        // `xh` holding `max_tokens * hidden` fp16 values and `ih` holding
        // `sorted_capacity * intermediate` fp16 values.
        unsafe { builder.launch(cfg) }
    }

    /// Down projection from fp16 `ih` on the fp16 tensor cores, weighted into
    /// `partial`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn down_fp16(
        &self,
        stream: &Arc<CudaStream>,
        format: KqFormat,
        shape: KqShape,
        down: &CudaSlice<u8>,
        ih: &CudaSlice<u16>,
        topk_weights: &CudaSlice<f32>,
        dispatch: &KqDispatch<'_>,
        partial: &mut CudaSlice<f32>,
    ) -> Result<(), DriverError> {
        let cfg = LaunchDims {
            grid_dim: (
                (shape.hidden as u32).div_ceil(FP16_DOWN_BN),
                shape.expert_blocks,
                1,
            ),
            block_dim: (WARPS * 32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.down_fp16[format.index()][self.tile]);
        builder
            .arg(down)
            .arg(ih)
            .arg(topk_weights)
            .arg(dispatch.sorted_token_ids)
            .arg(dispatch.expert_ids)
            .arg(dispatch.valid_tokens)
            .arg(&shape.top_k)
            .arg(&shape.block_size)
            .arg(&shape.hidden)
            .arg(&shape.intermediate)
            .arg(partial);
        // SAFETY: as `Self::down`, reading fp16 slot rows from `ih`.
        unsafe { builder.launch(cfg) }
    }

    /// `sums[b] = scales[b] * sum(q[32 b .. 32 b + 32])` over `blocks`
    /// blocks.
    pub(crate) fn block_sums(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<i8>,
        scales: &CudaSlice<f32>,
        sums: &mut CudaSlice<f32>,
        blocks: usize,
    ) -> Result<(), DriverError> {
        assert!(q.len() >= blocks * 32 && scales.len() >= blocks && sums.len() >= blocks);
        if blocks == 0 {
            return Ok(());
        }
        let n = blocks as i64;
        let cfg = LaunchDims {
            grid_dim: (blocks.div_ceil(256).clamp(1, 2048) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.block_sums);
        builder.arg(q).arg(scales).arg(sums).arg(&n);
        // SAFETY: a grid-stride walk bounded by `blocks`, which all three
        // buffers were checked to hold.
        unsafe { builder.launch(cfg) }
    }

    /// Gate and up, SwiGLU, and the result quantized for [`Self::down`]:
    /// `iq`, `iq_scales` and `iq_sums`, a row a dispatch slot.
    ///
    /// `gate` is `gate_format` and `up` is `up_format` (which may differ).
    /// `xq`, `xscale` and `xsum` are the block's input quantized a row a
    /// token, with [`Self::block_sums`] of it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ffn(
        &self,
        stream: &Arc<CudaStream>,
        gate_format: KqFormat,
        up_format: KqFormat,
        shape: KqShape,
        gate: &CudaSlice<u8>,
        up: &CudaSlice<u8>,
        xq: &CudaSlice<i8>,
        xscale: &CudaSlice<f32>,
        xsum: &CudaSlice<f32>,
        dispatch: &KqDispatch<'_>,
        iq: &mut CudaSlice<i8>,
        iq_scales: &mut CudaSlice<f32>,
        iq_sums: &mut CudaSlice<f32>,
    ) -> Result<(), DriverError> {
        let cfg = LaunchDims {
            grid_dim: (
                (shape.intermediate as u32).div_ceil(ROWS),
                shape.expert_blocks,
                1,
            ),
            block_dim: (WARPS * 32, 1, 1),
            shared_mem_bytes: ffn_shared_bytes(SLOT_TILES[self.tile]),
        };
        let mut builder = Cuda::launch(
            stream,
            &self.ffn[gate_format.index() * 4 + up_format.index()][self.tile],
        );
        builder
            .arg(gate)
            .arg(up)
            .arg(xq)
            .arg(xscale)
            .arg(xsum)
            .arg(dispatch.sorted_token_ids)
            .arg(dispatch.expert_ids)
            .arg(dispatch.valid_tokens)
            .arg(&shape.top_k)
            .arg(&shape.block_size)
            .arg(&shape.hidden)
            .arg(&shape.intermediate)
            .arg(iq)
            .arg(iq_scales)
            .arg(iq_sums);
        // SAFETY: the caller (`MoeKernels::grouped_forward_partial`) checked
        // both stacks against the geometry's element count in `format`, and
        // sized the activation and slot buffers from the same geometry the
        // shape was read from; the grid's second axis is the dispatch
        // tables' capacity and a block past the live region returns on its
        // inactive expert id.
        unsafe { builder.launch(cfg) }
    }

    /// The down projection of [`Self::ffn`]'s output — or of any `iq`,
    /// `iq_scales` and `iq_sums` laid out a row a dispatch slot — weighted
    /// into `partial`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn down(
        &self,
        stream: &Arc<CudaStream>,
        format: KqFormat,
        shape: KqShape,
        down: &CudaSlice<u8>,
        iq: &CudaSlice<i8>,
        iq_scales: &CudaSlice<f32>,
        iq_sums: &CudaSlice<f32>,
        topk_weights: &CudaSlice<f32>,
        dispatch: &KqDispatch<'_>,
        partial: &mut CudaSlice<f32>,
    ) -> Result<(), DriverError> {
        let cfg = LaunchDims {
            grid_dim: ((shape.hidden as u32).div_ceil(ROWS), shape.expert_blocks, 1),
            block_dim: (WARPS * 32, 1, 1),
            shared_mem_bytes: down_shared_bytes(SLOT_TILES[self.tile]),
        };
        let mut builder = Cuda::launch(stream, &self.down[format.index()][self.tile]);
        builder
            .arg(down)
            .arg(iq)
            .arg(iq_scales)
            .arg(iq_sums)
            .arg(topk_weights)
            .arg(dispatch.sorted_token_ids)
            .arg(dispatch.expert_ids)
            .arg(dispatch.valid_tokens)
            .arg(&shape.top_k)
            .arg(&shape.block_size)
            .arg(&shape.hidden)
            .arg(&shape.intermediate)
            .arg(partial);
        // SAFETY: as `ffn`; `partial` is a row a routed pair and is written
        // only at a live pair's index.
        unsafe { builder.launch(cfg) }
    }
}
