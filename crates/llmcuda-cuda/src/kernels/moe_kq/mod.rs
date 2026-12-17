//! The routed experts on the integer tensor cores, for the formats a
//! community quantization stores them in: Q4_K, Q5_K, IQ4_XS, and Q6_K where
//! it sits beside one of those.
//!
//! [`super::moe`]'s tensor-core kernels read Q6_K gate and up stacks and a
//! Q8_0 down stack, which is what the two files the engine was tuned on
//! ship. A `Q4_K_M` file stores none of its routed stacks that way, so every
//! width of it ran the fp32 `*_community` kernels. These are the same
//! contraction — a dispatch block's slots against one expert's rows, int8
//! activations, `mma.m8n8k16` — over weights decoded to int8 **as they are
//! staged** rather than in the inner loop, which is what lets one loop body
//! serve four formats.
//!
//! # One representation for four formats
//!
//! Every format here is `weight = d * mult * q - dmin * m` over a 32-element
//! sub-block (16 for Q6_K), with `q` a small integer:
//!
//! | Format | `q` | `mult` | `m` |
//! | --- | --- | --- | --- |
//! | Q4_K | 4 bits, 0..15 | 6-bit scale | 6-bit minimum |
//! | Q5_K | 5 bits, 0..31 | 6-bit scale | 6-bit minimum |
//! | IQ4_XS | `kvalues_iq4nl[4 bits]`, -127..113 | `ls - 32` | none |
//! | Q6_K | 6 bits less 32 | int8 scale per 16 | none |
//!
//! A warp stages the eight weight rows it contracts: lane `l` decodes the
//! 32 elements of row `l & 7`, sub-block `l >> 3`, to int8, and writes the
//! row's record — `d`, `dmin`, eight `mult` and four `m` — beside them. The
//! products of a sub-block accumulate in int32, are multiplied by `mult`
//! there, and convert to float once per 32 elements.
//!
//! # The minimum
//!
//! `- dmin * m` is a constant over a sub-block, so its contribution to a dot
//! product is `- dmin * m * sum(x)` over that sub-block. The activations are
//! int8 with one scale per 32, so `sum(x)` is that scale times an integer
//! sum: one float per token and sub-block, computed once a layer
//! (`MoeKqKernels::block_sums`, or by the gate/up kernel as it quantizes
//! its own output) and staged beside the activation scales. The inner loop
//! pays one multiply-add per accumulator and sub-block for it.
//!
//! # The narrow pass
//!
//! A pass narrower than `MIN_TOKENS` has kernels of its own here too, for
//! Q4_K, Q5_K and IQ4_XS — Q6_K gate and up have [`super::moe`]'s. They are
//! integer dot products, four weights an instruction, against activations
//! quantized to 22 bits a block of 32 (`narrow_int.cuh`, which has why 22):
//! a layer's gate, up and down take 0.120 ms at three sequences and 0.057
//! at one on the shipped `qwen4exp` file. Their fp32 predecessors
//! (`kq_ffn_gemv_*`, `kq_down_gemv_*`) took 0.186 and 0.076; they remain as
//! the Q6_K down projection's kernel, as what `LLMCUDA_KQ_FP32` selects for
//! a comparison, and for buffers allocated without the integer scratch.
//!
//! # What it costs in accuracy
//!
//! The narrow integer kernels round an activation at 2^-21 of its block's
//! largest and sum exactly; against the scalar reference their error is the
//! fp32 kernels' own (`moe_quant_formats_differential`, at the same
//! bounds). The wide ones cost exactly what
//! [`super::moe`]'s tensor-core path costs: the activations are
//! rounded to int8 per 32-element block. The weights are exact — the int8
//! staged is the format's own integer — so the differential test holds these
//! kernels to the fp32 reference at the bound the activation rounding sets,
//! which is the bound the Q6_K path is held to.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::moe::{ExpertQuant, MoeError};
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
/// Bytes per staged row record. Mirrors `KQ_REC`.
const REC: usize = 20;

/// Shared memory of the gate/up kernel staging `m` slots: two weight tiles
/// and their records, the activation tile, its scales and sums, its rows.
const fn ffn_shared_bytes(m: usize) -> u32 {
    let weights = 2 * (ROWS as usize) * (STRIDE + REC);
    let staged = weights + m * STRIDE + 2 * m * (KC / 32) * 4 + m * 4;
    // The epilogue reuses the allocation as an `[m][ROWS]` fp32 tile.
    let tile = m * (ROWS as usize) * 4;
    (if staged > tile { staged } else { tile }) as u32
}

/// Shared memory of the down kernel staging `m` slots: one weight tile and
/// its records, the activation tile, its scales and sums, rows and slots.
const fn down_shared_bytes(m: usize) -> u32 {
    ((ROWS as usize) * (STRIDE + REC) + m * STRIDE + 2 * m * (KC / 32) * 4 + 2 * m * 4) as u32
}

/// Output rows a block covers in the fp16 tensor-core kernels (`fp16.cuh`).
/// Mirror `KQ_FP16_FFN_BN` and `KQ_FP16_DOWN_BN`.
const FP16_FFN_BN: u32 = 64;
const FP16_DOWN_BN: u32 = 128;

pub(crate) const MOE_KQ_SRC: &str = concat!(
    "\n",
    include_str!("stage.cuh"),
    include_str!("wide.cuh"),
    include_str!("fp16.cuh"),
    include_str!("narrow.cuh"),
    include_str!("entries.cuh"),
    include_str!("narrow_int.cuh"),
);

/// A format these kernels read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KqFormat {
    /// Q4_K.
    Q4K,
    /// Q5_K.
    Q5K,
    /// Q6_K, in the device's padded layout.
    Q6K,
    /// IQ4_XS.
    Iq4Xs,
}

impl KqFormat {
    /// The format of a routed stack, when these kernels read it.
    pub fn of(quant: ExpertQuant) -> Option<Self> {
        match quant {
            ExpertQuant::Q4K => Some(Self::Q4K),
            ExpertQuant::Q5K => Some(Self::Q5K),
            ExpertQuant::Q6K => Some(Self::Q6K),
            ExpertQuant::Iq4Xs => Some(Self::Iq4Xs),
            ExpertQuant::Q8_0 | ExpertQuant::Q4_0 => None,
        }
    }

    /// Whether the format has a per-sub-block minimum, and so whether its
    /// contraction reads the activations' block sums.
    pub fn has_minimum(self) -> bool {
        matches!(self, Self::Q4K | Self::Q5K)
    }

    fn index(self) -> usize {
        self as usize
    }

    /// Whether the narrow fp32 gate and up kernel reads this format.
    pub fn has_gemv(self) -> bool {
        GEMV_FORMATS.contains(&self)
    }

    /// Whether the narrow fp32 down kernel reads this format: the gate and
    /// up kernel's, and Q6_K.
    pub fn has_down_gemv(self) -> bool {
        DOWN_GEMV_FORMATS.contains(&self)
    }

    fn gemv_index(self) -> usize {
        DOWN_GEMV_FORMATS
            .iter()
            .position(|&f| f == self)
            .expect("a format the narrow kernels read")
    }

    fn name(self) -> &'static str {
        match self {
            Self::Q4K => "q4k",
            Self::Q5K => "q5k",
            Self::Q6K => "q6k",
            Self::Iq4Xs => "iq4xs",
        }
    }
}

/// The formats the narrow gate and up kernel reads. Q6_K is not among them:
/// no shipped file pairs it with a narrow pass that [`super::moe`]'s tuned
/// kernels do not take.
const GEMV_FORMATS: [KqFormat; 3] = [KqFormat::Q4K, KqFormat::Q5K, KqFormat::Iq4Xs];

/// The formats the narrow down kernel reads, the gate and up kernel's
/// first. Q6_K is here for a step of two sequences or more whose gate and
/// up are a community format: the tuned Q6_K down kernel of one token does
/// not take that, and the general one measured 119 us a layer at three
/// sequences.
const DOWN_GEMV_FORMATS: [KqFormat; 4] =
    [KqFormat::Q4K, KqFormat::Q5K, KqFormat::Iq4Xs, KqFormat::Q6K];

/// Output rows a block of the narrow kernels owns, one a warp. Mirrors
/// `KQ_GEMV_ROWS`.
const GEMV_ROWS: u32 = 8;
/// Rows a warp of each kernel walks. Mirror `KQ_FFN_RPW`, `KQ_DOWN_RPW`.
const FFN_RPW: u32 = 1;
const DOWN_RPW: u32 = 4;

/// Floats of the narrow kernels' value table, ahead of the activations
/// they stage. Mirrors `KQ_LUT`.
const GEMV_LUT: usize = 96;

/// Shared bytes of a narrow kernel contracting `k` activations.
const fn gemv_shared_bytes(k: usize) -> u32 {
    ((GEMV_LUT + k) * 4) as u32
}

/// The dispatch-slot ceilings the kernels are compiled at, narrow then wide.
pub(crate) const SLOT_TILES: [usize; 2] = [32, 64];

/// One launch's shape: the routed geometry the kernels index by.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KqShape {
    pub top_k: i32,
    pub block_size: i32,
    pub hidden: i32,
    pub intermediate: i32,
    /// Dispatch blocks the tables hold: the grid's second axis.
    pub expert_blocks: u32,
}

/// The dispatch tables a launch reads.
pub(crate) struct KqDispatch<'a> {
    pub sorted_token_ids: &'a CudaSlice<i32>,
    pub expert_ids: &'a CudaSlice<i32>,
    pub valid_tokens: &'a CudaSlice<i32>,
}

/// The compiled kernels.
pub(crate) struct MoeKqKernels {
    /// `[gate * 4 + up][slot tile]`.
    ffn: Vec<[CudaFunction; 2]>,
    down: Vec<[CudaFunction; 2]>,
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
    ffn_gemv: Vec<CudaFunction>,
    down_gemv: Vec<CudaFunction>,
    /// A narrow pass on integer dot products (`narrow_int.cuh`): the
    /// activation quantizer and the kernels, `ffn16` over `[gate * 3 + up]`
    /// and `down16` over `[Q4_K, Q5_K, IQ4_XS]`. Q6_K's down projection has
    /// none.
    quant16: CudaFunction,
    /// The quantizer that also lays the dispatch table flat.
    quant16_flat: CudaFunction,
    ffn16: Vec<CudaFunction>,
    down16: Vec<CudaFunction>,
    /// Whether a narrow pass takes them. `LLMCUDA_KQ_FP32` keeps it on the
    /// fp32 kernels, for the comparison.
    integer: bool,
    /// Whether a narrow integer pass lays its dispatch table flat
    /// ([`Self::quantize_flat`]). `LLMCUDA_KQ_BUCKETED` keeps the sorted
    /// table, for the comparison.
    flat: bool,
}

/// Warps of a block of the integer narrow kernels, and the output rows a
/// warp walks. Mirror `KQ16_WARPS`, `KQ16_FFN_RPW` and `KQ16_DOWN_RPW`.
const WARPS16: u32 = 4;
const FFN_RPW16: u32 = 2;
const DOWN_RPW16: u32 = 4;

/// Rows of activations as 22-bit integers for the integer narrow kernels:
/// a signed high byte and two unsigned ones under it an element, and a
/// scale and a sum a block of 32. Written by `kq_quant16`.
pub(crate) struct KqActivations {
    hi: CudaSlice<i8>,
    mid: CudaSlice<u8>,
    lo: CudaSlice<u8>,
    d: CudaSlice<f32>,
    fsum: CudaSlice<f32>,
    rows: usize,
    k: usize,
}

impl KqActivations {
    /// Room for `rows` rows of `k` elements, `k` a multiple of 256.
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        rows: usize,
        k: usize,
    ) -> Result<Self, DriverError> {
        Ok(Self {
            hi: Cuda::alloc_zeros::<i8>(stream, rows * k)?,
            mid: Cuda::alloc_zeros::<u8>(stream, rows * k)?,
            lo: Cuda::alloc_zeros::<u8>(stream, rows * k)?,
            d: Cuda::alloc_zeros::<f32>(stream, rows * k / 32)?,
            fsum: Cuda::alloc_zeros::<f32>(stream, rows * k / 32)?,
            rows,
            k,
        })
    }

    /// Elements a row.
    pub(crate) fn width(&self) -> usize {
        self.k
    }

    /// Device bytes held.
    pub(crate) fn bytes(&self) -> usize {
        self.hi.len()
            + self.mid.len()
            + self.lo.len()
            + (self.d.len() + self.fsum.len()) * size_of::<f32>()
    }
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

impl MoeKqKernels {
    /// Quantize every row `act` holds of `x` to 22 bits. `by_slot`
    /// rows are dispatch slots, and a padding slot's is skipped.
    fn quantize16(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        act: &mut KqActivations,
        dispatch: &KqDispatch<'_>,
        top_k: i32,
        by_slot: bool,
    ) -> Result<(), DriverError> {
        let rows = act.rows.min(x.len() / act.k);
        let (k, by) = (act.k as i32, i32::from(by_slot));
        let cfg = LaunchDims {
            grid_dim: (rows as u32, (act.k / 256) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.quant16);
        builder
            .arg(x)
            .arg(&mut act.hi)
            .arg(&mut act.mid)
            .arg(&mut act.lo)
            .arg(&mut act.d)
            .arg(&mut act.fsum)
            .arg(dispatch.sorted_token_ids)
            .arg(dispatch.valid_tokens)
            .arg(&top_k)
            .arg(&k)
            .arg(&by);
        // SAFETY: a block a superblock of a row, `rows` of them inside both
        // `x` and `act`; a slot row reads its own entry of the dispatch
        // table, which holds one a slot.
        unsafe { builder.launch(cfg) }
    }

    /// Whether a narrow pass in `format` contracts in integers, and so can
    /// take its dispatch table from [`Self::quantize_flat`].
    pub(crate) fn lays_flat(&self, format: KqFormat) -> bool {
        self.integer && self.flat && format.has_gemv()
    }

    /// What [`Self::ffn_gemv`]'s integer form needs of a step, in one
    /// launch: `hidden_states` quantized into `act`, and the dispatch table
    /// laid in pair order from `topk_ids` — block `p` holding pair `p`
    /// alone — in place of the sorted one two launches build. The table
    /// must hold a block a pair.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quantize_flat(
        &self,
        stream: &Arc<CudaStream>,
        shape: KqShape,
        hidden_states: &CudaSlice<f32>,
        act: &mut KqActivations,
        topk_ids: &CudaSlice<i32>,
        valid_tokens: &CudaSlice<i32>,
        sorted_token_ids: &mut CudaSlice<i32>,
        expert_ids: &mut CudaSlice<i32>,
    ) -> Result<(), DriverError> {
        let rows = act.rows.min(hidden_states.len() / act.k);
        let k = act.k as i32;
        let blocks = shape.expert_blocks as i32;
        debug_assert!(rows * shape.top_k as usize <= shape.expert_blocks as usize);
        let cfg = LaunchDims {
            grid_dim: (rows as u32, (act.k / 256) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.quant16_flat);
        builder
            .arg(hidden_states)
            .arg(&mut act.hi)
            .arg(&mut act.mid)
            .arg(&mut act.lo)
            .arg(&mut act.d)
            .arg(&mut act.fsum)
            .arg(topk_ids)
            .arg(valid_tokens)
            .arg(&shape.top_k)
            .arg(&k)
            .arg(&shape.block_size)
            .arg(&blocks)
            .arg(sorted_token_ids)
            .arg(expert_ids);
        // SAFETY: as `quantize16` over the token rows; the first block
        // writes `expert_blocks` expert ids and `block_size` slots of each,
        // the two tables' lengths, and reads a pair's id only below
        // `valid_tokens * top_k`, inside `topk_ids`.
        unsafe { builder.launch(cfg) }
    }

    /// Gate, up and SwiGLU of a narrow pass: `inter`, a row a
    /// dispatch slot, as the `*_community` kernel writes it. On integer dot
    /// products where `act` is given, in fp32 otherwise. `quantized` says
    /// [`Self::quantize_flat`] has already filled `act` for this step.
    ///
    /// `gate_format` and `up_format` must each be one [`KqFormat::has_gemv`]
    /// names.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ffn_gemv(
        &self,
        stream: &Arc<CudaStream>,
        gate_format: KqFormat,
        up_format: KqFormat,
        shape: KqShape,
        gate: &CudaSlice<u8>,
        up: &CudaSlice<u8>,
        hidden_states: &CudaSlice<f32>,
        dispatch: &KqDispatch<'_>,
        inter: &mut CudaSlice<f32>,
        act: Option<&mut KqActivations>,
        quantized: bool,
    ) -> Result<(), DriverError> {
        let pair_idx = gate_format.gemv_index() * GEMV_FORMATS.len() + up_format.gemv_index();
        if let Some(act) = act.filter(|a| self.integer && a.k == shape.hidden as usize) {
            if !quantized {
                self.quantize16(stream, hidden_states, act, dispatch, shape.top_k, false)?;
            }
            let cfg = LaunchDims {
                grid_dim: (
                    (shape.intermediate as u32).div_ceil(WARPS16 * FFN_RPW16),
                    shape.expert_blocks,
                    1,
                ),
                block_dim: (WARPS16 * 32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.ffn16[pair_idx]);
            builder
                .arg(gate)
                .arg(up)
                .arg(&act.hi)
                .arg(&act.mid)
                .arg(&act.lo)
                .arg(&act.d)
                .arg(&act.fsum)
                .arg(dispatch.sorted_token_ids)
                .arg(dispatch.expert_ids)
                .arg(dispatch.valid_tokens)
                .arg(&shape.top_k)
                .arg(&shape.block_size)
                .arg(&shape.hidden)
                .arg(&shape.intermediate)
                .arg(inter);
            // SAFETY: the fp32 launch below with the activations read from
            // `act`, a row a token as quantized just above: a warp past
            // `intermediate` returns, a block past the live dispatch region
            // returns on its inactive expert id, and a live slot's token is
            // a row `act` holds.
            return unsafe { builder.launch(cfg) };
        }
        let cfg = LaunchDims {
            grid_dim: (
                (shape.intermediate as u32).div_ceil(GEMV_ROWS * FFN_RPW),
                shape.expert_blocks,
                1,
            ),
            block_dim: (GEMV_ROWS * 32, 1, 1),
            shared_mem_bytes: if gate_format == up_format {
                gemv_shared_bytes(shape.hidden as usize)
            } else {
                (2 * GEMV_LUT * 4) as u32
            },
        };
        let mut builder = Cuda::launch(stream, &self.ffn_gemv[pair_idx]);
        builder
            .arg(gate)
            .arg(up)
            .arg(hidden_states)
            .arg(dispatch.sorted_token_ids)
            .arg(dispatch.expert_ids)
            .arg(dispatch.valid_tokens)
            .arg(&shape.top_k)
            .arg(&shape.block_size)
            .arg(&shape.hidden)
            .arg(&shape.intermediate)
            .arg(inter);
        // SAFETY: the `*_community` launch this replaces, with the same
        // tables and the same buffers: one warp an output row over a grid
        // returning past `intermediate`, a block past the live dispatch
        // region returning on its inactive expert id, and every slot's row
        // of `inter` inside the `sorted_capacity` rows the caller holds.
        unsafe { builder.launch(cfg) }
    }

    /// The down projection of a narrow pass, each slot weighted into its row
    /// of `partial`: on integer dot products where `act` is given and the
    /// format has them, in fp32 otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn down_gemv(
        &self,
        stream: &Arc<CudaStream>,
        format: KqFormat,
        shape: KqShape,
        down: &CudaSlice<u8>,
        inter: &CudaSlice<f32>,
        topk_weights: &CudaSlice<f32>,
        dispatch: &KqDispatch<'_>,
        partial: &mut CudaSlice<f32>,
        act: Option<&mut KqActivations>,
    ) -> Result<(), DriverError> {
        if let Some(act) =
            act.filter(|a| self.integer && format.has_gemv() && a.k == shape.intermediate as usize)
        {
            self.quantize16(stream, inter, act, dispatch, shape.top_k, true)?;
            let cfg = LaunchDims {
                grid_dim: (
                    (shape.hidden as u32).div_ceil(WARPS16 * DOWN_RPW16),
                    shape.expert_blocks,
                    1,
                ),
                block_dim: (WARPS16 * 32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.down16[format.gemv_index()]);
            builder
                .arg(down)
                .arg(&act.hi)
                .arg(&act.mid)
                .arg(&act.lo)
                .arg(&act.d)
                .arg(&act.fsum)
                .arg(topk_weights)
                .arg(dispatch.sorted_token_ids)
                .arg(dispatch.expert_ids)
                .arg(dispatch.valid_tokens)
                .arg(&shape.top_k)
                .arg(&shape.block_size)
                .arg(&shape.hidden)
                .arg(&shape.intermediate)
                .arg(partial);
            // SAFETY: as the integer `ffn_gemv`, the activations a row a
            // dispatch slot.
            return unsafe { builder.launch(cfg) };
        }
        let cfg = LaunchDims {
            grid_dim: (
                (shape.hidden as u32).div_ceil(GEMV_ROWS * DOWN_RPW),
                shape.expert_blocks,
                1,
            ),
            block_dim: (GEMV_ROWS * 32, 1, 1),
            shared_mem_bytes: gemv_shared_bytes(0),
        };
        let mut builder = Cuda::launch(stream, &self.down_gemv[format.gemv_index()]);
        builder
            .arg(down)
            .arg(inter)
            .arg(topk_weights)
            .arg(dispatch.sorted_token_ids)
            .arg(dispatch.expert_ids)
            .arg(dispatch.valid_tokens)
            .arg(&shape.top_k)
            .arg(&shape.block_size)
            .arg(&shape.hidden)
            .arg(&shape.intermediate)
            .arg(partial);
        // SAFETY: as `ffn_gemv`; `partial` is written only at a live pair.
        unsafe { builder.launch(cfg) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_blocks_of_either_kernel_fit_an_sm() {
        // Turing has 64 KiB of shared memory an SM, and both kernels ask
        // for two blocks there.
        for m in SLOT_TILES {
            assert!(ffn_shared_bytes(m) * 2 <= 65_536, "gate/up at {m} slots");
            assert!(down_shared_bytes(m) * 2 <= 65_536, "down at {m} slots");
        }
    }
}
