//! Fixed-buffer K2 integer projections for Turing. Decode uses DP4A; prefill
//! uses integer tensor cores. Per-group scales, affine correction, and the
//! reduction tree are shared across dense, routed, and flattened shapes.
//!
//! Q4 records retain 128 bytes of nibble codes, half d/dmin and eight scale and
//! eight min bytes ([`Q4_RECORD_BYTES`]). Q6 records keep 192 bytes of six-bit
//! codes as low-nibble and high-pair words per 32 values, half d and sixteen
//! signed subscales, padded to whole 128-byte lines per four rows
//! ([`Q6_RECORD_BYTES`]).
//! Dense and expert weights interleave each word across four rows. Repacking
//! and activation arenas are allocated at construction.
//!
//! Activation codes use 32-value scales. The production path retains 16 bits,
//! split into signed high/low bytes for DP4A or four nibble planes for IMMA.
//! Q4's affine offset uses the original activation sum. Every launch adds four
//! 32-value terms as `(t0+t2)+(t1+t3)` before advancing the 128-value window,
//! including Q6's paired 16-value subscales. Fixed dispatch runs preserve flat
//! route indices, so grouping never changes the reduction order.
use super::{
    k2::K2Dispatch,
    moe::{ExpertQuant, MoeError},
};
use crate::backend::Cuda;
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use std::sync::Arc;

/// Resident bytes per 256-value Q4_K record and row: codes, half d/dmin and
/// the unpacked scale and min bytes. Every field is whole words, so the
/// four-row interleave keeps each word group 16-byte aligned. The per-group
/// code sums are recomputed by the one reader that wants them, the 8-bit
/// activation experiment.
pub const Q4_RECORD_BYTES: usize = 148;
/// Resident bytes per 256-value Q6_K record and row: 210 bytes of codes, half
/// d and subscales, padded so a four-row record group is 896 bytes, a whole
/// number of 128-byte lines. The prefill tile stages 384-byte windows of it;
/// at 212 or 216 bytes those straddle a fourth line and Q6_K prefill measured
/// about 1% slower (docs/BENCHMARKS.md, WHY NOT).
pub const Q6_RECORD_BYTES: usize = 224;

/// The record strides every K2 kernel source is compiled against.
fn record_defines() -> String {
    format!("#define K2_Q4_REC {Q4_RECORD_BYTES}\n#define K2_Q6_REC {Q6_RECORD_BYTES}\n")
}

const REPACK_SRC: &str = concat!("\n", include_str!("repack.cuh"),);

const SRC: &str = concat!(
    include_str!("quantize.cuh"),
    include_str!("raw.cuh"),
    include_str!("raw_q4.cuh"),
    include_str!("quads.cuh"),
    include_str!("mmq16.cuh"),
);

/// A generation of quantized input in one fixed projection workspace.
/// Reuse explicitly while the input is unchanged; preparing again invalidates it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct K2Prepared {
    workspace: u64,
    generation: u64,
    inner: usize,
    len: usize,
    nibbles: bool,
}
/// One dense matrix of a [`K2Gemm::project_prepared_dense_group`].
pub struct K2DenseTarget<'a> {
    /// Quantized weights, `rows` by the prepared inner width.
    pub w: &'a CudaSlice<u8>,
    /// Token-major `[tokens, rows]` output.
    pub out: &'a mut CudaSlice<f32>,
    /// Output rows.
    pub rows: usize,
}
static NEXT_WORKSPACE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Compiled quantized tensor-core projections, with fixed shape bounds.
pub struct K2Gemm {
    workspace: u64,
    prepared: Option<K2Prepared>,
    activation_bits: usize,
    routed_gemv_rows: usize,
    hidden_q4: CudaFunction,
    hidden_dense_q4: CudaFunction,
    functions: [CudaFunction; 2],
    gemv: [CudaFunction; 2],
    gemv_dense: [CudaFunction; 2],
    gemv16: [CudaFunction; 2],
    gemv16_dense: [CudaFunction; 2],
    dense: [CudaFunction; 2],
    quantize: CudaFunction,
    quantize16: CudaFunction,
    mmq16: [CudaFunction; 2],
    mmq16_dense: [CudaFunction; 2],
    mq: CudaSlice<u32>,
    mm: CudaSlice<f32>,
    q: CudaSlice<i8>,
    ql: CudaSlice<i8>,
    nibbles: CudaSlice<u32>,
    sl: CudaSlice<f32>,
    scales: CudaSlice<f32>,
    sums: CudaSlice<f32>,
    tokens: usize,
    input_rows: usize,
    capacity: usize,
    max_inner: usize,
    max_rows: usize,
    max_weight_elements: usize,
}
impl K2Gemm {
    /// Resident bytes after packing, including four-row padding.
    pub fn weight_bytes(quant: ExpertQuant, inner: usize, rows: usize, experts: usize) -> usize {
        inner * rows.div_ceil(4) * 4 * experts / 256
            * if quant == ExpertQuant::Q4K {
                Q4_RECORD_BYTES
            } else {
                Q6_RECORD_BYTES
            }
    }
    /// Repack once at upload. Both formats retain their original scales;
    /// Q6 codes stay at six bits with their half delta and signed subscales.
    pub fn repack(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<u8>,
        quant: ExpertQuant,
        inner: usize,
        rows: usize,
        experts: usize,
    ) -> Result<CudaSlice<u8>, MoeError> {
        let elems = inner * rows * experts;
        if !inner.is_multiple_of(256)
            || inner == 0
            || rows == 0
            || experts == 0
            || !elems.is_multiple_of(256)
            || !matches!(quant, ExpertQuant::Q4K | ExpertQuant::Q6K)
        {
            return Err(MoeError::WrongElementCount {
                which: "K2 repack format/geometry",
                expected: 256,
                found: elems,
            });
        }
        check(
            "repack source",
            elems / quant.block_elements() * quant.block_bytes(),
            src.len(),
        )?;
        let prologue = super::moe::MOE_SRC
            .split("// The GEMM prologue, with the format")
            .next()
            .unwrap();
        let module = Cuda::load(
            ctx,
            &Cuda::compile(
                ctx,
                &format!("{}{prologue}\n{REPACK_SRC}", record_defines()),
                "k2_repack",
            )
            .map_err(MoeError::Compile)?,
        )?;
        let f = Cuda::kernel(
            &module,
            if quant == ExpertQuant::Q4K {
                "k2_repack_q4"
            } else {
                "k2_repack_q6"
            },
        )?;
        let mut out =
            Cuda::alloc_zeros::<u8>(stream, Self::weight_bytes(quant, inner, rows, experts))?;
        // Dense and expert records both interleave each word across four rows.
        let ir = 4i32;
        let (elems, inner, rows) = (elems as i64, inner as i32, rows as i32);
        // SAFETY: four source elements per thread, masked at elems; every
        // destination record is Q4/Q6_RECORD_BYTES and header writers are
        // disjoint.
        unsafe {
            Cuda::launch(stream, &f)
                .arg(src)
                .arg(&mut out)
                .arg(&elems)
                .arg(&inner)
                .arg(&rows)
                .arg(&ir)
                .launch(LaunchDims {
                    grid_dim: ((elems as u64).div_ceil(4 * 256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(out)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        tokens: usize,
        topk: usize,
        experts: usize,
        max_weight_elements: usize,
        max_inner: usize,
        max_rows: usize,
    ) -> Result<Self, MoeError> {
        Self::new_with_activation_bits(
            ctx,
            stream,
            tokens,
            topk,
            experts,
            max_weight_elements,
            max_inner,
            max_rows,
            16,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_activation_bits(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        tokens: usize,
        topk: usize,
        experts: usize,
        max_weight_elements: usize,
        max_inner: usize,
        max_rows: usize,
        activation_bits: usize,
    ) -> Result<Self, MoeError> {
        if tokens == 0
            || topk == 0
            || experts == 0
            || topk > experts
            || max_inner == 0
            || !max_inner.is_multiple_of(256)
            || max_rows == 0
        {
            return Err(MoeError::WrongElementCount {
                which: "K2 workspace geometry",
                expected: 256,
                found: max_inner,
            });
        }
        if ![8, 12, 16].contains(&activation_bits) {
            return Err(MoeError::WrongElementCount {
                which: "activation bits",
                expected: 16,
                found: activation_bits,
            });
        }
        let routed_gemv_rows = if tokens == 1 { 2 } else { 4 };
        let route_tile = super::k2::K2_ROUTED_TILE;
        let prologue = super::moe::MOE_SRC
            .split("// The GEMM prologue, with the format")
            .next()
            .unwrap();
        let dense_tokens = tokens.min(4);
        let input = tokens * topk * max_inner;
        let tensor = tokens >= 8 && activation_bits == 16;
        let ptx = Cuda::compile(ctx, &format!("{}#define K2_DENSE_TOKENS {dense_tokens}\n#define K2_ROUTED_GEMV_ROWS {routed_gemv_rows}\n#define K2_ACTIVATION_BITS {activation_bits}\n#define K2_ROUTED_TILE {route_tile}\n{prologue}\n{SRC}", record_defines()), "k2_gemm").map_err(MoeError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        Ok(Self {
            workspace: NEXT_WORKSPACE.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            prepared: None,
            activation_bits,
            routed_gemv_rows,
            hidden_q4: Cuda::kernel(&module, "k2_gemm_hidden_q4")?,
            hidden_dense_q4: Cuda::kernel(&module, "k2_gemm_hidden_dense_q4")?,
            functions: [
                Cuda::kernel(&module, "k2_gemm_q4")?,
                Cuda::kernel(&module, "k2_gemm_q6")?,
            ],
            dense: [
                Cuda::kernel(&module, "k2_gemm_dense_q4")?,
                Cuda::kernel(&module, "k2_gemm_dense_q6")?,
            ],
            gemv: [
                Cuda::kernel(&module, "k2_gemv_q4")?,
                Cuda::kernel(&module, "k2_gemv_q6")?,
            ],
            gemv_dense: [
                Cuda::kernel(&module, "k2_gemv_dense_q4")?,
                Cuda::kernel(&module, "k2_gemv_dense_q6")?,
            ],
            gemv16: [
                Cuda::kernel(&module, "k2_gemv16_q4")?,
                Cuda::kernel(&module, "k2_gemv16_q6")?,
            ],
            gemv16_dense: [
                Cuda::kernel(&module, "k2_gemv16_dense_q4")?,
                Cuda::kernel(&module, "k2_gemv16_dense_q6")?,
            ],
            quantize: Cuda::kernel(&module, "k2_quantize")?,
            quantize16: Cuda::kernel(&module, "k2_quantize16")?,
            mmq16: [
                mmq16_function(&module, "k2_mmq16_q4", ExpertQuant::Q4K)?,
                mmq16_function(&module, "k2_mmq16_q6", ExpertQuant::Q6K)?,
            ],
            mmq16_dense: [
                mmq16_function(&module, "k2_mmq16_dense_q4", ExpertQuant::Q4K)?,
                mmq16_function(&module, "k2_mmq16_dense_q6", ExpertQuant::Q6K)?,
            ],
            // Sixteen-bit prefill reads only fragment-ordered activations;
            // decode and the 8/12-bit experiments read the separate planes.
            mq: Cuda::alloc_zeros::<u32>(stream, if tensor { input / 2 } else { 4 })?,
            mm: Cuda::alloc_zeros::<f32>(stream, if tensor { input / 16 } else { 2 })?,
            q: Cuda::alloc_zeros::<i8>(stream, if tensor { 32 } else { input })?,
            ql: Cuda::alloc_zeros::<i8>(stream, if tensor { 32 } else { input })?,
            nibbles: Cuda::alloc_zeros::<u32>(
                stream,
                if tokens >= 8 && activation_bits == 12 {
                    input / 2
                } else {
                    16
                },
            )?,
            sl: Cuda::alloc_zeros::<f32>(stream, if tensor { 1 } else { input / 32 })?,
            scales: Cuda::alloc_zeros::<f32>(stream, if tensor { 1 } else { input / 32 })?,
            sums: Cuda::alloc_zeros::<f32>(stream, if tensor { 1 } else { input / 32 })?,
            tokens,
            input_rows: tokens * topk,
            capacity: (tokens * topk).div_ceil(route_tile) + experts,
            max_inner,
            max_rows,
            max_weight_elements,
        })
    }
    /// Fixed activation workspaces, for numerical diagnostics.
    pub fn activation_parts(
        &self,
    ) -> (
        &CudaSlice<i8>,
        &CudaSlice<i8>,
        &CudaSlice<f32>,
        &CudaSlice<f32>,
    ) {
        (&self.q, &self.ql, &self.scales, &self.sl)
    }
    /// Quantize once for projections that share an unchanged input. Set
    /// `q4_nibbles` if any consumer is Q4_K; Q6 ignores the packed planes.
    pub fn prepare(
        &mut self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        inner: usize,
        q4_nibbles: bool,
    ) -> Result<K2Prepared, MoeError> {
        self.prepare_input(stream, x, None, inner, q4_nibbles)
    }
    /// `prepare` of `silu(gate) * up`, bit for bit as after
    /// `LayerOpsKernels::swiglu`, without materializing the product.
    pub fn prepare_swiglu(
        &mut self,
        stream: &Arc<CudaStream>,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        inner: usize,
        q4_nibbles: bool,
    ) -> Result<K2Prepared, MoeError> {
        check("K2 SwiGLU up input", gate.len(), up.len())?;
        self.prepare_input(stream, gate, Some(up), inner, q4_nibbles)
    }
    fn prepare_input(
        &mut self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        up: Option<&CudaSlice<f32>>,
        inner: usize,
        q4_nibbles: bool,
    ) -> Result<K2Prepared, MoeError> {
        if inner == 0
            || !inner.is_multiple_of(256)
            || inner > self.max_inner
            || x.is_empty()
            || !x.len().is_multiple_of(inner)
            || x.len() / inner > self.input_rows
        {
            return Err(MoeError::WrongElementCount {
                which: "K2 prepared input",
                expected: self.max_inner,
                found: inner,
            });
        }
        let prepared = K2Prepared {
            workspace: self.workspace,
            generation: self.prepared.map_or(1, |p| p.generation.wrapping_add(1)),
            inner,
            len: x.len(),
            nibbles: q4_nibbles,
        };
        let count = (x.len() / 32) as i32;
        let inner_i32 = inner as i32;
        let mma_layout = i32::from(self.tokens >= 8 && self.activation_bits == 16);
        let pack_nibbles = i32::from(q4_nibbles && self.tokens >= 8 && self.activation_bits == 12);
        let gated = i32::from(up.is_some());
        if self.activation_bits == 16 {
            // SAFETY: all arenas cover the checked token and inner dimensions;
            // `up`, when present, was checked to match `x`.
            unsafe {
                Cuda::launch(stream, &self.quantize16)
                    .arg(x)
                    .arg(up.unwrap_or(x))
                    .arg(&gated)
                    .arg(&count)
                    .arg(&mma_layout)
                    .arg(&mut self.q)
                    .arg(&mut self.ql)
                    .arg(&mut self.scales)
                    .arg(&mut self.sl)
                    .arg(&mut self.sums)
                    .arg(&mut self.mq)
                    .arg(&mut self.mm)
                    .launch(LaunchDims {
                        grid_dim: ((count as u32).div_ceil(16), 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            self.prepared = Some(prepared);
            return Ok(prepared);
        }
        // SAFETY: all arenas cover the checked token and inner dimensions;
        // `up`, when present, was checked to match `x`.
        unsafe {
            Cuda::launch(stream, &self.quantize)
                .arg(x)
                .arg(&mut self.q)
                .arg(&mut self.ql)
                .arg(&mut self.scales)
                .arg(&mut self.sl)
                .arg(&mut self.sums)
                .arg(&inner_i32)
                .arg(&count)
                .arg(&mut self.nibbles)
                .arg(&pack_nibbles)
                .arg(&mut self.mq)
                .arg(&mut self.mm)
                .arg(&mma_layout)
                .arg(up.unwrap_or(x))
                .arg(&gated)
                .launch(LaunchDims {
                    grid_dim: ((count as u32).div_ceil(4), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.prepared = Some(prepared);
        Ok(prepared)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        quant: ExpertQuant,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        inner: usize,
        rows: usize,
        experts: usize,
        d: Option<&K2Dispatch>,
        flat_input: bool,
    ) -> Result<(), MoeError> {
        let prepared = self.prepare(stream, x, inner, quant == ExpertQuant::Q4K)?;
        self.project_prepared(
            stream, w, quant, prepared, out, inner, rows, experts, d, flat_input,
        )
    }
    /// The checks every contraction of a prepared generation makes; returns
    /// `(topk, batches, mode)`.
    #[allow(clippy::too_many_arguments)]
    fn validate(
        &self,
        w: &CudaSlice<u8>,
        quant: ExpertQuant,
        prepared: K2Prepared,
        out_len: usize,
        inner: usize,
        rows: usize,
        experts: usize,
        d: Option<&K2Dispatch>,
        flat_input: bool,
    ) -> Result<(usize, usize, i32), MoeError> {
        if self.prepared != Some(prepared)
            || prepared.workspace != self.workspace
            || prepared.inner != inner
            || (quant == ExpertQuant::Q4K && self.tokens >= 8 && !prepared.nibbles)
        {
            return Err(MoeError::WrongElementCount {
                which: "K2 prepared generation",
                expected: inner,
                found: prepared.inner,
            });
        }
        let (topk, batches, mode) = if let Some(d) = d {
            check("tokens", self.tokens, d.tokens)?;
            check("experts", experts, d.experts)?;
            check("tile", super::k2::K2_ROUTED_TILE, d.tile)?;
            (d.topk, d.owners.len(), if flat_input { 2i32 } else { 1 })
        } else {
            check("dense experts", 1, experts)?;
            (1, self.tokens.div_ceil(super::k2::K2_ROUTED_TILE), 0i32)
        };
        if inner == 0
            || rows == 0
            || !inner.is_multiple_of(256)
            || inner > self.max_inner
            || rows > self.max_rows
            || batches > self.capacity
            || inner * rows * experts > self.max_weight_elements
            || !matches!(quant, ExpertQuant::Q4K | ExpertQuant::Q6K)
        {
            return Err(MoeError::WrongElementCount {
                which: "K2 tensor geometry",
                expected: self.max_weight_elements,
                found: inner * rows * experts,
            });
        }
        check(
            "weights",
            Self::weight_bytes(quant, inner, rows, experts),
            w.len(),
        )?;
        check(
            "input",
            self.tokens * inner * if flat_input { topk } else { 1 },
            prepared.len,
        )?;
        check("output", self.tokens * topk * rows, out_len)?;
        Ok((topk, batches, mode))
    }
    /// Contract a previously prepared generation without requantizing.
    #[allow(clippy::too_many_arguments)]
    pub fn project_prepared(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        quant: ExpertQuant,
        prepared: K2Prepared,
        out: &mut CudaSlice<f32>,
        inner: usize,
        rows: usize,
        experts: usize,
        d: Option<&K2Dispatch>,
        flat_input: bool,
    ) -> Result<(), MoeError> {
        let (topk, batches, mode) = self.validate(
            w,
            quant,
            prepared,
            out.len(),
            inner,
            rows,
            experts,
            d,
            flat_input,
        )?;
        let (inner, rows, pairs, topk) = (
            inner as i32,
            rows as i32,
            (self.tokens * topk) as i32,
            topk as i32,
        );
        if self.tokens < 8 && self.activation_bits == 16 {
            return self.gemv16(stream, w, quant, out, inner, rows, pairs, topk, mode, d);
        }
        if self.activation_bits == 16 {
            return self.mmq16(
                stream,
                quant,
                &mut [K2DenseTarget {
                    w,
                    out,
                    rows: rows as usize,
                }],
                inner,
                pairs,
                topk,
                mode,
                d,
                batches,
            );
        }
        // SAFETY: fixed workspace and geometry checks cover all indices;
        // rows and dispatch padding are masked, and dense ignores route pointers.
        unsafe {
            let small = self.tokens < 8;
            let wide = d.is_none() && self.tokens >= 8;
            let f = if small && d.is_none() {
                &self.gemv_dense[usize::from(quant == ExpertQuant::Q6K)]
            } else if small {
                &self.gemv[usize::from(quant == ExpertQuant::Q6K)]
            } else if quant == ExpertQuant::Q4K && self.activation_bits >= 12 && inner == 2560 {
                if wide {
                    &self.hidden_dense_q4
                } else {
                    &self.hidden_q4
                }
            } else if wide {
                &self.dense[usize::from(quant == ExpertQuant::Q6K)]
            } else {
                &self.functions[usize::from(quant == ExpertQuant::Q6K)]
            };
            let mut b = Cuda::launch(stream, f);
            b.arg(w)
                .arg(&self.q)
                .arg(&self.ql)
                .arg(&self.scales)
                .arg(&self.sl)
                .arg(&self.sums);
            if small {
                if let Some(d) = d {
                    b.arg(&d.direct);
                } else {
                    b.arg(w);
                }
            } else if let Some(d) = d {
                b.arg(&d.sorted).arg(&d.owners);
            } else {
                b.arg(w).arg(w);
            }
            b.arg(out)
                .arg(&inner)
                .arg(&rows)
                .arg(&pairs)
                .arg(&topk)
                .arg(&mode)
                .arg(&self.nibbles)
                .launch(LaunchDims {
                    grid_dim: (
                        (rows as u32).div_ceil(if small {
                            if d.is_none() {
                                16
                            } else {
                                (4 * self.routed_gemv_rows) as u32
                            }
                        } else if quant == ExpertQuant::Q4K && self.activation_bits >= 12 {
                            128
                        } else {
                            64
                        }) * if !small
                            && d.is_some()
                            && quant == ExpertQuant::Q4K
                            && self.activation_bits >= 12
                        {
                            2
                        } else {
                            1
                        },
                        if small {
                            if d.is_none() {
                                (pairs as u32).div_ceil(4)
                            } else {
                                pairs as u32
                            }
                        } else if wide {
                            (self.tokens as u32).div_ceil(64)
                        } else {
                            batches as u32
                        },
                        1,
                    ),
                    block_dim: (
                        if small {
                            128
                        } else if wide {
                            256
                        } else {
                            super::k2::K2_ROUTED_TILE as u32 * 4
                        },
                        1,
                        1,
                    ),
                    shared_mem_bytes: 0,
                })?;
        }

        Ok(())
    }
    /// Decode widths at sixteen bits: one warp per run of row quads. Each
    /// warp's quad count makes its group items a whole number of passes.
    #[allow(clippy::too_many_arguments)]
    fn gemv16(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        quant: ExpertQuant,
        out: &mut CudaSlice<f32>,
        inner: i32,
        rows: i32,
        pairs: i32,
        topk: i32,
        mode: i32,
        d: Option<&K2Dispatch>,
    ) -> Result<(), MoeError> {
        const WARPS: u32 = 4;
        let groups = inner as u32 / 32;
        let rq = 32 / gcd(groups, 32);
        let quads = (rows as u32).div_ceil(4);
        let nt = if d.is_some() {
            1
        } else {
            self.tokens.min(4) as u32
        };
        let index = usize::from(quant == ExpertQuant::Q6K);
        let f = if d.is_some() {
            &self.gemv16[index]
        } else {
            &self.gemv16_dense[index]
        };
        let rq_arg = rq as i32;
        // SAFETY: geometry was checked by the caller; quads past `rows` and
        // pairs past the live width are masked, and dense ignores route ids.
        unsafe {
            let mut b = Cuda::launch(stream, f);
            b.arg(w)
                .arg(&self.q)
                .arg(&self.ql)
                .arg(&self.scales)
                .arg(&self.sums);
            if let Some(d) = d {
                b.arg(&d.direct);
            } else {
                b.arg(w);
            }
            b.arg(out)
                .arg(&inner)
                .arg(&rows)
                .arg(&pairs)
                .arg(&topk)
                .arg(&mode)
                .arg(&rq_arg)
                .launch(LaunchDims {
                    grid_dim: (quads.div_ceil(rq * WARPS), (pairs as u32).div_ceil(nt), 1),
                    block_dim: (32 * WARPS, 1, 1),
                    shared_mem_bytes: WARPS * rq * groups * nt * 4,
                })?;
        }
        Ok(())
    }
    /// [`Self::project_prepared`] of up to three dense matrices that share one
    /// prepared input and quantization. At sixteen-bit prefill widths they
    /// run as one grid, so no matrix ends on a partial wave of its own;
    /// otherwise, and for more matrices, they run in turn. Outputs are
    /// identical either way.
    pub fn project_prepared_dense_group(
        &mut self,
        stream: &Arc<CudaStream>,
        quant: ExpertQuant,
        prepared: K2Prepared,
        targets: &mut [K2DenseTarget<'_>],
        inner: usize,
    ) -> Result<(), MoeError> {
        if self.tokens < 8 || self.activation_bits != 16 || targets.len() > 3 {
            for t in targets.iter_mut() {
                self.project_prepared(
                    stream, t.w, quant, prepared, t.out, inner, t.rows, 1, None, false,
                )?;
            }
            return Ok(());
        }
        let mut batches = 0;
        for t in targets.iter() {
            (_, batches, _) = self.validate(
                t.w,
                quant,
                prepared,
                t.out.len(),
                inner,
                t.rows,
                1,
                None,
                false,
            )?;
        }
        if targets.is_empty() {
            return Ok(());
        }
        let pairs = self.tokens as i32;
        self.mmq16(
            stream,
            quant,
            targets,
            inner as i32,
            pairs,
            1,
            0,
            None,
            batches,
        )
    }
}
impl K2Gemm {
    /// Prefill widths at sixteen bits: 128-row by 64-token int8 tensor-core
    /// tiles, one per dispatch run for experts. A dense launch takes up to
    /// three matrices of the same input in one grid.
    #[allow(clippy::too_many_arguments)]
    fn mmq16(
        &self,
        stream: &Arc<CudaStream>,
        quant: ExpertQuant,
        targets: &mut [K2DenseTarget<'_>],
        inner: i32,
        pairs: i32,
        topk: i32,
        mode: i32,
        d: Option<&K2Dispatch>,
        batches: usize,
    ) -> Result<(), MoeError> {
        let index = usize::from(quant == ExpertQuant::Q6K);
        let f = if d.is_some() {
            &self.mmq16[index]
        } else {
            &self.mmq16_dense[index]
        };
        // Row-block starts of the second and third matrix; never reached
        // when absent.
        let n = targets.len();
        let (mut rows, mut starts, mut blocks) = ([0i32; 3], [i32::MAX; 2], 0u32);
        for (i, t) in targets.iter().take(3).enumerate() {
            if i > 0 {
                starts[i - 1] = blocks as i32;
            }
            rows[i] = t.rows as i32;
            blocks += (t.rows as u32).div_ceil(128);
        }
        let ([t0, rest @ ..], true) = (targets, d.is_none() || n == 1) else {
            return Err(MoeError::WrongElementCount {
                which: "K2 grouped matrices",
                expected: 1,
                found: n,
            });
        };
        // SAFETY: geometry was checked by the caller; rows past `rows`, padded
        // dispatch slots and dense tails are masked inside the kernel. Absent
        // matrices pass the first weights, whose blocks never select them.
        unsafe {
            let mut b = Cuda::launch(stream, f);
            b.arg(t0.w).arg(&self.mq).arg(&self.mm);
            if let Some(d) = d {
                b.arg(&d.sorted).arg(&d.owners);
            } else {
                b.arg(t0.w).arg(t0.w);
            }
            b.arg(&mut *t0.out)
                .arg(&inner)
                .arg(&rows[0])
                .arg(&pairs)
                .arg(&topk)
                .arg(&mode);
            match rest {
                [] => {
                    b.arg(t0.w).arg(t0.w).arg(&rows[0]).arg(&starts[0]);
                    b.arg(t0.w).arg(t0.w).arg(&rows[0]).arg(&starts[1]);
                }
                [t1] => {
                    b.arg(t1.w).arg(&mut *t1.out).arg(&rows[1]).arg(&starts[0]);
                    b.arg(t0.w).arg(t0.w).arg(&rows[0]).arg(&starts[1]);
                }
                [t1, t2] => {
                    b.arg(t1.w).arg(&mut *t1.out).arg(&rows[1]).arg(&starts[0]);
                    b.arg(t2.w).arg(&mut *t2.out).arg(&rows[2]).arg(&starts[1]);
                }
                _ => {
                    return Err(MoeError::WrongElementCount {
                        which: "K2 grouped matrices",
                        expected: 3,
                        found: n,
                    });
                }
            }
            b.launch(LaunchDims {
                grid_dim: (blocks, batches as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: mmq16_shared_bytes(quant),
            })?;
        }
        Ok(())
    }
}
/// `sizeof(K2MmqSmem<Q,128>)`, which the CUDA source asserts.
fn mmq16_shared_bytes(quant: ExpertQuant) -> u32 {
    if quant == ExpertQuant::Q6K {
        58752
    } else {
        31312
    }
}
/// A sixteen-bit tile entry with its shared memory above the 48 KiB default.
fn mmq16_function(
    module: &Arc<cudarc::driver::CudaModule>,
    name: &str,
    quant: ExpertQuant,
) -> Result<CudaFunction, MoeError> {
    let f = Cuda::kernel(module, name)?;
    Cuda::reserve_dynamic_shared_memory(&f, mmq16_shared_bytes(quant))?;
    Ok(f)
}
fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}
fn check(which: &'static str, expected: usize, found: usize) -> Result<(), MoeError> {
    if expected != found {
        Err(MoeError::WrongElementCount {
            which,
            expected,
            found,
        })
    } else {
        Ok(())
    }
}
