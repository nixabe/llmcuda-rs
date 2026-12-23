//! The kernels, and weights repacked for them.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::super::k2::K2Dispatch;
use super::super::moe::{ExpertQuant, MoeError};
use super::prepare::K2Prepared;
use super::project::K2DenseTarget;
use crate::backend::Cuda;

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

static NEXT_WORKSPACE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Compiled quantized tensor-core projections, with fixed shape bounds.
pub struct K2Gemm {
    pub(super) workspace: u64,
    pub(super) prepared: Option<K2Prepared>,
    pub(super) activation_bits: usize,
    pub(super) routed_gemv_rows: usize,
    pub(super) hidden_q4: CudaFunction,
    pub(super) hidden_dense_q4: CudaFunction,
    pub(super) functions: [CudaFunction; 2],
    pub(super) gemv: [CudaFunction; 2],
    pub(super) gemv_dense: [CudaFunction; 2],
    pub(super) gemv16: [CudaFunction; 2],
    pub(super) gemv16_dense: [CudaFunction; 2],
    pub(super) dense: [CudaFunction; 2],
    pub(super) quantize: CudaFunction,
    pub(super) quantize16: CudaFunction,
    pub(super) mmq16: [CudaFunction; 2],
    mmq16_dense: [CudaFunction; 2],
    pub(super) mq: CudaSlice<u32>,
    pub(super) mm: CudaSlice<f32>,
    pub(super) q: CudaSlice<i8>,
    pub(super) ql: CudaSlice<i8>,
    pub(super) nibbles: CudaSlice<u32>,
    pub(super) sl: CudaSlice<f32>,
    pub(super) scales: CudaSlice<f32>,
    pub(super) sums: CudaSlice<f32>,
    pub(super) tokens: usize,
    pub(super) input_rows: usize,
    pub(super) capacity: usize,
    pub(super) max_inner: usize,
    pub(super) max_rows: usize,
    pub(super) max_weight_elements: usize,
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
        let prologue = super::super::moe::MOE_SRC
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
        let route_tile = super::super::k2::K2_ROUTED_TILE;
        let prologue = super::super::moe::MOE_SRC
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
}

impl K2Gemm {
    /// Prefill widths at sixteen bits: 128-row by 64-token int8 tensor-core
    /// tiles, one per dispatch run for experts. A dense launch takes up to
    /// three matrices of the same input in one grid.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mmq16(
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

pub(super) fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

pub(super) fn check(which: &'static str, expected: usize, found: usize) -> Result<(), MoeError> {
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
