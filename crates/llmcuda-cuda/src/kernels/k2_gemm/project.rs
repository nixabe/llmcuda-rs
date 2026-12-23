//! The products.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::super::k2::K2Dispatch;
use super::super::moe::{ExpertQuant, MoeError};
use super::kernels::{K2Gemm, check, gcd};
use super::prepare::K2Prepared;
use crate::backend::Cuda;

/// One dense matrix of a [`K2Gemm::project_prepared_dense_group`].
pub struct K2DenseTarget<'a> {
    /// Quantized weights, `rows` by the prepared inner width.
    pub w: &'a CudaSlice<u8>,
    /// Token-major `[tokens, rows]` output.
    pub out: &'a mut CudaSlice<f32>,
    /// Output rows.
    pub rows: usize,
}

impl K2Gemm {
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
            check("tile", super::super::k2::K2_ROUTED_TILE, d.tile)?;
            (d.topk, d.owners.len(), if flat_input { 2i32 } else { 1 })
        } else {
            check("dense experts", 1, experts)?;
            (
                1,
                self.tokens.div_ceil(super::super::k2::K2_ROUTED_TILE),
                0i32,
            )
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
                            super::super::k2::K2_ROUTED_TILE as u32 * 4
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
    pub(super) fn gemv16(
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
