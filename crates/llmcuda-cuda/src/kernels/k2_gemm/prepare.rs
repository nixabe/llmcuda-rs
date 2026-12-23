//! Activations quantized for a product, once for all the weights that read them.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::super::moe::MoeError;
use super::kernels::{K2Gemm, check};
use crate::backend::Cuda;

/// A generation of quantized input in one fixed projection workspace.
/// Reuse explicitly while the input is unchanged; preparing again invalidates it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct K2Prepared {
    pub(super) workspace: u64,
    generation: u64,
    pub(super) inner: usize,
    pub(super) len: usize,
    pub(super) nibbles: bool,
}

impl K2Gemm {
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
}
