//! The Gated DeltaNet's glue around the recurrence: the causal
//! convolution, the gates, and the normalized output gate.

use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::{GqError, GqKernels, grid};
use crate::dev::{Cuda, CudaStream};

impl GqKernels {
    /// The Gated DeltaNet's causal convolution and SiLU over a pass of `t`
    /// positions of `qkvz` (`[t][stride]`, the `q`, `k` and `v` channels
    /// first), split into `q`, `k` (`[t][key_dim]`) and `v`
    /// (`[t][value_dim]`). `weight` is `[channels][kernel]`; `state`,
    /// `[channels][kernel - 1]`, is the sequence's carried inputs and is
    /// advanced.
    ///
    /// # Safety
    /// Every buffer covers the extent named.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_conv(
        &self,
        stream: &Arc<CudaStream>,
        qkvz: DeviceAddress,
        stride: usize,
        (key_dim, value_dim): (usize, usize),
        weight: DeviceAddress,
        state: DeviceAddress,
        (q, k, v): (DeviceAddress, DeviceAddress, DeviceAddress),
        t: usize,
        kernel: usize,
    ) -> Result<(), GqError> {
        if !(1..=8).contains(&kernel) {
            return Err(GqError::Shape(format!(
                "gdn_conv: a kernel of {kernel} taps"
            )));
        }
        if t == 0 {
            return Ok(());
        }
        let channels = 2 * key_dim + value_dim;
        let (st, kd, vd, t32, k32) = (
            stride as i64,
            key_dim as i32,
            value_dim as i32,
            t as i32,
            kernel as i32,
        );
        let mut l = Cuda::launch(stream, &self.gdn_conv);
        l.arg(&qkvz)
            .arg(&st)
            .arg(&kd)
            .arg(&vd)
            .arg(&weight)
            .arg(&state)
            .arg(&q)
            .arg(&k)
            .arg(&v)
            .arg(&t32)
            .arg(&k32);
        // SAFETY: eleven arguments in the kernel's order.
        unsafe { l.launch(grid(channels.div_ceil(64), 1, 1, 64, 0)) }?;
        Ok(())
    }

    /// `beta` and `log_decay`, `[t][value_heads]` each, from `ba`
    /// (`[t][2 * value_heads]`, beta logits then alpha), `dt` and `a`.
    ///
    /// # Safety
    /// Every buffer covers the extent named.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_gates(
        &self,
        stream: &Arc<CudaStream>,
        ba: DeviceAddress,
        dt: DeviceAddress,
        a: DeviceAddress,
        beta: DeviceAddress,
        log_decay: DeviceAddress,
        t: usize,
        value_heads: usize,
    ) -> Result<(), GqError> {
        if t == 0 {
            return Ok(());
        }
        let (t32, vh) = (t as i32, value_heads as i32);
        let mut l = Cuda::launch(stream, &self.gdn_gates);
        l.arg(&ba)
            .arg(&dt)
            .arg(&a)
            .arg(&beta)
            .arg(&log_decay)
            .arg(&t32)
            .arg(&vh);
        // SAFETY: seven arguments in the kernel's order.
        unsafe { l.launch(grid((t * value_heads).div_ceil(256), 1, 1, 256, 0)) }?;
        Ok(())
    }

    /// `gated = rms(out) * norm * sigmoid(z)` per (position, value head),
    /// `z` at column `z_offset` of `qkvz`'s rows of `stride`.
    ///
    /// # Safety
    /// `out` and `gated` cover `t * value_heads * head_dim`, `qkvz` `t` rows.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_norm_gate(
        &self,
        stream: &Arc<CudaStream>,
        out: DeviceAddress,
        qkvz: DeviceAddress,
        stride: usize,
        z_offset: usize,
        norm: DeviceAddress,
        gated: DeviceAddress,
        t: usize,
        (value_heads, head_dim): (usize, usize),
        eps: f32,
    ) -> Result<(), GqError> {
        if head_dim > 1024 || !head_dim.is_multiple_of(32) {
            return Err(GqError::Shape(format!(
                "gdn_norm_gate: head_dim {head_dim}"
            )));
        }
        if t == 0 {
            return Ok(());
        }
        let (st, zo, vh, d) = (
            stride as i64,
            z_offset as i32,
            value_heads as i32,
            head_dim as i32,
        );
        let mut l = Cuda::launch(stream, &self.gdn_norm_gate);
        l.arg(&out)
            .arg(&qkvz)
            .arg(&st)
            .arg(&zo)
            .arg(&norm)
            .arg(&gated)
            .arg(&vh)
            .arg(&d)
            .arg(&eps);
        // SAFETY: nine arguments in the kernel's order.
        unsafe { l.launch(grid(t, value_heads, 1, head_dim, 0)) }?;
        Ok(())
    }
}
