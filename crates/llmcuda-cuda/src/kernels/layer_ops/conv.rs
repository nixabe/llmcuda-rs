//! The causal convolution and its carried state.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::error::{LayerOpsError, check_len};
use super::kernels::LayerOpsKernels;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// Widest convolution the launchers will service.
///
/// The fused Gated DeltaNet decode kernels stage `conv_kernel - 1` window
/// values in a register array of this size (`GDN_MAX_CONV_KERNEL`), and a
/// cache these launchers advance has to be one those kernels can read. The
/// Rust convolution kernels here need no bound of their own.
///
/// Qwen3.6 needs 4 (`qwen35moe.ssm.conv_kernel`). 8 is headroom, not a
/// surveyed requirement: llama.cpp reads `ssm_d_conv` from the file rather
/// than hardcoding it per architecture. Anything wider is rejected at the
/// launch path.
pub const MAX_CONV_KERNEL: usize = 8;

impl LayerOpsKernels {
    /// One decode-step causal convolution over `n` sequences in one launch.
    ///
    /// `x` and `out` are `[n][channels]` batch scratch; `states` are the
    /// per-sequence conv cache base addresses (`[channels][conv_kernel-1]`
    /// f32 each), updated in place exactly as [`Self::conv1d`] at one token
    /// updates its single cache.
    ///
    /// # Safety
    ///
    /// Each entry of `states` must be the base address of a live
    /// `[channels][conv_kernel - 1]` f32 allocation, exclusively held by the
    /// caller for this call, all distinct.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv1d_step_batch_raw(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        states: &[u64],
        out: &mut CudaSlice<f32>,
        channels: usize,
        conv_kernel: usize,
    ) -> Result<(), LayerOpsError> {
        const MAX_BATCH: usize = 8;
        let n = states.len();
        assert!(
            (1..=MAX_BATCH).contains(&n),
            "conv step batch of {n} outside 1..={MAX_BATCH}"
        );
        if conv_kernel == 0 || conv_kernel > MAX_CONV_KERNEL {
            return Err(LayerOpsError::UnsupportedConvKernel { conv_kernel });
        }
        if channels == 0 {
            return Err(LayerOpsError::UnsupportedWidth { width: channels });
        }
        check_len("conv1d batch x", n * channels, x.len())?;
        check_len("conv1d batch weight", channels * conv_kernel, weight.len())?;
        check_len("conv1d batch out", n * channels, out.len())?;

        const BLOCK: usize = 256;
        let channels_i32 = channels as i32;
        let conv_kernel_i32 = conv_kernel as i32;
        let mut slots = [states[0]; MAX_BATCH];
        slots[..n].copy_from_slice(states);
        let cfg = LaunchDims {
            grid_dim: (channels.div_ceil(BLOCK) as u32, n as u32, 1),
            block_dim: (BLOCK as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.conv1d_step_batch);
        builder.arg(x).arg(weight);
        for slot in &slots {
            builder.arg(slot);
        }
        builder
            .arg(&mut *out)
            .arg(&channels_i32)
            .arg(&conv_kernel_i32);
        // SAFETY: threads past `channels` return before touching memory;
        // `grid.y = n` bounds the pointer slots to the caller-asserted live
        // ones, each indexed within `[ch * carry, ch * carry + carry)`; `x`
        // and `out` were length-checked to `n * channels` above.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// The GDN short causal depthwise convolution, advancing `state`.
    ///
    /// `x` and `out` are `[seq_len][channels]` with channels contiguous;
    /// `weight` is `[channels][conv_kernel]`, the `ssm_conv1d.weight` layout
    /// verbatim; `state` is `[channels][conv_kernel - 1]` oldest-first and is
    /// updated in place to the last `conv_kernel - 1` inputs.
    ///
    /// Two launches, not one: the state update must observe the *old* state,
    /// which the convolution also reads, so they cannot be fused without
    /// either a second state buffer or a grid-wide barrier.
    ///
    /// This is the pure convolution, matching `ggml_ssm_conv`'s boundary.
    /// llama.cpp applies SiLU to the result as a separate op before slicing
    /// q/k/v apart (`src/models/qwen35moe.cpp`, `conv_output_silu`); that is
    /// the caller's job here too.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        seq_len: usize,
        channels: usize,
        conv_kernel: usize,
    ) -> Result<(), LayerOpsError> {
        if conv_kernel == 0 || conv_kernel > MAX_CONV_KERNEL {
            return Err(LayerOpsError::UnsupportedConvKernel { conv_kernel });
        }
        if channels == 0 {
            return Err(LayerOpsError::UnsupportedWidth { width: channels });
        }
        check_len("conv1d x", seq_len * channels, x.len())?;
        check_len("conv1d weight", channels * conv_kernel, weight.len())?;
        check_len("conv1d state", channels * (conv_kernel - 1), state.len())?;
        check_len("conv1d out", seq_len * channels, out.len())?;
        if seq_len == 0 {
            return Ok(());
        }

        const BLOCK: usize = 256;
        let channels_i32 = channels as i32;
        let conv_kernel_i32 = conv_kernel as i32;

        // One token needs no batch-wide view of the window, so the output and
        // the cache advance are one launch. See `conv1d_step`.
        if seq_len == 1 {
            let cfg = LaunchDims {
                grid_dim: (channels.div_ceil(BLOCK) as u32, 1, 1),
                block_dim: (BLOCK as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.conv1d_step);
            builder
                .arg(x)
                .arg(weight)
                .arg(&mut *state)
                .arg(&mut *out)
                .arg(&channels_i32)
                .arg(&conv_kernel_i32);
            // SAFETY: threads past `channels` return before touching memory;
            // `state` is indexed in `[ch * carry, ch * carry + carry)` and
            // `weight` in `[ch * conv_kernel, ...)`, both length-checked
            // above.
            unsafe { builder.launch(cfg) }?;
            return Ok(());
        }

        let cfg = LaunchDims {
            grid_dim: (channels.div_ceil(BLOCK) as u32, seq_len as u32, 1),
            block_dim: (BLOCK as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.conv1d);
        builder
            .arg(x)
            .arg(weight)
            .arg(&*state)
            .arg(&mut *out)
            .arg(&channels_i32)
            .arg(&conv_kernel_i32);
        // SAFETY: threads past `channels` return before touching memory. The
        // window position `t - (conv_kernel - 1) + i` is either in
        // `[0, seq_len)` and indexes `x`, or in `[-(conv_kernel-1), 0)` and
        // indexes `state` at `ch * carry + (u + carry)` which is in
        // `[0, carry)`. Both buffers were length-checked above.
        unsafe { builder.launch(cfg) }?;
        self.launch_conv1d_state(stream, x, state, seq_len, channels, conv_kernel)
    }

    /// Advance a conv cache past `seq_len` tokens of `x` without convolving.
    ///
    /// The second half of [`Self::conv1d`], for a caller whose convolution
    /// ran elsewhere (the GDN prefill prelude reads the old cache and leaves
    /// it old). Same kernel, same lengths, so the cache lands on the same
    /// floats either way.
    pub fn conv1d_advance_state(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        seq_len: usize,
        channels: usize,
        conv_kernel: usize,
    ) -> Result<(), LayerOpsError> {
        if conv_kernel == 0 || conv_kernel > MAX_CONV_KERNEL {
            return Err(LayerOpsError::UnsupportedConvKernel { conv_kernel });
        }
        if channels == 0 {
            return Err(LayerOpsError::UnsupportedWidth { width: channels });
        }
        check_len("conv1d x", seq_len * channels, x.len())?;
        check_len("conv1d state", channels * (conv_kernel - 1), state.len())?;
        if seq_len == 0 {
            return Ok(());
        }
        self.launch_conv1d_state(stream, x, state, seq_len, channels, conv_kernel)
    }

    fn launch_conv1d_state(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        seq_len: usize,
        channels: usize,
        conv_kernel: usize,
    ) -> Result<(), LayerOpsError> {
        const BLOCK: usize = 256;
        let channels_i32 = channels as i32;
        let conv_kernel_i32 = conv_kernel as i32;
        let seq_len_i32 = seq_len as i32;
        let state_cfg = LaunchDims {
            grid_dim: (channels.div_ceil(BLOCK).min(1024) as u32, 1, 1),
            block_dim: (BLOCK as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.conv1d_state);
        builder
            .arg(x)
            .arg(&mut *state)
            .arg(&seq_len_i32)
            .arg(&channels_i32)
            .arg(&conv_kernel_i32);
        // SAFETY: same index bounds as above; `seq_len >= 1` and the lengths
        // were checked at the top of both callers, which are the only paths
        // that launch it.
        unsafe { builder.launch(state_cfg) }?;
        Ok(())
    }
}
