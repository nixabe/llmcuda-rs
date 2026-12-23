//! The convolution, the cut into queries, keys and values, and the delta rule.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;

use super::block::{GdnBlock, Mixer, check_len, elementwise_cfg};
use super::error::GdnBlockError;
use super::state::GdnState;

impl GdnBlock {
    /// `out = silu(x)` over `n` elements. `out` may alias `x`.
    pub fn silu(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), GdnBlockError> {
        check_len("silu x", n, x.len())?;
        check_len("silu out", n, out.len())?;
        if n == 0 {
            return Ok(());
        }
        let n_i64 = n as i64;
        let mut builder = Cuda::launch(stream, &self.silu);
        builder.arg(x).arg(&mut *out).arg(&n_i64);
        // SAFETY: the grid-stride loop is bounded by `n`, the checked length of
        // both buffers.
        unsafe { builder.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    /// One decode token per sequence: the convolution step over each
    /// sequence's own cache, the SiLU and the q/k/v split, in one launch.
    ///
    /// Bit-identical to `LayerOpsKernels::conv1d_step_batch_raw` followed by
    /// [`Self::silu_split_qkv`]; see `gdn_conv_silu_split_step_batch`.
    /// `conv_states` holds one live `[conv_dim][conv_kernel - 1]` cache
    /// pointer per sequence, at most `STEP_MAX_BATCH` of them.
    ///
    /// # Safety
    ///
    /// Every pointer in `conv_states` must be a live, distinct device
    /// allocation of `conv_dim * (conv_kernel - 1)` floats that nothing else
    /// touches for the duration of the launch.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv_silu_split_step_batch_raw(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        conv_weight: &CudaSlice<f32>,
        conv_states: &[u64],
        conv_raw: &mut CudaSlice<f32>,
        silu: &mut CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let n = conv_states.len();
        if n == 0 || n > llmcuda_cuda::kernels::gdn::STEP_MAX_BATCH {
            return Err(GdnBlockError::ShapeMismatch {
                what: "conv step batch sequences",
                expected: llmcuda_cuda::kernels::gdn::STEP_MAX_BATCH,
                got: n,
            });
        }
        if g.conv_kernel == 0 || g.conv_kernel > 8 {
            return Err(GdnBlockError::ShapeMismatch {
                what: "conv kernel taps",
                expected: 8,
                got: g.conv_kernel,
            });
        }
        let conv_dim = g.conv_dim();
        check_len("conv step x", n * conv_dim, x.len())?;
        check_len(
            "conv step weight",
            conv_dim * g.conv_kernel,
            conv_weight.len(),
        )?;
        check_len("conv step conv_raw", n * conv_dim, conv_raw.len())?;
        check_len("conv step silu", n * conv_dim, silu.len())?;
        check_len("conv step q", n * g.key_dim(), q.len())?;
        check_len("conv step k", n * g.key_dim(), k.len())?;
        check_len("conv step v", n * g.value_dim(), v.len())?;

        let mut slots = [conv_states[0]; llmcuda_cuda::kernels::gdn::STEP_MAX_BATCH];
        slots[..n].copy_from_slice(conv_states);
        let cfg = LaunchDims {
            grid_dim: (g.value_heads as u32, n as u32, 1),
            block_dim: (g.head_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (head_dim, qk_heads, value_heads, conv_kernel) = (
            g.head_dim as i32,
            g.qk_heads as i32,
            g.value_heads as i32,
            g.conv_kernel as i32,
        );
        let mut builder = Cuda::launch(stream, &self.conv_silu_split_step_batch);
        builder.arg(x).arg(conv_weight);
        for slot in &slots {
            builder.arg(slot);
        }
        builder
            .arg(&mut *conv_raw)
            .arg(&mut *silu)
            .arg(&mut *q)
            .arg(&mut *k)
            .arg(&mut *v)
            .arg(&head_dim)
            .arg(&qk_heads)
            .arg(&value_heads)
            .arg(&conv_kernel);
        // SAFETY: `grid.y = n` bounds the pointer slots to the live ones the
        // caller vouches for; every other buffer was length-checked above
        // against exactly the extent the kernel indexes, which is
        // `gdn_silu_split_qkv`'s over `n` tokens.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// SiLU and the q/k/v split, in one launch.
    ///
    /// `silu` is `conv_output_silu-N` and is still produced; see the kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn silu_split_qkv(
        &self,
        stream: &Arc<CudaStream>,
        conv: &CudaSlice<f32>,
        silu: &mut CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let narrow = tokens * g.key_dim();
        let wide = tokens * g.value_dim();
        check_len("split conv", tokens * g.conv_dim(), conv.len())?;
        check_len("split silu", tokens * g.conv_dim(), silu.len())?;
        check_len("split q", narrow, q.len())?;
        check_len("split k", narrow, k.len())?;
        check_len("split v", wide, v.len())?;
        if tokens == 0 {
            return Ok(());
        }

        let cfg = LaunchDims {
            grid_dim: (g.value_heads as u32, tokens as u32, 1),
            block_dim: (g.head_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (head_dim, qk_heads, value_heads) =
            (g.head_dim as i32, g.qk_heads as i32, g.value_heads as i32);
        let mut builder = Cuda::launch(stream, &self.silu_split);
        builder
            .arg(conv)
            .arg(&mut *silu)
            .arg(&mut *q)
            .arg(&mut *k)
            .arg(&mut *v)
            .arg(&head_dim)
            .arg(&qk_heads)
            .arg(&value_heads);
        // SAFETY: as `split_qkv` below, with the addition that `silu` is
        // written at the same `conv`-shaped indices it is read from, and both
        // were checked to hold `tokens * conv_dim`.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Slice the convolved stream into q, k and v.
    ///
    /// `q` and `k` come out `[tokens][qk_heads][head_dim]` and `v`
    /// `[tokens][value_heads][head_dim]` — the shapes llama.cpp captures, and
    /// the shapes both mixer kernels want: they index the query/key head as
    /// `h % qk_heads` themselves.
    ///
    /// Superseded on the forward path by [`Self::silu_split_qkv`]. Kept
    /// because `tests/gdn_block.rs` runs it on the golden capture's own
    /// `conv_output_silu-N`, which checks the split without the nonlinearity
    /// in front of it.
    pub fn split_qkv(
        &self,
        stream: &Arc<CudaStream>,
        conv: &CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let narrow = tokens * g.key_dim();
        let wide = tokens * g.value_dim();
        check_len("split conv", tokens * g.conv_dim(), conv.len())?;
        check_len("split q", narrow, q.len())?;
        check_len("split k", narrow, k.len())?;
        check_len("split v", wide, v.len())?;
        if tokens == 0 {
            return Ok(());
        }

        let cfg = LaunchDims {
            grid_dim: (g.value_heads as u32, tokens as u32, 1),
            block_dim: (g.head_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (head_dim, qk_heads, value_heads) =
            (g.head_dim as i32, g.qk_heads as i32, g.value_heads as i32);
        let mut builder = Cuda::launch(stream, &self.split);
        builder
            .arg(conv)
            .arg(&mut *q)
            .arg(&mut *k)
            .arg(&mut *v)
            .arg(&head_dim)
            .arg(&qk_heads)
            .arg(&value_heads);
        // SAFETY: the grid is (value_heads, tokens) and the block head_dim
        // threads, so every write to `v` is at
        // `(t * value_heads + h) * head_dim + d` inside `wide`, and the writes
        // to `q` and `k` are guarded by `h < qk_heads`, which puts them inside
        // `narrow`. Every read is inside `t * conv_dim + conv_dim`.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Advance the recurrent state over `tokens` tokens and write their output.
    ///
    /// `q` and `k` are `[tokens][qk_heads][head_dim]`, `v` is
    /// `[tokens][value_heads][head_dim]`, and `log_decay` and `beta` are
    /// `[tokens][value_heads]`. The kernels pair value head `h` with query/key
    /// head `h % qk_heads`.
    ///
    /// One token takes the recurrent kernel and more than one takes the chunked
    /// kernel. The two must agree: prefill fills the state a later decode
    /// resumes from.
    #[allow(clippy::too_many_arguments)]
    pub fn mix(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut GdnState,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        log_decay: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<Mixer, GdnBlockError> {
        let g = self.geometry;
        let narrow = tokens * g.key_dim();
        let wide = tokens * g.value_dim();
        check_len("mix q", narrow, q.len())?;
        check_len("mix k", narrow, k.len())?;
        check_len("mix v", wide, v.len())?;
        check_len("mix log_decay", tokens * g.value_heads, log_decay.len())?;
        check_len("mix beta", tokens * g.value_heads, beta.len())?;
        check_len("mix out", wide, out.len())?;
        check_len("mix state", g.recurrent_state_len(), state.recurrent.len())?;

        if tokens == 1 {
            self.recurrent.step(
                stream,
                &mut self.recurrent_scratch,
                &mut state.recurrent,
                q,
                k,
                v,
                log_decay,
                beta,
                out,
            )?;
            Ok(Mixer::Recurrent)
        } else {
            self.chunked.scan(
                stream,
                &mut self.chunked_scratch,
                &mut state.recurrent,
                q,
                k,
                v,
                log_decay,
                beta,
                out,
                tokens,
            )?;
            Ok(Mixer::Chunked)
        }
    }
}
