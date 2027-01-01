//! The mixer's input and output projections, and the gates between them.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;

use super::block::{GdnBlock, check_len, elementwise_cfg};
use super::error::GdnBlockError;
use super::scratch::Scratch;
use super::tiles::{GATE_TT, PROJ_WARPS};
use super::weights::{GateFormat, GateProjection, GdnLayerInt8, GdnLayerWeights, gdn_half_weight};

impl GdnBlock {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_qkv_gate(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
        tc: Option<&GdnLayerInt8>,
        hidden: &CudaSlice<f32>,
        s: &mut Scratch,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let staged = std::mem::take(&mut self.input_staged) && w.input_norm.is_none();
        let wide = self.takes_tensor_cores(tokens);
        let qkv_i8 = tc.and_then(|t| t.qkv_opt());
        let gate_i8 = tc.and_then(|t| t.gate_opt());

        if wide && self.half.is_some() {
            let qkv_hw = gdn_half_weight(qkv_i8, w.qkv.as_ref(), w.qkv_fmt);
            let gate_hw = gdn_half_weight(gate_i8, w.gate.as_ref(), w.gate_fmt);
            if !staged
                && (qkv_hw.is_some() || gate_hw.is_some())
                && let Some(h) = self.half.as_mut()
            {
                h.stage(stream, w.normed(hidden, &s.normed), tokens * g.hidden)
                    .map_err(GdnBlockError::Half)?;
            }
            match (qkv_hw, self.half.as_mut()) {
                (Some(hw), Some(h)) => h
                    .project(stream, hw, &mut s.qkv, g.hidden, g.conv_dim(), tokens)
                    .map_err(GdnBlockError::Half)?,
                _ => self.project(
                    stream,
                    w.qkv_projection()?,
                    w.normed(hidden, &s.normed),
                    &mut s.qkv,
                    g.hidden,
                    g.conv_dim(),
                    tokens,
                )?,
            }
            match (gate_hw, self.half.as_mut()) {
                (Some(hw), Some(h)) => h
                    .project(stream, hw, &mut s.z, g.hidden, g.value_dim(), tokens)
                    .map_err(GdnBlockError::Half)?,
                _ => self.project(
                    stream,
                    w.gate_projection()?,
                    w.normed(hidden, &s.normed),
                    &mut s.z,
                    g.hidden,
                    g.value_dim(),
                    tokens,
                )?,
            }
            return Ok(());
        }

        if wide {
            if qkv_i8.is_some() || gate_i8.is_some() {
                self.quantize_activations(stream, w.normed(hidden, &s.normed), tokens, g.hidden)?;
            }
            if let Some((wq, ws)) = qkv_i8 {
                self.project_staged(stream, wq, ws, &mut s.qkv, g.hidden, g.conv_dim(), tokens)?;
            } else {
                self.project(
                    stream,
                    w.qkv_projection()?,
                    w.normed(hidden, &s.normed),
                    &mut s.qkv,
                    g.hidden,
                    g.conv_dim(),
                    tokens,
                )?;
            }
            if let Some((wq, ws)) = gate_i8 {
                self.project_staged(stream, wq, ws, &mut s.z, g.hidden, g.value_dim(), tokens)?;
            } else {
                self.project(
                    stream,
                    w.gate_projection()?,
                    w.normed(hidden, &s.normed),
                    &mut s.z,
                    g.hidden,
                    g.value_dim(),
                    tokens,
                )?;
            }
            return Ok(());
        }

        if let (Some((qkv_q, qkv_s)), Some((gate_q, gate_s))) = (qkv_i8, gate_i8) {
            self.project_split_pair(
                stream,
                (qkv_q, qkv_s, &mut s.qkv, g.conv_dim()),
                (gate_q, gate_s, &mut s.z, g.value_dim()),
                w.normed(hidden, &s.normed),
                g.hidden,
                tokens,
            )?;
            return Ok(());
        }
        if let Some((wq, ws)) = qkv_i8 {
            self.launch_split_proj(
                stream,
                wq,
                ws,
                w.normed(hidden, &s.normed),
                None,
                &mut s.qkv,
                g.hidden,
                g.conv_dim(),
                tokens,
            )?;
        } else {
            self.project(
                stream,
                w.qkv_projection()?,
                w.normed(hidden, &s.normed),
                &mut s.qkv,
                g.hidden,
                g.conv_dim(),
                tokens,
            )?;
        }
        if let Some((wq, ws)) = gate_i8 {
            self.launch_split_proj(
                stream,
                wq,
                ws,
                w.normed(hidden, &s.normed),
                None,
                &mut s.z,
                g.hidden,
                g.value_dim(),
                tokens,
            )?;
        } else {
            self.project(
                stream,
                w.gate_projection()?,
                w.normed(hidden, &s.normed),
                &mut s.z,
                g.hidden,
                g.value_dim(),
                tokens,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_out_residual(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
        tc: Option<&GdnLayerInt8>,
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        s: &mut Scratch,
        tokens: usize,
        staged: bool,
        fuse_residual_narrow: bool,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let wide = self.takes_tensor_cores(tokens);
        let out_i8 = tc.and_then(|t| t.out_opt());

        if wide && self.half.is_some() {
            match (
                gdn_half_weight(out_i8, w.out.as_ref(), w.out_fmt),
                self.half.as_mut(),
            ) {
                (Some(hw), Some(h)) => {
                    if !staged {
                        h.stage(stream, &s.final_output, tokens * g.value_dim())
                            .map_err(GdnBlockError::Half)?;
                    }
                    h.project(
                        stream,
                        hw,
                        &mut s.projected,
                        g.value_dim(),
                        g.hidden,
                        tokens,
                    )
                    .map_err(GdnBlockError::Half)?;
                }
                _ => self.project(
                    stream,
                    w.out_projection()?,
                    &s.final_output,
                    &mut s.projected,
                    g.value_dim(),
                    g.hidden,
                    tokens,
                )?,
            }
            return self.add_residual(stream, s, hidden, out, tokens);
        }

        if wide {
            if let Some((wq, ws)) = out_i8 {
                if !staged {
                    self.quantize_activations(stream, &s.final_output, tokens, g.value_dim())?;
                }
                self.project_staged(
                    stream,
                    wq,
                    ws,
                    &mut s.projected,
                    g.value_dim(),
                    g.hidden,
                    tokens,
                )?;
            } else {
                self.project(
                    stream,
                    w.out_projection()?,
                    &s.final_output,
                    &mut s.projected,
                    g.value_dim(),
                    g.hidden,
                    tokens,
                )?;
            }
            return self.add_residual(stream, s, hidden, out, tokens);
        }

        if let Some((wq, ws)) = out_i8 {
            if fuse_residual_narrow && self.residual_sum {
                self.project_split_add(
                    stream,
                    wq,
                    ws,
                    &s.final_output,
                    hidden,
                    &mut s.projected,
                    out,
                    g.value_dim(),
                    g.hidden,
                    tokens,
                )?;
                return Ok(());
            }
            self.launch_split_proj(
                stream,
                wq,
                ws,
                &s.final_output,
                None,
                &mut s.projected,
                g.value_dim(),
                g.hidden,
                tokens,
            )?;
        } else {
            self.project(
                stream,
                w.out_projection()?,
                &s.final_output,
                &mut s.projected,
                g.value_dim(),
                g.hidden,
                tokens,
            )?;
        }
        self.add_residual(stream, s, hidden, out, tokens)
    }

    /// `out = hidden + projected`, where the caller reads it
    /// ([`Self::set_residual_sum`]).
    fn add_residual(
        &self,
        stream: &Arc<CudaStream>,
        s: &Scratch,
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        if self.residual_sum {
            let n = tokens * self.geometry.hidden;
            self.layer_ops.add(stream, &s.projected, hidden, out, n)?;
        }
        Ok(())
    }

    /// The output norm, its gate and the output projection's operand in one
    /// launch, when this block is set up for it: int8 for `silu(z)` on the
    /// integer tensor cores, fp16 for `sigmoid(z)` on the fp16 ones.
    ///
    /// `Ok(true)` means the operand [`Self::project_out_residual`] reads is
    /// staged and `core_norm` and `final_output` were **not** written;
    /// `Ok(false)` means nothing was launched and the caller runs the norm
    /// and the staging itself. It stands down for the other two pairings,
    /// for an output projection with no weight on that path, and when turned
    /// off ([`Self::set_fused_tail`]).
    pub(super) fn norm_gate_staged(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
        tc: Option<&GdnLayerInt8>,
        s: &Scratch,
        tokens: usize,
    ) -> Result<bool, GdnBlockError> {
        let g = self.geometry;
        let out_i8 = tc.and_then(|t| t.out_opt());
        if !self.fused_tail {
            return Ok(false);
        }
        if let Some(h) = self.half.as_mut() {
            let (Some(kernels), Some(_), Some(staged)) = (
                &self.sigmoid_half,
                gdn_half_weight(out_i8, w.out.as_ref(), w.out_fmt),
                h.staged_mut(),
            ) else {
                return Ok(false);
            };
            kernels
                .norm_sigmoid_half(
                    stream,
                    &s.core,
                    &w.ssm_norm,
                    &s.z,
                    staged,
                    tokens * g.value_heads,
                    g.rms_eps,
                )
                .map_err(GdnBlockError::Qwen4)?;
            return Ok(true);
        }
        if g.sigmoid_gate || out_i8.is_none() {
            return Ok(false);
        }
        self.ensure_xq(stream, tokens, g.value_dim())?;
        let (q, sc) = self.xq.as_mut().expect("just allocated");
        Ok(self.layer_ops.rms_norm_swiglu_quantize(
            stream,
            &s.core,
            &w.ssm_norm,
            &s.z,
            q,
            sc,
            tokens * g.value_heads,
            g.head_dim,
            g.rms_eps,
        )?)
    }

    /// `final_output-N = ssm_norm(core) * gate(z)`, with the gate the
    /// geometry names: `silu` for Qwen3.5, `sigmoid` for Qwen4.
    pub(super) fn output_gate(
        &self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
        s: &mut Scratch,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        match &self.sigmoid_tail {
            Some(q4) => q4
                .rms_norm_sigmoid(
                    stream,
                    &s.core,
                    &w.ssm_norm,
                    &s.z,
                    &mut s.core_norm,
                    &mut s.final_output,
                    tokens * g.value_heads,
                    g.head_dim,
                    g.rms_eps,
                )
                .map_err(GdnBlockError::Qwen4)?,
            None => self.layer_ops.rms_norm_swiglu(
                stream,
                &s.core,
                &w.ssm_norm,
                &s.z,
                &mut s.core_norm,
                &mut s.final_output,
                tokens * g.value_heads,
                g.head_dim,
                g.rms_eps,
            )?,
        }
        Ok(())
    }

    /// alpha, beta, and the three gate quantities, in one launch.
    ///
    /// Replaces two `gdn_proj_f32` launches and a `gdn_gates` launch. See the
    /// kernel for why three launches for 32 output rows each was the cost
    /// rather than the arithmetic.
    #[allow(clippy::too_many_arguments)]
    pub fn alpha_beta_gates(
        &self,
        stream: &Arc<CudaStream>,
        w_alpha: &GateProjection,
        w_beta: &GateProjection,
        x: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        a: &CudaSlice<f32>,
        alpha: &mut CudaSlice<f32>,
        beta_raw: &mut CudaSlice<f32>,
        a_softplus: &mut CudaSlice<f32>,
        log_decay: &mut CudaSlice<f32>,
        beta: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let heads = g.value_heads;
        let n = tokens * heads;
        check_len("alpha weight", heads * g.hidden, w_alpha.elements())?;
        check_len("beta weight", heads * g.hidden, w_beta.elements())?;
        // One launch serves both gates, so they must agree on a format.
        let format = w_alpha.format();
        if format != w_beta.format() {
            return Err(GdnBlockError::ShapeMismatch {
                what: "alpha and beta must be stored in the same format",
                expected: format as usize,
                got: w_beta.format() as usize,
            });
        }
        check_len("alpha-beta x", tokens * g.hidden, x.len())?;
        check_len("gates dt_bias", heads, dt_bias.len())?;
        check_len("gates ssm_a", heads, a.len())?;
        check_len("gates alpha", n, alpha.len())?;
        check_len("gates beta_raw", n, beta_raw.len())?;
        check_len("gates a_softplus", n, a_softplus.len())?;
        check_len("gates log_decay", n, log_decay.len())?;
        check_len("gates beta", n, beta.len())?;
        if n == 0 {
            return Ok(());
        }

        // A partial token band costs its empty lanes in full, so below a whole
        // band the one-token instantiation is launched instead. See the kernel.
        let small = tokens < GATE_TT as usize;
        let (f, tt) = match (format, small) {
            (GateFormat::F32, true) => (&self.alpha_beta_gates_t1, 1),
            (GateFormat::F32, false) => (&self.alpha_beta_gates, GATE_TT),
            (GateFormat::Q8_0, true) => (&self.alpha_beta_gates_q8_t1, 1),
            (GateFormat::Q8_0, false) => (&self.alpha_beta_gates_q8, GATE_TT),
            (GateFormat::Q6K, true) => (&self.alpha_beta_gates_q6k_t1, 1),
            (GateFormat::Q6K, false) => (&self.alpha_beta_gates_q6k, GATE_TT),
            (GateFormat::Bf16, true) => (&self.alpha_beta_gates_bf16_t1, 1),
            (GateFormat::Bf16, false) => (&self.alpha_beta_gates_bf16, GATE_TT),
        };
        let cfg = LaunchDims {
            grid_dim: (
                (heads as u32).div_ceil(PROJ_WARPS),
                (tokens as u32).div_ceil(tt),
                1,
            ),
            block_dim: (32, PROJ_WARPS, 1),
            shared_mem_bytes: 0,
        };
        let (k_i32, h_i32, t_i32) = (g.hidden as i32, heads as i32, tokens as i32);
        let mut builder = Cuda::launch(stream, f);
        match (w_alpha, w_beta) {
            (GateProjection::F32(a), GateProjection::F32(b)) => {
                builder.arg(a).arg(b);
            }
            (GateProjection::Q8_0(a), GateProjection::Q8_0(b)) => {
                builder.arg(a).arg(b);
            }
            (GateProjection::Q6K(a), GateProjection::Q6K(b)) => {
                builder.arg(a).arg(b);
            }
            (GateProjection::Bf16(a), GateProjection::Bf16(b)) => {
                builder.arg(a).arg(b);
            }
            // Rejected above.
            _ => unreachable!("alpha and beta formats were checked to agree"),
        }
        builder
            .arg(x)
            .arg(dt_bias)
            .arg(a)
            .arg(&mut *alpha)
            .arg(&mut *beta_raw)
            .arg(&mut *a_softplus)
            .arg(&mut *log_decay)
            .arg(&mut *beta)
            .arg(&k_i32)
            .arg(&h_i32)
            .arg(&t_i32);
        // SAFETY: one warp per (head, GATE_TT-wide token band) over a grid
        // that covers both and returns above `heads`; every buffer was
        // length-checked immediately above against exactly the extent the
        // kernel indexes, the band is masked against `tokens`, and the two
        // per-head tables are indexed by `n < heads`.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// The decay and write gates: `a_softplus`, the log-decay, and `beta`.
    ///
    /// Superseded on the forward path by [`Self::alpha_beta_gates`], which
    /// folds it into the two projections that feed it. Kept because
    /// `tests/gdn_block.rs` runs it on the golden capture's own `alpha-N` and
    /// `beta-N` to check the gate arithmetic on its own, which the fused
    /// kernel cannot be asked to do.
    #[allow(clippy::too_many_arguments)]
    pub fn gates(
        &self,
        stream: &Arc<CudaStream>,
        alpha: &CudaSlice<f32>,
        beta_raw: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        a: &CudaSlice<f32>,
        a_softplus: &mut CudaSlice<f32>,
        log_decay: &mut CudaSlice<f32>,
        beta: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let heads = self.geometry.value_heads;
        let n = tokens * heads;
        check_len("gates alpha", n, alpha.len())?;
        check_len("gates beta_raw", n, beta_raw.len())?;
        check_len("gates dt_bias", heads, dt_bias.len())?;
        check_len("gates ssm_a", heads, a.len())?;
        check_len("gates a_softplus", n, a_softplus.len())?;
        check_len("gates log_decay", n, log_decay.len())?;
        check_len("gates beta", n, beta.len())?;
        if n == 0 {
            return Ok(());
        }

        let heads_i32 = heads as i32;
        let n_i64 = n as i64;
        let mut builder = Cuda::launch(stream, &self.gates);
        builder
            .arg(alpha)
            .arg(beta_raw)
            .arg(dt_bias)
            .arg(a)
            .arg(&mut *a_softplus)
            .arg(&mut *log_decay)
            .arg(&mut *beta)
            .arg(&heads_i32)
            .arg(&n_i64);
        // SAFETY: the grid-stride loop is bounded by `n = tokens * heads`, the
        // checked length of five buffers, and `i % heads < heads` bounds the
        // two per-head ones.
        unsafe { builder.launch(elementwise_cfg(n)) }?;
        Ok(())
    }
}
