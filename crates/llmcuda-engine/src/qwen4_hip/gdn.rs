//! A Gated DeltaNet layer.

use cudarc::driver::CudaSlice;

use super::{GdnWeights, Input, Qwen4Error, Run, err};

impl Run<'_> {
    /// A Gated DeltaNet layer from `mixed` into `block_out`.
    pub(super) fn gdn(
        &mut self,
        w: &GdnWeights,
        state: &mut (CudaSlice<f32>, CudaSlice<f32>),
    ) -> Result<(), Qwen4Error> {
        let (t, c) = (self.t, &self.m.config);
        let n = self.m.streams.hidden;
        let gd = c.gdn;
        let (d, vh, kh) = (
            gd.head_dim as usize,
            gd.value_heads as usize,
            gd.qk_heads as usize,
        );
        let (key_dim, value_dim) = (kh * d, vh * d);
        let channels = 2 * key_dim + value_dim;
        let stride = channels + value_dim;
        if w.qkv_gate.rows != stride || w.beta_alpha.rows != 2 * vh {
            return Err(err("a Gated DeltaNet projection's rows"));
        }
        // One input, and at most one q8_1 copy of it, for both projections.
        let input = Input::new(self.a(&self.s.mixed), n, n, self.a(&self.s.qa));
        self.product(&w.qkv_gate, &input, t, self.a(&self.s.qkvz))?;
        self.product(&w.beta_alpha, &input, t, self.a(&self.s.ba))?;
        // SAFETY: as `project`.
        unsafe {
            self.k
                .gq
                .gdn_conv(
                    self.stream,
                    self.a(&self.s.qkvz),
                    stride,
                    (key_dim, value_dim),
                    self.a(&w.conv),
                    self.a(&state.1),
                    (self.a(&self.s.gq), self.a(&self.s.gk), self.a(&self.s.gv)),
                    t,
                    gd.conv_kernel as usize,
                )
                .map_err(err)?;
            self.k
                .gq
                .gdn_gates(
                    self.stream,
                    self.a(&self.s.ba),
                    self.a(&w.dt),
                    self.a(&w.a),
                    self.a(&self.s.beta),
                    self.a(&self.s.decay),
                    t,
                    vh,
                )
                .map_err(err)?;
        }
        self.mark("gdn proj")?;
        if t == 1 {
            self.k
                .gdn
                .step(
                    self.stream,
                    &mut self.s.gdn_scratch,
                    &mut state.0,
                    &self.s.gq,
                    &self.s.gk,
                    &self.s.gv,
                    &self.s.decay,
                    &self.s.beta,
                    &mut self.s.core,
                )
                .map_err(err)?;
        } else {
            self.k
                .chunked
                .scan(
                    self.stream,
                    &mut self.s.chunked_scratch,
                    &mut state.0,
                    &self.s.gq,
                    &self.s.gk,
                    &self.s.gv,
                    &self.s.decay,
                    &self.s.beta,
                    &mut self.s.core,
                    t,
                )
                .map_err(err)?;
        }
        self.mark("gdn recur")?;
        // SAFETY: as `project`.
        unsafe {
            self.k
                .gq
                .gdn_norm_gate(
                    self.stream,
                    self.a(&self.s.core),
                    self.a(&self.s.qkvz),
                    stride,
                    channels,
                    self.a(&w.norm),
                    self.a(&self.s.gated),
                    t,
                    (vh, d),
                    self.m.eps,
                )
                .map_err(err)?;
        }
        let (gated, qa) = (self.a(&self.s.gated), self.a(&self.s.qa));
        self.project(&w.out, gated, value_dim, t, qa, self.a(&self.s.block_out))
    }
}
