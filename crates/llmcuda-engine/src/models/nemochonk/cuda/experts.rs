//! The routed experts of a block, from the router to what they add.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_cuda::kernels::moe_low::{LowBuffers, LowShape, LowStacks};
use llmcuda_cuda::kernels::nemo::GEMV_MAX_ROWS;

use super::model::{Experts, NemoModel};
use super::scratch::{Layout, Part};
use super::weights::{Input, InputPlan, Products, is_narrow};
use super::{Res, err};

/// Where the routed experts of a pass work.
pub(super) struct ExpertPass {
    logits: Part<f32>,
    ids: Part<i32>,
    weights: Part<f32>,
    latent: Part<f32>,
    /// The experts' sums, and the same after their norm.
    sum: Part<f32>,
    normed: Input,
    buffers: LowBuffers,
}

/// [`ExpertPass`] before it is allocated.
pub(super) struct ExpertPlan {
    logits: Part<f32>,
    ids: Part<i32>,
    weights: Part<f32>,
    latent: Part<f32>,
    sum: Part<f32>,
    normed: InputPlan,
}

impl ExpertPlan {
    /// For passes of up to `width` rows, `padded` in the router's product.
    pub(super) fn new(to: &mut Layout, s: &LowShape, width: usize, padded: usize) -> Self {
        Self {
            logits: to.part(padded * s.num_experts),
            ids: to.part(width * s.top_k),
            weights: to.part(width * s.top_k),
            latent: to.part(width * s.hidden),
            sum: to.part(width * s.output),
            normed: InputPlan::new(to, width, GEMV_MAX_ROWS, s.output),
        }
    }

    pub(super) fn make(
        self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        width: usize,
    ) -> Res<ExpertPass> {
        Ok(ExpertPass {
            logits: self.logits,
            ids: self.ids,
            weights: self.weights,
            latent: self.latent,
            sum: self.sum,
            normed: self.normed.make(stream)?,
            buffers: model.experts.buffers(stream, width).map_err(err)?,
        })
    }
}

impl ExpertPass {
    /// The routed experts' part of a block's output, from the rows `x` the
    /// experts read, into `out` `[rows][hidden]`.
    pub(super) fn run(
        &mut self,
        p: &mut Products<'_>,
        e: &Experts,
        x: &Input,
        out: &Part<f32>,
    ) -> Res<()> {
        let (stream, model, rows) = (p.stream, p.model, p.rows);
        let s = model.experts.shape();
        p.run(&e.router, x, &self.logits)?;
        let (mut ids, mut weights) = (p.get(&self.ids), p.get(&self.weights));
        model.nemo_kernels.route(
            stream,
            &p.get(&self.logits),
            &e.bias,
            &mut ids,
            &mut weights,
            rows,
            s.num_experts,
            s.top_k,
            model.nemo.route_scale(),
            model.nemo.bias_on_logits,
        )?;
        p.run(&e.narrow, x, &self.latent)?;
        let mut sum = p.get(&self.sum);
        let stacks = LowStacks {
            formats: e.formats,
            gate: None,
            up: &e.up,
            down: &e.down,
        };
        model
            .experts
            .forward(
                stream,
                &mut self.buffers,
                &p.get(&self.latent),
                &ids,
                &weights,
                &stacks,
                &mut sum,
                rows,
            )
            .map_err(err)?;
        let narrow = is_narrow(rows);
        let (mut half, mut full) = (p.get(&self.normed.half), p.get(&self.normed.full));
        model.muse_kernels.norm(
            stream,
            &sum,
            &e.norm,
            (!narrow).then_some(&mut *half),
            narrow.then_some(&mut *full),
            rows,
            s.output,
            model.nemo.rms_eps(),
        )?;
        if narrow {
            self.normed
                .quantize(stream, model, p.scratch, rows, s.output)?;
        }
        p.run(&e.widen, &self.normed, out)
    }
}
