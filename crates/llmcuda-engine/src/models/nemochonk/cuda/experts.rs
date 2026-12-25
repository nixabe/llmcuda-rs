//! The routed experts of a block, from the router to what they add.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_cuda::kernels::moe_low::{LowBuffers, LowExperts, LowShape, LowStacks};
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
    /// experts read, into `out` `[rows][hidden]`, on kernels of their formats.
    pub(super) fn run(
        &mut self,
        p: &mut Products<'_>,
        (e, experts): (&Experts, &LowExperts),
        x: &Input,
        out: &Part<f32>,
    ) -> Res<()> {
        let (stream, model, rows) = (p.stream, p.model, p.rows);
        let s = experts.shape();
        p.run_all(x, &[(&e.router, &self.logits), (&e.narrow, &self.latent)])?;
        let narrow = is_narrow(rows);
        let latent = p.get(&self.latent);
        // A narrow pass quantizes the experts' rows beside the router.
        let beside = narrow.then(|| self.buffers.quantized(stream, &latent));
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
            beside,
        )?;
        let mut sum = p.get(&self.sum);
        let stacks = LowStacks {
            formats: e.formats,
            gate: None,
            up: &e.up,
            down: &e.down,
        };
        let buffers = &mut self.buffers;
        let eps = model.nemo.rms_eps();
        if narrow {
            experts
                .forward_quantized(stream, buffers, &ids, &weights, &stacks, &mut sum, rows)
                .map_err(err)?;
            let mut full = p.get(&self.normed.full);
            let planes = &mut self.normed.planes;
            let k = &model.nemo_kernels;
            k.norm(
                stream, &sum, &e.norm, &mut full, planes, rows, s.output, eps,
            )?;
        } else {
            experts
                .forward(
                    stream, buffers, &latent, &ids, &weights, &stacks, &mut sum, rows,
                )
                .map_err(err)?;
            let mut half = p.get(&self.normed.half);
            let (k, half) = (&model.muse_kernels, Some(&mut *half));
            k.norm(stream, &sum, &e.norm, half, None, rows, s.output, eps)?;
        }
        p.run(&e.widen, &self.normed, out)
    }
}
