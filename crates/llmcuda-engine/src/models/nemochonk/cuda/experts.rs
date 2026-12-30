//! The routed experts of a block, from the router to what they add.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_cuda::kernels::moe_low::{LowBuffers, LowExperts, LowShape, LowStacks};
use llmcuda_cuda::kernels::nemo::{GEMV_MAX_ROWS, Made};

use super::model::Experts;
use super::scratch::{Layout, Part};
use super::weights::{Blocks, Input, InputPlan, Products, is_narrow};
use super::{Res, err};
use crate::device::cuda::divided::Divided;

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
        shape: &LowShape,
        width: usize,
    ) -> Res<ExpertPass> {
        Ok(ExpertPass {
            logits: self.logits,
            ids: self.ids,
            weights: self.weights,
            latent: self.latent,
            sum: self.sum,
            normed: self.normed.make(stream)?,
            buffers: LowBuffers::new(stream, *shape, width).map_err(err)?,
        })
    }
}

/// The rows a card picks experts for and those the other does: of either as
/// many as whole sixteens of bytes need, which may be one more than there are.
fn picked(divided: &Divided) -> [Range<usize>; 2] {
    [divided.own(), divided.other()].map(|rows| rows.start..rows.end.next_multiple_of(2))
}

impl ExpertPass {
    /// Which experts each of the rows `x` they read is for, and what those
    /// read of it. A narrow pass's rows are in the experts' buffers then. Two
    /// cards that divide a wide pass's experts each do half of its rows here,
    /// and have the others from each other: [`Self::send_picks`].
    pub(super) fn pick(
        &mut self,
        p: &mut Products<'_>,
        (e, experts): (&Experts, &LowExperts),
        x: &Input,
    ) -> Res<()> {
        let rows = p.rows;
        if let Some(divided) = &p.divided {
            let [mine, _] = picked(divided);
            (p.from, p.rows) = (mine.start, mine.len());
        }
        self.pick_some(p, (e, experts), x)?;
        (p.from, p.rows) = (0, rows);
        Ok(())
    }

    /// Send the other card what [`Self::pick`] has made of this one's rows, of
    /// a pass whose rows they divide.
    pub(super) fn send_picks(&self, p: &Products<'_>, experts: &LowExperts) -> Res<()> {
        let (Some(joint), Some(divided)) = (p.joint, &p.divided) else {
            return Ok(());
        };
        let ([mine, _], s, comm) = (picked(divided), experts.shape(), &joint.comm);
        let (n, k) = (s.hidden, s.top_k);
        comm.send_rows(&p.get(&self.latent), mine.start * n, mine.len() * n)?;
        comm.send_rows(&p.get(&self.ids), mine.start * k, mine.len() * k)?;
        comm.send_rows(&p.get(&self.weights), mine.start * k, mine.len() * k)?;
        Ok(())
    }

    /// Take what the other card sent. The experts are the first to read it,
    /// so the mixer's products are over what it takes to cross.
    pub(super) fn take_picks(&self, p: &Products<'_>, experts: &LowExperts) -> Res<()> {
        let (Some(joint), Some(divided)) = (p.joint, &p.divided) else {
            return Ok(());
        };
        let ([_, others], s, comm) = (picked(divided), experts.shape(), &joint.comm);
        let (n, k, from, rows) = (s.hidden, s.top_k, others.start, others.len());
        comm.take_rows(&mut p.get(&self.latent), from * n, rows * n)?;
        comm.take_rows(&mut p.get(&self.ids), from * k, rows * k)?;
        comm.take_rows(&mut p.get(&self.weights), from * k, rows * k)?;
        Ok(())
    }

    /// [`Self::pick`] for the rows `p` names.
    fn pick_some(
        &mut self,
        p: &mut Products<'_>,
        (e, experts): (&Experts, &LowExperts),
        x: &Input,
    ) -> Res<()> {
        let (stream, model, rows, from) = (p.stream, p.model, p.rows, p.from);
        let s = experts.shape();
        p.run_all(x, &[(&e.router, &self.logits), (&e.narrow, &self.latent)])?;
        let latent = p.get(&self.latent);
        // A narrow pass quantizes the experts' rows beside the router.
        let beside = is_narrow(rows).then(|| self.buffers.quantized(stream, &latent));
        let (mut ids, mut weights) = (
            p.get(&self.ids.past(from * s.top_k)),
            p.get(&self.weights.past(from * s.top_k)),
        );
        model.nemo_kernels.route(
            stream,
            &p.get(&self.logits.past(from * s.num_experts)),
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
        Ok(())
    }

    /// The sums of the experts [`Self::pick`] chose, on kernels of their
    /// formats, a narrow pass's behind their norm already. [`Self::widen`]
    /// makes of them what the block adds.
    pub(super) fn run(
        &mut self,
        p: &mut Products<'_>,
        (e, experts): (&Experts, &LowExperts),
    ) -> Res<()> {
        let (stream, model, rows) = (p.stream, p.model, p.rows);
        let s = experts.shape();
        let (ids, weights) = (p.get(&self.ids), p.get(&self.weights));
        let mut sum = p.get(&self.sum);
        let stacks = LowStacks {
            formats: e.formats,
            gate: None,
            up: &e.up,
            down: &e.down,
        };
        let buffers = &mut self.buffers;
        if !is_narrow(rows) {
            let latent = p.get(&self.latent);
            return experts
                .forward(
                    stream, buffers, &latent, &ids, &weights, &stacks, &mut sum, rows,
                )
                .map_err(err);
        }
        experts
            .forward_quantized(stream, buffers, &ids, &weights, &stacks, &mut sum, rows)
            .map_err(err)?;
        let (mut full, planes) = (p.get(&self.normed.full), &mut self.normed.planes);
        let (k, n, eps) = (&model.nemo_kernels, s.output, model.nemo.rms_eps());
        let Some(joint) = p.joint else {
            let done = k.norm(stream, &sum, &e.norm, &mut full, planes, rows, n, eps);
            return done.map_err(err);
        };
        let between = joint.between(rows * n);
        // SAFETY: the messages are of a narrow pass's sums, between these two
        // cards.
        unsafe {
            k.norm_between(
                stream, &sum, &e.norm, &mut full, planes, rows, n, eps, between,
            )
        }
        .map_err(err)
    }

    /// Add to a wide pass's sums the other card's, if it has half of every
    /// expert.
    pub(super) fn add_up(&self, p: &Products<'_>, experts: &LowExperts) -> Res<()> {
        p.sum(&self.sum, experts.shape().output)
    }

    /// [`Self::widen`] in a narrow pass, for the step on another stream to
    /// take as it is made: if there is a kernel for it.
    pub(super) fn widen_as_made(&self, p: &Products<'_>, e: &Experts) -> Res<Option<Made>> {
        let (w, x, k) = (&e.widen, &self.normed.planes, &p.model.nemo_kernels);
        let Some(Blocks::Nemo(q)) = w.format.blocks(p.model) else {
            return Ok(None);
        };
        Ok(Some(k.made(p.stream, q, x, p.rows, w.rows, w.k)?))
    }

    /// The routed experts' part of a block's output, `[rows][hidden]`, from
    /// the sums [`Self::run`] left. Of a pass whose rows two cards divide a
    /// card has its own.
    pub(super) fn widen(&mut self, p: &mut Products<'_>, e: &Experts, out: &Part<f32>) -> Res<()> {
        if let Some(divided) = &p.divided {
            let own = divided.own();
            (p.from, p.rows) = (own.start, own.len());
        }
        let (stream, model, rows) = (p.stream, p.model, p.rows);
        let (n, eps) = (e.widen.k, model.nemo.rms_eps());
        if !is_narrow(rows) {
            let sum = p.get(&self.sum.past(p.from * n));
            let mut half = p.get(&self.normed.half.past(p.from * n));
            let (k, half) = (&model.muse_kernels, Some(&mut *half));
            k.norm(stream, &sum, &e.norm, half, None, rows, n, eps)?;
        }
        p.run(&e.widen, &self.normed, out)
    }
}
