//! The routed experts and the gated shared one.
//!
//! In two halves, [`Run::ffn_first`] and [`Run::ffn_second`]: the routing
//! and the experts' gate and up products, then their down products and the
//! mixture. A layer whose routed stacks are in host memory is read by a
//! wide pass from the staging buffer, which holds one half's stacks at a
//! time; a group runs every pass's first half before any second half
//! (`Run::forward`), so that each half's stacks are copied in once a layer
//! and group as the whole layer's were.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::gq::{GqKernels, MMA_CHUNK, Matrix, Span};

use super::{
    Input, Kernels, MMA_MIN_EXPERT_POSITIONS, Mat, MoeWeights, Qwen4Error, Run, STAGE_ALIGN,
    STAGE_MIN_POSITIONS, err,
};

/// Which of a layer's routed stacks the staging buffer holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Half {
    /// The gate and up stacks.
    First,
    /// The down stack.
    Second,
}

/// `stacks` as a pass reads them: one after another in `staging` when it
/// reads them from there, in place otherwise.
fn placed<'a, const N: usize>(
    staging: Option<&'a CudaSlice<u8>>,
    stacks: [&'a Mat; N],
    stream: &'a Arc<CudaStream>,
) -> [Matrix<'a>; N] {
    let Some(staging) = staging else {
        return stacks.map(|stack| stack.matrix(stream));
    };
    let mut rest = Span::of(staging, stream);
    stacks.map(|stack| {
        let matrix = Matrix {
            at: rest,
            ..stack.matrix(stream)
        };
        let len = Cuda::buffer_len(&stack.bytes);
        rest = rest.skip::<u8>(len.next_multiple_of(STAGE_ALIGN));
        matrix
    })
}

impl Run<'_> {
    /// Whether the routed experts of this pass run on the wave matrix
    /// multiply, and the width its pairs are grouped by.
    fn expert_path(&self, w: &MoeWeights) -> (bool, usize) {
        let s = self.stream;
        let gq = &self.k.gq;
        // The routed experts on the wave matrix multiply for a wide pass,
        // over chunks of its width; on the vector dots otherwise.
        let mma = self.t >= MMA_MIN_EXPERT_POSITIONS
            && gq.has_mma_experts(&w.up.matrix(s))
            && gq.has_mma_experts(&w.down.matrix(s));
        let width = if mma {
            MMA_CHUNK
        } else {
            GqKernels::moe_width(self.t)
        };
        (mma, width)
    }

    /// Whether this pass reads `w`'s routed stacks from the staging buffer:
    /// a wide pass over a host layer.
    pub(super) fn stages(&self, w: &MoeWeights) -> bool {
        self.m.staging.is_some() && w.host && self.t >= STAGE_MIN_POSITIONS
    }

    /// Have the staging buffer hold `stacks`, `half` of `layer`, if this
    /// pass reads them from there: copied in unless it holds them already
    /// — once a layer and group, not once a pass.
    fn stage<const N: usize>(
        &self,
        w: &MoeWeights,
        stacks: [&Mat; N],
        layer: usize,
        half: Half,
    ) -> Result<(), Qwen4Error> {
        let m = self.m;
        let staging = match &m.staging {
            Some(staging) if self.stages(w) => staging,
            _ => return Ok(()),
        };
        if m.staged.get() == Some((layer, half)) {
            return Ok(());
        }
        // Not this half's until every stack is in.
        m.staged.set(None);
        let mut staging = staging.borrow_mut();
        let mut at = 0;
        for stack in stacks {
            let len = Cuda::buffer_len(&stack.bytes);
            Cuda::copy(self.stream, &stack.bytes, 0, &mut *staging, at, len).map_err(err)?;
            at += len.next_multiple_of(STAGE_ALIGN);
        }
        m.staged.set(Some((layer, half)));
        Ok(())
    }

    /// The first half: the shared expert's gate and up, the routing, and
    /// the routed experts' gate and up products, `mixed` into `act`. What
    /// the second half reads is left in `sh_gate`, `sh_logit`, `weights`,
    /// `act` and the sort's buffers.
    pub(super) fn ffn_first(&mut self, w: &MoeWeights, layer: usize) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let n = m.streams.hidden;
        let moe = m.config.moe().expect("checked at load");
        let (e, k) = (moe.num_experts as usize, moe.experts_per_token as usize);
        let pairs = t * k;
        let sh_inter = w.shared_gate.rows;
        let s = self.stream;
        let kernels: &Kernels = self.k;
        let gq = &kernels.gq;
        let (mma, width) = self.expert_path(w);
        let input = Input::new(self.a(&self.s.mixed), n, n, self.a(&self.s.qa));

        // The shared expert's gate and up, the router and the shared
        // expert's gate logit.
        self.product(&w.shared_gate, &input, t, self.a(&self.s.sh_gate))?;
        self.product(&w.shared_up, &input, t, self.a(&self.s.sh_up))?;
        self.product(&w.router, &input, t, self.a(&self.s.logits))?;
        self.product(&w.shared_gate_inp, &input, t, self.a(&self.s.sh_logit))?;
        let sh_act = self.a(&self.s.sh_gate);
        gq.swiglu(s, sh_act, self.a(&self.s.sh_up), sh_act, t * sh_inter)
            .map_err(err)?;
        gq.route(
            s,
            self.a(&self.s.logits),
            t,
            e,
            k,
            self.a(&self.s.ids),
            self.a(&self.s.weights),
        )
        .map_err(err)?;
        let chunks = gq
            .sort(
                s,
                self.a(&self.s.ids),
                pairs,
                e,
                width,
                self.a(&self.s.sorted),
                self.a(&self.s.chunks),
                self.a(&self.s.nchunks),
            )
            .map_err(err)?;
        self.mark("moe dense")?;
        self.stage(w, [&w.gate, &w.up], layer, Half::First)?;
        let staging = m.staging.as_ref().filter(|_| self.stages(w));
        let staging = staging.map(|buffer| buffer.borrow());
        let [gate, up] = placed(staging.as_deref(), [&w.gate, &w.up], s);
        if mma {
            gq.experts_mma(
                s,
                Some(&gate),
                &up,
                input.x,
                n,
                k,
                &chunks,
                self.a(&self.s.act),
            )
            .map_err(err)?;
        } else {
            if !input.quantized.get() {
                gq.quantize(s, input.x, n, n, t, input.q8).map_err(err)?;
                input.quantized.set(true);
            }
            gq.experts(
                s,
                Some(&gate),
                &up,
                input.q8,
                k,
                &chunks,
                self.a(&self.s.act),
            )
            .map_err(err)?;
        }
        self.mark("moe experts")
    }

    /// The second half: the shared expert's down projection, the routed
    /// ones', and the mixture into `block_out`.
    pub(super) fn ffn_second(&mut self, w: &MoeWeights, layer: usize) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let n = m.streams.hidden;
        let moe = m.config.moe().expect("checked at load");
        let (e, k) = (moe.num_experts as usize, moe.experts_per_token as usize);
        let pairs = t * k;
        let inter = w.gate.rows;
        let sh_inter = w.shared_gate.rows;
        let s = self.stream;
        let kernels: &Kernels = self.k;
        let gq = &kernels.gq;
        let (mma, width) = self.expert_path(w);
        // The first half's sort, in the buffers it left.
        let chunks = gq
            .sorted(
                pairs,
                e,
                width,
                self.a(&self.s.sorted),
                self.a(&self.s.chunks),
                self.a(&self.s.nchunks),
            )
            .map_err(err)?;
        let sh_act = self.a(&self.s.sh_gate);
        let qb = self.a(&self.s.qb);
        self.project(
            &w.shared_down,
            sh_act,
            sh_inter,
            t,
            qb,
            self.a(&self.s.shared),
        )?;
        self.mark("moe dense")?;
        self.stage(w, [&w.down], layer, Half::Second)?;
        let staging = m.staging.as_ref().filter(|_| self.stages(w));
        let staging = staging.map(|buffer| buffer.borrow());
        let [down] = placed(staging.as_deref(), [&w.down], s);
        let act = self.a(&self.s.act);
        if mma {
            gq.experts_mma(
                s,
                None,
                &down,
                act,
                inter,
                1,
                &chunks,
                self.a(&self.s.expert_out),
            )
            .map_err(err)?;
        } else {
            gq.quantize(s, act, inter, inter, pairs, qb).map_err(err)?;
            gq.experts(s, None, &down, qb, 1, &chunks, self.a(&self.s.expert_out))
                .map_err(err)?;
        }
        gq.combine(
            s,
            self.a(&self.s.expert_out),
            self.a(&self.s.weights),
            Some(self.a(&self.s.shared)),
            Some(self.a(&self.s.sh_logit)),
            self.a(&self.s.block_out),
            t,
            n,
            k,
        )
        .map_err(err)?;
        self.mark("moe experts")
    }
}
