//! The routed experts and the gated shared one.

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::gq::{GqKernels, MMA_CHUNK, Matrix, Span};

use super::{
    Input, Kernels, MMA_MIN_EXPERT_POSITIONS, MoeWeights, Qwen4Error, Run, STAGE_ALIGN,
    STAGE_MIN_POSITIONS, err,
};

impl Run<'_> {
    /// The routed experts and the gated shared one, `mixed` into
    /// `block_out`.
    pub(super) fn ffn(&mut self, w: &MoeWeights, layer: usize) -> Result<(), Qwen4Error> {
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
        // The routed experts on the wave matrix multiply for a wide pass,
        // over chunks of its width; on the vector dots otherwise.
        let mma = t >= MMA_MIN_EXPERT_POSITIONS
            && gq.has_mma_experts(&w.up.matrix(s))
            && gq.has_mma_experts(&w.down.matrix(s));
        let width = if mma {
            MMA_CHUNK
        } else {
            GqKernels::moe_width(t)
        };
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
        // A wide pass reads a host layer's stacks from the staging buffer.
        let mut staging = match &m.staging {
            Some(staging) if w.host && t >= STAGE_MIN_POSITIONS => Some(staging.borrow_mut()),
            _ => None,
        };
        let stacks = [&w.gate, &w.up, &w.down];
        // Already there when the group's previous pass ran this layer:
        // copied once a layer a group, not once a pass.
        if let Some(staging) = staging.as_deref_mut()
            && m.staged.get() != Some(layer)
        {
            // Not this layer's until every stack is in.
            m.staged.set(None);
            let mut at = 0;
            for stack in stacks {
                let len = Cuda::buffer_len(&stack.bytes);
                Cuda::copy(s, &stack.bytes, 0, staging, at, len).map_err(err)?;
                at += len.next_multiple_of(STAGE_ALIGN);
            }
            m.staged.set(Some(layer));
        }
        let [gate, up, down] = match staging.as_deref() {
            Some(staging) => {
                let mut rest = Span::of(staging, s);
                stacks.map(|stack| {
                    let matrix = Matrix {
                        at: rest,
                        ..stack.matrix(s)
                    };
                    let len = Cuda::buffer_len(&stack.bytes);
                    rest = rest.skip::<u8>(len.next_multiple_of(STAGE_ALIGN));
                    matrix
                })
            }
            None => stacks.map(|stack| stack.matrix(s)),
        };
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
        self.mark("moe experts")?;
        // The shared expert's down projection, then the routed ones'.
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
