//! The routed experts and the gated shared one.

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::gq::{GqKernels, MMA_CHUNK, Matrix};

use super::{
    Input, Kernels, MMA_MIN_EXPERT_POSITIONS, Mat, MoeWeights, Qwen4Error, Run, STAGE_ALIGN,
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
        let max_chunks = GqKernels::max_chunks(pairs, e, width);
        let input = Input::new(self.a(&self.s.mixed), n, n, self.a(&self.s.qa));

        // The shared expert's gate and up, the router and the shared
        // expert's gate logit.
        self.product(&w.shared_gate, &input, t, self.a(&self.s.sh_gate))?;
        self.product(&w.shared_up, &input, t, self.a(&self.s.sh_up))?;
        self.product(&w.router, &input, t, self.a(&self.s.logits))?;
        self.product(&w.shared_gate_inp, &input, t, self.a(&self.s.sh_logit))?;
        let sh_act = self.a(&self.s.sh_gate);
        let (sorted, chunks, nchunks) = (
            self.a(&self.s.sorted),
            self.a(&self.s.chunks),
            self.a(&self.s.nchunks),
        );
        // SAFETY: as `project`; the sort's buffers are sized for the widest
        // pass's pairs and their chunks at any width.
        unsafe {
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
            gq.sort(
                s,
                self.a(&self.s.ids),
                pairs,
                e,
                width,
                sorted,
                chunks,
                nchunks,
            )
            .map_err(err)?;
        }
        self.mark("moe dense")?;
        let (gate, up, down) = match &self.m.staging {
            Some(staging) if w.host && t >= STAGE_MIN_POSITIONS => {
                let mut staging = staging.borrow_mut();
                // Already there when the group's previous pass ran this
                // layer: copied once a layer a group, not once a pass.
                let copy = self.m.staged.get() != Some(layer);
                self.m.staged.set(Some(layer));
                let mut at = 0;
                let mut stage = |m: &Mat| -> Result<Matrix, Qwen4Error> {
                    let len = Cuda::buffer_len(&m.bytes);
                    if copy {
                        Cuda::copy(s, &m.bytes, 0, &mut staging, at, len).map_err(err)?;
                    }
                    let matrix = Matrix {
                        at: Cuda::address(&*staging, s).element::<u8>(at),
                        ..m.matrix(s)
                    };
                    at += len.next_multiple_of(STAGE_ALIGN);
                    Ok(matrix)
                };
                (stage(&w.gate)?, stage(&w.up)?, stage(&w.down)?)
            }
            _ => (w.gate.matrix(s), w.up.matrix(s), w.down.matrix(s)),
        };
        // SAFETY: as above.
        unsafe {
            if mma {
                gq.experts_mma(
                    s,
                    Some(&gate),
                    &up,
                    input.x,
                    n,
                    k,
                    sorted,
                    chunks,
                    nchunks,
                    max_chunks,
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
                    width,
                    sorted,
                    chunks,
                    nchunks,
                    max_chunks,
                    self.a(&self.s.act),
                )
                .map_err(err)?;
            }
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
        // SAFETY: as above.
        unsafe {
            if mma {
                gq.experts_mma(
                    s,
                    None,
                    &down,
                    act,
                    inter,
                    1,
                    sorted,
                    chunks,
                    nchunks,
                    max_chunks,
                    self.a(&self.s.expert_out),
                )
                .map_err(err)?;
            } else {
                gq.quantize(s, act, inter, inter, pairs, qb).map_err(err)?;
                gq.experts(
                    s,
                    None,
                    &down,
                    qb,
                    1,
                    width,
                    sorted,
                    chunks,
                    nchunks,
                    max_chunks,
                    self.a(&self.s.expert_out),
                )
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
        }
        self.mark("moe experts")
    }
}
