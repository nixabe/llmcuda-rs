//! The routed experts and the gated shared one.
//!
//! In four steps: a pass's routing ([`Run::ffn_route`]), the experts' gate
//! and up products ([`Run::ffn_gate_up`]), their down products
//! ([`Run::ffn_down`]) and a pass's mixture ([`Run::ffn_out`]). The two
//! expert steps run once for a group's passes together (`Run::forward`):
//! a pass of 512 positions gives an expert sixteen pairs on average, and a
//! chunk of the wave-matrix product decodes its expert's rows whether it
//! holds one pair or 64, so the passes' pairs sorted together fill the
//! chunks the passes one by one leave mostly empty. A pair's products are
//! the same wherever its chunk puts it.
//!
//! A layer whose routed stacks are in host memory is read by a wide pass
//! from the staging buffer, which holds one half's stacks at a time: the
//! gate and up stacks for the one step, the down stack for the other,
//! each copied in once a layer and group.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::gq::{Chunks, GqKernels, MMA_CHUNK, Matrix, Span};

use super::{
    Copied, Input, MMA_MIN_EXPERT_POSITIONS, Mat, MoeWeights, Qwen4Error, Run, STAGE_ALIGN,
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

    /// The cache this pass reads `w`'s routed experts from: a host layer's,
    /// for a step. A pass of more rows selects more experts than a cache
    /// need hold, and reads the stacks in place or staged.
    fn cached<'w>(&self, w: &'w MoeWeights) -> Option<&'w super::ExpertCache> {
        w.cache.as_ref().filter(|_| self.t == 1 && self.group == 1)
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

    /// The routing of pass `at` of a group (0 for a pass alone): the
    /// shared expert's gate and up, the router and the top-k, `mixed` into
    /// this pass's share of `sh_gate`, `sh_logit`, `ids` and `weights`.
    /// A group's expert products read every pass's `mixed`, so a pass of a
    /// group leaves its own in `group_mixed`, in the binary16 they read.
    pub(super) fn ffn_route(&mut self, w: &MoeWeights, at: usize) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let n = m.streams.hidden;
        let moe = m.config.moe().expect("checked at load");
        let (e, k) = (moe.num_experts as usize, moe.experts_per_token as usize);
        let pairs = t * k;
        let sh_inter = w.shared_gate.rows;
        let s = self.stream;
        let gq = &self.k.gq;
        let input = Input::new(self.a(&self.s.mixed), n, n, self.a(&self.s.qa));
        let sh_act = self.a(&self.s.sh_gate).skip::<f32>(at * t * sh_inter);
        let sh_logit = self.a(&self.s.sh_logit).skip::<f32>(at * t);
        let ids = self.a(&self.s.ids).skip::<i32>(at * pairs);
        let weights = self.a(&self.s.weights).skip::<f32>(at * pairs);

        self.product(&w.shared_gate, &input, t, sh_act)?;
        self.product(&w.shared_up, &input, t, self.a(&self.s.sh_up))?;
        self.product(&w.router, &input, t, self.a(&self.s.logits))?;
        self.product(&w.shared_gate_inp, &input, t, sh_logit)?;
        gq.swiglu(s, sh_act, self.a(&self.s.sh_up), sh_act, t * sh_inter)
            .map_err(err)?;
        gq.route(s, self.a(&self.s.logits), t, e, k, ids, weights)
            .map_err(err)?;
        // A host layer's step: its experts into their slots of the cache,
        // those it does not hold copied in from host memory.
        if let Some(cache) = self.cached(w) {
            let (copies, count) = (self.a(&self.s.cache_copies), self.a(&self.s.cache_count));
            gq.cache_admit(
                s,
                ids,
                k,
                e,
                cache.slots,
                [
                    self.a(&cache.slot_of),
                    self.a(&cache.expert_of),
                    self.a(&cache.stamp),
                    self.a(&cache.clock),
                ],
                self.a(&self.s.cache_ids),
                copies,
                count,
            )
            .map_err(err)?;
            for (stack, slots) in [
                (&w.gate, &cache.gate),
                (&w.up, &cache.up),
                (&w.down, &cache.down),
            ] {
                gq.cache_fill(
                    s,
                    &stack.matrix(s),
                    e,
                    self.a(slots),
                    cache.slots,
                    k,
                    copies,
                    count,
                )
                .map_err(err)?;
            }
        }
        let copied = input.copied.get();
        self.s.mixed_copy = copied;
        if self.group > 1 {
            let place = self.a(&self.s.group_mixed).skip::<u16>(at * t * n);
            gq.to_half(s, input.x, n, n, t, place).map_err(err)?;
        }
        self.mark("moe dense")
    }

    /// The pairs of `passes` passes from pass `first`, grouped by expert
    /// in chunks of `width`.
    fn sort_pairs(
        &self,
        w: &MoeWeights,
        first: usize,
        passes: usize,
        width: usize,
    ) -> Result<Chunks<'_>, Qwen4Error> {
        let moe = self.m.config.moe().expect("checked at load");
        let (e, k) = (moe.num_experts as usize, moe.experts_per_token as usize);
        let per_pass = self.t * k;
        let pairs = passes * per_pass;
        let gq = &self.k.gq;
        // Of a cache's slots, where the pass reads its experts from one.
        let (ids, e) = match self.cached(w) {
            Some(cache) => (self.a(&self.s.cache_ids), cache.slots),
            None => (self.a(&self.s.ids).skip::<i32>(first * per_pass), e),
        };
        let (sorted, chunks, nchunks) = (
            self.a(&self.s.sorted),
            self.a(&self.s.chunks),
            self.a(&self.s.nchunks),
        );
        if pairs >= GqKernels::SORT_BLOCKS_MIN_PAIRS {
            let work = self.a(&self.s.sort_work);
            gq.sort_blocks(
                self.stream,
                ids,
                pairs,
                e,
                width,
                sorted,
                chunks,
                nchunks,
                work,
            )
        } else {
            gq.sort(self.stream, ids, pairs, e, width, sorted, chunks, nchunks)
        }
        .map_err(err)
    }

    /// The routed experts' gate and up products for `passes` passes that
    /// have each run [`Self::ffn_route`], as one: their pairs sorted
    /// together, so that an expert's chunks are as full as the passes
    /// together make them, into `act`.
    pub(super) fn ffn_gate_up(
        &mut self,
        w: &MoeWeights,
        layer: usize,
        passes: usize,
    ) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let n = m.streams.hidden;
        let k = m.config.moe().expect("checked at load").experts_per_token as usize;
        let s = self.stream;
        let gq = &self.k.gq;
        let (mma, width) = self.expert_path(w);
        let chunks = self.sort_pairs(w, 0, passes, width)?;
        self.mark("moe dense")?;
        self.stage(w, [&w.gate, &w.up], layer, Half::First)?;
        let staging = m.staging.as_ref().filter(|_| self.stages(w));
        let staging = staging.map(|buffer| buffer.borrow());
        let [mut gate, mut up] = placed(staging.as_deref(), [&w.gate, &w.up], s);
        if let Some(cache) = self.cached(w) {
            gate.at = self.a(&cache.gate);
            up.at = self.a(&cache.up);
        }
        let (mixed, copy) = (self.a(&self.s.mixed), self.a(&self.s.qa));
        if mma {
            // binary16 in and out: the group's, or this pass's own copy.
            let x = if self.group > 1 {
                self.a(&self.s.group_mixed)
            } else {
                if self.s.mixed_copy != Copied::Half {
                    gq.to_half(s, mixed, n, n, t, copy).map_err(err)?;
                }
                copy
            };
            gq.experts_mma(s, Some(&gate), &up, x, n, k, &chunks, self.a(&self.s.act))
                .map_err(err)?;
        } else if passes > 1 {
            return Err(err(
                "a group's routed experts run on the wave matrix multiply, which does not \
                 decode this model's expert stacks",
            ));
        } else {
            if self.s.mixed_copy != Copied::Q8 {
                gq.quantize(s, mixed, n, n, t, copy).map_err(err)?;
            }
            gq.experts(s, Some(&gate), &up, copy, k, &chunks, self.a(&self.s.act))
                .map_err(err)?;
        }
        self.s.mixed_copy = Copied::Nothing;
        self.mark("moe experts")
    }

    /// The routed experts' down products for the `passes` passes from pass
    /// `first`, into `expert_out`: over the chunks [`Self::ffn_gate_up`]
    /// left when these are `all` of its passes, over a sort of their own
    /// otherwise.
    pub(super) fn ffn_down(
        &mut self,
        w: &MoeWeights,
        layer: usize,
        first: usize,
        passes: usize,
        all: bool,
    ) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let moe = m.config.moe().expect("checked at load");
        let (e, k) = (moe.num_experts as usize, moe.experts_per_token as usize);
        let pairs = passes * t * k;
        let inter = w.gate.rows;
        let s = self.stream;
        let gq = &self.k.gq;
        let (mma, width) = self.expert_path(w);
        let e = self.cached(w).map_or(e, |cache| cache.slots);
        let chunks = if all {
            gq.sorted(
                pairs,
                e,
                width,
                self.a(&self.s.sorted),
                self.a(&self.s.chunks),
                self.a(&self.s.nchunks),
            )
            .map_err(err)?
        } else {
            self.sort_pairs(w, first, passes, width)?
        };
        self.mark("moe dense")?;
        self.stage(w, [&w.down], layer, Half::Second)?;
        let staging = m.staging.as_ref().filter(|_| self.stages(w));
        let staging = staging.map(|buffer| buffer.borrow());
        let [mut down] = placed(staging.as_deref(), [&w.down], s);
        if let Some(cache) = self.cached(w) {
            down.at = self.a(&cache.down);
        }
        let out = self.a(&self.s.expert_out);
        if mma {
            // The gate and up products left binary16.
            let act = self.a(&self.s.act).skip::<u16>(first * t * k * inter);
            gq.experts_mma(s, None, &down, act, inter, 1, &chunks, out)
                .map_err(err)?;
        } else {
            let act = self.a(&self.s.act);
            let qb = self.a(&self.s.qb);
            gq.quantize(s, act, inter, inter, pairs, qb).map_err(err)?;
            gq.experts(s, None, &down, qb, 1, &chunks, out)
                .map_err(err)?;
        }
        self.mark("moe experts")
    }

    /// The mixture of pass `at` of a group, the `nth` of the passes the
    /// last [`Self::ffn_down`] ran: the shared expert's down projection
    /// and the weighted sum, into `block_out`.
    pub(super) fn ffn_out(
        &mut self,
        w: &MoeWeights,
        at: usize,
        nth: usize,
    ) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let n = m.streams.hidden;
        let k = m.config.moe().expect("checked at load").experts_per_token as usize;
        let pairs = t * k;
        let sh_inter = w.shared_gate.rows;
        let sh_act = self.a(&self.s.sh_gate).skip::<f32>(at * t * sh_inter);
        let qb = self.a(&self.s.qb);
        self.project(
            &w.shared_down,
            sh_act,
            sh_inter,
            t,
            qb,
            self.a(&self.s.shared),
        )?;
        self.k
            .gq
            .combine(
                self.stream,
                self.a(&self.s.expert_out).skip::<f32>(nth * pairs * n),
                self.a(&self.s.weights).skip::<f32>(at * pairs),
                Some(self.a(&self.s.shared)),
                Some(self.a(&self.s.sh_logit).skip::<f32>(at * t)),
                self.a(&self.s.block_out),
                t,
                n,
                k,
            )
            .map_err(err)?;
        self.mark("moe dense")
    }
}
