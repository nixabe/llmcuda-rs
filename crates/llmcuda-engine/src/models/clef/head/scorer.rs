//! The head, and scoring one request.

use std::cell::Cell;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::decision::{DecisionKernels, RowFormat};
use llmcuda_cuda::kernels::lm_head::HeadTensor;
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::decision::{HeadWeights, OptionSpan, QuestionSpan};
use llmcuda_model::ModelConfig;
use tracing::debug;

use super::error::{DecisionHeadError, request_err};
use super::weights::{
    Alloc, Buf, DevLayer, DevLinear, DevNorm, DevSelfAttn, DevWeights, check_geometry,
};
use super::workspace::{
    ATTN_SPLIT_ROWS, DecisionLimits, META_QUESTIONS, SPLIT_SCRATCH, Workspace, meta_global_at,
    meta_len, meta_options_at, meta_tokens_at,
};

/// The head, resident on one device.
pub struct DecisionHead {
    pub(super) limits: DecisionLimits,
    pub(super) kernels: DecisionKernels,
    pub(super) hidden: usize,
    pub(super) width: usize,
    pub(super) ff: usize,
    pub(super) heads: usize,
    pub(super) routing_layers: usize,
    pub(super) eps: f32,
    pub(super) weights: DevWeights,
    pub(super) ws: Workspace,
    /// Host staging for [`Workspace::meta`], `meta_len` long.
    meta_host: Vec<i32>,
    /// Host staging for the scores, `max_options` long.
    scores_host: Vec<f32>,
    /// Bytes of resident weights.
    weight_bytes: usize,
    /// Bytes of every device allocation, weights included.
    device_bytes: usize,
}

impl DecisionHead {
    /// Build kernels, upload weights from `file`, and preallocate the
    /// workspace.
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        config: &ModelConfig,
        limits: DecisionLimits,
    ) -> Result<Self, DecisionHeadError> {
        let host = Self::host_weights(file, config)?;
        Self::from_weights(ctx, stream, &host, limits)
    }

    /// Build the head from weights already in the scalar reference's layout.
    /// [`Self::load`] is this after [`Self::host_weights`].
    pub fn from_weights(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        w: &HeadWeights,
        limits: DecisionLimits,
    ) -> Result<Self, DecisionHeadError> {
        check_geometry(w)?;
        if limits.max_positions == 0 || limits.max_questions == 0 || limits.max_options == 0 {
            return Err(request_err(format!("degenerate limits {limits:?}")));
        }
        if i32::try_from(limits.max_positions).is_err() {
            return Err(request_err("max_positions exceeds i32".to_string()));
        }
        let kernels = DecisionKernels::new(ctx)?;
        let (hidden, width) = (w.hidden, w.width);
        let ff = w.layers.first().map_or(width, |l| l.ffn_up.out);
        let head_dim = width / w.heads;
        let al = Alloc {
            stream,
            bytes: Cell::new(0),
        };

        let mut layers = Vec::with_capacity(w.layers.len());
        for l in &w.layers {
            let self_attn = match &l.self_attn {
                Some((norm, a)) => Some(DevSelfAttn {
                    norm: DevNorm::upload(&al, norm)?,
                    qkv: DevLinear::stacked(&al, &[&a.q, &a.k, &a.v])?,
                    o: DevLinear::single(&al, &a.o)?,
                }),
                None => None,
            };
            layers.push(DevLayer {
                self_attn,
                cross_norm: DevNorm::upload(&al, &l.cross_norm)?,
                cross_norm_kv: l
                    .cross_norm_kv
                    .as_ref()
                    .map(|n| DevNorm::upload(&al, n))
                    .transpose()?,
                cross_q: DevLinear::single(&al, &l.cross_attn.q)?,
                cross_kv: DevLinear::stacked(&al, &[&l.cross_attn.k, &l.cross_attn.v])?,
                cross_o: DevLinear::single(&al, &l.cross_attn.o)?,
                ffn_norm: DevNorm::upload(&al, &l.ffn_norm)?,
                ffn_up: DevLinear::single(&al, &l.ffn_up)?,
                ffn_down: DevLinear::single(&al, &l.ffn_down)?,
            });
        }
        let weights = DevWeights {
            hidden_norm: DevNorm::upload(&al, &w.hidden_norm)?,
            proj_memory: DevLinear::single(&al, &w.proj_memory)?,
            proj_questions: DevLinear::stacked(&al, &[&w.proj_question, &w.proj_option_question])?,
            proj_options: DevLinear::side_by_side(
                &al,
                &w.proj_option_context,
                &w.proj_option_lexical,
            )?,
            proj_global: DevLinear::single(&al, &w.proj_global)?,
            type_embd: Buf::upload(&al, &w.type_embd)?,
            layers,
            option_summary_norm: DevNorm::upload(&al, &w.option_summary_norm)?,
            field_norm: DevNorm::upload(&al, &w.field_norm)?,
            option_norm: DevNorm::upload(&al, &w.option_norm)?,
            scorer: DevLinear::single(&al, &w.scorer)?,
            scorer_out: Buf::upload(&al, &w.scorer_out.weight)?,
            scorer_out_bias: w.scorer_out.bias.as_ref().map_or(0.0, |b| b[0]),
            scales: w.scales,
        };
        let weight_bytes = al.bytes.get();

        let DecisionLimits {
            max_positions: p,
            max_questions: nq,
            max_options: no,
        } = limits;
        let rows = nq.max(no);
        let meta_len = meta_len(limits);
        let meta = Cuda::alloc_zeros::<i32>(stream, meta_len)?;
        al.add(4 * meta_len);
        let meta_ptr = Cuda::address(&meta, stream).raw();
        let scores = Cuda::alloc_zeros::<f32>(stream, no)?;
        al.add(4 * no);
        let scores_ptr = Cuda::address(&scores, stream).raw();
        let attn_capacity =
            DecisionKernels::attention_scratch(ATTN_SPLIT_ROWS, w.heads, head_dim, 1);
        let ws = Workspace {
            meta,
            meta_ptr,
            hstats: Buf::zeros(&al, 2 * p)?,
            memory: Buf::zeros(&al, p * width)?,
            mstats: Buf::zeros(&al, 2 * p)?,
            kv: Buf::zeros(&al, p * 2 * width)?,
            qmean: Buf::zeros(&al, nq * hidden)?,
            optin: Buf::zeros(&al, no * 2 * hidden)?,
            global: Buf::zeros(&al, hidden)?,
            opts: Buf::zeros(&al, no * width)?,
            rstats: Buf::zeros(&al, 2 * rows)?,
            qbuf: Buf::zeros(&al, (no * width).max(nq * 3 * width))?,
            attn: Buf::zeros(&al, rows * width)?,
            up: Buf::zeros(&al, rows * ff.max(4 * width))?,
            qproj: Buf::zeros(&al, nq * 2 * width)?,
            gproj: Buf::zeros(&al, width)?,
            fields: Buf::zeros(&al, nq * width)?,
            fieldn: Buf::zeros(&al, nq * width)?,
            optn: Buf::zeros(&al, no * width)?,
            scorer_h: Buf::zeros(&al, no * width)?,
            weights: Buf::zeros(&al, no)?,
            aux: Buf::zeros(&al, 2 * no)?,
            scores,
            scores_ptr,
            split: Buf::zeros(&al, SPLIT_SCRATCH)?,
            split_capacity: SPLIT_SCRATCH,
            attn_part: Buf::zeros(&al, attn_capacity)?,
            attn_capacity,
        };
        let device_bytes = al.bytes.get();
        let mib = |b: usize| b as f64 / (1 << 20) as f64;
        debug!(
            max_positions = p,
            max_questions = nq,
            max_options = no,
            weights_mib = mib(weight_bytes),
            workspace_mib = mib(device_bytes - weight_bytes),
            "decision head resident"
        );
        Ok(Self {
            limits,
            kernels,
            hidden,
            width,
            ff,
            heads: w.heads,
            routing_layers: w.routing_layers,
            eps: w.eps,
            weights,
            ws,
            meta_host: vec![0; meta_len],
            scores_host: vec![0.0; no],
            weight_bytes,
            device_bytes,
        })
    }

    /// The bounds this head was built for.
    pub fn limits(&self) -> DecisionLimits {
        self.limits
    }

    /// Device bytes this head holds: `(weights, weights + workspace)`. Fixed
    /// at load; the f32 weights do not depend on the limits.
    pub fn device_bytes(&self) -> (usize, usize) {
        (self.weight_bytes, self.device_bytes)
    }

    /// Score every option. `hidden` is `[positions][hidden]` f32; `tokens`
    /// are the prompt's ids (the lexical vectors gather their output rows
    /// from `lm_head`). `scores` is cleared and filled with one value per
    /// option, in `options` order.
    ///
    /// Queues the whole head on `stream` and synchronizes it before
    /// returning; allocates nothing on the device or, given a `scores` with
    /// capacity for every option, on the host.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        stream: &Arc<CudaStream>,
        hidden: &CudaSlice<f32>,
        positions: usize,
        tokens: &[i32],
        questions: &[QuestionSpan],
        options: &[OptionSpan],
        lm_head: HeadTensor<'_>,
        scores: &mut Vec<f32>,
    ) -> Result<(), DecisionHeadError> {
        scores.clear();
        let fmt = self.validate(hidden, positions, tokens, questions, options, &lm_head)?;
        self.stage(positions, tokens, questions, options);
        let used = meta_tokens_at(self.limits) + positions;
        Cuda::copy_from_host(stream, &self.meta_host[..used], &mut self.ws.meta, 0)?;
        // Both are read on `stream` only; a writer on another stream is the
        // caller's to order after this head.
        let hidden_ptr = Cuda::address(hidden, stream).raw();
        let table_ptr = Cuda::address(lm_head.bytes, stream).raw();
        self.run(
            stream,
            hidden_ptr,
            table_ptr,
            fmt,
            positions,
            questions.len(),
            options.len(),
        )?;
        let no = options.len();
        Cuda::copy_to_host(stream, &self.ws.scores, 0, &mut self.scores_host[..no])?;
        Cuda::synchronize(stream)?;
        scores.extend_from_slice(&self.scores_host[..no]);
        Ok(())
    }

    /// Copy the memory projection (`[positions][width]`) of the last
    /// [`Self::forward`] back to the host. Diagnostic: allocates, and is not
    /// for the serving path.
    pub fn read_memory(
        &self,
        stream: &Arc<CudaStream>,
        positions: usize,
    ) -> Result<Vec<f32>, DecisionHeadError> {
        if positions > self.limits.max_positions {
            return Err(request_err(format!(
                "{positions} positions, limit {}",
                self.limits.max_positions
            )));
        }
        let n = positions * self.width;
        let mut out = vec![0.0; n];
        Cuda::copy_to_host(stream, &self.ws.memory.slice, 0, &mut out)?;
        Cuda::synchronize(stream)?;
        Ok(out)
    }

    fn validate(
        &self,
        hidden: &CudaSlice<f32>,
        positions: usize,
        tokens: &[i32],
        questions: &[QuestionSpan],
        options: &[OptionSpan],
        lm_head: &HeadTensor<'_>,
    ) -> Result<RowFormat, DecisionHeadError> {
        let l = self.limits;
        if positions == 0 || positions != tokens.len() || positions > l.max_positions {
            return Err(request_err(format!(
                "{positions} positions for {} tokens, limit {}",
                tokens.len(),
                l.max_positions
            )));
        }
        if hidden.len() < positions * self.hidden {
            return Err(request_err(format!(
                "hidden state holds {} floats, {positions} positions need {}",
                hidden.len(),
                positions * self.hidden
            )));
        }
        if questions.is_empty() || questions.len() > l.max_questions {
            return Err(request_err(format!(
                "{} questions, limit 1..={}",
                questions.len(),
                l.max_questions
            )));
        }
        if options.is_empty() || options.len() > l.max_options {
            return Err(request_err(format!(
                "{} options, limit 1..={}",
                options.len(),
                l.max_options
            )));
        }
        let fmt = RowFormat::from_head(lm_head.format);
        let row_bytes = fmt.row_bytes(self.hidden).ok_or_else(|| {
            request_err(format!(
                "a {}-wide output row is not whole {fmt:?} blocks",
                self.hidden
            ))
        })?;
        let vocab = lm_head.bytes.len() / row_bytes;
        let in_range = |start: usize, end: usize| start < end && end <= positions;
        for (i, q) in questions.iter().enumerate() {
            if !in_range(q.start, q.end) {
                return Err(request_err(format!(
                    "question {i} spans [{}, {}) of a {positions}-token prompt",
                    q.start, q.end
                )));
            }
        }
        for (i, o) in options.iter().enumerate() {
            if o.question >= questions.len() || !in_range(o.start, o.end) {
                return Err(request_err(format!(
                    "option {i} (question {}) spans [{}, {}) of a {positions}-token prompt",
                    o.question, o.start, o.end
                )));
            }
            if let Some(&t) = tokens[o.start..o.end]
                .iter()
                .find(|&&t| t < 0 || t as usize >= vocab)
            {
                return Err(request_err(format!(
                    "option {i} holds token {t}, outside the {vocab}-row output embedding"
                )));
            }
        }
        // Every question needs an option: the reference has no defined
        // output for an empty softmax. Checked without a set: questions are
        // few and this is O(questions * options) integer compares at most.
        for qi in 0..questions.len() {
            if !options.iter().any(|o| o.question == qi) {
                return Err(request_err(format!("question {qi} has no options")));
            }
        }
        Ok(fmt)
    }

    /// Pack spans and tokens into the host staging buffer.
    fn stage(
        &mut self,
        positions: usize,
        tokens: &[i32],
        questions: &[QuestionSpan],
        options: &[OptionSpan],
    ) {
        let l = self.limits;
        let m = &mut self.meta_host;
        for (i, q) in questions.iter().enumerate() {
            let at = META_QUESTIONS + 3 * i;
            m[at] = q.start as i32;
            m[at + 1] = q.end as i32;
            m[at + 2] = q.kind as i32;
        }
        let o_at = meta_options_at(l);
        for (i, o) in options.iter().enumerate() {
            let at = o_at + 3 * i;
            m[at] = o.start as i32;
            m[at + 1] = o.end as i32;
            m[at + 2] = o.question as i32;
        }
        let g_at = meta_global_at(l);
        m[g_at] = positions as i32 - 1;
        m[g_at + 1] = positions as i32;
        let t_at = meta_tokens_at(l);
        m[t_at..t_at + positions].copy_from_slice(tokens);
    }
}
