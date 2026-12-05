//! One pass's launches: the products every block shares, the walk over
//! the layers, and the stream mixers around each block.

use cudarc::driver::CudaSlice;
use llmcuda_backend::{Backend, DeviceAddress};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::qwen4::Streams;
use llmcuda_model::weights::Role;

use super::{
    Input, MMA_MIN_COLUMNS, MMA_MIN_ROWS, Mat, Mixer, MixerWeights, NO_LAYER, Qwen4Error,
    Qwen4Model, Qwen4State, Run, Scratch, addr, err,
};

impl Run<'_> {
    /// The end of a stage, when profiling.
    pub(super) fn mark(&mut self, label: &'static str) -> Result<(), Qwen4Error> {
        match self.profile.as_deref_mut() {
            Some(p) => p.mark(self.stream, label),
            None => Ok(()),
        }
    }

    pub(super) fn a<T: llmcuda_backend::Element>(&self, b: &CudaSlice<T>) -> DeviceAddress {
        addr(b, self.stream)
    }

    /// `dst[c] = w x[c]` for `ncols` columns of `x` (a column every `ldx`
    /// floats), `dst` a column every `w.rows`; quantizes `x` into `q8`
    /// first if the product reads it so.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        &self,
        w: &Mat,
        x: DeviceAddress,
        ldx: usize,
        ncols: usize,
        q8: DeviceAddress,
        dst: DeviceAddress,
    ) -> Result<(), Qwen4Error> {
        let input = Input::new(x, ldx, w.cols, q8);
        self.product(w, &input, ncols, dst)
    }

    /// `dst[c] = w x[c]`, by the product the shape calls for: the wave
    /// matrix multiply over the fp32 activations for a pass of
    /// [`MMA_MIN_COLUMNS`] or more against a matrix of at least
    /// [`MMA_MIN_ROWS`] rows, the float matrix-vector product for a float
    /// weight, and otherwise the integer vector dots over the input's q8_1
    /// copy, made on first need.
    pub(super) fn product(
        &self,
        w: &Mat,
        input: &Input,
        ncols: usize,
        dst: DeviceAddress,
    ) -> Result<(), Qwen4Error> {
        let m = w.matrix(self.stream);
        let gq = &self.k.gq;
        // SAFETY: every buffer is scratch sized for the widest pass and
        // every column count is this pass's, at most that; `w` is a whole
        // tensor of the file, its shape the loader's.
        unsafe {
            if w.is_float() {
                gq.matmul_float(
                    self.stream,
                    &m,
                    input.x,
                    input.ldx,
                    ncols,
                    dst,
                    w.rows,
                    false,
                )
                .map_err(err)
            } else if ncols >= MMA_MIN_COLUMNS && w.rows >= MMA_MIN_ROWS && gq.has_mma(&m) {
                gq.matmul_mma(
                    self.stream,
                    &m,
                    input.x,
                    input.ldx,
                    ncols,
                    dst,
                    w.rows,
                    false,
                )
                .map_err(err)
            } else {
                if !input.quantized.get() {
                    gq.quantize(self.stream, input.x, input.ldx, input.cols, ncols, input.q8)
                        .map_err(err)?;
                    input.quantized.set(true);
                }
                gq.matmul_q8(self.stream, &m, input.q8, ncols, dst, w.rows, false)
                    .map_err(err)
            }
        }
    }

    /// The passes of `tokens`, `self.t` positions each, from position
    /// `state.position`: one pass runs every layer in turn; a group of
    /// several runs each layer over every pass before the next layer. The
    /// arithmetic of a pass at a layer is the same either way, and so are
    /// the state each layer carries from one pass to the next (recurrence,
    /// caches, indexer keys, n-gram history), which a layer sees in pass
    /// order; what a group saves is the work done once a layer, as copying
    /// a host-memory layer's experts in. The logits are the last pass's.
    pub(super) fn forward(
        &mut self,
        state: &mut Qwen4State,
        tokens: &[u32],
        logits: &mut CudaSlice<f32>,
    ) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let group = tokens.len() / t;
        let base = state.position;
        self.s.host_positions.clear();
        for g in 0..group {
            let p = (base + g * t) as i32;
            self.s.host_positions.extend_from_slice(&[p, p]);
        }
        Cuda::copy_from_host(
            self.stream,
            &self.s.host_positions,
            &mut state.d_position,
            0,
        )
        .map_err(err)?;
        let d_position = addr(&state.d_position, self.stream);
        // Pass `g`'s residual in place, before its turn and again after.
        let swap = |s: &mut Scratch, g: usize| {
            if g > 0 {
                std::mem::swap(&mut s.residual, &mut s.group_residual[g - 1]);
            }
        };
        // A pass's rows asked for in one go: read in turn, a cold pass's
        // 512 rows fault in one at a time, a quarter of a second on this
        // host (the mapping's pages leave the working set after the load).
        // A step's single row gains nothing from it.
        if tokens.len() > 1 {
            let table = m
                .file
                .tensor_bytes(Role::TokenEmbedding.suffix())
                .ok_or_else(|| err("the token embedding is missing"))?;
            let row_bytes = Qwen4Model::row_bytes(m.embd_ty, m.streams.hidden);
            m.file.prefetch(
                tokens
                    .iter()
                    .map(|&r| &table[r as usize * row_bytes..][..row_bytes]),
            );
        }
        for g in 0..group {
            swap(self.s, g);
            self.embed(&tokens[g * t..(g + 1) * t])?;
            swap(self.s, g);
        }
        self.mark("embed")?;

        // The n-gram window looks back past a pass's start: for a later
        // pass of the group, at the end of the pass before it.
        let keep = m.engram.as_ref().map_or(0, |e| e.config.ngram as usize - 1);
        let (mut gdn_slot, mut attn_slot) = (0usize, 0usize);
        for layer in 0..m.config.num_layers {
            let l = layer as usize;
            for g in 0..group {
                self.pos = base + g * t;
                self.d_pos = d_position.element::<i32>(2 * g);
                if g > 0 && m.engram.as_ref().is_some_and(|e| e.config.layer == layer) {
                    state.recent.clear();
                    state.recent.extend_from_slice(&tokens[g * t - keep..g * t]);
                }
                swap(self.s, g);
                let ran = self.layer(state, &tokens[g * t..(g + 1) * t], l, gdn_slot, attn_slot);
                swap(self.s, g);
                ran?;
            }
            match m.layers[l] {
                Mixer::Gdn(_) => gdn_slot += 1,
                Mixer::Attn(_) => attn_slot += 1,
            }
        }

        // --- the head -----------------------------------------------------
        let last = group - 1;
        swap(self.s, last);
        let head = self.head(logits);
        swap(self.s, last);
        head
    }

    /// One pass's embedding, read from the file's mapping, into `residual`.
    fn embed(&mut self, tokens: &[u32]) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let g = m.streams;
        let n = g.hidden;
        let table = m
            .file
            .tensor_bytes(Role::TokenEmbedding.suffix())
            .ok_or_else(|| err("the token embedding is missing"))?;
        self.s.host_rows.clear();
        Qwen4Model::host_rows(table, m.embd_ty, n, tokens, &mut self.s.host_rows);
        Cuda::copy_from_host(self.stream, &self.s.host_rows, &mut self.s.embedding, 0)
            .map_err(err)?;
        // The residual starts as `streams` copies of the embedding: a combine
        // into zeros at weight `2 * sigmoid(0) = 1`.
        let unit = Streams { rank: 0, ..g };
        Cuda::zero(self.stream, &mut self.s.residual).map_err(err)?;
        self.k
            .q4
            .combine(
                self.stream,
                unit,
                &mut self.s.residual,
                &self.s.embedding,
                &self.s.zero_inject,
                t,
            )
            .map_err(err)
    }

    /// Layer `l` of one pass, on `residual`, at `self.pos`.
    fn layer(
        &mut self,
        state: &mut Qwen4State,
        tokens: &[u32],
        l: usize,
        gdn_slot: usize,
        attn_slot: usize,
    ) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        if let Some(e) = m.engram.as_ref().filter(|e| e.config.layer as usize == l) {
            self.engram(e, state, tokens)?;
            self.mark("engram")?;
        }
        self.mix(&m.mixers[l][0])?;
        (self.on)("hc_mixed", l, &self.s.mixed);
        self.mark("mixers")?;
        match &m.layers[l] {
            Mixer::Gdn(w) => {
                self.gdn(w, &mut state.gdn[gdn_slot])?;
                (self.on)("linear_attn_out", l, &self.s.block_out);
                self.mark("gdn out")?;
            }
            Mixer::Attn(w) => {
                self.attention(w, state, attn_slot)?;
                (self.on)("attn_output", l, &self.s.block_out);
                self.mark("attn out")?;
            }
        }
        self.k
            .q4
            .combine(
                self.stream,
                m.streams,
                &mut self.s.residual,
                &self.s.block_out,
                &self.s.bottleneck,
                t,
            )
            .map_err(err)?;
        (self.on)("hc_combine", l, &self.s.residual);
        self.mix(&m.mixers[l][1])?;
        (self.on)("hc_mixed", l, &self.s.mixed);
        self.mark("mixers")?;
        self.ffn(&m.moe[l], l)?;
        (self.on)("ffn_out", l, &self.s.block_out);
        self.k
            .q4
            .combine(
                self.stream,
                m.streams,
                &mut self.s.residual,
                &self.s.block_out,
                &self.s.bottleneck,
                t,
            )
            .map_err(err)?;
        (self.on)("hc_combine", l, &self.s.residual);
        (self.on)("l_last", l, &self.s.residual);
        Ok(())
    }

    /// The last position's logits from `residual`.
    fn head(&mut self, logits: &mut CudaSlice<f32>) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let n = m.streams.hidden;
        self.mark("mixers")?;
        self.mix(&m.head_mixer)?;
        (self.on)("result_norm", NO_LAYER, &self.s.mixed);
        let last = self.a(&self.s.mixed).element::<f32>((t - 1) * n);
        let q8 = self.a(&self.s.qa);
        self.project(&m.lm_head, last, n, 1, q8, addr(logits, self.stream))?;
        self.mark("head")
    }

    /// One stream mixer: the residual into `mixed`, and for a layer's mixer
    /// the injection weights into the tail of `bottleneck`'s rows, where the
    /// layer's combine reads them.
    fn mix(&mut self, w: &MixerWeights) -> Result<(), Qwen4Error> {
        let (t, g) = (self.t, self.m.streams);
        let wide = g.wide();
        self.k
            .q4
            .stream_norm(
                self.stream,
                g,
                &self.s.residual,
                &w.norm,
                &mut self.s.normalized,
                t,
                self.m.eps,
            )
            .map_err(err)?;
        let input = Input::new(self.a(&self.s.normalized), wide, wide, self.a(&self.s.qa));
        // The bottleneck and, for a layer's mixer, the injection weights
        // after it in each row: one product and one activation over both.
        let row = w.down.rows;
        self.product(&w.down, &input, t, self.a(&self.s.bottleneck))?;
        self.k
            .q4
            .mix_bottleneck(self.stream, g, &mut self.s.bottleneck, t, row)
            .map_err(err)?;
        let (bottleneck, qb) = (self.a(&self.s.bottleneck), self.a(&self.s.qb));
        self.project(&w.up, bottleneck, row, t, qb, self.a(&self.s.gate))?;
        self.k
            .q4
            .mix_gate(
                self.stream,
                g,
                &self.s.normalized,
                &self.s.gate,
                &mut self.s.mixed,
                t,
            )
            .map_err(err)?;
        Ok(())
    }
}
