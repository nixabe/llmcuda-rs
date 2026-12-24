//! One pass's launches: the products every block shares, the walk over
//! the layers, and the stream mixers around each block.

use llmcuda_backend::Backend;
use llmcuda_hip::Hip;
use llmcuda_hip::HipBuffer;
use llmcuda_hip::kernels::gq::{Activations, Injection, MMA_ROWS, Span};
use llmcuda_hip::kernels::qwen4::Streams;
use llmcuda_model::weights::Role;

use super::{
    Copied, DOWN_PASSES, Input, Logits, MMA_MIN_COLUMNS, MMA_MIN_ROWS, Mat, Mixer, MixerWeights,
    NO_LAYER, Qwen4Error, Qwen4Model, Qwen4State, Run, Scratch, err,
};

impl Run<'_> {
    /// The end of a stage, when profiling.
    pub(super) fn mark(&self, label: &'static str) -> Result<(), Qwen4Error> {
        match self.profile {
            Some(p) => p.mark(self.stream, label).map_err(err),
            None => Ok(()),
        }
    }

    /// All of `b`, for a launch: borrowed from the buffer, not from the
    /// run, so that a launch can read one of the scratch's buffers while a
    /// shared kernel is handed another to write.
    pub(super) fn a<'b, T: llmcuda_backend::Element>(&self, b: &'b HipBuffer<T>) -> Span<'b> {
        Span::of(b, self.stream)
    }

    /// `dst[c] = w x[c]` for `ncols` columns of `x` (a column every `ldx`
    /// floats), `dst` a column every `w.rows`; quantizes `x` into `q8`
    /// first if the product reads it so.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        &self,
        w: &Mat,
        x: Span<'_>,
        ldx: usize,
        ncols: usize,
        q8: Span<'_>,
        dst: Span<'_>,
    ) -> Result<(), Qwen4Error> {
        let input = Input::new(x, ldx, w.cols, q8);
        self.product(w, &input, ncols, dst)
    }

    /// Whether [`Self::product`] of `ncols` columns against `w` reads its
    /// input's q8_1 copy.
    fn reads_q8(&self, w: &Mat, ncols: usize) -> bool {
        !w.is_float()
            && !(ncols >= MMA_MIN_COLUMNS
                && w.rows >= MMA_MIN_ROWS
                && self.k.gq.has_mma(&w.matrix(self.stream)))
    }

    /// `dst[c] = w x[c]`, by the product the shape calls for: the wave
    /// matrix multiply over the input's binary16 copy for a pass of
    /// [`MMA_MIN_COLUMNS`] or more against a matrix of at least
    /// [`MMA_MIN_ROWS`] rows, the float matrix-vector product for a float
    /// weight, and otherwise the integer vector dots over the input's q8_1
    /// copy, made on first need.
    pub(super) fn product(
        &self,
        w: &Mat,
        input: &Input<'_>,
        ncols: usize,
        dst: Span<'_>,
    ) -> Result<(), Qwen4Error> {
        let m = w.matrix(self.stream);
        let gq = &self.k.gq;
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
        } else if !self.reads_q8(w, ncols) {
            if w.rows <= MMA_ROWS && input.copied.get() != Copied::Half {
                // One block of rows reads the input once: nothing to save
                // by rounding it in a pass of its own.
                let x = Activations::F32 {
                    x: input.x,
                    stride: input.ldx,
                };
                return gq
                    .matmul_mma(self.stream, &m, x, ncols, dst, w.rows, false)
                    .map_err(err);
            }
            if input.copied.get() != Copied::Half {
                gq.to_half(
                    self.stream,
                    input.x,
                    input.ldx,
                    input.cols,
                    ncols,
                    input.copy,
                )
                .map_err(err)?;
                input.copied.set(Copied::Half);
            }
            let x = Activations::Half(input.copy);
            gq.matmul_mma(self.stream, &m, x, ncols, dst, w.rows, false)
                .map_err(err)
        } else {
            if input.copied.get() != Copied::Q8 {
                gq.quantize(
                    self.stream,
                    input.x,
                    input.ldx,
                    input.cols,
                    ncols,
                    input.copy,
                )
                .map_err(err)?;
                input.copied.set(Copied::Q8);
            }
            gq.matmul_q8(self.stream, &m, input.copy, ncols, dst, w.rows, false)
                .map_err(err)
        }
    }

    /// The passes of `tokens`, `self.t` positions each, from position
    /// `state.position`: one pass runs every layer in turn; a group of
    /// several runs each layer over every pass before the next layer. The
    /// arithmetic of a pass at a layer is the same either way, and so are
    /// the state each layer carries from one pass to the next (recurrence,
    /// caches, indexer keys, n-gram history), which a layer sees in pass
    /// order; what a group saves is the work done once a layer: its
    /// passes' routed experts run together (`ffn.rs`), and a host-memory
    /// layer's experts are copied in once. [`Logits::Last`] are the last
    /// pass's, into `out`.
    ///
    /// With [`Logits::Nothing`] the head is not run, nor of the last layer
    /// anything but what the sequence keeps ([`Self::layer_block`]).
    pub(super) fn forward(
        &mut self,
        state: &mut Qwen4State,
        tokens: &[u32],
        out: &mut HipBuffer<f32>,
        logits: Logits,
    ) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let group = tokens.len() / t;
        let base = state.position;
        self.s.host_positions.clear();
        for g in 0..group {
            let p = (base + g * t) as i32;
            self.s.host_positions.extend_from_slice(&[p, p]);
        }
        Hip::copy_from_host(
            self.stream,
            &self.s.host_positions,
            &mut state.d_position,
            0,
        )
        .map_err(err)?;
        if let Some(images) = state.images.as_mut() {
            images.place(self.stream, base, t, group, m.indexer.block)?;
        }
        self.group = group;
        // Pass `g`'s residual in place, and the injection weights its
        // second mixer leaves its layer's last combine, before its turn
        // and again after.
        let swap = |s: &mut Scratch, g: usize| {
            if g > 0 {
                std::mem::swap(&mut s.residual, &mut s.group_residual[g - 1]);
                std::mem::swap(&mut s.bottleneck, &mut s.group_bottleneck[g - 1]);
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
            self.embed(state, &tokens[g * t..(g + 1) * t], base + g * t)?;
            swap(self.s, g);
        }
        self.mark("embed")?;

        // The n-gram window looks back past a pass's start: for a later
        // pass of the group, at the end of the pass before it.
        let keep = m.engram.as_ref().map_or(0, |e| e.config.ngram as usize - 1);
        // The residual the last layer leaves is the head's, and a live MTP
        // block's, which is given it for every row. A layer a drafter taps
        // runs whole too, though its tap is taken before its block. One
        // answer for all of a group: its passes' routed experts are one
        // product.
        let last_layer = m.config.num_layers as usize - 1;
        let output_read = logits != Logits::Nothing || state.mtp_live() || m.taps_layer(last_layer);
        let (mut gdn_slot, mut attn_slot) = (0usize, 0usize);
        for layer in 0..m.config.num_layers {
            let l = layer as usize;
            let state_only = l == last_layer && !output_read;
            // Every pass up to its routing, then the routed experts of the
            // passes together, then every pass's mixture.
            for g in 0..group {
                self.pos = base + g * t;
                self.pass = g;
                if g > 0 && m.engram.as_ref().is_some_and(|e| e.config.layer == layer) {
                    state.recent.clear();
                    state.recent.extend_from_slice(&tokens[g * t - keep..g * t]);
                }
                swap(self.s, g);
                let piece = &tokens[g * t..(g + 1) * t];
                let ran = if state_only {
                    self.layer_block(state, piece, l, gdn_slot, attn_slot, false)
                } else {
                    self.layer_first(state, piece, l, gdn_slot, attn_slot, g)
                };
                swap(self.s, g);
                ran?;
            }
            if state_only {
                break;
            }
            self.ffn_gate_up(&m.moe[l], l, group)?;
            for first in (0..group).step_by(DOWN_PASSES) {
                let passes = DOWN_PASSES.min(group - first);
                self.ffn_down(&m.moe[l], l, first, passes, passes == group)?;
                for g in first..first + passes {
                    self.pos = base + g * t;
                    self.pass = g;
                    swap(self.s, g);
                    let ran = self.layer_second(l, g, g - first);
                    swap(self.s, g);
                    ran?;
                }
            }
            match m.layers[l] {
                Mixer::Gdn(_) => gdn_slot += 1,
                Mixer::Attn(_) => attn_slot += 1,
            }
        }

        // --- the head -----------------------------------------------------
        if logits == Logits::Nothing {
            // The end of the last layer's combine, which the head marks.
            self.mark("mixers")?;
        } else {
            let last = group - 1;
            swap(self.s, last);
            // A window's rows are all projected after this (`head_rows`),
            // its last among them.
            let head = self.head((logits == Logits::Last).then_some(out));
            swap(self.s, last);
            head?;
        }

        // --- the MTP block, given what the trunk has just kept --------------
        if logits != Logits::EveryRow && state.mtp_live() {
            for g in 0..group {
                self.pass = g;
                swap(self.s, g);
                let caught = self.mtp_catch_up(state, &tokens[g * t..(g + 1) * t], base + g * t);
                swap(self.s, g);
                caught?;
            }
        }
        Ok(())
    }

    /// One pass's embedding into `residual`: a token's row read from the
    /// file's mapping, an image position's from the sequence's image rows.
    /// The pass starts at position `at`.
    fn embed(&mut self, state: &Qwen4State, tokens: &[u32], at: usize) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let g = m.streams;
        let n = g.hidden;
        let table = m
            .file
            .tensor_bytes(Role::TokenEmbedding.suffix())
            .ok_or_else(|| err("the token embedding is missing"))?;
        self.s.host_rows.clear();
        Qwen4Model::host_rows(table, m.embd_ty, n, tokens, &mut self.s.host_rows);
        Hip::copy_from_host(self.stream, &self.s.host_rows, &mut self.s.embedding, 0)
            .map_err(err)?;
        if let Some(images) = &state.images {
            images.inject(self.stream, &mut self.s.embedding, at, t, n)?;
        }
        // The residual starts as `streams` copies of the embedding: a combine
        // into zeros at weight `2 * sigmoid(0) = 1`.
        let unit = Streams { rank: 0, ..g };
        Hip::zero(self.stream, &mut self.s.residual).map_err(err)?;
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
    pub(super) fn layer(
        &mut self,
        state: &mut Qwen4State,
        tokens: &[u32],
        l: usize,
        gdn_slot: usize,
        attn_slot: usize,
    ) -> Result<(), Qwen4Error> {
        self.layer_first(state, tokens, l, gdn_slot, attn_slot, 0)?;
        self.ffn_gate_up(&self.m.moe[l], l, 1)?;
        self.ffn_down(&self.m.moe[l], l, 0, 1, true)?;
        self.layer_second(l, 0, 0)
    }

    /// Layer `l` up to its routed experts: the mixers, the block, and the
    /// feed-forward's routing, as pass `at` of the passes whose experts
    /// run together.
    fn layer_first(
        &mut self,
        state: &mut Qwen4State,
        tokens: &[u32],
        l: usize,
        gdn_slot: usize,
        attn_slot: usize,
        at: usize,
    ) -> Result<(), Qwen4Error> {
        let m = self.m;
        self.layer_block(state, tokens, l, gdn_slot, attn_slot, true)?;
        // The block's output into the residual, in the launch that
        // normalizes it for the second mixer.
        self.mix(&m.mixers[l][1], true)?;
        (self.on)("hc_combine", l, &self.s.residual);
        (self.on)("hc_mixed", l, &self.s.mixed);
        self.mark("mixers")?;
        self.ffn_route(&m.moe[l], at)
    }

    /// Layer `l` up to its block's output: the n-gram embedding where it is
    /// this layer's, the first mixer, a drafter's tap, and the block.
    ///
    /// Without `output` nothing past the block will read this layer, and it
    /// is run for what the sequence keeps: the first mixer still, whose
    /// `mixed` rows are what every projection of the block reads, and of an
    /// attention block its cache rows and its indexer's keys
    /// ([`Self::attention`]). A Gated DeltaNet block runs whole: only its
    /// output norm and projection could go, and the model's last layer is
    /// an attention layer.
    fn layer_block(
        &mut self,
        state: &mut Qwen4State,
        tokens: &[u32],
        l: usize,
        gdn_slot: usize,
        attn_slot: usize,
        output: bool,
    ) -> Result<(), Qwen4Error> {
        let m = self.m;
        if let Some(e) = m.engram.as_ref().filter(|e| e.config.layer as usize == l) {
            self.engram(e, state, tokens)?;
            self.mark("engram")?;
        }
        self.mix(&m.mixers[l][0], false)?;
        (self.on)("hc_mixed", l, &self.s.mixed);
        self.mark("mixers")?;
        // A drafter's tap is these rows: what the layer's block reads.
        self.tap(l)?;
        match &m.layers[l] {
            Mixer::Gdn(w) => {
                self.gdn(w, &mut state.gdn[gdn_slot])?;
                (self.on)("linear_attn_out", l, &self.s.block_out);
                self.mark("gdn out")?;
            }
            Mixer::Attn(w) => {
                self.attention(w, state, attn_slot, output)?;
                if output {
                    (self.on)("attn_output", l, &self.s.block_out);
                    self.mark("attn out")?;
                }
            }
        }
        Ok(())
    }

    /// The rest of layer `l` after its routed experts: the mixture, into
    /// the residual. Pass `at` of the passes routed together, the `nth` of
    /// those whose down products ran last.
    fn layer_second(&mut self, l: usize, at: usize, nth: usize) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        self.ffn_out(&m.moe[l], at, nth)?;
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

    /// The head's mixer over `residual`, and with `logits` the last
    /// position's logits.
    fn head(&mut self, logits: Option<&mut HipBuffer<f32>>) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let n = m.streams.hidden;
        self.mark("mixers")?;
        self.mix(&m.head_mixer, false)?;
        (self.on)("result_norm", NO_LAYER, &self.s.mixed);
        if let Some(logits) = logits {
            let last = self.a(&self.s.mixed).skip::<f32>((t - 1) * n);
            let q8 = self.a(&self.s.qa);
            self.project(&m.lm_head, last, n, 1, q8, self.a(logits))?;
        }
        self.mark("head")
    }

    /// One stream mixer: the residual into `mixed`, and for a layer's mixer
    /// the injection weights into the tail of `bottleneck`'s rows, where the
    /// layer's combine reads them. With `combine`, the layer's first
    /// combine before it: the residual gains `block_out` by the injection
    /// weights the previous mixer left in `bottleneck`.
    ///
    /// The steps around the two products run several to a launch
    /// (`GqKernels::mix_in`, `mix_bottleneck_q8`), the arithmetic that of
    /// the launches they stand in for.
    pub(super) fn mix(&mut self, w: &MixerWeights, combine: bool) -> Result<(), Qwen4Error> {
        let (t, g) = (self.t, self.m.streams);
        let wide = g.wide();
        let gq = &self.k.gq;
        let row = w.down.rows;
        let (normalized, qa) = (self.a(&self.s.normalized), self.a(&self.s.qa));
        let bottleneck = self.a(&self.s.bottleneck);
        let down_q8 = self.reads_q8(&w.down, t);
        gq.mix_in(
            self.stream,
            self.a(&self.s.residual),
            combine.then(|| Injection {
                output: self.a(&self.s.block_out),
                weights: bottleneck,
                stride: g.bottleneck_row(),
                offset: g.rank,
            }),
            self.a(&w.norm),
            normalized,
            down_q8.then_some(qa),
            t,
            (g.hidden, g.streams),
            self.m.eps,
        )
        .map_err(err)?;
        let input = Input::new(normalized, wide, wide, qa);
        if down_q8 {
            input.copied.set(Copied::Q8);
        }
        // The bottleneck and, for a layer's mixer, the injection weights
        // after it in each row: one product and one activation over both.
        self.product(&w.down, &input, t, bottleneck)?;
        let up_q8 = self.reads_q8(&w.up, t) && w.up.cols == g.rank;
        if up_q8 {
            gq.mix_bottleneck_q8(
                self.stream,
                bottleneck,
                self.a(&self.s.qb),
                t,
                (row, g.rank),
                1.0 / g.streams as f32,
            )
            .map_err(err)?;
        } else {
            self.k
                .q4
                .mix_bottleneck(self.stream, g, &mut self.s.bottleneck, t, row)
                .map_err(err)?;
        }
        let up = Input::new(
            self.a(&self.s.bottleneck),
            row,
            w.up.cols,
            self.a(&self.s.qb),
        );
        if up_q8 {
            up.copied.set(Copied::Q8);
        }
        self.product(&w.up, &up, t, self.a(&self.s.gate))?;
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
