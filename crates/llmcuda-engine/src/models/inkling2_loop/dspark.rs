//! The DSpark drafter for Inkling 2: block in-fill speculative drafting
//! with a recurrent Markov head.
//!
//! `llmcuda_model::dspark` owns the shape and names the upstream this
//! follows; this module owns execution. Two operations:
//!
//! - [`DSpark::inject`]: rows of the target's hidden-state taps become
//!   context keys and values in a sequence's [`DSparkContext`], a layer at
//!   a time — mix the taps, normalize, project, norm and rotate the keys.
//!   It also keeps the Markov head's own mix of the last row.
//! - [`DSpark::draft`]: `[last token, mask x n]` through the drafter's
//!   layers over that context, the target's own output head, and the
//!   Markov head chained along the block, each position's token chosen
//!   greedily from logits biased by the token chosen before it.
//!
//! Drafts are proposals: the target verifies each in its own step, so
//! nothing here can change what is emitted, only how many of its rows a
//! step keeps.
//!
//! The GEMMs are the target's fp16 tensor-core GEMM over the drafter's
//! Q8_0 and bf16 matrices, the attention is the generic decode kernel at
//! the drafter's geometry (as `crate::drafting::dflash` uses it: a block's rows
//! appended to the cache, then one call a row over the keys through the
//! block's end), and the glue is `llmcuda_cuda::kernels::dspark`.
//!
//! # Context windows
//!
//! A sliding layer's block reads the `window - 1` positions before it, so
//! its cache keeps that many and a margin, sliding along as the sequence
//! grows. The full-attention layer reads everything, 4 KiB a position;
//! [`DSpark::new_context`] bounds it to the most recent `full_keep`
//! positions when the caller asks, which truncates what that layer sees
//! and nothing else.

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_cuda::kernels::attention::{AttentionKernels, AttnDecodeScratch};
use llmcuda_cuda::kernels::dspark::DSparkKernels;
use llmcuda_cuda::kernels::q8_repack::Q8Repack;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::DSparkConfig;

use super::{InklingModel, InklingPass, Loader, Matrix, Res, bad};
use crate::viewslice::subslice;

struct Layer {
    attn_norm: CudaSlice<f32>,
    wq: Matrix,
    wk: Matrix,
    wv: Matrix,
    wo: Matrix,
    wk_ctx: Matrix,
    wv_ctx: Matrix,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    k_ctx_norm: CudaSlice<f32>,
    ctx_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

/// One drafter layer's keys and values over a run of positions.
struct Window {
    k: CudaSlice<u16>,
    v: CudaSlice<u16>,
    /// Positions the buffers hold.
    cap: usize,
    /// Positions kept behind a write when the buffers slide.
    keep: usize,
    /// The position of row 0.
    base: usize,
    /// Whether a block reads only `keep` positions behind it.
    sliding: bool,
}

impl Window {
    /// Room for rows `[pos, pos + rows)`: when they would not fit, the
    /// `keep` rows before `pos` move to the front and everything older is
    /// dropped.
    fn make_room(&mut self, stream: &Arc<CudaStream>, pos: usize, rows: usize, kv: usize) -> Res {
        let rel = pos
            .checked_sub(self.base)
            .ok_or_else(|| bad("a drafter cache write behind its window"))?;
        if rel + rows <= self.cap {
            return Ok(());
        }
        let keep = self.keep.min(rel);
        let shift = rel - keep;
        if shift == 0 || keep + rows > self.cap {
            return Err(bad("a drafter cache is too small for its window"));
        }
        // Front to back in pieces no longer than the distance moved, so no
        // copy overlaps itself.
        let mut moved = 0;
        while moved < keep {
            let piece = shift.min(keep - moved);
            for buf in [&self.k, &self.v] {
                // SAFETY: both ranges are inside the buffer and disjoint.
                let src = unsafe { subslice(stream, buf, (shift + moved) * kv, piece * kv) };
                let mut dst = unsafe { subslice(stream, buf, moved * kv, piece * kv) };
                Cuda::copy_all(stream, &*src, &mut *dst)?;
            }
            moved += piece;
        }
        self.base += shift;
        Ok(())
    }
}

/// One sequence's drafter state: a cache a drafter layer, and the Markov
/// head's context row.
pub struct DSparkContext {
    layers: Vec<Window>,
    f_rnn: CudaSlice<f32>,
    /// Positions `[start, end)` hold injected context.
    start: usize,
    end: usize,
    /// One past the position `f_rnn` was made from: `end`, but after a
    /// [`Self::rewind`].
    rnn_end: usize,
}

impl DSparkContext {
    /// One past the last injected position.
    pub fn end(&self) -> usize {
        self.end
    }

    /// Forget everything and expect context from `position` on: what a
    /// sequence restored from a snapshot does, whose earlier positions no
    /// pass of this sequence computed.
    pub fn restart(&mut self, position: usize) {
        for w in &mut self.layers {
            w.base = position;
        }
        self.start = position;
        self.end = position;
        self.rnn_end = position;
    }

    /// Go back to `position`, keeping the context before it: for a sequence
    /// that begins as the one this context was last given did, up to there.
    /// False, and nothing changed, when the context does not hold the
    /// positions before `position` — it never reached it, or a layer's
    /// window has slid past it. A layer whose window has slid part of the
    /// way reads what it still holds.
    ///
    /// The Markov head's row is the last position's and is not kept a
    /// position, so nothing is drafted until the next injection.
    pub fn rewind(&mut self, position: usize) -> bool {
        if position <= self.start
            || position > self.end
            || self.layers.iter().any(|w| w.base >= position)
        {
            return false;
        }
        self.end = position;
        true
    }

    /// Whether the buffers are the ones [`DSpark::new_context`] would make
    /// for `positions`.
    fn fits(&self, shapes: impl Iterator<Item = (usize, usize)>) -> bool {
        let mut layers = self.layers.iter();
        let same = shapes
            .zip(layers.by_ref())
            .all(|((cap, keep), w)| w.cap == cap && w.keep == keep);
        same && layers.next().is_none()
    }

    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|w| (w.k.len() + w.v.len()) * 2)
            .sum::<usize>()
            + self.f_rnn.len() * 4
    }
}

/// The drafter on one device: weights, kernels and step scratch, shared by
/// every sequence.
pub struct DSpark {
    config: DSparkConfig,
    kernels: DSparkKernels,
    attn: AttentionKernels,
    dec: AttnDecodeScratch,
    layers: Vec<Layer>,
    tok_norm: CudaSlice<f32>,
    output_norm: CudaSlice<f32>,
    /// `[block - 1][n]`: the input of masked slot `k + 1` is row `k`.
    mask_embd: CudaSlice<f32>,
    /// `[layers + 1][taps]`: a mix a layer, then the Markov head's.
    mixes: CudaSlice<f32>,
    markov_ctx_norm: CudaSlice<f32>,
    /// bf16, `[vocab][rank]`.
    w1: CudaSlice<u16>,
    w2: Matrix,
    w2_bias: CudaSlice<f32>,
    joint: Matrix,
    joint_bias: CudaSlice<f32>,
    bytes: usize,
    /// Positions of the full-attention layers a context keeps, when
    /// bounded.
    full_keep: Option<usize>,

    /// Rows one injection takes at most.
    max_rows: usize,
    mixed: CudaSlice<f32>,
    ctx_normed: CudaSlice<f32>,
    ctx_k: CudaSlice<f32>,
    ctx_k_normed: CudaSlice<f32>,
    ctx_k_roped: CudaSlice<f32>,
    ctx_v: CudaSlice<f32>,
    /// Every GEMM's input, rounded to binary16.
    half: CudaSlice<u16>,

    d_id: CudaSlice<i32>,
    anchor: CudaSlice<f32>,
    host_embd: Vec<f32>,
    x: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    q: CudaSlice<f32>,
    q_normed: CudaSlice<f32>,
    q_roped: CudaSlice<f32>,
    k: CudaSlice<f32>,
    k_normed: CudaSlice<f32>,
    k_roped: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    act: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    state: CudaSlice<f32>,
    joint_in: CudaSlice<f32>,
    projected: CudaSlice<f32>,
    markov: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    /// The committed token, then the token drafted at each slot.
    picks: CudaSlice<i32>,
    /// Device scalars: the block's position, then each layer's write row
    /// and deepest key.
    positions: CudaSlice<i32>,
    host_positions: Vec<i32>,
    host_picks: Vec<i32>,
}

impl DSpark {
    /// Upload the drafter in `file` for `model`. `max_rows` bounds one
    /// [`Self::inject`]; `full_keep` bounds the positions a full-attention
    /// layer's cache keeps (see the module docs), `None` for all of them.
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        model: &InklingModel,
        max_rows: usize,
        full_keep: Option<usize>,
    ) -> Res<Self> {
        let config =
            DSparkConfig::from_gguf(file, &model.config).map_err(|e| bad(e.to_string()))?;
        if model.feature_taps != config.target_layers {
            return Err(bad(
                "the target was not set up to keep the hidden states this drafter reads",
            ));
        }
        let n = config.hidden_size as usize;
        let (heads, kv_heads, dim) = (
            config.num_q_heads as usize,
            config.num_kv_heads as usize,
            config.head_dim as usize,
        );
        let (qd, kv, ffn) = (
            config.q_dim() as usize,
            config.kv_dim() as usize,
            config.ffn_size as usize,
        );
        let block = config.block_size as usize;
        let rank = config.markov_rank as usize;
        let vocab = config.vocab_size as usize;
        let taps = config.target_layers.len();
        let max_rows = max_rows.max(1);

        let mut l = Loader {
            stream,
            file,
            mma: Q8Repack::new(ctx)?,
            bytes: 0,
            repack: Vec::new(),
            iq2s_grid: None,
        };
        let mut layers = Vec::with_capacity(config.num_layers as usize);
        let mut mixes = Vec::with_capacity((config.num_layers as usize + 1) * taps);
        for i in 0..config.num_layers {
            let name = |what: &str| format!("blk.{i}.{what}.weight");
            mixes.extend(l.host_floats(&name("ctx_mix"), taps)?);
            layers.push(Layer {
                attn_norm: l.floats(&name("attn_norm"), n)?,
                wq: l.matrix(&name("attn_q"), qd, n)?,
                wk: l.matrix(&name("attn_k"), kv, n)?,
                wv: l.matrix(&name("attn_v"), kv, n)?,
                wo: l.matrix(&name("attn_output"), n, qd)?,
                wk_ctx: l.matrix(&name("attn_k_ctx"), kv, n)?,
                wv_ctx: l.matrix(&name("attn_v_ctx"), kv, n)?,
                q_norm: l.floats(&name("attn_q_norm"), dim)?,
                k_norm: l.floats(&name("attn_k_norm"), dim)?,
                k_ctx_norm: l.floats(&name("attn_k_ctx_norm"), dim)?,
                ctx_norm: l.floats(&name("ctx_norm"), n)?,
                ffn_norm: l.floats(&name("ffn_norm"), n)?,
                gate: l.matrix(&name("ffn_gate"), ffn, n)?,
                up: l.matrix(&name("ffn_up"), ffn, n)?,
                down: l.matrix(&name("ffn_down"), n, ffn)?,
            });
        }
        mixes.extend(l.host_floats("markov_ctx_mix.weight", taps)?);
        let w1 = {
            let (ty, bytes, elements) = l.info("markov_w1.weight")?;
            if ty != GgmlType::Bf16 || elements != vocab * rank {
                return Err(bad("markov_w1.weight: expected bf16 [vocab][rank]"));
            }
            let words: Vec<u16> = bytes.as_chunks::<2>().0[..elements]
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            // Read a row a drafted token, so where the backend can serve it
            // from host memory it stays there: 98 MiB off a card at
            // Inkling-2-Mini's vocabulary and rank. Counted as
            // loaded either way.
            l.bytes += elements * 2;
            Cuda::upload_host_resident(stream, &words)?
        };
        let mask_rows = {
            let (_, _, elements) = l.info("mask_embd.weight")?;
            if elements < (block - 1) * n || !elements.is_multiple_of(n) {
                return Err(bad("mask_embd.weight: fewer rows than the block masks"));
            }
            elements / n
        };
        let f = |len: usize| Cuda::alloc_zeros::<f32>(stream, len);
        let widest = n.max(qd).max(ffn);
        let half_len = (max_rows * n).max(block * widest).max(2 * rank + 2 * n);
        let attn =
            AttentionKernels::new(ctx, heads, kv_heads, dim).map_err(|e| bad(e.to_string()))?;
        Ok(Self {
            kernels: DSparkKernels::new(ctx)?,
            attn,
            dec: AttnDecodeScratch::new(stream, heads, dim).map_err(|e| bad(e.to_string()))?,
            tok_norm: l.floats("token_embd_norm.weight", n)?,
            output_norm: l.floats("output_norm.weight", n)?,
            mask_embd: l.floats("mask_embd.weight", mask_rows * n)?,
            mixes: {
                l.bytes += mixes.len() * 4;
                Cuda::upload(stream, &mixes)?
            },
            markov_ctx_norm: l.floats("markov_ctx_norm.weight", n)?,
            w1,
            w2: l.matrix("markov_w2.weight", vocab, rank)?,
            w2_bias: match l.optional_floats("markov_w2.bias", vocab)? {
                Some(bias) => bias,
                None => f(vocab)?,
            },
            joint: l.matrix("joint_proj.weight", 3 * rank, 2 * rank + 2 * n)?,
            joint_bias: l.floats("joint_proj.bias", 3 * rank)?,
            layers,
            bytes: l.bytes,
            full_keep,
            max_rows,
            mixed: f(max_rows * n)?,
            ctx_normed: f(max_rows * n)?,
            ctx_k: f(max_rows * kv)?,
            ctx_k_normed: f(max_rows * kv)?,
            ctx_k_roped: f(max_rows * kv)?,
            ctx_v: f(max_rows * kv)?,
            half: Cuda::alloc_zeros::<u16>(stream, half_len)?,
            d_id: Cuda::alloc_zeros::<i32>(stream, 1)?,
            anchor: f(n)?,
            host_embd: Vec::with_capacity(n),
            x: f(block * n)?,
            normed: f(block * n)?,
            q: f(block * qd)?,
            q_normed: f(block * qd)?,
            q_roped: f(block * qd)?,
            k: f(block * kv)?,
            k_normed: f(block * kv)?,
            k_roped: f(block * kv)?,
            v: f(block * kv)?,
            attn_out: f(block * qd)?,
            proj: f(block * n)?,
            gate: f(block * ffn)?,
            up: f(block * ffn)?,
            act: f(block * ffn)?,
            logits: f((block - 1) * vocab)?,
            state: f(rank)?,
            joint_in: f(2 * rank + 2 * n)?,
            projected: f(3 * rank)?,
            markov: f(rank)?,
            bias: f(vocab)?,
            picks: Cuda::alloc_zeros::<i32>(stream, block)?,
            positions: Cuda::alloc_zeros::<i32>(stream, 1 + 2 * config.num_layers as usize)?,
            host_positions: vec![0; 1 + 2 * config.num_layers as usize],
            host_picks: vec![0; block],
            config,
        })
    }

    /// The drafter's shape.
    pub fn config(&self) -> &DSparkConfig {
        &self.config
    }

    /// Device bytes of weights.
    pub fn weight_bytes(&self) -> usize {
        self.bytes
    }

    /// Device bytes [`Self::new_context`] takes for a sequence of
    /// `positions`.
    pub fn context_bytes(&self, positions: usize) -> u64 {
        self.config
            .context_bytes(positions, self.max_rows, self.full_keep)
    }

    /// A fresh context for a sequence of at most `positions` positions.
    pub fn new_context(&self, stream: &Arc<CudaStream>, positions: usize) -> Res<DSparkContext> {
        let kv = self.config.kv_dim() as usize;
        let capacity = positions + self.config.block_size as usize;
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in 0..self.layers.len() {
            let (cap, keep) = self
                .config
                .cache_shape(l, capacity, self.max_rows, self.full_keep);
            layers.push(Window {
                k: Cuda::alloc_zeros::<u16>(stream, cap * kv)?,
                v: Cuda::alloc_zeros::<u16>(stream, cap * kv)?,
                cap,
                keep,
                base: 0,
                sliding: self.config.swa_pattern[l],
            });
        }
        Ok(DSparkContext {
            layers,
            f_rnn: Cuda::alloc_zeros::<f32>(stream, self.config.hidden_size as usize)?,
            start: 0,
            end: 0,
            rnn_end: 0,
        })
    }

    /// Whether `ctx` can serve a sequence of at most `positions` positions
    /// as it is: its buffers are the ones [`Self::new_context`] would make.
    pub fn context_fits(&self, ctx: &DSparkContext, positions: usize) -> bool {
        let capacity = positions + self.config.block_size as usize;
        ctx.fits((0..self.layers.len()).map(|l| {
            self.config
                .cache_shape(l, capacity, self.max_rows, self.full_keep)
        }))
    }

    /// Rows `[row0, row0 + rows)` of the target's taps become the context
    /// of positions `[pos, pos + rows)`. `planes` is `[taps][plane_rows][n]`
    /// in the drafter's tap order, as a target pass keeps them; `pos` is
    /// where the context ends.
    #[allow(clippy::too_many_arguments)]
    pub fn inject(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &InklingModel,
        planes: &CudaSlice<f32>,
        plane_rows: usize,
        row0: usize,
        rows: usize,
        ctx: &mut DSparkContext,
        pos: usize,
    ) -> Res {
        if rows == 0 {
            return Ok(());
        }
        if pos != ctx.end {
            return Err(bad("drafter context is injected in order, without gaps"));
        }
        if rows > self.max_rows {
            return Err(bad("more rows than one drafter injection takes"));
        }
        let c = &self.config;
        let n = c.hidden_size as usize;
        let (kv_heads, dim, kv) = (
            c.num_kv_heads as usize,
            c.head_dim as usize,
            c.kv_dim() as usize,
        );
        let taps = c.target_layers.len();
        let eps = c.rms_eps;
        let theta = c.rope_theta;

        self.host_positions[0] = pos as i32;
        for (l, w) in ctx.layers.iter_mut().enumerate() {
            w.make_room(stream, pos, rows, kv)?;
            self.host_positions[1 + l] = (pos - w.base) as i32;
        }
        Cuda::copy_from_host(stream, &self.host_positions, &mut self.positions, 0)?;
        // SAFETY (every view below): a prefix or an element range of a
        // buffer this struct owns, sized at construction for `max_rows`.
        let at = unsafe { subslice(stream, &self.positions, 0, 1) };

        for (l, layer) in self.layers.iter().enumerate() {
            let mix = unsafe { subslice(stream, &self.mixes, l * taps, taps) };
            self.kernels.ctx_mix(
                stream,
                planes,
                &mix,
                &mut self.mixed,
                plane_rows,
                n,
                row0,
                rows,
            )?;
            {
                let src = unsafe { subslice(stream, &self.mixed, 0, rows * n) };
                let mut dst = unsafe { subslice(stream, &self.ctx_normed, 0, rows * n) };
                model
                    .ops
                    .rms_norm(stream, &src, &layer.ctx_norm, &mut dst, rows, n, eps)?;
            }
            model
                .hg
                .to_half(stream, &self.ctx_normed, &mut self.half, rows * n)?;
            InklingPass::gemm(
                model,
                stream,
                &layer.wk_ctx,
                &self.half,
                &mut self.ctx_k,
                rows,
            )?;
            InklingPass::gemm(
                model,
                stream,
                &layer.wv_ctx,
                &self.half,
                &mut self.ctx_v,
                rows,
            )?;
            {
                let src = unsafe { subslice(stream, &self.ctx_k, 0, rows * kv) };
                let mut dst = unsafe { subslice(stream, &self.ctx_k_normed, 0, rows * kv) };
                model.ops.rms_norm(
                    stream,
                    &src,
                    &layer.k_ctx_norm,
                    &mut dst,
                    rows * kv_heads,
                    dim,
                    eps,
                )?;
            }
            {
                let src = unsafe { subslice(stream, &self.ctx_k_normed, 0, rows * kv) };
                let mut dst = unsafe { subslice(stream, &self.ctx_k_roped, 0, rows * kv) };
                self.attn
                    .rope(stream, &src, &mut dst, rows, kv_heads, dim, &at, theta)
                    .map_err(|e| bad(e.to_string()))?;
            }
            let key = unsafe { subslice(stream, &self.ctx_k_roped, 0, rows * kv) };
            let value = unsafe { subslice(stream, &self.ctx_v, 0, rows * kv) };
            let row = unsafe { subslice(stream, &self.positions, 1 + l, 1) };
            let w = &mut ctx.layers[l];
            self.attn
                .append_kv(stream, &key, &value, &mut w.k, &mut w.v, rows, w.cap, &row)
                .map_err(|e| bad(e.to_string()))?;
        }

        // The Markov head reads the mix of the last committed position.
        let mix = unsafe { subslice(stream, &self.mixes, self.layers.len() * taps, taps) };
        self.kernels.ctx_mix(
            stream,
            planes,
            &mix,
            &mut self.mixed,
            plane_rows,
            n,
            row0 + rows - 1,
            1,
        )?;
        let src = unsafe { subslice(stream, &self.mixed, 0, n) };
        model.ops.rms_norm(
            stream,
            &src,
            &self.markov_ctx_norm,
            &mut ctx.f_rnn,
            1,
            n,
            eps,
        )?;
        ctx.end = pos + rows;
        ctx.rnn_end = ctx.end;
        Ok(())
    }

    /// Draft `n` tokens to follow `id_last`, the token at `position`, into
    /// `out`. Leaves `out` empty when the context does not reach
    /// `position`: the head reads the row before it.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &InklingModel,
        ctx: &mut DSparkContext,
        id_last: i32,
        n_draft: usize,
        position: usize,
        out: &mut Vec<i32>,
    ) -> Res {
        out.clear();
        let t = n_draft + 1;
        let c = &self.config;
        if n_draft == 0 || t > c.block_size as usize {
            return Err(bad("a draft is between one token and the block less one"));
        }
        if position != ctx.end || ctx.end == ctx.start || ctx.rnn_end != ctx.end {
            return Ok(());
        }
        if id_last < 0 || id_last as u32 >= c.vocab_size {
            return Err(bad("the committed token is outside the vocabulary"));
        }
        let n = c.hidden_size as usize;
        let (heads, kv_heads, dim) = (
            c.num_q_heads as usize,
            c.num_kv_heads as usize,
            c.head_dim as usize,
        );
        let (qd, kv, ffn) = (c.q_dim() as usize, c.kv_dim() as usize, c.ffn_size as usize);
        let rank = c.markov_rank as usize;
        let vocab = c.vocab_size as usize;
        let window = c.sliding_window as usize;
        let eps = c.rms_eps;
        let theta = c.rope_theta;
        let cap = c.softcap;
        let end = position + t;
        let layers = self.layers.len();

        // Where each layer's block rows go, where its keys start, and its
        // deepest key from there. Every row of a block reads the window of
        // the first (llama.cpp's `block_uniform` mask).
        self.host_positions[0] = position as i32;
        let mut starts = [0usize; 8];
        if layers > starts.len() {
            return Err(bad("more drafter layers than this path lays out"));
        }
        for (l, w) in ctx.layers.iter_mut().enumerate() {
            w.make_room(stream, position, t, kv)?;
            let mut start = ctx.start.max(w.base);
            if w.sliding {
                start = start.max((position + 1).saturating_sub(window));
            }
            starts[l] = start;
            self.host_positions[1 + l] = (position - w.base) as i32;
            self.host_positions[1 + layers + l] = (end - 1 - start) as i32;
        }
        Cuda::copy_from_host(stream, &self.host_positions, &mut self.positions, 0)?;
        // SAFETY (every view below): a prefix, a row or an element of a
        // buffer this struct owns, sized at construction for a whole block.
        let at = unsafe { subslice(stream, &self.positions, 0, 1) };

        // The committed token's normalized embedding, then the mask rows.
        Cuda::copy_from_host(stream, &[id_last], &mut self.d_id, 0)?;
        model.embed(
            stream,
            &[id_last],
            &self.d_id,
            &mut self.anchor,
            &mut self.host_embd,
        )?;
        {
            let mut first = unsafe { subslice(stream, &self.x, 0, n) };
            model
                .ops
                .rms_norm(stream, &self.anchor, &self.tok_norm, &mut first, 1, n, eps)?;
            let masks = unsafe { subslice(stream, &self.mask_embd, 0, n_draft * n) };
            let mut rest = unsafe { subslice(stream, &self.x, n, n_draft * n) };
            Cuda::copy_all(stream, &*masks, &mut *rest)?;
        }

        for (l, layer) in self.layers.iter().enumerate() {
            {
                let x = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
                model
                    .ops
                    .rms_norm(stream, &x, &layer.attn_norm, &mut normed, t, n, eps)?;
            }
            model
                .hg
                .to_half(stream, &self.normed, &mut self.half, t * n)?;
            InklingPass::gemm(model, stream, &layer.wq, &self.half, &mut self.q, t)?;
            InklingPass::gemm(model, stream, &layer.wk, &self.half, &mut self.k, t)?;
            InklingPass::gemm(model, stream, &layer.wv, &self.half, &mut self.v, t)?;
            {
                let src = unsafe { subslice(stream, &self.q, 0, t * qd) };
                let mut dst = unsafe { subslice(stream, &self.q_normed, 0, t * qd) };
                model
                    .ops
                    .rms_norm(stream, &src, &layer.q_norm, &mut dst, t * heads, dim, eps)?;
                let src = unsafe { subslice(stream, &self.k, 0, t * kv) };
                let mut dst = unsafe { subslice(stream, &self.k_normed, 0, t * kv) };
                model.ops.rms_norm(
                    stream,
                    &src,
                    &layer.k_norm,
                    &mut dst,
                    t * kv_heads,
                    dim,
                    eps,
                )?;
            }
            {
                let src = unsafe { subslice(stream, &self.q_normed, 0, t * qd) };
                let mut dst = unsafe { subslice(stream, &self.q_roped, 0, t * qd) };
                self.attn
                    .rope(stream, &src, &mut dst, t, heads, dim, &at, theta)
                    .map_err(|e| bad(e.to_string()))?;
                let src = unsafe { subslice(stream, &self.k_normed, 0, t * kv) };
                let mut dst = unsafe { subslice(stream, &self.k_roped, 0, t * kv) };
                self.attn
                    .rope(stream, &src, &mut dst, t, kv_heads, dim, &at, theta)
                    .map_err(|e| bad(e.to_string()))?;
            }
            // The block's own keys and values join the cache at its
            // positions, so its rows attend each other; the next injection
            // overwrites them with the context that actually followed.
            let w = &mut ctx.layers[l];
            {
                let key = unsafe { subslice(stream, &self.k_roped, 0, t * kv) };
                let value = unsafe { subslice(stream, &self.v, 0, t * kv) };
                let row = unsafe { subslice(stream, &self.positions, 1 + l, 1) };
                self.attn
                    .append_kv(stream, &key, &value, &mut w.k, &mut w.v, t, w.cap, &row)
                    .map_err(|e| bad(e.to_string()))?;
            }
            let first = starts[l] - w.base;
            let keys = unsafe { subslice(stream, &w.k, first * kv, (w.cap - first) * kv) };
            let values = unsafe { subslice(stream, &w.v, first * kv, (w.cap - first) * kv) };
            let deepest = unsafe { subslice(stream, &self.positions, 1 + layers + l, 1) };
            for j in 0..t {
                let q = unsafe { subslice(stream, &self.q_roped, j * qd, qd) };
                let mut o = unsafe { subslice(stream, &self.attn_out, j * qd, qd) };
                self.attn
                    .forward(
                        stream,
                        &mut self.dec,
                        &q,
                        &keys,
                        &values,
                        &mut o,
                        1,
                        w.cap - first,
                        end - starts[l],
                        &deepest,
                    )
                    .map_err(|e| bad(e.to_string()))?;
            }

            model
                .hg
                .to_half(stream, &self.attn_out, &mut self.half, t * qd)?;
            InklingPass::gemm(model, stream, &layer.wo, &self.half, &mut self.proj, t)?;
            {
                let o = unsafe { subslice(stream, &self.proj, 0, t * n) };
                let a = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut b = unsafe { subslice(stream, &self.x, 0, t * n) };
                model.ops.add(stream, &o, &a, &mut b, t * n)?;
            }
            {
                let x = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
                model
                    .ops
                    .rms_norm(stream, &x, &layer.ffn_norm, &mut normed, t, n, eps)?;
            }
            model
                .hg
                .to_half(stream, &self.normed, &mut self.half, t * n)?;
            InklingPass::gemm(model, stream, &layer.gate, &self.half, &mut self.gate, t)?;
            InklingPass::gemm(model, stream, &layer.up, &self.half, &mut self.up, t)?;
            {
                let g = unsafe { subslice(stream, &self.gate, 0, t * ffn) };
                let u = unsafe { subslice(stream, &self.up, 0, t * ffn) };
                let mut act = unsafe { subslice(stream, &self.act, 0, t * ffn) };
                model.ops.swiglu(stream, &g, &u, &mut act, t * ffn)?;
            }
            model
                .hg
                .to_half(stream, &self.act, &mut self.half, t * ffn)?;
            InklingPass::gemm(model, stream, &layer.down, &self.half, &mut self.proj, t)?;
            {
                let d = unsafe { subslice(stream, &self.proj, 0, t * n) };
                let a = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut b = unsafe { subslice(stream, &self.x, 0, t * n) };
                model.ops.add(stream, &d, &a, &mut b, t * n)?;
            }
        }

        // The output norm, then the target's head over the masked rows.
        {
            let x = unsafe { subslice(stream, &self.x, 0, t * n) };
            let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
            model
                .ops
                .rms_norm(stream, &x, &self.output_norm, &mut normed, t, n, eps)?;
        }
        {
            let masked = unsafe { subslice(stream, &self.normed, n, n_draft * n) };
            model
                .hg
                .to_half(stream, &masked, &mut self.half, n_draft * n)?;
        }
        InklingPass::gemm(
            model,
            stream,
            &model.head,
            &self.half,
            &mut self.logits,
            n_draft,
        )?;

        // The Markov head along the block: each slot's logits biased by a
        // state the tokens before it moved, and its token the largest.
        Cuda::zero(stream, &mut self.state)?;
        {
            let mut first = unsafe { subslice(stream, &self.picks, 0, 1) };
            Cuda::copy_from_host(stream, &[id_last], &mut *first, 0)?;
        }
        for i in 1..=n_draft {
            let prev = unsafe { subslice(stream, &self.picks, i - 1, 1) };
            let hidden = unsafe { subslice(stream, &self.normed, i * n, n) };
            self.kernels.joint(
                stream,
                &self.state,
                &self.w1,
                &prev,
                &hidden,
                &ctx.f_rnn,
                &mut self.joint_in,
                rank,
                n,
            )?;
            model
                .hg
                .to_half(stream, &self.joint_in, &mut self.half, 2 * rank + 2 * n)?;
            InklingPass::gemm(
                model,
                stream,
                &self.joint,
                &self.half,
                &mut self.projected,
                1,
            )?;
            self.kernels.gate(
                stream,
                &self.projected,
                &self.joint_bias,
                &mut self.state,
                &mut self.markov,
                rank,
            )?;
            model
                .hg
                .to_half(stream, &self.markov, &mut self.half, rank)?;
            InklingPass::gemm(model, stream, &self.w2, &self.half, &mut self.bias, 1)?;
            let base = unsafe { subslice(stream, &self.logits, (i - 1) * vocab, vocab) };
            let mut pick = unsafe { subslice(stream, &self.picks, i, 1) };
            self.kernels.pick(
                stream,
                &base,
                &self.bias,
                &self.w2_bias,
                vocab,
                cap,
                &mut pick,
            )?;
        }
        Cuda::copy_to_host(stream, &self.picks, 0, &mut self.host_picks)?;
        Cuda::synchronize(stream)?;
        out.extend_from_slice(&self.host_picks[1..=n_draft]);
        Ok(())
    }
}
