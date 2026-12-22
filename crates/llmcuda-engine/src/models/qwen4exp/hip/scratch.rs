//! Sizing the scratch every pass of a model shares.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::gq::{GqKernels, MMA_CHUNK, Q8_1_BLOCK, Q8_1_BYTES};

use super::{
    Copied, DOWN_PASSES, INDEX_SCORE_ROWS, MAX_GROUP, Qwen4Error, Qwen4Model, Scratch, err,
};

impl Scratch {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        w: usize,
        index_stride: usize,
    ) -> Result<Self, Qwen4Error> {
        let c = &model.config;
        let g = model.streams;
        let (n, wide) = (g.hidden, g.wide());
        let gd = c.gdn;
        let (d, vh, kh) = (
            gd.head_dim as usize,
            gd.value_heads as usize,
            gd.qk_heads as usize,
        );
        let (key_dim, value_dim) = (kh * d, vh * d);
        let channels = 2 * key_dim + value_dim;
        let a = c.attention;
        let (qh, kvh, ad) = (a.q_heads as usize, a.kv_heads as usize, a.head_dim as usize);
        let m = c.moe().expect("checked at load");
        let (e, k, inter) = (
            m.num_experts as usize,
            m.experts_per_token as usize,
            m.expert_intermediate as usize,
        );
        let sh_inter = model.moe[0].shared_gate.rows;
        let ix = model.indexer;
        let emb = model.engram.as_ref().map_or(0, |e| e.shape.embedding());
        let pairs = w * k;
        // The n-gram embedding borrows `qfull` and `qkvz` for a wide row a
        // position each (`engram.rs`).
        let engram_wide = if emb > 0 { wide } else { 0 };
        let widest = [wide, value_dim, qh * ad, k * inter, sh_inter, emb, n]
            .into_iter()
            .max()
            .expect("non-empty");
        // The q8_1 copy of the widest thing a product reads: a row of
        // `widest` a position — a position's routed activations among them,
        // `k * inter` — or the MTP block's input columns, twice the wide
        // residual. A launch checks what it is given against this.
        let quantized = if model.has_mtp() {
            widest.max(2 * wide)
        } else {
            widest
        };
        // In q8_1, or in binary16 for the wave-matrix products: two bytes a
        // value, the larger.
        let q8 = ((w * quantized).div_ceil(Q8_1_BLOCK) * Q8_1_BYTES).max(2 * w * quantized);
        let f = |len: usize| Cuda::alloc_zeros::<f32>(stream, len.max(1)).map_err(err);
        let i = |len: usize| Cuda::alloc_zeros::<i32>(stream, len.max(1)).map_err(err);
        let u8s = |len: usize| Cuda::alloc_zeros::<u8>(stream, len.max(1)).map_err(err);
        let splits_rows = w.max(256);
        let max_chunks = GqKernels::max_chunks(pairs, e, GqKernels::moe_width(w).max(1))
            .max(GqKernels::max_chunks(pairs, e, 1));
        Ok(Self {
            tokens: w,
            host_rows: Vec::with_capacity(w * n.max(emb)),
            host_positions: Vec::with_capacity(2 * MAX_GROUP),
            group_residual: Vec::new(),
            group_bottleneck: Vec::new(),
            group: 1,
            group_mixed: f(0)?,
            sort_work: i(GqKernels::sort_work_len(pairs, e))?,
            mixed_copy: Copied::Nothing,
            mtp_h: f(if model.has_mtp() { w * wide } else { 0 })?,
            mtp_cols: f(if model.has_mtp() { 2 * w * wide } else { 0 })?,
            features: f(if model.has_taps() { w * n } else { 0 })?,
            embedding: f(w * n)?,
            residual: f(w * wide)?,
            normalized: f(w * wide)?,
            qa: u8s(q8)?,
            qb: u8s(q8)?,
            bottleneck: f(w * g.bottleneck_row())?,
            zero_inject: f(w * g.streams)?,
            gate: f(w * wide)?,
            mixed: f(w * n)?,
            block_out: f(w * n)?,
            qkvz: f(w * (channels + value_dim).max(engram_wide))?,
            ba: f(w * 2 * vh)?,
            gq: f(w * key_dim)?,
            gk: f(w * key_dim)?,
            gv: f(w * value_dim)?,
            beta: f(w * vh)?,
            decay: f(w * vh)?,
            core: f(w * value_dim)?,
            gated: f(w * value_dim)?,
            gdn_scratch: model.kernels.gdn.scratch(stream).map_err(err)?,
            chunked_scratch: model.kernels.chunked.scratch(stream, w).map_err(err)?,
            qfull: f(w * (qh * 2 * ad).max(engram_wide))?,
            kraw: f(w * kvh * ad)?,
            vraw: f(w * kvh * ad)?,
            q: f(w * qh * ad)?,
            attn: f(w * qh * ad)?,
            part_o: f(splits_rows * qh * ad)?,
            part_ml: f(splits_rows * qh * 2)?,
            index_keys: f(w * ix.dim)?,
            index_queries: f(w * ix.heads * ix.dim)?,
            index_scores: f(w.min(INDEX_SCORE_ROWS) * index_stride)?,
            index_tile_positions: i(w.div_ceil(INDEX_SCORE_ROWS))?,
            host_tile_positions: Vec::with_capacity(w.div_ceil(INDEX_SCORE_ROWS)),
            index_stride,
            index_blocks: i(w * ix.keep)?,
            index_lists: i(GqKernels::index_lists_len(&ix))?,
            logits: f(w * e)?,
            ids: i(pairs)?,
            weights: f(pairs)?,
            sorted: i(pairs)?,
            chunks: i(3 * max_chunks)?,
            nchunks: i(1)?,
            cache_ids: i(k)?,
            cache_copies: i(2 * k)?,
            cache_count: i(1)?,
            act: f(pairs * inter)?,
            expert_out: f(pairs * n)?,
            sh_gate: f(w * sh_inter)?,
            sh_up: f(w * sh_inter)?,
            shared: f(w * n)?,
            sh_logit: f(w)?,
            engram_emb: f(w * emb)?,
            engram_gate: f(if emb > 0 { w * g.streams } else { 0 })?,
        })
    }

    /// Make the feed-forward's buffers hold `passes` passes of this
    /// scratch's width at once, and the residual and injection weights of
    /// each pass after the first. Grows, never shrinks.
    pub(super) fn grow_group(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        passes: usize,
    ) -> Result<(), Qwen4Error> {
        if passes <= self.group {
            return Ok(());
        }
        let m = model.config.moe().expect("checked at load");
        let (e, k, inter) = (
            m.num_experts as usize,
            m.experts_per_token as usize,
            m.expert_intermediate as usize,
        );
        let (w, n) = (self.tokens, model.streams.hidden);
        let sh_inter = model.moe[0].shared_gate.rows;
        let pairs = passes * w * k;
        let f = |len: usize| Cuda::alloc_zeros::<f32>(stream, len).map_err(err);
        let i = |len: usize| Cuda::alloc_zeros::<i32>(stream, len).map_err(err);
        // The old buffer goes before its replacement comes: the card has
        // no room for both.
        self.ids = i(1)?;
        self.ids = i(pairs)?;
        self.weights = f(1)?;
        self.weights = f(pairs)?;
        self.sorted = i(1)?;
        self.sorted = i(pairs)?;
        self.act = f(1)?;
        // binary16, as the wave-matrix products leave and read them, and a
        // group runs on no other (`ffn.rs`).
        self.act = f((pairs * inter).div_ceil(2))?;
        self.expert_out = f(1)?;
        self.expert_out = f(passes.min(DOWN_PASSES) * w * k * n)?;
        self.sh_gate = f(1)?;
        self.sh_gate = f(passes * w * sh_inter)?;
        self.sh_logit = f(1)?;
        self.sh_logit = f(passes * w)?;
        self.group_mixed = f(1)?;
        self.group_mixed = f((passes * w * n).div_ceil(2))?;
        if model.has_taps() {
            self.features = f(1)?;
            self.features = f(passes * w * n)?;
        }
        self.sort_work = i(1)?;
        self.sort_work = i(GqKernels::sort_work_len(pairs, e))?;
        let chunks =
            GqKernels::max_chunks(pairs, e, MMA_CHUNK).max(Cuda::buffer_len(&self.chunks) / 3);
        self.chunks = i(1)?;
        self.chunks = i(3 * chunks)?;
        let (residual, bottleneck) = (
            Cuda::buffer_len(&self.residual),
            Cuda::buffer_len(&self.bottleneck),
        );
        while self.group_residual.len() + 1 < passes {
            self.group_residual.push(f(residual)?);
            self.group_bottleneck.push(f(bottleneck)?);
        }
        self.group = passes;
        Ok(())
    }
}
