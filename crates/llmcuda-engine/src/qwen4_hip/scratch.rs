//! Sizing the scratch every pass of a model shares.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::gq::{GqKernels, Q8_1_BLOCK, Q8_1_BYTES};

use super::{INDEX_SCORE_ROWS, MAX_GROUP, Qwen4Error, Qwen4Model, Scratch, err};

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
        let q8 = (w * quantized).div_ceil(Q8_1_BLOCK) * Q8_1_BYTES;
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
            group_ffn: Vec::new(),
            mtp_h: f(if model.has_mtp() { w * wide } else { 0 })?,
            mtp_cols: f(if model.has_mtp() { 2 * w * wide } else { 0 })?,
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
            qkvz: f(w * (channels + value_dim))?,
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
            qfull: f(w * qh * 2 * ad)?,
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
            act: f(pairs * inter)?,
            expert_out: f(pairs * n)?,
            sh_gate: f(w * sh_inter)?,
            sh_up: f(w * sh_inter)?,
            shared: f(w * n)?,
            sh_logit: f(w)?,
            engram_emb: f(w * emb)?,
            engram_key: f(if emb > 0 { w * wide } else { 0 })?,
            engram_value: f(if emb > 0 { w * n } else { 0 })?,
            engram_gate: f(if emb > 0 { w * g.streams } else { 0 })?,
            engram_gated: f(if emb > 0 { w * wide } else { 0 })?,
            engram_normalized: f(if emb > 0 { w * wide } else { 0 })?,
            engram_conv: f(if emb > 0 { w * wide } else { 0 })?,
        })
    }
}
