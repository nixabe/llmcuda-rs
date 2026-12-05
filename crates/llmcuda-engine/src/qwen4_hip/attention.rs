//! A gated attention layer and its sparse-attention indexer.

use llmcuda_cuda::kernels::gq::GqKernels;

use super::{AttnWeights, Input, Qwen4Error, Qwen4State, Run, addr, err};

impl Run<'_> {
    /// A gated attention layer from `mixed` into `block_out`, with its
    /// indexer.
    pub(super) fn attention(
        &mut self,
        w: &AttnWeights,
        state: &mut Qwen4State,
        slot: usize,
    ) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let (ix, n) = (m.indexer, m.streams.hidden);
        let a = m.config.attention;
        let (qh, kvh, d) = (a.q_heads as usize, a.kv_heads as usize, a.head_dim as usize);
        let pos = self.pos;
        let qa = self.a(&self.s.qa);
        // Every projection here reads `mixed`: one q8_1 copy at most.
        let input = Input::new(self.a(&self.s.mixed), n, n, qa);

        // --- the indexer ----------------------------------------------------
        self.product(&w.index_k, &input, t, self.a(&self.s.index_keys))?;
        let (pooled, partial) = &state.index[slot];
        if (pos + t) / ix.block * ix.dim > pooled.len() {
            return Err(err(
                "the indexer's block keys were sized for a shorter sequence",
            ));
        }
        // SAFETY: the raw keys are this pass's `t` rows, the carry and the
        // norm a head wide, `pooled` checked above against the pass's last
        // complete block.
        unsafe {
            self.k
                .gq
                .index_pool(
                    self.stream,
                    &ix,
                    self.a(&self.s.index_keys),
                    addr(partial, self.stream),
                    addr(pooled, self.stream),
                    self.a(&w.index_k_norm),
                    self.d_pos,
                    t,
                )
                .map_err(err)?;
        }
        let sparse = !ix.is_dense(pos + t - 1);
        if sparse {
            let visible = ix.visible(pos + t - 1);
            if visible > self.s.index_stride {
                return Err(err(format!(
                    "indexer scratch was reserved for {} blocks, the pass sees {visible}",
                    self.s.index_stride
                )));
            }
            self.product(&w.index_q, &input, t, self.a(&self.s.index_queries))?;
            // SAFETY: the queries are this pass's `t` rows of every head,
            // the norm a head wide.
            unsafe {
                self.k
                    .gq
                    .index_query(
                        self.stream,
                        &ix,
                        self.a(&self.s.index_queries),
                        self.a(&w.index_q_norm),
                        self.d_pos,
                        t,
                    )
                    .map_err(err)?;
            }
            // SAFETY: the scores are `t` rows of `index_stride`, checked
            // above against the blocks the pass's last query sees; the
            // selection `t` rows of `keep`, sized with the scratch.
            unsafe {
                self.k
                    .gq
                    .index_select(
                        self.stream,
                        &ix,
                        self.a(&self.s.index_queries),
                        addr(pooled, self.stream),
                        self.a(&self.s.index_scores),
                        self.a(&self.s.index_blocks),
                        self.d_pos,
                        pos,
                        t,
                        self.s.index_stride,
                        Some(self.a(&self.s.index_lists)),
                    )
                    .map_err(err)?;
            }
        }

        self.mark("indexer")?;

        // --- attention ------------------------------------------------------
        self.product(&w.q, &input, t, self.a(&self.s.qfull))?;
        self.product(&w.k, &input, t, self.a(&self.s.kraw))?;
        self.product(&w.v, &input, t, self.a(&self.s.vraw))?;
        // SAFETY: as `project`.
        unsafe {
            let (kc, vc) = &state.kv[slot];
            self.k
                .gq
                .qk_prep(
                    self.stream,
                    self.a(&self.s.qfull),
                    self.a(&self.s.kraw),
                    self.a(&self.s.vraw),
                    self.a(&w.q_norm),
                    self.a(&w.k_norm),
                    self.a(&self.s.q),
                    addr(kc, self.stream),
                    addr(vc, self.stream),
                    t,
                    (qh, kvh, d),
                    a.rope_dim as usize,
                    m.rope_theta,
                    m.eps,
                    pos,
                    pos,
                    state.kv_q8,
                )
                .map_err(err)?;
            let rows = if sparse { ix.max_rows_read() } else { pos + t };
            self.mark("attn proj")?;
            let splits = GqKernels::attention_splits(t, rows);
            self.k
                .gq
                .attention(
                    self.stream,
                    self.a(&self.s.q),
                    self.a(&self.s.qfull),
                    addr(kc, self.stream),
                    addr(vc, self.stream),
                    sparse.then(|| (self.a(&self.s.index_blocks), ix.keep, ix.block)),
                    self.a(&self.s.part_o),
                    self.a(&self.s.part_ml),
                    self.a(&self.s.attn),
                    t,
                    (qh, kvh, d),
                    pos,
                    splits,
                    state.kv_q8,
                )
                .map_err(err)?;
        }
        self.mark("attn core")?;
        let attn = self.a(&self.s.attn);
        self.project(&w.out, attn, qh * d, t, qa, self.a(&self.s.block_out))
    }
}
