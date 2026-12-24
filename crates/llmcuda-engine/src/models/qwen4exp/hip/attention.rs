//! A gated attention layer and its sparse-attention indexer.

use llmcuda_hip::kernels::gq::{GqKernels, Span, SparseRows};

use llmcuda_backend::Backend;
use llmcuda_hip::Hip;

use super::{AttnWeights, INDEX_SCORE_ROWS, Input, Qwen4Error, Qwen4State, Run, err};

impl Run<'_> {
    /// A gated attention layer from `mixed` into `block_out`, with its
    /// indexer.
    ///
    /// Without `output`, only what the sequence keeps of it: the indexer's
    /// block keys and open block, and the keys' and values' cache rows.
    /// The indexer's queries and selection, the attention's queries and
    /// gates, the read and the output projection make `block_out` alone,
    /// and it is left as it was.
    pub(super) fn attention(
        &mut self,
        w: &AttnWeights,
        state: &mut Qwen4State,
        slot: usize,
        output: bool,
    ) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let (ix, n) = (m.indexer, m.streams.hidden);
        let a = m.config.attention;
        let (qh, kvh, d) = (a.q_heads as usize, a.kv_heads as usize, a.head_dim as usize);
        let pos = self.pos;
        // An image-bearing sequence's rows are rotated to their own
        // `(t, h, w)`, not to the row they take in the cache.
        let rows_mrope = state
            .images
            .as_ref()
            .map(|i| i.rows_mrope(self.stream, self.pass));
        let qa = self.a(&self.s.qa);
        // Every projection here reads `mixed`: one q8_1 copy at most.
        let input = Input::new(self.a(&self.s.mixed), n, n, qa);

        // --- the indexer ----------------------------------------------------
        self.product(&w.index_k, &input, t, self.a(&self.s.index_keys))?;
        let (pooled, partial) = &state.index[slot];
        // This pass's `[position, position]` among its group's.
        let d_pos = Span::of(&state.d_position, self.stream).skip::<i32>(2 * self.pass);
        self.k
            .gq
            .index_pool(
                self.stream,
                &ix,
                self.a(&self.s.index_keys),
                self.a(partial),
                self.a(pooled),
                self.a(&w.index_k_norm),
                d_pos,
                pos,
                t,
                state
                    .images
                    .as_ref()
                    .map(|i| i.blocks_mrope(self.stream, self.pass, t)),
            )
            .map_err(err)?;
        let sparse = !ix.is_dense(pos + t - 1);
        if sparse && output {
            let visible = ix.visible(pos + t - 1);
            if visible > self.s.index_stride {
                return Err(err(format!(
                    "indexer scratch was reserved for {} blocks, the pass sees {visible}",
                    self.s.index_stride
                )));
            }
            self.product(&w.index_q, &input, t, self.a(&self.s.index_queries))?;
            self.k
                .gq
                .index_query(
                    self.stream,
                    &ix,
                    self.a(&self.s.index_queries),
                    self.a(&w.index_q_norm),
                    d_pos,
                    t,
                    rows_mrope,
                )
                .map_err(err)?;
            // A run of queries at a time, each run told where it starts.
            let run = INDEX_SCORE_ROWS;
            if t > run {
                self.s.host_tile_positions.clear();
                self.s
                    .host_tile_positions
                    .extend((0..t).step_by(run).map(|row| (pos + row) as i32));
                Hip::copy_from_host(
                    self.stream,
                    &self.s.host_tile_positions,
                    &mut self.s.index_tile_positions,
                    0,
                )
                .map_err(err)?;
            }
            let width = ix.heads * ix.dim;
            for (tile, row) in (0..t).step_by(run).enumerate() {
                let first = if t > run {
                    self.a(&self.s.index_tile_positions).skip::<i32>(tile)
                } else {
                    d_pos
                };
                self.k
                    .gq
                    .index_select(
                        self.stream,
                        &ix,
                        self.a(&self.s.index_queries).skip::<f32>(row * width),
                        self.a(pooled),
                        self.a(&self.s.index_scores),
                        self.a(&self.s.index_blocks).skip::<i32>(row * ix.keep),
                        first,
                        pos + row,
                        run.min(t - row),
                        self.s.index_stride,
                        Some(self.a(&self.s.index_lists)),
                    )
                    .map_err(err)?;
            }
        }

        self.mark("indexer")?;

        // --- attention ------------------------------------------------------
        // `qk_prep` launches a block a head: of no query heads, the cache
        // rows' alone.
        let query_heads = if output { qh } else { 0 };
        if output {
            self.product(&w.q, &input, t, self.a(&self.s.qfull))?;
        }
        self.product(&w.k, &input, t, self.a(&self.s.kraw))?;
        self.product(&w.v, &input, t, self.a(&self.s.vraw))?;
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
                self.a(kc),
                self.a(vc),
                t,
                (query_heads, kvh, d),
                a.rope_dim as usize,
                m.rope_theta,
                m.eps,
                pos,
                pos,
                state.kv_q8,
                rows_mrope,
            )
            .map_err(err)?;
        self.mark("attn proj")?;
        if !output {
            return Ok(());
        }
        let rows = if sparse { ix.max_rows_read() } else { pos + t };
        let splits = GqKernels::attention_splits(t, rows);
        self.k
            .gq
            .attention(
                self.stream,
                self.a(&self.s.q),
                self.a(&self.s.qfull),
                self.a(kc),
                self.a(vc),
                sparse.then(|| SparseRows {
                    blocks: self.a(&self.s.index_blocks),
                    keep: ix.keep,
                    block: ix.block,
                }),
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
        self.mark("attn core")?;
        let attn = self.a(&self.s.attn);
        self.project(&w.out, attn, qh * d, t, qa, self.a(&self.s.block_out))
    }
}
