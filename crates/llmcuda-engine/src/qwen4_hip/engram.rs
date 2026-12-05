//! The n-gram hash embedding.

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;

use super::{EngramTable, EngramWeights, NO_LAYER, Qwen4Error, Qwen4Model, Qwen4State, Run, err};

impl Run<'_> {
    /// The n-gram embedding, added to the residual in place.
    ///
    /// It runs before its layer's first mixer, when nothing of the layer
    /// before is still to be read, and keeps its wide intermediates in
    /// buffers of the scratch that are idle then: the key in `gate`, the
    /// value in `shared`, the gated value in `normalized`, its normalized
    /// form in `qfull` and the convolution's output in `qkvz`
    /// (`Scratch::new` makes those two wide enough).
    pub(super) fn engram(
        &mut self,
        e: &EngramWeights,
        state: &mut Qwen4State,
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        let (t, m) = (self.t, self.m);
        let g = m.streams;
        let heads = e.shape.heads;
        let ngram = e.config.ngram as usize;

        // Hash each position's window: its own token, then its predecessors
        // from this pass or from the sequence's last tokens.
        let mut rows = vec![0u32; t * heads];
        let mut window = vec![None; ngram];
        for (i, out) in rows.chunks_mut(heads).enumerate() {
            for (s, w) in window.iter_mut().enumerate() {
                *w = if s <= i {
                    Some(tokens[i - s])
                } else {
                    state
                        .recent
                        .len()
                        .checked_sub(s - i)
                        .map(|at| state.recent[at])
                };
            }
            e.config.rows(&window, out);
        }
        let table: &[u8] = match &e.table {
            EngramTable::Host(bytes) => bytes,
            EngramTable::Mapped => {
                let table = e
                    .table_file
                    .tensor_bytes(&e.table_name)
                    .ok_or_else(|| err("the n-gram table is missing"))?;
                // Every row this pass reads, asked of the disk at once: read
                // through the mapping one by one, a cold row costs a disk
                // round trip each, in series.
                let row_bytes = Qwen4Model::row_bytes(e.table_ty, e.shape.row_dim);
                e.table_file.prefetch(
                    rows.iter()
                        .map(|&r| &table[r as usize * row_bytes..][..row_bytes]),
                );
                table
            }
        };
        self.s.host_rows.clear();
        Qwen4Model::host_rows(
            table,
            e.table_ty,
            e.shape.row_dim,
            &rows,
            &mut self.s.host_rows,
        );
        Cuda::copy_from_host(self.stream, &self.s.host_rows, &mut self.s.engram_emb, 0)
            .map_err(err)?;
        (self.on)("ple_embd", NO_LAYER, &self.s.engram_emb);

        let emb = e.shape.embedding();
        let (embv, qa) = (self.a(&self.s.engram_emb), self.a(&self.s.qa));
        self.project(&e.key, embv, emb, t, qa, self.a(&self.s.gate))?;
        let qb = self.a(&self.s.qb);
        self.project(&e.value, embv, emb, t, qb, self.a(&self.s.shared))?;
        self.k
            .q4
            .engram_gate(
                self.stream,
                g,
                &self.s.gate,
                &self.s.shared,
                &self.s.residual,
                &e.norm_key,
                &e.norm_query,
                &e.norm_conv,
                &mut self.s.engram_gate,
                &mut self.s.normalized,
                &mut self.s.qfull,
                t,
                m.eps,
            )
            .map_err(err)?;
        let history = state
            .engram_history
            .as_mut()
            .expect("a state for a model with an n-gram embedding");
        self.k
            .q4
            .engram_conv(
                self.stream,
                g,
                e.shape,
                &self.s.qfull,
                history,
                &e.conv,
                &self.s.normalized,
                &mut self.s.residual,
                &mut self.s.qkvz,
                t,
            )
            .map_err(err)?;
        let layer = e.config.layer as usize;
        (self.on)("ple_gate", layer, &self.s.engram_gate);
        (self.on)("ple_gated_value", layer, &self.s.normalized);
        (self.on)("ple_conv_out", layer, &self.s.qkvz);
        self.k
            .q4
            .engram_advance(self.stream, g, e.shape, history, &self.s.qfull, t)
            .map_err(err)?;
        Ok(())
    }
}
