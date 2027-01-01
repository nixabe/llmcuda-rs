//! The n-gram embedding at its layer.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;

use super::super::{Qwen4Error, err};
use super::model::{EngramTable, EngramWeights, Qwen4Model};
use super::pass::{HostRows, NO_LAYER, Qwen4Pass, Waypoint};
use super::state::Qwen4State;

impl Qwen4Pass {
    /// The stateless half of the n-gram embedding: gather the table rows
    /// the positions hash to (`self.host.table`, `heads` a position),
    /// project them to a key and a value, and gate the value by each
    /// stream's agreement with the key. Leaves `engram_gate`, `engram_gated`
    /// and `engram_normalized`, the convolution's input.
    pub(super) fn engram_gated_values(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        e: &EngramWeights,
    ) -> Result<(), Qwen4Error> {
        let (t, g) = (self.rows, model.streams);
        let HostRows {
            ids,
            table: rows,
            embedding,
            ..
        } = &mut self.host;
        match &e.table {
            EngramTable::Device(table) => {
                ids.clear();
                ids.extend(rows.iter().map(|&r| r as i32));
                Cuda::copy_from_host(stream, ids, &mut self.engram_rows, 0).map_err(err)?;
                self.q4
                    .engram_gather(
                        stream,
                        e.shape,
                        table,
                        &self.engram_rows,
                        &mut self.engram_emb,
                        rows.len(),
                    )
                    .map_err(err)?;
            }
            EngramTable::Host(_) | EngramTable::Mapped(_) => {
                embedding.clear();
                model.host_rows(e, rows, embedding);
                Cuda::copy_from_host(stream, embedding, &mut self.engram_emb, 0).map_err(err)?;
            }
        }
        let emb = e.shape.embedding();
        if let (Some(half), Some(key), Some(value)) = (&mut self.half, e.key.half(), e.value.half())
        {
            // One rounding of the embedding to fp16 serves both.
            half.stage(stream, &self.engram_emb, t * emb).map_err(err)?;
            half.project(stream, key, &mut self.engram_key, emb, g.wide(), t)
                .map_err(err)?;
            half.project(stream, value, &mut self.engram_value, emb, g.hidden, t)
                .map_err(err)?;
            return self.engram_gate(stream, model, e);
        }
        self.gdn
            .project(
                stream,
                e.key.view()?,
                &self.engram_emb,
                &mut self.engram_key,
                emb,
                g.wide(),
                t,
            )
            .map_err(err)?;
        self.gdn
            .project(
                stream,
                e.value.view()?,
                &self.engram_emb,
                &mut self.engram_value,
                emb,
                g.hidden,
                t,
            )
            .map_err(err)?;
        self.engram_gate(stream, model, e)
    }

    /// The n-gram embedding's gate over the projected key and value.
    pub(super) fn engram_gate(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        e: &EngramWeights,
    ) -> Result<(), Qwen4Error> {
        self.q4
            .engram_gate(
                stream,
                model.streams,
                &self.engram_key,
                &self.engram_value,
                &self.residual,
                &e.norm_key,
                &e.norm_query,
                &e.norm_conv,
                &mut self.engram_gate,
                &mut self.engram_gated,
                &mut self.engram_normalized,
                self.rows,
                model.eps,
            )
            .map_err(err)?;
        Ok(())
    }

    /// The n-gram embedding, added to `self.residual` in place.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn engram(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        e: &EngramWeights,
        state: &mut Qwen4State,
        tokens: &[u32],
        layer: usize,
        on: Waypoint<'_>,
    ) -> Result<(), Qwen4Error> {
        let (t, g) = (self.rows, model.streams);
        let heads = e.shape.heads;
        let ngram = e.config.ngram as usize;

        // Hash each position's window: its own token, then its predecessors
        // from this pass or from the sequence's last tokens.
        let HostRows { table, window, .. } = &mut self.host;
        table.resize(t * heads, 0);
        window.resize(ngram, None);
        for (i, out) in table.chunks_mut(heads).enumerate() {
            for (s, w) in window.iter_mut().enumerate() {
                *w = if s <= i {
                    Some(tokens[i - s])
                } else {
                    // `s - i` positions before this pass began.
                    state
                        .recent
                        .len()
                        .checked_sub(s - i)
                        .map(|at| state.recent[at])
                };
            }
            e.config.rows(window, out);
        }

        self.engram_gated_values(stream, model, e)?;
        on("ple_embd", NO_LAYER, &self.engram_emb);
        on("ple_gate", layer, &self.engram_gate);
        on("ple_gated_value", layer, &self.engram_gated);
        let history = state
            .engram_history
            .as_mut()
            .expect("a state for a model with an n-gram embedding");
        self.q4
            .engram_conv(
                stream,
                g,
                e.shape,
                &self.engram_normalized,
                history,
                &e.conv,
                &self.engram_gated,
                &mut self.residual,
                &mut self.engram_conv,
                t,
            )
            .map_err(err)?;
        on("ple_conv_out", layer, &self.engram_conv);
        self.q4
            .engram_advance(stream, g, e.shape, history, &self.engram_normalized, t)
            .map_err(err)?;
        Ok(())
    }
}
