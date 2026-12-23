//! Decode steps, plain and over a drafted window.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_sched::request::{BatchDescription, RequestId};
use smallvec::SmallVec;

use super::load::Qwen35MoeRuntime;
use super::sequence::{DFlashRuntime, RuntimeSequence};
use crate::SequenceState;
use crate::cache::snapshots::SequenceSnapshot;
use crate::drafting::dflash::DFlashError;
use crate::models::qwen35moe::forward::WaypointStage;
use crate::serving::runtime::RuntimeError;

impl Qwen35MoeRuntime {
    pub(super) fn execute_decodes(
        &mut self,
        scheduled: &BatchDescription,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        retained: &mut SmallVec<[(RequestId, Arc<SequenceSnapshot>); 8]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
    ) -> Result<(), RuntimeError> {
        let width = scheduled.decodes.len();
        if width == 0 {
            return Ok(());
        }
        if width > self.max_batch {
            return Err(RuntimeError::BatchTooWide {
                requested: width,
                maximum: self.max_batch,
            });
        }

        // Moving the states out avoids aliasing the pass and the request map.
        // Device allocations keep stable addresses when their owning Rust
        // values move, which is the property Forward's state split relies on.
        let mut owned: SmallVec<[(RequestId, RuntimeSequence); 3]> = SmallVec::new();
        for item in &scheduled.decodes {
            let seq = self
                .sequences
                .remove(&item.id)
                .ok_or(RuntimeError::UnknownRequest(item.id))?;
            owned.push((item.id, seq));
        }

        for (_, seq) in &mut owned {
            seq.draft.clear();
        }
        // The MTP head drafts for every eligible sequence in one chained
        // batch; the n-gram speculator proposes per sequence. The two are
        // mutually exclusive by configuration, so exactly one fills drafts.
        if self.mtp.is_some() {
            self.mtp_draft_chain(&mut owned)?;
        }
        if self.dflash.is_some() {
            self.dflash_draft(&mut owned)?;
        }
        for (_, seq) in &mut owned {
            if let Some(spec) = &mut seq.spec {
                spec.propose_into(&mut seq.draft);
            }
            let remaining_after_plain = seq.max_output.saturating_sub(seq.emitted + 1) as usize;
            seq.draft.truncate(remaining_after_plain);
            // A verify step advances up to `draft + 1` positions at once;
            // capping the draft at the next retention boundary means the
            // step can land exactly on it but never skip it, so retained
            // snapshots keep their every-`retention_interval` cadence.
            let position = seq
                .state
                .as_ref()
                .expect("resident sequence has state")
                .position();
            seq.draft
                .truncate(seq.trail.before_boundary(position, usize::MAX) - 1);
            // llama.cpp's n_min, applied to what actually survived every
            // truncation: a window this short is not worth its verify pass.
            if seq.draft.len() < self.draft_n_min {
                seq.draft.clear();
            }
        }

        // Drafted tokens are fed through a single batched verify pass when
        // one was built: every sequence's whole window shares one weight
        // read, which is the speculative saving the round-gated loop below
        // never had. Empty drafts (or no verify pass) fall through to the
        // plain captured batch-decode round — except under MTP, where a
        // sequence with a draft head always takes the verify step even with
        // an empty (boundary-truncated) draft, because only the verify
        // pass's `final_norm` can refresh its seed hidden state exactly.
        if self.verify[width].is_some()
            && owned
                .iter()
                .any(|(_, seq)| !seq.draft.is_empty() || seq.mtp.is_some() || seq.dflash.is_some())
        {
            let result = self.verify_decode_step(&mut owned, generated, retained, stopped);
            for (id, seq) in owned {
                self.sequences.insert(id, seq);
            }
            return result;
        }

        // Round zero is the normal N-wide decode. Sequences whose draft token
        // matches stay active for another target-model round; mismatches stop
        // immediately with the target token. Full acceptance runs one final
        // round to obtain the standard speculative bonus token.
        let mut active: SmallVec<[usize; 3]> = (0..width).collect();
        let mut outputs = std::mem::take(&mut self.sampled);
        let mut round = 0usize;
        while !active.is_empty() {
            let mut inputs: SmallVec<[i32; 3]> = SmallVec::new();
            let mut states: SmallVec<[SequenceState; 3]> = SmallVec::new();
            for &index in &active {
                let id = owned[index].0;
                let seq = &mut owned[index].1;
                inputs.push(seq.next_token.ok_or(RuntimeError::UnknownRequest(id))?);
                states.push(seq.state.take().ok_or(RuntimeError::UnknownRequest(id))?);
            }
            let active_ids: SmallVec<[RequestId; 3]> =
                active.iter().map(|&index| owned[index].0).collect();
            let width = active.len();
            let pass = self.decode[width]
                .as_mut()
                .expect("every serving width was prebuilt");
            let graph_matches = self.graphs[width]
                .as_ref()
                .is_some_and(|(ids, _)| ids == &active_ids);
            if !graph_matches {
                let graph = pass.capture_batch_step(&self.stream, &mut states)?;
                self.graphs[width] = Some((active_ids, graph));
            }
            let replay = pass.replay_batch_step_into(
                &self.stream,
                &mut states,
                &self.graphs[width]
                    .as_ref()
                    .expect("graph installed above")
                    .1,
                &inputs,
                &mut outputs,
            );
            if let Err(error) = replay {
                outputs.clear();
                self.sampled = outputs;
                return Err(error.into());
            }

            // Host sampling overrides the device argmax verdict, per sequence
            // that asked for it, before anything downstream reads `outputs`.
            // The replayed step has already synchronized for the argmax
            // read-back, so the logits rows are final. Draft acceptance below
            // stays exact under sampling: the emitted token *is* the target
            // model's draw, and a draft is accepted only by equaling it.
            //
            // A grammar-constrained sequence takes the same route for the
            // same reason: the device argmax chose from every token in the
            // vocabulary, and the tokens the tool-call grammar forbids have
            // to be excluded before anything is chosen at all.
            if active
                .iter()
                .any(|&index| owned[index].1.chooses_on_the_host())
            {
                let stream = Arc::clone(&self.stream);
                let mut host = std::mem::take(&mut self.host_logits);
                let mut scratch = std::mem::take(&mut self.sample_scratch);
                for (row, &index) in active.iter().enumerate() {
                    if !owned[index].1.chooses_on_the_host() {
                        continue;
                    }
                    let pass = self.decode[width]
                        .as_ref()
                        .expect("every serving width was prebuilt");
                    if let Err(error) = pass.read_batch_logits_row_into(&stream, row, &mut host) {
                        outputs.clear();
                        self.sampled = outputs;
                        self.host_logits = host;
                        self.sample_scratch = scratch;
                        return Err(error.into());
                    }
                    let chosen = host
                        .as_mut_slice()
                        .map(|logits| owned[index].1.choose(logits, &mut scratch));
                    match chosen {
                        Ok(token) => outputs[row] = token,
                        Err(error) => {
                            outputs.clear();
                            self.sampled = outputs;
                            self.host_logits = host;
                            self.sample_scratch = scratch;
                            return Err(error.into());
                        }
                    }
                }
                self.host_logits = host;
                self.sample_scratch = scratch;
            }
            // Every emitted token advances the grammar, whether or not this
            // step was masked: an idle constraint is watching for its
            // trigger, and it can only see one here.
            for (row, &index) in active.iter().enumerate() {
                owned[index].1.observe(outputs[row]);
            }

            let mut next_active: SmallVec<[usize; 3]> = SmallVec::new();
            for (((index, state), output), _) in active
                .into_iter()
                .zip(states)
                .zip(outputs.iter().copied())
                .zip(inputs)
            {
                let (id, seq) = &mut owned[index];
                seq.state = Some(state);
                let state = seq.state.as_ref().expect("state was restored above");
                if seq.trail.due(state.position()) {
                    // A sampled token is this sequence's own draw; recording
                    // it would let another request inherit it as a first
                    // output token. See `snapshot()`.
                    let next = seq.sampler.is_none().then_some(output);
                    let taken = seq
                        .trail
                        .take(state, &self.stream, &self.snapshot_arena, next)?;
                    retained.extend(taken.map(|snapshot| (*id, snapshot)));
                }
                seq.next_token = Some(output);
                if self.eos_tokens.contains(&output) {
                    seq.emitted = seq.max_output;
                    stopped.push(*id);
                    continue;
                }
                if let Some(spec) = &mut seq.spec {
                    spec.observe(output);
                }
                generated.push((*id, output));
                seq.emitted += 1;
                if seq.emitted < seq.max_output
                    && owned[index]
                        .1
                        .draft
                        .get(round)
                        .is_some_and(|&draft| draft == output)
                {
                    next_active.push(index);
                }
            }
            active = next_active;
            outputs.clear();
            round += 1;
        }
        self.sampled = outputs;

        for (id, seq) in owned {
            self.sequences.insert(id, seq);
        }
        Ok(())
    }

    /// One true speculative decode step: every scheduled sequence's window
    /// (`[id_last, draft...]`, padded with `id_last` where a draft came up
    /// short) through one batched verify pass, then per-sequence
    /// acceptance, rollback and bookkeeping.
    ///
    /// Emitted tokens are exactly the target model's own choices at every
    /// position — a draft is accepted only by equaling the target's
    /// argmax (or, for a sampling sequence, its own draw from the same
    /// logits row the plain path would have produced), and a rejected
    /// position emits the target's token in its place. What changes is the
    /// number of weight-read passes per emitted token, never the tokens.
    fn verify_decode_step(
        &mut self,
        owned: &mut SmallVec<[(RequestId, RuntimeSequence); 3]>,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        retained: &mut SmallVec<[(RequestId, Arc<SequenceSnapshot>); 8]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
    ) -> Result<(), RuntimeError> {
        let width = owned.len();
        let window = self.window;

        let mut ids: SmallVec<[i32; 16]> = SmallVec::new();
        let mut states: SmallVec<[SequenceState; 3]> = SmallVec::new();
        for (id, seq) in owned.iter_mut() {
            let last = seq.next_token.ok_or(RuntimeError::UnknownRequest(*id))?;
            ids.push(last);
            for j in 0..window - 1 {
                // Padding a short draft with `id_last` keeps the pass shape
                // fixed; the padded rows are never compared, never emitted,
                // and their state is rolled back by the commit below.
                ids.push(seq.draft.get(j).copied().unwrap_or(last));
            }
            states.push(seq.state.take().ok_or(RuntimeError::UnknownRequest(*id))?);
        }

        let pass = self.verify[width]
            .as_mut()
            .expect("caller checked the verify pass exists");
        // Under DFlash the verify pass doubles as the feature source for the
        // *next* draft: its Moe waypoints at the tap layers stage the rows
        // the post-commit injection below turns into draft-cache K/V.
        let verify_rows: Result<Vec<i32>, RuntimeError> = match self.dflash.as_mut() {
            Some(rt) => {
                let mut tap_err: Option<DFlashError> = None;
                let DFlashRuntime { fwd, tap_at, .. } = rt;
                let stream = &self.stream;
                let rows = pass.run_batch_verify_with_stage_waypoints(
                    stream,
                    &mut states,
                    &mut self.verify_rings[..width],
                    &ids,
                    |layer, stage, buf| {
                        if tap_err.is_some() || stage != WaypointStage::Moe {
                            return;
                        }
                        if let Some(l) = layer
                            && let Some(&Some(tap)) = tap_at.get(l as usize)
                            && let Err(e) = fwd.stage_tap(stream, tap, buf, width * window)
                        {
                            tap_err = Some(e);
                        }
                    },
                );
                match (rows, tap_err) {
                    (Ok(rows), None) => Ok(rows),
                    (Ok(_), Some(e)) => Err(e.into()),
                    (Err(e), _) => Err(e.into()),
                }
            }
            None => pass
                .run_batch_verify(
                    &self.stream,
                    &mut states,
                    &mut self.verify_rings[..width],
                    &ids,
                )
                .map_err(RuntimeError::from),
        };
        let rows = match verify_rows {
            Ok(rows) => rows,
            Err(error) => {
                for ((_, seq), state) in owned.iter_mut().zip(states) {
                    seq.state = Some(state);
                }
                return Err(error);
            }
        };

        let stream = Arc::clone(&self.stream);
        let mut host = std::mem::take(&mut self.host_logits);
        let mut scratch = std::mem::take(&mut self.sample_scratch);
        let mut result = Ok(());
        for (s, mut state) in states.into_iter().enumerate() {
            let (id, seq) = &mut owned[s];
            if result.is_err() {
                // A failure on an earlier sequence: restore and skip, so
                // every sequence keeps its state even on the error path.
                seq.state = Some(state);
                continue;
            }
            let seq_rows = &rows[s * window..(s + 1) * window];
            let d_real = seq.draft.len();

            // The emissions, in order: accepted drafts then the bonus (or
            // the first mismatch's target token). For a sampling sequence
            // each row is drawn with its own sampler — the acceptance rule
            // is the same equality the round-gated path used, so sampling
            // stays exact: row `j`'s logits are conditioned on the drafted
            // prefix, which the loop has already proven equal to the
            // emitted prefix.
            let mut emit: SmallVec<[i32; 8]> = SmallVec::new();
            if seq.chooses_on_the_host() {
                let pass = self.verify[width].as_ref().expect("checked above");
                // Not a loop over `seq.draft`, which is why the range is
                // inclusive: it runs one row *past* the last draft to draw
                // the bonus token, and reaches `seq.draft[j]` only after
                // `j >= d_real` has short-circuited. Clippy reads the index
                // and proposes `seq.draft.iter().enumerate().take(d_real +
                // 1)`, which yields `d_real` items, drops the bonus row and
                // would make the verify step emit one token fewer than it
                // accepted.
                #[allow(clippy::needless_range_loop)]
                for j in 0..=d_real {
                    if let Err(error) =
                        pass.read_batch_logits_row_into(&stream, s * window + j, &mut host)
                    {
                        result = Err(error.into());
                        break;
                    }
                    // Whether the grammar was masking *before* this token
                    // decides whether the window may continue: a constraint
                    // that arms here did not get to constrain the rows after
                    // it, which the verify pass computed in one shot.
                    let was_masking = seq.is_masking();
                    let token = match host.as_mut_slice() {
                        Ok(logits) => seq.choose(logits, &mut scratch),
                        Err(error) => {
                            result = Err(error.into());
                            break;
                        }
                    };
                    seq.observe(token);
                    emit.push(token);
                    if j >= d_real || token != seq.draft[j] || (!was_masking && seq.is_masking()) {
                        break;
                    }
                }
                if result.is_err() {
                    seq.state = Some(state);
                    continue;
                }
            } else {
                // No sampler and no grammar: the device argmax already
                // decided every row, and acceptance is plain equality.
                let mut accepted = 0usize;
                while accepted < d_real && seq_rows[accepted] == seq.draft[accepted] {
                    accepted += 1;
                }
                emit.extend_from_slice(&seq.draft[..accepted]);
                emit.push(seq_rows[accepted]);
            }

            // llama.cpp's accept feedback, only for sequences that drafted
            // (its server calls `common_speculative_accept` only on slots
            // that speculated): `ngram-mod` counts low-acceptance streaks
            // toward a table reset, `ngram-map-*` caps the next draft from
            // this key at what the target just accepted. The count is
            // against the draft that actually ran, so a window the
            // retention boundary or `draft_n_min` shortened reports its
            // shortened length — these drafters only get more conservative
            // from that, and nothing they decide can change a token.
            if d_real > 0
                && let Some(spec) = &mut seq.spec
            {
                spec.accept(emit.len() - 1);
            }

            // A mid-window end-of-turn truncates the step at the eos: the
            // tokens before it are real inputs, the eos itself ends the
            // sequence exactly as it does on the plain decode path.
            let mut hit_eos = false;
            if let Some(at) = emit
                .iter()
                .position(|token| self.eos_tokens.contains(token))
            {
                emit.truncate(at + 1);
                hit_eos = true;
            }

            // Inputs folded for real: `id_last` plus every emitted token
            // except the last (which has not been fed back yet).
            let commit_positions = emit.len();
            let pos_before = state.position();
            {
                let pass = self.verify[width].as_ref().expect("checked above");
                if let Err(error) = pass.commit_verify_window(
                    &stream,
                    &mut state,
                    &self.verify_rings[s],
                    commit_positions,
                ) {
                    result = Err(error.into());
                    seq.state = Some(state);
                    continue;
                }
            }

            // DFlash: the freshly committed positions' tap rows (staged by
            // this verify pass) become real draft-cache context, replacing
            // whatever query-block K/V the last draft left in those slots.
            if let Some(cache) = seq.dflash.as_mut() {
                let rt = self
                    .dflash
                    .as_mut()
                    .expect("a sequence has draft caches only when DFlash is on");
                if let Err(error) =
                    rt.fwd
                        .inject_context(&stream, s * window, commit_positions, cache, pos_before)
                {
                    result = Err(error.into());
                    seq.state = Some(state);
                    continue;
                }
            }

            let last = *emit.last().expect("a verify step always emits");
            seq.next_token = Some(last);

            // The next draft chain's seed: the target's own hidden state at
            // the window row that produced `last`. Exactness never depends
            // on this — a stale seed can only cost acceptance rate — but
            // this row is exact, which is the point of always routing MTP
            // sequences through the verify step.
            if let Some(sm) = seq.mtp.as_mut() {
                let hidden = self
                    .mtp
                    .as_ref()
                    .expect("a sequence has a draft head only when MTP is on")
                    .hidden;
                let pass = self.verify[width].as_ref().expect("checked above");
                let row = (s * window + emit.len() - 1) * hidden;
                if let Err(error) = Cuda::copy(
                    &stream,
                    pass.final_norm(),
                    row,
                    &mut sm.pending_h,
                    0,
                    hidden,
                ) {
                    result = Err(error.into());
                    seq.state = Some(state);
                    continue;
                }
            }

            // Retention: the draft cap in `execute_decodes` means the step
            // can land exactly on a boundary but never cross it, so the
            // every-interval cadence holds. Same rules as the plain path:
            // sampled sequences record no next token on the snapshot.
            if seq.trail.due(state.position()) {
                let next = seq.sampler.is_none().then_some(last);
                match seq.trail.take(&state, &stream, &self.snapshot_arena, next) {
                    Ok(taken) => retained.extend(taken.map(|snapshot| (*id, snapshot))),
                    Err(error) => {
                        result = Err(error.into());
                        seq.state = Some(state);
                        continue;
                    }
                }
            }

            let real = if hit_eos {
                &emit[..emit.len() - 1]
            } else {
                &emit[..]
            };
            for &token in real {
                if let Some(spec) = &mut seq.spec {
                    spec.observe(token);
                }
                generated.push((*id, token));
                seq.emitted += 1;
            }
            if hit_eos {
                seq.emitted = seq.max_output;
                stopped.push(*id);
            }
            seq.state = Some(state);
        }
        self.host_logits = host;
        self.sample_scratch = scratch;
        result
    }
}
