//! One scheduler step on the device.

use std::sync::Arc;
use std::time::Instant;

use llmcuda_sched::request::{BatchDescription, RequestId};
use tracing::debug;

use super::error::WorkerExecutionError;
use super::host::Worker;
use crate::cache::snapshots::SequenceSnapshot;
use crate::serving::Executed;
use crate::serving::runtime::DeviceStep;

impl Worker {
    pub fn snapshot(&self, id: RequestId) -> Result<Arc<SequenceSnapshot>, WorkerExecutionError> {
        self.runtime
            .as_ref()
            .ok_or(WorkerExecutionError::NotBound)?
            .snapshot(id)
            .map_err(WorkerExecutionError::Runtime)
    }

    /// Advance one scheduling step.
    pub fn step(&mut self) -> BatchDescription {
        let batch = self.scheduler.step();
        self.post();
        batch
    }

    /// Schedule and execute one live device step.
    pub fn step_device(&mut self) -> Result<DeviceStep, WorkerExecutionError> {
        self.scheduler.step_into(&mut self.batch_scratch);
        if self.runtime.is_none() {
            return Err(WorkerExecutionError::NotBound);
        }
        // Granted for prompt the runtime then said it already had.
        let mut not_run = 0;
        for index in 0..self.batch_scratch.prefills.len() {
            let id = self.batch_scratch.prefills[index].id;
            if self.pending.contains_key(&id) {
                self.reserve_cache(id)?;
                let pending = self
                    .pending
                    .remove(&id)
                    .expect("pending request was checked above");
                let runtime = self.runtime.as_ref().expect("runtime was checked above");
                let prompt_tokens = pending.request.prompt_tokens;
                match pending.snapshot {
                    _ if pending.decision.is_some() => runtime.admit_decision(
                        pending.request,
                        pending.prompt,
                        pending.images,
                        pending.decision.expect("guarded by the arm"),
                    )?,
                    Some(hold) => {
                        let started = Instant::now();
                        let copied = runtime.admit_restored(
                            pending.request,
                            pending.prompt,
                            pending.images,
                            Arc::clone(hold.snapshot()),
                            pending.sampling,
                            pending.constraint,
                        )?;
                        if copied {
                            let seconds = started.elapsed().as_secs_f64();
                            self.board.restored(hold.snapshot().position(), seconds);
                        }
                    }
                    None => {
                        let computed = runtime.admit(
                            pending.request,
                            pending.prompt,
                            pending.images,
                            pending.sampling,
                            pending.constraint,
                        )?;
                        // A runtime that resumed a sequence of its own: the
                        // scheduler learns of it only now, its first grant
                        // already made, and counts the prefix from here.
                        if computed > 0 {
                            self.scheduler.credit_prefix(id, computed);
                            let granted = self.batch_scratch.prefills[index].tokens;
                            not_run +=
                                granted.saturating_sub(prompt_tokens.saturating_sub(computed));
                        }
                    }
                }
            }
        }
        let batch = std::mem::take(&mut self.batch_scratch);
        let settle = self.scheduler.paces(&batch);
        let started = Instant::now();
        let Executed { mut step, behind } = self
            .runtime
            .as_ref()
            .expect("runtime was checked above")
            .execute(batch, settle)
            .map_err(WorkerExecutionError::Runtime)?;
        // What this step took, and not those it was given behind.
        let elapsed = started.elapsed().saturating_sub(behind);
        let prefill_tokens = step
            .scheduled
            .prefills
            .iter()
            .map(|p| p.tokens)
            .sum::<u32>()
            .saturating_sub(not_run);
        self.scheduler
            .observe_step(step.scheduled.decodes.len(), prefill_tokens, elapsed);
        // Prompt alone is not waited for a step at a time, but its last
        // piece yields a token, which is: the run up to there is timed.
        if step.scheduled.decodes.is_empty() {
            let (began, before) = self.prompt_run.unwrap_or((started, 0));
            let tokens = before + prefill_tokens;
            self.prompt_run = if step.generated.is_empty() {
                Some((began, tokens))
            } else {
                self.scheduler.observe_prompt_alone(tokens, began.elapsed());
                None
            };
        } else {
            self.prompt_run = None;
        }
        for decode in &step.scheduled.decodes {
            let emitted = step
                .generated
                .iter()
                .filter(|(id, _)| *id == decode.id)
                .count() as u32;
            if emitted > 1 {
                self.scheduler.advance_speculative(decode.id, emitted - 1);
            }
        }
        for &id in &step.completed {
            self.scheduler.finish_request(id);
            self.release_cache(id);
        }
        let decode_items = step.scheduled.decodes.len();
        let prefill_items = step.scheduled.prefills.len();
        // What the step actually carried. The scheduler's intent and the
        // engine's behaviour diverged more than once while this was being
        // tuned, and without this the only way to tell a shared step from a
        // serialized one was to infer it from client-side timings.
        if tracing::enabled!(tracing::Level::DEBUG) {
            debug!(
                devices = ?self.devices.ordinals(),
                decodes = decode_items,
                prefills = prefill_items,
                prefill_tokens,
                ms = elapsed.as_secs_f64() * 1e3,
                grants = ?step
                    .scheduled
                    .prefills
                    .iter()
                    .map(|p| (p.id.0, p.tokens))
                    .collect::<Vec<_>>(),
                running = self.scheduler.running_len(),
                waiting = self.scheduler.waiting_len(),
                "step"
            );
        }
        self.batch_scratch = std::mem::take(&mut step.scheduled);
        self.post();
        Ok(DeviceStep {
            decode_items,
            prefill_items,
            generated: step.generated,
            completed: step.completed,
            stopped: step.stopped,
            retained: step.retained,
            decisions: step.decisions,
        })
    }
}
