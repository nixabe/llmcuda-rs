//! One scheduler step on the device.

use std::sync::Arc;
use std::time::Instant;

use llmcuda_sched::request::{BatchDescription, RequestId};
use smallvec::SmallVec;
use tracing::debug;

use super::error::WorkerExecutionError;
use super::host::{PendingSequence, Worker};
use crate::cache::snapshots::SequenceSnapshot;
use crate::serving::Executed;
use crate::serving::board::Totals;
use crate::serving::runtime::{DeviceStep, RuntimeError};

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
        let mut begun = SmallVec::new();
        let mut work = Totals::default();
        let mut index = 0;
        let mut encoded = false;
        while let Some(item) = self.batch_scratch.prefills.get(index) {
            let (id, granted) = (item.id, item.tokens);
            if self.pending.contains_key(&id) {
                // Its images first, one a step however many requests have
                // some: what it was granted waits, and it keeps its place.
                match self.encode_for(id, granted, &mut encoded) {
                    Ok(true) => {}
                    Ok(false) => {
                        self.scheduler.take_back(id, granted);
                        self.batch_scratch.prefills.remove(index);
                        continue;
                    }
                    Err(error @ RuntimeError::RuntimeStopped) => return Err(error.into()),
                    Err(error) => {
                        self.refuse(index, id, error);
                        continue;
                    }
                }
                self.reserve_cache(id)?;
                let pending = self.pending.remove(&id).expect("it was just seen");
                let prompt_tokens = pending.request.prompt_tokens;
                // What a snapshot holds is the scheduler's already.
                let restored = pending
                    .snapshot
                    .as_ref()
                    .map_or(0, |hold| hold.snapshot().position() as u32);
                let mut begin = |reused: u32| {
                    begun.push((id, reused));
                    work.requests += 1;
                    work.prompt_tokens += u64::from(prompt_tokens);
                    work.cached_tokens += u64::from(reused);
                };
                match self.hand_over(pending) {
                    // A runtime that resumed a sequence of its own: the
                    // scheduler learns of it only now, its first grant
                    // already made, and counts the prefix from here.
                    Ok(computed) if computed > 0 => {
                        begin(computed);
                        self.scheduler.credit_prefix(id, computed);
                        not_run += granted.saturating_sub(prompt_tokens.saturating_sub(computed));
                    }
                    Ok(_) => begin(restored),
                    // Without its thread the worker serves nobody.
                    Err(error @ RuntimeError::RuntimeStopped) => return Err(error.into()),
                    // Too long for the model's passes, or no room for its
                    // caches: that is this request's end, and nobody else's.
                    Err(error) => {
                        self.refuse(index, id, error);
                        continue;
                    }
                }
            }
            index += 1;
        }
        // An image was all there was to do.
        if encoded && self.batch_scratch.is_empty() {
            self.post();
            return Ok(DeviceStep {
                refused: std::mem::take(&mut self.refused),
                ..DeviceStep::default()
            });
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
        work.generated_tokens = step.generated.len() as u64;
        self.board.worked(work);
        Ok(DeviceStep {
            decode_items,
            prefill_items,
            generated: step.generated,
            completed: step.completed,
            stopped: step.stopped,
            retained: step.retained,
            decisions: step.decisions,
            refused: std::mem::take(&mut self.refused),
            begun,
        })
    }

    /// Let go of every request this worker had when a step failed, and say
    /// which they were: what the step would have given each is lost, so none
    /// of them can go on.
    pub(crate) fn abandon(&mut self) -> Vec<RequestId> {
        let refused = std::mem::take(&mut self.refused);
        let mut lost: Vec<RequestId> = self.scheduler.requests().collect();
        for &id in &lost {
            self.cancel(id);
        }
        lost.extend(refused.into_iter().map(|(id, _)| id));
        lost
    }

    /// Whether pending request `id`, `granted` tokens of its prompt, has no
    /// image left to encode. If it has, the next is encoded, unless `encoded`
    /// says this step has done one.
    fn encode_for(
        &mut self,
        id: RequestId,
        granted: u32,
        encoded: &mut bool,
    ) -> Result<bool, RuntimeError> {
        // A snapshot of a whole prompt leaves nothing to grant, nor to read.
        if granted == 0 || self.pending[&id].images.is_empty() {
            return Ok(true);
        }
        if *encoded {
            return Ok(false);
        }
        let Some(took) = self.encode_next(id)? else {
            return Ok(true);
        };
        *encoded = true;
        let decodes = self.batch_scratch.decodes.len();
        self.scheduler.observe_apart(decodes, took);
        // The time of a prompt that is running is not its own any more.
        self.prompt_run = None;
        Ok(false)
    }

    /// End request `id`, whose first grant is the step's prefill `index`: that
    /// is this request's end, and nobody else's.
    fn refuse(&mut self, index: usize, id: RequestId, error: RuntimeError) {
        self.cancel(id);
        self.batch_scratch.prefills.remove(index);
        self.refused.push((id, error));
    }

    /// Give the runtime a request that begins. Returns how many of its
    /// prompt's tokens the runtime already had computed.
    fn hand_over(&mut self, pending: PendingSequence) -> Result<u32, RuntimeError> {
        let runtime = self.runtime.as_ref().ok_or(RuntimeError::RuntimeStopped)?;
        let PendingSequence {
            request,
            prompt,
            images,
            snapshot,
            sampling,
            constraint,
            decision,
            encoding,
        } = pending;
        let (id, count, started) = (request.id, images.len(), Instant::now());
        if let Some(spans) = decision {
            runtime.admit_decision(request, prompt, images, spans)?;
            encoding.log(id, count, started.elapsed());
            return Ok(0);
        }
        let Some(hold) = snapshot else {
            let computed = runtime.admit(request, prompt, images, sampling, constraint)?;
            encoding.log(id, count, started.elapsed());
            return Ok(computed);
        };
        let held = Arc::clone(hold.snapshot());
        if runtime.admit_restored(request, prompt, images, held, sampling, constraint)? {
            let seconds = started.elapsed().as_secs_f64();
            self.board.restored(hold.snapshot().position(), seconds);
        }
        encoding.log(id, count, started.elapsed());
        Ok(0)
    }
}
