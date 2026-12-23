//! Requests, until the device has them.

use llmcuda_grammar::ToolConstraint;
use llmcuda_sched::error::AdmissionError;
use llmcuda_sched::request::{NewRequest, RequestId};

use super::error::WorkerExecutionError;
use super::host::{PendingSequence, Worker};
use crate::cache::snapshots::SequenceSnapshot;
use crate::sampling::SamplingParams;
use crate::serving::runtime::RuntimeError;

impl Worker {
    /// Cap a caller's speculative output ceiling at one slot's share.
    ///
    /// The request as this worker would take it.
    ///
    /// `max_output_tokens` is reserved in full, up front, and backed by real
    /// pages — so an agent that asks for 65,536 tokens and emits fifty holds
    /// 1.28 GiB of this card hostage for its whole life, and two of them are
    /// enough to make the third session queue behind them. The cap is on the
    /// reservation only: a sequence that genuinely runs that long stops on
    /// it and reports `length`, which is what llama.cpp does when a slot's
    /// context fills — it checks the prompt against the slot and treats
    /// `n_predict` purely as a stopping condition
    /// (`tools/server/server-context.cpp`, `slot.task->n_tokens() >=
    /// slot.n_ctx` and `server_slot::n_remaining`).
    ///
    /// A prompt that is already longer than the ceiling keeps a floor of one
    /// block, so this only ever lowers a speculative ceiling and never turns
    /// an admissible request into one that cannot generate at all. A request
    /// that asks for no output, a decision, is left as it is.
    pub(crate) fn capped(&self, req: &NewRequest) -> NewRequest {
        let ceiling = self.scheduler.per_slot_token_ceiling();
        let headroom = ceiling
            .saturating_sub(req.prompt_tokens)
            .max(self.scheduler.config().block_size());
        NewRequest {
            max_output_tokens: req.max_output_tokens.min(headroom),
            ..*req
        }
    }

    /// Admit a request onto this worker.
    pub fn admit(&mut self, req: NewRequest) -> Result<RequestId, AdmissionError> {
        self.scheduler.admit(req)
    }

    /// Admit both scheduler metadata and the actual prompt token ids.
    ///
    /// `sampling` is how this request's tokens are chosen;
    /// [`SamplingParams::GREEDY`] keeps the on-device argmax path.
    pub fn admit_tokens(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<crate::image::SequenceImage>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<RequestId, WorkerExecutionError> {
        self.validate_pending(req, &prompt, None)?;
        let id = self
            .scheduler
            .admit(req)
            .map_err(WorkerExecutionError::Admission)?;
        self.pending.insert(
            id,
            PendingSequence {
                request: req,
                prompt,
                images,
                snapshot: None,
                sampling,
                constraint,
                decision: None,
            },
        );
        Ok(id)
    }

    /// Admit a decision request: prefill only, never restored from a prefix.
    pub fn admit_decision(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<crate::image::SequenceImage>,
        spans: crate::serving::decision::DecisionSpans,
    ) -> Result<RequestId, WorkerExecutionError> {
        self.validate_pending(req, &prompt, None)?;
        let id = self
            .scheduler
            .admit(req)
            .map_err(WorkerExecutionError::Admission)?;
        self.pending.insert(
            id,
            PendingSequence {
                request: req,
                prompt,
                images,
                snapshot: None,
                sampling: SamplingParams::GREEDY,
                constraint: None,
                decision: Some(spans),
            },
        );
        Ok(id)
    }

    pub fn admit_tokens_restored(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<crate::image::SequenceImage>,
        snapshot: crate::cache::snapshots::ResumeHold,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<RequestId, WorkerExecutionError> {
        self.validate_pending(req, &prompt, Some(snapshot.snapshot()))?;
        let prefix = snapshot.snapshot().position() as u32;
        let id = self
            .scheduler
            .admit_with_prefix(req, prefix)
            .map_err(WorkerExecutionError::Admission)?;
        self.pending.insert(
            id,
            PendingSequence {
                request: req,
                prompt,
                images,
                snapshot: Some(snapshot),
                sampling,
                constraint,
                decision: None,
            },
        );
        Ok(id)
    }

    fn validate_pending(
        &self,
        req: NewRequest,
        prompt: &[i32],
        snapshot: Option<&SequenceSnapshot>,
    ) -> Result<(), WorkerExecutionError> {
        let vocab = self.vocab.ok_or(WorkerExecutionError::NotBound)?;
        if self.pending.contains_key(&req.id)
            || self.scheduler.is_waiting(req.id)
            || self.scheduler.is_running(req.id)
        {
            return Err(RuntimeError::DuplicateRequest(req.id).into());
        }
        if prompt.len() != req.prompt_tokens as usize {
            return Err(RuntimeError::PromptLength {
                declared: req.prompt_tokens,
                actual: prompt.len(),
            }
            .into());
        }
        if let Some(&token) = prompt
            .iter()
            .find(|&&token| token < 0 || token as u32 >= vocab)
        {
            return Err(RuntimeError::TokenOutOfRange { token, vocab }.into());
        }
        if let Some(snapshot) = snapshot
            && snapshot.position() > prompt.len()
        {
            return Err(RuntimeError::SnapshotPrefix {
                snapshot: snapshot.position(),
                prompt: prompt.len(),
            }
            .into());
        }
        Ok(())
    }

    /// Cancel a waiting or running request and release all of its state.
    pub fn cancel(&mut self, id: RequestId) -> bool {
        let pending = self.pending.remove(&id).is_some();
        let running = self.scheduler.is_running(id);
        if running && let Some(runtime) = &self.runtime {
            let _ = runtime.remove(id);
        }
        let cancelled = self.scheduler.cancel_request(id) || pending;
        if cancelled {
            self.release_cache(id);
        }
        cancelled
    }

    pub(super) fn reserve_cache(&mut self, id: RequestId) -> Result<(), WorkerExecutionError> {
        let blocks = self
            .scheduler
            .reserved_attention_blocks(id)
            .expect("a first prefill is running and has a scheduler reservation");
        let slot = self
            .reservations
            .iter_mut()
            .find(|slot| slot.request.is_none())
            .expect("scheduler width and reservation-slot count agree");
        self.attention_pool
            .alloc_into(blocks, &mut slot.attention)
            .map_err(WorkerExecutionError::Cache)?;
        match self.gdn_pool.alloc() {
            Ok(gdn) => {
                slot.request = Some(id);
                slot.gdn = Some(gdn);
                Ok(())
            }
            Err(error) => {
                self.attention_pool.free_blocks(slot.attention.drain(..));
                Err(WorkerExecutionError::Cache(error))
            }
        }
    }

    pub(super) fn release_cache(&mut self, id: RequestId) {
        let Some(slot) = self
            .reservations
            .iter_mut()
            .find(|slot| slot.request == Some(id))
        else {
            return;
        };
        self.attention_pool.free_blocks(slot.attention.drain(..));
        if let Some(gdn) = slot.gdn.take() {
            self.gdn_pool.free_block(gdn);
        }
        slot.request = None;
    }
}
