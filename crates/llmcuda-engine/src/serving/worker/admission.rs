//! Requests, until the device has them.

use llmcuda_grammar::ToolConstraint;
use llmcuda_sched::error::AdmissionError;
use llmcuda_sched::request::{NewRequest, RequestId};

use super::error::WorkerExecutionError;
use super::host::{PendingSequence, Worker};
use super::images::Encoding;
use crate::cache::snapshots::SequenceSnapshot;
use crate::sampling::SamplingParams;
use crate::serving::runtime::RuntimeError;

impl Worker {
    /// The request as this worker would take it: see
    /// [`llmcuda_sched::Capacity::capped`].
    pub(crate) fn capped(&self, req: &NewRequest) -> NewRequest {
        self.scheduler.capacity().capped(req)
    }

    /// Admit a request onto this worker.
    pub fn admit(&mut self, req: NewRequest) -> Result<RequestId, AdmissionError> {
        let id = self.scheduler.admit(req)?;
        self.post();
        Ok(id)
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
                encoding: Encoding::new(),
            },
        );
        self.post();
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
                encoding: Encoding::new(),
            },
        );
        self.post();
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
                encoding: Encoding::new(),
            },
        );
        self.post();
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
        self.post();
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
