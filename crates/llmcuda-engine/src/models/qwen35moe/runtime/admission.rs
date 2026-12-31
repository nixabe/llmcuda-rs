//! What the device thread asks of it: admission, steps, snapshots.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_grammar::ToolConstraint;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use llmcuda_sched::spec::SelfSpecFactory;
use smallvec::SmallVec;

use super::load::Qwen35MoeRuntime;
use super::sequence::{DecisionSequence, MtpSequence, RuntimeSequence};
use crate::cache::SequenceSave;
use crate::cache::snapshots::{SequenceSnapshot, SnapshotSlots};
use crate::cache::trail::Trail;
use crate::image::{ImagePlacement, SequenceImage, rope_delta_at, validate_placements};
use crate::models::qwen35moe::block::attention::KvCache;
use crate::models::qwen35moe::block::mtp::MtpBlockError;
use crate::sampling::{Sampler, SamplingParams};
use crate::serving::ModelRuntime;
use crate::serving::decision::DecisionSpans;
use crate::serving::runtime::{RuntimeError, RuntimeStep};

impl Qwen35MoeRuntime {
    /// Admit a sequence that will resume at `prefix`: what its images are
    /// read from.
    #[allow(clippy::too_many_arguments)]
    fn begin(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
        prefix: usize,
    ) -> Result<(), RuntimeError> {
        if self.sequences.contains_key(&req.id) {
            return Err(RuntimeError::DuplicateRequest(req.id));
        }
        if prompt.len() != req.prompt_tokens as usize {
            return Err(RuntimeError::PromptLength {
                declared: req.prompt_tokens,
                actual: prompt.len(),
            });
        }
        if let Some(&token) = prompt
            .iter()
            .find(|&&token| token < 0 || token as u32 >= self.vocab)
        {
            return Err(RuntimeError::TokenOutOfRange {
                token,
                vocab: self.vocab,
            });
        }
        let placements: Vec<ImagePlacement> = images.iter().map(|i| i.placement).collect();
        validate_placements(&placements, prompt.len()).map_err(RuntimeError::ImagePlacement)?;
        let image_embeds = self.encode_images(&images, prefix)?;
        // The batched verify writes its whole fixed window of K/V rows
        // before acceptance decides anything, so a drafting engine needs
        // scratch slots past the last real token: a sequence one emission
        // short of its output cap still runs a full-window verify. Without
        // this slack that last verify is a CacheExhausted error.
        let verify_slack = self.window.saturating_sub(1);
        let state = self
            .prefill
            .new_state(&self.stream, req.full_seq_len() as usize + verify_slack)?;
        let draft = Vec::with_capacity(self.window.saturating_sub(1));
        let spec = self.spec.as_ref().map(SelfSpecFactory::new_speculator);
        // The draft head's per-sequence state: its own KV cache and seed
        // hidden state. Admission-time allocation, like image embeddings —
        // never on the per-step path rule 6 governs. Image-bearing
        // sequences are excluded: the draft head embeds prompt token ids,
        // and image spans have no token ids to embed, only injected rows.
        let mtp = match &self.mtp {
            Some(rt) if images.is_empty() => Some(MtpSequence {
                cache: KvCache::new(
                    &self.stream,
                    &rt.config,
                    req.full_seq_len() as usize + rt.drafts,
                )
                .map_err(|e| RuntimeError::Mtp(MtpBlockError::Attention(e)))?,
                pending_h: Cuda::alloc_zeros::<f32>(&self.stream, rt.hidden)?,
            }),
            _ => None,
        };
        // Same admission-time allocation for the DFlash drafter's caches;
        // headroom for one full query block past the output cap, whose tail
        // is truncated rather than run out of slots.
        let dflash = match &self.dflash {
            Some(rt) if images.is_empty() => Some(
                rt.fwd
                    .new_cache(&self.stream, req.full_seq_len() as usize + rt.drafts + 1)?,
            ),
            _ => None,
        };
        self.sequences.insert(
            req.id,
            RuntimeSequence {
                state: Some(state),
                prompt,
                prefilled: 0,
                next_token: None,
                spec,
                mtp,
                dflash,
                draft,
                emitted: 0,
                max_output: req.max_output_tokens,
                trail: Trail::new(self.retention_interval, req.prompt_tokens as usize),
                sampler: (!sampling.is_greedy()).then(|| Sampler::new(sampling)),
                constraint,
                images: placements,
                image_embeds,
                decision: None,
            },
        );
        Ok(())
    }
}

impl ModelRuntime for Qwen35MoeRuntime {
    /// Never asked: this runtime serves every kind of request, a decision
    /// by a model without a decision head refused by name.
    fn refuse(&self, what: &str) -> RuntimeError {
        RuntimeError::Schema(format!("this model does not serve {what}"))
    }

    fn slots(&self) -> SnapshotSlots {
        self.snapshot_arena.slots()
    }

    fn admit(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<u32, RuntimeError> {
        self.begin(req, prompt, images, sampling, constraint, 0)?;
        Ok(0)
    }

    fn encode_image(&mut self, image: &SequenceImage) -> Result<Option<Arc<[f32]>>, RuntimeError> {
        let vision = self.vision.as_mut().ok_or(RuntimeError::VisionNotEnabled)?;
        let rows = vision.encode_to_host(&image.image);
        let rows = rows.map_err(|e| RuntimeError::Vision(e.to_string()))?;
        Ok(Some(rows.into()))
    }

    /// Admit with a prefix restored from pinned host memory.
    ///
    /// A snapshot covering the *entire* prompt hands the sequence its first
    /// output token via [`SequenceSnapshot::next_token`], which is only valid
    /// for a greedy consumer inheriting from a greedy producer; the engine's
    /// placement path is what guarantees a sampling request never gets here
    /// with such a snapshot.
    fn admit_restored(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        snapshot: Arc<SequenceSnapshot>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<bool, RuntimeError> {
        let prefix = snapshot.position();
        if prefix > prompt.len() {
            return Err(RuntimeError::SnapshotPrefix {
                snapshot: prefix,
                prompt: prompt.len(),
            });
        }
        self.begin(req, prompt, images, sampling, constraint, prefix)?;
        let seq = self
            .sequences
            .get_mut(&req.id)
            .expect("admit inserted the request");
        seq.state
            .as_mut()
            .expect("resident request has state")
            .restore(&self.stream, &snapshot)?;
        seq.prefilled = prefix;
        // The restored prefix may cover image spans; the rotary base for
        // whatever runs next lags the slot position by their accumulated
        // delta. (The prefill loop re-derives this per chunk; this covers
        // the full-restore case that goes straight to decode.)
        let delta = rope_delta_at(&seq.images, prefix);
        seq.state
            .as_mut()
            .expect("resident request has state")
            .set_rope_delta(delta);
        seq.trail.resume(Arc::clone(&snapshot));
        // Snapshots restore the target's state only; the draft-side caches
        // over the restored prefix were computed by whoever produced the
        // snapshot and are gone. Drafting over that hole would propose from
        // zeroed attention slots, so this sequence decodes plain instead.
        seq.mtp = None;
        seq.dflash = None;
        if prefix == seq.prompt.len() {
            seq.next_token = snapshot.next_token();
        }
        if let Some(spec) = &mut seq.spec {
            spec.observe_all(&seq.prompt[..prefix]);
        }
        Ok(true)
    }

    /// Admit a decision request: the prompt is prefilled with retention off,
    /// every position's final hidden state is kept, and the decision head
    /// scores the spans once the last chunk lands. Never decodes.
    ///
    /// `images` take the generation path's route — encoded here, injected
    /// and rotated per token in prefill — and their positions' hidden states
    /// enter the head's memory like any other; the reference reads every
    /// unmasked position (`ClefModel.forward` in `joint_schema_model.py`).
    fn admit_decision(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        spans: DecisionSpans,
    ) -> Result<(), RuntimeError> {
        if req.max_output_tokens != 0 {
            return Err(RuntimeError::Decision(
                "a decision request generates no tokens".into(),
            ));
        }
        if self.decision_head.is_none() {
            return Err(RuntimeError::Decision(
                "this model has no decision head".into(),
            ));
        }
        spans
            .validate(prompt.len())
            .map_err(RuntimeError::Decision)?;
        let hidden = Cuda::alloc_zeros::<f32>(&self.stream, prompt.len() * self.hidden)?;
        self.admit(req, prompt, images, SamplingParams::GREEDY, None)?;
        let seq = self
            .sequences
            .get_mut(&req.id)
            .expect("admit inserted the request");
        seq.trail.stop();
        // Neither drafter has anything to draft for a sequence that never
        // decodes, and both would cost a catch-up pass per chunk.
        seq.mtp = None;
        seq.dflash = None;
        seq.spec = None;
        seq.decision = Some(DecisionSequence { spans, hidden });
        Ok(())
    }

    fn remove(&mut self, id: RequestId) -> bool {
        self.sequences.remove(&id).is_some()
    }

    fn settle(&self) -> Result<(), RuntimeError> {
        Ok(Cuda::synchronize(&self.stream)?)
    }

    fn execute(&mut self, scheduled: BatchDescription) -> Result<RuntimeStep, RuntimeError> {
        let mut generated = SmallVec::new();
        let mut retained = SmallVec::new();
        let mut stopped = SmallVec::new();
        let mut decisions = SmallVec::new();
        self.execute_decodes(&scheduled, &mut generated, &mut retained, &mut stopped)?;
        for item in &scheduled.prefills {
            self.execute_prefill(
                item,
                scheduled.paced,
                &mut generated,
                &mut retained,
                &mut stopped,
                &mut decisions,
            )?;
        }
        // A generating sequence only reaches its output cap after its prompt
        // is in, so the prefill clause changes nothing for it; it is what
        // keeps a zero-output decision request alive until its last chunk.
        let completed: SmallVec<[RequestId; 3]> = self
            .sequences
            .iter()
            .filter_map(|(&id, seq)| {
                (seq.prefilled == seq.prompt.len() && seq.emitted >= seq.max_output).then_some(id)
            })
            .collect();
        for id in &completed {
            self.sequences.remove(id);
        }
        Ok(RuntimeStep {
            scheduled,
            generated,
            completed,
            stopped,
            retained,
            decisions,
        })
    }

    /// Capture a currently resident request at its exact computed position.
    fn snapshot(&self, id: RequestId) -> Result<Arc<SequenceSnapshot>, RuntimeError> {
        let seq = self
            .sequences
            .get(&id)
            .ok_or(RuntimeError::UnknownRequest(id))?;
        let state = seq.state.as_ref().ok_or(RuntimeError::UnknownRequest(id))?;
        let mut snapshot = self
            .snapshot_arena
            .lease(state.position(), seq.trail.newest().cloned())?;
        state.save(&self.stream, &mut snapshot)?;
        // A sampled sequence's pending token was drawn from *its* RNG; naming
        // it on the snapshot would hand that draw to whichever request resumes
        // here. Leave it unset — a consumer whose prompt ends exactly at this
        // snapshot is then refused the restore instead of inheriting it.
        if seq.sampler.is_none()
            && let Some(token) = seq.next_token
        {
            snapshot.set_next_token(token);
        }
        Ok(Arc::new(snapshot))
    }
}
