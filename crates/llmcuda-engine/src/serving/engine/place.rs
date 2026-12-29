//! Choosing a worker for a request.

use llmcuda_cache::radix::BlockHash;
use llmcuda_grammar::ToolConstraint;
use llmcuda_sched::error::AdmissionError;
use llmcuda_sched::request::{NewRequest, RequestId};
use smallvec::SmallVec;
use tracing::{debug, info};

use super::error::{EngineExecutionError, PlacementError};
use super::fleet::Engine;
use crate::cache::prefix::SequenceChain;
use crate::cache::{Held, PrefixCache, Prompt};
use crate::sampling::SamplingParams;
use crate::serving::board::Costs;
use crate::serving::router::{Candidate, Resume, RoutingError, choose, explain};
use crate::serving::worker::{Worker, WorkerId};

/// A placed request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement {
    /// Where it went.
    pub worker: WorkerId,
    /// Its scheduler-side identifier.
    pub request: RequestId,
    /// Prefix tokens this worker already held, so prefill can skip them.
    ///
    /// Already truncated to where it can resume.
    pub reusable_prefix_tokens: u32,
    /// The most tokens it may generate: what it asked for, or less where that
    /// is more than its slot has room for.
    pub output_ceiling: u32,
    /// Seconds to the first token, as the router estimated them.
    pub seconds: f64,
}

impl Engine {
    /// How every worker would answer a request, in their order.
    ///
    /// Exposed separately from [`Self::place`] so routing decisions can be
    /// inspected.
    pub fn candidates(&self, req: &NewRequest, block_hashes: &[BlockHash]) -> Vec<Candidate> {
        let prompt = Prompt {
            tokens: &[],
            images: &[],
            blocks: block_hashes,
        };
        self.candidates_for(prompt, &self.held(prompt, req), req)
    }

    /// What each backend's cards share of `prompt`, in `prefixes`' order.
    pub(super) fn held(&self, prompt: Prompt<'_>, req: &NewRequest) -> SmallVec<[Held; 2]> {
        self.prefixes
            .iter()
            .map(|(_, prefixes)| prefixes.held(prompt, req.full_seq_len() as usize))
            .collect()
    }

    pub(super) fn candidates_for(
        &self,
        prompt: Prompt<'_>,
        held: &[Held],
        req: &NewRequest,
    ) -> Vec<Candidate> {
        let measured: SmallVec<[Costs; 4]> = self.boards.iter().map(|b| b.costs()).collect();
        let costs = |kind| {
            let of_kind = self.alike.iter().zip(&measured);
            Costs::mean(of_kind.filter(|(k, _)| **k == kind).map(|(_, c)| *c))
        };
        self.boards
            .iter()
            .zip(self.group.iter().zip(&self.alike))
            .map(|(board, (&group, &kind))| board.candidate(prompt, held[group], req, costs(kind)))
            .collect()
    }

    /// Choose between `candidates`, say why, and tell the chosen worker's
    /// board that `req` is coming.
    pub(super) fn decide<'a>(
        &self,
        candidates: &'a [Candidate],
        req: &NewRequest,
    ) -> Result<&'a Candidate, PlacementError> {
        let index = choose(candidates).map_err(|error| refusal(error, candidates))?;
        let chosen = &candidates[index];
        if candidates.len() > 1 {
            info!(
                "request {} goes to {} ({}): {}",
                req.id.0,
                chosen.worker,
                chosen.devices,
                explain(candidates, req.prompt_tokens)
            );
        }
        self.boards[index].expect(req, req.prompt_tokens.saturating_sub(chosen.resume));
        Ok(chosen)
    }

    /// Admit onto the worker a request was routed to, or take it off that
    /// worker's board. With the output ceiling it was admitted at.
    pub(super) fn admit_on<E>(
        &self,
        worker: WorkerId,
        req: &NewRequest,
        admit: impl FnOnce(&mut Worker, NewRequest) -> Result<RequestId, E>,
    ) -> Result<(RequestId, u32), E> {
        let mut target = self
            .worker(worker)
            .expect("router returned a worker that exists");
        let capped = target.capped(req);
        if capped.max_output_tokens < req.max_output_tokens {
            debug!(
                request = req.id.0,
                requested = req.max_output_tokens,
                capped_to = capped.max_output_tokens,
                prompt_tokens = req.prompt_tokens,
                "output ceiling exceeds one slot's share; capping the reservation"
            );
        }
        let admitted = admit(&mut target, capped);
        if admitted.is_err() {
            target.board().forget(req.id, target.scheduler());
        }
        admitted.map(|id| (id, capped.max_output_tokens))
    }

    /// Route a request and admit it onto the chosen worker.
    ///
    /// `block_hashes` are the chained block hashes of the request's prompt,
    /// as produced by [`llmcuda_cache::radix::hash_block`].
    pub fn place(
        &self,
        req: NewRequest,
        block_hashes: &[BlockHash],
    ) -> Result<Placement, PlacementError> {
        let routing = self.placement.lock();
        let candidates = self.candidates(&req, block_hashes);
        let chosen = self.decide(&candidates, &req)?;
        drop(routing);
        let (request, output_ceiling) = self
            .admit_on(chosen.worker, &req, Worker::admit)
            .map_err(PlacementError::Admission)?;
        Ok(Placement {
            worker: chosen.worker,
            request,
            reusable_prefix_tokens: chosen.resume,
            output_ceiling,
            seconds: chosen.seconds,
        })
    }

    /// Route and admit a request together with its tokenized prompt.
    ///
    /// The block hashes are derived here, from these tokens, rather than
    /// supplied: they are what the engine will later file this sequence's
    /// snapshots under, and a caller-supplied chain that disagreed with the
    /// tokens would publish a snapshot under a prefix it does not describe.
    /// See `SequenceChain`.
    pub fn place_tokens(
        &self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<crate::image::SequenceImage>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<Placement, EngineExecutionError> {
        let placements: Vec<crate::image::ImagePlacement> =
            images.iter().map(|i| i.placement).collect();
        debug_assert!(
            crate::image::validate_placements(&placements, prompt.len()).is_ok(),
            "image placements must be validated at the server boundary"
        );
        let mut chain = SequenceChain::new(self.block_size, &prompt, &placements);
        // Claiming a snapshot for reuse is part of the same decision as
        // choosing a worker, so it is inside the routing lock too: two
        // handlers that both matched the same prefix must not both take it.
        let routing = self.placement.lock();
        let asked = Prompt {
            tokens: &prompt,
            images: &placements,
            blocks: chain.hashes(),
        };
        let held = self.held(asked, &req);
        // One a backend, held until the worker is chosen.
        let claimed: SmallVec<[_; 2]> = self
            .prefixes
            .iter()
            .map(|(_, prefixes)| prefixes.claim(chain.hashes(), prompt.len(), sampling.is_greedy()))
            .collect();
        let candidates = self.candidates_for(asked, &held, &req);
        let chosen = self
            .decide(&candidates, &req)
            .map_err(EngineExecutionError::Placement)?;
        drop(routing);
        let worker = chosen.worker;
        let group = self.group[worker.0 as usize];
        let snapshot = claimed
            .into_iter()
            .nth(group)
            .flatten()
            // Not where the card resumes as far by itself, or computes the
            // prompt sooner than it copies it.
            .filter(|_| matches!(chosen.from, Resume::Snapshot { .. }));
        // Where the attention match outruns the resume point, this sequence
        // is about to recompute a prefix someone else already had.
        let resumed = snapshot
            .as_ref()
            .map_or(0, |hold| hold.snapshot().position());
        let shared = self.prefixes(worker).retention_floor(held[group].matched);
        chain.set_junction((shared > resumed).then_some(shared));
        let (request, output_ceiling) = self
            .admit_on(worker, &req, |target, req| match snapshot {
                Some(snapshot) => target
                    .admit_tokens_restored(req, prompt, images, snapshot, sampling, constraint),
                None => target.admit_tokens(req, prompt, images, sampling, constraint),
            })
            .map_err(|source| EngineExecutionError::Worker { worker, source })?;
        let referenced = held[group].resume / self.block_size as usize;
        if referenced > 0 {
            let hashes = chain.hashes()[..referenced].to_vec();
            self.prefixes(worker).tree().incr_ref_chain(&hashes);
            self.request_refs.lock().insert((worker, request), hashes);
        }
        self.request_chains.lock().insert((worker, request), chain);
        Ok(Placement {
            worker,
            request,
            reusable_prefix_tokens: chosen.resume,
            output_ceiling,
            seconds: chosen.seconds,
        })
    }

    /// Place a decision request: a prefill-only sequence whose final hidden
    /// states the worker's decision head scores. It is routed like any
    /// request but never matched against the prefix cache — a restored
    /// prefix has no hidden states for the head to read — and it publishes
    /// no snapshots of its own. `images` are placed as
    /// [`Self::place_tokens`] places them.
    pub fn place_decision(
        &self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<crate::image::SequenceImage>,
        spans: crate::serving::decision::DecisionSpans,
    ) -> Result<Placement, EngineExecutionError> {
        debug_assert_eq!(req.max_output_tokens, 0, "a decision generates nothing");
        debug_assert!(
            crate::image::validate_placements(
                &images.iter().map(|i| i.placement).collect::<Vec<_>>(),
                prompt.len()
            )
            .is_ok(),
            "image placements must be validated at the server boundary"
        );
        let routing = self.placement.lock();
        let candidates = self.candidates(&req, &[]);
        let chosen = self
            .decide(&candidates, &req)
            .map_err(EngineExecutionError::Placement)?;
        drop(routing);
        let worker = chosen.worker;
        let (request, output_ceiling) = self
            .admit_on(worker, &req, |target, req| {
                target.admit_decision(req, prompt, images, spans)
            })
            .map_err(|source| EngineExecutionError::Worker { worker, source })?;
        Ok(Placement {
            worker,
            request,
            reusable_prefix_tokens: 0,
            output_ceiling,
            seconds: chosen.seconds,
        })
    }
}

/// Turn a routing refusal into the reason a worker actually gave.
///
/// `AllWorkersSaturated` says only that every worker declined, which is what
/// a caller was left to guess from. A full queue is the reason if it is
/// anyone's, since it passes; else the largest worker's is, which no other
/// could have taken the request over.
fn refusal(error: RoutingError, candidates: &[Candidate]) -> PlacementError {
    let rank = |refusal: &AdmissionError| match refusal {
        AdmissionError::WaitingQueueFull { .. } => u64::MAX,
        AdmissionError::ExceedsTotalCapacity { total_blocks, .. } => u64::from(*total_blocks),
        _ => 0,
    };
    candidates
        .iter()
        .filter_map(|c| c.refusal)
        .max_by_key(rank)
        .map_or(PlacementError::Routing(error), PlacementError::Admission)
}
