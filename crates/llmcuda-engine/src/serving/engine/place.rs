//! Choosing a worker for a request.

use llmcuda_cache::radix::BlockHash;
use llmcuda_grammar::ToolConstraint;
use llmcuda_sched::request::{NewRequest, RequestId};
use smallvec::SmallVec;
use tracing::debug;

use super::error::{EngineExecutionError, PlacementError};
use super::fleet::Engine;
use crate::cache::prefix::SequenceChain;
use crate::cache::{Held, PrefixCache, Prompt};
use crate::sampling::SamplingParams;
use crate::serving::router::{Routed, RoutingError, WorkerLoad, route};
use crate::serving::worker::WorkerId;

/// A placed request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement {
    /// Where it went.
    pub worker: WorkerId,
    /// Its scheduler-side identifier.
    pub request: RequestId,
    /// Prefix tokens this worker already held, so prefill can skip them.
    ///
    /// Already truncated to a GDN retention boundary by the prefix tree.
    pub reusable_prefix_tokens: u32,
    /// Router score, retained so a placement can be explained rather than
    /// merely observed.
    pub score: f64,
}

impl Engine {
    /// Score every worker against an incoming request.
    ///
    /// Exposed separately from [`Self::place`] so routing decisions can be
    /// inspected and logged. The prefix match is looked up once, in the shared
    /// tree, and is already truncated to a retention boundary.
    pub fn score_workers(&self, req: &NewRequest, block_hashes: &[BlockHash]) -> Vec<WorkerLoad> {
        let prompt = Prompt {
            tokens: &[],
            images: &[],
            blocks: block_hashes,
        };
        self.worker_loads(&self.held(prompt, req), req)
    }

    /// What each backend's workers hold of `prompt`, in `prefixes`' order.
    fn held(&self, prompt: Prompt<'_>, req: &NewRequest) -> SmallVec<[Held; 2]> {
        self.prefixes
            .iter()
            .map(|(_, prefixes)| prefixes.held(prompt, req.full_seq_len() as usize))
            .collect()
    }

    /// Every worker's load for a request of which its backend holds `held`.
    fn worker_loads(&self, held: &[Held], req: &NewRequest) -> Vec<WorkerLoad> {
        self.workers
            .iter()
            .zip(&self.group)
            .map(|(worker, &group)| worker.lock().load_for(held[group].resume as u32, req))
            .collect()
    }

    /// Cap a caller's speculative output ceiling at one slot's share.
    ///
    /// Returns what `max_output_tokens` was, when it had to be lowered.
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
    /// an admissible request into one that cannot generate at all.
    fn cap_output_reservation(&self, req: &mut NewRequest) -> Option<u32> {
        let worker = self.workers.first()?;
        let (ceiling, floor) = {
            let worker = worker.lock();
            (
                worker.scheduler().per_slot_token_ceiling(),
                worker.scheduler().config().block_size(),
            )
        };
        let headroom = ceiling.saturating_sub(req.prompt_tokens).max(floor);
        (req.max_output_tokens > headroom).then(|| {
            let requested = req.max_output_tokens;
            req.max_output_tokens = headroom;
            requested
        })
    }

    /// Turn a routing refusal into the reason a worker actually gave.
    ///
    /// `AllWorkersSaturated` says only that every worker declined, which is
    /// what a caller was left to guess from. The workers share a
    /// configuration, so the first one's refusal is the answer for all of
    /// them.
    fn routing_failure(&self, error: RoutingError, req: &NewRequest) -> PlacementError {
        if matches!(error, RoutingError::AllWorkersSaturated)
            && let Some(worker) = self.workers.first()
            && let Some(refusal) = worker.lock().scheduler().refusal_for(req)
        {
            return PlacementError::Admission(refusal);
        }
        PlacementError::Routing(error)
    }

    /// Route a request and admit it onto the chosen worker.
    ///
    /// `block_hashes` are the chained block hashes of the request's prompt,
    /// as produced by [`llmcuda_cache::radix::hash_block`].
    pub fn place(
        &self,
        mut req: NewRequest,
        block_hashes: &[BlockHash],
    ) -> Result<Placement, PlacementError> {
        self.cap_output_reservation(&mut req);
        let budget = self
            .workers
            .first()
            .map(|worker| worker.lock().scheduler().config().token_budget())
            .unwrap_or(0);

        let _routing = self.placement.lock();
        let loads = self.score_workers(&req, block_hashes);
        let Routed {
            worker,
            score,
            matched_tokens,
        } = route(&self.router, &loads, req.prompt_tokens, budget)
            .map_err(|error| self.routing_failure(error, &req))?;

        let request = self
            .worker(worker)
            .expect("router returned a worker that exists")
            .admit(req)
            .map_err(PlacementError::Admission)?;

        Ok(Placement {
            worker,
            request,
            reusable_prefix_tokens: matched_tokens,
            score,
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
        mut req: NewRequest,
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
        let budget = self
            .workers
            .first()
            .map(|worker| worker.lock().scheduler().config().token_budget())
            .unwrap_or(0);
        if let Some(requested) = self.cap_output_reservation(&mut req) {
            debug!(
                request = req.id.0,
                requested,
                capped_to = req.max_output_tokens,
                prompt_tokens = req.prompt_tokens,
                "output ceiling exceeds one slot's share; capping the reservation"
            );
        }
        let mut chain = SequenceChain::new(self.block_size, &prompt, &placements);
        // Claiming a snapshot for reuse is part of the same decision as
        // choosing a worker, so it is inside the routing lock too: two
        // handlers that both matched the same prefix must not both take it.
        let _routing = self.placement.lock();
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
            .map(|(_, prefixes)| prefixes.claim(chain.hashes()))
            .collect();
        let loads = self.worker_loads(&held, &req);
        let Routed {
            worker,
            score,
            matched_tokens,
        } = route(&self.router, &loads, req.prompt_tokens, budget)
            .map_err(|error| EngineExecutionError::Placement(self.routing_failure(error, &req)))?;
        let group = self.group[worker.0 as usize];
        let snapshot = claimed
            .into_iter()
            .nth(group)
            .flatten()
            // A snapshot covering the *whole* prompt supplies the first
            // output token through its recorded `next_token`. That inherited
            // token is only right when this request is greedy and the
            // recording sequence was too (a sampled producer records none) —
            // otherwise fall back to prefilling, which recomputes the final
            // logits so the token can be chosen properly.
            .filter(|hold| {
                hold.snapshot().position() < prompt.len()
                    || (sampling.is_greedy() && hold.snapshot().next_token().is_some())
            });
        // Where the attention match outruns the resume point, this sequence
        // is about to recompute a prefix someone else already had.
        let resumed = snapshot
            .as_ref()
            .map_or(0, |hold| hold.snapshot().position());
        let shared = self.prefixes(worker).retention_floor(held[group].matched);
        chain.set_junction((shared > resumed).then_some(shared));
        let request = {
            let mut target = self
                .worker(worker)
                .expect("router returned an existing worker");
            if let Some(snapshot) = snapshot {
                target.admit_tokens_restored(req, prompt, images, snapshot, sampling, constraint)
            } else {
                target.admit_tokens(req, prompt, images, sampling, constraint)
            }
        }
        .map_err(|source| EngineExecutionError::Worker { worker, source })?;
        let referenced = matched_tokens as usize / self.block_size as usize;
        if referenced > 0 {
            let hashes = chain.hashes()[..referenced].to_vec();
            self.prefixes(worker).tree().incr_ref_chain(&hashes);
            self.request_refs.lock().insert((worker, request), hashes);
        }
        self.request_chains.lock().insert((worker, request), chain);
        Ok(Placement {
            worker,
            request,
            reusable_prefix_tokens: matched_tokens,
            score,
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
        let budget = self
            .workers
            .first()
            .map(|worker| worker.lock().scheduler().config().token_budget())
            .unwrap_or(0);
        let _routing = self.placement.lock();
        let loads = self.score_workers(&req, &[]);
        let Routed {
            worker,
            score,
            matched_tokens,
        } = route(&self.router, &loads, req.prompt_tokens, budget)
            .map_err(|error| EngineExecutionError::Placement(self.routing_failure(error, &req)))?;
        let request = self
            .worker(worker)
            .expect("router returned an existing worker")
            .admit_decision(req, prompt, images, spans)
            .map_err(|source| EngineExecutionError::Worker { worker, source })?;
        Ok(Placement {
            worker,
            request,
            reusable_prefix_tokens: matched_tokens,
            score,
        })
    }
}
