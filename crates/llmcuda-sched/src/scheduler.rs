//! Chunked prefill scheduler with admission control.
//!
//! Ported design, not code, from vLLM's `Scheduler.schedule()`
//! (`vllm/v1/core/sched/scheduler.py`): each step first batches every
//! decode-ready running request, then spends whatever token budget remains
//! on prefill — continuing any request already mid-chunk before admitting
//! new ones from the waiting queue — chunking the last request that
//! doesn't fit and leaving the rest for a later step. This pairs
//! compute-bound prefill with memory-bound decode in a single batch.
//!
//! Two things are simplified relative to a full production scheduler and
//! are called out where they matter: KV capacity is reserved for a
//! request's full worst-case lifetime (`prompt + max_output_tokens`) the
//! moment it is pulled from the waiting queue into the running batch,
//! rather than growing incrementally block-by-block as generation
//! proceeds; and speculative draft-token rejection is modeled only at the
//! token-budget level ([`crate::config::SchedulerConfig::tokens_per_decode_step`]),
//! not at the level of discarding individual speculative KV blocks. Both
//! are noted again on the relevant methods below.

use std::collections::VecDeque;
use std::time::Duration;

use crate::config::SchedulerConfig;
use crate::error::AdmissionError;
use crate::outlook::{Capacity, Outlook, Session};
use crate::pace::Pace;
use crate::request::{BatchDescription, DecodeItem, NewRequest, PrefillItem, RequestId};

/// Scheduler-internal bookkeeping for one request. Not exposed directly —
/// callers see [`RequestId`] and the [`BatchDescription`] a step produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrackedRequest {
    id: RequestId,
    prompt_tokens: u32,
    max_output_tokens: u32,
    /// Tokens computed so far (prefill progress, then decode progress once
    /// this reaches `prompt_tokens`).
    computed_tokens: u32,
    /// Attention blocks reserved for this request's full potential
    /// lifetime. Zero while the request sits in the waiting queue; set the
    /// moment it is pulled into the running batch.
    blocks_reserved: u32,
}

impl TrackedRequest {
    fn full_seq_len(&self) -> u32 {
        self.prompt_tokens + self.max_output_tokens
    }

    fn is_decode_ready(&self) -> bool {
        self.computed_tokens >= self.prompt_tokens
    }
}

/// Chunked prefill scheduler.
///
/// Owns the waiting/running queues and a plain count of free attention
/// blocks (this crate's caller is expected to keep this in step with the
/// real [`llmcuda_cache::pool::BlockPool`]; the scheduler doesn't hold a live
/// pool itself so it stays testable without a GPU or a real cache).
pub struct Scheduler {
    config: SchedulerConfig,
    total_attention_blocks: u32,
    free_attention_blocks: u32,
    waiting: VecDeque<TrackedRequest>,
    running: Vec<TrackedRequest>,
    /// Rotating start for phase 2, so a step that cannot cover every
    /// prefilling session shorts a different one each time.
    prefill_cursor: usize,
    /// What steps have cost, for the prompt one may carry beside decodes.
    pace: Pace,
    /// Tokens requests lately generated before they ended.
    typical_output: Option<u32>,
}

/// How much of a step's token budget is held back for admission while a long
/// prefill is in flight, as a divisor: half of the budget.
///
/// A half rather than some smaller slice because of what the *runtime* does
/// with a grant. A prefill pass may not straddle a snapshot boundary, so with
/// a retention interval of 2048 the widest pass the engine ever issues is
/// 2048 — `-pc 4096` decomposes into two of them, never one wide pass. A
/// grant is therefore only as good as its alignment to that interval: 2048
/// lands as one full-width pass, while 3072 lands as one full-width pass plus
/// a 1024 remainder chopped into four 256-wide passes, because the prebuilt
/// tail shapes stop at 256.
///
/// So halving the budget is not the conservative choice between a quarter and
/// a half — at a 4096 budget it is the choice that keeps *both* the
/// continuing prefill and the newcomer on one aligned 2048-wide pass each,
/// where a quarter misaligns both. It applies only when the waiting queue is
/// non-empty, so it costs nothing in the throughput case.
const ADMISSION_RESERVE_FRACTION: u32 = 2;

impl Scheduler {
    pub fn new(config: SchedulerConfig, total_attention_blocks: u32) -> Self {
        Self {
            config,
            total_attention_blocks,
            free_attention_blocks: total_attention_blocks,
            waiting: VecDeque::new(),
            running: Vec::new(),
            prefill_cursor: 0,
            pace: Pace::for_config(&config),
            typical_output: None,
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    pub fn total_attention_blocks(&self) -> u32 {
        self.total_attention_blocks
    }

    pub fn free_attention_blocks(&self) -> u32 {
        self.free_attention_blocks
    }

    pub fn waiting_len(&self) -> usize {
        self.waiting.len()
    }

    pub fn running_len(&self) -> usize {
        self.running.len()
    }

    /// Every request it holds, running or waiting.
    pub fn requests(&self) -> impl Iterator<Item = RequestId> + '_ {
        self.running.iter().chain(&self.waiting).map(|r| r.id)
    }

    pub fn is_running(&self, id: RequestId) -> bool {
        self.running.iter().any(|r| r.id == id)
    }

    pub fn is_waiting(&self, id: RequestId) -> bool {
        self.waiting.iter().any(|r| r.id == id)
    }

    /// Attention blocks held for a running request's full lifetime.
    ///
    /// This is the single source of truth the worker uses to mirror the
    /// scheduler reservation into its physical attention-block pool.
    pub fn reserved_attention_blocks(&self, id: RequestId) -> Option<u32> {
        self.running
            .iter()
            .find(|request| request.id == id)
            .map(|request| request.blocks_reserved)
    }

    /// Account for additional target tokens accepted by one speculative
    /// decode step beyond the one token charged by [`Self::step`].
    pub fn advance_speculative(&mut self, id: RequestId, additional: u32) -> bool {
        let Some(req) = self.running.iter_mut().find(|req| req.id == id) else {
            return false;
        };
        req.computed_tokens = req
            .computed_tokens
            .saturating_add(additional)
            .min(req.full_seq_len());
        true
    }

    /// Account for `tokens` of a running request's prompt that its engine
    /// turned out to have computed already, learned after the request's
    /// first grant: a prefix it resumed from state of its own, where
    /// [`Self::admit_with_prefix`] is for one known at admission. The
    /// request's prompt is then complete that much sooner; a grant already
    /// made is the engine's to cut short at the prompt's end.
    pub fn credit_prefix(&mut self, id: RequestId, tokens: u32) -> bool {
        let Some(req) = self.running.iter_mut().find(|req| req.id == id) else {
            return false;
        };
        req.computed_tokens = req
            .computed_tokens
            .saturating_add(tokens)
            .min(req.prompt_tokens);
        true
    }

    /// Take back `tokens` of prompt the step just scheduled granted a request
    /// whose engine has something to do for it first: it keeps its place and
    /// its blocks, and is granted them again.
    pub fn take_back(&mut self, id: RequestId, tokens: u32) -> bool {
        let Some(req) = self.running.iter_mut().find(|req| req.id == id) else {
            return false;
        };
        req.computed_tokens = req.computed_tokens.saturating_sub(tokens);
        true
    }

    /// Learn that `decodes` sessions waited `elapsed` for work of a prompt's
    /// that is no pass: they have their share of the time after it.
    pub fn observe_apart(&mut self, decodes: usize, elapsed: Duration) {
        self.pace.observe_apart(decodes, elapsed);
    }

    /// Whether the time of a step is worth waiting for the device to know:
    /// one that carries prompt beside decodes, under a step limit or paid for
    /// with a share of the time.
    pub fn paces(&self, batch: &BatchDescription) -> bool {
        let timed = !self.config.max_step().is_zero() || self.config.decode_share() > 0;
        timed && !batch.decodes.is_empty() && batch.has_prefill()
    }

    /// Learn what a step cost, `prompt_tokens` of prompt actually run beside
    /// `decodes` sessions, its device work waited for where [`Self::paces`]
    /// asked that.
    pub fn observe_step(&mut self, decodes: usize, prompt_tokens: u32, elapsed: Duration) {
        self.pace.observe(decodes, prompt_tokens, elapsed);
    }

    /// What this can hold, whatever it holds now.
    pub fn capacity(&self) -> Capacity {
        Capacity {
            config: self.config,
            blocks: self.total_attention_blocks,
        }
    }

    /// Leave `outlook` as this stands, without allocating.
    pub fn outlook_into(&self, outlook: &mut Outlook) {
        let session = |r: &TrackedRequest, blocks| Session {
            prompt_left: r.prompt_tokens.saturating_sub(r.computed_tokens),
            generated: r.computed_tokens.saturating_sub(r.prompt_tokens),
            output_left: r
                .full_seq_len()
                .saturating_sub(r.computed_tokens.max(r.prompt_tokens)),
            blocks,
        };
        outlook.capacity = self.capacity();
        outlook.free_blocks = self.free_attention_blocks;
        outlook.running.clear();
        outlook
            .running
            .extend(self.running.iter().map(|r| session(r, r.blocks_reserved)));
        outlook.waiting.clear();
        outlook.waiting.extend(
            self.waiting
                .iter()
                .map(|r| session(r, self.attention_blocks_needed(r.full_seq_len()))),
        );
        outlook.pace.copy_from(&self.pace);
        outlook.typical_output = self.typical_output;
    }

    /// Learn what `tokens` of prompt cost in steps that decoded nothing.
    pub fn observe_prompt_alone(&mut self, tokens: u32, elapsed: Duration) {
        self.pace.observe_alone(tokens, elapsed);
    }

    fn attention_blocks_needed(&self, full_seq_len: u32) -> u32 {
        self.capacity().blocks_needed(full_seq_len)
    }

    /// Whether phase 3 of a step could actually admit somebody, checked
    /// before phases 1 and 2 spend the budget.
    ///
    /// The admission reserve is only worth holding if it can be spent. Phase
    /// 3 needs three things at once — a queued request, a free decode slot,
    /// and enough block headroom to take it without breaching the watermark —
    /// and this asks the same three questions in the same order, against the
    /// same state. Phases 1 and 2 move none of it: a decode step and a
    /// prefill continuation neither admit a request nor reserve a block, so
    /// the answer here is the answer phase 3 reaches.
    ///
    /// Gating the reserve on a non-empty queue alone is not enough. A worker
    /// running its full complement of sequences with a further request queued
    /// would hold back a slice of every step that phase 3 then refuses to
    /// spend, because `running.len() < max_concurrent_decodes` is already
    /// false — dead budget on every step until a slot frees, which is exactly
    /// when the queue is longest.
    fn admission_can_proceed(&self) -> bool {
        if self.running.len() >= self.config.max_concurrent_decodes() as usize {
            return false;
        }
        let Some(candidate) = self.waiting.front() else {
            return false;
        };
        let needed_blocks = self.attention_blocks_needed(candidate.full_seq_len());
        self.free_attention_blocks >= needed_blocks + self.admission_watermark()
    }

    /// The blocks an admission must leave free: the watermark while other
    /// sequences run, and none into an idle pool.
    ///
    /// The watermark is headroom for the sequences already running; with
    /// none, it protects nothing. Held into an idle pool it made a request
    /// that [`Self::admit`] accepts — one that needs no more blocks than
    /// exist — wait forever whenever it needed more than all of them less
    /// the watermark: a request for most of a one-slot context, or any
    /// request [`Self::per_slot_token_ceiling`] capped, sat queued with no
    /// error (784 blocks, a 7-block watermark, a request for 782).
    fn admission_watermark(&self) -> u32 {
        if self.running.is_empty() {
            0
        } else {
            self.config.watermark_blocks(self.total_attention_blocks)
        }
    }

    /// Whether [`Self::admit`] would accept this request, without enqueueing
    /// it.
    ///
    /// The router needs this to score a worker before committing a request to
    /// it, and it must not be a reimplementation of the rule: admission
    /// feasibility is AGENTS.md rule 4, and rule 4 lives here. Both this and
    /// [`Self::admit`] derive from
    /// [`Capacity::refusal`], so they cannot disagree.
    pub fn can_admit(&self, req: &NewRequest) -> bool {
        self.refusal_for(req).is_none()
    }

    /// Why [`Self::can_admit`] says no, or `None` if it says yes.
    ///
    /// The same checks [`Self::admit`] runs, in the same order, so the
    /// router can report the reason a request was turned away instead of
    /// only that it was. Without this the caller sees "every worker refused
    /// admission" and has to guess between a prompt that cannot fit and a
    /// queue that is full.
    pub fn refusal_for(&self, req: &NewRequest) -> Option<AdmissionError> {
        self.capacity().refusal(req, self.waiting.len())
    }

    /// See [`Capacity::per_slot_token_ceiling`].
    pub fn per_slot_token_ceiling(&self) -> u32 {
        self.capacity().per_slot_token_ceiling()
    }

    /// Admit a request into the waiting queue.
    ///
    /// AGENTS.md rule 4: rejects the request if its *full* potential
    /// lifetime (`prompt_tokens + max_output_tokens`) could never fit in
    /// the pool's total capacity, regardless of how small its first chunk
    /// is. Chunked prefill splits compute, not memory — a request that will
    /// eventually need more blocks than exist must never be admitted, or it
    /// over-commits capacity the moment later chunks (or its own decode
    /// phase) need room that was never actually available.
    ///
    /// This is a feasibility check against total capacity, not a
    /// reservation — blocks are actually reserved (and checked against
    /// current free capacity plus watermark headroom) when the request is
    /// pulled from the waiting queue into the running batch in [`Self::step`].
    pub fn admit(&mut self, req: NewRequest) -> Result<RequestId, AdmissionError> {
        self.admit_with_prefix(req, 0)
    }

    /// Admit a request whose first `computed_prefix` prompt tokens have been
    /// restored from a shared cache snapshot.
    pub fn admit_with_prefix(
        &mut self,
        req: NewRequest,
        computed_prefix: u32,
    ) -> Result<RequestId, AdmissionError> {
        if computed_prefix > req.prompt_tokens {
            return Err(AdmissionError::InvalidReusablePrefix {
                prefix_tokens: computed_prefix,
                prompt_tokens: req.prompt_tokens,
            });
        }
        if let Some(refusal) = self.refusal_for(&req) {
            return Err(refusal);
        }
        self.waiting.push_back(TrackedRequest {
            id: req.id,
            prompt_tokens: req.prompt_tokens,
            max_output_tokens: req.max_output_tokens,
            computed_tokens: computed_prefix,
            blocks_reserved: 0,
        });
        Ok(req.id)
    }

    /// Mark a request as finished, freeing its reserved blocks.
    ///
    /// Returns `false` if `id` was not a running request.
    pub fn finish_request(&mut self, id: RequestId) -> bool {
        if let Some(pos) = self.running.iter().position(|r| r.id == id) {
            let req = self.running.remove(pos);
            self.free_attention_blocks += req.blocks_reserved;
            let generated = req.computed_tokens.saturating_sub(req.prompt_tokens);
            if generated > 0 {
                self.typical_output = Some(match self.typical_output {
                    Some(before) => (3 * before + generated) / 4,
                    None => generated,
                });
            }
            true
        } else {
            false
        }
    }

    /// Cancel a request regardless of whether it is waiting or running.
    ///
    /// Running requests release their full-lifetime reservation. Waiting
    /// requests hold no blocks yet, but still need to be removed so a dropped
    /// client cannot consume a future serving slot.
    pub fn cancel_request(&mut self, id: RequestId) -> bool {
        if self.finish_request(id) {
            return true;
        }
        if let Some(pos) = self.waiting.iter().position(|request| request.id == id) {
            self.waiting.remove(pos);
            true
        } else {
            false
        }
    }

    /// Preempt a running request by recompute.
    ///
    /// Frees its reserved blocks, discards its progress
    /// (`computed_tokens = 0`), and re-queues it at the *front* of the
    /// waiting queue so it is the first candidate re-admitted once capacity
    /// allows. Recompute rather than swap-to-host: this project's shared
    /// prefix radix cache (`llmcuda_cache::radix::RadixTree`) already gives
    /// swap's main benefit — not redoing prefill work another request left
    /// cached — at lower overhead than moving KV to and from host memory.
    ///
    /// Returns `false` if `id` was not a running request.
    pub fn preempt(&mut self, id: RequestId) -> bool {
        if let Some(pos) = self.running.iter().position(|r| r.id == id) {
            let mut req = self.running.remove(pos);
            self.free_attention_blocks += req.blocks_reserved;
            req.blocks_reserved = 0;
            req.computed_tokens = 0;
            self.waiting.push_front(req);
            true
        } else {
            false
        }
    }

    /// Run one scheduling step, returning a description of the batch.
    ///
    /// Three phases, in order, sharing one token budget:
    ///
    /// 1. Every decode-ready running request is scheduled unconditionally.
    ///    Each consumes [`SchedulerConfig::tokens_per_decode_step`] tokens
    ///    of budget (the drafted case, not the accepted case — see
    ///    docs/SCHEDULER.md's speculative-decoding note).
    /// 2. Running requests still mid-prefill (chunked from an earlier step)
    ///    continue with whatever budget remains, before any new admission.
    /// 3. Waiting requests are pulled into the running batch and given
    ///    their first chunk, gated by a watermark: a request is only
    ///    admitted from the waiting queue if enough free blocks remain
    ///    *after* reserving its full worst-case lifetime and leaving the
    ///    configured watermark headroom free. This is what stops admission
    ///    from immediately re-triggering eviction/preemption of the very
    ///    requests already running.
    ///
    /// In phases 2 and 3, the first request whose remaining work exceeds
    /// the remaining budget is chunked (scheduled partially) and nothing
    /// further is scheduled in that phase — this is the "chunking the last
    /// request that does not fit" behavior docs/SCHEDULER.md describes.
    pub fn step(&mut self) -> BatchDescription {
        let mut batch = BatchDescription::default();
        self.step_into(&mut batch);
        batch
    }

    /// Allocation-free scheduler step when `batch` was reserved at startup.
    pub fn step_into(&mut self, batch: &mut BatchDescription) {
        batch.decodes.clear();
        batch.prefills.clear();
        let mut budget = self.config.token_budget();

        // Phase 1: every decode-ready running request, unconditionally.
        for req in self
            .running
            .iter_mut()
            .filter(|r| r.is_decode_ready() && r.computed_tokens < r.full_seq_len())
        {
            let cost = self.config.tokens_per_decode_step();
            if budget < cost {
                break;
            }
            batch.decodes.push(DecodeItem {
                id: req.id,
                tokens: cost,
            });
            req.computed_tokens += 1;
            budget -= cost;
        }

        // The sessions just scheduled have a share of the time, and the last
        // prompt beside them took more than its own: this step is theirs, and
        // running prompts and new requests alike have the next that is not.
        if self.pace.holds_prompt(batch.decodes.len()) {
            batch.paced = false;
            return;
        }

        // What is left is prompt's, and the sessions just scheduled wait for
        // it: no more than fits the step limit beside them. The limit is at
        // least one block, so a budget that holds a block beside every
        // decode (rule 3) still does.
        let mut prompt_budget = self.config.token_budget();
        let limit = self.pace.prompt_limit(batch.decodes.len());
        batch.paced = limit.is_some();
        if let Some(limit) = limit {
            budget = budget.min(limit);
            prompt_budget = prompt_budget.min(limit);
        }

        // How much of this step to hold back so a waiting request can start.
        //
        // Zero unless phase 3 can actually spend it, and that is the whole
        // point: with nobody admittable there is nobody to hold it for, the
        // chunk below takes the entire budget, and peak prefill throughput is
        // untouched. The reserve only exists in
        // the state that was pathological — a long prompt mid-flight and
        // somebody queued behind it who can be let in.
        //
        // Without it, a prefill longer than one step took the whole budget
        // every step until it finished, so phase 3 never ran and a newcomer's
        // time to first token became the *remaining* duration of whatever
        // large prompt happened to be in flight. Measured on a 63K-token
        // prompt, that was 0.0015 s idle against 29 s behind it.
        let admission_reserve = if self.admission_can_proceed() {
            prompt_budget / ADMISSION_RESERVE_FRACTION
        } else {
            0
        };

        // Phase 2: every request still mid-prefill shares the step.
        //
        // "Shares" is the whole point. A loop that stops at the first request
        // whose prompt does not fit in one step gives that request the entire
        // budget every step until it finishes, and every other admitted
        // session gets nothing. On one card with four sessions that produced
        // first tokens at 34, 71, 136 and 203 seconds: one prompt at a time
        // wearing three slots. A session
        // that is merely *admitted* is not a session that is running.
        //
        // Two things make sharing free rather than a trade. The grant is
        // capped at `prefill_slice`, which the server sets to the snapshot
        // retention interval — the widest pass the engine can issue anyway,
        // since a pass may not straddle a boundary — so the same tokens move
        // at the same width, merely spread across sessions. And the start
        // rotates, so when the budget covers fewer slices than there are
        // sessions, the shortfall lands on a different session each step
        // instead of always the last one.
        //
        // What it does change is the shape of latency: mean time-to-first-
        // token rises and the worst case falls. That is the right trade for
        // an interactive harness, where a session frozen for three minutes
        // reads as a hung engine.
        // Rotating, allocation-free walk over the running set. Indices
        // rather than a collected list because `step_into` is the
        // allocation-free path (rule 6) and three workers contending on the
        // host allocator produce latency spikes that read like GPU stalls.
        if !self.running.is_empty() {
            let slice = self.config.prefill_slice();
            let count = self.running.len();
            let start = self.prefill_cursor % count;
            let mut granted = false;
            for offset in 0..count {
                if budget == 0 {
                    break;
                }
                let spendable = budget.saturating_sub(admission_reserve);
                if spendable == 0 {
                    // The reserve is all that is left. Leave it for phase 3
                    // rather than spend it here; these requests continue next
                    // step, one step later than they would have.
                    break;
                }
                let req = &mut self.running[(start + offset) % count];
                if req.is_decode_ready() {
                    continue;
                }
                let remaining = req.prompt_tokens - req.computed_tokens;
                let chunk = remaining
                    .min(to_slice_end(req.computed_tokens, slice))
                    .min(spendable);
                if chunk == 0 {
                    continue;
                }
                batch.prefills.push(PrefillItem {
                    id: req.id,
                    tokens: chunk,
                });
                req.computed_tokens += chunk;
                budget -= chunk;
                granted = true;
            }
            if granted {
                // Advance by one so the session that went first this step
                // goes last next step.
                self.prefill_cursor = self.prefill_cursor.wrapping_add(1);
            }
        }

        // Phase 3: admit from the waiting queue, watermark-gated.
        //
        // Reached whatever phase 2 left, which under the sharing loop above
        // is the admission reserve plus anything the running sessions could
        // not use. It is deliberately not gated on whether phase 2 truncated
        // somebody: that gate would keep the reserve from ever being spent,
        // which is the starvation this reserve exists to prevent.
        while budget > 0 && self.running.len() < self.config.max_concurrent_decodes() as usize {
            let Some(candidate) = self.waiting.front() else {
                break;
            };
            let needed_blocks = self.attention_blocks_needed(candidate.full_seq_len());
            if self.free_attention_blocks < needed_blocks + self.admission_watermark() {
                // Not enough headroom to admit without breaching the
                // watermark reserve. Leave it queued for a later step
                // rather than thrash by admitting anyway.
                break;
            }

            let mut req = self
                .waiting
                .pop_front()
                .expect("front() just returned Some");
            self.free_attention_blocks -= needed_blocks;
            req.blocks_reserved = needed_blocks;

            let remaining = req.prompt_tokens - req.computed_tokens;
            // Capped by the same slice the running sessions get, so a
            // newcomer's first chunk is one aligned pass rather than a grant
            // whose remainder the runtime has to spend 256 tokens at a time.
            let slice = to_slice_end(req.computed_tokens, self.config.prefill_slice());
            let chunk = remaining.min(slice).min(budget);
            batch.prefills.push(PrefillItem {
                id: req.id,
                tokens: chunk,
            });
            req.computed_tokens += chunk;
            budget -= chunk;
            let truncated = chunk < remaining;
            self.running.push(req);
            if truncated {
                // One partially-prefilled newcomer per step. Admitting a
                // second would split the step between two prompts that both
                // then need several more, which is slower for both than
                // finishing one.
                break;
            }
        }
    }
}

/// How many tokens from `computed` a grant may run: to the next multiple of
/// `slice`, or without end when it is zero.
///
/// The slice is where a pass must stop whatever it was granted, so a grant
/// that starts short of one and is a whole slice long runs as two short
/// passes, and so does every one after it. A prompt that took smaller pieces
/// beside decodes is back on whole slices one grant after they end.
fn to_slice_end(computed: u32, slice: u32) -> u32 {
    if slice == 0 {
        u32::MAX
    } else {
        slice - computed % slice
    }
}

#[cfg(test)]
mod tests;
