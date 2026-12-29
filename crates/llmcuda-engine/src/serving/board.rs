//! What a worker tells the router without being asked.
//!
//! A worker is held for the whole of a GPU step, up to a second of one. The
//! router has to know every card's state to choose between them, so it reads
//! what each left on its board after its last step rather than wait for them
//! one after another.

use std::sync::{Arc, OnceLock};

use llmcuda_sched::Outlook;
use llmcuda_sched::outlook::Session;
use llmcuda_sched::pace::PromptCost;
use llmcuda_sched::request::{NewRequest, RequestId};
use llmcuda_sched::scheduler::Scheduler;
use parking_lot::Mutex;

use crate::cache::{Held, PrefixCache, Prompt};
use crate::serving::engine::WorkerStatus;
use crate::serving::router::{Candidate, Resume};
use crate::serving::worker::{Devices, WorkerId};

/// How far one restore moves the estimate of what they take.
const RESTORE_WEIGHT: f64 = 0.5;

/// What a card has been measured to take.
///
/// A choice between cards of one kind goes by the mean of what each
/// measured: what one happened to run last, a short prompt or a long one,
/// would otherwise pass for a difference in speed, and send a conversation
/// away from the card that has it.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Costs {
    prompt: PromptCost,
    /// Seconds a token of a restored prefix takes to come back.
    restore_token: Option<f64>,
}

impl Costs {
    pub(crate) fn mean(of: impl Iterator<Item = Self> + Clone) -> Self {
        let mean = |part: fn(&Self) -> Option<f64>| {
            let (mut sum, mut count) = (0.0, 0);
            for seconds in of.clone().filter_map(|costs| part(&costs)) {
                (sum, count) = (sum + seconds, count + 1);
            }
            (count > 0).then(|| sum / f64::from(count))
        };
        Self {
            prompt: PromptCost {
                beside: mean(|c| c.prompt.beside),
                alone: mean(|c| c.prompt.alone),
            },
            restore_token: mean(|c| c.restore_token),
        }
    }
}

/// What a worker has done since it started.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Totals {
    /// Requests it began on.
    pub requests: u64,
    /// Tokens of their prompts, and those of them that were computed for an
    /// earlier request.
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub generated_tokens: u64,
}

impl Totals {
    pub fn add(&mut self, more: Self) {
        self.requests += more.requests;
        self.prompt_tokens += more.prompt_tokens;
        self.cached_tokens += more.cached_tokens;
        self.generated_tokens += more.generated_tokens;
    }
}

/// One worker's board.
pub(crate) struct Board {
    id: WorkerId,
    devices: Devices,
    posted: Mutex<Posted>,
    /// The prefixes its card alone can resume. Set once it has a model that
    /// keeps any.
    kept_here: OnceLock<Arc<dyn PrefixCache + Send + Sync>>,
}

struct Posted {
    /// Its prompt cost is whatever the last choice went by; what this card
    /// measured is in `costs`.
    outlook: Outlook,
    /// Requests routed here that its scheduler does not have yet. They are
    /// in `outlook` too, so that the next request is not sent after them as
    /// if they were not coming.
    coming: Vec<(RequestId, Session)>,
    costs: Costs,
    totals: Totals,
    /// Whether its last step failed.
    failing: bool,
}

impl Board {
    pub(crate) fn new(id: WorkerId, devices: Devices, scheduler: &Scheduler) -> Self {
        Self {
            id,
            devices,
            posted: Mutex::new(Posted {
                outlook: Outlook::idle(scheduler.capacity()),
                coming: Vec::new(),
                costs: Costs::default(),
                totals: Totals::default(),
                failing: false,
            }),
            kept_here: OnceLock::new(),
        }
    }

    pub(crate) fn set_kept_here(&self, kept: Arc<dyn PrefixCache + Send + Sync>) {
        // A worker binds its device once.
        let _ = self.kept_here.set(kept);
    }

    /// Post how `scheduler` stands. One of those coming that it has now is
    /// no longer coming.
    pub(crate) fn post(&self, scheduler: &Scheduler) {
        let mut posted = self.posted.lock();
        let Posted {
            outlook,
            coming,
            costs,
            ..
        } = &mut *posted;
        scheduler.outlook_into(outlook);
        costs.prompt = outlook.pace.prompt_cost();
        coming.retain(|&(id, _)| !scheduler.is_waiting(id) && !scheduler.is_running(id));
        outlook.waiting.extend(coming.iter().map(|&(_, s)| s));
    }

    /// `req` is on its way here, `uncached` of its prompt to be computed.
    pub(crate) fn expect(&self, req: &NewRequest, uncached: u32) {
        let mut posted = self.posted.lock();
        let req = posted.outlook.capacity.capped(req);
        let session = posted.outlook.expect(&req, uncached);
        posted.coming.push((req.id, session));
    }

    /// `id` did not get here after all.
    pub(crate) fn forget(&self, id: RequestId, scheduler: &Scheduler) {
        self.posted.lock().coming.retain(|&(other, _)| other != id);
        self.post(scheduler);
    }

    /// Learn that `tokens` of a prefix took `seconds` to restore.
    pub(crate) fn restored(&self, tokens: usize, seconds: f64) {
        if tokens == 0 {
            return;
        }
        let each = seconds / tokens as f64;
        let mut posted = self.posted.lock();
        posted.costs.restore_token = Some(match posted.costs.restore_token {
            Some(before) => before + RESTORE_WEIGHT * (each - before),
            None => each,
        });
    }

    /// A step went through, and did `work`.
    pub(crate) fn worked(&self, work: Totals) {
        let mut posted = self.posted.lock();
        posted.totals.add(work);
        posted.failing = false;
    }

    pub(crate) fn failed(&self) {
        self.posted.lock().failing = true;
    }

    /// How it stands, on a card called `card`.
    pub(crate) fn status(&self, card: String) -> WorkerStatus {
        let posted = self.posted.lock();
        let outlook = &posted.outlook;
        let config = &outlook.capacity.config;
        let tokens = |blocks: u32| u64::from(blocks) * u64::from(config.block_size());
        WorkerStatus {
            worker: self.id,
            devices: self.devices.clone(),
            card,
            slots: config.max_concurrent_decodes(),
            running: outlook.running.len(),
            waiting: outlook.waiting.len(),
            context_tokens: tokens(outlook.capacity.blocks),
            free_context_tokens: tokens(outlook.free_blocks),
            failing: posted.failing,
            totals: posted.totals,
        }
    }

    pub(crate) fn costs(&self) -> Costs {
        self.posted.lock().costs
    }

    /// What this card alone holds of `prompt`, for `req` as it would take it.
    fn kept(&self, prompt: Prompt<'_>, req: &NewRequest) -> Held {
        let full = self.posted.lock().outlook.capacity.capped(req);
        self.kept_here.get().map_or_else(Held::default, |kept| {
            kept.held(prompt, full.full_seq_len() as usize)
        })
    }

    /// How this worker would answer `req`, of whose `prompt` its backend's
    /// cards share `shared`, at the `costs` of its kind of card.
    pub(crate) fn candidate(
        &self,
        prompt: Prompt<'_>,
        shared: Held,
        req: &NewRequest,
        costs: Costs,
    ) -> Candidate {
        let kept = self.kept(prompt, req);
        let mut posted = self.posted.lock();
        posted.outlook.pace.set_prompt_cost(costs.prompt);
        let req = posted.outlook.capacity.capped(req);
        // At least the prompt's last token is run, whose logits choose the
        // first output.
        let after = |resume: usize| {
            let uncached = req.prompt_tokens.saturating_sub(resume as u32).max(1);
            posted.outlook.first_token(&req, uncached)
        };
        let own = after(kept.resume);
        let (mut resume, mut from, mut seconds) = (kept.resume, Resume::Kept, own.seconds);
        if shared.resume > kept.resume {
            // A snapshot goes further. This card may still have the caches
            // it was taken of, and then needs next to nothing of it; else
            // they are copied here, where that is sooner than computing them.
            let here = kept.matched >= shared.resume;
            let copy = shared.resume as f64 * costs.restore_token.unwrap_or(0.0);
            let restored = after(shared.resume).seconds + if here { 0.0 } else { copy };
            if here || restored < seconds {
                (resume, seconds) = (shared.resume, restored);
                from = Resume::Snapshot { copied: !here };
            }
        }
        Candidate {
            worker: self.id,
            devices: self.devices.clone(),
            resume: resume as u32,
            from,
            seconds,
            room: own.room,
            sessions: posted.outlook.sessions(),
            refusal: posted
                .outlook
                .capacity
                .refusal(&req, posted.outlook.waiting.len()),
        }
    }
}
