//! What a worker tells the router without being asked.
//!
//! A worker is held for the whole of a GPU step, up to a second of one. The
//! router has to know every card's state to choose between them, so it reads
//! what each left on its board after its last step rather than wait for them
//! one after another.

use std::sync::{Arc, OnceLock};

use llmcuda_sched::Outlook;
use llmcuda_sched::outlook::Session;
use llmcuda_sched::request::{NewRequest, RequestId};
use llmcuda_sched::scheduler::Scheduler;
use parking_lot::Mutex;

use crate::cache::{Held, PrefixCache, Prompt};
use crate::serving::router::{Candidate, Resume};
use crate::serving::worker::{DeviceId, WorkerId};

/// How far one restore moves the estimate of what they take.
const RESTORE_WEIGHT: f64 = 0.5;

/// One worker's board.
pub(crate) struct Board {
    id: WorkerId,
    device: DeviceId,
    posted: Mutex<Posted>,
    /// The prefixes its card alone can resume. Set once it has a model that
    /// keeps any.
    kept_here: OnceLock<Arc<dyn PrefixCache + Send + Sync>>,
}

struct Posted {
    outlook: Outlook,
    /// Requests routed here that its scheduler does not have yet. They are
    /// in `outlook` too, so that the next request is not sent after them as
    /// if they were not coming.
    coming: Vec<(RequestId, Session)>,
    /// Seconds a token of a restored prefix takes to come back.
    restore_token: Option<f64>,
}

impl Board {
    pub(crate) fn new(id: WorkerId, device: DeviceId, scheduler: &Scheduler) -> Self {
        Self {
            id,
            device,
            posted: Mutex::new(Posted {
                outlook: Outlook::idle(scheduler.capacity()),
                coming: Vec::new(),
                restore_token: None,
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
            outlook, coming, ..
        } = &mut *posted;
        scheduler.outlook_into(outlook);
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
        posted.restore_token = Some(match posted.restore_token {
            Some(before) => before + RESTORE_WEIGHT * (each - before),
            None => each,
        });
    }

    /// What this card alone holds of `prompt`, for `req` as it would take it.
    fn kept(&self, prompt: Prompt<'_>, req: &NewRequest) -> Held {
        let full = self.posted.lock().outlook.capacity.capped(req);
        self.kept_here.get().map_or_else(Held::default, |kept| {
            kept.held(prompt, full.full_seq_len() as usize)
        })
    }

    /// How this worker would answer `req`, of whose `prompt` its backend's
    /// cards share `shared`.
    pub(crate) fn candidate(
        &self,
        prompt: Prompt<'_>,
        shared: Held,
        req: &NewRequest,
    ) -> Candidate {
        let kept = self.kept(prompt, req);
        let posted = self.posted.lock();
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
            let copy = shared.resume as f64 * posted.restore_token.unwrap_or(0.0);
            let restored = after(shared.resume).seconds + if here { 0.0 } else { copy };
            if here || restored < seconds {
                (resume, seconds) = (shared.resume, restored);
                from = Resume::Snapshot { copied: !here };
            }
        }
        Candidate {
            worker: self.id,
            device: self.device,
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
