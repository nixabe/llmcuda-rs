//! Choosing between the workers that could answer a request.
//!
//! Every worker holds a complete copy of the model, so any request can go to
//! any of them. Which one is a question of time: the worker expected to have
//! the first token soonest gets it. That is the part of the prompt it would
//! have to compute, at the speed its card has been computing prompts, behind
//! what it already has to do ([`llmcuda_sched::Outlook::first_token`]), and
//! what it takes to restore the rest. A conversation so goes back to the card
//! that holds it unless that card is busy for longer than another would need
//! to compute it again, and what no card holds goes where there is least to
//! do.

use llmcuda_sched::error::AdmissionError;

use crate::serving::worker::{DeviceId, WorkerId};

/// What a worker would resume a request from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resume {
    /// A sequence only this card has, or nothing.
    Kept,
    /// A snapshot in the memory every card of its backend shares: with its
    /// caches `copied` to this card, or only its state where the card still
    /// has a sequence of the same tokens.
    Snapshot { copied: bool },
}

/// How one worker would answer a request.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub worker: WorkerId,
    pub device: DeviceId,
    /// Prompt tokens it need not compute.
    pub resume: u32,
    /// Where they come from.
    pub from: Resume,
    /// Seconds until the first token, estimated.
    pub seconds: f64,
    /// Whether it could start at once: a free slot, and cache space.
    pub room: bool,
    /// Requests it has, waiting ones too.
    pub sessions: usize,
    /// Why it cannot take the request at all.
    pub refusal: Option<AdmissionError>,
}

/// Why routing produced no worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingError {
    /// There are no workers at all.
    NoWorkers,
    /// Every worker refused admission.
    ///
    /// Distinct from [`Self::NoWorkers`]: the fleet exists and is simply
    /// full, so the caller should queue the request rather than fail it.
    AllWorkersSaturated,
}

impl core::fmt::Display for RoutingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoWorkers => write!(f, "no workers registered"),
            Self::AllWorkersSaturated => {
                write!(f, "every worker refused admission; queue rather than fail")
            }
        }
    }
}

impl core::error::Error for RoutingError {}

impl Candidate {
    /// Prompt tokens whose caches are on its card already.
    fn on_card(&self) -> u32 {
        match self.from {
            Resume::Snapshot { copied: true } => 0,
            Resume::Kept | Resume::Snapshot { copied: false } => self.resume,
        }
    }
}

/// Estimates this close are alike: a twentieth, and a decode step or two.
/// Between such workers the one with fewer requests is chosen, whose next
/// tokens will come sooner as well, and then the one whose card has more of
/// the prompt, which leaves the others' caches for those they belong to.
fn alike(seconds: f64, least: f64) -> bool {
    seconds <= 1.05 * least + 0.03
}

/// The candidate a request goes to, by its index.
///
/// One that cannot take the request is not considered, and one without a
/// free slot or the cache space only when none has them: a request that
/// waits for a sequence to end waits for an unknown time.
pub fn choose(candidates: &[Candidate]) -> Result<usize, RoutingError> {
    if candidates.is_empty() {
        return Err(RoutingError::NoWorkers);
    }
    let able = || candidates.iter().filter(|c| c.refusal.is_none());
    let any_room = able().any(|c| c.room);
    let fit = |c: &&Candidate| c.refusal.is_none() && (c.room || !any_room);
    let least = candidates
        .iter()
        .filter(fit)
        .map(|c| c.seconds)
        .fold(f64::INFINITY, f64::min);
    candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| fit(c) && alike(c.seconds, least))
        // The first of equals, which keeps routing deterministic.
        .min_by(|(_, a), (_, b)| {
            (a.sessions.cmp(&b.sessions))
                .then(b.on_card().cmp(&a.on_card()))
                .then(a.seconds.total_cmp(&b.seconds))
        })
        .map(|(index, _)| index)
        .ok_or(RoutingError::AllWorkersSaturated)
}

/// Each candidate's part of a choice, for the log.
pub fn explain(candidates: &[Candidate], prompt_tokens: u32) -> String {
    let each = candidates.iter().map(|c| {
        let copied = c.from == Resume::Snapshot { copied: true };
        let kept = match (c.resume, copied) {
            (0, _) => "holds none".to_owned(),
            (n, true) => format!("restores {n} of {prompt_tokens}"),
            (n, false) => format!("holds {n} of {prompt_tokens}"),
        };
        let when = match (&c.refusal, c.room) {
            (Some(_), _) => "cannot take it".to_owned(),
            (None, true) => format!("{:.2} s", c.seconds),
            (None, false) => format!("full, {:.2} s", c.seconds),
        };
        format!("{} {kept}, {when}", c.worker)
    });
    each.collect::<Vec<_>>().join("; ")
}

#[cfg(test)]
mod tests;
