//! Cache-aware request routing across workers.
//!
//! Three workers each hold a complete copy of the model, so any request can go
//! to any of them and the answer is identical. Routing is purely a cost
//! question: which worker will compute this request most cheaply, accounting
//! for what it already has cached and how loaded it already is.
//!
//! The scoring function is
//!
//! ```text
//! score(w) = a * prefix_match(w)
//!          - b * queue_pressure(w)
//!          - c * kv_utilization(w)
//!          - d * resident_sequences(w)
//! ```
//!
//! Cache affinity pulls a request toward the worker holding its prefix; the
//! load terms push back when that worker is busy. Without the load terms a
//! popular prefix would pin all traffic to one card while two sit idle.
//!
//! That is not hypothetical, and the first three terms did not prevent it.
//! Queue pressure counts work *scheduled but not yet computed*, so a sequence
//! that has finished prefill and is decoding barely registers, and KV
//! utilization moves too slowly to matter at the context sizes one card
//! holds. Three agents sharing a system prompt therefore piled onto whichever
//! worker warmed it first, and two cards idled. `resident_sequences` is the
//! term that actually balances: it counts requests.

use crate::serving::worker::WorkerId;

/// Weights for the routing score.
///
/// The cache and load *fractions* are normalized to roughly `[0, 1]` before
/// weighting (see [`WorkerLoad`]), which is what makes those coefficients
/// comparable to each other. Scoring raw token counts against a utilization
/// fraction would make the weights carry units and the balance impossible to
/// reason about.
///
/// `residency_weight` is the deliberate exception: it multiplies a raw count
/// of sequences, not a fraction. Normalizing it by the slot count would make
/// the guarantee below depend on `--slots-per-worker`, since one sequence
/// would be worth `1 / slots` and a large slot count would shrink it back
/// under cache affinity. A raw count keeps one sequence worth the same
/// everywhere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouterConfig {
    /// `a` — reward for holding a prefix of the incoming request.
    pub prefix_weight: f64,
    /// `b` — penalty for already-queued work.
    pub queue_weight: f64,
    /// `c` — penalty for a nearly-full KV pool.
    pub kv_weight: f64,
    /// `d` — penalty per sequence already assigned to this worker.
    pub residency_weight: f64,
}

impl RouterConfig {
    /// Starting weights.
    ///
    /// Prefix affinity dominates because avoiding prefill is worth far more
    /// than balancing a few queued tokens: a 32K prefix hit saves 32K tokens
    /// of compute, while a slightly longer queue costs milliseconds. KV
    /// utilization is weighted between the two because running a pool to
    /// exhaustion causes preemption, whose cost is not local to this request.
    ///
    /// These are tuning parameters, not constants. They trade
    /// time-to-first-token against inter-token latency, and the right balance
    /// depends on traffic shape — in particular on how much prefix sharing
    /// the workload actually exhibits.
    pub const fn balanced() -> Self {
        Self {
            prefix_weight: 1.0,
            queue_weight: 0.3,
            kv_weight: 0.5,
            residency_weight: 2.0,
        }
    }

    /// The most any combination of the other terms can favour one worker
    /// over another.
    ///
    /// `prefix_fraction` and `kv_utilization` are both bounded by `[0, 1]`,
    /// so their weights bound the swing. Queue pressure is unbounded above
    /// but only ever *subtracts*, so it cannot help a busier worker win.
    ///
    /// `residency_weight` is set above this on purpose: one extra resident
    /// sequence must outweigh a perfect cache hit, which is what makes
    /// [`Self::balances_before_it_prefers_cache`] hold.
    pub fn max_preference_swing(&self) -> f64 {
        self.prefix_weight + self.kv_weight
    }

    /// Whether these weights balance load before honouring cache affinity.
    ///
    /// True when a worker holding one fewer sequence outranks a busier one
    /// regardless of prefix and KV state, leaving affinity to break ties
    /// between equally loaded workers. [`Self::balanced`] satisfies it; a
    /// hand-tuned config need not, and is free not to.
    pub fn balances_before_it_prefers_cache(&self) -> bool {
        self.residency_weight > self.max_preference_swing()
    }
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self::balanced()
    }
}

/// A worker's current state, as the router sees it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkerLoad {
    /// Which worker this describes.
    pub id: WorkerId,
    /// Tokens of the incoming request already cached on this worker, after
    /// the GDN retention-boundary truncation described in `docs/CACHE.md`.
    ///
    /// Truncated rather than raw, because an untruncated match overstates the
    /// saving: the recurrent state is only resumable at a retained snapshot.
    pub matched_tokens: u32,
    /// Tokens queued and not yet computed on this worker.
    pub queued_tokens: u32,
    /// Fraction of the attention block pool currently in use, in `[0, 1]`.
    pub kv_utilization: f64,
    /// Sequences assigned to this worker and not yet finished — waiting and
    /// running alike.
    ///
    /// Both count, and the waiting ones matter most: requests that arrive
    /// together all see a running count of zero, so counting only the running
    /// batch would let a burst of sibling agents pile onto one card before
    /// any of them started.
    ///
    /// This is a count rather than a fraction of capacity, which is what lets
    /// the router balance the same way whatever `--slots-per-worker` is set
    /// to. See [`RouterConfig`].
    pub resident_sequences: u32,
    /// Whether this worker can accept the request at all.
    ///
    /// A worker that cannot admit is excluded outright, regardless of how
    /// good its cache affinity is. Admission is a hard constraint; scoring is
    /// only a preference.
    pub can_admit: bool,
}

impl WorkerLoad {
    /// Fraction of the incoming request already cached here, in `[0, 1]`.
    ///
    /// Normalizing by prompt length rather than using raw matched tokens is
    /// what makes the score comparable across requests of different sizes: a
    /// 1,000-token match means something very different for a 1,200-token
    /// prompt than for a 100,000-token one.
    fn prefix_fraction(&self, prompt_tokens: u32) -> f64 {
        if prompt_tokens == 0 {
            return 0.0;
        }
        f64::from(self.matched_tokens.min(prompt_tokens)) / f64::from(prompt_tokens)
    }

    /// Queued work scaled by the per-step token budget.
    ///
    /// A queue of one budget's worth is one step of delay, so this reads as
    /// "steps of work ahead of you". Unbounded above, deliberately — a badly
    /// backed-up worker should keep getting worse scores rather than
    /// saturating at some ceiling.
    fn queue_pressure(&self, token_budget: u32) -> f64 {
        if token_budget == 0 {
            return 0.0;
        }
        f64::from(self.queued_tokens) / f64::from(token_budget)
    }

    /// The routing score for this worker against a given request.
    pub fn score(&self, cfg: &RouterConfig, prompt_tokens: u32, token_budget: u32) -> f64 {
        cfg.prefix_weight * self.prefix_fraction(prompt_tokens)
            - cfg.queue_weight * self.queue_pressure(token_budget)
            - cfg.kv_weight * self.kv_utilization
            - cfg.residency_weight * f64::from(self.resident_sequences)
    }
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

/// A routing decision, with the score that produced it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Routed {
    /// The chosen worker.
    pub worker: WorkerId,
    /// Its score. Retained so routing decisions can be logged and explained
    /// rather than merely observed.
    pub score: f64,
    /// Tokens this worker already holds — the prefill that routing avoided.
    pub matched_tokens: u32,
}

/// Pick the worker that should serve a request.
///
/// Workers that cannot admit are excluded before scoring. Ties break toward
/// the lower worker id, which keeps routing deterministic and therefore
/// testable.
pub fn route(
    cfg: &RouterConfig,
    loads: &[WorkerLoad],
    prompt_tokens: u32,
    token_budget: u32,
) -> Result<Routed, RoutingError> {
    if loads.is_empty() {
        return Err(RoutingError::NoWorkers);
    }

    let mut best: Option<Routed> = None;
    for load in loads.iter().filter(|l| l.can_admit) {
        let score = load.score(cfg, prompt_tokens, token_budget);
        let better = match &best {
            None => true,
            // Strictly greater, so an earlier (lower-id) worker wins ties.
            Some(b) => score > b.score,
        };
        if better {
            best = Some(Routed {
                worker: load.id,
                score,
                matched_tokens: load.matched_tokens,
            });
        }
    }

    best.ok_or(RoutingError::AllWorkersSaturated)
}

#[cfg(test)]
mod tests;
