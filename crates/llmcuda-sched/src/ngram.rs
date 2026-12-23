//! Per-sequence n-gram drafting for speculative decoding.
//!
//! Unlike MTP, n-gram drafting has no model pass and no shared mutable model
//! state.  Each decoding sequence owns one [`NgramSpeculator`], so a batch of
//! independent streams can draft in parallel and the drafts are then verified
//! by the same batched target-model pass.  This module owns only the draft and
//! acceptance policy; executing the target-model verification belongs to the
//! engine.
//!
//! # Matching is a hash lookup, not a scan
//!
//! The worker sizes `history_capacity` to the whole context pool, so a
//! backward suffix scan is O(history) per proposal per sequence — host work
//! that sits between GPU launches and grows with context length.  Instead,
//! [`NgramSpeculator::observe`] indexes every n-gram *that has a
//! continuation* into a fixed-capacity direct-mapped table per n (newest
//! occurrence wins), and [`NgramSpeculator::propose_into`] is one lookup per
//! n.  A candidate from the table is verified token-by-token against the
//! history before anything is drafted, so a hash collision can only cost a
//! missed draft, never a wrong one — and a wrong one would anyway be caught
//! by target-model verification, which is the actual acceptance gate.
//!
//! Entries are keyed by the n-gram's *absolute* stream offset (tokens
//! observed since construction), so a stale entry whose window has been
//! evicted from the ring fails a cheap range check instead of matching
//! garbage.

/// Bounds for prompt/history lookup and the number of tokens drafted at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramConfig {
    pub min_ngram: usize,
    pub max_ngram: usize,
    pub max_draft_tokens: usize,
    pub history_capacity: usize,
}

impl NgramConfig {
    pub fn new(
        min_ngram: usize,
        max_ngram: usize,
        max_draft_tokens: usize,
        history_capacity: usize,
    ) -> Result<Self, NgramConfigError> {
        if min_ngram == 0 || min_ngram > max_ngram {
            return Err(NgramConfigError::InvalidNgramRange);
        }
        if max_draft_tokens == 0 {
            return Err(NgramConfigError::ZeroDraftTokens);
        }
        if history_capacity <= max_ngram {
            return Err(NgramConfigError::HistoryTooShort);
        }
        Ok(Self {
            min_ngram,
            max_ngram,
            max_draft_tokens,
            history_capacity,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NgramConfigError {
    InvalidNgramRange,
    ZeroDraftTokens,
    HistoryTooShort,
    /// A map variant's `min_hits` was zero; llama.cpp requires at least 1
    /// ("ngram min hits must be at least 1"), and the key hit count a draft
    /// is gated on is never below 1 anyway.
    ZeroMinHits,
}

impl core::fmt::Display for NgramConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidNgramRange => write!(f, "n-gram range must satisfy 0 < min <= max"),
            Self::ZeroDraftTokens => write!(f, "an n-gram draft must allow at least one token"),
            Self::HistoryTooShort => write!(f, "history capacity must exceed max n-gram length"),
            Self::ZeroMinHits => write!(f, "min hits must be at least 1"),
        }
    }
}

impl core::error::Error for NgramConfigError {}

/// Cap on each per-n index table, in entries. 2^20 entries is 8 MiB per
/// table; beyond that, extra capacity buys collision reduction on histories
/// long enough that the drafts themselves have stopped mattering.
const MAX_TABLE_ENTRIES: usize = 1 << 20;

/// FxHash-style mix of one token into a running hash. Multiplicative mixing
/// is enough here: a collision is verified away before use.
#[inline]
fn mix(hash: u64, token: i32) -> u64 {
    (hash.rotate_left(5) ^ (token as u32 as u64)).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95)
}

/// A fixed-capacity token history with a per-n hash index over its n-grams.
///
/// Storage is allocated once at construction. [`Self::observe`] and
/// [`Self::propose_into`] do not allocate; callers pre-allocate the output
/// buffer to `config.max_draft_tokens`, matching the engine's no-allocation
/// hot-path rule.
#[derive(Debug, Clone)]
pub struct NgramSpeculator {
    config: NgramConfig,
    history: Vec<i32>,
    start: usize,
    len: usize,
    /// Tokens observed since construction; logical index `i` corresponds to
    /// absolute offset `total - len + i`.
    total: u64,
    /// One direct-mapped table per n in `min_ngram..=max_ngram`, all the same
    /// power-of-two size. `tables[j][slot]` holds the absolute *end* offset
    /// of the newest n-gram (n = min + j) hashing to `slot` that has at
    /// least one following token; `0` is empty (a real end offset is
    /// always >= min_ngram >= 1).
    tables: Vec<Vec<u64>>,
    table_mask: u64,
}

impl NgramSpeculator {
    pub fn new(config: NgramConfig) -> Self {
        let entries = (config.history_capacity * 2)
            .next_power_of_two()
            .min(MAX_TABLE_ENTRIES);
        let tables = (config.min_ngram..=config.max_ngram)
            .map(|_| vec![0u64; entries])
            .collect();
        Self {
            config,
            history: vec![0; config.history_capacity],
            start: 0,
            len: 0,
            total: 0,
            tables,
            table_mask: (entries - 1) as u64,
        }
    }

    pub fn config(&self) -> NgramConfig {
        self.config
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Add one committed token, evicting only the oldest token when full,
    /// and index the n-grams that just gained a continuation.
    pub fn observe(&mut self, token: i32) {
        if self.len < self.history.len() {
            let index = (self.start + self.len) % self.history.len();
            self.history[index] = token;
            self.len += 1;
        } else {
            self.history[self.start] = token;
            self.start = (self.start + 1) % self.history.len();
        }
        self.total += 1;
        // The n-grams ending at the *previous* position now have `token` as
        // a continuation; the suffix ending at the new position has none yet
        // and is deliberately not indexed — every stored entry can draft at
        // least one token by construction.
        let end = self.len - 1; // logical end of the just-completed n-grams
        for (j, n) in (self.config.min_ngram..=self.config.max_ngram).enumerate() {
            if end < n {
                break;
            }
            let mut hash = 0u64;
            for i in (end - n)..end {
                hash = mix(hash, self.at(i));
            }
            let slot = (hash & self.table_mask) as usize;
            self.tables[j][slot] = self.total - 1;
        }
    }

    pub fn observe_all(&mut self, tokens: &[i32]) {
        for &token in tokens {
            self.observe(token);
        }
    }

    /// Draft the continuation of the newest indexed occurrence of the
    /// longest suffix, verified against the history before use.
    ///
    /// Returns the number appended to `out`. If `out` lacks the capacity
    /// reserved by the caller, the draft is truncated instead of allocating.
    pub fn propose_into(&self, out: &mut Vec<i32>) -> usize {
        let room = out
            .capacity()
            .saturating_sub(out.len())
            .min(self.config.max_draft_tokens);
        if room == 0 {
            return 0;
        }

        let max_n = self.config.max_ngram.min(self.len);
        for n in (self.config.min_ngram..=max_n).rev() {
            let j = n - self.config.min_ngram;
            let mut hash = 0u64;
            for i in (self.len - n)..self.len {
                hash = mix(hash, self.at(i));
            }
            let end_abs = self.tables[j][(hash & self.table_mask) as usize];
            if end_abs == 0 {
                continue;
            }
            let window_base = self.total - self.len as u64;
            // Stale if the n-gram has (partially) left the ring, or if it is
            // somehow not older than the current suffix.
            if end_abs >= self.total || end_abs < window_base + n as u64 {
                continue;
            }
            let end = (end_abs - window_base) as usize;
            let suffix = self.len - n;
            if !(0..n).all(|i| self.at(end - n + i) == self.at(suffix + i)) {
                continue; // hash collision — skip, never draft unverified
            }
            let available = self.len - end;
            let count = room.min(available);
            for i in 0..count {
                out.push(self.at(end + i));
            }
            return count;
        }
        0
    }

    fn at(&self, logical: usize) -> i32 {
        debug_assert!(logical < self.len);
        self.history[(self.start + logical) % self.history.len()]
    }
}

/// Result of comparing a draft with target-model tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Verification {
    /// Consecutive draft tokens accepted before the first mismatch.
    pub accepted: usize,
    /// Target token at the mismatch, or the bonus token after full acceptance.
    pub next_token: i32,
}

/// Apply greedy speculative verification to one sequence.
///
/// `target` must contain at least `draft.len() + 1` tokens: one target result
/// for every draft position and the bonus token used when the whole draft is
/// accepted. Sampling-aware verification can be added above this primitive.
pub fn verify_greedy(draft: &[i32], target: &[i32]) -> Option<Verification> {
    if target.len() < draft.len() + 1 {
        return None;
    }
    let accepted = draft
        .iter()
        .zip(target)
        .take_while(|(drafted, actual)| drafted == actual)
        .count();
    Some(Verification {
        accepted,
        next_token: target[accepted],
    })
}

#[cfg(test)]
mod tests;
