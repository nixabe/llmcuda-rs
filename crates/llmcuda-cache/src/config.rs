//! Per-group page geometry, derived from [`llmcuda_model::ModelConfig`].
//!
//! This is the one place attention block size and GDN retention interval are
//! chosen. Everything downstream — [`crate::pool::BlockPool`] sizing,
//! [`crate::radix::RadixTree`] truncation — reads its geometry from here
//! rather than recomputing it, for the same reason `llmcuda-model::ModelConfig`
//! exists: a wrong number should be wrong in exactly one place.

use llmcuda_model::ModelConfig;

use crate::error::CacheConfigError;

/// Attention block size vLLM and llama.cpp both converge on for this class
/// of hardware: large enough to amortize kernel launch overhead, small
/// enough to keep prefix-cache hit granularity fine. Not load-bearing beyond
/// being a reasonable default — override via [`CacheConfig::new`].
pub const DEFAULT_ATTENTION_BLOCK_SIZE: u32 = 256;

/// Default GDN snapshot retention interval, in tokens.
///
/// One retained recurrent-state snapshot per 8 attention blocks at the
/// default block size. See AGENTS.md rule 2 and
/// `crate::config::tests::tiny_retention_interval_would_make_snapshots_dominate_the_pool_regression`
/// for why this is not derived from the attention block size.
pub const DEFAULT_GDN_RETENTION_INTERVAL: u32 = 2048;

/// Per-group page geometry for one model.
///
/// Holds exactly the two independent parameters AGENTS.md rules 1 and 2
/// require: `attention_block_size` sets the attention group's natural page
/// size, and `gdn_retention_interval` (`R`) sets how often a GDN recurrent
/// state snapshot is retained for prefix reuse — a parameter with no
/// required relationship to `attention_block_size` beyond alignment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheConfig {
    model: ModelConfig,
    /// Tokens per attention block.
    attention_block_size: u32,
    /// Tokens between retained GDN snapshots (`R`).
    gdn_retention_interval: u32,
}

impl CacheConfig {
    /// Build a validated cache configuration.
    ///
    /// Rejects a zero block size and a zero or misaligned retention interval.
    /// The KV element format is the model's own
    /// ([`ModelConfig::kv_cache`]), so page bytes follow it rather than a
    /// separate element size that could disagree. The alignment check exists so that
    /// [`crate::radix::RadixTree::match_prefix`] can truncate a matched
    /// prefix down to a retained snapshot boundary with plain integer
    /// division — see AGENTS.md rule 2.
    pub fn new(
        model: ModelConfig,
        attention_block_size: u32,
        gdn_retention_interval: u32,
    ) -> Result<Self, CacheConfigError> {
        if attention_block_size == 0 {
            return Err(CacheConfigError::ZeroAttentionBlockSize);
        }
        if gdn_retention_interval == 0 {
            return Err(CacheConfigError::ZeroRetentionInterval);
        }
        if !gdn_retention_interval.is_multiple_of(attention_block_size) {
            return Err(CacheConfigError::RetentionNotBlockAligned {
                retention_interval: gdn_retention_interval,
                attention_block_size,
            });
        }
        Ok(Self {
            model,
            attention_block_size,
            gdn_retention_interval,
        })
    }

    /// [`CacheConfig::new`] with the project defaults for block size and
    /// retention interval.
    pub fn with_defaults(model: ModelConfig) -> Result<Self, CacheConfigError> {
        Self::new(
            model,
            DEFAULT_ATTENTION_BLOCK_SIZE,
            DEFAULT_GDN_RETENTION_INTERVAL,
        )
    }

    pub fn model(&self) -> &ModelConfig {
        &self.model
    }

    pub fn attention_block_size(&self) -> u32 {
        self.attention_block_size
    }

    pub fn gdn_retention_interval(&self) -> u32 {
        self.gdn_retention_interval
    }

    /// Bytes held by one attention block: `block_size` tokens' worth of KV
    /// across every attention layer. This is the attention group's natural
    /// page size — never padded to the GDN group's page size (AGENTS.md
    /// rule 1).
    pub fn attention_page_bytes(&self) -> u64 {
        self.model.kv_cache_bytes_per_token() * u64::from(self.attention_block_size)
    }

    /// Bytes held by one GDN snapshot: the full recurrent state across every
    /// GDN layer, for one sequence, at one retained point in time. This is
    /// the GDN group's natural page size, independent of block size.
    pub fn gdn_page_bytes(&self) -> u64 {
        self.model.gdn_state_bytes_per_sequence()
    }

    /// Largest retention boundary at or below `matched_tokens`.
    ///
    /// This is the truncation rule from AGENTS.md rule 2: a matched prefix
    /// of KV blocks does not imply a usable GDN snapshot at the same length,
    /// because linear-attention state at position `p` cannot be sliced —
    /// only reused at a point where a snapshot was actually retained.
    pub fn retention_floor(&self, matched_tokens: u32) -> u32 {
        (matched_tokens / self.gdn_retention_interval) * self.gdn_retention_interval
    }

    /// Ratio of bytes spent on one GDN snapshot to bytes of attention KV
    /// accumulated over one retention interval.
    ///
    /// This is the number to watch when tuning `R`: a ratio near or above 1
    /// means snapshot overhead is comparable to (or dominates) the KV growth
    /// it's meant to sit alongside, which is exactly the failure mode
    /// AGENTS.md rule 2 describes (snapshots consuming ~80% of the pool at
    /// too-small an `R`). Lower `R` trades snapshot memory for finer GDN
    /// reuse granularity; this ratio quantifies that trade.
    pub fn snapshot_to_kv_ratio(&self) -> f64 {
        let kv_bytes_over_interval =
            self.model.kv_cache_bytes_per_token() as f64 * f64::from(self.gdn_retention_interval);
        self.gdn_page_bytes() as f64 / kv_bytes_over_interval
    }
}

/// Free/total capacity for both cache groups, reported separately.
///
/// There is deliberately no field that sums attention and GDN capacity into
/// one number. AGENTS.md rule 1: a GDN block is on the order of ten times an
/// attention block's bytes (and vLLM's padded-to-max design produced ~7x
/// capacity misreporting on this architecture family) precisely because
/// someone summed them. Token capacity is counted from the attention group
/// only, since only attention grows with sequence position; the GDN group's
/// cost is a fixed per-slot number, not a per-token one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapacityReport {
    pub attention_free_blocks: u32,
    pub attention_total_blocks: u32,
    pub attention_block_size: u32,
    pub gdn_free_slots: u32,
    pub gdn_total_slots: u32,
    pub gdn_bytes_per_slot: u64,
}

impl CapacityReport {
    /// Tokens of attention context the currently free attention blocks can
    /// hold. This is the only "capacity" number this crate produces; there
    /// is intentionally no analogous single figure spanning both groups.
    pub fn attention_token_capacity(&self) -> u64 {
        u64::from(self.attention_free_blocks) * u64::from(self.attention_block_size)
    }
}

#[cfg(test)]
mod tests;
