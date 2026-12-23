//! The parts of a configuration: layers, attention, feed-forward, caches.

use core::fmt;

/// Which kind of token mixer a layer uses.
///
/// The two variants have fundamentally different cache behaviour, and keeping
/// them distinct in the type system is what stops the page-geometry mistake
/// described in `AGENTS.md`: attention state grows with position, recurrent
/// state does not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerKind {
    /// Gated DeltaNet — fixed-size recurrent state, O(1) in sequence length.
    GatedDeltaNet,
    /// Gated Attention — paged KV, O(n) in sequence length.
    GatedAttention,
}

impl LayerKind {
    /// Whether this layer's cache footprint grows with sequence position.
    ///
    /// Capacity accounting counts only layers for which this is true; see
    /// `docs/CACHE.md`.
    pub const fn is_positional(self) -> bool {
        matches!(self, Self::GatedAttention)
    }
}

impl fmt::Display for LayerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::GatedDeltaNet => "gdn",
            Self::GatedAttention => "attn",
        })
    }
}

/// Gated DeltaNet layer geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnConfig {
    /// Number of value heads.
    pub value_heads: u32,
    /// Number of query/key heads.
    pub qk_heads: u32,
    /// Dimension of each head.
    pub head_dim: u32,
    /// Short convolution kernel width applied before the delta rule.
    pub conv_kernel: u32,
    /// Chunk length used by the chunked parallel form during prefill.
    ///
    /// The chunked delta rule inverts a `chunk_len x chunk_len` triangular
    /// matrix per chunk, so this trades parallelism against that cost.
    pub chunk_len: u32,
}

impl GdnConfig {
    /// Bytes of recurrent state held per layer, per sequence.
    ///
    /// The state is the delta-rule matrix `S` of shape
    /// `[value_heads, head_dim, head_dim]`, kept in fp32 because it is
    /// accumulated across the whole sequence and fp16 drifts.
    ///
    /// This is constant in sequence length — that is the entire point of the
    /// hybrid architecture, and the reason capacity accounting must not treat
    /// these layers as per-token cost.
    pub const fn state_bytes_per_layer(&self) -> u64 {
        const FP32: u64 = 4;
        self.value_heads as u64 * self.head_dim as u64 * self.head_dim as u64 * FP32
    }
}

/// Gated Attention layer geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionConfig {
    /// Number of query heads.
    pub q_heads: u32,
    /// Number of key/value heads (grouped-query attention).
    pub kv_heads: u32,
    /// Dimension of each head.
    pub head_dim: u32,
    /// Number of leading dimensions that receive rotary embedding.
    ///
    /// Qwen3.6 rotates only 64 of 256 dimensions. Partial rotary is unusual
    /// and is a documented source of subtle correctness bugs — the untouched
    /// tail must pass through byte-identical.
    pub rope_dim: u32,
}

impl AttentionConfig {
    /// Ratio of query heads to key/value heads.
    pub const fn gqa_ratio(&self) -> u32 {
        self.q_heads / self.kv_heads
    }

    /// Bytes of KV cache per token, per layer, at the given element size.
    ///
    /// Both K and V are stored, hence the factor of two.
    pub const fn kv_bytes_per_token_per_layer(&self, elem_size: u64) -> u64 {
        2 * self.kv_heads as u64 * self.head_dim as u64 * elem_size
    }

    /// Elements of one position's keys, or of its values.
    pub const fn kv_row(&self) -> u64 {
        self.kv_heads as u64 * self.head_dim as u64
    }

    /// Fraction of each head's dimensions that receive rotary embedding.
    pub fn rope_fraction(&self) -> f64 {
        f64::from(self.rope_dim) / f64::from(self.head_dim)
    }
}

/// Mixture-of-experts block geometry.
///
/// Present on *every* layer of a `qwen35moe` model, including all Gated
/// DeltaNet layers. There is no dense-layer shortcut *within* such a model —
/// but the sibling `qwen35` architecture replaces the whole block with a
/// single [`DenseFfnConfig`] MLP, which is why this hangs off [`FfnConfig`]
/// rather than off [`ModelConfig`](super::model::ModelConfig) directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeConfig {
    /// Total number of routed experts to choose from.
    pub num_experts: u32,
    /// Number of routed experts activated per token.
    pub experts_per_token: u32,
    /// Number of always-active shared experts.
    ///
    /// The shared expert needs no routing, sorting, or indirection, so it is
    /// hoisted out of the routed path entirely.
    pub shared_experts: u32,
    /// Intermediate width of a single expert.
    pub expert_intermediate: u32,
}

impl MoeConfig {
    /// Experts evaluated per token, routed plus shared.
    pub const fn active_experts(&self) -> u32 {
        self.experts_per_token + self.shared_experts
    }

    /// Matrices per expert: gate, up, down.
    pub const MATS_PER_EXPERT: u32 = 3;

    /// Number of separate GEMVs a naive per-expert dispatch would launch for a
    /// single token across `layers` layers.
    ///
    /// For this model that is 1,080 — the number the fused MoE path exists to
    /// eliminate. See `docs/KERNELS.md`.
    pub const fn naive_gemvs_per_token(&self, layers: u32) -> u32 {
        self.active_experts() * Self::MATS_PER_EXPERT * layers
    }
}

/// Dense feed-forward block geometry.
///
/// One SwiGLU MLP per layer — `down(silu(gate . x) * (up . x))` — with no
/// router, no expert stack, and no shared-expert gate. This is what the
/// `qwen35` architecture (Qwen3.8-27B) carries where `qwen35moe` carries
/// [`MoeConfig`]; everything else about the two models — the 3:1 hybrid layer
/// pattern, partial rotary at `head_dim` 256, the recurrent state geometry —
/// is the same shape at different widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseFfnConfig {
    /// Intermediate width of the MLP.
    pub intermediate: u32,
}

/// Which feed-forward block a model's layers carry.
///
/// The two variants differ in more than a width: the MoE block routes, sums
/// eight experts and gates a shared one, while the dense block is a single
/// MLP whose output goes straight to the residual. Keeping them apart in the
/// type system is what stops a dense model from silently acquiring a router,
/// and what makes "which architecture is this file" a question with one
/// answer rather than a scatter of `if num_experts > 0` tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnConfig {
    /// A 256-expert routed block plus one shared expert.
    Moe(MoeConfig),
    /// A single dense SwiGLU MLP.
    Dense(DenseFfnConfig),
}

impl FfnConfig {
    /// The MoE geometry, if this is a routed block.
    pub const fn moe(&self) -> Option<MoeConfig> {
        match self {
            Self::Moe(m) => Some(*m),
            Self::Dense(_) => None,
        }
    }

    /// The dense geometry, if this is a dense block.
    pub const fn dense(&self) -> Option<DenseFfnConfig> {
        match self {
            Self::Dense(d) => Some(*d),
            Self::Moe(_) => None,
        }
    }

    /// Width of one FFN unit's intermediate dimension.
    ///
    /// For MoE that is a *single expert's* width, not the routed total.
    pub const fn intermediate(&self) -> u32 {
        match self {
            Self::Moe(m) => m.expert_intermediate,
            Self::Dense(d) => d.intermediate,
        }
    }

    /// Number of FFN units whose weights exist in one layer.
    ///
    /// Routed experts plus shared experts, or one for a dense block.
    pub const fn units_per_layer(&self) -> u32 {
        match self {
            Self::Moe(m) => m.num_experts + m.shared_experts,
            Self::Dense(_) => 1,
        }
    }

    /// Number of FFN units a single token actually reads.
    pub const fn active_units(&self) -> u32 {
        match self {
            Self::Moe(m) => m.active_experts(),
            Self::Dense(_) => 1,
        }
    }
}

/// Element format of one half (K or V) of the attention cache.
///
/// `F16` stores every element as binary16. `Q8_0` stores llama.cpp's
/// `block_q8_0` arithmetic — 32 int8 codes sharing one binary16 scale,
/// `d = amax / 127`, `q = round(x / d)` — but not its interleaved byte order:
/// each position's row is all of its codes followed by all of its scales, so
/// a head's 128 codes stay 16-byte aligned for vector loads. A row of `n`
/// elements is therefore `n + n / 16` bytes, 53% of binary16's `2n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheType {
    #[default]
    F16,
    Q8_0,
}

impl KvCacheType {
    /// Every format, in the order the CLI lists them.
    pub const ALL: [Self; 2] = [Self::F16, Self::Q8_0];

    /// Bytes one position's row of `elements` values occupies.
    ///
    /// `elements` must be a multiple of 32 for `Q8_0`; every head width this
    /// engine serves is.
    pub const fn row_bytes(self, elements: u64) -> u64 {
        match self {
            Self::F16 => 2 * elements,
            Self::Q8_0 => elements + elements / 32 * 2,
        }
    }

    /// The name llama.cpp's `--cache-type-k`/`-v` uses for the same format.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }
}

impl fmt::Display for KvCacheType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl core::str::FromStr for KvCacheType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|t| t.name() == s)
            .ok_or_else(|| {
                let names: Vec<_> = Self::ALL.iter().map(|t| t.name()).collect();
                format!(
                    "unknown KV cache type `{s}`; expected one of {}",
                    names.join(", ")
                )
            })
    }
}

/// The attention cache's element format for K and V, chosen independently.
///
/// A serving choice rather than a property of the file: `from_gguf` and every
/// preset leave both halves at `F16`, and the server sets this from
/// `--cache-type-k`/`--cache-type-v`. It lives on [`ModelConfig`](super::model::ModelConfig) because that
/// is the one value already carried to every site that allocates, copies or
/// reads the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvCacheTypes {
    pub k: KvCacheType,
    pub v: KvCacheType,
}

impl KvCacheTypes {
    /// Both halves at binary16, the default.
    pub const F16: Self = Self {
        k: KvCacheType::F16,
        v: KvCacheType::F16,
    };

    /// `LLMCUDA_CACHE_TYPE_K` / `LLMCUDA_CACHE_TYPE_V`, the server's own
    /// variables, each binary16 when unset: for the benches and tests that
    /// build a [`ModelConfig`](super::model::ModelConfig) without the server.
    pub fn from_env() -> Result<Self, String> {
        let half = |name: &str| match std::env::var(name) {
            Ok(value) => value
                .parse::<KvCacheType>()
                .map_err(|e| format!("{name}: {e}")),
            Err(_) => Ok(KvCacheType::F16),
        };
        Ok(Self {
            k: half("LLMCUDA_CACHE_TYPE_K")?,
            v: half("LLMCUDA_CACHE_TYPE_V")?,
        })
    }

    /// Whether either half is stored in anything but binary16.
    pub const fn is_quantized(self) -> bool {
        !matches!((self.k, self.v), (KvCacheType::F16, KvCacheType::F16))
    }
}
