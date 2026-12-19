//! Structural configuration for Qwen3.5-family text models.
//!
//! Every derived quantity in this crate — VRAM budgets, bandwidth rooflines,
//! cache page geometry — comes from [`ModelConfig`]. It is the single place
//! the architecture is described, so that a wrong number is wrong in exactly
//! one location.
//!
//! The reference values in [`ModelConfig::qwen3_6_35b_a3b`] are transcribed from
//! Qwen's published `config.json`. [`crate::verify`] re-derives the total
//! parameter count from them as a transcription check. Runtime geometry comes
//! from [`ModelConfig::from_gguf`].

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
/// rather than off [`ModelConfig`] directly.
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

/// A GGUF whose `general.architecture` no [`ModelConfig`] describes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownArchitecture {
    /// What the file declared.
    pub declared: String,
}

impl fmt::Display for UnknownArchitecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let known: Vec<&str> = ModelConfig::KNOWN
            .iter()
            .map(|b| b().architecture)
            .collect();
        write!(
            f,
            "architecture `{}` is not implemented; this engine serves {}",
            self.declared,
            known.join(" and "),
        )
    }
}

impl core::error::Error for UnknownArchitecture {}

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
/// `--cache-type-k`/`--cache-type-v`. It lives on [`ModelConfig`] because that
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
    /// build a [`ModelConfig`] without the server.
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

/// K2-Horizon semantics, separate from Qwen's hybrid geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct K2Config {
    /// Dense FFN layers before the routed layers.
    pub leading_dense_layers: u32,
    /// Intermediate width of those dense layers.
    pub dense_intermediate: u32,
    /// Contiguous groups in each residual-stream RMS normalization.
    pub norm_groups: u32,
    /// Number of value projections available to the attention router.
    pub value_experts: u32,
    /// Value projections evaluated for each token.
    pub values_per_token: u32,
    /// IEEE fp32 bits of the selected route scale (keeps config equality exact).
    pub route_scale_bits: u32,
}

impl K2Config {
    /// Scale applied after normalizing the selected, unbiased probabilities.
    pub fn route_scale(self) -> f32 {
        f32::from_bits(self.route_scale_bits)
    }
}

/// Most n-gram orders a file may declare (llama.cpp's `LLAMA_MAX_PLE_NGRAM`).
pub const ENGRAM_MAX_NGRAM: usize = 8;
/// Most hash heads a file may declare (llama.cpp's `LLAMA_MAX_PLE_HEADS`).
pub const ENGRAM_MAX_HEADS: usize = 64;

/// The n-gram hash embedding Qwen4 adds to the residual at one layer, the
/// table Qwen calls Engram and llama.cpp calls PLE (`per_layer_token_embd`).
///
/// Every position hashes its last `2..=ngram` tokens, `heads_per_ngram`
/// times each, and gathers one `row_dim`-wide row of the table per hash:
///
/// ```text
/// mixed_n = (t[p] * m[0]) ^ ... ^ (t[p - n + 1] * m[n - 1])     (u64, wrapping)
/// row     = mixed_n % head_rows[h] + head_offsets[h]
/// ```
///
/// Read from `qwen4exp.ple.*`, following
/// `llama_model_qwen4exp::load_arch_hparams` and
/// `llm_graph_input_qwen4exp_ple::set_input` in llama.cpp's
/// `src/models/qwen4exp.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramConfig {
    /// The one layer whose input the embedding is added to.
    pub layer: u32,
    /// Longest n-gram hashed; orders `2..=ngram` each get their own heads.
    pub ngram: u32,
    /// Hash heads per n-gram order.
    pub heads_per_ngram: u32,
    /// Taps of the causal depthwise convolution over the gated value, which
    /// is dilated by `ngram`.
    pub conv_kernel: u32,
    /// The token that resets the n-gram window and stands in for positions
    /// before the sequence start.
    pub eos_token: u32,
    /// The token an image position hashes as.
    pub image_token: u32,
    /// Width of one table row.
    pub row_dim: u32,
    /// Rows the file's table holds; converters pad it past [`Self::min_rows`].
    pub table_rows: u64,
    /// One multiplier per position of the window, newest token first.
    pub multipliers: [u64; ENGRAM_MAX_NGRAM],
    /// First table row of each head's range.
    pub head_offsets: [u32; ENGRAM_MAX_HEADS],
    /// Rows in each head's range, the modulus of its hash.
    pub head_rows: [u32; ENGRAM_MAX_HEADS],
}

impl EngramConfig {
    /// Hash heads in all: `(ngram - 1) * heads_per_ngram`.
    pub const fn heads(&self) -> u32 {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Width of one position's gathered embedding, every head concatenated.
    pub const fn embedding_dim(&self) -> u32 {
        self.heads() * self.row_dim
    }

    /// Table rows the head ranges reach; the file's table may be padded past it.
    pub fn min_rows(&self) -> u64 {
        (0..self.heads() as usize)
            .map(|h| u64::from(self.head_offsets[h]) + u64::from(self.head_rows[h]))
            .max()
            .unwrap_or(0)
    }

    /// Positions of convolution history a sequence carries:
    /// `(conv_kernel - 1) * ngram`.
    pub const fn conv_history(&self) -> u32 {
        (self.conv_kernel - 1) * self.ngram
    }

    /// The table rows one position gathers, in head order.
    ///
    /// `window` is the position's own token followed by its predecessors,
    /// newest first, `ngram` entries long; `None` is a position before the
    /// sequence start. An end-of-sequence token among the predecessors hides
    /// itself and everything older, which all read as that token; the
    /// position's own token never cuts its window.
    pub fn rows(&self, window: &[Option<u32>], out: &mut [u32]) {
        let n = self.ngram as usize;
        assert_eq!(window.len(), n, "one window entry per n-gram position");
        assert_eq!(out.len(), self.heads() as usize, "one row per head");
        let mut ctx = [0u64; ENGRAM_MAX_NGRAM];
        ctx[0] = u64::from(window[0].expect("a position has its own token"));
        let mut cut = false;
        for s in 1..n {
            cut = cut || window[s].is_none_or(|t| t == self.eos_token);
            ctx[s] = u64::from(if cut {
                self.eos_token
            } else {
                window[s].expect("checked above")
            });
        }
        let per = self.heads_per_ngram as usize;
        let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
        for order in 2..=n {
            mixed ^= ctx[order - 1].wrapping_mul(self.multipliers[order - 1]);
            for g in 0..per {
                let h = (order - 2) * per + g;
                out[h] = (mixed % u64::from(self.head_rows[h])) as u32 + self.head_offsets[h];
            }
        }
    }
}

/// What `qwen4exp` adds to the Qwen3.5 hybrid layout.
///
/// Read from `qwen4exp.hyper_connection.*`, `qwen4exp.attention.indexer.*`
/// and `qwen4exp.attention.compress_ratios`, following
/// `llama_model_qwen4exp::load_arch_hparams`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4Config {
    /// Parallel residual streams. Each block reads a gated mean of them and
    /// writes its output back to every stream with a per-stream weight; there
    /// are no layer norms and no output norm.
    pub streams: u32,
    /// Bottleneck width of the stream mixers.
    pub mixer_rank: u32,
    /// Query heads of the sparse-attention indexer, over one shared key head.
    pub indexer_heads: u32,
    /// Width of an indexer head.
    pub indexer_head_dim: u32,
    /// Most positions an attention layer reads besides its incomplete last
    /// block: the indexer keeps the best `sparse_budget / sparse_block` blocks.
    pub sparse_budget: u32,
    /// Positions per indexer block, in sequence order.
    pub sparse_block: u32,
    /// The n-gram hash embedding, when the file has one.
    pub engram: Option<EngramConfig>,
    /// Where the n-gram table is held. A serving choice, not a property of
    /// the file: the table is a third of the weights and a position reads
    /// sixteen rows of it.
    pub engram_store: EngramStore,
    /// Whether the vision tower is put on the device only while a
    /// request's images are encoded. A serving choice.
    pub vision_on_demand: bool,
    /// Whether the MTP block is loaded, to draft with. A serving choice:
    /// it is weights and a cache the trunk does not need.
    pub mtp_block: bool,
}

/// Where a `qwen4exp` model's n-gram table is held while serving.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngramStore {
    /// In device memory, with the rest of the weights.
    #[default]
    Device,
    /// Copied into host memory at load.
    Host,
    /// Read through the file's memory mapping: from the page cache, or from
    /// the disk on a miss. Costs no memory of its own, so a table larger
    /// than the host's free memory can serve from an SSD.
    Mapped,
    /// As [`Self::Mapped`], with the whole table read into the page cache
    /// at load rather than a page at a time by the first requests. The page
    /// cache is shared, so every worker and process that maps the same
    /// file reads one copy; the OS may still drop it under memory pressure.
    MappedPreload,
}

impl Qwen4Config {
    /// Width of the residual: every stream side by side.
    pub const fn residual_dim(&self, hidden: u32) -> u32 {
        self.streams * hidden
    }
}

/// A decision head over the backbone's final hidden states (Cloudflare's
/// `clef`): no text is generated, every answer option gets one score.
///
/// Read from `clef.decision.*` and `clef.attention.layer_norm_epsilon`,
/// following llama.cpp's `llama_model_clef::load_arch_hparams`. The head's
/// width and feed-forward width are tensor shapes, checked when it loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecisionConfig {
    /// Leading evidence-routing blocks (option queries read the prompt).
    pub routing_layers: u32,
    /// Joint decoder blocks after them (questions read each other and the prompt).
    pub joint_layers: u32,
    /// Attention heads inside the head.
    pub heads: u32,
    /// IEEE fp32 bits of the head's LayerNorm epsilon (keeps config equality exact).
    pub layer_norm_eps_bits: u32,
}

impl DecisionConfig {
    /// The head's `torch.nn.LayerNorm` epsilon.
    pub fn layer_norm_eps(self) -> f32 {
        f32::from_bits(self.layer_norm_eps_bits)
    }
}

/// Complete structural description of the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelConfig {
    /// Human-readable model identifier.
    pub name: &'static str,
    /// The GGUF `general.architecture` string a file must declare to be this
    /// model.
    ///
    /// Also the prefix every hyperparameter key in the file carries, so it is
    /// what [`Self::hparam_key`] builds metadata lookups from rather than any
    /// module hard-coding `"qwen35moe."`.
    pub architecture: &'static str,
    /// Parameter count the model is published under (zero when unknown), used only as the centre
    /// of [`crate::verify::check_config`]'s plausibility band.
    pub advertised_params: u64,
    /// Total transformer layers.
    pub num_layers: u32,
    /// Residual stream width.
    pub hidden_size: u32,
    /// Vocabulary size. Input and output embeddings are untied in this model,
    /// so this counts toward parameters twice.
    pub vocab_size: u32,
    /// Length of the repeating layer pattern.
    pub pattern_period: u32,
    /// Position of the attention layer within each pattern period.
    ///
    /// The pattern is `period - 1` Gated DeltaNet layers followed by one
    /// Gated Attention layer.
    pub attention_offset: u32,
    /// Gated DeltaNet geometry.
    pub gdn: GdnConfig,
    /// Gated Attention geometry.
    pub attention: AttentionConfig,
    /// Feed-forward geometry, applied on every layer.
    pub ffn: FfnConfig,
    /// Native trained context length in tokens.
    pub native_context: u32,
    /// Extended context budget for reference presets; loaded files use native context.
    pub yarn_context: u32,
    /// Whether the model ships a trained multi-token-prediction head.
    pub has_mtp: bool,
    /// Architecture-specific MoVA and mixed-FFN semantics.
    pub k2: Option<K2Config>,
    /// A decision head in place of text generation (`clef`).
    pub decision: Option<DecisionConfig>,
    /// The looped architecture's geometry (`inkling2_loop`).
    pub inkling: Option<crate::inkling::InklingConfig>,
    /// Hyper-connection streams, sparse attention and the n-gram embedding
    /// (`qwen4exp`).
    pub qwen4: Option<Qwen4Config>,
    /// The sliding/full attention pattern, rotary base and logit soft cap
    /// (`muse-glimmer`).
    pub muse: Option<crate::muse::MuseConfig>,
    /// The attention cache's element format. A serving choice; see
    /// [`KvCacheTypes`].
    pub kv_cache: KvCacheTypes,
}

impl ModelConfig {
    /// The target model: `unsloth/Qwen3.6-35B-A3B-GGUF`.
    ///
    /// Transcribed from Qwen's published `config.json`. Verified against the
    /// published 35B total parameter count by [`crate::verify::check_config`].
    pub const fn qwen3_6_35b_a3b() -> Self {
        Self {
            name: "Qwen3.6-35B-A3B",
            architecture: "qwen35moe",
            advertised_params: 35_000_000_000,
            num_layers: 40,
            hidden_size: 2048,
            vocab_size: 248_320,
            pattern_period: 4,
            attention_offset: 3,
            gdn: GdnConfig {
                value_heads: 32,
                qk_heads: 16,
                head_dim: 128,
                conv_kernel: 4,
                chunk_len: 64,
            },
            attention: AttentionConfig {
                q_heads: 16,
                kv_heads: 2,
                head_dim: 256,
                rope_dim: 64,
            },
            ffn: FfnConfig::Moe(MoeConfig {
                num_experts: 256,
                experts_per_token: 8,
                shared_experts: 1,
                expert_intermediate: 512,
            }),
            native_context: 262_144,
            yarn_context: 1_010_000,
            has_mtp: true,
            k2: None,
            decision: None,
            inkling: None,
            qwen4: None,
            muse: None,
            kv_cache: KvCacheTypes::F16,
        }
    }

    /// The dense sibling: `unsloth/Qwen3.8-27B-GGUF`.
    ///
    /// Transcribed from the GGUF's own `qwen35.*` hyperparameters, which are
    /// what `gguf-info` reports and what `llama.cpp`'s `qwen35` loader
    /// reads:
    ///
    /// ```text
    ///   block_count 65 (64 layers + one MTP head)   embedding_length 5120
    ///   attention.head_count 24 / head_count_kv 4   key/value_length 256
    ///   rope.dimension_count 64                     full_attention_interval 4
    ///   ssm.inner_size 6144  state_size 128         time_step_rank 48
    ///   ssm.group_count 16   conv_kernel 4          feed_forward_length 17408
    /// ```
    ///
    /// The GDN head split is not stated directly: `ssm.inner_size` is the
    /// value width and `ssm.group_count` the number of q/k heads, so with
    /// `ssm_norm.weight` of length 128 the head dimension is 128, giving 48
    /// value heads and 16 q/k heads. That reading is checked against the
    /// file: `attn_qkv.weight` is `[5120, 10240]` and `10240 = 2*16*128 +
    /// 48*128`.
    ///
    /// Verified against the published 27B figure by
    /// [`crate::verify::check_config`].
    pub const fn qwen3_8_27b() -> Self {
        Self {
            name: "Qwen3.8-27B",
            architecture: "qwen35",
            advertised_params: 27_000_000_000,
            num_layers: 64,
            hidden_size: 5120,
            vocab_size: 248_320,
            pattern_period: 4,
            attention_offset: 3,
            gdn: GdnConfig {
                value_heads: 48,
                qk_heads: 16,
                head_dim: 128,
                conv_kernel: 4,
                chunk_len: 64,
            },
            attention: AttentionConfig {
                q_heads: 24,
                kv_heads: 4,
                head_dim: 256,
                rope_dim: 64,
            },
            ffn: FfnConfig::Dense(DenseFfnConfig {
                intermediate: 17_408,
            }),
            native_context: 262_144,
            yarn_context: 1_010_000,
            has_mtp: true,
            k2: None,
            decision: None,
            inkling: None,
            qwen4: None,
            muse: None,
            kv_cache: KvCacheTypes::F16,
        }
    }

    /// Every model this engine has a transcribed configuration for.
    pub const KNOWN: [fn() -> Self; 3] = [
        Self::qwen3_6_35b_a3b,
        Self::qwen3_8_27b,
        Self::k2_horizon_36b_a4b,
    ];

    /// IFM's published K2-Horizon-MoVA-36B-A4B configuration.
    pub const fn k2_horizon_36b_a4b() -> Self {
        Self {
            name: "K2-Horizon-MoVA-36B-A4B",
            architecture: "k2-horizon",
            advertised_params: 36_000_000_000,
            num_layers: 48,
            hidden_size: 2560,
            vocab_size: 250_624,
            pattern_period: 1,
            attention_offset: 0,
            // Unused: this architecture has no recurrent layers.
            gdn: GdnConfig {
                value_heads: 1,
                qk_heads: 1,
                head_dim: 128,
                conv_kernel: 4,
                chunk_len: 64,
            },
            attention: AttentionConfig {
                q_heads: 32,
                kv_heads: 8,
                head_dim: 128,
                rope_dim: 128,
            },
            ffn: FfnConfig::Moe(MoeConfig {
                num_experts: 100,
                experts_per_token: 8,
                shared_experts: 1,
                expert_intermediate: 768,
            }),
            native_context: 524_288,
            yarn_context: 524_288,
            has_mtp: false,
            k2: Some(K2Config {
                leading_dense_layers: 3,
                dense_intermediate: 6144,
                norm_groups: 2,
                value_experts: 64,
                values_per_token: 4,
                route_scale_bits: 2.5f32.to_bits(),
            }),
            decision: None,
            inkling: None,
            qwen4: None,
            muse: None,
            kv_cache: KvCacheTypes::F16,
        }
    }

    /// Feed-forward geometry at a particular trunk layer.
    pub const fn ffn_for_layer(&self, layer: u32) -> FfnConfig {
        if let Some(k) = self.k2
            && layer < k.leading_dense_layers
        {
            FfnConfig::Dense(DenseFfnConfig {
                intermediate: k.dense_intermediate,
            })
        } else {
            self.ffn
        }
    }

    /// The reference preset for an architecture, for examples and tests.
    /// Runtime callers must use [`Self::from_gguf`] to read actual geometry.
    ///
    /// Returns `None` rather than guessing: a file whose architecture is not
    /// listed here has hyperparameters nobody has transcribed, and inferring
    /// them from the tensor shapes would produce a model that loads and is
    /// wrong.
    pub fn for_architecture(architecture: &str) -> Option<Self> {
        Self::KNOWN
            .iter()
            .map(|f| f())
            .find(|c| c.architecture == architecture)
    }

    /// Derive geometry from a supported GGUF's architecture-scoped metadata.
    ///
    /// Named constructors remain reference presets for tests and budget examples;
    /// loading never uses their dimensions as defaults.
    pub fn from_gguf(file: &llmcuda_gguf::GgufFile) -> Result<Self, crate::gguf::ConfigLoadError> {
        crate::gguf::load(file)
    }

    /// Whether the declared MTP block's complete tensor set is in the file.
    ///
    /// Some exports retain MTP metadata while stripping its weights. Keep
    /// `has_mtp` as structural metadata so removing those weights never changes
    /// the trunk layer count. Activation additionally requires an explicit
    /// serving request. Tensor shapes are validated when the head is loaded.
    pub fn mtp_available(&self, file: &llmcuda_gguf::GgufFile) -> bool {
        self.has_mtp
            && crate::WeightSchema::with_mtp(self)
                .specs()
                .iter()
                .filter(|spec| spec.layer == Some(self.num_layers))
                .all(|spec| file.tensor(&spec.name).is_some())
    }

    /// The full GGUF metadata key for an architecture-scoped hyperparameter.
    ///
    /// `cfg.hparam_key("rope.freq_base")` is `"qwen35moe.rope.freq_base"` for
    /// the MoE model and `"qwen35.rope.freq_base"` for the dense one. Every
    /// hyperparameter in a GGUF is prefixed this way, so a module that spells
    /// one architecture's prefix into a literal reads nothing at all on the
    /// other — silently, since these lookups all have defaults.
    pub fn hparam_key(&self, suffix: &str) -> String {
        format!("{}.{suffix}", self.architecture)
    }

    /// The MoE geometry, if this model has one.
    pub const fn moe(&self) -> Option<MoeConfig> {
        self.ffn.moe()
    }

    /// The dense FFN geometry, if this model has one.
    pub const fn dense_ffn(&self) -> Option<DenseFfnConfig> {
        self.ffn.dense()
    }

    /// Number of multi-token-prediction blocks that follow the transformer
    /// layers.
    ///
    /// The GGUF file reports `block_count = 41` for a 40-layer model: block 40
    /// is the MTP head, a complete dense-attention block with its own MoE.
    /// Anything iterating "all blocks in the file" must account for it, and
    /// anything iterating "the layers that produce the next token" must not.
    pub const fn mtp_layers(&self) -> u32 {
        if self.has_mtp { 1 } else { 0 }
    }

    /// Total blocks present in the GGUF file, MTP head included.
    pub const fn num_blocks(&self) -> u32 {
        self.num_layers + self.mtp_layers()
    }

    /// Which mixer the layer at `index` uses.
    ///
    /// The pattern repeats with period [`Self::pattern_period`]: three Gated
    /// DeltaNet layers, then one Gated Attention layer.
    pub const fn layer_kind(&self, index: u32) -> LayerKind {
        if index % self.pattern_period == self.attention_offset {
            LayerKind::GatedAttention
        } else {
            LayerKind::GatedDeltaNet
        }
    }

    /// Number of layers holding growing KV cache.
    ///
    /// Only these count toward per-token cache capacity.
    ///
    /// For `inkling2_loop` these are its cache slots, one per layer
    /// application; how many of them grow is
    /// [`Self::kv_cache_bytes_per_token`]'s business.
    pub const fn num_attention_layers(&self) -> u32 {
        if let Some(m) = &self.muse {
            return m.full_count(self.num_layers);
        }
        match &self.inkling {
            Some(k) => k.slots(self.num_layers),
            None => self.num_layers / self.pattern_period,
        }
    }

    /// Number of layers holding fixed-size recurrent state.
    pub const fn num_gdn_layers(&self) -> u32 {
        if self.muse.is_some() {
            return 0;
        }
        match &self.inkling {
            Some(_) => 0,
            None => self.num_layers - self.num_attention_layers(),
        }
    }

    /// Bytes of KV cache consumed per token across all attention layers.
    ///
    /// At f16 this is 20,480 B/token — the term that comes to dominate decode
    /// bandwidth past roughly 100K context. See `docs/MODEL.md`.
    pub const fn kv_bytes_per_token(&self, elem_size: u64) -> u64 {
        self.attention.kv_bytes_per_token_per_layer(elem_size) * self.num_attention_layers() as u64
    }

    /// Bytes of KV cache per token across all attention layers, in the
    /// formats [`Self::kv_cache`] selects.
    ///
    /// Equal to `kv_bytes_per_token(2)` when both halves are binary16; with
    /// both at `Q8_0` it is 17/32 of that.
    ///
    /// For `inkling2_loop` only the full-attention slots grow with the
    /// sequence; the sliding ones are rings, counted per sequence by
    /// [`Self::gdn_state_bytes_per_sequence`].
    pub const fn kv_cache_bytes_per_token(&self) -> u64 {
        let row = self.attention.kv_heads as u64 * self.attention.head_dim as u64;
        // `muse-glimmer`'s are its full layers, which
        // `num_attention_layers` already counts alone.
        let growing = match &self.inkling {
            Some(k) => k.full_slots(self.num_layers),
            None => self.num_attention_layers(),
        };
        (self.kv_cache.k.row_bytes(row) + self.kv_cache.v.row_bytes(row)) * growing as u64
    }

    /// Bytes of recurrent state held per sequence across all GDN layers.
    ///
    /// Constant in sequence length: about 60 MiB per slot.
    ///
    /// This is the cache's second group: what a sequence holds whatever its
    /// length. `inkling2_loop` has no recurrent layers, and its second
    /// group is the sliding slots' ring caches — fixed, and at ~16 MiB a
    /// slot a different page size from an attention block, which is what
    /// the two groups are for.
    pub const fn gdn_state_bytes_per_sequence(&self) -> u64 {
        // `muse-glimmer`'s second group is its sliding layers' rings, in
        // binary16 whatever `kv_cache` says.
        if let Some(m) = &self.muse {
            let row = self.attention.kv_heads as u64 * self.attention.head_dim as u64;
            return m.ring_bytes(self.num_layers, row);
        }
        match &self.inkling {
            Some(k) => {
                // The rings' format is their own: binary16 whatever
                // `kv_cache` says, unless `sliding_q8`.
                let row = self.attention.kv_heads as u64 * self.attention.head_dim as u64;
                let format = if k.sliding_q8 {
                    KvCacheType::Q8_0
                } else {
                    KvCacheType::F16
                };
                2 * format.row_bytes(row)
                    * k.ring_rows() as u64
                    * k.sliding_slots(self.num_layers) as u64
            }
            None => self.gdn.state_bytes_per_layer() * self.num_gdn_layers() as u64,
        }
    }

    /// Total parameters held in feed-forward weights across all layers.
    ///
    /// The bulk of either model: about 32.2B of 34.2B on Qwen3.6-35B-A3B,
    /// about 17.1B of 26.9B on Qwen3.8-27B.
    pub const fn total_ffn_params(&self) -> u64 {
        {
            let mut total = 0;
            let mut layer = 0;
            while layer < self.num_layers {
                let f = self.ffn_for_layer(layer);
                total += f.units_per_layer() as u64
                    * 3
                    * self.hidden_size as u64
                    * f.intermediate() as u64;
                layer += 1;
            }
            total
        }
    }

    /// Feed-forward parameters actually read for a single token.
    ///
    /// Nine of 257 experts per layer on the MoE model — the sparsity the
    /// whole design exploits — and the entire MLP on the dense one, which is
    /// why the dense model reads roughly 6x the FFN weight per token despite
    /// being the smaller file.
    pub const fn active_ffn_params(&self) -> u64 {
        {
            let mut total = 0;
            let mut layer = 0;
            while layer < self.num_layers {
                let f = self.ffn_for_layer(layer);
                total +=
                    f.active_units() as u64 * 3 * self.hidden_size as u64 * f.intermediate() as u64;
                layer += 1;
            }
            total
        }
    }

    /// Parameters in the input and output embedding matrices combined.
    ///
    /// Untied in this model, so the vocabulary is paid for twice.
    pub const fn embedding_params(&self) -> u64 {
        2 * self.vocab_size as u64 * self.hidden_size as u64
    }

    /// Parameters in the LM head alone.
    ///
    /// A single matrix that dominates per-token weight traffic more than any
    /// other component; see `docs/MODEL.md`.
    pub const fn lm_head_params(&self) -> u64 {
        self.vocab_size as u64 * self.hidden_size as u64
    }

    /// Parameters in per-layer projections, excluding FFN experts and embeddings.
    ///
    /// Covers GDN q/k/v/gate/beta/output projections, attention q/k/v/output
    /// projections, the MoE router, and the short convolution.
    pub fn projection_params(&self) -> u64 {
        let h = u64::from(self.hidden_size);
        let mut total = 0u64;

        for layer in 0..self.num_layers {
            total += match self.layer_kind(layer) {
                LayerKind::GatedDeltaNet => {
                    let g = &self.gdn;
                    let v_dim = u64::from(g.value_heads) * u64::from(g.head_dim);
                    let qk_dim = u64::from(g.qk_heads) * u64::from(g.head_dim);
                    // q, k projections; v and the gate at value width; the
                    // output projection back to the residual stream.
                    let proj = h * (2 * qk_dim + 2 * v_dim) + v_dim * h;
                    // Per-head scalar decay and beta gates.
                    let gates = h * u64::from(g.value_heads) * 2;
                    // Depthwise short convolution over q, k, v.
                    let conv = (2 * qk_dim + v_dim) * u64::from(g.conv_kernel);
                    proj + gates + conv
                }
                LayerKind::GatedAttention => {
                    let a = &self.attention;
                    let q_dim = u64::from(a.q_heads) * u64::from(a.head_dim);
                    let kv_dim = u64::from(a.kv_heads) * u64::from(a.head_dim);
                    // q, k, v, output projections, plus the output gate.
                    if let Some(k) = self.k2 {
                        let values = if layer < k.leading_dense_layers {
                            1
                        } else {
                            u64::from(k.value_experts)
                        };
                        h * (2 * q_dim + kv_dim + values * kv_dim)
                            + q_dim * h
                            + if values > 1 { h * values } else { 0 }
                    } else {
                        h * (q_dim + 2 * kv_dim) + q_dim * h + h * q_dim
                    }
                }
            };
            // MoE router: hidden -> num_experts, on every layer. The dense
            // model has no router at all, not a router of width one.
            if let Some(m) = self.ffn_for_layer(layer).moe() {
                total += h * u64::from(m.num_experts);
            }
        }

        total
    }

    /// Total parameter count across the whole model.
    pub fn total_params(&self) -> u64 {
        self.total_ffn_params() + self.embedding_params() + self.projection_params()
    }

    /// Parameters read to decode a single token.
    ///
    /// Active experts, the LM head, and all projections — the numerator of the
    /// weight-bandwidth term in `docs/MODEL.md`.
    pub fn active_params_per_token(&self) -> u64 {
        let mut projections = self.projection_params();
        if let Some(k) = self.k2 {
            // All value experts are resident, but each token reads only top-k.
            projections -= u64::from(self.num_layers - k.leading_dense_layers)
                * u64::from(k.value_experts - k.values_per_token)
                * u64::from(self.hidden_size)
                * u64::from(self.attention.kv_heads * self.attention.head_dim);
        }
        self.active_ffn_params() + self.lm_head_params() + projections
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self::qwen3_6_35b_a3b()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> ModelConfig {
        ModelConfig::qwen3_6_35b_a3b()
    }

    #[test]
    fn layer_pattern_is_three_gdn_then_one_attention() {
        let c = cfg();
        let kinds: Vec<_> = (0..8).map(|i| c.layer_kind(i)).collect();
        assert_eq!(
            kinds,
            [
                LayerKind::GatedDeltaNet,
                LayerKind::GatedDeltaNet,
                LayerKind::GatedDeltaNet,
                LayerKind::GatedAttention,
                LayerKind::GatedDeltaNet,
                LayerKind::GatedDeltaNet,
                LayerKind::GatedDeltaNet,
                LayerKind::GatedAttention,
            ]
        );
    }

    #[test]
    fn layer_counts_match_published_architecture() {
        let c = cfg();
        assert_eq!(c.num_attention_layers(), 10);
        assert_eq!(c.num_gdn_layers(), 30);
        assert_eq!(
            c.num_attention_layers() + c.num_gdn_layers(),
            c.num_layers,
            "every layer must be classified exactly once"
        );
    }

    #[test]
    fn counting_layer_kinds_directly_agrees_with_the_closed_form() {
        let c = cfg();
        let attn = (0..c.num_layers)
            .filter(|&i| c.layer_kind(i).is_positional())
            .count() as u32;
        assert_eq!(attn, c.num_attention_layers());
    }

    #[test]
    fn kv_per_token_is_20480_bytes_at_f16() {
        // 10 layers x 2 KV heads x 256 head dim x 2 (K and V) x 2 bytes.
        assert_eq!(cfg().kv_bytes_per_token(2), 20_480);
    }

    #[test]
    fn typed_kv_bytes_match_binary16_by_default_and_shrink_per_half() {
        let k2 = ModelConfig::k2_horizon_36b_a4b();
        // 48 layers x 8 KV heads x 128 x 2 halves x 2 bytes = 192 KiB.
        assert_eq!(k2.kv_cache_bytes_per_token(), k2.kv_bytes_per_token(2));
        assert_eq!(k2.kv_cache_bytes_per_token(), 196_608);
        // A 1024-element Q8_0 row is 1024 codes and 32 binary16 scales.
        assert_eq!(KvCacheType::Q8_0.row_bytes(1024), 1088);
        let k_only = ModelConfig {
            kv_cache: KvCacheTypes {
                k: KvCacheType::Q8_0,
                v: KvCacheType::F16,
            },
            ..k2.clone()
        };
        assert_eq!(k_only.kv_cache_bytes_per_token(), 48 * (1088 + 2048));
        let both = ModelConfig {
            kv_cache: KvCacheTypes {
                k: KvCacheType::Q8_0,
                v: KvCacheType::Q8_0,
            },
            ..k2
        };
        assert_eq!(both.kv_cache_bytes_per_token() * 32, 196_608 * 17);
        assert!(both.kv_cache.is_quantized() && !KvCacheTypes::F16.is_quantized());
    }

    #[test]
    fn gdn_state_is_about_60_mib_per_sequence() {
        let c = cfg();
        // 32 heads x 128 x 128 x fp32 = 2 MiB per layer.
        assert_eq!(c.gdn.state_bytes_per_layer(), 2 * 1024 * 1024);
        let mib = c.gdn_state_bytes_per_sequence() / (1024 * 1024);
        assert_eq!(mib, 60);
    }

    #[test]
    fn total_params_match_the_published_35b_figure() {
        let total = cfg().total_params();
        // Published as 35B; the structural decomposition gives ~34.2B. A
        // transcription error in any field moves this well outside the band.
        assert!(
            (33_500_000_000..=35_500_000_000).contains(&total),
            "total params {total} outside expected band; a config field is likely wrong"
        );
    }

    #[test]
    fn expert_weights_dominate_the_parameter_count() {
        let c = cfg();
        let share = c.total_ffn_params() as f64 / c.total_params() as f64;
        assert!(share > 0.9, "experts should be >90% of params, got {share}");
    }

    fn dense() -> ModelConfig {
        ModelConfig::qwen3_8_27b()
    }

    #[test]
    fn the_dense_config_matches_the_published_27b_figure() {
        let total = dense().total_params();
        assert!(
            (26_000_000_000..=28_000_000_000).contains(&total),
            "total params {total} outside expected band; a config field is likely wrong"
        );
    }

    #[test]
    fn the_dense_model_reads_its_whole_ffn_per_token() {
        let d = dense();
        assert_eq!(d.total_ffn_params(), d.active_ffn_params());
        // And the MoE model, emphatically, does not: 9 units of 257.
        let m = cfg();
        assert!(m.active_ffn_params() * 25 < m.total_ffn_params());
    }

    #[test]
    fn the_smaller_file_reads_far_more_ffn_weight_per_token() {
        // The dense model's whole cost story, and the reason a decode
        // expectation transplanted from the MoE model reads wrong: 27B dense
        // touches 17.1B of FFN weight per token where 35B-A3B touches 1.13B.
        // The file is *smaller*; the per-token weight traffic is 15x larger.
        let ratio = dense().active_ffn_params() as f64 / cfg().active_ffn_params() as f64;
        assert!((14.0..16.0).contains(&ratio), "ratio {ratio}");
    }

    #[test]
    fn the_dense_model_holds_more_kv_and_more_recurrent_state_per_slot() {
        // 16 attention layers x 4 KV heads against 10 x 2, and 48 GDN layers
        // of 48 heads against 30 of 32. Both terms grow: 3.2x the KV per
        // token and 2.4x the recurrent state per slot, which is what makes
        // the smaller model the more expensive one to serve at depth.
        let d = dense();
        assert_eq!(d.num_attention_layers(), 16);
        assert_eq!(d.num_gdn_layers(), 48);
        assert_eq!(d.kv_bytes_per_token(2), 65_536);
        assert_eq!(d.gdn_state_bytes_per_sequence() / (1024 * 1024), 144);
    }

    #[test]
    fn active_params_are_roughly_three_billion() {
        let c = cfg();
        let active = c.active_params_per_token();
        assert!(
            (2_000_000_000..=3_500_000_000).contains(&active),
            "active params {active} should be near the advertised 3B"
        );
    }

    #[test]
    fn naive_dispatch_would_launch_1080_gemvs_per_token() {
        let c = cfg();
        assert_eq!(
            c.moe()
                .expect("the MoE model has a routed block")
                .naive_gemvs_per_token(c.num_layers),
            1080
        );
    }

    #[test]
    fn attention_is_16_to_2_grouped_query() {
        let c = cfg();
        assert_eq!(c.attention.gqa_ratio(), 8);
        // Partial rotary: only a quarter of each head is rotated.
        assert!((c.attention.rope_fraction() - 0.25).abs() < 1e-12);
    }
}
