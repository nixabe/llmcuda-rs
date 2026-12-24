//! A whole model, its published shapes, and what follows from one.

use super::parts::{
    AttentionConfig, DenseFfnConfig, FfnConfig, GdnConfig, KvCacheTypes, LayerKind, MoeConfig,
};
use crate::settings::{ModelSettings, Settings};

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
    /// What this model adds to the geometry above, for the models that add
    /// anything: read with [`Self::get`].
    pub settings: Settings,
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
            settings: Settings::NONE,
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
            settings: Settings::NONE,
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
    pub fn k2_horizon_36b_a4b() -> Self {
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
            settings: Settings::new(crate::K2Config {
                leading_dense_layers: 3,
                dense_intermediate: 6144,
                norm_groups: 2,
                value_experts: 64,
                values_per_token: 4,
                route_scale_bits: 2.5f32.to_bits(),
            }),
            kv_cache: KvCacheTypes::F16,
        }
    }

    /// Feed-forward geometry at a particular trunk layer.
    pub fn ffn_for_layer(&self, layer: u32) -> FfnConfig {
        self.settings.model().ffn_for_layer(self, layer)
    }

    /// This model's own settings, if they are a `T`.
    pub fn get<T: ModelSettings>(&self) -> Option<&T> {
        self.settings.get()
    }

    /// As [`Self::get`], to change a serving choice among them.
    pub fn get_mut<T: ModelSettings>(&mut self) -> Option<&mut T> {
        self.settings.get_mut()
    }

    /// Whether this model's own settings are a `T`.
    pub fn has<T: ModelSettings>(&self) -> bool {
        self.get::<T>().is_some()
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

    /// What this model can be served with on `backend`; `None` where it does
    /// not run.
    pub fn features(&self, backend: crate::DeviceBackend) -> Option<crate::Features> {
        crate::Architecture::named(self.architecture)?.features(backend)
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
    /// A model that runs a layer more than once counts it as often: one per
    /// cache it holds. How many of them grow is
    /// [`Self::kv_cache_bytes_per_token`]'s business.
    pub fn num_attention_layers(&self) -> u32 {
        self.settings.model().attention_layers(self)
    }

    /// Number of layers holding fixed-size recurrent state.
    pub fn num_gdn_layers(&self) -> u32 {
        self.settings.model().recurrent_layers(self)
    }

    /// Bytes of KV cache consumed per token across all attention layers.
    ///
    /// At f16 this is 20,480 B/token — the term that comes to dominate decode
    /// bandwidth past roughly 100K context. See `docs/MODEL.md`.
    pub fn kv_bytes_per_token(&self, elem_size: u64) -> u64 {
        self.attention.kv_bytes_per_token_per_layer(elem_size) * self.num_attention_layers() as u64
    }

    /// Bytes of KV cache per token across all attention layers, in the
    /// formats [`Self::kv_cache`] selects.
    ///
    /// Equal to `kv_bytes_per_token(2)` when both halves are binary16; with
    /// both at `Q8_0` it is 17/32 of that.
    ///
    /// Only the caches that grow with the sequence: one of fixed size is
    /// counted per sequence by [`Self::gdn_state_bytes_per_sequence`].
    pub fn kv_cache_bytes_per_token(&self) -> u64 {
        if let Some(bytes) = self.settings.model().cache_bytes_per_token(self) {
            return bytes;
        }
        let row = self.attention.kv_row();
        (self.kv_cache.k.row_bytes(row) + self.kv_cache.v.row_bytes(row))
            * u64::from(self.settings.model().growing_layers(self))
    }

    /// Bytes of recurrent state held per sequence across all GDN layers.
    ///
    /// Constant in sequence length: about 60 MiB per slot.
    ///
    /// This is the cache's second group: what a sequence holds whatever its
    /// length. A model without recurrent layers may still have one, the ring
    /// caches of its sliding-window layers, at a different page size from an
    /// attention block, which is what the two groups are for.
    pub fn gdn_state_bytes_per_sequence(&self) -> u64 {
        self.settings.model().fixed_bytes(self)
    }

    /// Total parameters held in feed-forward weights across all layers.
    ///
    /// The bulk of either model: about 32.2B of 34.2B on Qwen3.6-35B-A3B,
    /// about 17.1B of 26.9B on Qwen3.8-27B.
    pub fn total_ffn_params(&self) -> u64 {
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
    pub fn active_ffn_params(&self) -> u64 {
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
                LayerKind::GatedAttention => self.settings.model().attention_params(self, layer),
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
        let projections = self.projection_params() - self.settings.model().idle_params(self);
        self.active_ffn_params() + self.lm_head_params() + projections
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self::qwen3_6_35b_a3b()
    }
}
