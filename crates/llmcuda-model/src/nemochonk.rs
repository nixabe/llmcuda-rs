//! `nemochonk` (NemoChonk Nano 95B A7B): recurrent layers of a delta rule
//! that updates three times a token, eight sparse multi-query attention
//! layers, and experts that run in a narrow latent space.
//!
//! The layers are not periodic: which of them attend, which have a
//! feed-forward block and of which kind are lists in the file. Every block
//! reads a fixed mix of three residual streams and writes back to all of
//! them ([`NemoConfig::streams`]).
//!
//! Keys and their validation follow llama.cpp's
//! `llama_model_nemochonk::load_arch_hparams` (`src/models/nemochonk.cpp`)
//! at 0fd7adf8e. What that function fixes and no key says is a constant
//! here: [`NemoConfig::STEPS`] and [`NemoConfig::RELU_LIMIT`].

use llmcuda_gguf::{GgufFile, GgufValue};

use crate::config::{AttentionConfig, DenseFfnConfig, FfnConfig, GdnConfig, KvCacheTypes};
use crate::features::{CacheFormats, DeviceBackend, Drafters, Features, PrefixReuse};
use crate::gguf::{ConfigLoadError, Keys, check, invalid};
use crate::settings::{ModelSettings, Settings};
use crate::split::SplitModes;
use crate::{ModelConfig, MoeConfig};

/// The architecture string.
pub const ARCHITECTURE: &str = "nemochonk";

/// The most layers a file may hold: the layer lists are bit masks.
pub const MAX_LAYERS: u32 = 64;

/// The feed-forward block of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoFfn {
    /// The layer is its mixer alone.
    None,
    /// One ungated MLP.
    Dense,
    /// A shared expert, and routed experts between two latent projections.
    Moe,
}

/// What `nemochonk` adds to [`ModelConfig`].
///
/// [`ModelConfig::gdn`] holds the recurrent layers' heads and key width;
/// [`ModelConfig::ffn`] the experts. Floats are stored as their bits so the
/// configuration stays `Eq`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemoConfig {
    /// Bit `i`: layer `i` attends. The others are recurrent.
    pub attention_layers: u64,
    /// Bit `i`: layer `i` has experts.
    pub moe_layers: u64,
    /// Bit `i`: layer `i` has a dense feed-forward block.
    pub dense_layers: u64,
    /// Inner width of the dense blocks.
    pub dense_intermediate: u32,
    /// Residual streams.
    pub streams: u32,
    /// Width the routed experts read and write.
    pub latent: u32,
    /// Width of one recurrent head's values. Its keys are
    /// [`GdnConfig::head_dim`] wide, so a head's state is not square.
    pub value_dim: u32,
    /// Query heads of the attention indexer, over one shared key head.
    pub indexer_heads: u32,
    /// Width of an indexer head.
    pub indexer_head_dim: u32,
    /// Most positions an attention layer reads: past this many the indexer
    /// keeps the best.
    pub sparse_budget: u32,
    /// Whether the router's bias is added to its logits, rather than to
    /// their sigmoids. Either way it picks experts and does not weigh them.
    pub bias_on_logits: bool,
    /// Bits of the factor on the normalized expert weights.
    pub route_scale_bits: u32,
    /// Bits of the RMS norms' epsilon.
    pub rms_eps_bits: u32,
    /// Bits of the epsilon of the indexer's two layer norms.
    pub layer_norm_eps_bits: u32,
    /// Bits of the least log decay of the recurrent state; zero for no
    /// bound.
    pub decay_min_bits: u32,
    /// Whether the vision tower's blocks stay in host memory and pass
    /// through the card as an image is encoded. A serving choice, not in the
    /// file.
    pub vision_on_demand: bool,
    /// Whether an MTP block drafts, which keeps some of a sequence too. As
    /// much a serving choice.
    pub drafted: bool,
}

impl NemoConfig {
    /// Delta-rule updates a token makes, each with a key, a value and a rate
    /// of its own. The state decays before the first and is read after the
    /// last.
    pub const STEPS: u32 = 3;

    /// Where the activation of every feed-forward block saturates:
    /// `relu(L * tanh(x / L))^2`.
    pub const RELU_LIMIT: f32 = 16.0;

    /// The epsilon under the L2 norm of a recurrent query or key head.
    pub const QK_NORM_EPS: f32 = 1e-6;

    /// Whether `layer` attends.
    pub const fn is_attention(&self, layer: u32) -> bool {
        self.attention_layers >> layer & 1 == 1
    }

    /// The feed-forward block of `layer`.
    pub const fn ffn(&self, layer: u32) -> NemoFfn {
        if self.moe_layers >> layer & 1 == 1 {
            NemoFfn::Moe
        } else if self.dense_layers >> layer & 1 == 1 {
            NemoFfn::Dense
        } else {
            NemoFfn::None
        }
    }

    /// Channels of a recurrent layer's convolution: the query, then every
    /// step's key, then every step's value.
    pub const fn conv_channels(&self, gdn: &GdnConfig) -> u32 {
        gdn.qk_heads * (gdn.head_dim + Self::STEPS * (gdn.head_dim + self.value_dim))
    }

    /// Elements of a recurrent layer's convolution history.
    pub const fn conv_elements(&self, gdn: &GdnConfig) -> u32 {
        (gdn.conv_kernel - 1) * self.conv_channels(gdn)
    }

    /// Elements of a recurrent layer's state.
    pub const fn state_elements(&self, gdn: &GdnConfig) -> u32 {
        gdn.qk_heads * gdn.head_dim * self.value_dim
    }

    /// The factor on the normalized expert weights.
    pub fn route_scale(&self) -> f32 {
        f32::from_bits(self.route_scale_bits)
    }

    /// The RMS norms' epsilon.
    pub fn rms_eps(&self) -> f32 {
        f32::from_bits(self.rms_eps_bits)
    }

    /// The epsilon of the indexer's layer norms.
    pub fn layer_norm_eps(&self) -> f32 {
        f32::from_bits(self.layer_norm_eps_bits)
    }

    /// The least log decay, negative, or zero for no bound.
    pub fn decay_min(&self) -> f32 {
        f32::from_bits(self.decay_min_bits)
    }
}

impl ModelSettings for NemoConfig {
    fn ffn_for_layer(&self, config: &ModelConfig, layer: u32) -> FfnConfig {
        match self.ffn(layer) {
            NemoFfn::Moe => config.ffn,
            NemoFfn::Dense => FfnConfig::Dense(DenseFfnConfig {
                intermediate: self.dense_intermediate,
            }),
            NemoFfn::None => FfnConfig::Dense(DenseFfnConfig { intermediate: 0 }),
        }
    }

    fn attention_layers(&self, _config: &ModelConfig) -> u32 {
        self.attention_layers.count_ones()
    }

    /// The convolution history and the state, both fp32. The indexer's keys
    /// grow with the sequence and are not counted here.
    fn fixed_bytes(&self, config: &ModelConfig) -> u64 {
        let elements = self.conv_elements(&config.gdn) + self.state_elements(&config.gdn);
        4 * u64::from(elements) * u64::from(self.recurrent_layers(config))
    }
}

/// What it can be served with, on CUDA alone. The
/// indexer's keys stay binary16 whatever the caches are.
pub(crate) fn features(backend: DeviceBackend) -> Option<Features> {
    match backend {
        DeviceBackend::Cuda => Some(Features {
            images: true,
            vision_on_demand: true,
            drafters: Drafters {
                ngram: false,
                mtp: false,
                trained: false,
            },
            mtp_file: true,
            cache: CacheFormats::Alike,
            needs_template: true,
            reuse: PrefixReuse::Checkpoints,
            vram_checkpoints: true,
            split: SplitModes {
                layer: true,
                tensor: false,
            },
            ..Features::QWEN35
        }),
        DeviceBackend::Hip => None,
    }
}

pub(crate) fn load(file: &GgufFile) -> Result<ModelConfig, ConfigLoadError> {
    let keys = Keys::new(file, ARCHITECTURE);
    let required = |suffix: &str| keys.required(suffix);
    let fixed = |suffix: &str, only: u32| match required(suffix)? {
        v if v == only => Ok(()),
        v => Err(invalid(
            &keys.key(suffix),
            &format!("only {only} is supported, not {v}"),
        )),
    };
    let float = |suffix: &str| {
        let k = keys.key(suffix);
        match file.get_f32(&k) {
            Some(v) if v.is_finite() && v > 0.0 => Ok(v),
            _ => Err(invalid(&k, "expected a positive float")),
        }
    };

    let blocks = required("block_count")?;
    let mtp = keys.optional("nextn_predict_layers")?.unwrap_or(0);
    if mtp > 1 || mtp >= blocks || blocks > MAX_LAYERS {
        return Err(invalid(
            &keys.key("block_count"),
            "expected at most 64 blocks, at most one of them an MTP block",
        ));
    }
    let layers = blocks - mtp;

    let q_heads = required("attention.head_count")?;
    let head_dim = required("attention.key_length")?;
    if required("attention.value_length")? != head_dim {
        return Err(invalid(
            &keys.key("attention.value_length"),
            "unequal key/value head dimensions are unsupported",
        ));
    }
    let attention_layers = mask(&keys, "attention.head_count_kv", blocks, layers, 1)?;
    let dense_intermediate = widest(&keys, "feed_forward_length", blocks)?;
    let dense_layers = mask(
        &keys,
        "feed_forward_length",
        blocks,
        layers,
        dense_intermediate,
    )?;
    let expert_intermediate = widest(&keys, "expert_feed_forward_length", blocks)?;
    let moe_layers = mask(
        &keys,
        "expert_feed_forward_length",
        blocks,
        layers,
        expert_intermediate,
    )?;
    if moe_layers & dense_layers != 0 || attention_layers == 0 || moe_layers == 0 {
        return Err(invalid(
            &keys.key("expert_feed_forward_length"),
            "a layer has experts or a dense block, not both, and some layer attends",
        ));
    }

    fixed("expert_gating_func", 2)?;
    fixed("expert_shared_count", 1)?;
    fixed("hyper_connection.count", 3)?;
    fixed("ssm.conv_kernel", 4)?;
    let norm = keys.key("expert_weights_norm");
    if !matches!(file.get(&norm), Some(GgufValue::Bool(true))) {
        return Err(invalid(&norm, "only normalized weights are supported"));
    }
    let space = keys.key("router_bias_space");
    let bias_on_logits = match file.get_str(&space) {
        Some("score") => false,
        Some("logit") => true,
        _ => return Err(invalid(&space, "expected `score` or `logit`")),
    };

    // One head count for queries, keys and values, keys of 128 and values
    // of 64, which is all llama.cpp takes.
    let heads = required("ssm.group_count")?;
    fixed("ssm.time_step_rank", heads)?;
    fixed("ssm.state_size", 128)?;
    let value_dim = 64;
    fixed("ssm.inner_size", heads.saturating_mul(value_dim))?;
    let decay_key = keys.key("ssm.decay_min");
    let decay_min = match file.get(&decay_key) {
        None => 0.0,
        Some(_) => file
            .get_f32(&decay_key)
            .filter(|v| v.is_finite())
            .ok_or_else(|| invalid(&decay_key, "expected a finite float"))?,
    };

    let nemo = NemoConfig {
        attention_layers,
        moe_layers,
        dense_layers,
        dense_intermediate,
        streams: 3,
        latent: required("moe_latent_size")?,
        value_dim,
        indexer_heads: required("attention.indexer.head_count")?,
        indexer_head_dim: required("attention.indexer.key_length")?,
        sparse_budget: required("attention.indexer.top_k")?,
        bias_on_logits,
        route_scale_bits: float("expert_weights_scale")?.to_bits(),
        rms_eps_bits: float("attention.layer_norm_rms_epsilon")?.to_bits(),
        layer_norm_eps_bits: float("attention.layer_norm_epsilon")?.to_bits(),
        decay_min_bits: decay_min.min(0.0).to_bits(),
        vision_on_demand: false,
        drafted: false,
    };
    // The drafter's file has no tokenizer of its own.
    let vocab_size = required("vocab_size")?;
    if let Some(tokens) = file.get_string_array("tokenizer.ggml.tokens")
        && tokens.len() != vocab_size as usize
    {
        return Err(invalid(
            &keys.key("vocab_size"),
            "does not match tokenizer.ggml.tokens",
        ));
    }
    let native_context = required("context_length")?;
    check(ModelConfig {
        name: ARCHITECTURE,
        architecture: ARCHITECTURE,
        advertised_params: 0,
        num_layers: layers,
        hidden_size: required("embedding_length")?,
        vocab_size,
        // The layer lists are the bit masks; the generic period is unused.
        pattern_period: 1,
        attention_offset: 0,
        gdn: GdnConfig {
            value_heads: heads,
            qk_heads: heads,
            head_dim: 128,
            conv_kernel: 4,
            chunk_len: 64,
        },
        attention: AttentionConfig {
            q_heads,
            kv_heads: 1,
            head_dim,
            // No position is encoded: the recurrent layers carry the order.
            rope_dim: 0,
        },
        ffn: FfnConfig::Moe(MoeConfig {
            num_experts: required("expert_count")?,
            experts_per_token: required("expert_used_count")?,
            shared_experts: 1,
            expert_intermediate,
        }),
        native_context,
        yarn_context: native_context,
        has_mtp: mtp == 1,
        settings: Settings::new(nemo),
        kv_cache: KvCacheTypes::F16,
    })
}

/// A list of one entry a block, the MTP block's included.
fn per_block(keys: &Keys<'_>, suffix: &str, blocks: u32) -> Result<Vec<u64>, ConfigLoadError> {
    let k = keys.key(suffix);
    match keys.file.get_uint_array(&k) {
        Some(v) if v.len() == blocks as usize => Ok(v),
        _ => Err(invalid(&k, "expected an integer for every block")),
    }
}

/// The largest entry of a list, which is not zero.
fn widest(keys: &Keys<'_>, suffix: &str, blocks: u32) -> Result<u32, ConfigLoadError> {
    let widest = per_block(keys, suffix, blocks)?.into_iter().max();
    widest
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| invalid(&keys.key(suffix), "no block has any, or one too wide"))
}

/// The trunk layers whose entry of a list is `value`; the others' is zero.
fn mask(
    keys: &Keys<'_>,
    suffix: &str,
    blocks: u32,
    layers: u32,
    value: u32,
) -> Result<u64, ConfigLoadError> {
    let mut mask = 0;
    for (i, v) in per_block(keys, suffix, blocks)?.into_iter().enumerate() {
        if v == u64::from(value) {
            mask |= u64::from(i < layers as usize) << i;
        } else if v != 0 {
            return Err(invalid(
                &keys.key(suffix),
                &format!("block {i} has {v}, where only 0 and {value} are supported"),
            ));
        }
    }
    Ok(mask)
}
