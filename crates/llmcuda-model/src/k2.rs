//! `k2-horizon` (K2-Horizon-MoVA-36B-A4B): full attention on every layer
//! with routed values, grouped RMS norms, leading dense FFNs and sigmoid
//! MoE routing.

use llmcuda_gguf::{GgufFile, GgufValue};

use crate::features::{CacheFormats, DeviceBackend, Features};
use crate::gguf::{ConfigLoadError, Keys, Trunk, check, invalid, trunk};
use crate::settings::{ModelSettings, Settings};
use crate::{DenseFfnConfig, FfnConfig, ModelConfig};

/// The architecture string.
pub const ARCHITECTURE: &str = "k2-horizon";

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

impl ModelSettings for K2Config {
    fn ffn_for_layer(&self, config: &ModelConfig, layer: u32) -> FfnConfig {
        if layer < self.leading_dense_layers {
            FfnConfig::Dense(DenseFfnConfig {
                intermediate: self.dense_intermediate,
            })
        } else {
            config.ffn
        }
    }

    fn attention_params(&self, config: &ModelConfig, layer: u32) -> u64 {
        let a = &config.attention;
        let h = u64::from(config.hidden_size);
        let (q_dim, kv_dim) = (u64::from(a.q_heads) * u64::from(a.head_dim), a.kv_row());
        let values = if layer < self.leading_dense_layers {
            1
        } else {
            u64::from(self.value_experts)
        };
        h * (2 * q_dim + kv_dim + values * kv_dim)
            + q_dim * h
            + if values > 1 { h * values } else { 0 }
    }

    /// All value experts are resident, but each token reads only top-k.
    fn idle_params(&self, config: &ModelConfig) -> u64 {
        u64::from(config.num_layers - self.leading_dense_layers)
            * u64::from(self.value_experts - self.values_per_token)
            * u64::from(config.hidden_size)
            * config.attention.kv_row()
    }
}

/// What it can be served with.
pub(crate) fn features(backend: DeviceBackend) -> Option<Features> {
    Some(Features {
        images: false,
        cache: CacheFormats::Apart,
        needs_template: true,
        ..Features::qwen35(backend)?
    })
}

pub(crate) fn load(file: &GgufFile) -> Result<ModelConfig, ConfigLoadError> {
    let keys = Keys::new(file, ARCHITECTURE);
    let mut config = trunk(&keys, Trunk::Attention)?;
    let blocks = config.num_blocks();
    let scale = file
        .get_f32(&keys.key("expert_weights_scale"))
        .ok_or_else(|| {
            invalid(
                &keys.key("expert_weights_scale"),
                "required fp32 metadata is missing",
            )
        })?;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(invalid(
            &keys.key("expert_weights_scale"),
            "must be finite and positive",
        ));
    }
    if keys.required("expert_gating_func")? != 2
        || file.get(&keys.key("expert_weights_norm")) != Some(&GgufValue::Bool(true))
    {
        return Err(invalid(
            &keys.key("expert_gating_func"),
            "K2 requires sigmoid routing and normalized selected weights",
        ));
    }
    if keys.required("expert_shared_count")? != 1
        || keys.required("moe_every_n_layers")? != 1
        || config.has_mtp
    {
        return Err(invalid(
            &keys.key("expert_shared_count"),
            "only one shared expert, consecutive MoE layers and no MTP are supported",
        ));
    }
    let k = K2Config {
        leading_dense_layers: keys.optional("leading_dense_block_count")?.unwrap_or(0),
        dense_intermediate: keys.required("feed_forward_length")?,
        norm_groups: keys.required("attention.group_norm_groups")?,
        value_experts: keys.required("attention.value_expert_count")?,
        values_per_token: keys.required("attention.value_expert_used_count")?,
        route_scale_bits: scale.to_bits(),
    };
    if k.leading_dense_layers >= blocks
        || k.value_experts > 512
        || config.moe().is_none_or(|m| m.num_experts > 512)
        || k.values_per_token > k.value_experts
        || !keys
            .required("embedding_length")?
            .is_multiple_of(k.norm_groups)
    {
        return Err(invalid(
            &keys.key("attention.value_expert_count"),
            "invalid dense-layer, normalization-group or value-router geometry",
        ));
    }
    config.settings = Settings::new(k);
    check(config)
}
