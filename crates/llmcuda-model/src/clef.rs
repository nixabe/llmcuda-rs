//! `clef` (Clef-Flash): a `qwen35` trunk under its own key prefix, with a
//! decision head in place of text generation. Follows llama.cpp's
//! `src/models/clef.cpp`.

use llmcuda_gguf::GgufFile;

use crate::ModelConfig;
use crate::features::{DeviceBackend, Features, PrefixReuse};
use crate::gguf::{ConfigLoadError, Keys, Trunk, check, invalid, trunk};
use crate::settings::{ModelSettings, Settings};

/// The architecture string.
pub const ARCHITECTURE: &str = "clef";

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

impl ModelSettings for DecisionConfig {}

/// What it can be served with. It scores a prompt and is done, and no
/// request resumes from a prefix: a restored one has no final hidden states
/// for the head to read.
pub(crate) fn features(backend: DeviceBackend) -> Option<Features> {
    Some(Features {
        decisions: true,
        reuse: PrefixReuse::None,
        ..Features::qwen35(backend)?
    })
}

pub(crate) fn load(file: &GgufFile) -> Result<ModelConfig, ConfigLoadError> {
    let keys = Keys::new(file, ARCHITECTURE);
    let mut config = trunk(&keys, Trunk::HybridDense)?;
    let eps_key = keys.key("attention.layer_norm_epsilon");
    let eps = file
        .get_f32(&eps_key)
        .ok_or_else(|| invalid(&eps_key, "required fp32 metadata is missing"))?;
    if !eps.is_finite() || eps <= 0.0 {
        return Err(invalid(&eps_key, "must be finite and positive"));
    }
    if file.get_str(&keys.key("decision.type")) != Some("clef") {
        return Err(invalid(
            &keys.key("decision.type"),
            "only the joint `clef` decision head is supported",
        ));
    }
    if config.has_mtp {
        return Err(invalid(
            &keys.key("nextn_predict_layers"),
            "a decision model has no MTP block",
        ));
    }
    config.settings = Settings::new(DecisionConfig {
        routing_layers: keys
            .optional("decision.routing_block_count")?
            .ok_or_else(|| {
                invalid(
                    &keys.key("decision.routing_block_count"),
                    "required metadata is missing",
                )
            })?,
        joint_layers: keys.optional("decision.block_count")?.ok_or_else(|| {
            invalid(
                &keys.key("decision.block_count"),
                "required metadata is missing",
            )
        })?,
        heads: keys.required("decision.head_count")?,
        layer_norm_eps_bits: eps.to_bits(),
    });
    check(config)
}
