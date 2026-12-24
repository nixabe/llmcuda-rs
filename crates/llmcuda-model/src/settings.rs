//! What one model adds to the geometry every model has.
//!
//! [`ModelConfig`] holds what the shared code reads: widths, layer counts,
//! head geometry. Whatever only one model has — a sliding window, a value
//! router, a decision head — is that model's own type, held behind
//! [`ModelSettings`] and read back by type with [`ModelConfig::get`]. The
//! shared code asks the trait how that changes the sizes it computes, and
//! never which model it is.

use core::any::Any;
use core::fmt::{self, Debug};

use crate::config::{FfnConfig, ModelConfig};

/// A model's own settings, and how they change what the shared sizes are.
///
/// Every default is the Qwen3.5 hybrid's: one attention layer a period with
/// a cache that grows, recurrent layers of fixed size between them, and one
/// feed-forward geometry throughout.
pub trait ModelSettings: Any + Debug + Send + Sync + AsSettings {
    /// Feed-forward geometry at trunk layer `layer`.
    fn ffn_for_layer(&self, config: &ModelConfig, _layer: u32) -> FfnConfig {
        config.ffn
    }

    /// Attention caches a sequence holds, of the kind the shared code counts
    /// as attention layers.
    fn attention_layers(&self, config: &ModelConfig) -> u32 {
        config.num_layers / config.pattern_period
    }

    /// Those that grow with the sequence.
    fn growing_layers(&self, config: &ModelConfig) -> u32 {
        self.attention_layers(config)
    }

    /// Bytes one more position takes in every cache that grows, for a model
    /// whose caches are not a key and a value half of
    /// [`AttentionConfig::kv_row`](crate::AttentionConfig::kv_row) elements
    /// a layer; `None` for one whose are.
    fn cache_bytes_per_token(&self, _config: &ModelConfig) -> Option<u64> {
        None
    }

    /// Recurrent layers.
    fn recurrent_layers(&self, config: &ModelConfig) -> u32 {
        config.num_layers - self.attention_layers(config)
    }

    /// Bytes a sequence holds whatever its length.
    fn fixed_bytes(&self, config: &ModelConfig) -> u64 {
        config.gdn.state_bytes_per_layer() * u64::from(self.recurrent_layers(config))
    }

    /// Projection parameters of attention layer `layer`.
    fn attention_params(&self, config: &ModelConfig, _layer: u32) -> u64 {
        let a = &config.attention;
        let h = u64::from(config.hidden_size);
        let q_dim = u64::from(a.q_heads) * u64::from(a.head_dim);
        // q, k, v, output projections, plus the output gate.
        h * (q_dim + 2 * a.kv_row()) + q_dim * h + h * q_dim
    }

    /// Projection parameters that are resident and that one token does not
    /// read.
    fn idle_params(&self, _config: &ModelConfig) -> u64 {
        0
    }
}

/// What a `dyn ModelSettings` needs of its type to be copied and compared.
/// Implemented for every type that can be.
pub trait AsSettings {
    fn boxed(&self) -> Box<dyn ModelSettings>;
    fn equals(&self, other: &dyn ModelSettings) -> bool;
}

impl<T: ModelSettings + Clone + PartialEq> AsSettings for T {
    fn boxed(&self) -> Box<dyn ModelSettings> {
        Box::new(self.clone())
    }

    fn equals(&self, other: &dyn ModelSettings) -> bool {
        (other as &dyn Any).downcast_ref::<T>() == Some(self)
    }
}

/// A model that adds nothing.
#[derive(Debug, Clone, PartialEq)]
struct Plain;

impl ModelSettings for Plain {}

/// One model's [`ModelSettings`], or none.
pub struct Settings(Option<Box<dyn ModelSettings>>);

impl Settings {
    /// For a model that adds nothing to the shared geometry.
    pub const NONE: Self = Self(None);

    pub fn new(settings: impl ModelSettings) -> Self {
        Self(Some(Box::new(settings)))
    }

    pub(crate) fn model(&self) -> &dyn ModelSettings {
        self.0.as_deref().unwrap_or(&Plain)
    }

    pub(crate) fn get<T: ModelSettings>(&self) -> Option<&T> {
        (self.0.as_deref()? as &dyn Any).downcast_ref()
    }

    pub(crate) fn get_mut<T: ModelSettings>(&mut self) -> Option<&mut T> {
        (self.0.as_deref_mut()? as &mut dyn Any).downcast_mut()
    }
}

impl Clone for Settings {
    fn clone(&self) -> Self {
        Self(self.0.as_deref().map(AsSettings::boxed))
    }
}

impl PartialEq for Settings {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (None, None) => true,
            (Some(a), Some(b)) => a.equals(b.as_ref()),
            _ => false,
        }
    }
}

impl Eq for Settings {}

impl Debug for Settings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DecisionConfig, K2Config};

    #[test]
    fn settings_are_read_by_type_copied_and_compared() {
        let k2 = ModelConfig::k2_horizon_36b_a4b();
        assert_eq!(k2.get::<K2Config>().unwrap().norm_groups, 2);
        assert!(k2.get::<DecisionConfig>().is_none());
        let mut copy = k2.clone();
        assert_eq!(copy, k2);
        copy.get_mut::<K2Config>().unwrap().norm_groups = 4;
        assert_ne!(copy, k2);
        copy.settings = Settings::NONE;
        assert_ne!(copy, k2);
        assert!(!copy.has::<K2Config>());
    }
}
