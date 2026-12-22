//! The models this engine serves, a folder each.
//!
//! A folder is named after the `general.architecture` its files declare,
//! and holds that model's [`ModelSpec`]. What a model takes on which backend
//! is [`llmcuda_model::Features`]; how its settings are read from a file is
//! `llmcuda-model`'s. Shared code asks these, and names no model.

#[cfg(feature = "qwen")]
mod clef;
mod inkling2_loop;
#[cfg(feature = "qwen")]
mod k2_horizon;
#[cfg(any(feature = "qwen", feature = "muse-hip"))]
mod muse_glimmer;
#[cfg(feature = "qwen")]
mod qwen35;
#[cfg(feature = "qwen")]
mod qwen35moe;
#[cfg(any(feature = "qwen", feature = "qwen4-hip"))]
mod qwen4exp;
mod spec;

use llmcuda_model::DeviceBackend;

pub use spec::{ModelSpec, ServingOptions, SnapshotLayout, VramPlan};

/// The backend this build serves on.
pub const BACKEND: DeviceBackend = if cfg!(feature = "qwen") {
    DeviceBackend::Cuda
} else {
    DeviceBackend::Hip
};

/// Every model this build serves.
static MODELS: &[&dyn ModelSpec] = &[
    #[cfg(feature = "qwen")]
    &qwen35moe::Qwen35Moe,
    #[cfg(feature = "qwen")]
    &qwen35::Qwen35,
    #[cfg(feature = "qwen")]
    &k2_horizon::K2Horizon,
    #[cfg(feature = "qwen")]
    &clef::Clef,
    #[cfg(any(feature = "qwen", feature = "qwen4-hip"))]
    &qwen4exp::Qwen4Exp,
    #[cfg(any(feature = "qwen", feature = "muse-hip"))]
    &muse_glimmer::MuseGlimmer,
    &inkling2_loop::Inkling2Loop,
];

/// The model a file calls `architecture`, or why this build does not serve
/// it.
pub fn find(architecture: &str) -> Result<&'static dyn ModelSpec, String> {
    MODELS
        .iter()
        .copied()
        .find(|model| model.architecture() == architecture)
        .ok_or_else(|| {
            let names: Vec<&str> = MODELS.iter().map(|model| model.architecture()).collect();
            format!(
                "this build of the engine serves {}, and the model is `{architecture}`",
                names.join(", ")
            )
        })
}

#[cfg(test)]
mod tests {
    use llmcuda_model::ARCHITECTURES;

    use super::*;

    /// The two lists, of what runs on a backend and of what this build has
    /// for it, are kept apart and must agree.
    #[test]
    fn every_model_with_features_here_is_served_here() {
        for architecture in &ARCHITECTURES {
            let served = find(architecture.name).is_ok();
            let backend_has_it = architecture.features(BACKEND).is_some();
            // A build may leave a model out by its cargo features.
            assert!(!served || backend_has_it, "{}", architecture.name);
            if cfg!(feature = "qwen") {
                assert_eq!(served, backend_has_it, "{}", architecture.name);
            }
        }
        assert!(find("llama").is_err_and(|why| why.contains("inkling2_loop")));
    }
}
