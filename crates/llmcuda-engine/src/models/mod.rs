//! The models this engine serves, a folder each.
//!
//! A folder is named after the `general.architecture` its files declare,
//! and holds that model's [`ModelSpec`]. What a model takes on which backend
//! is [`llmcuda_model::Features`]; how its settings are read from a file is
//! `llmcuda-model`'s. Shared code asks these, and names no model.

#[cfg(feature = "qwen")]
pub mod clef;
pub mod images;
pub mod inkling2_loop;
#[cfg(feature = "qwen")]
pub mod k2_horizon;
#[cfg(any(feature = "qwen", feature = "muse-hip"))]
pub mod muse_glimmer;
#[cfg(feature = "qwen")]
mod qwen35;
// Its vision tower and image input are other models' too.
#[cfg(any(feature = "qwen", feature = "inkling-vision", feature = "qwen4-hip"))]
pub mod qwen35moe;
#[cfg(any(feature = "qwen", feature = "qwen4-hip"))]
pub mod qwen4exp;
mod spec;

use std::path::Path;

use llmcuda_model::{DeviceBackend, ModelConfig};

use crate::serving::ModelRuntime;
use crate::serving::runtime::{RuntimeConfig, RuntimeError};

pub use spec::{ModelSpec, ServingOptions, SnapshotLayout, VramPlan};

/// The backend this build serves on.
pub const BACKEND: DeviceBackend = if cfg!(feature = "qwen") {
    DeviceBackend::Cuda
} else {
    DeviceBackend::Hip
};

/// Load a model onto a device, on the thread that will own it.
pub(crate) type Load =
    fn(usize, &Path, ModelConfig, RuntimeConfig) -> Result<Box<dyn ModelRuntime>, RuntimeError>;

/// One registry entry: a model, and what serves it.
struct Model {
    spec: &'static dyn ModelSpec,
    load: Load,
}

/// `$spec` served by `$runtime`.
macro_rules! model {
    ($spec:expr, $runtime:path) => {
        Model {
            spec: &$spec,
            load: |device_ordinal, path, config, runtime| {
                use $runtime as Runtime;
                Ok(Box::new(Runtime::load(
                    device_ordinal,
                    path,
                    config,
                    runtime,
                )?))
            },
        }
    };
}

/// Every model this build serves. A new one is a folder and an entry here,
/// and its settings and features in `llmcuda-model`.
static MODELS: &[Model] = &[
    #[cfg(feature = "qwen")]
    model!(
        qwen35moe::spec::Qwen35Moe,
        crate::models::qwen35moe::runtime::Qwen35MoeRuntime
    ),
    #[cfg(feature = "qwen")]
    model!(
        qwen35::spec::Qwen35,
        crate::models::qwen35moe::runtime::Qwen35MoeRuntime
    ),
    #[cfg(feature = "qwen")]
    model!(
        k2_horizon::spec::K2Horizon,
        crate::models::qwen35moe::runtime::Qwen35MoeRuntime
    ),
    #[cfg(feature = "qwen")]
    model!(
        clef::spec::Clef,
        crate::models::qwen35moe::runtime::Qwen35MoeRuntime
    ),
    #[cfg(any(feature = "qwen", feature = "qwen4-hip"))]
    model!(
        qwen4exp::spec::Qwen4Exp,
        crate::models::qwen4exp::serve::Qwen4ExpRuntime
    ),
    #[cfg(any(feature = "qwen", feature = "muse-hip"))]
    model!(
        muse_glimmer::spec::MuseGlimmer,
        crate::models::muse_glimmer::serve::MuseGlimmerRuntime
    ),
    model!(
        inkling2_loop::spec::Inkling2Loop,
        crate::models::inkling2_loop::serve::Inkling2LoopRuntime
    ),
];

/// The model a file calls `architecture`, or why this build does not serve
/// it.
pub fn find(architecture: &str) -> Result<&'static dyn ModelSpec, String> {
    entry(architecture).map(|model| model.spec)
}

/// What loads the model a file calls `architecture`.
pub(crate) fn loader(architecture: &str) -> Result<Load, String> {
    entry(architecture).map(|model| model.load)
}

/// A projector's image input at its published geometry, without its file:
/// for tests of what serves images.
#[doc(hidden)]
pub fn published_projector(kind: &str) -> Option<Box<dyn images::ImageInput>> {
    match kind {
        #[cfg(any(feature = "qwen", feature = "qwen4-hip"))]
        "qwen3vl_merger" => Some(Box::new(qwen35moe::input::QwenImages(
            llmcuda_model::VisionConfig::qwen3_6_35b_a3b(),
        ))),
        #[cfg(any(feature = "qwen", feature = "muse-hip"))]
        "muse-glimmer-1.5" => Some(Box::new(muse_glimmer::input::MuseImages(
            llmcuda_model::MuseVisionConfig::muse_glimmer_1_5(),
        ))),
        _ => None,
    }
}

fn entry(architecture: &str) -> Result<&'static Model, String> {
    MODELS
        .iter()
        .find(|model| model.spec.architecture() == architecture)
        .ok_or_else(|| {
            let names: Vec<&str> = MODELS
                .iter()
                .map(|model| model.spec.architecture())
                .collect();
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
