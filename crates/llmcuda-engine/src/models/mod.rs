//! The models this engine serves, a folder each.
//!
//! A folder is named after the `general.architecture` its files declare,
//! and holds that model's [`ModelSpec`]. What a model takes on which backend
//! is [`llmcuda_model::Features`]; how its settings are read from a file is
//! `llmcuda-model`'s. Shared code asks these, and names no model.

#[cfg(feature = "cuda")]
pub mod clef;
#[cfg(feature = "cuda")]
pub mod hy_v4_flash;
pub mod images;
pub mod inkling2_loop;
#[cfg(feature = "cuda")]
pub mod k2_horizon;
pub mod muse_glimmer;
#[cfg(feature = "cuda")]
pub mod nemochonk;
#[cfg(feature = "cuda")]
mod qwen35;
pub mod qwen35moe;
pub mod qwen4exp;
mod spec;

use std::path::Path;

use llmcuda_model::{Architecture, DeviceBackend, ModelConfig};

use crate::serving::ModelRuntime;
use crate::serving::runtime::{RuntimeConfig, RuntimeError};
use crate::serving::worker::Devices;

pub use spec::{FileSampling, ModelSpec, ServingOptions, SnapshotLayout, VramPlan};

/// Load a model onto [`RuntimeConfig::devices`], on the thread that will own
/// it. A model split over several has a thread for each beside that one.
pub(crate) type Load =
    fn(&Path, ModelConfig, RuntimeConfig) -> Result<Box<dyn ModelRuntime>, RuntimeError>;

/// One registry entry: a model, and what serves it on each backend of this
/// build that does.
struct Model {
    spec: &'static dyn ModelSpec,
    loads: &'static [(DeviceBackend, Load)],
}

/// `$spec`, served by `$cuda` on CUDA and by `$hip` on HIP.
macro_rules! model {
    ($spec:expr, $(cuda: $cuda:path,)? $(hip: $hip:path,)?) => {
        Model {
            spec: &$spec,
            loads: &[
                $(
                    #[cfg(feature = "cuda")]
                    (DeviceBackend::Cuda, model!(@load $cuda)),
                )?
                $(
                    #[cfg(feature = "hip")]
                    (DeviceBackend::Hip, model!(@load $hip)),
                )?
            ],
        }
    };
    (@load $runtime:path) => {
        |path, config, runtime| {
            use $runtime as Runtime;
            Ok(Box::new(Runtime::load(path, config, runtime)?))
        }
    };
}

/// Every model this build serves. A new one is a folder and an entry here,
/// and its settings and features in `llmcuda-model`.
static MODELS: &[Model] = &[
    #[cfg(feature = "cuda")]
    model!(
        qwen35moe::spec::Qwen35Moe,
        cuda: crate::models::qwen35moe::runtime::Qwen35MoeRuntime,
    ),
    #[cfg(feature = "cuda")]
    model!(
        qwen35::spec::Qwen35,
        cuda: crate::models::qwen35moe::runtime::Qwen35MoeRuntime,
    ),
    #[cfg(feature = "cuda")]
    model!(
        k2_horizon::spec::K2Horizon,
        cuda: crate::models::qwen35moe::runtime::Qwen35MoeRuntime,
    ),
    #[cfg(feature = "cuda")]
    model!(
        clef::spec::Clef,
        cuda: crate::models::qwen35moe::runtime::Qwen35MoeRuntime,
    ),
    model!(
        qwen4exp::spec::Qwen4Exp,
        cuda: crate::models::qwen4exp::cuda::serve::Qwen4ExpRuntime,
        hip: crate::models::qwen4exp::hip::serve::Qwen4ExpRuntime,
    ),
    model!(
        muse_glimmer::spec::MuseGlimmer,
        cuda: crate::models::muse_glimmer::cuda::serve::MuseGlimmerRuntime,
        hip: crate::models::muse_glimmer::hip::serve::MuseGlimmerRuntime,
    ),
    #[cfg(feature = "cuda")]
    model!(
        nemochonk::spec::NemoChonk,
        cuda: crate::models::nemochonk::cuda::serve::NemoRuntime,
    ),
    model!(
        inkling2_loop::spec::Inkling2Loop,
        cuda: crate::models::inkling2_loop::cuda::serve::Inkling2LoopRuntime,
        hip: crate::models::inkling2_loop::hip::serve::Inkling2LoopRuntime,
    ),
    #[cfg(feature = "cuda")]
    model!(
        hy_v4_flash::HyFlash,
        cuda: crate::models::hy_v4_flash::HyFlashRuntime,
    ),
];

/// The model a file calls `architecture`, or why this build serves it on no
/// backend.
pub fn find(architecture: &str) -> Result<&'static dyn ModelSpec, String> {
    MODELS
        .iter()
        .find(|model| model.spec.architecture() == architecture)
        .map(|model| model.spec)
        .ok_or_else(|| {
            format!(
                "this build of the engine serves {}, and the model is `{architecture}`",
                names(|_| true)
            )
        })
}

/// What loads the model a file calls `architecture` onto `devices`.
pub(crate) fn loader(architecture: &str, devices: &Devices) -> Result<Load, String> {
    let backend = devices.backend;
    let split = devices.split();
    let features = Architecture::named(architecture).and_then(|a| a.features(backend));
    if features.is_some_and(|f| !f.split.take(split)) {
        return Err(format!(
            "{architecture} is not split by {split} on {backend}: that is for {}",
            Architecture::listing(backend, |f| f.split.take(split))
        ));
    }
    let on = |model: &Model| {
        let load = model.loads.iter().find(|(b, _)| *b == backend);
        load.map(|&(_, load)| load)
    };
    MODELS
        .iter()
        .find(|model| model.spec.architecture() == architecture)
        .and_then(on)
        .ok_or_else(|| {
            format!(
                "this build of the engine serves {} on {backend}, and the model is \
                 `{architecture}`",
                names(|model| on(model).is_some())
            )
        })
}

/// The architectures of the registry that `which` picks.
fn names(which: impl Fn(&Model) -> bool) -> String {
    let names: Vec<&str> = MODELS
        .iter()
        .filter(|model| which(model))
        .map(|model| model.spec.architecture())
        .collect();
    names.join(", ")
}

/// A projector's image input at its published geometry, without its file:
/// for tests of what serves images.
#[doc(hidden)]
pub fn published_projector(kind: &str) -> Option<Box<dyn images::ImageInput>> {
    match kind {
        "qwen3vl_merger" => Some(Box::new(qwen35moe::input::QwenImages {
            tower: llmcuda_model::VisionConfig::qwen3_6_35b_a3b(),
            video: true,
        })),
        "muse-glimmer-1.5" => Some(Box::new(muse_glimmer::input::MuseImages::new(
            llmcuda_model::MuseVisionConfig::muse_glimmer_1_5(),
            DeviceBackend::Cuda,
        ))),
        #[cfg(feature = "cuda")]
        "hy_v4_flash" => Some(Box::new(hy_v4_flash::input::HyImageInput(
            llmcuda_model::Hy4VisionConfig::hy4_1_flash(),
        ))),
        #[cfg(feature = "cuda")]
        "pixtral" => Some(Box::new(nemochonk::input::PixtralImages(
            llmcuda_model::PixtralConfig::nemochonk(),
        ))),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use llmcuda_model::{ARCHITECTURES, SplitMode};

    use super::*;
    use crate::serving::worker::DeviceId;

    /// The two lists, of what runs on a backend and of what this build has
    /// for it, are kept apart and must agree.
    #[test]
    fn every_model_with_features_on_a_backend_is_served_on_it() {
        for (backend, built) in [
            (DeviceBackend::Cuda, cfg!(feature = "cuda")),
            (DeviceBackend::Hip, cfg!(feature = "hip")),
        ] {
            let device = DeviceId {
                backend,
                ordinal: 0,
            };
            for architecture in &ARCHITECTURES {
                assert_eq!(
                    loader(architecture.name, &device.into()).is_ok(),
                    built && architecture.features(backend).is_some(),
                    "{} on {backend}",
                    architecture.name
                );
            }
        }
        assert!(find("llama").is_err_and(|why| why.contains("inkling2_loop")));
    }

    /// A runtime that knows one device is never given two.
    #[test]
    fn a_split_goes_only_to_a_model_that_takes_it() {
        for architecture in &ARCHITECTURES {
            for backend in DeviceBackend::ALL {
                let Some(features) = architecture.features(backend) else {
                    continue;
                };
                for split in [SplitMode::Layer, SplitMode::Tensor] {
                    let devices = Devices::sharing(backend, [0, 1], split);
                    if !features.split.take(split) {
                        let why = loader(architecture.name, &devices).expect_err("refused");
                        assert!(why.contains("is not split by"), "{why}");
                    }
                }
            }
        }
    }
}
