//! The architectures this engine reads, by the name a GGUF gives them.

use core::fmt;

use llmcuda_gguf::GgufFile;

use crate::features::{DeviceBackend, Features};
use crate::{ConfigLoadError, ModelConfig};

/// One `general.architecture`.
pub struct Architecture {
    /// The exact string a file declares.
    pub name: &'static str,
    /// Its settings, from a file that declares it.
    pub(crate) load: fn(&GgufFile) -> Result<ModelConfig, ConfigLoadError>,
    /// What it can be served with on a backend; `None` where it does not
    /// run.
    pub(crate) features: fn(DeviceBackend) -> Option<Features>,
}

/// Every architecture this engine reads.
pub static ARCHITECTURES: [Architecture; 9] = [
    Architecture {
        name: "qwen35moe",
        load: crate::gguf::load_qwen35moe,
        features: Features::qwen35,
    },
    Architecture {
        name: "qwen35",
        load: crate::gguf::load_qwen35,
        features: Features::qwen35,
    },
    Architecture {
        name: crate::k2::ARCHITECTURE,
        load: crate::k2::load,
        features: crate::k2::features,
    },
    Architecture {
        name: crate::clef::ARCHITECTURE,
        load: crate::clef::load,
        features: crate::clef::features,
    },
    Architecture {
        name: crate::qwen4::ARCHITECTURE,
        load: crate::qwen4::load,
        features: crate::qwen4::features,
    },
    Architecture {
        name: crate::muse::ARCHITECTURE,
        load: crate::muse::load,
        features: crate::muse::features,
    },
    Architecture {
        name: crate::inkling::ARCHITECTURE,
        load: crate::inkling::load,
        features: crate::inkling::features,
    },
    Architecture {
        name: crate::hy4::ARCHITECTURE,
        load: crate::hy4::load,
        features: crate::hy4::features,
    },
    Architecture {
        name: crate::nemochonk::ARCHITECTURE,
        load: crate::nemochonk::load,
        features: crate::nemochonk::features,
    },
];

impl Architecture {
    /// The one a file calls `name`.
    pub fn named(name: &str) -> Option<&'static Self> {
        ARCHITECTURES.iter().find(|a| a.name == name)
    }
}

impl fmt::Debug for Architecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name)
    }
}

/// A GGUF whose `general.architecture` is none of [`ARCHITECTURES`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownArchitecture {
    /// What the file declared.
    pub declared: String,
}

impl fmt::Display for UnknownArchitecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let known: Vec<&str> = ARCHITECTURES.iter().map(|a| a.name).collect();
        write!(
            f,
            "architecture `{}` is not implemented; this engine serves {}",
            self.declared,
            known.join(", "),
        )
    }
}

impl core::error::Error for UnknownArchitecture {}
