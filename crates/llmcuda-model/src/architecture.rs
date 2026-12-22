//! The architectures this engine reads, by the name a GGUF gives them.

use core::fmt;

use llmcuda_gguf::GgufFile;

use crate::{ConfigLoadError, ModelConfig};

/// One `general.architecture`.
pub struct Architecture {
    /// The exact string a file declares.
    pub name: &'static str,
    /// Its settings, from a file that declares it.
    pub(crate) load: fn(&GgufFile) -> Result<ModelConfig, ConfigLoadError>,
}

/// Every architecture this engine reads.
pub static ARCHITECTURES: [Architecture; 7] = [
    Architecture {
        name: "qwen35moe",
        load: crate::gguf::load_qwen35moe,
    },
    Architecture {
        name: "qwen35",
        load: crate::gguf::load_qwen35,
    },
    Architecture {
        name: crate::k2::ARCHITECTURE,
        load: crate::k2::load,
    },
    Architecture {
        name: crate::clef::ARCHITECTURE,
        load: crate::clef::load,
    },
    Architecture {
        name: crate::qwen4::ARCHITECTURE,
        load: crate::qwen4::load,
    },
    Architecture {
        name: crate::muse::ARCHITECTURE,
        load: crate::muse::load,
    },
    Architecture {
        name: crate::inkling::ARCHITECTURE,
        load: crate::inkling::load,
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
