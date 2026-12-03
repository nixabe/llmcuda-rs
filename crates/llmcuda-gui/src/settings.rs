//! What the GUI remembers between runs, and which server binary it launches.
//!
//! Kept as JSON in the platform's configuration directory. Secret fields
//! (the API key) are never written: a launcher that left the key in a
//! readable file would undo the reason the server takes it from the
//! environment.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tracing::warn;

/// Which build of the server to launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Backend {
    /// The CUDA build when an NVIDIA driver answers, else the HIP build.
    #[default]
    Auto,
    /// `llmcuda`, the CUDA engine.
    Cuda,
    /// `llmcuda-hip`, the HIP engine (inkling2_loop only).
    Hip,
    /// A binary the user points at.
    Custom,
}

impl Backend {
    pub const ALL: [Backend; 4] = [Backend::Auto, Backend::Cuda, Backend::Hip, Backend::Custom];

    pub fn label(self) -> &'static str {
        match self {
            Backend::Auto => "Auto",
            Backend::Cuda => "CUDA (llmcuda)",
            Backend::Hip => "HIP (llmcuda-hip)",
            Backend::Custom => "Custom binary",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub backend: Backend,
    pub custom_binary: String,
    pub working_dir: String,
    pub models_dir: String,
    /// Text and choice fields by clap id. Absent means "the default".
    pub values: BTreeMap<String, String>,
    /// Flag fields by clap id.
    pub flags: BTreeMap<String, bool>,
    pub log_level: String,
    /// Closing the window hides it to the tray instead of quitting.
    pub close_to_tray: bool,
    /// Keep the console scrolled to its newest line.
    pub follow_console: bool,
    /// The black palette rather than the white one.
    pub dark_theme: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            backend: Backend::Auto,
            custom_binary: String::new(),
            working_dir: String::new(),
            models_dir: String::new(),
            values: BTreeMap::new(),
            flags: BTreeMap::new(),
            log_level: "info".to_owned(),
            close_to_tray: true,
            follow_console: true,
            dark_theme: true,
        }
    }
}

/// `<config>/llmcuda/gui.json`.
pub fn path() -> Option<PathBuf> {
    let base = if cfg!(target_os = "windows") {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join("Library/Application Support"))
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .filter(|dir| !dir.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
    }?;
    Some(base.join("llmcuda").join("gui.json"))
}

impl Settings {
    pub fn load() -> Self {
        let Some(path) = path() else {
            return Self::default();
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).unwrap_or_else(|error| {
                warn!("{}: {error}; starting from defaults", path.display());
                Self::default()
            }),
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) {
        let Some(path) = path() else {
            return;
        };
        let result = path
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| {
                let text = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
                std::fs::write(&path, text)
            });
        if let Err(error) = result {
            warn!("could not save settings to {}: {error}", path.display());
        }
    }
}

/// The directory the GUI's own executable is in, where `cargo build` puts
/// the server binaries beside it.
fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
}

/// `name` with the platform's executable suffix, beside the GUI.
pub fn sibling(name: &str) -> Option<PathBuf> {
    let path = exe_dir()?.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

/// The binary a launch with these settings runs.
pub fn resolve_binary(settings: &Settings, nvidia_present: bool) -> Result<PathBuf, String> {
    let cuda = sibling("llmcuda");
    let hip = sibling("llmcuda-hip");
    let missing = |name: &str, package: &str| {
        format!(
            "{name}{} is not beside the GUI; build it with `cargo build --release -p {package}`",
            std::env::consts::EXE_SUFFIX
        )
    };
    match settings.backend {
        Backend::Cuda => cuda.ok_or_else(|| missing("llmcuda", "llmcuda-server")),
        Backend::Hip => hip.ok_or_else(|| missing("llmcuda-hip", "llmcuda-server-hip")),
        Backend::Custom => {
            let path = PathBuf::from(settings.custom_binary.trim());
            if settings.custom_binary.trim().is_empty() {
                Err("choose the server binary to run".to_owned())
            } else if path.is_file() {
                Ok(path)
            } else {
                Err(format!("{} is not a file", path.display()))
            }
        }
        Backend::Auto => match (cuda, hip) {
            (Some(cuda), _) if nvidia_present => Ok(cuda),
            (_, Some(hip)) => Ok(hip),
            (Some(cuda), None) => Ok(cuda),
            (None, None) => Err(format!(
                "neither llmcuda{0} nor llmcuda-hip{0} is beside the GUI; build one with \
                 `cargo build --release -p llmcuda-server` (CUDA) or `-p llmcuda-server-hip` (HIP)",
                std::env::consts::EXE_SUFFIX
            )),
        },
    }
}
