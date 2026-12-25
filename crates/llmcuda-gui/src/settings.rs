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

/// What the launched server is to serve on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Backend {
    /// Every card that runs the model, as the server has it.
    #[default]
    Auto,
    /// `--backend cuda`.
    Cuda,
    /// `--backend hip`.
    Hip,
    /// Whatever a binary the user points at has.
    Custom,
}

impl Backend {
    pub const ALL: [Backend; 4] = [Backend::Auto, Backend::Cuda, Backend::Hip, Backend::Custom];

    pub fn label(self) -> &'static str {
        match self {
            Backend::Auto => "Auto",
            Backend::Cuda => "CUDA",
            Backend::Hip => "HIP",
            Backend::Custom => "Custom binary",
        }
    }

    /// What `--backend` is passed, if anything.
    pub fn flag(self) -> Option<&'static str> {
        match self {
            Backend::Cuda => Some("cuda"),
            Backend::Hip => Some("hip"),
            Backend::Auto | Backend::Custom => None,
        }
    }
}

/// One set of launch settings: everything the Launch page holds but the
/// secrets. A model usually wants its own (its file, its context, its cache
/// types, where its tables live), so several are kept by name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Profile {
    pub backend: Backend,
    pub custom_binary: String,
    pub working_dir: String,
    /// Text and choice fields by clap id. Absent means "the default".
    pub values: BTreeMap<String, String>,
    /// Flag fields by clap id.
    pub flags: BTreeMap<String, bool>,
    pub log_level: String,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            backend: Backend::Auto,
            custom_binary: String::new(),
            working_dir: String::new(),
            values: BTreeMap::new(),
            flags: BTreeMap::new(),
            log_level: "info".to_owned(),
        }
    }
}

/// The name of the profile a first run starts with, and of the one a
/// settings file from before profiles becomes.
pub const DEFAULT_PROFILE: &str = "Default";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// The profile in use, as the form has it. Written at the top level,
    /// where a file from before profiles has the same keys.
    #[serde(flatten)]
    pub launch: Profile,
    /// The name of the profile in use.
    pub profile: String,
    /// Every profile by name, the one in use as it was last saved.
    pub profiles: BTreeMap<String, Profile>,
    pub models_dir: String,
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
            launch: Profile::default(),
            profile: DEFAULT_PROFILE.to_owned(),
            profiles: BTreeMap::new(),
            models_dir: String::new(),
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
        let mut settings = match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).unwrap_or_else(|error| {
                warn!("{}: {error}; starting from defaults", path.display());
                Self::default()
            }),
            Err(_) => Self::default(),
        };
        settings.respell();
        settings.keep_profile();
        settings
    }

    /// Put what the server's options were called before into the words they
    /// are offered in now: the form drops a choice it does not know.
    fn respell(&mut self) {
        for profile in self.profiles.values_mut().chain([&mut self.launch]) {
            let Some(engram) = profile.values.get_mut("engram") else {
                continue;
            };
            if engram == "mapped-preload" {
                profile.flags.insert("engram_preload".to_owned(), true);
            }
            if engram.starts_with("mapped") {
                *engram = "mmap".to_owned();
            }
        }
    }

    /// Put the profile in use among the saved ones, as it is now.
    pub fn keep_profile(&mut self) {
        if self.profile.trim().is_empty() {
            self.profile = DEFAULT_PROFILE.to_owned();
        }
        self.profiles
            .insert(self.profile.clone(), self.launch.clone());
    }

    /// The saved profiles' names, in the order they are listed.
    pub fn profile_names(&self) -> Vec<String> {
        self.profiles.keys().cloned().collect()
    }

    /// A name a new profile may take, or why not.
    fn free_name(&self, name: &str) -> Result<String, String> {
        let name = name.trim();
        if name.is_empty() {
            Err("give the profile a name".to_owned())
        } else if self.profiles.contains_key(name) {
            Err(format!("there is already a profile named {name}"))
        } else {
            Ok(name.to_owned())
        }
    }

    /// Use the profile `name`, keeping the one in use as it is now.
    pub fn switch_profile(&mut self, name: &str) -> Result<(), String> {
        self.keep_profile();
        let profile = self
            .profiles
            .get(name)
            .ok_or_else(|| format!("there is no profile named {name}"))?;
        self.launch = profile.clone();
        self.profile = name.to_owned();
        Ok(())
    }

    /// Keep the settings in use as a new profile `name`, and use it: the
    /// one that was in use stays as it is now.
    pub fn add_profile(&mut self, name: &str) -> Result<(), String> {
        self.keep_profile();
        self.profile = self.free_name(name)?;
        self.keep_profile();
        Ok(())
    }

    /// Give the profile in use another name.
    pub fn rename_profile(&mut self, name: &str) -> Result<(), String> {
        self.keep_profile();
        let name = self.free_name(name)?;
        self.profiles.remove(&self.profile);
        self.profile = name;
        self.keep_profile();
        Ok(())
    }

    /// Forget the profile in use and use the first of the others. The last
    /// profile stays.
    pub fn remove_profile(&mut self) -> Result<(), String> {
        self.keep_profile();
        let Some(next) = self.profiles.keys().find(|name| **name != self.profile) else {
            return Err("the only profile cannot be deleted".to_owned());
        };
        let next = next.clone();
        self.profiles.remove(&self.profile);
        self.launch = self.profiles[&next].clone();
        self.profile = next;
        Ok(())
    }

    pub fn save(&self) {
        let Some(path) = path() else {
            return;
        };
        let mut kept = self.clone();
        kept.keep_profile();
        let result = path
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| {
                let text = serde_json::to_string_pretty(&kept).map_err(std::io::Error::other)?;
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
pub fn resolve_binary(settings: &Profile) -> Result<PathBuf, String> {
    if settings.backend != Backend::Custom {
        return sibling("llmcuda").ok_or_else(|| {
            format!(
                "llmcuda{} is not beside the GUI; build it with `cargo build --release -p \
                 llmcuda-server`",
                std::env::consts::EXE_SUFFIX
            )
        });
    }
    let path = PathBuf::from(settings.custom_binary.trim());
    if settings.custom_binary.trim().is_empty() {
        Err("choose the server binary to run".to_owned())
    } else if path.is_file() {
        Ok(path)
    } else {
        Err(format!("{} is not a file", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_model(model: &str) -> Settings {
        let mut settings = Settings::default();
        settings
            .launch
            .values
            .insert("model".to_owned(), model.to_owned());
        settings.keep_profile();
        settings
    }

    #[test]
    fn a_file_from_before_profiles_becomes_the_default_profile() {
        let old = r#"{"backend":"Hip","values":{"model":"a.gguf"},"flags":{"jinja":true},
            "log_level":"debug","dark_theme":false}"#;
        let mut settings: Settings = serde_json::from_str(old).unwrap();
        settings.keep_profile();
        assert_eq!(settings.profile, DEFAULT_PROFILE);
        assert_eq!(settings.launch.backend, Backend::Hip);
        assert_eq!(settings.launch.values["model"], "a.gguf");
        assert_eq!(settings.launch.log_level, "debug");
        assert!(!settings.dark_theme);
        assert_eq!(settings.profiles[DEFAULT_PROFILE], settings.launch);
        // And what is written is read back the same.
        let text = serde_json::to_string(&settings).unwrap();
        let again: Settings = serde_json::from_str(&text).unwrap();
        assert_eq!(again.launch, settings.launch);
        assert_eq!(again.profiles, settings.profiles);
    }

    #[test]
    fn an_older_spelling_is_kept_by_its_meaning() {
        let mut settings = with_model("a.gguf");
        for (name, engram) in [("a", "mapped"), ("b", "mapped-preload"), ("c", "device")] {
            settings.add_profile(name).unwrap();
            let values = &mut settings.launch.values;
            values.insert("engram".to_owned(), engram.to_owned());
            settings.keep_profile();
        }
        settings.respell();
        let of = |name: &str| {
            let profile = &settings.profiles[name];
            let preload = profile.flags.get("engram_preload").copied();
            (profile.values["engram"].clone(), preload)
        };
        assert_eq!(of("a"), ("mmap".to_owned(), None));
        assert_eq!(of("b"), ("mmap".to_owned(), Some(true)));
        assert_eq!(of("c"), ("device".to_owned(), None));
    }

    #[test]
    fn a_new_profile_starts_as_a_copy_and_each_keeps_its_own() {
        let mut settings = with_model("a.gguf");
        settings.add_profile(" 200K ").unwrap();
        assert_eq!(settings.profile, "200K");
        assert_eq!(settings.launch.values["model"], "a.gguf");
        settings
            .launch
            .values
            .insert("model".to_owned(), "b.gguf".to_owned());
        // Switching keeps what the form had, without a save between.
        settings.switch_profile(DEFAULT_PROFILE).unwrap();
        assert_eq!(settings.launch.values["model"], "a.gguf");
        settings.switch_profile("200K").unwrap();
        assert_eq!(settings.launch.values["model"], "b.gguf");
        assert_eq!(settings.profile_names(), ["200K", DEFAULT_PROFILE]);
        assert!(settings.switch_profile("missing").is_err());
        assert_eq!(settings.profile, "200K");
    }

    #[test]
    fn names_are_unique_and_not_blank() {
        let mut settings = with_model("a.gguf");
        assert!(settings.add_profile("  ").is_err());
        assert!(settings.add_profile(DEFAULT_PROFILE).is_err());
        assert!(settings.rename_profile(DEFAULT_PROFILE).is_err());
        settings.rename_profile("Qwen4").unwrap();
        assert_eq!(settings.profile_names(), ["Qwen4"]);
        assert_eq!(settings.launch.values["model"], "a.gguf");
    }

    #[test]
    fn the_last_profile_stays() {
        let mut settings = with_model("a.gguf");
        assert!(settings.remove_profile().is_err());
        settings.add_profile("Other").unwrap();
        settings.remove_profile().unwrap();
        assert_eq!(settings.profile, DEFAULT_PROFILE);
        assert_eq!(settings.profile_names(), [DEFAULT_PROFILE]);
        assert_eq!(settings.launch.values["model"], "a.gguf");
    }
}
