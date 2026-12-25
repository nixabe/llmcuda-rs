//! Finding GGUF files and saying what each one is, from its own metadata:
//! a model the server can load, a vision projector for `--mmproj`, or a
//! drafter for `--spec-draft-model`. The file's name is never consulted.

use llmcuda_gguf::GgufFile;
use llmcuda_model::{Architecture, DeviceBackend, FfnConfig, ModelConfig};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// A language model; `supported` when the engine has a configuration for it.
    Model { supported: bool },
    /// A multimodal projector (`clip`), for `--mmproj`.
    Projector,
    /// A DFlash or DSpark drafter, or an MTP block, for `--spec-draft-model`.
    Drafter,
    /// Not a GGUF this reader could open.
    Unreadable,
}

#[derive(Debug, Clone)]
pub struct ModelFile {
    pub path: PathBuf,
    pub size: u64,
    pub name: Option<String>,
    pub architecture: Option<String>,
    pub role: Role,
    /// One line on the shape, or on why it cannot be served.
    pub details: String,
    /// Has a complete multi-token-prediction head, or is one
    /// (`--spec-type draft-mtp`).
    pub mtp: bool,
}

/// Directories deep enough for `models/<repo>/<file>.gguf` layouts.
const MAX_DEPTH: usize = 4;

/// Every `.gguf` under `dir`, described, largest first.
pub fn scan(dir: &Path) -> Vec<ModelFile> {
    let mut paths = Vec::new();
    collect(dir, 0, &mut paths);
    let mut files: Vec<ModelFile> = paths.into_iter().map(|path| describe(&path)).collect();
    files.sort_by(|a, b| b.size.cmp(&a.size).then_with(|| a.path.cmp(&b.path)));
    files
}

fn collect(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let hidden = entry.file_name().to_string_lossy().starts_with('.');
        if path.is_dir() {
            if depth < MAX_DEPTH && !hidden {
                collect(&path, depth + 1, out);
            }
        } else if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            out.push(path);
        }
    }
}

pub fn describe(path: &Path) -> ModelFile {
    let size = std::fs::metadata(path).map_or(0, |m| m.len());
    let mut out = ModelFile {
        path: path.to_path_buf(),
        size,
        name: None,
        architecture: None,
        role: Role::Unreadable,
        details: String::new(),
        mtp: false,
    };
    let file = match GgufFile::open(path) {
        Ok(file) => file,
        Err(error) => {
            out.details = error.to_string();
            return out;
        }
    };
    out.name = file.get_str("general.name").map(str::to_owned);
    let architecture = file
        .get_str("general.architecture")
        .unwrap_or("")
        .to_owned();
    out.architecture = Some(architecture.clone());
    if architecture == llmcuda_model::vision::MMPROJ_ARCHITECTURE {
        out.role = Role::Projector;
        out.details = "vision projector — use with --mmproj".to_owned();
        return out;
    }
    if architecture == llmcuda_model::dflash::DFLASH_ARCHITECTURE {
        out.role = Role::Drafter;
        let kind = if file.tensor("markov_w1.weight").is_some() {
            "DSpark"
        } else {
            "DFlash"
        };
        out.details = format!("{kind} drafter — use with --spec-type spec-dflash");
        return out;
    }
    if is_mtp_file(&file, &architecture) {
        out.role = Role::Drafter;
        out.mtp = true;
        out.details = "MTP block — use with --spec-type draft-mtp".to_owned();
        return out;
    }
    match ModelConfig::from_gguf(&file) {
        Ok(config) => {
            out.mtp = config.mtp_available(&file);
            let ffn = match config.ffn {
                FfnConfig::Moe(moe) => format!("{} experts", moe.num_experts),
                FfnConfig::Dense(dense) => format!("dense FFN {}", dense.intermediate),
            };
            out.details = format!(
                "{} layers, {ffn}, vocab {}{}",
                config.num_layers,
                config.vocab_size,
                if out.mtp { ", MTP head" } else { "" }
            );
            out.role = Role::Model { supported: true };
        }
        Err(error) => {
            out.role = Role::Model { supported: false };
            out.details = format!("not served by this engine: {error}");
        }
    }
    out
}

/// Whether `file` holds a model's MTP block and no more of it, for a model
/// that drafts with such a file.
fn is_mtp_file(file: &GgufFile, architecture: &str) -> bool {
    let drafts_with_one = Architecture::named(architecture)
        .and_then(|known| known.features(DeviceBackend::Cuda))
        .is_some_and(|features| features.mtp_file);
    drafts_with_one && !file.tensors().iter().any(|t| t.name.starts_with("blk.0."))
}

pub fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_read_in_binary_units() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(3 << 30), "3.0 GiB");
        assert_eq!(human_bytes(1536 << 20), "1.5 GiB");
    }

    #[test]
    fn a_file_that_is_not_gguf_is_unreadable_not_a_panic() {
        let dir = std::env::temp_dir().join(format!("llmcuda-gui-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("broken.gguf");
        std::fs::write(&path, b"not a gguf file at all").unwrap();
        let files = scan(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].role, Role::Unreadable);
    }
}
