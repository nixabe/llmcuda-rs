//! The launch form, read from the server's own command line.
//!
//! Every field comes from `llmcuda_server::cli::Args::command()`: its long
//! name, help text, default, choices and environment variable. A flag added
//! to the server appears here on the next build without a line of GUI code;
//! where it is placed is the only thing this module decides, and a flag it
//! does not recognise lands in "Other" rather than being dropped.

use clap::CommandFactory;
use clap::builder::ArgAction;
use llmcuda_model::{Architecture, DeviceBackend, Features, PrefixReuse};
use llmcuda_server::cli::Args;
use std::path::PathBuf;

/// Where a field sits on the launch page. The first four are shown open;
/// the rest are behind "Advanced settings".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Section {
    Model,
    Speculative,
    Server,
    Generation,
    Memory,
    Drafting,
    Templates,
    Integrations,
    Other,
}

impl Section {
    /// Shown open, in this order.
    pub const ESSENTIAL: [Section; 4] = [
        Section::Model,
        Section::Speculative,
        Section::Server,
        Section::Generation,
    ];
    /// Behind "Advanced settings", in this order.
    pub const ADVANCED: [Section; 5] = [
        Section::Memory,
        Section::Drafting,
        Section::Templates,
        Section::Integrations,
        Section::Other,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Section::Model => "Model",
            Section::Speculative => "Speculative decoding",
            Section::Server => "Server",
            Section::Generation => "Generation defaults",
            Section::Memory => "Memory and scheduling",
            Section::Drafting => "Drafter tuning",
            Section::Templates => "Prompt templates",
            Section::Integrations => "Integrations",
            Section::Other => "Other",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Section::Model => {
                "The weights to serve, an optional vision projector, and the context they get: \
                 the total is shared by every slot, and the K/V cache types decide how many \
                 bytes each position costs."
            }
            Section::Speculative => {
                "A decoder that drafts tokens for the model to check. It changes how fast \
                 tokens come, never which tokens."
            }
            Section::Server => "Where the HTTP API listens, and who may call it.",
            Section::Generation => {
                "Applied to requests that do not set their own. Requests that set a value \
                 keep it."
            }
            Section::Memory => {
                "Host RAM for the prefix cache, and how prefill is cut into steps. The \
                 defaults are sized from the machine at startup."
            }
            Section::Drafting => "Finer settings of the chosen decoder.",
            Section::Templates => "How chat messages become a prompt.",
            Section::Integrations => "Endpoints beyond chat completions.",
            Section::Other => "Flags the GUI has not placed yet, as the server defines them.",
        }
    }

    pub fn advanced(self) -> bool {
        Section::ADVANCED.contains(&self)
    }

    /// The section a field belongs to, and its place there: listed fields
    /// in the order listed, the rest after them in declaration order.
    fn place(id: &str) -> (Section, usize) {
        const PLACED: &[(Section, &[&str])] = &[
            (
                Section::Model,
                &[
                    "model",
                    "mmproj",
                    "alias",
                    "total_context",
                    "slots_per_worker",
                    "split_mode",
                    "split_cards",
                    "cache_type_k",
                    "cache_type_v",
                    "cache_type_swa",
                    "host_embeddings",
                    "engram",
                    "engram_preload",
                    "engram_lock",
                    "engram_table",
                    "host_expert_layers",
                    "host_expert_cache",
                ],
            ),
            (
                Section::Speculative,
                &[
                    "spec_type",
                    "spec_dflash",
                    "ctx_size_draft",
                    "spec_draft_n_max",
                ],
            ),
            (
                Section::Server,
                &["host", "port", "api_key", "media_urls", "media_disk"],
            ),
            (
                Section::Generation,
                &[
                    "max_tokens",
                    "temperature",
                    "top_p",
                    "top_k",
                    "min_p",
                    "no_reasoning",
                ],
            ),
            (
                Section::Memory,
                &[
                    "cache_ram",
                    "cache_vram",
                    "token_budget",
                    "prefill_chunk",
                    "prefill_slice",
                    "max_step_ms",
                    "decode_share",
                    "watermark",
                    "image_max_tokens",
                    "image_cache_ram",
                    "mmproj_on_demand",
                    "decision_max_tokens",
                ],
            ),
            (
                Section::Templates,
                &["jinja", "no_jinja", "chat_template_file"],
            ),
            (Section::Integrations, &["mcp_servers_config"]),
        ];
        for (section, ids) in PLACED {
            if let Some(rank) = ids.iter().position(|placed| *placed == id) {
                return (*section, rank);
            }
        }
        if id.starts_with("spec_") {
            (Section::Drafting, usize::MAX)
        } else {
            (Section::Other, usize::MAX)
        }
    }
}

/// What a field is called on the page, above its flag.
fn label(id: &str, long: &str) -> String {
    let known = match id {
        "model" => "Model file",
        "mmproj" => "Vision projector",
        "alias" => "Served model name",
        "total_context" => "Context size",
        "slots_per_worker" => "Slots per worker",
        "split_mode" => "One model on several cards",
        "split_cards" => "Cards per copy",
        "cache_type_k" => "K cache type",
        "cache_type_v" => "V cache type",
        "cache_type_swa" => "Sliding-window cache type",
        "host_embeddings" => "Embeddings in host memory",
        "engram" => "N-gram table (Engram) placement",
        "engram_preload" => "Read the mapped table at startup",
        "engram_lock" => "Lock the mapped table in RAM",
        "engram_table" => "N-gram table file",
        "host_expert_layers" => "Expert layers in host memory",
        "host_expert_cache" => "Experts a host layer caches on the device",
        "spec_type" => "Decoder",
        "spec_dflash" => "Drafter file",
        "ctx_size_draft" => "Drafter context",
        "spec_draft_n_max" => "Draft tokens per step",
        "host" => "Listen address",
        "port" => "Port",
        "api_key" => "API key",
        "max_tokens" => "Max output tokens",
        "temperature" => "Temperature",
        "top_p" => "Top-p",
        "top_k" => "Top-k",
        "min_p" => "Min-p",
        "no_reasoning" => "Answer without reasoning",
        "cache_ram" => "Prefix cache RAM",
        "cache_vram" => "Prefix cache VRAM",
        "token_budget" => "Token budget per step",
        "prefill_chunk" => "Prefill chunk",
        "prefill_slice" => "Prefill slice",
        "max_step_ms" => "Longest step beside decodes (ms)",
        "decode_share" => "Time kept for decodes beside a prompt (%)",
        "watermark" => "Admission headroom",
        "image_max_tokens" => "Tokens per image",
        "image_cache_ram" => "Image cache RAM",
        "media_urls" => "Fetch images and videos by URL",
        "media_disk" => "Disk for uploaded and fetched media",
        "mmproj_on_demand" => "Vision tower on demand",
        "decision_max_tokens" => "Decision prompt length",
        "jinja" => "Model's chat template",
        "no_jinja" => "Built-in ChatML",
        "chat_template_file" => "Chat template from a file",
        "mcp_servers_config" => "MCP servers",
        _ => "",
    };
    if !known.is_empty() {
        return known.to_owned();
    }
    // `spec-ngram-n-max` reads "Ngram n max".
    let words = long.strip_prefix("spec-").unwrap_or(long).replace('-', " ");
    let mut chars = words.chars();
    chars
        .next()
        .map(|first| first.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}

#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    /// Present or absent.
    Flag,
    /// One of a fixed list.
    Choice(Vec<String>),
    /// Free text; `path` when the server parses it as a path.
    Value { path: bool },
}

#[derive(Debug, Clone)]
pub struct Field {
    /// clap's id, the `Args` field name.
    pub id: String,
    /// The long flag without its dashes.
    pub long: String,
    /// What the page calls it.
    pub label: String,
    pub help: String,
    pub default: Option<String>,
    pub env: Option<String>,
    /// Passed through the environment rather than argv, where it would be
    /// visible to every user in `ps` (the server's `hide_env_values`).
    pub secret: bool,
    pub kind: Kind,
    pub section: Section,
    /// Its place within the section.
    rank: usize,
}

impl Field {
    /// The `--spec-type` values this field applies to; `None` for a field
    /// that does not depend on the speculative decoder.
    pub fn spec_types(&self) -> Option<&'static [&'static str]> {
        const DRAFTING: &[&str] = &[
            "ngram",
            "ngram-simple",
            "ngram-mod",
            "ngram-map-k",
            "ngram-map-k4v",
            "draft-mtp",
            "spec-dflash",
        ];
        let id = self.id.as_str();
        Some(match id {
            "spec_type" => return None,
            "spec_dflash" => &["spec-dflash", "draft-mtp"],
            "spec_dflash_batched" | "ctx_size_draft" => &["spec-dflash"],
            "spec_draft_n_max" | "spec_draft_p_min" => &["draft-mtp", "spec-dflash"],
            "spec_draft_n_min" | "spec_draft_p_split" => DRAFTING,
            _ if id.starts_with("spec_ngram_simple_") => &["ngram-simple"],
            _ if id.starts_with("spec_ngram_mod_") => &["ngram-mod"],
            _ if id.starts_with("spec_ngram_map_k4v_") => &["ngram-map-k4v"],
            _ if id.starts_with("spec_ngram_map_k_") => &["ngram-map-k"],
            _ if id.starts_with("spec_ngram_") => &["ngram"],
            _ => return None,
        })
    }

    /// Whether the field is shown, and passed, for this `--spec-type`.
    pub fn applies(&self, spec_type: &str) -> bool {
        self.spec_types()
            .is_none_or(|types| types.contains(&spec_type))
    }

    /// Why the server would refuse this option, or pass it over, for
    /// `target`; `None` for one it takes, and for any option while the
    /// model's architecture is not known.
    ///
    /// By the lists the server's own preflight reads
    /// ([`llmcuda_model::Features`]): the form greys an option out and
    /// leaves it off the command line rather than start a server that exits
    /// on it.
    pub fn incompatible(&self, target: &Target) -> Option<&'static str> {
        let known = target.architecture()?;
        let id = self.id.as_str();
        let takes: fn(&Features) -> bool = match id {
            "mmproj" | "image_max_tokens" | "image_cache_ram" | "media_urls" | "media_disk" => {
                |f| f.images
            }
            "mmproj_on_demand" => |f| f.vision_on_demand,
            "host_embeddings" => |f| f.host_embeddings,
            "cache_type_swa" => |f| f.ring_q8,
            "ctx_size_draft" => |f| f.draft_context,
            "engram" | "engram_preload" | "engram_lock" => |f| f.ngram_table,
            "engram_table" => |f| f.ngram_table_file,
            "host_expert_layers" | "host_expert_cache" => |f| f.host_experts,
            "decision_max_tokens" => |f| f.decisions,
            "split_mode" | "split_cards" => |f| f.split.any(),
            "cache_ram" => |f| f.reuse != PrefixReuse::None,
            "cache_vram" => |f| f.vram_checkpoints,
            "no_jinja" => |f| !f.needs_template,
            "spec_dflash_batched" => |f| f.batched_drafts,
            "spec_dflash" => |f| f.drafters.trained || f.mtp_file,
            _ if id.starts_with("spec_ngram_") => |f| f.drafters.ngram,
            _ => |_| true,
        };
        if target.takes(known, takes) {
            return None;
        }
        // The other backend's, or not this model's at all.
        let elsewhere = [DeviceBackend::Cuda, DeviceBackend::Hip]
            .into_iter()
            .find(|&backend| known.features(backend).is_some_and(|f| takes(&f)));
        Some(match (elsewhere, id) {
            (Some(DeviceBackend::Hip), _) => "HIP only",
            (Some(DeviceBackend::Cuda), _) => "CUDA only",
            (None, "cache_ram") => "a decision model keeps no prefix cache",
            (None, "no_jinja") => "this model needs its chat template",
            (None, _) => "not an option of this model",
        })
    }

    /// Why one value of a choice cannot be chosen for `target`, the field
    /// itself being one the server takes.
    pub fn choice_incompatible(&self, choice: &str, target: &Target) -> Option<&'static str> {
        let known = target.architecture()?;
        let (takes, why): (fn(&Features) -> bool, _) = match (self.id.as_str(), choice) {
            ("spec_type", "draft-mtp") => {
                let has = target.mtp || target.takes(known, |f| f.mtp_file);
                return (!has).then_some("this model has no MTP head");
            }
            ("spec_type", "spec-dflash") => (
                |f| f.drafters.trained,
                "this model has no trained drafter in this build",
            ),
            ("spec_type", choice) if choice.contains("ngram") => (
                |f| f.drafters.ngram,
                "this model does not draft from its own n-grams",
            ),
            ("split_mode", "layer") => (
                |f| f.split.layer,
                "this model's layers cannot be on different cards",
            ),
            ("split_mode", "tensor") => (
                |f| f.split.tensor,
                "this model's layers cannot be spread over cards",
            ),
            ("cache_type_k" | "cache_type_v", "q8_0") => {
                (|f| f.cache.quantized(), "this model reads its cache as f16")
            }
            _ => return None,
        };
        (!target.takes(known, takes)).then_some(why)
    }
}

/// What a launch is aimed at, as far as the form knows: which options the
/// server takes depends on it ([`Field::incompatible`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Target {
    /// The model file's `general.architecture`; `None` until it is read.
    pub architecture: Option<String>,
    /// Whether the model carries a complete MTP head.
    pub mtp: bool,
    /// Whether it serves on HIP; `None` where that cannot be told, for a
    /// custom binary.
    pub hip: Option<bool>,
}

impl Target {
    /// The model's architecture, when it is one the engine reads.
    fn architecture(&self) -> Option<&'static Architecture> {
        Architecture::named(self.architecture.as_deref()?)
    }

    /// Whether `architecture` has what `has` asks on the backend aimed at,
    /// or on either while that cannot be told. A build that does not serve
    /// the model at all says so itself: nothing is greyed out for it.
    fn takes(&self, architecture: &Architecture, has: fn(&Features) -> bool) -> bool {
        let backends = match self.hip {
            Some(true) => &[DeviceBackend::Hip][..],
            Some(false) => &[DeviceBackend::Cuda],
            None => &[DeviceBackend::Cuda, DeviceBackend::Hip],
        };
        let mut lists = backends
            .iter()
            .filter_map(|&backend| architecture.features(backend))
            .peekable();
        lists.peek().is_none() || lists.any(|features| has(&features))
    }
}

/// Every field of the server's command line, in page order: by section,
/// then by place in it, then as declared.
pub fn fields() -> Vec<Field> {
    let command = Args::command();
    let order = |section: Section| {
        Section::ESSENTIAL
            .iter()
            .chain(Section::ADVANCED.iter())
            .position(|s| *s == section)
            .unwrap_or(usize::MAX)
    };
    let mut fields: Vec<Field> = command
        .get_arguments()
        .filter(|arg| !matches!(arg.get_action(), ArgAction::Help | ArgAction::Version))
        .filter(|arg| !arg.is_hide_set())
        // The page has its own control for it, beside the binary.
        .filter(|arg| arg.get_id() != "backend")
        .filter_map(|arg| {
            let long = arg.get_long()?.to_owned();
            let id = arg.get_id().as_str().to_owned();
            let help = arg
                .get_long_help()
                .or(arg.get_help())
                .map(|help| help.to_string())
                .unwrap_or_default();
            let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
            let default = arg
                .get_default_values()
                .first()
                .map(|value| value.to_string_lossy().into_owned());
            let kind = if !arg.get_action().takes_values() {
                Kind::Flag
            } else {
                let choices: Vec<String> = arg
                    .get_possible_values()
                    .iter()
                    .filter(|value| !value.is_hide_set())
                    .map(|value| value.get_name().to_owned())
                    .collect();
                if choices.is_empty() {
                    Kind::Value {
                        path: arg.get_value_parser().type_id()
                            == clap::value_parser!(PathBuf).type_id(),
                    }
                } else {
                    Kind::Choice(choices)
                }
            };
            let (section, rank) = Section::place(&id);
            Some(Field {
                section,
                rank,
                label: label(&id, &long),
                env: arg
                    .get_env()
                    .map(|name| name.to_string_lossy().into_owned()),
                secret: arg.is_hide_env_values_set(),
                id,
                long,
                help,
                default,
                kind,
            })
        })
        .collect();
    // Stable: fields a section does not list keep their declaration order.
    fields.sort_by_key(|field| (order(field.section), field.rank));
    fields
}

/// The `--log-level` values. The flag is stripped by `llmcuda_log` before
/// clap runs, so it is not in `Args`.
pub const LOG_LEVELS: [&str; 3] = ["info", "debug", "trace"];

/// Check a command line against the server's parser, as the server would
/// with no `LLMCUDA_*` variables set — which is how the GUI launches it.
pub fn validate(argv: &[String]) -> Result<(), String> {
    let command = Args::command().mut_args(|arg| arg.env(None::<&'static str>));
    command
        .try_get_matches_from(argv)
        .map(|_| ())
        .map_err(|error| {
            let rendered = error.render().to_string();
            rendered
                .lines()
                .map(str::trim)
                .find(|line| !line.is_empty())
                .unwrap_or("invalid arguments")
                .trim_start_matches("error: ")
                .to_owned()
        })
}

#[cfg(test)]
mod tests;
