//! The launch form, read from the server's own command line.
//!
//! Every field comes from `llmcuda_server::cli::Args::command()`: its long
//! name, help text, default, choices and environment variable. A flag added
//! to the server appears here on the next build without a line of GUI code;
//! where it is placed is the only thing this module decides, and a flag it
//! does not recognise lands in "Other" rather than being dropped.

use clap::CommandFactory;
use clap::builder::ArgAction;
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
                    "cache_type_k",
                    "cache_type_v",
                    "cache_type_swa",
                    "host_embeddings",
                    "engram",
                    "engram_table",
                    "host_expert_layers",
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
            (Section::Server, &["host", "port", "api_key"]),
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
                    "token_budget",
                    "prefill_chunk",
                    "prefill_slice",
                    "watermark",
                    "image_max_tokens",
                    "mmproj_on_demand",
                    "decision_max_tokens",
                ],
            ),
            (Section::Templates, &["jinja", "no_jinja"]),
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
        "cache_type_k" => "K cache type",
        "cache_type_v" => "V cache type",
        "cache_type_swa" => "Sliding-window cache type",
        "host_embeddings" => "Embeddings in host memory",
        "engram" => "N-gram table (Engram) placement",
        "engram_table" => "N-gram table file",
        "host_expert_layers" => "Expert layers in host memory",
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
        "token_budget" => "Token budget per step",
        "prefill_chunk" => "Prefill chunk",
        "prefill_slice" => "Prefill slice",
        "watermark" => "Admission headroom",
        "image_max_tokens" => "Tokens per image",
        "mmproj_on_demand" => "Vision tower on demand",
        "decision_max_tokens" => "Decision prompt length",
        "jinja" => "Model's chat template",
        "no_jinja" => "Built-in ChatML",
        "mcp_servers_config" => "MCP servers",
        _ => "",
    };
    if !known.is_empty() {
        return known.to_owned();
    }
    // `spec-ngram-min` reads "Ngram min".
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
            "spec_dflash" | "ctx_size_draft" => &["spec-dflash"],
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
mod tests {
    use super::*;

    #[test]
    fn every_server_flag_has_a_field() {
        let fields = fields();
        let ids: Vec<&str> = fields.iter().map(|f| f.id.as_str()).collect();
        for id in [
            "model",
            "mmproj",
            "spec_type",
            "spec_dflash",
            "port",
            "cache_ram",
        ] {
            assert!(ids.contains(&id), "{id} missing from {ids:?}");
        }
        assert!(!ids.contains(&"help") && !ids.contains(&"version"));
    }

    #[test]
    fn kinds_follow_the_parser() {
        let fields = fields();
        let get = |id: &str| fields.iter().find(|f| f.id == id).unwrap();
        assert_eq!(get("model").kind, Kind::Value { path: true });
        assert_eq!(get("port").kind, Kind::Value { path: false });
        assert_eq!(get("no_reasoning").kind, Kind::Flag);
        match &get("spec_type").kind {
            Kind::Choice(values) => {
                assert!(values.contains(&"spec-dflash".to_owned()));
                assert!(values.contains(&"none".to_owned()));
            }
            other => panic!("spec_type is {other:?}"),
        }
        match &get("cache_type_k").kind {
            Kind::Choice(values) => assert!(values.contains(&"q8_0".to_owned())),
            other => panic!("cache_type_k is {other:?}"),
        }
        assert!(get("api_key").secret);
    }

    #[test]
    fn speculative_fields_follow_the_spec_type() {
        let fields = fields();
        let get = |id: &str| fields.iter().find(|f| f.id == id).unwrap();
        assert!(get("spec_dflash").applies("spec-dflash"));
        assert!(!get("spec_dflash").applies("ngram"));
        assert!(get("spec_ngram_map_k4v_size_n").applies("ngram-map-k4v"));
        assert!(!get("spec_ngram_map_k4v_size_n").applies("ngram-map-k"));
        assert!(get("spec_ngram_min").applies("ngram"));
        assert!(!get("spec_ngram_min").applies("ngram-simple"));
        assert!(get("port").applies("none"));
        // Every speculative field but the type itself is tied to a type.
        for field in fields
            .iter()
            .filter(|f| matches!(f.section, Section::Speculative | Section::Drafting))
        {
            assert!(
                field.id == "spec_type" || field.spec_types().is_some(),
                "{} is not tied to a spec type",
                field.id
            );
        }
    }

    #[test]
    fn general_settings_sit_with_the_model_and_tuning_is_advanced() {
        let fields = fields();
        let get = |id: &str| fields.iter().find(|f| f.id == id).unwrap();
        for id in [
            "model",
            "mmproj",
            "total_context",
            "slots_per_worker",
            "cache_type_k",
        ] {
            assert_eq!(get(id).section, Section::Model, "{id}");
        }
        for id in ["cache_ram", "prefill_chunk", "token_budget", "watermark"] {
            assert!(get(id).section.advanced(), "{id}");
        }
        assert!(get("spec_ngram_min").section.advanced());
        assert!(!get("spec_dflash").section.advanced());
        assert_eq!(get("total_context").label, "Context size");
        assert_eq!(get("spec_ngram_min").label, "Ngram min");
        // The model section opens with the model, in the listed order.
        let model: Vec<&str> = fields
            .iter()
            .filter(|f| f.section == Section::Model)
            .map(|f| f.id.as_str())
            .collect();
        assert_eq!(&model[..4], ["model", "mmproj", "alias", "total_context"]);
        // Nothing is left in "Other" today; a new flag would land there.
        assert!(
            fields.iter().all(|f| f.section != Section::Other),
            "{:?}",
            fields
                .iter()
                .filter(|f| f.section == Section::Other)
                .map(|f| &f.id)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn validation_uses_the_servers_parser() {
        assert!(validate(&["--port".into(), "8080".into()]).is_ok());
        let error = validate(&["--port".into(), "eighty".into()]).unwrap_err();
        assert!(error.contains("eighty"), "{error}");
        assert!(validate(&["--spec-type".into(), "bogus".into()]).is_err());
        assert!(validate(&["--cache-ram".into(), "8GiB".into()]).is_ok());
        assert!(validate(&["--cache-ram".into(), "8GG".into()]).is_err());
    }
}
