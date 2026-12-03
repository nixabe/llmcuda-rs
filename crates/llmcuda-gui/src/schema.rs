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

/// Where a field sits on the launch page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Section {
    Model,
    Vision,
    Speculative,
    Server,
    Memory,
    Generation,
    Other,
}

impl Section {
    pub const ALL: [Section; 7] = [
        Section::Model,
        Section::Vision,
        Section::Speculative,
        Section::Server,
        Section::Memory,
        Section::Generation,
        Section::Other,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Section::Model => "Model",
            Section::Vision => "Vision",
            Section::Speculative => "Speculative decoding",
            Section::Server => "Server",
            Section::Memory => "Context, cache and scheduling",
            Section::Generation => "Generation defaults",
            Section::Other => "Other",
        }
    }

    fn of(id: &str) -> Section {
        match id {
            "model" | "alias" | "host_embeddings" | "decision_max_tokens" => Section::Model,
            "mmproj" | "image_max_tokens" => Section::Vision,
            "host" | "port" | "api_key" | "mcp_servers_config" => Section::Server,
            "token_budget" | "slots_per_worker" | "total_context" | "prefill_chunk"
            | "prefill_slice" | "cache_ram" | "cache_type_k" | "cache_type_v" | "watermark" => {
                Section::Memory
            }
            "max_tokens" | "no_reasoning" | "jinja" | "no_jinja" | "temperature" | "top_p"
            | "min_p" | "top_k" => Section::Generation,
            _ if id.starts_with("spec_") || id == "ctx_size_draft" => Section::Speculative,
            _ => Section::Other,
        }
    }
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
    pub help: String,
    pub default: Option<String>,
    pub env: Option<String>,
    /// Passed through the environment rather than argv, where it would be
    /// visible to every user in `ps` (the server's `hide_env_values`).
    pub secret: bool,
    pub kind: Kind,
    pub section: Section,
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

/// Every field of the server's command line, in declaration order.
pub fn fields() -> Vec<Field> {
    let command = Args::command();
    command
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
            Some(Field {
                section: Section::of(&id),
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
        .collect()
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
        for field in fields.iter().filter(|f| f.section == Section::Speculative) {
            assert!(
                field.id == "spec_type" || field.spec_types().is_some(),
                "{} is not tied to a spec type",
                field.id
            );
        }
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
