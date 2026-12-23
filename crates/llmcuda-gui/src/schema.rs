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
                    "cache_type_k",
                    "cache_type_v",
                    "cache_type_swa",
                    "host_embeddings",
                    "engram",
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
            "spec_dflash" | "spec_dflash_batched" | "ctx_size_draft" => &["spec-dflash"],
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
            "mmproj" | "image_max_tokens" => |f| f.images,
            "mmproj_on_demand" => |f| f.vision_on_demand,
            "host_embeddings" => |f| f.host_embeddings,
            "cache_type_swa" => |f| f.ring_q8,
            "ctx_size_draft" => |f| f.draft_context,
            "engram" => |f| f.ngram_table,
            "engram_table" => |f| f.ngram_table_file,
            "host_expert_layers" | "host_expert_cache" => |f| f.host_experts,
            "decision_max_tokens" => |f| f.decisions,
            "cache_ram" => |f| f.reuse != PrefixReuse::None,
            "no_jinja" => |f| !f.needs_template,
            "spec_dflash_batched" => |f| f.batched_drafts,
            "spec_dflash" => |f| f.drafters.trained,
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
                return (!target.mtp).then_some("this model has no MTP head");
            }
            ("spec_type", "spec-dflash") => (
                |f| f.drafters.trained,
                "this model has no trained drafter in this build",
            ),
            ("spec_type", choice) if choice.contains("ngram") => (
                |f| f.drafters.ngram,
                "this model does not draft from its own n-grams",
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
mod tests {
    use super::*;

    fn target(architecture: &str, hip: bool) -> Target {
        Target {
            architecture: Some(architecture.to_owned()),
            mtp: architecture == "qwen35moe",
            hip: Some(hip),
        }
    }

    fn refused(target: &Target) -> Vec<String> {
        fields()
            .into_iter()
            .filter(|field| field.incompatible(target).is_some())
            .map(|field| field.id)
            .collect()
    }

    #[test]
    fn nothing_is_incompatible_until_the_model_is_known() {
        assert!(refused(&Target::default()).is_empty());
    }

    #[test]
    fn each_architecture_greys_out_the_others_options() {
        let has = |list: &[String], id: &str| list.iter().any(|x| x == id);
        let qwen36 = refused(&target("qwen35moe", false));
        for id in [
            "engram",
            "engram_table",
            "host_expert_layers",
            "host_expert_cache",
            "host_embeddings",
            "cache_type_swa",
            "mmproj_on_demand",
            "ctx_size_draft",
            "decision_max_tokens",
        ] {
            assert!(has(&qwen36, id), "{id} is not Qwen3.6's");
        }
        for id in ["mmproj", "spec_type", "spec_draft_n_max", "cache_ram"] {
            assert!(!has(&qwen36, id), "{id} is Qwen3.6's");
        }

        let inkling = refused(&target("inkling2_loop", true));
        for id in [
            "engram",
            "host_expert_layers",
            "host_expert_cache",
            "no_jinja",
        ] {
            assert!(has(&inkling, id), "{id} is not Inkling's");
        }
        for id in ["host_embeddings", "cache_type_swa", "mmproj", "spec_dflash"] {
            assert!(!has(&inkling, id), "{id} is Inkling's");
        }

        let qwen4 = refused(&target("qwen4exp", true));
        for id in ["mmproj", "image_max_tokens", "mmproj_on_demand"] {
            assert!(!has(&qwen4, id), "{id} is qwen4exp's on HIP");
            let cuda = refused(&target("qwen4exp", false));
            assert!(!has(&cuda, id), "{id} is qwen4exp's on CUDA");
        }
        for id in ["ctx_size_draft", "spec_ngram_n_max", "host_embeddings"] {
            assert!(has(&qwen4, id), "{id} is not qwen4exp's");
        }
        // Its MTP block drafts on either build, and nothing else does.
        for id in ["spec_type", "spec_draft_n_max", "spec_draft_p_min"] {
            assert!(!has(&qwen4, id), "{id} is qwen4exp's on HIP");
            assert!(
                !has(&refused(&target("qwen4exp", false)), id),
                "{id} on CUDA"
            );
        }
        let all = fields();
        let spec = all.iter().find(|f| f.id == "spec_type").expect("a field");
        let on_hip = target("qwen4exp", true);
        assert!(spec.choice_incompatible("ngram", &on_hip).is_some());
        assert!(spec.choice_incompatible("none", &on_hip).is_none());
        for id in [
            "engram",
            "engram_table",
            "host_expert_layers",
            "host_expert_cache",
            "cache_ram",
        ] {
            assert!(!has(&qwen4, id), "{id} is qwen4exp's on HIP");
        }
        // The table, the host experts and what they cache on the device
        // are the HIP build's alone.
        let on_cuda = refused(&target("qwen4exp", false));
        for id in ["engram_table", "host_expert_layers", "host_expert_cache"] {
            assert!(has(&on_cuda, id), "{id} is the HIP build's");
        }
        assert!(!has(&on_cuda, "engram"));
        // So is its DFlash2 drafter: the decoder and its file on HIP, on
        // a build that cannot be told, and not on CUDA.
        let unknown = Target {
            hip: None,
            ..on_hip.clone()
        };
        for takes in [&on_hip, &unknown] {
            assert!(spec.choice_incompatible("spec-dflash", takes).is_none());
            assert!(!has(&refused(takes), "spec_dflash"));
        }
        let cuda = target("qwen4exp", false);
        assert!(spec.choice_incompatible("spec-dflash", &cuda).is_some());
        assert!(has(&on_cuda, "spec_dflash"));
    }

    #[test]
    fn a_choice_can_be_incompatible_on_its_own() {
        let all = fields();
        let field = |id: &str| all.iter().find(|f| f.id == id).expect("a field");
        let (spec, k) = (field("spec_type"), field("cache_type_k"));
        assert!(
            spec.choice_incompatible("draft-mtp", &target("inkling2_loop", true))
                .is_some()
        );
        assert!(
            spec.choice_incompatible("draft-mtp", &target("qwen35moe", false))
                .is_none()
        );
        assert!(
            spec.choice_incompatible("ngram", &target("inkling2_loop", true))
                .is_none()
        );
        assert!(
            k.choice_incompatible("q8_0", &target("qwen35moe", false))
                .is_some()
        );
        assert!(
            k.choice_incompatible("q8_0", &target("qwen4exp", false))
                .is_some()
        );
        assert!(
            k.choice_incompatible("q8_0", &target("qwen4exp", true))
                .is_none()
        );
        assert!(
            k.choice_incompatible("f16", &target("qwen35moe", false))
                .is_none()
        );
    }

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
