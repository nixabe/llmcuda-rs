//! `llmcuda` — engine preflight and HTTP server.
//!
//! ```sh
//! cargo run -p llmcuda-server -- --help
//! ```
//!
//! Startup first runs the preflight: validate the model configuration, check
//! the device fleet against the sm_75 gate, derive the VRAM and bandwidth
//! budgets, construct the two-group cache geometry, and construct the
//! scheduler — which is where the token-budget rule is enforced. Only then
//! does the HTTP surface come up.
//!
//! That ordering is the point. Three of the project's design rules are
//! enforced by construction (`SchedulerConfig::new` rejects a budget at or
//! below the block size; `CacheConfig::new` rejects a misaligned retention
//! interval; the device gate rejects a heterogeneous fleet), so command-line
//! arguments feed those constructors directly and an invalid combination
//! fails preflight instead of serving. The arguments are documented in
//! `docs/CLI.md`.

mod http;
mod size;
mod tokenizer;

use clap::{CommandFactory, FromArgMatches, Parser, ValueEnum};
use llmcuda_cache::config::CacheConfig;
use llmcuda_cuda::{check_gate, device};
use llmcuda_engine::{
    DEFAULT_SNAPSHOT_SLOTS_PER_WORKER, Engine, RouterConfig, ServingConfig, SnapshotArenaSize,
    Speculation, snapshot_bytes_per_interval, snapshot_bytes_per_state,
};
use llmcuda_model::budget;
use llmcuda_model::{KvCacheType, KvCacheTypes, ModelConfig, verify};
use llmcuda_sched::config::SchedulerConfig;
use std::ffi::{OsStr, OsString};
use std::path::PathBuf;
use tracing::{error, info, warn};

const DEFAULT_MODEL_PATH: &str = "models/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf";
/// `--token-budget` when it is not given, for every model but a decision one.
const DEFAULT_TOKEN_BUDGET: u32 = 4096;

/// Where a `qwen4exp` model's n-gram embedding table is held.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum EngramHome {
    /// In VRAM, with the rest of the weights.
    Device,
    /// In host RAM.
    Host,
}

/// Which speculative decoder to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SpecType {
    /// One token per decode step.
    None,
    /// Suffix lookup over the sequence's own prompt and output.
    Ngram,
    /// llama.cpp's ngram-simple: backward scan for a fixed-length tail.
    NgramSimple,
    /// llama.cpp's ngram-mod: worker-shared n-gram-to-next-token table.
    NgramMod,
    /// llama.cpp's ngram-map-k: key-n-gram map, drafts the newest match.
    NgramMapK,
    /// llama.cpp's ngram-map-k4v: as ngram-map-k, tracking up to four
    /// continuations per key and drafting only a dominant one.
    NgramMapK4v,
    /// The model's own multi-token-prediction head.
    DraftMtp,
    /// A trained DFlash drafter (block in-fill; needs --spec-dflash).
    SpecDflash,
}

/// Fraction of the host's *available* memory the prefix cache may claim when
/// no `--cache-ram` is given: a quarter. The arena is page-locked, so it does
/// not page out, and the weights still need the page cache — pinning too much
/// squeezes the model file out of it and turns every restart into a cold read.
const DEFAULT_CACHE_RAM_SHARE: u64 = 4;

/// `MemAvailable` from `/proc/meminfo`, in bytes.
///
/// Deliberately `MemAvailable` rather than `MemFree`: the page cache holding
/// the weights is reclaimable and should not read as unavailable, while the
/// arena that would displace it should not read as free.
fn host_available_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    meminfo.lines().find_map(|line| {
        let rest = line.strip_prefix("MemAvailable:")?;
        let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
        Some(kib * 1024)
    })
}

/// `--help` addendum for the flag clap never sees (see [`Args`] docs).
fn log_flag_help() -> String {
    format!("Logging:\n{}", llmcuda_log::FLAG_HELP)
}

/// Three-worker CUDA inference engine for Qwen3.6-35B-A3B.
//
// `--log-level` is absent on purpose: `llmcuda_log::init_from_args` strips it
// from the argument list before clap runs, so every binary in the workspace
// parses it identically. It is appended to `--help` via `log_flag_help`.
#[derive(Parser)]
#[command(
    name = "llmcuda",
    version,
    no_binary_name = true,
    after_help = log_flag_help(),
)]
struct Args {
    /// Path to the GGUF model file
    #[arg(short, long, env = "LLMCUDA_MODEL", default_value = DEFAULT_MODEL_PATH)]
    model: PathBuf,

    /// Path to the multimodal projector GGUF (the `mmproj-*.gguf` shipped
    /// beside the model); enables image input
    #[arg(long, env = "LLMCUDA_MMPROJ")]
    mmproj: Option<PathBuf>,

    /// Path to the DFlash drafter GGUF; required by --spec-type spec-dflash
    #[arg(long, env = "LLMCUDA_DFLASH")]
    spec_dflash: Option<PathBuf>,

    /// Most language-model tokens one image may occupy; larger images are
    /// resized down to fit
    #[arg(long, default_value_t = 1024)]
    image_max_tokens: u32,

    /// Decision models only: the longest `/v1/systemone` prompt, in tokens.
    /// A longer state is truncated to fit, as the model's reference encoder
    /// does; the decision head's workspace is sized for this many positions.
    #[arg(long, default_value_t = 16_384)]
    decision_max_tokens: u32,

    /// Host the HTTP server binds
    #[arg(long, env = "LLMCUDA_HOST", default_value = "127.0.0.1")]
    host: String,

    /// Port the HTTP server binds
    #[arg(long, env = "LLMCUDA_PORT", default_value_t = 8000)]
    port: u16,

    /// Per-step token budget (also -tb); must exceed block_size +
    /// max_concurrent_decodes. Defaults to 4096, or for a decision model to
    /// slots-per-worker x prefill chunk
    #[arg(long)]
    token_budget: Option<u32>,

    /// Concurrent slots per worker, matching the llama.cpp baseline's -np 3
    #[arg(short, long, default_value_t = 3)]
    slots_per_worker: u32,

    /// Total context across slots, matching the baseline's -c 393216
    #[arg(short = 'c', long, default_value_t = 393_216)]
    total_context: u32,

    /// KV cache format for keys (also -ctk): f16, or q8_0 at 17/32 the
    /// bytes. q8_0 is implemented for k2-horizon only
    #[arg(
        long,
        env = "LLMCUDA_CACHE_TYPE_K",
        default_value = "f16",
        value_parser = kv_cache_type_parser()
    )]
    cache_type_k: KvCacheType,

    /// KV cache format for values (also -ctv), chosen independently of keys
    #[arg(
        long,
        env = "LLMCUDA_CACHE_TYPE_V",
        default_value = "f16",
        value_parser = kv_cache_type_parser()
    )]
    cache_type_v: KvCacheType,

    /// inkling2_loop only: keep the token embedding table in host memory
    /// instead of on the device (0.46 GiB of VRAM for a Q8_0 table). A step
    /// reads one row a token, widened on the host to the same values
    #[arg(long, env = "LLMCUDA_HOST_EMBEDDINGS")]
    host_embeddings: bool,

    /// qwen4exp only: where the n-gram embedding table (Engram) is held. It
    /// is a third of the file — 10.7 GiB at IQ4_NL — and a position reads
    /// sixteen 72-byte rows of it. `device` holds it in VRAM and gathers
    /// rows with a kernel; `host` copies it into RAM at load and uploads
    /// each position's rows. Neither reads the disk while serving.
    #[arg(long, env = "LLMCUDA_ENGRAM", value_enum, default_value_t = EngramHome::Device)]
    engram: EngramHome,

    /// inkling2_loop with --spec-type spec-dflash only: positions of
    /// context the drafter's full-attention layer keeps for a sequence
    /// (also -cd). 0, the default, keeps every position: 4 KiB each, 1 GiB
    /// at 262,144. Fewer truncates what that one layer of the drafter
    /// sees, which can only change how many drafted tokens are accepted,
    /// never what is generated.
    #[arg(
        long,
        alias = "cd",
        env = "LLMCUDA_CTX_SIZE_DRAFT",
        default_value_t = 0
    )]
    ctx_size_draft: u32,

    /// Widest prefill pass in tokens (also -pc). Passes stop at every
    /// snapshot retention boundary, so above the retention interval only a
    /// decision model uses the extra width
    #[arg(long, default_value_t = 4096)]
    prefill_chunk: usize,

    /// Most prefill tokens one session may be granted per step, so several
    /// sessions share a step instead of queueing behind the first; 0 gives
    /// the whole step to one session. Defaults to the snapshot retention
    /// interval, which is the widest pass the engine can issue — or for a
    /// decision model, which keeps no snapshots, to the prefill chunk.
    #[arg(long)]
    prefill_slice: Option<u32>,

    /// Host RAM for the prefix cache's pinned snapshots, across all workers
    /// (e.g. 8GiB); `full` sizes it so every slot can restore anywhere in its
    /// context; 0 disables snapshot retention and prefix sharing
    #[arg(long, env = "LLMCUDA_CACHE_RAM", value_parser = size::parse_bytes)]
    cache_ram: Option<u64>,

    /// Speculative decoder to run
    #[arg(long, value_enum, default_value_t = SpecType::None)]
    spec_type: SpecType,

    /// draft-mtp/spec-dflash: maximum tokens the drafter proposes per step
    #[arg(long, default_value_t = llmcuda_sched::config::DEFAULT_DRAFT_TOKENS_PER_STEP)]
    spec_draft_n_max: u32,

    /// Drop any draft that comes out shorter than this (0 keeps every draft)
    #[arg(long, default_value_t = 0)]
    spec_draft_n_min: u32,

    /// draft-mtp/spec-dflash: stop drafting at the first token whose
    /// probability under the drafter's own head falls below this (0 disables)
    #[arg(long, default_value_t = 0.0)]
    spec_draft_p_min: f32,

    /// Accepted for llama.cpp flag compatibility; no current speculative
    /// decoder uses a split probability (llama.cpp's ignore it too)
    #[arg(long, default_value_t = 0.1)]
    spec_draft_p_split: f32,

    /// ngram: maximum tokens proposed from a suffix match per step
    #[arg(long, default_value_t = llmcuda_sched::config::DEFAULT_DRAFT_TOKENS_PER_STEP)]
    spec_ngram_n_max: u32,

    /// ngram: shortest suffix worth matching on
    #[arg(long, default_value_t = 2)]
    spec_ngram_min: usize,

    /// ngram: longest suffix matched before giving up
    #[arg(long, default_value_t = 4)]
    spec_ngram_max: usize,

    /// ngram-simple: ngram size N, length of the lookup n-gram
    #[arg(long, default_value_t = 12)]
    spec_ngram_simple_size_n: u32,

    /// ngram-simple: ngram size M, length of the draft m-gram
    #[arg(long, default_value_t = 48)]
    spec_ngram_simple_size_m: u32,

    /// Accepted for llama.cpp flag compatibility; ngram-simple keeps no
    /// hit statistics (llama.cpp's ignores it too)
    #[arg(long, default_value_t = 1)]
    spec_ngram_simple_min_hits: u32,

    /// ngram-mod: lookup n-gram length
    #[arg(long, default_value_t = 24)]
    spec_ngram_mod_n_match: u32,

    /// ngram-mod: minimum number of ngram tokens to draft; a chain that
    /// breaks earlier is dropped
    #[arg(long, default_value_t = 48)]
    spec_ngram_mod_n_min: u32,

    /// ngram-mod: maximum number of ngram tokens to draft per step
    #[arg(long, default_value_t = 64)]
    spec_ngram_mod_n_max: u32,

    /// ngram-map-k: ngram size N, length of the lookup n-gram
    #[arg(long, default_value_t = 12)]
    spec_ngram_map_k_size_n: u32,

    /// ngram-map-k: ngram size M, length of the draft m-gram
    #[arg(long, default_value_t = 48)]
    spec_ngram_map_k_size_m: u32,

    /// ngram-map-k: minimum hits at ngram lookup for a draft; kept for
    /// llama.cpp flag parity (its key-only draft path ignores it too)
    #[arg(long, default_value_t = 1)]
    spec_ngram_map_k_min_hits: u32,

    /// ngram-map-k4v: ngram size N, length of the lookup n-gram
    #[arg(long, default_value_t = 12)]
    spec_ngram_map_k4v_size_n: u32,

    /// ngram-map-k4v: ngram size M, length of the draft m-gram
    #[arg(long, default_value_t = 48)]
    spec_ngram_map_k4v_size_m: u32,

    /// ngram-map-k4v: minimum hits at ngram lookup for a draft
    #[arg(long, default_value_t = 1)]
    spec_ngram_map_k4v_min_hits: u32,

    /// Fraction of the KV pool held back as admission headroom, in [0, 1)
    #[arg(long, default_value_t = llmcuda_sched::config::DEFAULT_WATERMARK_FRACTION)]
    watermark: f64,

    /// API key callers must present; with none set, every caller is accepted
    #[arg(long, env = "LLMCUDA_API_KEY", hide_env_values = true)]
    api_key: Option<String>,

    /// Administrator MCP server configuration; enables session/tool endpoints
    #[arg(long)]
    mcp_servers_config: Option<std::path::PathBuf>,

    /// Model name reported by /v1/models and echoed in responses; defaults
    /// to the GGUF's own `general.name`
    #[arg(short, long, env = "LLMCUDA_SERVED_MODEL_NAME")]
    alias: Option<String>,

    /// Output token limit for requests that do not set one
    #[arg(long, default_value_t = 16)]
    max_tokens: u32,

    /// Answer without extended thinking unless a request asks for it
    #[arg(long)]
    no_reasoning: bool,

    /// Render prompts with the model's own `tokenizer.chat_template` (the
    /// default; asking for it explicitly also makes a model that has no
    /// template a startup failure rather than a fallback)
    #[arg(long, overrides_with = "no_jinja")]
    jinja: bool,

    /// Render prompts with this server's hand-written ChatML instead
    #[arg(long, overrides_with = "jinja", env = "LLMCUDA_NO_JINJA")]
    no_jinja: bool,

    /// Sampling temperature for requests that do not set one; 0 is greedy
    #[arg(
        long,
        visible_alias = "temp",
        env = "LLMCUDA_TEMP",
        default_value_t = 1.0
    )]
    temperature: f32,

    /// Nucleus cutoff for requests that do not set one; 1 disables it
    #[arg(
        long,
        visible_alias = "top_p",
        env = "LLMCUDA_TOP_P",
        default_value_t = 1.0
    )]
    top_p: f32,

    /// Keep only tokens at least this likely relative to the most likely
    /// token, for requests that do not set it; 0 disables it
    #[arg(
        long,
        visible_alias = "min_p",
        env = "LLMCUDA_MIN_P",
        default_value_t = 0.0
    )]
    min_p: f32,

    /// Keep only this many top candidate tokens for requests that do not set it; 0 disables it
    #[arg(
        long,
        visible_alias = "top_k",
        env = "LLMCUDA_TOP_K",
        default_value_t = 0
    )]
    top_k: u32,
}

/// Parse the command line, reading an empty `LLMCUDA_*` variable as unset.
fn parse_args(argv: Vec<String>) -> Args {
    let command = unset_empty_env(Args::command(), |name| std::env::var_os(name));
    let mut matches = command.get_matches_from(argv);
    Args::from_arg_matches_mut(&mut matches)
        .unwrap_or_else(|e| e.format(&mut Args::command()).exit())
}

/// Detach every flag whose variable is set but empty from that variable, so
/// the flag falls back to its default. A compose file blanks a variable to
/// switch its feature off (`LLMCUDA_MMPROJ: ""` for a model with no
/// projector), and clap would otherwise take the blank as the flag's value
/// and reject it as an empty path, number or choice.
///
/// `LLMCUDA_API_KEY` keeps its empty value: a key that failed to load must
/// not quietly become "accept every caller".
fn unset_empty_env(
    command: clap::Command,
    var: impl Fn(&OsStr) -> Option<OsString>,
) -> clap::Command {
    command.mut_args(|arg| {
        let empty = arg.get_env().is_some_and(|name| {
            name != "LLMCUDA_API_KEY" && var(name).is_some_and(|value| value.is_empty())
        });
        if empty {
            arg.env(None::<&'static str>)
        } else {
            arg
        }
    })
}

/// Rewrite the two-letter shorts clap cannot express (`-pc`, `-tb`) into
/// their long forms before parsing. Both bare and `=value` forms are handled.
fn expand_two_letter_shorts(args: Vec<String>) -> Vec<String> {
    args.into_iter()
        .map(|arg| {
            for (short, long) in [
                ("-pc", "--prefill-chunk"),
                ("-tb", "--token-budget"),
                // llama.cpp's spellings. Without this clap would read `-ctk`
                // as `-c tk`, the total context.
                ("-ctk", "--cache-type-k"),
                ("-ctv", "--cache-type-v"),
            ] {
                if arg == short {
                    return long.to_owned();
                }
                if let Some(value) = arg.strip_prefix(short)
                    && let Some(value) = value.strip_prefix('=')
                {
                    return format!("{long}={value}");
                }
            }
            arg
        })
        .collect()
}

/// `--cache-type-k`/`-v` values, listed in `--help` by their llama.cpp names.
fn kv_cache_type_parser() -> impl clap::builder::TypedValueParser<Value = KvCacheType> {
    use clap::builder::TypedValueParser as _;
    clap::builder::PossibleValuesParser::new(KvCacheType::ALL.map(KvCacheType::name))
        .map(|name| name.parse::<KvCacheType>().expect("listed by name"))
}

/// llama.cpp's range for every `--spec-ngram-*` size argument.
fn ngram_size_in_range(value: u32, flag: &str) -> Result<(), String> {
    if value == 0 || value > 1024 {
        return Err(format!(
            "{flag} {value} must be between 1 and 1024 inclusive"
        ));
    }
    Ok(())
}

/// llama.cpp's bound for every `--spec-ngram-*-min-hits` argument.
fn min_hits_at_least_one(value: u32, flag: &str) -> Result<(), String> {
    if value == 0 || value > u32::from(u16::MAX) {
        return Err(format!("{flag} {value} must be between 1 and 65535"));
    }
    Ok(())
}

/// Resolve `--spec-type` and its family into the draft count the scheduler
/// must budget for and the decoder a worker will run.
fn resolve_speculation(args: &Args) -> Result<(u32, Speculation), String> {
    if args.spec_draft_n_min > args.spec_draft_n_max {
        return Err(format!(
            "--spec-draft-n-min {} exceeds --spec-draft-n-max {}: every draft would be dropped",
            args.spec_draft_n_min, args.spec_draft_n_max
        ));
    }
    if !(0.0..1.0).contains(&args.spec_draft_p_min) {
        return Err(format!(
            "--spec-draft-p-min {} must be in [0, 1)",
            args.spec_draft_p_min
        ));
    }
    if !(0.0..=1.0).contains(&args.spec_draft_p_split) {
        return Err(format!(
            "--spec-draft-p-split {} must be in [0, 1]",
            args.spec_draft_p_split
        ));
    }
    match args.spec_type {
        SpecType::None => Ok((0, Speculation::None)),
        SpecType::Ngram => {
            if args.spec_ngram_min == 0 || args.spec_ngram_min > args.spec_ngram_max {
                return Err(format!(
                    "--spec-ngram-min {} and --spec-ngram-max {} must satisfy 0 < min <= max",
                    args.spec_ngram_min, args.spec_ngram_max
                ));
            }
            if args.spec_ngram_max >= args.total_context as usize {
                return Err(format!(
                    "--spec-ngram-max {} must be shorter than the {} token context it \
                     matches within",
                    args.spec_ngram_max, args.total_context
                ));
            }
            Ok((
                args.spec_ngram_n_max,
                Speculation::Ngram {
                    min: args.spec_ngram_min,
                    max: args.spec_ngram_max,
                },
            ))
        }
        SpecType::NgramSimple => {
            ngram_size_in_range(args.spec_ngram_simple_size_n, "--spec-ngram-simple-size-n")?;
            ngram_size_in_range(args.spec_ngram_simple_size_m, "--spec-ngram-simple-size-m")?;
            min_hits_at_least_one(
                args.spec_ngram_simple_min_hits,
                "--spec-ngram-simple-min-hits",
            )?;
            Ok((
                args.spec_ngram_simple_size_m,
                Speculation::NgramSimple {
                    size_n: args.spec_ngram_simple_size_n as usize,
                },
            ))
        }
        SpecType::NgramMod => {
            ngram_size_in_range(args.spec_ngram_mod_n_match, "--spec-ngram-mod-n-match")?;
            // llama.cpp allows 0 for both (and n-min > n-max): n-max 0 simply
            // never drafts, which --spec-type none states outright.
            if args.spec_ngram_mod_n_min > 1024 {
                return Err(format!(
                    "--spec-ngram-mod-n-min {} must be between 0 and 1024 inclusive",
                    args.spec_ngram_mod_n_min
                ));
            }
            if args.spec_ngram_mod_n_max == 0 || args.spec_ngram_mod_n_max > 1024 {
                return Err(format!(
                    "--spec-ngram-mod-n-max {} must be between 1 and 1024 inclusive \
                     (0 drafts nothing; use --spec-type none instead)",
                    args.spec_ngram_mod_n_max
                ));
            }
            Ok((
                args.spec_ngram_mod_n_max,
                Speculation::NgramMod {
                    n_match: args.spec_ngram_mod_n_match as usize,
                    n_min: args.spec_ngram_mod_n_min as usize,
                },
            ))
        }
        SpecType::NgramMapK => {
            ngram_size_in_range(args.spec_ngram_map_k_size_n, "--spec-ngram-map-k-size-n")?;
            ngram_size_in_range(args.spec_ngram_map_k_size_m, "--spec-ngram-map-k-size-m")?;
            min_hits_at_least_one(
                args.spec_ngram_map_k_min_hits,
                "--spec-ngram-map-k-min-hits",
            )?;
            Ok((
                args.spec_ngram_map_k_size_m,
                Speculation::NgramMapK {
                    size_n: args.spec_ngram_map_k_size_n as usize,
                    min_hits: args.spec_ngram_map_k_min_hits as u16,
                },
            ))
        }
        SpecType::NgramMapK4v => {
            ngram_size_in_range(
                args.spec_ngram_map_k4v_size_n,
                "--spec-ngram-map-k4v-size-n",
            )?;
            ngram_size_in_range(
                args.spec_ngram_map_k4v_size_m,
                "--spec-ngram-map-k4v-size-m",
            )?;
            min_hits_at_least_one(
                args.spec_ngram_map_k4v_min_hits,
                "--spec-ngram-map-k4v-min-hits",
            )?;
            Ok((
                args.spec_ngram_map_k4v_size_m,
                Speculation::NgramMapK4v {
                    size_n: args.spec_ngram_map_k4v_size_n as usize,
                    min_hits: args.spec_ngram_map_k4v_min_hits as u16,
                },
            ))
        }
        SpecType::DraftMtp => {
            if args.spec_draft_n_max == 0 {
                return Err(
                    "--spec-draft-n-max 0 asks the draft head to draft nothing; \
                     use --spec-type none instead"
                        .to_owned(),
                );
            }
            Ok((args.spec_draft_n_max, Speculation::Mtp))
        }
        SpecType::SpecDflash => {
            if args.spec_draft_n_max == 0 {
                return Err("--spec-draft-n-max 0 asks the drafter to draft nothing; \
                     use --spec-type none instead"
                    .to_owned());
            }
            let Some(path) = &args.spec_dflash else {
                return Err(
                    "--spec-type spec-dflash needs --spec-dflash <drafter.gguf> \
                     (the trained DFlash checkpoint)"
                        .to_owned(),
                );
            };
            if !path.is_file() {
                return Err(format!("--spec-dflash {} is not a file", path.display()));
            }
            Ok((args.spec_draft_n_max, Speculation::DFlash))
        }
    }
}

/// Resolve the effective CLI mode before scheduler budgets and worker setup.
fn gate_mtp(args: &mut Args, available: bool) {
    if matches!(args.spec_type, SpecType::DraftMtp) && !available {
        warn!(
            "MTP disabled: GGUF does not contain the complete MTP tensor set; using ordinary decode"
        );
        args.spec_type = SpecType::None;
    }
}

/// A decision head's weights as they sit on the device: every `decision.*`,
/// `dec.blk.*` and `token_types` tensor, dequantized to f32 at load. Its
/// workspace scales with `--decision-max-tokens` and is reported when the
/// head is bound. Zero for a model without a head.
fn decision_head_bytes(file: &llmcuda_gguf::GgufFile, config: &ModelConfig) -> u64 {
    if config.decision.is_none() {
        return 0;
    }
    file.tensors()
        .iter()
        .filter(|t| {
            t.name.starts_with("decision.")
                || t.name.starts_with("dec.blk.")
                || t.name.starts_with("token_types")
        })
        .map(|t| t.n_elements * 4)
        .sum()
}

/// The transcribed configuration for whatever `path` declares itself to be.
///
/// Opening the GGUF here costs an mmap and a header parse; the alternative —
/// defaulting to one architecture and letting `WeightSchema::resolve` object
/// — produces a hundred shape mismatches for what is one fact.
fn model_config_for(
    path: &std::path::Path,
) -> Result<(ModelConfig, Option<String>, bool, u64), String> {
    if !path.is_file() {
        return Err(format!("{} is not a file", path.display()));
    }
    let file =
        llmcuda_gguf::GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let config = ModelConfig::from_gguf(&file).map_err(|e| format!("{}: {e}", path.display()))?;
    // `inkling2_loop` has its own loader and no entry in the serving schema.
    // Its resident size is the file's tensors and what the loader lays out
    // again for the decode kernels. With Q8_0 projections those are views
    // of one copy: measured 1.4% over the file, budgeted at 2%. With bf16
    // projections (UD-Q8_K_XL) the decode-shaped copies are separate:
    // measured 4.6%, budgeted at 6%.
    if config.inkling.is_some() {
        let on_disk = std::fs::metadata(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        let shared = file
            .tensor("blk.0.attn_q.weight")
            .is_some_and(|t| t.ggml_type == llmcuda_gguf::GgmlType::Q8_0);
        let over = if shared { 2 } else { 6 };
        return Ok((
            config,
            file.get_str("general.name").map(str::to_owned),
            false,
            on_disk + on_disk * over / 100,
        ));
    }
    let mtp_available = config.mtp_available(&file);
    // Resident weights from the file's own tensor directory: a single
    // constant per architecture would over-reserve a small file and
    // under-reserve a larger one.
    let schema = llmcuda_model::WeightSchema::new(&config);
    let directory = schema
        .resolve(&file)
        .map_err(|e| format!("{}: {e:?}", path.display()))?;
    let weights_bytes = if config.k2.is_some() {
        llmcuda_engine::DeviceWeights::k2_required_bytes(&directory)
    } else {
        llmcuda_engine::DeviceWeights::required_bytes(&directory)
    } + decision_head_bytes(&file, &config);
    Ok((
        config,
        // The file's own name, for `/v1/models`. `ModelConfig::name` is the
        // name of the *architecture's* transcribed configuration, which is the
        // right thing for a shape check and the wrong thing to serve: a second
        // checkpoint of the same architecture would advertise itself as the
        // first. See the `qwen35moe` note in docs/MODEL.md.
        file.get_str("general.name").map(str::to_owned),
        mtp_available,
        weights_bytes,
    ))
}

/// What an `inkling2_loop` worker holds besides its weights and caches,
/// where the generic budget has unmeasured allowances.
struct InklingBudget {
    /// Prebuilt prefill passes and decode steps.
    scratch: u64,
    /// The driver's context and the kernels' modules.
    context: u64,
    /// The embedding table, when it stays on the host.
    host_embeddings: u64,
    /// A DSpark drafter's weights and every slot's context caches.
    drafter: u64,
}

impl InklingBudget {
    fn apply(&self, vram: &mut budget::VramBudget) {
        vram.compute_buffer_bytes = self.scratch + self.drafter;
        vram.cuda_context_overhead_bytes = self.context;
        vram.weights_bytes = vram.weights_bytes.saturating_sub(self.host_embeddings);
    }
}

/// Measured on a Quadro RTX 8000 with the driver's own free-memory count
/// (docs/MODEL.md, "Fitting 256K positions in 16 GiB"), each rounded up:
/// a bare context with every kernel module loaded is 168 MiB; the prefill
/// passes take 172 MiB and a further 1 MiB a row of the widest (428 MiB at
/// 256 rows, 684 at 512, 2,124 at 2,048); a decode step takes 20 MiB, and
/// there is one a batch width, or eight when a drafter makes steps of
/// windows. A drafter is its file and, a slot, its context caches.
fn inkling_budget(
    args: &Args,
    model: &ModelConfig,
    k: llmcuda_model::InklingConfig,
    drafting: bool,
) -> Result<InklingBudget, String> {
    const MIB: u64 = 1 << 20;
    let slots = u64::from(args.slots_per_worker.max(1));
    let pass_rows = u64::from(k.serving_pass_rows);
    let steps = if drafting || !matches!(args.spec_type, SpecType::None) {
        8
    } else {
        slots
    };
    let host_embeddings = if k.host_embeddings {
        let file = llmcuda_gguf::GgufFile::open(&args.model)
            .map_err(|e| format!("{}: {e}", args.model.display()))?;
        file.tensor_bytes("token_embd.weight")
            .map_or(0, |bytes| bytes.len() as u64)
    } else {
        0
    };
    let drafter = match (&args.spec_dflash, drafting) {
        (Some(path), true) => {
            let file = llmcuda_gguf::GgufFile::open(path)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let shape = llmcuda_model::DSparkConfig::from_gguf(&file, model)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let on_disk = std::fs::metadata(path)
                .map_err(|e| format!("{}: {e}", path.display()))?
                .len();
            let positions = (args.total_context / args.slots_per_worker.max(1)) as usize;
            let full_keep = (k.draft_context > 0).then_some(k.draft_context as usize);
            // The widest injection: a prefill pass, or a step of windows.
            let max_rows = (pass_rows as usize).max(8);
            on_disk + slots * shape.context_bytes(positions, max_rows, full_keep)
        }
        _ => 0,
    };
    Ok(InklingBudget {
        scratch: (172 + pass_rows + 20 * steps) * MIB,
        context: 192 * MIB,
        host_embeddings,
        drafter,
    })
}

fn main() -> std::process::ExitCode {
    let rest = llmcuda_log::init_from_args();
    let mut args = parse_args(expand_two_letter_shorts(rest));

    info!("llmcuda preflight\n");

    // The sampling defaults stand in for per-request values, which are
    // range-checked at request time; a default outside that range would turn
    // every silent request into a 400 at serve time. Fail preflight instead.
    for (flag, value, high) in [
        ("--temperature", args.temperature, 2.0f32),
        ("--top-p", args.top_p, 1.0),
        ("--min-p", args.min_p, 1.0),
    ] {
        if !value.is_finite() || !(0.0..=high).contains(&value) {
            error!("sampling         FAIL — {flag} {value} must be between 0 and {high}");
            return std::process::ExitCode::FAILURE;
        }
    }

    // Vision serving. The projector file is only opened at worker bind; what
    // preflight can check is that the path exists and the token ceiling is
    // inside the model's own budget, so a typo fails here with the flag's
    // name on it.
    use llmcuda_kernels::vision::preprocess::{MAX_IMAGE_TOKENS, MIN_IMAGE_TOKENS};
    if let Some(mmproj) = &args.mmproj
        && !mmproj.is_file()
    {
        error!(
            "vision           FAIL — --mmproj {} is not a file",
            mmproj.display()
        );
        return std::process::ExitCode::FAILURE;
    }
    if !(MIN_IMAGE_TOKENS..=MAX_IMAGE_TOKENS).contains(&args.image_max_tokens) {
        error!(
            "vision           FAIL — --image-max-tokens {} must be between {MIN_IMAGE_TOKENS} \
             and {MAX_IMAGE_TOKENS}",
            args.image_max_tokens
        );
        return std::process::ExitCode::FAILURE;
    }
    // 1. Model configuration, chosen by what the file says it is.
    //
    //    Read here rather than assumed, because `qwen35moe` and `qwen35`
    //    have the same tensor *names* for the mixer and would otherwise fail
    //    deep in the weight resolver with a wall of shape mismatches instead
    //    of one line naming the architecture.
    let (mut model, file_name, mtp_available, weights_bytes) = match model_config_for(&args.model) {
        Ok(m) => m,
        Err(e) => {
            error!("model            FAIL — {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    let is_k2 = model.k2.is_some();
    let decisions = model.decision.is_some();
    if decisions && args.decision_max_tokens == 0 {
        error!("--decision-max-tokens must be positive");
        return std::process::ExitCode::FAILURE;
    }
    let is_inkling = model.inkling.is_some();
    if is_inkling {
        // What its runtime does not do is refused here, by flag, rather
        // than at the first request.
        let refusal = if args.no_jinja {
            Some("its chat format is its own template; --no-jinja is unsupported")
        } else if args.slots_per_worker > 8 {
            Some("its decode step advances at most eight sequences; use -s 8 or fewer")
        } else {
            None
        };
        if let Some(why) = refusal {
            error!("model            FAIL — inkling2_loop: {why}");
            return std::process::ExitCode::FAILURE;
        }
    }
    let is_qwen4 = model.qwen4.is_some();
    if let Some(q4) = model.qwen4.as_mut() {
        // What its runtime does not do is refused here, by flag, rather
        // than at the first request.
        let refusal = if !matches!(args.spec_type, SpecType::None) {
            Some("speculative decoding is not implemented for it; use --spec-type none".to_owned())
        } else if args.mmproj.is_some() {
            Some("images are not implemented for it; drop --mmproj".to_owned())
        } else {
            None
        };
        if let Some(why) = refusal {
            error!("model            FAIL — qwen4exp: {why}");
            return std::process::ExitCode::FAILURE;
        }
        q4.engram_on_host = args.engram == EngramHome::Host;
    } else if args.engram != EngramHome::Device {
        error!(
            "model            FAIL — --engram places the n-gram table of a qwen4exp model;              {} has none",
            model.architecture
        );
        return std::process::ExitCode::FAILURE;
    }
    if is_k2 && args.no_jinja {
        error!("K2-Horizon requires its IFM chat template; --no-jinja is unsupported");
        return std::process::ExitCode::FAILURE;
    }
    gate_mtp(&mut args, mtp_available);
    let (draft_tokens, speculation) = match resolve_speculation(&args) {
        Ok(resolved) => resolved,
        Err(failure) => {
            error!("speculation      FAIL — {failure}");
            return std::process::ExitCode::FAILURE;
        }
    };
    if is_inkling && matches!(speculation, Speculation::Mtp) {
        error!(
            "speculation      FAIL — inkling2_loop has no MTP head; its trained drafter is \
             DSpark (--spec-type spec-dflash --spec-dflash <dspark.gguf>), and the n-gram \
             types work (--spec-type ngram, ngram-simple, ngram-mod, ngram-map-k, ngram-map-k4v)"
        );
        return std::process::ExitCode::FAILURE;
    }
    if args.ctx_size_draft > 0 && !(is_inkling && matches!(speculation, Speculation::DFlash)) {
        error!(
            "speculation      FAIL — --ctx-size-draft bounds the DSpark drafter of an \
             inkling2_loop model (--spec-type spec-dflash); nothing here reads it"
        );
        return std::process::ExitCode::FAILURE;
    }

    // `--alias`, else what the file calls itself, else the architecture's
    // configuration name.
    let served_name = args
        .alias
        .clone()
        .or(file_name)
        .unwrap_or_else(|| model.name.to_owned());
    match verify::check_config(&model) {
        Ok(()) => info!(
            "model            {} ({}) — config self-consistent",
            model.name, model.architecture
        ),
        Err(e) => {
            error!("model            FAIL — {e}");
            return std::process::ExitCode::FAILURE;
        }
    }
    info!(
        "                 {} layers ({} attention, {} GDN), {}, vocab {}",
        model.num_layers,
        model.num_attention_layers(),
        model.num_gdn_layers(),
        match model.ffn {
            llmcuda_model::FfnConfig::Moe(m) => format!("{} experts", m.num_experts),
            llmcuda_model::FfnConfig::Dense(d) => format!("dense FFN {} wide", d.intermediate),
        },
        model.vocab_size
    );
    let vision_config = match args
        .mmproj
        .as_ref()
        .map(|path| {
            let file = llmcuda_gguf::GgufFile::open(path).map_err(|e| e.to_string())?;
            if is_inkling {
                llmcuda_model::InklingVisionConfig::from_gguf(&file, &model)
                    .map(http::VisionTower::Inkling)
                    .map_err(|e| e.to_string())
            } else {
                llmcuda_model::VisionConfig::from_gguf(&file, &model)
                    .map(http::VisionTower::Qwen)
                    .map_err(|e| e.to_string())
            }
        })
        .transpose()
    {
        Ok(config) => config,
        Err(e) => {
            error!("vision           FAIL — {e}");
            return std::process::ExitCode::FAILURE;
        }
    };

    // 2. Cache geometry. Construction enforces that the retention interval is
    //    block-aligned; the two page sizes are never unified. The KV formats
    //    are set first: page bytes, the VRAM budget, snapshot sizes and every
    //    worker's cache all follow `model.kv_cache`.
    model.kv_cache = KvCacheTypes {
        k: args.cache_type_k,
        v: args.cache_type_v,
    };
    // An inkling2_loop sequence's ring caches are sized by the widest pass,
    // and the pager counts them at that size.
    if let Some(k) = model.inkling.as_mut() {
        k.serving_pass_rows = u32::try_from(args.prefill_chunk)
            .unwrap_or(u32::MAX)
            .clamp(1, k.serving_pass_rows);
        k.host_embeddings = args.host_embeddings;
        k.draft_context = args.ctx_size_draft;
    } else if args.host_embeddings {
        error!(
            "model            FAIL — --host-embeddings is implemented for inkling2_loop only; \
             {} keeps its embedding table on the device",
            model.architecture
        );
        return std::process::ExitCode::FAILURE;
    }
    if model.kv_cache.is_quantized() && !is_k2 && model.inkling.is_none() {
        error!(
            "cache            FAIL — --cache-type-k {} --cache-type-v {}: a q8_0 KV cache is \
             implemented for k2-horizon and inkling2_loop only; {} reads its cache as f16",
            args.cache_type_k, args.cache_type_v, model.architecture
        );
        return std::process::ExitCode::FAILURE;
    }
    if model.inkling.is_some() && args.cache_type_k != args.cache_type_v {
        error!(
            "cache            FAIL — --cache-type-k {} --cache-type-v {}: inkling2_loop takes \
             the two together, both f16 or both q8_0",
            args.cache_type_k, args.cache_type_v
        );
        return std::process::ExitCode::FAILURE;
    }
    let cache = match CacheConfig::with_defaults(model.clone()) {
        Ok(c) => c,
        Err(e) => {
            error!("cache            FAIL — {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    info!(
        "\ncache            attention block {} tokens → {:.2} MiB/page",
        cache.attention_block_size(),
        cache.attention_page_bytes() as f64 / (1024.0 * 1024.0)
    );
    info!(
        "                 KV formats K {} V {} → {:.2} KiB/token",
        model.kv_cache.k,
        model.kv_cache.v,
        model.kv_cache_bytes_per_token() as f64 / 1024.0
    );
    info!(
        "                 GDN retention R = {} tokens → {:.2} MiB/snapshot",
        cache.gdn_retention_interval(),
        cache.gdn_page_bytes() as f64 / (1024.0 * 1024.0)
    );
    info!(
        "                 snapshot:KV ratio {:.2} over one retention interval",
        cache.snapshot_to_kv_ratio()
    );
    info!("                 (capacity is reported per group and never summed)");

    // 3. Scheduler. Construction rejects the budget-versus-block trap.
    //
    // A decision model serves no decodes, so its step has no decode latency
    // to protect: the budget holds every slot's whole prompt, and no
    // concurrent prompt is split by what another left of the step. Measured
    // on Clef-Flash, ~3,350-token prompts at concurrency 4: 2,445 tok/s
    // against 2,362 at the 4,096 default.
    let token_budget = args.token_budget.unwrap_or(if decisions {
        u32::try_from(args.prefill_chunk)
            .unwrap_or(u32::MAX)
            .saturating_mul(args.slots_per_worker.max(1))
    } else {
        DEFAULT_TOKEN_BUDGET
    });
    let sched = match SchedulerConfig::new(
        token_budget,
        cache.attention_block_size(),
        args.slots_per_worker,
        args.watermark,
        draft_tokens,
    ) {
        Ok(s) => s,
        Err(e) => {
            error!("\nscheduler        FAIL — {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    // Cap each session's per-step prefill grant at the snapshot retention
    // interval. That is the widest pass the engine can issue anyway — a pass
    // may not straddle a snapshot boundary — so the cap costs no throughput,
    // and it is what stops one long prompt from owning every step while the
    // other slots sit admitted and idle.
    //
    // A decision model keeps no snapshots, so it has no boundary: its widest
    // pass is the prefill chunk, and a slice below that splits one prompt
    // into two passes for nothing. Measured on Clef-Flash, ~3,350-token
    // prompts one at a time: 2,451 tok/s against 2,361 at a 2,048 slice.
    let sched = sched.with_prefill_slice(args.prefill_slice.unwrap_or_else(|| {
        if decisions {
            u32::try_from(args.prefill_chunk).unwrap_or(u32::MAX)
        } else {
            cache.gdn_retention_interval()
        }
    }));
    info!(
        "\nscheduler        token budget {} > block {} + decodes {} — accepted",
        sched.token_budget(),
        sched.block_size(),
        sched.max_concurrent_decodes()
    );
    let retention = cache.gdn_retention_interval() as usize;
    if !decisions && args.prefill_chunk > retention {
        info!(
            "                 prefill chunk {} → {retention}: a pass stops at every retention \
             boundary, so nothing wider is built",
            args.prefill_chunk
        );
    }
    if sched.prefill_slice() == 0 {
        warn!(
            "                 prefill slice 0 — one session takes the whole step and the \
             others wait for it to finish"
        );
    } else {
        info!(
            "                 up to {} prefill tokens per session per step — {} sessions share a step",
            sched.prefill_slice(),
            args.slots_per_worker
        );
    }
    info!(
        "                 {} tokens charged per decode step ({})",
        sched.tokens_per_decode_step(),
        match args.spec_type {
            SpecType::None => "no drafting".to_owned(),
            SpecType::Ngram => format!(
                "{} n-gram drafts from {}..={} token suffixes",
                sched.draft_tokens_per_step(),
                args.spec_ngram_min,
                args.spec_ngram_max
            ),
            SpecType::NgramSimple => format!(
                "{} ngram-simple drafts from {}-token lookups",
                sched.draft_tokens_per_step(),
                args.spec_ngram_simple_size_n
            ),
            SpecType::NgramMod => format!(
                "{} ngram-mod drafts from {}-token lookups (n-min {})",
                sched.draft_tokens_per_step(),
                args.spec_ngram_mod_n_match,
                args.spec_ngram_mod_n_min
            ),
            SpecType::NgramMapK => format!(
                "{} ngram-map-k drafts from {}-token keys",
                sched.draft_tokens_per_step(),
                args.spec_ngram_map_k_size_n
            ),
            SpecType::NgramMapK4v => format!(
                "{} ngram-map-k4v drafts from {}-token keys (min hits {})",
                sched.draft_tokens_per_step(),
                args.spec_ngram_map_k4v_size_n,
                args.spec_ngram_map_k4v_min_hits
            ),
            SpecType::DraftMtp => format!(
                "{} tokens per step from the trained MTP head",
                sched.draft_tokens_per_step(),
            ),
            SpecType::SpecDflash => format!(
                "{} tokens per step from the DFlash drafter",
                sched.draft_tokens_per_step(),
            ),
        }
    );

    // Design rule 3 again, this time against the draft count actually asked
    // for. `SchedulerConfig` charges one token per decode, which is only true
    // with drafting off; with a draft count raised, a full house of decodes
    // can consume the whole step budget and starve prefill exactly as the rule
    // describes, while passing the constructor's check.
    let decode_tokens = sched
        .tokens_per_decode_step()
        .saturating_mul(sched.max_concurrent_decodes());
    if decode_tokens.saturating_add(sched.block_size()) >= sched.token_budget() {
        error!(
            "\nscheduler        FAIL — {} decodes drafting {} tokens each consume {} of a {} \
             token budget, leaving less than one {}-token block for prefill",
            sched.max_concurrent_decodes(),
            sched.draft_tokens_per_step(),
            decode_tokens,
            sched.token_budget(),
            sched.block_size()
        );
        error!("                 raise --token-budget, or lower the draft count for --spec-type");
        return std::process::ExitCode::FAILURE;
    }

    // 4. Devices. The only part that can be skipped — and it must be checked
    //    before the VRAM budget, so headroom is computed against this card's
    //    measured memory rather than a hardcoded assumption.
    info!("");
    if !device::driver_available() {
        warn!("devices          SKIPPED — no CUDA driver on this host");
        warn!("\nPreflight incomplete: host-side configuration is valid, but the");
        info!("device fleet was not checked. This is not a passing preflight.");
        return std::process::ExitCode::FAILURE;
    }

    let devices = match device::probe_all() {
        Ok(d) => d,
        Err(e) => {
            error!("devices          FAIL — {e:?}");
            return std::process::ExitCode::FAILURE;
        }
    };
    if let Err(e) = check_gate(&devices) {
        error!("devices          FAIL — {e}");
        return std::process::ExitCode::FAILURE;
    }
    info!(
        "devices          {} × {} (compute {}, {:.0} GB/s each)",
        devices.len(),
        devices[0].name,
        devices[0].compute_capability,
        devices[0].peak_bandwidth_gb_s()
    );

    // 5. VRAM budget, against this card's measured memory.
    let mut vram = budget::vram_budget(
        &model,
        u64::from(args.total_context),
        args.slots_per_worker,
        weights_bytes,
    );
    if let Some(k) = model.inkling {
        match inkling_budget(&args, &model, k, matches!(speculation, Speculation::DFlash)) {
            Ok(budget) => budget.apply(&mut vram),
            Err(e) => {
                error!("vram             FAIL — {e}");
                return std::process::ExitCode::FAILURE;
            }
        }
    }
    if model.qwen4.is_some_and(|q4| q4.engram_on_host) {
        let table = llmcuda_gguf::GgufFile::open(&args.model)
            .ok()
            .and_then(|f| {
                f.tensor_bytes("per_layer_token_embd.weight")
                    .map(<[u8]>::len)
            })
            .unwrap_or(0) as u64;
        vram.weights_bytes = vram.weights_bytes.saturating_sub(table);
        info!(
            "\nengram           {:.2} GiB n-gram table held in host memory",
            size::gib(table)
        );
    } else if model.qwen4.is_some() {
        info!("\nengram           n-gram table held on the device");
    }
    if let Some(q4) = model.qwen4 {
        // The sparse-attention indexer: a key a block and attention layer
        // for every position served, and a score a block for each row of
        // the prefill passes (512 rows and the narrower ones, about twice
        // that) at the deepest slot.
        let blocks = u64::from(args.total_context / q4.sparse_block.max(1));
        let per_slot = blocks / u64::from(args.slots_per_worker.max(1));
        let keys =
            blocks * u64::from(model.num_attention_layers()) * u64::from(q4.indexer_head_dim) * 4;
        let scores = per_slot * 1024 * 4;
        vram.compute_buffer_bytes += keys + scores;
        info!(
            "indexer          {:.2} GiB of block keys and score scratch",
            size::gib(keys + scores)
        );
    }
    let usable = devices[0].total_memory;
    let headroom = vram.headroom_bytes(usable);
    info!(
        "\nvram             {:.2} GiB of {:.2} GiB measured — {:.2} GiB headroom",
        size::gib(vram.total_bytes()),
        size::gib(usable),
        headroom as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    if args.mmproj.is_some() {
        info!("                 (excludes the mmproj vision tower, loaded per worker)");
    } else {
        info!("                 (text-only; excludes the ~1.5 GiB vision encoder)");
    }
    if headroom < 0 {
        error!("\nPreflight failed: this configuration does not fit in VRAM.");
        return std::process::ExitCode::FAILURE;
    }

    // 6. Engine. One worker per device, sharing one prefix tree.
    let attention_blocks = args.total_context / cache.attention_block_size();
    let retention_interval = cache.gdn_retention_interval() as usize;
    let ordinals: Vec<usize> = devices.iter().map(|d| d.ordinal).collect();
    let engine = Engine::new(
        &ordinals,
        cache,
        sched,
        attention_blocks,
        args.slots_per_worker,
        RouterConfig::balanced(),
    );
    info!(
        "\nengine           {} workers, {} attention blocks each, one shared prefix tree",
        engine.worker_count(),
        attention_blocks
    );

    // 7. Prefix-cache RAM. Sized here, before anything is allocated, so the
    //    preflight can say what the budget actually bought — a slot count is
    //    the quantity that matters and a byte figure is what was asked for.
    let bytes_per_interval = snapshot_bytes_per_interval(&model, retention_interval);
    let bytes_per_state = snapshot_bytes_per_state(&model);
    let workers = engine.worker_count().max(1) as u64;
    let sequences = args.slots_per_worker as usize;

    // What "the cache always hits" actually costs. A snapshot's attention
    // rows cover one retention interval, so a slot serving
    // `per_slot_context` tokens needs that many intervals to be restorable
    // everywhere in its context, and a worker needs that for every slot it
    // serves. Recurrent states are needed only where a request resumes — a
    // handful per sequence, whatever the depth — so they are counted apart
    // (`SnapshotArenaSize`): at 65.9 MiB against an interval's 40, one per
    // interval would be most of what full coverage costs.
    //
    // Below this the arena does not degrade gracefully: `reclaim_for` yields
    // rather than publish when slots are scarce, so a worker that cannot hold
    // its sessions' retention points publishes *nothing* and every turn
    // re-prefills from zero. Measured with three growing conversations on one
    // card: 24 slots gave 0% prefix reuse on every request and 319 s of wall
    // clock; 119 slots gave 73-86% and 133 s.
    let per_slot_context = (args.total_context / args.slots_per_worker.max(1)) as usize;
    let full_coverage = SnapshotArenaSize::covering(
        sequences * per_slot_context.div_ceil(retention_interval.max(1)),
        sequences,
    );
    let for_budget = |bytes: u64| {
        SnapshotArenaSize::for_budget(
            bytes / workers,
            sequences,
            bytes_per_interval,
            bytes_per_state,
        )
        .at_most(full_coverage)
    };

    let arena = match args.cache_ram {
        // A decision model scores a prompt and is done, and its requests never
        // resume from a prefix (a restored prefix has no final hidden states
        // for the head to read), so an arena would pin host RAM nothing reads.
        _ if decisions => SnapshotArenaSize::NONE,
        // qwen4exp's runtime keeps no snapshots.
        _ if is_qwen4 => SnapshotArenaSize::NONE,
        Some(size::FULL_COVERAGE) => full_coverage,
        Some(budget) => for_budget(budget),
        // Default to full coverage, bounded by a share of what the host can
        // spare. A fixed 24 covers only 16K per slot, which is under a single
        // agent turn at this context; scaling with the configuration is what
        // makes the shipped `-c 405504 -s 3` work rather than silently miss.
        None => {
            let floor = SnapshotArenaSize::dense(DEFAULT_SNAPSHOT_SLOTS_PER_WORKER);
            let affordable = host_available_bytes()
                .map(|available| for_budget(available / DEFAULT_CACHE_RAM_SHARE))
                .unwrap_or(floor);
            if affordable.intervals < floor.intervals {
                floor
            } else {
                affordable
            }
        }
    };
    let cache_ram = arena.bytes(bytes_per_interval, bytes_per_state) * workers;
    info!(
        "\ncache ram        {:.2} GiB pinned — per worker, {} intervals at {:.2} MiB and {} recurrent states at {:.2} MiB",
        size::gib(cache_ram),
        arena.intervals,
        bytes_per_interval as f64 / (1024.0 * 1024.0),
        arena.states,
        bytes_per_state as f64 / (1024.0 * 1024.0),
    );
    // Coverage is the number that predicts whether a conversation keeps
    // hitting: a slot can restore anywhere inside this many tokens, and
    // re-prefills from zero beyond it.
    let coverage_per_slot = arena.intervals / sequences.max(1) * retention_interval;
    info!(
        "                 {} tokens of restore coverage per slot, of {} served ({:.0}% of the context)",
        coverage_per_slot,
        per_slot_context,
        100.0 * coverage_per_slot as f64 / per_slot_context.max(1) as f64,
    );
    if decisions {
        info!("                 none kept — a decision model scores each prompt whole");
        if args.cache_ram.is_some() {
            warn!("                 --cache-ram is ignored for a decision model");
        }
    } else if arena.intervals == 0 {
        warn!("                 no snapshots retained — prefix sharing is off");
    } else if arena.intervals < full_coverage.intervals {
        warn!(
            "                 below full coverage — a conversation deeper than {} tokens re-prefills from zero on every turn",
            coverage_per_slot
        );
        warn!(
            "                 `--cache-ram full` would take {} intervals and {} states per worker ({:.2} GiB total)",
            full_coverage.intervals,
            full_coverage.states,
            size::gib(full_coverage.bytes(bytes_per_interval, bytes_per_state) * workers),
        );
    }
    if !decisions && arena.intervals.min(arena.states) < sequences {
        // The engine keeps one slot per concurrent sequence free before it
        // will publish anything, so below that line it publishes nothing at
        // all — and whichever sequence loses the race for the remaining slots
        // stops retaining for the rest of its life.
        warn!(
            "                 fewer snapshots than the {} concurrent sequences per worker — \
             nothing will be shared, and retention will switch off for whichever sequence \
             loses the race",
            args.slots_per_worker
        );
    }

    let model_path = args.model;
    info!("\nloading           {}", model_path.display());
    let serving = ServingConfig {
        prefill_chunk: args.prefill_chunk,
        snapshot_slots: arena,
        speculation,
        dflash_gguf: args.spec_dflash.clone(),
        draft_n_min: args.spec_draft_n_min as usize,
        draft_p_min: args.spec_draft_p_min,
        mmproj: args.mmproj.clone(),
        // The runtime's encode buffers are sized in pre-merge patches; the
        // serving ceiling is in post-merge tokens.
        max_image_patches: vision_config.as_ref().map_or(0, |c| {
            args.image_max_tokens as usize * c.merge_factor() as usize
        }),
        decision_max_positions: args.decision_max_tokens as usize,
    };
    if let Err((worker, failure)) = engine.bind_devices(&model_path, model, serving) {
        error!("worker {worker} failed to load: {failure}");
        return std::process::ExitCode::FAILURE;
    }
    let tokenizer = match tokenizer::from_gguf(&model_path) {
        Ok(tokenizer) => tokenizer,
        Err(failure) => {
            error!("tokenizer        FAIL — {failure}");
            return std::process::ExitCode::FAILURE;
        }
    };
    // The byte spelling of every token, for grammar-constrained tool calls.
    // Built once here rather than per request: it is the same table for
    // every caller, and building it walks the whole vocabulary.
    let grammar_vocab = match tokenizer::pieces_from_gguf(&model_path) {
        Ok((pieces, eog)) => std::sync::Arc::new(llmcuda_grammar::Vocab::new(&pieces, &eog)),
        Err(failure) => {
            error!("tool grammar     FAIL — {failure}");
            return std::process::ExitCode::FAILURE;
        }
    };
    // The model's own template renders every prompt, as llama.cpp does by
    // default. Read here, so a template this engine cannot use is known at
    // startup rather than on the first chat request.
    //
    // What happens when it cannot be used depends on who asked. `--jinja` on
    // the command line is a requirement, as it is for the architectures this
    // server has no hand-written markup for, and an unusable template fails
    // the process. On the default it is a preference: the hand-written ChatML
    // serves instead, and the reason is said out loud rather than left to be
    // inferred from the output.
    let jinja_required = args.jinja || is_k2 || is_inkling;
    let chat_template = if args.no_jinja {
        None
    } else {
        let required = jinja_required;
        match tokenizer::chat_template_from_gguf(&model_path) {
            Ok(Some(template)) => Some(template),
            Ok(None) if required => {
                let why = if args.jinja {
                    "--jinja given"
                } else {
                    "this architecture is served only through its own template"
                };
                error!("{why}, but the model file has no `tokenizer.chat_template`");
                return std::process::ExitCode::FAILURE;
            }
            Ok(None) => {
                warn!(
                    "model file has no `tokenizer.chat_template` — rendering prompts with the \
                     built-in ChatML instead (pass --no-jinja to silence this)"
                );
                None
            }
            Err(failure) if required => {
                error!("chat template    FAIL — {failure}");
                return std::process::ExitCode::FAILURE;
            }
            Err(failure) => {
                warn!(
                    "could not read `tokenizer.chat_template` ({failure}) — rendering prompts \
                     with the built-in ChatML instead"
                );
                None
            }
        }
    };
    let address = format!("{}:{}", args.host, args.port);
    let runtime = match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime,
        Err(failure) => {
            error!("runtime          FAIL — {failure}");
            return std::process::ExitCode::FAILURE;
        }
    };
    let server = http::ServerConfig {
        api_key: args.api_key,
        mcp_config: args.mcp_servers_config,
        model: served_name,
        default_max_tokens: args.max_tokens,
        default_reasoning: !args.no_reasoning,
        sampling_defaults: http::SamplingDefaults {
            temperature: args.temperature,
            top_p: args.top_p,
            min_p: args.min_p,
            top_k: args.top_k,
        },
        vision: vision_config.map(|config| http::VisionServingConfig {
            config,
            max_tokens: args.image_max_tokens,
        }),
        grammar_vocab,
        chat_template,
        jinja_required,
        decisions,
        decision_max_length: args.decision_max_tokens as usize,
    };
    match runtime.block_on(http::serve(engine, tokenizer, &address, server)) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(failure) => {
            error!("server           FAIL — {failure}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(spec: SpecType) -> Args {
        Args::parse_from([
            "--spec-type",
            match spec {
                SpecType::None => "none",
                SpecType::Ngram => "ngram",
                SpecType::NgramSimple => "ngram-simple",
                SpecType::NgramMod => "ngram-mod",
                SpecType::NgramMapK => "ngram-map-k",
                SpecType::NgramMapK4v => "ngram-map-k4v",
                SpecType::DraftMtp => "draft-mtp",
                SpecType::SpecDflash => "spec-dflash",
            },
        ])
    }

    #[test]
    fn an_empty_variable_reads_as_unset_except_the_api_key() {
        let blank = |name: &OsStr| {
            ["LLMCUDA_MMPROJ", "LLMCUDA_TEMP", "LLMCUDA_API_KEY"]
                .iter()
                .any(|blanked| name == *blanked)
                .then(OsString::new)
        };
        let command = unset_empty_env(Args::command(), blank);
        let env = |id: &str| {
            command
                .get_arguments()
                .find(|arg| arg.get_id() == id)
                .and_then(|arg| arg.get_env())
                .map(|name| name.to_owned())
        };
        assert_eq!(env("mmproj"), None);
        assert_eq!(env("temperature"), None);
        assert_eq!(env("api_key"), Some("LLMCUDA_API_KEY".into()));
        assert_eq!(env("spec_dflash"), Some("LLMCUDA_DFLASH".into()));
    }

    #[test]
    fn an_inverted_ngram_window_is_refused() {
        let mut inverted = args(SpecType::Ngram);
        inverted.spec_ngram_min = 5;
        inverted.spec_ngram_max = 3;
        assert!(resolve_speculation(&inverted).is_err());

        inverted.spec_ngram_min = 0;
        inverted.spec_ngram_max = 4;
        assert!(resolve_speculation(&inverted).is_err());
    }

    #[test]
    fn an_ngram_window_longer_than_the_context_is_refused() {
        // It could never match, and `NgramConfig` would reject it further
        // down with a message that does not name the flag.
        let mut wide = args(SpecType::Ngram);
        wide.spec_ngram_max = wide.total_context as usize;
        assert!(resolve_speculation(&wide).is_err());
    }

    #[test]
    fn the_ngram_variant_flags_enforce_llama_cpp_ranges() {
        let mut bad = args(SpecType::NgramSimple);
        bad.spec_ngram_simple_size_n = 0;
        assert!(resolve_speculation(&bad).is_err());
        let mut bad = args(SpecType::NgramSimple);
        bad.spec_ngram_simple_size_m = 1025;
        assert!(resolve_speculation(&bad).is_err());
        let mut bad = args(SpecType::NgramMod);
        bad.spec_ngram_mod_n_match = 0;
        assert!(resolve_speculation(&bad).is_err());
        let mut bad = args(SpecType::NgramMod);
        bad.spec_ngram_mod_n_min = 1025;
        assert!(resolve_speculation(&bad).is_err());
        let mut bad = args(SpecType::NgramMod);
        bad.spec_ngram_mod_n_max = 0;
        assert!(resolve_speculation(&bad).is_err());
        let mut bad = args(SpecType::NgramMapK);
        bad.spec_ngram_map_k_min_hits = 0;
        assert!(resolve_speculation(&bad).is_err());
        let mut bad = args(SpecType::NgramMapK4v);
        bad.spec_ngram_map_k4v_size_n = 2000;
        assert!(resolve_speculation(&bad).is_err());
    }

    #[test]
    fn mtp_needs_both_the_cli_flag_and_available_tensors() {
        for available in [false, true] {
            for requested in [false, true] {
                let mut options = args(if requested {
                    SpecType::DraftMtp
                } else {
                    SpecType::None
                });
                gate_mtp(&mut options, available);
                let (drafts, mode) = resolve_speculation(&options).unwrap();
                if requested && available {
                    assert_eq!(mode, Speculation::Mtp);
                    assert!(drafts > 0);
                } else {
                    assert_eq!(mode, Speculation::None);
                    assert_eq!(drafts, 0);
                }
            }
        }
        let mut options = args(SpecType::Ngram);
        gate_mtp(&mut options, false);
        assert_eq!(
            resolve_speculation(&options),
            resolve_speculation(&args(SpecType::Ngram))
        );
    }

    #[test]
    fn draft_mtp_resolves_to_the_mtp_speculation() {
        let (drafts, speculation) =
            resolve_speculation(&args(SpecType::DraftMtp)).expect("draft-mtp serves");
        assert_eq!(speculation, Speculation::Mtp);
        assert_eq!(
            drafts,
            llmcuda_sched::config::DEFAULT_DRAFT_TOKENS_PER_STEP,
            "the draft count must come from --spec-draft-n-max's default",
        );

        let mut zero = args(SpecType::DraftMtp);
        zero.spec_draft_n_max = 0;
        assert!(resolve_speculation(&zero).is_err());
    }
}
