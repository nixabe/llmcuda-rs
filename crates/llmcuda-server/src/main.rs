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
mod tokenizer;

use clap::{CommandFactory, FromArgMatches};
use llmcuda_cache::config::CacheConfig;
use llmcuda_cuda::{check_gate, device};
use llmcuda_engine::{
    DEFAULT_SNAPSHOT_SLOTS_PER_WORKER, Engine, RouterConfig, ServingConfig, SnapshotArenaSize,
    Speculation, snapshot_bytes_per_interval, snapshot_bytes_per_state,
};
use llmcuda_model::budget;
use llmcuda_model::{KvCacheType, KvCacheTypes, ModelConfig, verify};
use llmcuda_sched::config::SchedulerConfig;
use llmcuda_server::cli::{Args, EngramHome, SpecType};
use llmcuda_server::size;
use std::ffi::{OsStr, OsString};
use tracing::{error, info, warn};

/// `--token-budget` when it is not given, for every model but a decision one.
const DEFAULT_TOKEN_BUDGET: u32 = 4096;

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
#[cfg(not(windows))]
fn host_available_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    meminfo.lines().find_map(|line| {
        let rest = line.strip_prefix("MemAvailable:")?;
        let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
        Some(kib * 1024)
    })
}

/// Available physical memory from `GlobalMemoryStatusEx`, in bytes.
///
/// Windows' counterpart of `MemAvailable`: free pages plus the standby list,
/// which is where the page cache holding the weights lives.
#[cfg(windows)]
fn host_available_bytes() -> Option<u64> {
    /// `MEMORYSTATUSEX`.
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatus {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatus) -> i32;
    }
    let mut status = MemoryStatus {
        length: size_of::<MemoryStatus>() as u32,
        ..MemoryStatus::default()
    };
    // SAFETY: `status` is a `MEMORYSTATUSEX` with `dwLength` set, which is
    // all the call requires; it writes only within that struct.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    ok.then_some(status.avail_phys)
}

/// The arena when no `--cache-ram` is given: full coverage, bounded by a
/// share of what the host can spare, and never fewer bytes than
/// [`DEFAULT_SNAPSHOT_SLOTS_PER_WORKER`] pairs of an interval and a state per
/// worker — which is also what it gets when the host's memory cannot be read.
///
/// The floor is a byte count split as an explicit budget is, not 24 of each.
/// One state per interval is right where a state is the smaller half (a
/// `qwen35moe` state is 62.8 MiB against a 40 MiB interval), but an
/// `inkling2_loop` state is 195.7 MiB against 64: 24 of each spent three
/// quarters of the floor on states one slot never uses and covered 49,152
/// positions, where the same bytes split eight states to the rest cover
/// about 147,000. For three slots of `qwen35moe` the two are identical.
fn default_arena(
    available: Option<u64>,
    workers: u64,
    sequences: usize,
    bytes_per_interval: usize,
    bytes_per_state: usize,
    full_coverage: SnapshotArenaSize,
) -> SnapshotArenaSize {
    let floor = SnapshotArenaSize::dense(DEFAULT_SNAPSHOT_SLOTS_PER_WORKER)
        .bytes(bytes_per_interval, bytes_per_state)
        * workers;
    let budget = available.map_or(floor, |bytes| (bytes / DEFAULT_CACHE_RAM_SHARE).max(floor));
    SnapshotArenaSize::for_budget(
        budget / workers,
        sequences,
        bytes_per_interval,
        bytes_per_state,
    )
    .at_most(full_coverage)
}

/// How many checkpoints of a `qwen4exp` sequence's recurrent state a worker
/// keeps in host memory: what `--cache-ram` buys at `bytes_each`, or without
/// one a share of what the host can spare, and never more than `full`, one
/// for every retention boundary of every slot.
fn checkpoints_for(
    cache_ram: Option<u64>,
    available: Option<u64>,
    workers: u64,
    bytes_each: usize,
    full: usize,
) -> usize {
    let budget = match cache_ram {
        Some(size::FULL_COVERAGE) => return full,
        Some(budget) => budget,
        None => available.map_or(0, |bytes| bytes / DEFAULT_CACHE_RAM_SHARE),
    };
    let bought = budget / workers.max(1) / (bytes_each.max(1) as u64);
    full.min(usize::try_from(bought).unwrap_or(usize::MAX))
}

/// The preflight's account of `qwen4exp`'s prefix reuse: what the budget
/// bought, and how far apart that leaves the places a request can resume.
fn report_checkpoints(
    checkpoints: usize,
    sequences: usize,
    workers: u64,
    bytes_each: usize,
    per_slot_context: usize,
    retention_interval: usize,
) {
    let mib = bytes_each as f64 / (1024.0 * 1024.0);
    info!(
        "
cache ram        {:.2} GiB — per worker, {} checkpoints of a sequence's recurrent state at {:.2} MiB",
        size::gib(checkpoints as u64 * bytes_each as u64 * workers),
        checkpoints,
        mib,
    );
    if checkpoints == 0 {
        warn!("                 no checkpoints kept — every request prefills its whole prompt");
        return;
    }
    info!(
        "                 a sequence that ends stays on the device, and a request that begins as it did resumes at its last checkpoint"
    );
    let per_slot = (checkpoints / sequences.max(1)).max(1);
    let boundaries = per_slot_context.div_ceil(retention_interval.max(1));
    if per_slot >= boundaries {
        info!(
            "                 one every {} tokens, at any depth of a slot's {}",
            retention_interval, per_slot_context,
        );
    } else {
        // A sequence that outgrows its checkpoints keeps its newest and
        // thins the rest to twice their spacing, as often as it must.
        warn!(
            "                 {} a slot for the {} boundaries of its {} tokens — one every {} tokens to a depth of {}, further apart beyond it; the newest is always kept",
            per_slot,
            boundaries,
            per_slot_context,
            retention_interval,
            per_slot * retention_interval,
        );
    }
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
#[cfg(feature = "qwen")]
fn decision_head_bytes(file: &llmcuda_gguf::GgufFile, config: &ModelConfig) -> u64 {
    if !config.has::<llmcuda_model::DecisionConfig>() {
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
    if config.has::<llmcuda_model::InklingConfig>() {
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
    qwen_model_config(path, &file, config)
}

/// [`model_config_for`] for every architecture but `inkling2_loop`, in a
/// build without the engine that serves them.
#[cfg(not(feature = "qwen"))]
fn qwen_model_config(
    path: &std::path::Path,
    file: &llmcuda_gguf::GgufFile,
    config: ModelConfig,
) -> Result<(ModelConfig, Option<String>, bool, u64), String> {
    // `qwen4exp` on the HIP engine, which uploads the file's tensors as the
    // file stores them. The MTP block is left out here and counted with
    // `--spec-type draft-mtp`, which loads it. The token embedding stays in
    // the file mapping; the n-gram table's share is taken off later, with the
    // rest of where it is held.
    if config.has::<llmcuda_model::Qwen4Config>() {
        let mtp = format!("blk.{}.", config.num_layers);
        let mtp_available = file
            .tensor_bytes(&format!("{mtp}nextn.eh_proj.weight"))
            .is_some();
        let weights_bytes = file
            .tensors()
            .iter()
            .filter(|t| !t.name.starts_with(&mtp) && t.name != "token_embd.weight")
            .map(|t| t.n_bytes)
            .sum();
        return Ok((
            config,
            file.get_str("general.name").map(str::to_owned),
            mtp_available,
            weights_bytes,
        ));
    }
    // `muse-glimmer` on the HIP engine, which uploads every tensor as the
    // file stores it but the token embedding, read from the file mapping.
    if config.has::<llmcuda_model::MuseConfig>() {
        let weights_bytes = file
            .tensors()
            .iter()
            .filter(|t| t.name != "token_embd.weight")
            .map(|t| t.n_bytes)
            .sum();
        return Ok((
            config,
            file.get_str("general.name").map(str::to_owned),
            false,
            weights_bytes,
        ));
    }
    Err(format!(
        "{}: this build of the server serves inkling2_loop, qwen4exp and muse-glimmer only, and \
         the model is `{}`",
        path.display(),
        config.architecture
    ))
}

/// [`model_config_for`] for every architecture but `inkling2_loop`.
#[cfg(feature = "qwen")]
fn qwen_model_config(
    path: &std::path::Path,
    file: &llmcuda_gguf::GgufFile,
    config: ModelConfig,
) -> Result<(ModelConfig, Option<String>, bool, u64), String> {
    // `muse-glimmer` has its own loader and no entry in the serving schema.
    // It uploads every tensor as the file stores it, the four input
    // projections of a layer stacked into one matrix: the file's tensors.
    if config.has::<llmcuda_model::MuseConfig>() {
        let weights_bytes = file.tensors().iter().map(|t| t.n_bytes).sum();
        return Ok((
            config,
            file.get_str("general.name").map(str::to_owned),
            false,
            weights_bytes,
        ));
    }
    let mtp_available = config.mtp_available(file);
    // Resident weights from the file's own tensor directory: a single
    // constant per architecture would over-reserve a small file and
    // under-reserve a larger one.
    let schema = llmcuda_model::WeightSchema::new(&config);
    let directory = schema
        .resolve(file)
        .map_err(|e| format!("{}: {e:?}", path.display()))?;
    let weights_bytes = if config.has::<llmcuda_model::K2Config>() {
        llmcuda_engine::DeviceWeights::k2_required_bytes(&directory)
    } else {
        llmcuda_engine::DeviceWeights::required_bytes(&directory)
    } + decision_head_bytes(file, &config);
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
/// 256 rows, 684 at 512, 2,124 at 2,048), less the tenth of a MiB a row
/// (ten planes of the hidden width and one of the heads', in fp32) that a
/// pass has since shared between stages; a decode step takes 20 MiB, and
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
        scratch: (172 + pass_rows - pass_rows / 10 + 20 * steps) * MIB,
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
    let is_k2 = model.has::<llmcuda_model::K2Config>();
    let decisions = model.has::<llmcuda_model::DecisionConfig>();
    if decisions && args.decision_max_tokens == 0 {
        error!("--decision-max-tokens must be positive");
        return std::process::ExitCode::FAILURE;
    }
    let is_inkling = model.has::<llmcuda_model::InklingConfig>();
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
    let is_muse = model.has::<llmcuda_model::MuseConfig>();
    if is_muse {
        // What its runtime does not do is refused here, by flag, rather
        // than at the first request.
        let refusal = if args.no_jinja {
            Some("its chat format is its own template; --no-jinja is unsupported")
        } else if !matches!(args.spec_type, SpecType::None | SpecType::SpecDflash) {
            Some("it drafts only with a DFlash2 drafter; use --spec-type spec-dflash or none")
        } else {
            None
        };
        if let Some(why) = refusal {
            error!("model            FAIL — muse-glimmer: {why}");
            return std::process::ExitCode::FAILURE;
        }
    }
    if let Some(m) = model.get_mut::<llmcuda_model::MuseConfig>() {
        m.vision_on_demand = args.mmproj_on_demand;
    }
    if args.spec_dflash_batched && !(is_muse && matches!(args.spec_type, SpecType::SpecDflash)) {
        error!(
            "speculation      FAIL — --spec-dflash-batched is muse-glimmer's, with --spec-type \
             spec-dflash"
        );
        return std::process::ExitCode::FAILURE;
    }
    let is_qwen4 = model.has::<llmcuda_model::Qwen4Config>();
    if let Some(q4) = model.get_mut::<llmcuda_model::Qwen4Config>() {
        // What its runtime does not do is refused here, by flag, rather
        // than at the first request.
        let refusal = match args.spec_type {
            SpecType::None | SpecType::DraftMtp => None,
            // The DFlash2 drafter is the HIP forward's.
            SpecType::SpecDflash if !cfg!(feature = "qwen") => None,
            SpecType::SpecDflash => Some(
                "its DFlash2 drafter runs in the HIP build only; this one drafts with the \
                 MTP block (--spec-type draft-mtp)"
                    .to_owned(),
            ),
            _ => Some(
                "it drafts with its own MTP block or a DFlash2 drafter; use --spec-type \
                 draft-mtp, spec-dflash or none"
                    .to_owned(),
            ),
        };
        if let Some(why) = refusal {
            error!("model            FAIL — qwen4exp: {why}");
            return std::process::ExitCode::FAILURE;
        }
        q4.vision_on_demand = args.mmproj_on_demand;
        q4.engram_store = match args.engram {
            EngramHome::Device => llmcuda_model::EngramStore::Device,
            EngramHome::Host => llmcuda_model::EngramStore::Host,
            EngramHome::Mapped => llmcuda_model::EngramStore::Mapped,
            EngramHome::MappedPreload => llmcuda_model::EngramStore::MappedPreload,
        };
        if let Some(path) = &args.engram_table {
            let refusal = if cfg!(feature = "qwen") {
                Some("this build reads the n-gram table from the model file only".to_owned())
            } else {
                match llmcuda_gguf::GgufFile::open(path) {
                    Err(e) => Some(format!("{}: {e}", path.display())),
                    Ok(file) => {
                        let info =
                            file.tensor("per_layer_token_embd.weight")
                                .or(match file.tensors() {
                                    [only] => Some(only),
                                    _ => None,
                                });
                        let want = q4.engram.map(|e| [u64::from(e.row_dim), e.table_rows]);
                        match (info, want) {
                            (_, None) => Some("the model has no n-gram table to replace".into()),
                            (None, _) => Some(format!("{} holds no n-gram table", path.display())),
                            (Some(i), Some(w)) if i.dims[..] != w[..] => Some(format!(
                                "{}'s table is {:?}, the model's {w:?}",
                                path.display(),
                                i.dims
                            )),
                            (Some(i), Some(_)) => {
                                info!(
                                    "engram table     {} ({}, in place of the model's)",
                                    path.display(),
                                    i.ggml_type.name()
                                );
                                None
                            }
                        }
                    }
                }
            };
            if let Some(why) = refusal {
                error!("model            FAIL — --engram-table: {why}");
                return std::process::ExitCode::FAILURE;
            }
        }
    } else if args.engram_table.is_some() {
        error!(
            "model            FAIL — --engram-table replaces the n-gram table of a qwen4exp model; \
             {} has none",
            model.architecture
        );
        return std::process::ExitCode::FAILURE;
    } else if args.engram != EngramHome::Host {
        error!(
            "model            FAIL — --engram places the n-gram table of a qwen4exp model; \
             {} has none",
            model.architecture
        );
        return std::process::ExitCode::FAILURE;
    }
    if args.host_expert_layers > 0 {
        let why = if !model.has::<llmcuda_model::Qwen4Config>() {
            Some(format!(
                "a qwen4exp model's routed experts; {} is not one",
                model.architecture
            ))
        } else if cfg!(feature = "qwen") {
            Some("the HIP build's; this one holds every routed expert on the device".to_owned())
        } else if args.host_expert_layers > model.num_layers {
            Some(format!("the model has {} layers", model.num_layers))
        } else {
            None
        };
        if let Some(why) = why {
            error!(
                "model            FAIL — --host-expert-layers {} places {why}",
                args.host_expert_layers
            );
            return std::process::ExitCode::FAILURE;
        }
        let cache = args.host_expert_cache;
        let experts = model.moe().map_or(0, |moe| moe.num_experts);
        if cache != 0 && (!cache.is_multiple_of(32) || cache > experts.min(256)) {
            error!(
                "model            FAIL — --host-expert-cache {cache}: 0, or a multiple of 32 \
                 up to {}",
                experts.min(256) / 32 * 32
            );
            return std::process::ExitCode::FAILURE;
        }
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
            } else if model.has::<llmcuda_model::MuseConfig>() {
                llmcuda_model::MuseVisionConfig::from_gguf(&file, &model)
                    .map(http::VisionTower::Muse)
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
    if let Some(k) = model.get_mut::<llmcuda_model::InklingConfig>() {
        k.serving_pass_rows = u32::try_from(args.prefill_chunk)
            .unwrap_or(u32::MAX)
            .clamp(1, k.serving_pass_rows);
        k.host_embeddings = args.host_embeddings;
        k.draft_context = args.ctx_size_draft;
        k.vision_on_demand = args.mmproj_on_demand;
        k.sliding_q8 = args.cache_type_swa == KvCacheType::Q8_0;
    } else if args.cache_type_swa != KvCacheType::F16 {
        error!(
            "cache            FAIL — --cache-type-swa {}: ring caches are inkling2_loop's; {} has \
             no sliding-window layers",
            args.cache_type_swa, model.architecture
        );
        return std::process::ExitCode::FAILURE;
    } else if args.mmproj_on_demand && !is_qwen4 && !(is_muse && cfg!(feature = "qwen")) {
        error!(
            "model            FAIL — --mmproj-on-demand is implemented for inkling2_loop, \
             qwen4exp and (in the CUDA build) muse-glimmer only; {} keeps its vision tower on \
             the device here",
            model.architecture
        );
        return std::process::ExitCode::FAILURE;
    } else if args.host_embeddings {
        error!(
            "model            FAIL — --host-embeddings is implemented for inkling2_loop only; \
             {} keeps its embedding table on the device",
            model.architecture
        );
        return std::process::ExitCode::FAILURE;
    }
    // qwen4exp's and muse-glimmer's q8_0 caches are the HIP forwards'; the
    // CUDA ones read f16.
    let hip_q8 = (model.has::<llmcuda_model::Qwen4Config>() || is_muse) && !cfg!(feature = "qwen");
    if model.kv_cache.is_quantized()
        && !is_k2
        && !model.has::<llmcuda_model::InklingConfig>()
        && !hip_q8
    {
        error!(
            "cache            FAIL — --cache-type-k {} --cache-type-v {}: a q8_0 KV cache is \
             implemented for k2-horizon, inkling2_loop and (in the HIP build) qwen4exp and \
             muse-glimmer only; {} reads its cache as f16 here",
            args.cache_type_k, args.cache_type_v, model.architecture
        );
        return std::process::ExitCode::FAILURE;
    }
    if (model.has::<llmcuda_model::InklingConfig>()
        || model.has::<llmcuda_model::Qwen4Config>()
        || is_muse)
        && args.cache_type_k != args.cache_type_v
    {
        error!(
            "cache            FAIL — --cache-type-k {} --cache-type-v {}: {} takes the two \
             together, both f16 or both q8_0",
            args.cache_type_k, args.cache_type_v, model.architecture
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
        "devices          {} × {} ({})",
        devices.len(),
        devices[0].name,
        devices[0].fleet_summary()
    );

    // 5. VRAM budget, against this card's measured memory.
    let mut vram = budget::vram_budget(
        &model,
        u64::from(args.total_context),
        args.slots_per_worker,
        weights_bytes,
    );
    if let Some(k) = model.get::<llmcuda_model::InklingConfig>().copied() {
        match inkling_budget(&args, &model, k, matches!(speculation, Speculation::DFlash)) {
            Ok(budget) => budget.apply(&mut vram),
            Err(e) => {
                error!("vram             FAIL — {e}");
                return std::process::ExitCode::FAILURE;
            }
        }
    }
    // muse-glimmer on the HIP engine: its pass's scratch as the forward
    // allocates it, for the pieces it is built for, in place of the generic
    // allowance (which is the Qwen-family engine's, and unmeasured).
    #[cfg(not(feature = "qwen"))]
    if is_muse {
        let width = args
            .prefill_chunk
            .min(llmcuda_model::MuseConfig::SERVING_PASS_ROWS as usize);
        // Batched drafting verifies every sequence's block in one pass of
        // sixteen rows.
        let rows = if args.spec_dflash_batched && matches!(args.spec_type, SpecType::SpecDflash) {
            llmcuda_engine::muse::MAX_VERIFY_ROWS
        } else {
            llmcuda_engine::muse::MAX_BATCHED_DECODES
        };
        let scratch = llmcuda_engine::muse::MusePass::scratch_bytes(&model, width, rows);
        vram.compute_buffer_bytes = scratch;
        info!(
            "\npass             {:.2} GiB of scratch, prefill pieces of {width} rows",
            size::gib(scratch)
        );
        // Its vision tower: the projector's matrices as the file holds them
        // (the position table stays on the host), and the scratch of an
        // image of `--image-max-tokens` rows.
        if let Some(path) = &args.mmproj {
            let tower = match llmcuda_gguf::GgufFile::open(path)
                .map_err(|e| e.to_string())
                .and_then(|file| {
                    llmcuda_kernels::muse_vision::raster::MuseVisionConfig::from_gguf(&file)
                }) {
                Ok(tower) => tower,
                Err(e) => {
                    error!("vision           FAIL — {e}");
                    return std::process::ExitCode::FAILURE;
                }
            };
            let weights = std::fs::metadata(path).map_or(0, |m| m.len());
            let patches = args.image_max_tokens as usize * 4;
            let scratch = llmcuda_engine::muse::vision::scratch_bytes(&tower, patches);
            vram.weights_bytes += weights;
            vram.compute_buffer_bytes += scratch;
            info!(
                "vision           {:.2} GiB tower, {:.2} GiB of scratch for images of up to {} \
                 rows ({patches} patches)",
                size::gib(weights),
                size::gib(scratch),
                args.image_max_tokens
            );
        }
    }
    // The HIP build (without `qwen`) holds a `device` table in host memory:
    // its card has no room for it.
    let engram_store = model
        .get::<llmcuda_model::Qwen4Config>()
        .copied()
        .map(|q4| q4.engram_store);
    let off_device = match engram_store {
        Some(llmcuda_model::EngramStore::Device) => cfg!(not(feature = "qwen")),
        Some(_) => true,
        None => false,
    };
    if off_device {
        let table = llmcuda_gguf::GgufFile::open(args.engram_table.as_ref().unwrap_or(&args.model))
            .ok()
            .and_then(|f| {
                f.tensor_bytes("per_layer_token_embd.weight")
                    .or_else(|| match f.tensors() {
                        [only] => f.tensor_bytes(&only.name),
                        _ => None,
                    })
                    .map(<[u8]>::len)
            })
            .unwrap_or(0) as u64;
        vram.weights_bytes = vram.weights_bytes.saturating_sub(table);
        info!(
            "\nengram           {:.2} GiB n-gram table {}",
            size::gib(table),
            if engram_store == Some(llmcuda_model::EngramStore::MappedPreload) {
                "read through the file mapping, read into the page cache at load"
            } else if engram_store == Some(llmcuda_model::EngramStore::Mapped) {
                "read through the file mapping"
            } else {
                "held in host memory"
            }
        );
    } else if model.has::<llmcuda_model::Qwen4Config>() {
        info!("\nengram           n-gram table held on the device");
    }
    if args.host_expert_layers > 0 {
        // The routed expert stacks of the first N layers, in host memory.
        let host: u64 = llmcuda_gguf::GgufFile::open(&args.model)
            .map(|f| {
                (0..args.host_expert_layers)
                    .flat_map(|l| {
                        ["gate", "up", "down"].map(|m| format!("blk.{l}.ffn_{m}_exps.weight"))
                    })
                    .filter_map(|name| f.tensor_bytes(&name).map(<[u8]>::len))
                    .sum::<usize>() as u64
            })
            .unwrap_or(0);
        // Of which each layer keeps some on the device: a slot an expert.
        let experts = u64::from(model.moe().map_or(1, |moe| moe.num_experts).max(1));
        let cached = host * u64::from(args.host_expert_cache) / experts;
        vram.weights_bytes = vram.weights_bytes.saturating_sub(host) + cached;
        info!(
            "experts          {:.2} GiB of routed experts, layers 0..{}, in host memory",
            size::gib(host),
            args.host_expert_layers
        );
        if cached > 0 {
            info!(
                "                 {:.2} GiB of them cached on the device, {} experts a layer",
                size::gib(cached),
                args.host_expert_cache
            );
        }
    }
    if let Some(q4) = model.get::<llmcuda_model::Qwen4Config>().copied() {
        // The sparse-attention indexer: a key a block and attention layer
        // for every position served, and a score a block for each of the
        // 64 queries chosen for at once, at the deepest slot.
        let blocks = u64::from(args.total_context / q4.sparse_block.max(1));
        let per_slot = blocks / u64::from(args.slots_per_worker.max(1));
        let keys =
            blocks * u64::from(model.num_attention_layers()) * u64::from(q4.indexer_head_dim) * 4;
        let scores = per_slot * 64 * 4;
        vram.compute_buffer_bytes += keys + scores;
        info!(
            "indexer          {:.2} GiB of block keys and score scratch",
            size::gib(keys + scores)
        );
        // The MTP block, loaded to draft with: its weights, one more
        // attention layer's caches, a pass's rows of its input, and a copy
        // of what a sequence carries, held across a window.
        if matches!(speculation, Speculation::Mtp) {
            let prefix = format!("blk.{}.", model.num_layers);
            let block: u64 = llmcuda_gguf::GgufFile::open(&args.model)
                .map(|f| {
                    f.tensors()
                        .iter()
                        .filter(|t| t.name.starts_with(&prefix))
                        .map(|t| t.n_bytes)
                        .sum()
                })
                .unwrap_or(0);
            let layers = u64::from(model.num_attention_layers()).max(1);
            let cache = vram.kv_pool_bytes / layers + keys / layers;
            // The widest pass, each forward's `SERVING_PASS_ROWS`: the
            // CUDA one's 2,048, the HIP one's 512.
            let widest = if cfg!(feature = "qwen") { 2048 } else { 512 };
            let rows = args.prefill_chunk.min(widest) as u64;
            let scratch = rows * 3 * u64::from(model.hidden_size) * u64::from(q4.streams) * 4;
            let held = vram.gdn_state_bytes;
            vram.weights_bytes += block;
            vram.kv_pool_bytes += cache;
            vram.compute_buffer_bytes += scratch + held;
            info!(
                "mtp              {:.2} GiB block, {:.2} GiB of caches, {:.2} GiB of scratch and \
                 held state",
                size::gib(block),
                size::gib(cache),
                size::gib(scratch + held)
            );
        }
        // A DFlash2 drafter in its place: its weights but the selector's two
        // tables, which are read from the file's mapping, and a window of
        // keys and values a layer for each sequence.
        if let (Speculation::DFlash, Some(path)) = (speculation, &args.spec_dflash) {
            let shape = llmcuda_gguf::GgufFile::open(path)
                .map_err(|e| e.to_string())
                .and_then(|f| {
                    let shape = llmcuda_model::Dflash2Config::from_gguf(&f, &model)
                        .map_err(|e| e.to_string())?;
                    let weights: u64 = f
                        .tensors()
                        .iter()
                        .filter(|t| !t.name.starts_with("selector_predecessor"))
                        .filter(|t| !t.name.starts_with("selector_successor"))
                        .map(|t| t.n_bytes)
                        .sum();
                    Ok((shape, weights))
                });
            let (shape, weights) = match shape {
                Ok(found) => found,
                Err(why) => {
                    error!("speculation      FAIL — {}: {why}", path.display());
                    return std::process::ExitCode::FAILURE;
                }
            };
            let rows = args.prefill_chunk.min(512) as usize;
            let context = u64::from(args.slots_per_worker.max(1)) * shape.context_bytes(rows);
            let features = 4 * rows as u64 * u64::from(model.hidden_size) * 4;
            let held = vram.gdn_state_bytes;
            vram.weights_bytes += weights;
            vram.compute_buffer_bytes += context + features + held;
            info!(
                "dflash2          {:.2} GiB drafter, {:.2} GiB of context windows, feature rows \
                 and held state",
                size::gib(weights),
                size::gib(context + features + held)
            );
        }
        // Its vision tower shares the one card: the projector's weights as
        // the file holds them. Its activations, which `--image-max-tokens`
        // sizes, are not counted.
        if let Some(path) = &args.mmproj {
            let tower = std::fs::metadata(path).map_or(0, |m| m.len());
            if args.mmproj_on_demand {
                info!(
                    "vision           {:.2} GiB tower on the device only while a request's \
                     images are encoded: not counted, and needed as headroom then",
                    size::gib(tower)
                );
            } else {
                vram.weights_bytes += tower;
                info!(
                    "vision           {:.2} GiB tower on the device (its activations not counted)",
                    size::gib(tower)
                );
            }
        }
    }
    // muse-glimmer's DFlash2 drafter: its weights but the selector's two
    // tables, which are read from the file's mapping, a window of keys and
    // values a layer for each sequence, and a prefill piece's tapped rows.
    if let (true, Speculation::DFlash, Some(path)) = (is_muse, speculation, &args.spec_dflash) {
        let shape = llmcuda_gguf::GgufFile::open(path)
            .map_err(|e| e.to_string())
            .and_then(|f| {
                let shape = llmcuda_model::Dflash2Config::from_gguf(&f, &model)
                    .map_err(|e| e.to_string())?;
                let weights: u64 = f
                    .tensors()
                    .iter()
                    .filter(|t| !t.name.starts_with("selector_predecessor"))
                    .filter(|t| !t.name.starts_with("selector_successor"))
                    .map(|t| t.n_bytes)
                    .sum();
                Ok((shape, weights))
            });
        let (shape, weights) = match shape {
            Ok(found) => found,
            Err(why) => {
                error!("speculation      FAIL — {}: {why}", path.display());
                return std::process::ExitCode::FAILURE;
            }
        };
        let rows = args
            .prefill_chunk
            .min(llmcuda_model::MuseConfig::SERVING_PASS_ROWS as usize);
        let context = u64::from(args.slots_per_worker.max(1)) * shape.context_bytes(rows);
        // A row: the CUDA drafter's binary16 copy, features and normed
        // copy; the HIP drafter's features, normed rows and binary16 copy.
        // Then the keys three ways and the values, fp32.
        let per_row = if cfg!(feature = "qwen") { 8 } else { 10 };
        let tapped =
            rows as u64 * (per_row * u64::from(shape.hidden_size) + 16 * u64::from(shape.kv_dim()));
        // Batched, the CUDA trunk's pass holds sixteen rows, not eight: eight
        // more rows of logits and of decode attention's split workspace, at
        // its most (1,024 splits, four to a part, of sixteen heads' outputs
        // and two scalars each, both key-value heads). The HIP pass's is in
        // its scratch, counted at sixteen rows.
        let batched = if args.spec_dflash_batched && cfg!(feature = "qwen") {
            let workspace = 2 * 256 * 16 * (128 + 2) * 4;
            8 * (u64::from(model.vocab_size) * 4 + workspace)
        } else {
            0
        };
        vram.weights_bytes += weights;
        vram.compute_buffer_bytes += context + tapped + batched;
        info!(
            "dflash2          {:.2} GiB drafter, {:.2} GiB of context windows and tapped rows",
            size::gib(weights),
            size::gib(context + tapped)
        );
    }
    // Its perception encoder shares the card as well (the HIP build counted
    // its own above): the projector's weights, which it holds in binary16 at the size the file's BF16 has.
    // Its activations, which `--image-max-tokens` sizes, are not counted.
    if let (true, Some(path)) = (is_muse && cfg!(feature = "qwen"), &args.mmproj) {
        let tower = std::fs::metadata(path).map_or(0, |m| m.len());
        if args.mmproj_on_demand {
            info!(
                "vision           {:.2} GiB encoder on the device only while a request's \
                 images are encoded: not counted, and needed as headroom then",
                size::gib(tower)
            );
        } else {
            vram.weights_bytes += tower;
            info!(
                "vision           {:.2} GiB encoder on the device (its activations not counted)",
                size::gib(tower)
            );
        }
    }
    let usable = devices[0].total_memory;
    let headroom = vram.headroom_bytes(usable);
    info!(
        "\nvram             {:.2} GiB of {:.2} GiB measured — {:.2} GiB headroom",
        size::gib(vram.total_bytes()),
        size::gib(usable),
        headroom as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    if is_qwen4 || is_muse {
        // Counted, or said not to be, above.
    } else if args.mmproj.is_some() {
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
        // qwen4exp publishes no snapshots: it keeps its sequences on the
        // device and checkpoints of their recurrent state here, which is
        // all the arena's states are to it (`qwen4::serve`). muse-glimmer
        // likewise, its sliding layers' last windows in place of recurrent
        // state (`muse::serve`).
        _ if is_qwen4 || is_muse => SnapshotArenaSize {
            intervals: 0,
            states: checkpoints_for(
                args.cache_ram,
                host_available_bytes(),
                workers,
                bytes_per_state,
                sequences * per_slot_context.div_ceil(retention_interval.max(1)),
            ),
        },
        Some(size::FULL_COVERAGE) => full_coverage,
        Some(budget) => for_budget(budget),
        // Default to full coverage, bounded by a share of what the host can
        // spare. A fixed 24 covers only 16K per slot, which is under a single
        // agent turn at this context; scaling with the configuration is what
        // makes the shipped `-c 405504 -s 3` work rather than silently miss.
        None => default_arena(
            host_available_bytes(),
            workers,
            sequences,
            bytes_per_interval,
            bytes_per_state,
            full_coverage,
        ),
    };
    if is_qwen4 || is_muse {
        report_checkpoints(
            arena.states,
            sequences,
            workers,
            bytes_per_state,
            per_slot_context,
            retention_interval,
        );
    } else {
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
    }

    let model_path = args.model;
    info!("\nloading           {}", model_path.display());
    let serving = ServingConfig {
        prefill_chunk: args.prefill_chunk,
        snapshot_slots: arena,
        speculation,
        dflash_gguf: args.spec_dflash.clone(),
        dflash_batched: args.spec_dflash_batched,
        draft_n_min: args.spec_draft_n_min as usize,
        draft_p_min: args.spec_draft_p_min,
        mmproj: args.mmproj.clone(),
        engram_table: args.engram_table.clone(),
        host_expert_layers: args.host_expert_layers as usize,
        host_expert_cache: if args.host_expert_layers > 0 {
            args.host_expert_cache as usize
        } else {
            0
        },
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
    let jinja_required = args.jinja || is_k2 || is_inkling || is_muse;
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
    use clap::Parser;

    const MIB: usize = 1024 * 1024;

    #[test]
    fn a_checkpoint_budget_is_per_worker_and_stops_at_every_boundary() {
        // One slot of 200,000 at a boundary every 2,048: 98 of them.
        let (each, full) = (63 * MIB, 98);
        let gib = |n: u64| n << 30;
        let bought = |ram, workers| checkpoints_for(ram, Some(gib(16)), workers, each, full);
        assert_eq!(bought(Some(gib(2)), 1), 32);
        assert_eq!(bought(Some(gib(2)), 2), 16);
        assert_eq!(
            bought(Some(gib(8)), 1),
            full,
            "no more than there are boundaries"
        );
        assert_eq!(bought(Some(size::FULL_COVERAGE), 3), full);
        assert_eq!(bought(Some(0), 1), 0);
        // No size given: a quarter of what the host can spare, or nothing
        // when that cannot be read.
        assert_eq!(bought(None, 1), 65);
        assert_eq!(checkpoints_for(None, None, 1, each, full), 0);
    }

    #[test]
    fn the_default_arena_floor_is_split_like_a_budget() {
        // inkling2_loop at one slot of 200,000: a state is three intervals.
        let (interval, state) = (64 * MIB, 205_165_568);
        let full = SnapshotArenaSize::covering(98, 1);
        let floor_bytes =
            SnapshotArenaSize::dense(DEFAULT_SNAPSHOT_SLOTS_PER_WORKER).bytes(interval, state);
        for available in [None, Some(floor_bytes)] {
            let arena = default_arena(available, 1, 1, interval, state, full);
            assert_eq!(arena.states, 8);
            assert_eq!(arena.intervals, 72);
            assert!(arena.bytes(interval, state) <= floor_bytes);
        }
        // Enough to spare: full coverage, and no more.
        let arena = default_arena(Some(64 << 30), 1, 1, interval, state, full);
        assert_eq!(arena, full);
    }

    #[test]
    fn the_default_arena_floor_is_unchanged_for_three_qwen_slots() {
        let (interval, state) = (40 * MIB, 65_863_680);
        let full = SnapshotArenaSize::covering(198, 3);
        let arena = default_arena(None, 3, 3, interval, state, full);
        assert_eq!(
            arena,
            SnapshotArenaSize::dense(DEFAULT_SNAPSHOT_SLOTS_PER_WORKER)
        );
    }

    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn host_memory_is_read() {
        assert!(host_available_bytes().is_some_and(|bytes| bytes > 0));
    }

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
