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

mod checks;
mod http;
mod startup;
mod tokenizer;

use llmcuda_cache::config::CacheConfig;
use llmcuda_engine::models::VramPlan;
use llmcuda_engine::{
    DeviceId, Engine, RouterConfig, ServingConfig, SnapshotArenaSize, backends,
    snapshot_bytes_per_interval, snapshot_bytes_per_state,
};
use llmcuda_model::{PrefixReuse, budget, verify};
use llmcuda_sched::config::SchedulerConfig;
use llmcuda_server::cli::SpecType;
use llmcuda_server::size;
use startup::{
    Model, checkpoints_for, default_arena, expand_two_letter_shorts, gate_mtp,
    host_available_bytes, parse_args, read_model, report_checkpoints, resolve_speculation,
    serving_options,
};
use tracing::{error, info, warn};

/// `--token-budget` when it is not given, for every model but a decision one.
const DEFAULT_TOKEN_BUDGET: u32 = 4096;

fn main() -> std::process::ExitCode {
    let rest = llmcuda_log::init_from_args();
    let mut args = parse_args(expand_two_letter_shorts(rest));

    info!("llmcuda preflight\n");

    let backend = args.backend.unwrap_or_else(backends::preferred);
    if !backends::compiled().contains(&backend.flag()) {
        error!(
            "backend          FAIL — --backend {}: this build has {}",
            backend.flag(),
            backends::compiled().join(", ")
        );
        return std::process::ExitCode::FAILURE;
    }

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
    let Model {
        spec,
        features,
        config: mut model,
        name: file_name,
        has_mtp,
        weight_bytes,
    } = match read_model(&args.model, backend) {
        Ok(model) => model,
        Err(e) => {
            error!("model            FAIL — {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    if let Some(refusal) = checks::refusal(&args, &model, &features, backend) {
        error!("{:<16} FAIL — {}", refusal.section, refusal.why);
        return std::process::ExitCode::FAILURE;
    }
    let decisions = features.decisions;
    gate_mtp(&mut args, has_mtp);
    let (draft_tokens, speculation) = match resolve_speculation(&args) {
        Ok(resolved) => resolved,
        Err(failure) => {
            error!("speculation      FAIL — {failure}");
            return std::process::ExitCode::FAILURE;
        }
    };
    // The serving choices the model keeps among its settings, the KV formats
    // first: page bytes, the VRAM budget, snapshot sizes and every worker's
    // cache all follow `model.kv_cache`.
    let options = serving_options(&args, backend, speculation);
    model.kv_cache = options.kv_cache;
    let mut notes = Vec::new();
    if let Err(why) = spec.configure(&mut model, &options, &mut notes) {
        error!("model            FAIL — {}: {why}", model.architecture);
        return std::process::ExitCode::FAILURE;
    }
    for note in &notes {
        info!("{note}");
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
            spec.image_input(backend, &file, &model)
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
    //    block-aligned; the two page sizes are never unified.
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
    if !backends::driver_available(backend) {
        warn!("devices          SKIPPED — no {backend} driver on this host");
        warn!("\nPreflight incomplete: host-side configuration is valid, but the");
        info!("device fleet was not checked. This is not a passing preflight.");
        return std::process::ExitCode::FAILURE;
    }

    let devices = match backends::cards(backend) {
        Ok(cards) => cards,
        Err(e) => {
            error!("devices          FAIL — {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    info!(
        "devices          {} × {} ({})",
        devices.len(),
        devices[0].name,
        devices[0].summary
    );

    // 5. VRAM budget, against this card's measured memory.
    let mut plan = VramPlan {
        budget: budget::vram_budget(
            &model,
            u64::from(args.total_context),
            args.slots_per_worker,
            weight_bytes,
        ),
        notes: Vec::new(),
        vision_noted: false,
    };
    if let Err(e) = spec.plan_vram(&model, &options, &mut plan) {
        error!("vram             FAIL — {e}");
        return std::process::ExitCode::FAILURE;
    }
    for note in &plan.notes {
        info!("{note}");
    }
    let vram = plan.budget;
    let usable = devices[0].total_memory;
    let headroom = vram.headroom_bytes(usable);
    info!(
        "\nvram             {:.2} GiB of {:.2} GiB measured — {:.2} GiB headroom",
        size::gib(vram.total_bytes()),
        size::gib(usable),
        headroom as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    if plan.vision_noted {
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
    let ids: Vec<DeviceId> = devices.iter().map(|card| card.id).collect();
    let engine = Engine::new(
        &ids,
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
        _ if features.reuse == PrefixReuse::None => SnapshotArenaSize::NONE,
        // Such a model publishes no snapshots: it keeps its sequences on the
        // device and checkpoints of what their caches do not hold here,
        // which is all the arena's states are to it.
        _ if features.reuse == PrefixReuse::Checkpoints => SnapshotArenaSize {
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
    if features.reuse == PrefixReuse::Checkpoints {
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
        max_image_patches: vision_config.as_ref().map_or(0, |images| {
            args.image_max_tokens as usize * (images.merge() * images.merge()) as usize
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
    let jinja_required = args.jinja || features.needs_template;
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
        vision: vision_config.map(|images| http::VisionServingConfig {
            images: images.into(),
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
