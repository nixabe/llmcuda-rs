//! The checks before anything is loaded, each a line or more of the preflight
//! report. One that fails says why and gives the process's exit code.

use std::process::ExitCode;
use std::time::Duration;

use llmcuda_cache::config::CacheConfig;
use llmcuda_engine::Speculation;
use llmcuda_engine::backends::{self, Card};
use llmcuda_engine::models::images::ImageInput;
use llmcuda_engine::models::{ModelSpec, ServingOptions, VramPlan};
use llmcuda_model::{DeviceBackend, Features, ModelConfig, budget, verify};
use llmcuda_sched::config::SchedulerConfig;
use llmcuda_server::cli::{Args, SpecType};
use llmcuda_server::size;
use tracing::{error, info, warn};

use super::arguments::{gate_mtp, resolve_speculation};
use super::model::{Model, read_model, serving_options};
use crate::checks;

/// `--token-budget` when it is not given, for every model but a decision one.
const DEFAULT_TOKEN_BUDGET: u32 = 4096;

/// What a check that failed gives `main`; it has said why.
pub(crate) type Checked<T> = Result<T, ExitCode>;

/// The model as it will be served.
pub(crate) struct Served {
    pub(crate) spec: &'static dyn ModelSpec,
    pub(crate) features: Features,
    pub(crate) model: ModelConfig,
    pub(crate) options: ServingOptions,
    /// Tokens a decode step may draft, and with what.
    pub(crate) draft_tokens: u32,
    pub(crate) speculation: Speculation,
    pub(crate) weight_bytes: u64,
    /// What `/v1/models` calls it.
    pub(crate) name: String,
}

/// The backend to serve on.
pub(crate) fn backend(args: &Args) -> Checked<DeviceBackend> {
    let backend = args.backend.unwrap_or_else(backends::preferred);
    if !backends::compiled().contains(&backend.flag()) {
        error!(
            "backend          FAIL — --backend {}: this build has {}",
            backend.flag(),
            backends::compiled().join(", ")
        );
        return Err(ExitCode::FAILURE);
    }
    Ok(backend)
}

/// The arguments no model has a say in.
pub(crate) fn arguments(args: &Args) -> Checked<()> {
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
            return Err(ExitCode::FAILURE);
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
        return Err(ExitCode::FAILURE);
    }
    if !(MIN_IMAGE_TOKENS..=MAX_IMAGE_TOKENS).contains(&args.image_max_tokens) {
        error!(
            "vision           FAIL — --image-max-tokens {} must be between {MIN_IMAGE_TOKENS} \
             and {MAX_IMAGE_TOKENS}",
            args.image_max_tokens
        );
        return Err(ExitCode::FAILURE);
    }
    Ok(())
}

/// Read the model and settle how it is served, or refuse what it does not
/// take. An MTP drafter the file lacks is turned off in `args`.
pub(crate) fn model(args: &mut Args, backend: DeviceBackend) -> Checked<Served> {
    // Read rather than assumed, because `qwen35moe` and `qwen35` have the
    // same tensor *names* for the mixer and would otherwise fail deep in the
    // weight resolver with a wall of shape mismatches instead of one line
    // naming the architecture.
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
            return Err(ExitCode::FAILURE);
        }
    };
    if let Some(refusal) = checks::refusal(args, &model, &features, backend) {
        error!("{:<16} FAIL — {}", refusal.section, refusal.why);
        return Err(ExitCode::FAILURE);
    }
    gate_mtp(args, has_mtp);
    let (draft_tokens, speculation) = match resolve_speculation(args) {
        Ok(resolved) => resolved,
        Err(failure) => {
            error!("speculation      FAIL — {failure}");
            return Err(ExitCode::FAILURE);
        }
    };
    // The serving choices the model keeps among its settings, the KV formats
    // first: page bytes, the VRAM budget, snapshot sizes and every worker's
    // cache all follow `model.kv_cache`.
    let options = serving_options(args, backend, speculation);
    model.kv_cache = options.kv_cache;
    let mut notes = Vec::new();
    if let Err(why) = spec.configure(&mut model, &options, &mut notes) {
        error!("model            FAIL — {}: {why}", model.architecture);
        return Err(ExitCode::FAILURE);
    }
    for note in &notes {
        info!("{note}");
    }

    // `--alias`, else what the file calls itself, else the architecture's
    // configuration name.
    let name = args
        .alias
        .clone()
        .or(file_name)
        .unwrap_or_else(|| model.name.to_owned());
    describe(&model)?;
    Ok(Served {
        spec,
        features,
        model,
        options,
        draft_tokens,
        speculation,
        weight_bytes,
        name,
    })
}

/// The model's shape, checked against itself.
fn describe(model: &ModelConfig) -> Checked<()> {
    match verify::check_config(model) {
        Ok(()) => info!(
            "model            {} ({}) — config self-consistent",
            model.name, model.architecture
        ),
        Err(e) => {
            error!("model            FAIL — {e}");
            return Err(ExitCode::FAILURE);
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
    Ok(())
}

/// The image input of the projector given, if one is.
pub(crate) fn projector(
    args: &Args,
    backend: DeviceBackend,
    served: &Served,
) -> Checked<Option<Box<dyn ImageInput>>> {
    match args
        .mmproj
        .as_ref()
        .map(|path| {
            let file = llmcuda_gguf::GgufFile::open(path).map_err(|e| e.to_string())?;
            served.spec.image_input(backend, &file, &served.model)
        })
        .transpose()
    {
        Ok(input) => Ok(input),
        Err(e) => {
            error!("vision           FAIL — {e}");
            Err(ExitCode::FAILURE)
        }
    }
}

/// The cache's geometry. Construction enforces that the retention interval is
/// block-aligned; the two page sizes are never unified.
pub(crate) fn cache(model: &ModelConfig) -> Checked<CacheConfig> {
    let cache = match CacheConfig::with_defaults(model.clone()) {
        Ok(c) => c,
        Err(e) => {
            error!("cache            FAIL — {e}");
            return Err(ExitCode::FAILURE);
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
    Ok(cache)
}

/// The scheduler. Construction rejects the budget-versus-block trap.
pub(crate) fn scheduler(
    args: &Args,
    cache: &CacheConfig,
    served: &Served,
) -> Checked<SchedulerConfig> {
    let decisions = served.features.decisions;
    let draft_tokens = served.draft_tokens;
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
            return Err(ExitCode::FAILURE);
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
    let sched = sched.with_max_step(Duration::from_millis(args.max_step_ms.into()));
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
    if !decisions {
        if sched.max_step().is_zero() {
            info!("                 no limit on a step that loads a prompt beside decodes");
        } else {
            info!(
                "                 a step that loads a prompt beside decodes is kept near {} ms",
                sched.max_step().as_millis()
            );
        }
    }
    info!(
        "                 {} tokens charged per decode step ({})",
        sched.tokens_per_decode_step(),
        drafting(args, &sched)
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
        return Err(ExitCode::FAILURE);
    }
    Ok(sched)
}

/// What a decode step drafts, for the report.
fn drafting(args: &Args, sched: &SchedulerConfig) -> String {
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
}

/// The devices, one worker each.
pub(crate) fn devices(backend: DeviceBackend) -> Checked<Vec<Card>> {
    info!("");
    if !backends::driver_available(backend) {
        warn!("devices          SKIPPED — no {backend} driver on this host");
        warn!("\nPreflight incomplete: host-side configuration is valid, but the");
        info!("device fleet was not checked. This is not a passing preflight.");
        return Err(ExitCode::FAILURE);
    }

    let devices = match backends::cards(backend) {
        Ok(cards) => cards,
        Err(e) => {
            error!("devices          FAIL — {e}");
            return Err(ExitCode::FAILURE);
        }
    };
    info!(
        "devices          {} × {} ({})",
        devices.len(),
        devices[0].name,
        devices[0].summary
    );
    Ok(devices)
}

/// The VRAM budget, against the card's measured memory.
pub(crate) fn vram(args: &Args, served: &Served, card: &Card) -> Checked<()> {
    let mut plan = VramPlan {
        budget: budget::vram_budget(
            &served.model,
            u64::from(args.total_context),
            args.slots_per_worker,
            served.weight_bytes,
        ),
        notes: Vec::new(),
        vision_noted: false,
    };
    if let Err(e) = served
        .spec
        .plan_vram(&served.model, &served.options, &mut plan)
    {
        error!("vram             FAIL — {e}");
        return Err(ExitCode::FAILURE);
    }
    for note in &plan.notes {
        info!("{note}");
    }
    let vram = plan.budget;
    let usable = card.total_memory;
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
        return Err(ExitCode::FAILURE);
    }
    Ok(())
}
