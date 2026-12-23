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

use std::process::ExitCode;

use llmcuda_engine::{DeviceId, Engine, RouterConfig};
use startup::preflight::{self, Checked};
use startup::{expand_two_letter_shorts, launch, parse_args, prefix_arena};
use tracing::{error, info};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(code) => code,
    }
}

/// The preflight, in the order its report reads, then the server.
fn run() -> Checked<()> {
    let rest = llmcuda_log::init_from_args();
    let mut args = parse_args(expand_two_letter_shorts(rest));

    info!("llmcuda preflight\n");
    let backend = preflight::backend(&args)?;
    preflight::arguments(&args)?;
    let served = preflight::model(&mut args, backend)?;
    let projector = preflight::projector(&args, backend, &served)?;
    let cache = preflight::cache(&served.model)?;
    let sched = preflight::scheduler(&args, &cache, &served)?;
    // The only part that can be skipped, and before the VRAM budget, so
    // headroom is computed against this card's measured memory rather than a
    // hardcoded assumption.
    let devices = preflight::devices(backend)?;
    preflight::vram(&args, &served, &devices[0])?;

    // One worker per device, sharing one prefix tree.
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

    let arena = prefix_arena(&args, &served, retention_interval, engine.worker_count());
    info!("\nloading           {}", args.model.display());
    let serving = launch::serving(&args, &served, projector.as_deref(), arena);
    if let Err((worker, failure)) = engine.bind_devices(&args.model, served.model, serving) {
        error!("worker {worker} failed to load: {failure}");
        return Err(ExitCode::FAILURE);
    }
    let (tokenizer, grammar_vocab) = launch::vocabulary(&args.model)?;
    let jinja_required = args.jinja || served.features.needs_template;
    let chat_template = launch::chat_template(&args, jinja_required)?;
    let address = format!("{}:{}", args.host, args.port);
    let runtime = match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime,
        Err(failure) => {
            error!("runtime          FAIL — {failure}");
            return Err(ExitCode::FAILURE);
        }
    };
    let server = http::ServerConfig {
        api_key: args.api_key,
        mcp_config: args.mcp_servers_config,
        model: served.name,
        default_max_tokens: args.max_tokens,
        default_reasoning: !args.no_reasoning,
        sampling_defaults: http::SamplingDefaults {
            temperature: args.temperature,
            top_p: args.top_p,
            min_p: args.min_p,
            top_k: args.top_k,
        },
        vision: projector.map(|images| http::VisionServingConfig {
            images: images.into(),
            max_tokens: args.image_max_tokens,
        }),
        grammar_vocab,
        chat_template,
        jinja_required,
        decisions: served.features.decisions,
        decision_max_length: args.decision_max_tokens as usize,
    };
    match runtime.block_on(http::serve(engine, tokenizer, &address, server)) {
        Ok(()) => Ok(()),
        Err(failure) => {
            error!("server           FAIL — {failure}");
            Err(ExitCode::FAILURE)
        }
    }
}
