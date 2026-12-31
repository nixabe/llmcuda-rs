//! `llmcuda` — engine preflight and HTTP server.
//!
//! ```sh
//! cargo run -p llmcuda-server -- --help
//! ```
//!
//! Startup first runs the preflight, for each backend with a driver on the
//! host: validate the model configuration, construct the two-group cache
//! geometry and the scheduler — which is where the token-budget rule is
//! enforced — and find the cards the engine's kernels run on. Then each card
//! is given the context its memory holds. Only then does the HTTP surface
//! come up.
//!
//! That ordering is the point. Two of the project's design rules are
//! enforced by construction (`SchedulerConfig::new` rejects a budget at or
//! below the block size; `CacheConfig::new` rejects a misaligned retention
//! interval), so command-line arguments feed those constructors directly and
//! an invalid combination fails preflight instead of serving. The arguments are documented in
//! `docs/CLI.md`.

mod checks;
mod http;
mod startup;
mod tokenizer;

use std::process::ExitCode;

use llmcuda_engine::Engine;
use startup::preflight::{self, Checked};
use startup::{expand_two_letter_shorts, fleet, launch, parse_args};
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
    let args = parse_args(expand_two_letter_shorts(rest));

    info!("llmcuda preflight\n");
    let backends = preflight::backends(&args)?;
    preflight::arguments(&args)?;
    let sides = fleet::sides(&args, &backends)?;

    // One worker per card, those of one backend sharing one prefix tree.
    let workers = fleet::workers(&sides)?;
    let engine = Engine::with_workers(workers.plans.clone());
    info!("");
    for (index, plan) in workers.plans.iter().enumerate() {
        info!(
            "{:<16} worker {index} on {}, {} attention blocks",
            if index == 0 { "engine" } else { "" },
            plan.devices,
            plan.attention_blocks
        );
    }

    info!("\nloading           {}", args.model.display());
    if let Err((worker, failure)) = engine.bind_each(&args.model, workers.serving) {
        error!("worker {worker} failed to load: {failure}");
        return Err(ExitCode::FAILURE);
    }
    // Of what the backends differ in, a request may ask only for what all of
    // them serve: it can go to any card. That is video, among their projectors.
    let served = &sides[0].served;
    let (decisions, needs_template, name) = (
        served.features.decisions,
        served.features.needs_template,
        served.name.clone(),
    );
    let projector = sides
        .into_iter()
        .filter_map(|side| side.projector)
        .min_by_key(|projector| projector.video().is_some());
    let (tokenizer, grammar_vocab) = launch::vocabulary(&args.model)?;
    let jinja_required = args.jinja || needs_template || args.chat_template_file.is_some();
    let chat_template = launch::chat_template(&args, jinja_required)?;
    let sampling_defaults = launch::sampling(&args);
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
        model: name,
        default_max_tokens: args.max_tokens,
        default_reasoning: !args.no_reasoning,
        sampling_defaults,
        vision: projector.map(|images| http::VisionServingConfig {
            images: images.into(),
            max_tokens: args.image_max_tokens,
            recent_bytes: (args.image_cache_ram / 2) as usize,
        }),
        media: http::MediaConfig {
            urls: args.media_urls,
            disk: args.media_disk,
        },
        grammar_vocab,
        chat_template,
        jinja_required,
        decisions,
        decision_max_length: args.decision_max_tokens as usize,
    };
    // A card's thread logs the end of a request with its last tokens in hand.
    let _behind = llmcuda_log::behind();
    match runtime.block_on(http::serve(engine, tokenizer, &address, server)) {
        Ok(()) => Ok(()),
        Err(failure) => {
            error!("server           FAIL — {failure}");
            Err(ExitCode::FAILURE)
        }
    }
}
