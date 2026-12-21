//! `muse-glimmer` with its DFlash2 drafter on the HIP forward, served
//! through the engine: drafting against not drafting.
//!
//! - **A drafter keeps the tokens and saves steps.** One engine serves a
//!   prompt with the drafter and one without. On this backend a verify pass
//!   of several rows does not give a row the bits a one-row decode step
//!   does (the forward's notes say why), so the two may part at a near-tie;
//!   up to there they must agree, and that must be most of the output.
//!   The drafted engine must take fewer steps: the drafter's reading of the
//!   trunk — its taps, the block's mask, its rotation, its selector — is
//!   right enough for its drafts to be accepted.
//! - **Batched drafting** does the same for three requests at once.
//!
//! Every test loads the model, so they take turns (`DEVICE`). Needs a
//! device, the model (`LLMCUDA_MUSE_MODEL`) and the drafter
//! (`LLMCUDA_MUSE_DFLASH2`), absolute paths; SKIPS without them.

extern crate llmcuda_cuda as cudarc;
extern crate llmcuda_engine_hip as llmcuda_engine;

#[allow(dead_code)]
#[path = "../../llmcuda-server/src/tokenizer.rs"]
mod tokenizer;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use llmcuda_cache::CacheConfig;
use llmcuda_engine::{
    Engine, RouterConfig, SamplingParams, ServingConfig, SnapshotArenaSize, Speculation,
};
use llmcuda_gguf::GgufFile;
use llmcuda_model::ModelConfig;
use llmcuda_sched::SchedulerConfig;
use llmcuda_sched::config::DEFAULT_WATERMARK_FRACTION;
use llmcuda_sched::request::{NewRequest, RequestId};

/// Held by each test while its model is resident.
static DEVICE: Mutex<()> = Mutex::new(());

/// Tokens each request generates.
const OUTPUT: u32 = 64;

fn path(var: &str) -> Option<PathBuf> {
    let Some(path) = std::env::var_os(var).map(PathBuf::from) else {
        println!("SKIPPED: {var} is not set");
        return None;
    };
    if !path.exists() {
        println!("SKIPPED: no file at {}", path.display());
        return None;
    }
    Some(path)
}

/// A list the trunk goes on with, which a drafter can follow, with the
/// file's BOS before it.
const TEXT: &str = "The capital of France is Paris. The capital of Germany is Berlin. \
    The capital of Italy is Rome. The capital of Spain is Madrid. The capital of \
    Portugal is Lisbon. The capital of Austria is Vienna. The capital of Japan is";

/// The model, its configuration, the drafter and the prompt; None, having
/// said why, without them.
fn served() -> Option<(PathBuf, ModelConfig, PathBuf, Vec<i32>)> {
    let model_path = path("LLMCUDA_MUSE_MODEL")?;
    let drafter = path("LLMCUDA_MUSE_DFLASH2")?;
    let file = GgufFile::open(&model_path).expect("the model parses");
    let model = ModelConfig::from_gguf(&file).expect("the configuration reads");
    let bos = file
        .get_u32("tokenizer.ggml.bos_token_id")
        .expect("the file names its BOS");
    let tok = tokenizer::from_gguf(&model_path).expect("the tokenizer builds");
    let ids = tok.encode(TEXT, false).expect("the prompt tokenizes");
    let prompt = std::iter::once(bos)
        .chain(ids.get_ids().iter().copied())
        .map(|id| id as i32)
        .collect();
    Some((model_path, model, drafter, prompt))
}

/// One card serving the model, `slots` sequences at once, seven drafts a
/// step; positions for 16,384 tokens.
fn engine(path: &Path, model: &ModelConfig, serving: ServingConfig, slots: u32) -> Engine {
    let cache = CacheConfig::with_defaults(model.clone()).expect("cache configuration");
    let block = cache.attention_block_size();
    let sched = SchedulerConfig::new(4096, block, slots, DEFAULT_WATERMARK_FRACTION, 7)
        .expect("scheduler configuration")
        .with_prefill_slice(cache.gdn_retention_interval());
    let engine = Engine::new(
        &[0],
        cache,
        sched,
        16_384 / block,
        slots,
        RouterConfig::balanced(),
    );
    engine
        .bind_devices(path, model.clone(), serving)
        .unwrap_or_else(|(worker, failure)| panic!("{worker} failed to bind: {failure}"));
    engine
}

fn serving(drafter: Option<&Path>, batched: bool) -> ServingConfig {
    ServingConfig {
        snapshot_slots: SnapshotArenaSize::NONE,
        speculation: if drafter.is_some() {
            Speculation::DFlash
        } else {
            Speculation::None
        },
        dflash_gguf: drafter.map(Path::to_path_buf),
        dflash_batched: batched,
        ..ServingConfig::new(2048)
    }
}

/// Serve `requests` — a prompt and an output length each — placed
/// together: each one's tokens, and the steps until the last completed.
fn serve(engine: &mut Engine, requests: &[(Vec<i32>, u32)]) -> (Vec<Vec<i32>>, usize) {
    for (i, (prompt, output)) in requests.iter().enumerate() {
        engine
            .place_tokens(
                NewRequest {
                    id: RequestId(1 + i as u64),
                    prompt_tokens: prompt.len() as u32,
                    max_output_tokens: *output,
                },
                prompt.clone(),
                Vec::new(),
                SamplingParams::GREEDY,
                None,
            )
            .unwrap_or_else(|failure| panic!("a request was not placed: {failure}"));
    }
    let mut tokens = vec![Vec::new(); requests.len()];
    let (mut steps, mut done) = (0usize, 0);
    while done < requests.len() {
        steps += 1;
        assert!(steps < 1000, "the requests did not complete");
        for (_, step) in engine.step_devices().expect("the step runs") {
            for (id, token) in step.generated {
                tokens[(id.0 - 1) as usize].push(token);
            }
            done += step.completed.len();
        }
    }
    (tokens, steps)
}

/// How many tokens two runs agree on before they first part.
fn agreed(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The drafted run against the plain one: they agree on at least
/// three-quarters of the output before they part, and the drafted one
/// takes no more than three-quarters of the steps.
fn check(plain: &(Vec<Vec<i32>>, usize), drafted: &(Vec<Vec<i32>>, usize)) {
    for (p, d) in plain.0.iter().zip(&drafted.0) {
        let same = agreed(p, d);
        println!(
            "{same} of {} tokens agree\nplain   {p:?}\ndrafted {d:?}",
            p.len()
        );
        assert!(
            same * 4 >= p.len() * 3,
            "the drafted tokens parted from the plain ones at {same} of {}",
            p.len()
        );
    }
    println!("{} steps plain, {} drafted", plain.1, drafted.1);
    assert!(
        drafted.1 * 4 <= plain.1 * 3,
        "the drafter saved fewer than a quarter of the steps ({} against {})",
        drafted.1,
        plain.1
    );
}

#[test]
fn a_drafter_keeps_the_tokens_and_saves_steps() {
    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model_path, model, drafter, prompt)) = served() else {
        return;
    };
    let requests = [(prompt, OUTPUT)];
    let plain = serve(
        &mut engine(&model_path, &model, serving(None, false), 1),
        &requests,
    );
    let drafted = serve(
        &mut engine(&model_path, &model, serving(Some(&drafter), false), 1),
        &requests,
    );
    check(&plain, &drafted);
}

#[test]
fn batched_drafting_keeps_three_requests_tokens_and_saves_steps() {
    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model_path, model, drafter, prompt)) = served() else {
        return;
    };
    // The prompt, and two of its tokens from other starting points after
    // the BOS, which share no prefix with it.
    let from = |by: usize| -> Vec<i32> {
        std::iter::once(prompt[0])
            .chain(
                prompt[1..]
                    .iter()
                    .cycle()
                    .skip(by)
                    .take(prompt.len() - 1)
                    .copied(),
            )
            .collect()
    };
    let requests = [
        (prompt.clone(), OUTPUT),
        (from(10), OUTPUT),
        (from(20), OUTPUT),
    ];
    let plain = serve(
        &mut engine(&model_path, &model, serving(None, false), 3),
        &requests,
    );
    let drafted = serve(
        &mut engine(&model_path, &model, serving(Some(&drafter), true), 3),
        &requests,
    );
    check(&plain, &drafted);
}
