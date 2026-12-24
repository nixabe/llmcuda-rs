//! `muse-glimmer` with its DFlash2 drafter on the HIP forward, served
//! through the engine: drafting against not drafting.
//!
//! - **A drafter keeps the tokens and saves steps.** One engine serves a
//!   prompt with the drafter and one without. A verify pass gives each row
//!   the bits its decode step does (`muse_steps`), in a file whose matrices
//!   are all in the wide product's formats, as UD-IQ3_M's are, so every
//!   token must agree. The drafted engine must take fewer steps: the drafter's reading of the
//!   trunk — its taps, the block's mask, its rotation, its selector — is
//!   right enough for its drafts to be accepted.
//! - **Batched drafting** does the same for three requests at once.
//! - **A resumed request drafts as a cold one does.** A request that goes on
//!   from one that ended takes over its drafter context with its caches; the
//!   same request served with nothing kept is what its drafts are held to.
//!
//! Every test loads the model, so they take turns (`DEVICE`). Needs a
//! device, the model (`LLMCUDA_MUSE_MODEL`) and the drafter
//! (`LLMCUDA_MUSE_DFLASH2`), absolute paths; SKIPS without them.

#[allow(dead_code)]
#[path = "../../llmcuda-server/src/tokenizer.rs"]
mod tokenizer;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use llmcuda_cache::CacheConfig;
use llmcuda_engine::DeviceId;
use llmcuda_engine::{Engine, SamplingParams, ServingConfig, SnapshotArenaSize, Speculation};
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

/// Numbers in no order, all of them and then the first few again: the trunk
/// goes on copying them. Nothing in the text says which comes next, so a
/// drafter follows it only from a context that holds the first time through.
fn numbers_begun_again() -> String {
    let mut x = 12_345u32;
    let numbers: Vec<String> = (0..120)
        .map(|_| {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (100 + (x >> 16) % 900).to_string()
        })
        .collect();
    format!("{}\n{}", numbers.join(" "), numbers[..12].join(" "))
}

/// The model, its configuration, the drafter and `text` as a prompt; None,
/// having said why, without them.
fn served(text: &str) -> Option<(PathBuf, ModelConfig, PathBuf, Vec<i32>)> {
    let model_path = path("LLMCUDA_MUSE_MODEL")?;
    let drafter = path("LLMCUDA_MUSE_DFLASH2")?;
    let file = GgufFile::open(&model_path).expect("the model parses");
    let model = ModelConfig::from_gguf(&file).expect("the configuration reads");
    let bos = file
        .get_u32("tokenizer.ggml.bos_token_id")
        .expect("the file names its BOS");
    let tok = tokenizer::from_gguf(&model_path).expect("the tokenizer builds");
    let ids = tok.encode(text, false).expect("the prompt tokenizes");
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
    let engine = Engine::new(&[DeviceId::hip(0)], cache, sched, 16_384 / block, slots);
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

/// The drafted run against the plain one: the same tokens, in no more than
/// three-quarters of the steps.
fn check(plain: &(Vec<Vec<i32>>, usize), drafted: &(Vec<Vec<i32>>, usize)) {
    for (p, d) in plain.0.iter().zip(&drafted.0) {
        let same = agreed(p, d);
        println!(
            "{same} of {} tokens agree\nplain   {p:?}\ndrafted {d:?}",
            p.len()
        );
        assert!(
            same == p.len() && same == d.len(),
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

/// A request served alone.
struct Turn {
    tokens: Vec<i32>,
    /// Steps after the one its first token came from: its verify passes.
    steps: usize,
    /// Where it resumed a kept sequence, or 0.
    resumed: usize,
}

impl Turn {
    /// Tokens a verify pass, the plain step's one among them.
    fn rate(&self) -> f64 {
        (self.tokens.len() - 1) as f64 / self.steps as f64
    }
}

fn turn(engine: &mut Engine, id: u64, prompt: &[i32], output: u32) -> Turn {
    let placed = engine
        .place_tokens(
            NewRequest {
                id: RequestId(id),
                prompt_tokens: prompt.len() as u32,
                max_output_tokens: output,
            },
            prompt.to_vec(),
            Vec::new(),
            SamplingParams::GREEDY,
            None,
        )
        .unwrap_or_else(|failure| panic!("request {id} was not placed: {failure}"));
    let mut turn = Turn {
        tokens: Vec::new(),
        steps: 0,
        resumed: placed.reusable_prefix_tokens as usize,
    };
    let (mut ran, mut done) = (0, false);
    while !done {
        ran += 1;
        assert!(ran < 1000, "request {id} did not complete");
        for (_, step) in engine.step_devices().expect("the step runs") {
            turn.steps += usize::from(!turn.tokens.is_empty());
            turn.tokens
                .extend(step.generated.iter().map(|&(_, token)| token));
            done |= !step.completed.is_empty();
        }
    }
    turn
}

/// A prompt; then that prompt and its answer, which resumes the first
/// request one token short of its end, so that all but a row of the
/// drafter's context is the first one's; then, once a stranger has taken the
/// one slot, the second request again with nothing to resume.
///
/// The text is numbers being copied, so a context that starts over where the
/// request resumes cannot follow it. Measured on UD-IQ3_M: 7.88 tokens a
/// step resumed, as cold; 2.10 with the context started over, as it was
/// before it was kept. On the list of capitals the two were 4.20 and 3.50
/// against 3.94 cold, too near each other to tell apart.
///
/// The plain engine is asked the same in the same order, since a resumed
/// request's rows were decode steps that a cold prefill runs as one wide
/// pass, and the two round differently.
#[test]
fn a_resumed_request_drafts_from_the_context_kept_for_it() {
    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model_path, model, drafter, prompt)) = served(&numbers_begun_again()) else {
        return;
    };
    // Without the BOS, it shares not even a first token with the others.
    let stranger: Vec<i32> = (0..40).map(|i| 1234 + i * 977).collect();
    let conversation = |drafter: Option<&Path>| {
        let serving = ServingConfig {
            // Room for a checkpoint, though these requests are too short to
            // take one: without any, a sequence's caches are only as long
            // as its own request needs, and a longer one cannot resume it.
            snapshot_slots: SnapshotArenaSize::dense(1),
            ..serving(drafter, false)
        };
        let mut engine = engine(&model_path, &model, serving, 1);
        let first = turn(&mut engine, 1, &prompt, OUTPUT);
        let mut next = prompt.clone();
        next.extend(&first.tokens);
        let resumed = turn(&mut engine, 2, &next, OUTPUT);
        turn(&mut engine, 3, &stranger, 2);
        let cold = turn(&mut engine, 4, &next, OUTPUT);
        [first, resumed, cold]
    };
    let plain = conversation(None);
    let drafted = conversation(Some(&drafter));

    for (name, plain, drafted) in [
        ("first", &plain[0], &drafted[0]),
        ("resumed", &plain[1], &drafted[1]),
        ("cold", &plain[2], &drafted[2]),
    ] {
        println!(
            "{name}: resumed at {}, {} tokens in {} steps, {:.2} a step\nplain   {:?}\ndrafted {:?}",
            drafted.resumed,
            drafted.tokens.len(),
            drafted.steps,
            drafted.rate(),
            plain.tokens,
            drafted.tokens
        );
        assert_eq!(
            drafted.tokens, plain.tokens,
            "drafting changed the {name} request's tokens"
        );
        assert_eq!(drafted.resumed, plain.resumed, "the {name} request");
    }
    let [first, resumed, cold] = &drafted;
    assert_eq!(first.resumed, 0);
    assert_eq!(
        resumed.resumed,
        prompt.len() + first.tokens.len() - 1,
        "the second request did not go on where the first ended"
    );
    assert_eq!(cold.resumed, 0, "the stranger left something to resume");
    // Its text is not the first one's, so the cold request says how well
    // that text can be drafted where it is the harder of the two.
    let like = first.rate().min(cold.rate());
    assert!(
        resumed.rate() >= 0.75 * like,
        "the resumed request kept {:.2} tokens a step, against {:.2} of the first and {:.2} cold",
        resumed.rate(),
        first.rate(),
        cold.rate()
    );
}

#[test]
fn a_drafter_keeps_the_tokens_and_saves_steps() {
    let _device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model_path, model, drafter, prompt)) = served(TEXT) else {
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
    let Some((model_path, model, drafter, prompt)) = served(TEXT) else {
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
