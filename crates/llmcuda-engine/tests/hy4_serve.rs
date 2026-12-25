//! `hy_v4_flash` through the serving path with its drafter, DFly2.1:
//! **drafting changes no token.**
//!
//! A sequence drafts only while it decodes alone, so one engine has both
//! texts of a request: the drafted one, served alone, and the plain one,
//! served beside another that is as long. They are the same tokens, chosen
//! greedily or drawn; on from a checkpoint, over the position where the next
//! is made, and after a resume; and the drafted one takes fewer steps.
//!
//! Passes of more than eight rows round otherwise than narrower ones, and a
//! text may turn on that where two tokens are near a tie. So both are to read
//! the prompt in the same passes: a first request, whose text is not looked
//! at, leaves the sequence that both go on from.
//!
//! Needs two devices, for the model is larger than one, the model
//! (`LLMCUDA_HY4_MODEL`, its first shard) and the drafter
//! (`LLMCUDA_HY4_DRAFTER`); SKIPS without them. `LLMCUDA_HY4_SPLIT=layer`
//! serves a layer split instead of a tensor split. One test, for the load is
//! the long part.
#![cfg(feature = "cuda")]

use std::collections::BTreeMap;
use std::path::PathBuf;

use llmcuda_backend::Backend;
use llmcuda_cache::CacheConfig;
use llmcuda_cuda::Cuda;
use llmcuda_engine::{Devices, Engine, SamplingParams, ServingConfig, Speculation, WorkerPlan};
use llmcuda_gguf::GgufFile;
use llmcuda_model::{DeviceBackend, EngramStore, Hy4Config, ModelConfig, SplitMode};
use llmcuda_sched::SchedulerConfig;
use llmcuda_sched::request::{NewRequest, RequestId};

const MODELS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Hy4.1-flash-GGUF");

/// The template's turns without reasoning, around what the user says.
const BEFORE: &[i32] = &[
    120000, 13251, 120001, 120039, 59785, 287, 62, 4138, 506, 25, 3202, 32980, 1121, 120025,
    120000, 3717, 120001,
];
const AFTER: &[i32] = &[120025, 120000, 611, 10372, 120001, 120029, 120030];
/// "Write a Python module with an LRU cache class with get, put and delete,
/// a time-to-live for each entry, thread safety, and unit tests with pytest."
const CODE: &[i32] = &[
    15434, 259, 8010, 6337, 430, 292, 496, 36622, 11641, 1194, 430, 1144, 11, 3617, 303, 10691, 11,
    259, 1118, 5437, 2879, 540, 373, 1630, 8511, 11, 7072, 7860, 11, 303, 4585, 7061, 430, 86607,
    13,
];
/// "Write a short story, about 400 words, about a lighthouse keeper who
/// receives a letter addressed to the previous keeper."
const STORY: &[i32] = &[
    15434, 259, 4153, 6809, 11, 1201, 220, 4674, 5305, 11, 1201, 259, 321, 94715, 110200, 1491,
    20399, 259, 10684, 20384, 302, 269, 4456, 110200, 13,
];
/// A long and full answer to either goes on past this.
const OUTPUT: u32 = 120;
/// Where checkpoints are made, by default.
const RETENTION: usize = 2048;

fn found(name: &str, default: &str) -> Option<PathBuf> {
    let path = std::env::var_os(name).map_or(PathBuf::from(MODELS).join(default), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no {}", path.display());
        return None;
    }
    Some(path)
}

fn engine() -> Option<Engine> {
    if !Cuda::available() || Cuda::device_count().unwrap_or(0) < 2 {
        println!("SKIPPED: not two CUDA devices");
        return None;
    }
    let path = found("LLMCUDA_HY4_MODEL", "Hy4.1-flash-IQ3_S-00001-of-00002.gguf")?;
    let drafter = found("LLMCUDA_HY4_DRAFTER", "Hy4.1-flash-DFly2.1-Q8_0.gguf")?;
    let file = GgufFile::open(&path).expect("the model parses");
    let mut model = ModelConfig::from_gguf(&file).expect("the configuration reads");
    let hy: &mut Hy4Config = model.get_mut().expect("hy_v4_flash");
    hy.engram_store = EngramStore::Mapped(Default::default());
    let split = match std::env::var("LLMCUDA_HY4_SPLIT").as_deref() {
        Ok("layer") => SplitMode::Layer,
        _ => SplitMode::Tensor,
    };

    let cache = CacheConfig::with_defaults(model.clone()).expect("cache configuration");
    let block = cache.attention_block_size();
    let slots = 2;
    let drafts = 7;
    let sched = SchedulerConfig::new(4096, block, slots, 0.01, drafts)
        .expect("scheduler configuration")
        .with_prefill_slice(cache.gdn_retention_interval());
    let engine = Engine::with_workers(vec![WorkerPlan {
        devices: Devices::sharing(DeviceBackend::Cuda, [0, 1], split),
        card: String::new(),
        cache,
        sched,
        attention_blocks: 16_384 / block,
        gdn_slots: slots,
    }]);
    let serving = ServingConfig {
        speculation: Speculation::DFlash,
        dflash_gguf: Some(drafter),
        ..ServingConfig::new(RETENTION)
    };
    engine
        .bind_devices(&path, model, serving)
        .unwrap_or_else(|(worker, failure)| panic!("{worker} failed to bind: {failure}"));
    Some(engine)
}

/// What became of a request.
#[derive(Default)]
struct Told {
    text: Vec<i32>,
    /// Steps that gave it a token, and the first of them, from one.
    steps: usize,
    first: usize,
    /// Tokens of its prompt that were there.
    resumed: u32,
}

/// Serve `asked` at once and to the end.
fn served(engine: &mut Engine, next: &mut u64, asked: &[(&[i32], SamplingParams)]) -> Vec<Told> {
    let mut told: BTreeMap<u64, Told> = BTreeMap::new();
    for (prompt, sampling) in asked {
        *next += 1;
        let request = NewRequest {
            id: RequestId(*next),
            prompt_tokens: prompt.len() as u32,
            max_output_tokens: OUTPUT,
        };
        let placed = engine
            .place_tokens(request, prompt.to_vec(), Vec::new(), *sampling, None)
            .unwrap_or_else(|failure| panic!("not placed: {failure}"));
        let resumed = placed.reusable_prefix_tokens;
        told.insert(
            *next,
            Told {
                resumed,
                ..Told::default()
            },
        );
    }
    let mut left = asked.len();
    for at in 1..1000 {
        for (_, step) in engine.step_devices().expect("the step runs") {
            let mut seen = Vec::new();
            for (id, token) in step.generated {
                let told = told.get_mut(&id.0).expect("a known request");
                if told.text.is_empty() {
                    told.first = at;
                }
                told.text.push(token);
                told.steps += usize::from(!seen.contains(&id));
                seen.push(id);
            }
            left -= step.completed.len();
        }
        if left == 0 {
            return told.into_values().collect();
        }
    }
    panic!("the requests did not complete");
}

/// The text of `prompt`, the same drafted and plain, and in which step the
/// request before those two had read it.
fn the_same(
    engine: &mut Engine,
    next: &mut u64,
    name: &str,
    prompt: &[i32],
    sampling: SamplingParams,
) -> (Vec<i32>, usize) {
    let read = served(engine, next, &[(prompt, sampling)]).remove(0).first;
    let drafted = served(engine, next, &[(prompt, sampling)]).remove(0);
    let other: Vec<i32> = [BEFORE, CODE, STORY, AFTER].concat();
    let beside = [(prompt, sampling), (&other[..], SamplingParams::GREEDY)];
    let plain = served(engine, next, &beside).remove(0);
    let tokens = drafted.text.len();
    println!(
        "{name}: {tokens} tokens in {} steps drafted, {} plain, on from {} of {} read in {read}",
        drafted.steps,
        plain.steps,
        drafted.resumed,
        prompt.len()
    );
    assert_eq!(drafted.resumed, plain.resumed, "{name}: not read alike");
    assert_eq!(drafted.first, plain.first, "{name}: not read alike");
    assert_eq!(drafted.text, plain.text, "{name}: drafts changed the text");
    // Whichever of the two is through its prompt first is alone for a few
    // steps.
    assert!(plain.steps + 20 > tokens, "{name}: not plain");
    assert!(drafted.steps * 10 < tokens * 9, "{name}: hardly drafted");
    (drafted.text, read)
}

#[test]
fn drafts_change_no_token() {
    let Some(mut engine) = engine() else { return };
    let (engine, next) = (&mut engine, &mut 0);
    let code = [BEFORE, CODE, AFTER].concat();
    let story = [BEFORE, STORY, AFTER].concat();
    let greedy = SamplingParams::GREEDY;
    let drawn = |seed| SamplingParams {
        temperature: 0.9,
        top_p: 0.95,
        seed,
        ..greedy
    };

    let (said, _) = the_same(engine, next, "code", &code, greedy);
    let (first, _) = the_same(engine, next, "a story, drawn", &story, drawn(7));
    let (second, _) = the_same(engine, next, "another draw", &story, drawn(8));
    assert_ne!(first, second, "the draws are used");

    // On from what was said.
    let turn = [&code, &said[..], &[120025], &BEFORE[14..], STORY, AFTER].concat();
    the_same(engine, next, "a second turn", &turn, greedy);
    // And back to the middle of it.
    let part = [&code, &said[..said.len() / 2], AFTER].concat();
    the_same(engine, next, "a part of it", &part, greedy);

    // Over the position a checkpoint is made at.
    let filler = CODE.iter().chain(STORY).copied().cycle();
    let filler: Vec<i32> = filler.take(3 * RETENTION).collect();
    let long = [BEFORE, &filler[..RETENTION - 40 - code.len()], CODE, AFTER].concat();
    assert_eq!(long.len(), RETENTION - 40);
    the_same(engine, next, "over a checkpoint", &long, greedy);

    // Far past one, and then back to just behind it: further than the rings
    // go back, so on from the checkpoint. A prompt this long takes two steps
    // to read, and what is behind the checkpoint one.
    let far = [BEFORE, &filler, CODE, AFTER].concat();
    the_same(engine, next, "far past a checkpoint", &far, greedy);
    let back = [&far[..RETENTION + 200], CODE, AFTER].concat();
    let (_, read) = the_same(engine, next, "on from a checkpoint", &back, greedy);
    assert_eq!(read, 1, "it was read from the start");
}
