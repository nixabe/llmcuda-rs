//! `qwen4exp` through the serving path: the engine, its scheduler and pager,
//! and the architecture's own device runtime behind the worker.
//!
//! The forward is gated elsewhere (`qwen4_forward.rs`). This is the layer
//! above it: a request placed through `Engine::place_tokens` prefills, emits
//! its first token with the last prompt row, decodes in steps shared with
//! other requests, stops at its output cap, and frees its place — and what
//! it generates does not depend on who it shared a step with.
//!
//! `LLMCUDA_QWEN4_ENGRAM=host` holds the n-gram table in host memory; the
//! default holds it on the device. Both are the serving placements, and
//! neither is the mapped one `qwen4_forward.rs` runs.
//!
//! Three more things the runtime does, each on its own engine:
//!
//! - **prefix reuse**: a sequence that ends stays on the device, and a
//!   request that begins as it did resumes at its last checkpoint and
//!   generates what it generates cold;
//! - **MTP drafting**: the model's own block drafts, the trunk verifies,
//!   and the tokens are plain decoding's;
//! - **images** (`LLMCUDA_QWEN4_MMPROJ`, or `mmproj-F16.gguf` in the
//!   directory above the model's): an image's rows stand in the prompt.
//!
//! Every test loads the model, so run them one at a time
//! (`--test-threads=1`).
//!
//! Needs a device, the model and its capture; SKIPS without them.
#![cfg(feature = "cuda")]

#[allow(dead_code)]
mod qwen4_common;

use std::collections::BTreeMap;
use std::path::PathBuf;

use llmcuda_cache::CacheConfig;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::DeviceId;
use llmcuda_engine::{Engine, SamplingParams, ServingConfig, SnapshotArenaSize, Speculation};
use llmcuda_model::ModelConfig;
use llmcuda_sched::SchedulerConfig;
use llmcuda_sched::request::{NewRequest, RequestId};

const OUTPUT: u32 = 6;

fn place(engine: &mut Engine, id: u64, prompt: &[i32], output: u32) {
    engine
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
}

/// Step until every request in `ids` has completed; tokens by request.
fn run(engine: &Engine, ids: &[u64]) -> BTreeMap<u64, Vec<i32>> {
    let mut generated: BTreeMap<u64, Vec<i32>> = ids.iter().map(|id| (*id, Vec::new())).collect();
    let mut done = 0;
    let mut steps = 0;
    while done < ids.len() {
        steps += 1;
        assert!(steps < 200, "the requests did not complete");
        for (_, step) in engine.step_devices().expect("the step runs") {
            for (id, token) in step.generated {
                generated
                    .get_mut(&id.0)
                    .expect("a known request")
                    .push(token);
            }
            done += step.completed.len();
        }
    }
    generated
}

#[test]
fn requests_prefill_decode_and_complete_through_the_engine() {
    let Some(path) = std::env::var_os("LLMCUDA_QWEN4_MODEL").map(PathBuf::from) else {
        println!("SKIPPED: set LLMCUDA_QWEN4_MODEL to the first shard of a qwen4exp GGUF");
        return;
    };
    let Some((file, golden)) = qwen4_common::model_and_golden() else {
        return;
    };
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return;
    }
    let mut model = ModelConfig::from_gguf(&file).expect("the configuration reads");
    drop(file);
    let on_host = std::env::var("LLMCUDA_QWEN4_ENGRAM").is_ok_and(|v| v == "host");
    model
        .get_mut::<llmcuda_model::Qwen4Config>()
        .expect("qwen4exp")
        .engram_store = if on_host {
        llmcuda_model::EngramStore::Host
    } else {
        llmcuda_model::EngramStore::Device
    };
    println!(
        "n-gram table {}",
        if on_host {
            "in host memory"
        } else {
            "on the device"
        }
    );

    let cache = CacheConfig::with_defaults(model.clone()).expect("cache configuration");
    let block = cache.attention_block_size();
    let sched = SchedulerConfig::with_defaults(4096, block, 3).expect("scheduler configuration");
    let mut engine = Engine::new(&[DeviceId::cuda(0)], cache, sched, 16_384 / block, 3);
    let started = std::time::Instant::now();
    engine
        .bind_devices(
            &path,
            model.clone(),
            ServingConfig {
                snapshot_slots: SnapshotArenaSize::NONE,
                ..ServingConfig::new(256)
            },
        )
        .unwrap_or_else(|(worker, failure)| panic!("{worker} failed to bind: {failure}"));
    println!("bound in {:.0} s", started.elapsed().as_secs_f64());

    let capture = golden.tokens().to_vec();
    let want_first = golden
        .logits()
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as i32;
    // A second prompt of another length: a ragged prefill beside the first,
    // and a different neighbour in every decode step. Ordinary text tokens:
    // the n-gram hash treats the end-of-sequence token specially.
    let other: Vec<i32> = (0..300usize)
        .map(|i| ((i * 7919 + 1234) % 100_000) as i32)
        .collect();

    // Two copies of the capture prompt and a stranger, served together.
    place(&mut engine, 1, &capture, OUTPUT);
    place(&mut engine, 2, &capture, OUTPUT);
    place(&mut engine, 3, &other, OUTPUT);
    let started = std::time::Instant::now();
    let together = run(&engine, &[1, 2, 3]);
    println!(
        "served together in {:.2} s: {together:?}",
        started.elapsed().as_secs_f64()
    );
    assert_eq!(
        together[&1][0], want_first,
        "the first token is llama.cpp's argmax for the capture prompt"
    );
    assert_eq!(
        together[&1], together[&2],
        "two copies of one prompt diverged"
    );
    for (id, tokens) in &together {
        assert!(
            !tokens.is_empty() && tokens.len() <= OUTPUT as usize,
            "request {id}"
        );
    }

    // Alone, each generates what it generated in company.
    place(&mut engine, 4, &capture, OUTPUT);
    let alone = run(&engine, &[4]);
    assert_eq!(
        alone[&4], together[&1],
        "company changed a sequence's tokens"
    );
    place(&mut engine, 5, &other, OUTPUT);
    let alone = run(&engine, &[5]);
    assert_eq!(
        alone[&5], together[&3],
        "company changed a sequence's tokens"
    );
}

/// The model's path and configuration with the n-gram table where
/// `LLMCUDA_QWEN4_ENGRAM` says (the device unless `host`), or `None` with a
/// `SKIPPED` line.
fn served() -> Option<(PathBuf, ModelConfig)> {
    let Some(path) = std::env::var_os("LLMCUDA_QWEN4_MODEL").map(PathBuf::from) else {
        println!("SKIPPED: set LLMCUDA_QWEN4_MODEL to the first shard of a qwen4exp GGUF");
        return None;
    };
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return None;
    }
    let file = qwen4_common::model()?;
    let mut model = ModelConfig::from_gguf(&file).expect("the configuration reads");
    let on_host = std::env::var("LLMCUDA_QWEN4_ENGRAM").is_ok_and(|v| v == "host");
    model
        .get_mut::<llmcuda_model::Qwen4Config>()
        .expect("qwen4exp")
        .engram_store = if on_host {
        llmcuda_model::EngramStore::Host
    } else {
        llmcuda_model::EngramStore::Device
    };
    Some((path, model))
}

/// One card serving the model at `path` with three slots, a step's prefill
/// grant capped at the retention interval as the server caps it.
fn engine_with(path: &std::path::Path, model: &ModelConfig, serving: ServingConfig) -> Engine {
    let cache = CacheConfig::with_defaults(model.clone()).expect("cache configuration");
    let block = cache.attention_block_size();
    let sched = SchedulerConfig::with_defaults(4096, block, 3)
        .expect("scheduler configuration")
        .with_prefill_slice(cache.gdn_retention_interval());
    let engine = Engine::new(&[DeviceId::cuda(0)], cache, sched, 16_384 / block, 3);
    let started = std::time::Instant::now();
    engine
        .bind_devices(path, model.clone(), serving)
        .unwrap_or_else(|(worker, failure)| panic!("{worker} failed to bind: {failure}"));
    println!("bound in {:.0} s", started.elapsed().as_secs_f64());
    engine
}

/// Serve one request alone: its tokens, and how many steps it took to emit
/// the first — one for a prompt, or what is left of one after a resume,
/// that fits a step's grant of 2,048 positions, and more past that.
fn run_counting(engine: &mut Engine, id: u64, prompt: &[i32], output: u32) -> (Vec<i32>, usize) {
    place(engine, id, prompt, output);
    let (mut generated, mut first, mut steps, mut done) = (Vec::new(), None, 0usize, false);
    while !done {
        steps += 1;
        assert!(steps < 200, "request {id} did not complete");
        for (_, step) in engine.step_devices().expect("the step runs") {
            for (_, token) in step.generated {
                first.get_or_insert(steps);
                generated.push(token);
            }
            done |= !step.completed.is_empty();
        }
    }
    (generated, first.expect("a token was emitted"))
}

/// A sequence that ends is resumed by a request that begins as it did, and
/// resuming changes no token.
///
/// Four times: with checkpoints alone, which only this card's ended sequences
/// are resumed from (what the HIP build serves with); with whole snapshots in
/// the shared arena, which resume a sequence the card has let go as well, so
/// that "nothing kept" is then an engine of its own; with checkpoints in the
/// card's own memory and nothing in the host's; and with those and snapshots.
///
/// One engine, checkpoints every 2,048 positions. Each prompt is first
/// served with nothing kept that it could resume — three short strangers
/// served together push every kept sequence out, and are too short to be
/// kept themselves — and then again after a sequence it shares a prefix
/// with:
///
/// - a prompt sharing its first 2,100 tokens with a 2,300-token one
///   resumes at 2,048, where the first left a checkpoint mid-prefill, and
///   prefills the rest in one step. Both ways the rows are cut into the
///   same passes, so the tokens are the same to the bit;
/// - a 2,040-token prompt crosses 2,048 while decoding and leaves a
///   checkpoint there; that prompt and its own first ten tokens resume at
///   it. The rows before the checkpoint were then run as decode steps,
///   where a cold prefill runs them as one wide pass, and the two differ
///   by the wide pass's rounding (`docs/MODEL.md`, "Precision follows the
///   width"): what is held is that it resumed, and that it goes on with
///   the token the first sequence went on with.
#[test]
fn a_served_prefix_is_resumed_and_changes_no_token() {
    let checkpoints = SnapshotArenaSize {
        intervals: 0,
        states: 4,
    };
    let Some(cold) = resumes(checkpoints, 0, None) else {
        return;
    };
    resumes(SnapshotArenaSize::dense(16), 0, Some(cold.clone()));
    resumes(SnapshotArenaSize::NONE, 4, Some(cold.clone()));
    resumes(SnapshotArenaSize::dense(16), 4, Some(cold));
}

/// The three prompts' tokens cold.
type Cold = [Vec<i32>; 3];

/// The test over one kind of `arena`, against `cold` or, without it, against
/// what the same engine generates with nothing to resume.
fn resumes(arena: SnapshotArenaSize, vram_checkpoints: usize, cold: Option<Cold>) -> Option<Cold> {
    let (path, model) = served()?;
    const LONG_OUTPUT: u32 = 12;
    let token = |seed: usize, i: usize| {
        ((seed * 104_729 + i * 7919 + 1234) % (model.vocab_size as usize - 1000)) as i32
    };
    let long: Vec<i32> = (0..2300).map(|i| token(1, i)).collect();
    let mut sibling = long[..2100].to_vec();
    sibling.extend((0..150).map(|i| token(2, i)));
    let short: Vec<i32> = (0..2040).map(|i| token(3, i)).collect();
    let strangers: Vec<Vec<i32>> = (4..7)
        .map(|seed| (0..40).map(|i| token(seed, i)).collect())
        .collect();

    let mut engine = engine_with(
        &path,
        &model,
        ServingConfig {
            snapshot_slots: arena,
            vram_checkpoints,
            ..ServingConfig::new(2048)
        },
    );
    let mut next_id = 100u64;
    // Three live sequences leave no room for a kept one.
    let mut forget = |engine: &mut Engine| {
        let ids: Vec<u64> = (0..3).map(|i| next_id + i).collect();
        next_id += 3;
        for (id, prompt) in ids.iter().zip(&strangers) {
            place(engine, *id, prompt, 2);
        }
        run(engine, &ids);
    };

    let (want_sibling, want_short, want_continued) = match cold {
        Some([sibling, short, continued]) => (sibling, short, continued),
        // Cold, each after nothing it could resume.
        None => {
            let (sibling, steps) = run_counting(&mut engine, 1, &sibling, LONG_OUTPUT);
            assert!(steps > 1, "a 2,250-token prompt prefilled in one step");
            forget(&mut engine);
            let (reply, _) = run_counting(&mut engine, 2, &short, LONG_OUTPUT);
            assert_eq!(
                reply.len(),
                LONG_OUTPUT as usize,
                "the short prompt stopped early"
            );
            forget(&mut engine);
            let continued = [&short[..], &reply[..10]].concat();
            let (continued, steps) = run_counting(&mut engine, 3, &continued, LONG_OUTPUT);
            assert!(steps > 1, "a 2,050-token prompt prefilled in one step");
            forget(&mut engine);
            (sibling, reply, continued)
        }
    };
    let continued = [&short[..], &want_short[..10]].concat();

    // Mid-prompt: the long prompt leaves a checkpoint at 2,048.
    let (_, steps) = run_counting(&mut engine, 11, &long, LONG_OUTPUT);
    assert!(steps > 1, "a 2,300-token prompt prefilled in one step");
    let (got, steps) = run_counting(&mut engine, 12, &sibling, LONG_OUTPUT);
    assert_eq!(steps, 1, "the sibling did not resume at the checkpoint");
    assert_eq!(got, want_sibling, "resuming mid-prompt changed the tokens");

    // At a checkpoint taken while decoding.
    forget(&mut engine);
    let (got, _) = run_counting(&mut engine, 13, &short, LONG_OUTPUT);
    assert_eq!(got, want_short, "a prompt served twice cold differs");
    let (got, steps) = run_counting(&mut engine, 14, &continued, LONG_OUTPUT);
    assert_eq!(
        steps, 1,
        "the continuation did not resume at the checkpoint"
    );
    assert_eq!(
        got[0], want_short[10],
        "a resumed sequence does not go on as the one it resumed did"
    );
    // And past the next boundary, where the resumed sequence is saved again.
    // The first of these is new, so that it leaves its checkpoint on the card
    // by getting there, and is still kept when the second resumes it.
    let growing: Vec<i32> = (0..5250).map(|i| token(8, i)).collect();
    let steps = [2250, 4350, 5250].map(|tokens| {
        let id = 1000 + tokens as u64;
        run_counting(&mut engine, id, &growing[..tokens], LONG_OUTPUT).1
    });
    assert_eq!(
        steps,
        [2, 2, 1],
        "a growing conversation did not resume where it was last saved"
    );
    println!(
        "resumed mid-prompt: tokens unchanged; resumed a decode-time checkpoint: {} of {} tokens \
         are a cold prefill's ({got:?} against {want_continued:?})",
        got.iter()
            .zip(&want_continued)
            .take_while(|(a, b)| a == b)
            .count(),
        got.len(),
    );
    Some([want_sibling, want_short, want_continued])
}

/// What one configuration generated, and how many steps it took.
struct Served {
    outputs: Vec<Vec<i32>>,
    steps: usize,
    multi_token_steps: usize,
}

/// Serve `prompts` together on one worker, greedy, to `tokens` tokens each.
fn serve(
    path: &std::path::Path,
    model: &ModelConfig,
    speculation: Speculation,
    drafts: u32,
    prompts: &[Vec<i32>],
    tokens: usize,
) -> Served {
    use llmcuda_engine::serving::worker::{Worker, WorkerId};
    let cache = CacheConfig::with_defaults(model.clone()).expect("cache configuration");
    let block = cache.attention_block_size();
    let scheduler = SchedulerConfig::new(
        4096,
        block,
        prompts.len() as u32,
        llmcuda_sched::config::DEFAULT_WATERMARK_FRACTION,
        drafts,
    )
    .expect("scheduler configuration");
    let mut worker = Worker::new(
        WorkerId(0),
        DeviceId::cuda(0),
        cache,
        scheduler,
        16_384 / block,
        prompts.len() as u32,
    );
    worker
        .bind_device_for_benchmark(
            path,
            model.clone(),
            ServingConfig {
                speculation,
                snapshot_slots: SnapshotArenaSize::NONE,
                ..ServingConfig::new(256)
            },
        )
        .expect("the worker binds");
    for (index, prompt) in prompts.iter().enumerate() {
        worker
            .admit_tokens(
                NewRequest {
                    id: RequestId(index as u64 + 1),
                    prompt_tokens: prompt.len() as u32,
                    max_output_tokens: tokens as u32 + 16,
                },
                prompt.clone(),
                Vec::new(),
                SamplingParams::GREEDY,
                None,
            )
            .expect("the request is admitted");
    }
    let mut served = Served {
        outputs: vec![Vec::new(); prompts.len()],
        steps: 0,
        multi_token_steps: 0,
    };
    while served.outputs.iter().any(|output| output.len() < tokens) {
        assert!(served.steps < 64 * prompts.len() + 64, "no progress");
        let step = worker.step_device().expect("the step runs");
        let mut emitted = vec![0usize; prompts.len()];
        for (id, token) in &step.generated {
            served.outputs[id.0 as usize - 1].push(*token);
            emitted[id.0 as usize - 1] += 1;
        }
        served.multi_token_steps += usize::from(emitted.iter().any(|count| *count > 1));
        served.steps += 1;
    }
    served
}

/// Drafting with the model's MTP block changes how many steps a request
/// takes and nothing else.
///
/// Two requests served together, without the block and with it: the
/// capture's prompt repeated, whose continuation a drafter can guess, and
/// a structureless one. The tokens emitted are the trunk's choices either
/// way; with the block some step has to have emitted more than one, or
/// nothing was tested.
///
/// The two runs are not the same arithmetic. A window is a pass of several
/// rows where plain decoding is steps of one, and the rows of a pass differ
/// from steps by a summation order (`qwen4_mtp.rs`), so a token chosen on a
/// near-tie may differ: the tokens are held equal up to the first such
/// place, which has to be past half of them, and the first is reported.
#[test]
fn mtp_drafting_emits_the_tokens_plain_decoding_does() {
    let Some((path, model)) = served() else {
        return;
    };
    let Some((_, golden)) = qwen4_common::model_and_golden() else {
        return;
    };
    const TOKENS: usize = 48;
    let capture = golden.tokens().to_vec();
    let periodic: Vec<i32> = capture.iter().copied().cycle().take(96).collect();
    let random: Vec<i32> = (0..40usize)
        .map(|i| ((i * 7919 + 4321) % (model.vocab_size as usize - 1000)) as i32)
        .collect();
    let prompts = vec![periodic, random];

    let plain = serve(&path, &model, Speculation::None, 0, &prompts, TOKENS);
    assert_eq!(
        plain.multi_token_steps, 0,
        "plain decoding emitted two tokens in a step"
    );
    let spec = serve(&path, &model, Speculation::Mtp, 3, &prompts, TOKENS);
    println!(
        "draft-mtp: {} steps ({} plain), {} of them emitting more than one token",
        spec.steps, plain.steps, spec.multi_token_steps
    );
    for (request, (got, want)) in spec.outputs.iter().zip(&plain.outputs).enumerate() {
        let same = got[..TOKENS]
            .iter()
            .zip(&want[..TOKENS])
            .take_while(|(a, b)| a == b)
            .count();
        println!("request {request}: {same} of {TOKENS} tokens are plain decoding's");
        assert!(
            same > TOKENS / 2,
            "drafting changed request {request}'s tokens at {same}: {:?} against {:?}",
            &got[..TOKENS],
            &want[..TOKENS]
        );
    }
    assert!(
        spec.multi_token_steps > 0,
        "the block's drafts were never kept"
    );
    assert!(
        spec.steps < plain.steps,
        "drafting took as many steps as plain decoding"
    );
}

/// An image's rows stand in the prompt: one image gives one answer, another
/// image another, and a text request served beside it is undisturbed.
#[test]
fn an_images_rows_stand_in_the_prompt() {
    use llmcuda_engine::image::{ImagePlacement, SequenceImage};
    use llmcuda_kernels::vision::preprocess;

    let Some((path, model)) = served() else {
        return;
    };
    let Some((_, golden)) = qwen4_common::model_and_golden() else {
        return;
    };
    let mmproj = std::env::var_os("LLMCUDA_QWEN4_MMPROJ")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let quant = path.parent().expect("the model is in a directory");
            quant.parent().unwrap_or(quant).join("mmproj-F16.gguf")
        });
    if !mmproj.exists() {
        println!("SKIPPED: {} is not on this host", mmproj.display());
        return;
    }
    let tower = {
        let file = llmcuda_gguf::GgufFile::open(&mmproj).expect("the projector parses");
        llmcuda_model::VisionConfig::from_gguf(&file, &model).expect("a projector for this model")
    };
    let image_token = model
        .get::<llmcuda_model::Qwen4Config>()
        .copied()
        .and_then(|q4| q4.engram)
        .expect("an n-gram embedding")
        .image_token as i32;
    let mut engine = engine_with(
        &path,
        &model,
        ServingConfig {
            snapshot_slots: SnapshotArenaSize::NONE,
            mmproj: Some(mmproj),
            max_image_patches: 256,
            ..ServingConfig::new(256)
        },
    );

    // 96x96 pixels: a 6x6 patch grid, nine tokens.
    let picture = |seed: u32| {
        let mut rgb = vec![0u8; 96 * 96 * 3];
        for y in 0..96u32 {
            for x in 0..96u32 {
                let i = ((y * 96 + x) * 3) as usize;
                let pixel = match seed {
                    // A gradient, and black and white bars.
                    1 => [
                        (x * 255 / 95) as u8,
                        (y * 255 / 95) as u8,
                        ((x + y) * 255 / 190) as u8,
                    ],
                    _ => [if (x / 16) % 2 == 0 { 255 } else { 0 }; 3],
                };
                rgb[i..i + 3].copy_from_slice(&pixel);
            }
        }
        preprocess(&tower, &rgb, 96, 96)
    };
    let text = golden.tokens().to_vec();
    let want_first = golden
        .logits()
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as i32;
    // The text, then the image: the prompt ends on it, so what follows is
    // the image's to decide.
    let tokens = picture(1).output_tokens(&tower) as usize;
    let mut prompt = text.clone();
    let start = prompt.len();
    prompt.extend(std::iter::repeat_n(image_token, tokens));
    let mut serve = |id: u64, seed: u32, beside: bool| {
        let image = picture(seed);
        let placement = ImagePlacement {
            start,
            grid_h: image.grid_h / tower.spatial_merge,
            grid_w: image.grid_w / tower.spatial_merge,
            content_hash: u64::from(seed),
        };
        engine
            .place_tokens(
                NewRequest {
                    id: RequestId(id),
                    prompt_tokens: prompt.len() as u32,
                    max_output_tokens: OUTPUT,
                },
                prompt.clone(),
                vec![SequenceImage {
                    placement,
                    image,
                    video: false,
                }],
                SamplingParams::GREEDY,
                None,
            )
            .unwrap_or_else(|failure| panic!("request {id} was not placed: {failure}"));
        let mut ids = vec![id];
        if beside {
            place(&mut engine, id + 100, &text, OUTPUT);
            ids.push(id + 100);
        }
        run(&engine, &ids)
    };
    let first = serve(1, 1, true);
    let again = serve(2, 1, false);
    let other = serve(3, 2, false);
    println!(
        "image 1: {:?}; image 2: {:?}; text beside: {:?}",
        first[&1], other[&3], first[&101]
    );
    assert_eq!(first[&1], again[&2], "one image, one prompt, two answers");
    assert_ne!(first[&1], other[&3], "another image changed nothing");
    assert_eq!(
        first[&101][0], want_first,
        "an image request disturbed its text neighbour"
    );
}
