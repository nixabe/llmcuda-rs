//! `muse-glimmer` with its DFlash2 drafter: the verify pass a drafted step
//! is checked by, and serving with the drafter against serving without.
//!
//! - **The verify pass is the decode step.** Rows `[token, drafts..]` of
//!   one sequence through [`MusePass::verify`] give, row for row, the bits
//!   decode steps at those positions give — logits and the keys left for
//!   the next step — and a step after a window whose last rows were not
//!   kept is the step that follows the kept ones.
//! - **A drafter changes no token.** One engine serves a prompt with the
//!   drafter and one without; the tokens are the same, and the drafted
//!   engine emits them in fewer steps: the drafter's reading of the trunk
//!   (its taps, the block's mask, its rotation, its selector) is right
//!   enough to be accepted. Again over a long sequence in narrow passes,
//!   whose drafter context starts where the prompt's last window does,
//!   slides along its buffers as the sequence grows, and stops at a
//!   retention boundary; and again with three requests at once, which
//!   step together without drafting until one is left, and that one
//!   drafts on the context its plain steps kept.
//!
//! Every test loads the model, so they take turns (`RESIDENT_MODEL`).
//! Needs a device and the model, the second the drafter
//! (`LLMCUDA_MUSE_DFLASH2`) and the capture (`muse_forward.rs` says how to
//! make it); SKIPS without them.
#![cfg(feature = "cuda")]

#[path = "golden.rs"]
mod golden;

use std::path::PathBuf;
use std::sync::Mutex;

use llmcuda_backend::Backend;
use llmcuda_cache::CacheConfig;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::muse::{MuseModel, MusePass, MuseState};
use llmcuda_engine::{
    Engine, RouterConfig, SamplingParams, ServingConfig, SnapshotArenaSize, Speculation,
};
use llmcuda_gguf::GgufFile;
use llmcuda_model::ModelConfig;
use llmcuda_sched::SchedulerConfig;
use llmcuda_sched::config::DEFAULT_WATERMARK_FRACTION;
use llmcuda_sched::request::{NewRequest, RequestId};

const DEFAULT_MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
);
const DEFAULT_DRAFTER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
);
const DEFAULT_GOLDEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.golden/muse-golden.bin");

/// Held by each test while its model is resident.
static RESIDENT_MODEL: Mutex<()> = Mutex::new(());

fn path(var: &str, default: &str, what: &str) -> Option<PathBuf> {
    let path = std::env::var_os(var).map_or_else(|| default.into(), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no {what} at {}", path.display());
        return None;
    }
    Some(path)
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Tokens that do not repeat, so no two rows of a pass are alike.
fn prompt(len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| ((i * 7919 + 1234) % 100_000) as u32)
        .collect()
}

#[test]
fn a_verify_pass_is_the_decode_step_bit_for_bit() {
    let _resident = RESIDENT_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return;
    }
    let Some(model_path) = path("LLMCUDA_MUSE_MODEL", DEFAULT_MODEL, "Muse model") else {
        return;
    };
    let file = GgufFile::open(&model_path).expect("the model parses");
    let ctx = Cuda::open(0).expect("device 0");
    let stream = Cuda::default_stream(&ctx);
    let model = MuseModel::load(&ctx, &stream, &file).expect("the model loads");
    let vocab = model.vocab();
    let mut pass = MusePass::new(&stream, &model, 512, 8192).unwrap();
    // Past the rings, so they have wrapped.
    let start = prompt(4400);
    let window: Vec<u32> = (0..8).map(|i| 4321 + 977 * i).collect();
    let fill = |state: &mut MuseState, pass: &mut MusePass| {
        for piece in start.chunks(512) {
            pass.prefill(&stream, &model, state, piece, false, None)
                .unwrap();
        }
    };

    // Decode steps, a row of logits each.
    let mut stepped = MuseState::new(&stream, &model, 8192).unwrap();
    fill(&mut stepped, &mut pass);
    let mut want = Vec::new();
    for &token in &window {
        pass.decode(&stream, &model, &mut [&mut stepped], &[token])
            .unwrap();
        let mut row = vec![0.0f32; vocab];
        Cuda::copy_to_host(&stream, pass.logits(), 0, &mut row).unwrap();
        want.push(row);
    }

    // The same rows as one verify pass, at every width.
    for width in [1, 2, 5, 8] {
        let mut verified = MuseState::new(&stream, &model, 8192).unwrap();
        fill(&mut verified, &mut pass);
        pass.verify(&stream, &model, &mut verified, &window[..width], None)
            .unwrap();
        assert_eq!(verified.position(), start.len() + width);
        let mut got = vec![0.0f32; width * vocab];
        Cuda::copy_to_host(&stream, pass.logits(), 0, &mut got).unwrap();
        for (row, want) in want.iter().enumerate().take(width) {
            assert_eq!(
                bits(&got[row * vocab..][..vocab]),
                bits(want),
                "row {row} of a verify pass of {width} is not the decode step's"
            );
        }
    }

    // A window of eight of which three are kept, then the steps after the
    // third: the rows written past the kept ones change nothing.
    let mut taken_back = MuseState::new(&stream, &model, 8192).unwrap();
    fill(&mut taken_back, &mut pass);
    let mut wrong = window.clone();
    for t in &mut wrong[3..] {
        *t += 11;
    }
    pass.verify(&stream, &model, &mut taken_back, &wrong, None)
        .unwrap();
    assert!(taken_back.rewind_in_place(&model, start.len() + 3));
    for (row, &token) in window.iter().enumerate().skip(3) {
        pass.decode(&stream, &model, &mut [&mut taken_back], &[token])
            .unwrap();
        let mut got = vec![0.0f32; vocab];
        Cuda::copy_to_host(&stream, pass.logits(), 0, &mut got).unwrap();
        assert_eq!(
            bits(&got),
            bits(&want[row]),
            "the step at row {row} after a taken-back window differs"
        );
    }
    println!(
        "verify passes of 1, 2, 5 and 8 rows and a taken-back window: every row the decode \
         step's bits"
    );
}

/// The capture's prompt, the model, and the drafter; None, having said
/// why, without them.
fn served() -> Option<(PathBuf, ModelConfig, PathBuf, Vec<i32>)> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return None;
    }
    let model_path = path("LLMCUDA_MUSE_MODEL", DEFAULT_MODEL, "Muse model")?;
    let drafter = path("LLMCUDA_MUSE_DFLASH2", DEFAULT_DRAFTER, "Muse drafter")?;
    let gpath = path("LLMCUDA_MUSE_GOLDEN", DEFAULT_GOLDEN, "Muse capture")?;
    let golden = golden::Golden::load(gpath).expect("the capture loads");
    let file = GgufFile::open(&model_path).expect("the model parses");
    let model = ModelConfig::from_gguf(&file).expect("the configuration reads");
    Some((model_path, model, drafter, golden.tokens().to_vec()))
}

fn engine(path: &std::path::Path, model: &ModelConfig, serving: ServingConfig) -> Engine {
    engine_slots(path, model, serving, 1)
}

/// One card serving the model with `slots` sequences at once, seven drafts
/// a step.
fn engine_slots(
    path: &std::path::Path,
    model: &ModelConfig,
    serving: ServingConfig,
    slots: u32,
) -> Engine {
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

/// Serve `prompt` alone: its tokens, and the steps it took.
fn serve(engine: &mut Engine, prompt: &[i32], output: u32) -> (Vec<i32>, usize) {
    engine
        .place_tokens(
            NewRequest {
                id: RequestId(1),
                prompt_tokens: prompt.len() as u32,
                max_output_tokens: output,
            },
            prompt.to_vec(),
            Vec::new(),
            SamplingParams::GREEDY,
            None,
        )
        .unwrap_or_else(|failure| panic!("the request was not placed: {failure}"));
    let (mut tokens, mut steps, mut done) = (Vec::new(), 0usize, false);
    while !done {
        steps += 1;
        assert!(steps < 500, "the request did not complete");
        for (_, step) in engine.step_devices().expect("the step runs") {
            tokens.extend(step.generated.iter().map(|&(_, t)| t));
            done |= !step.completed.is_empty();
        }
    }
    (tokens, steps)
}

/// Serve `requests` — a prompt and an output length each — placed
/// together, as requests `first`, `first + 1`, ...: each one's tokens, and
/// the steps until the last completed.
fn serve_together(
    engine: &mut Engine,
    requests: &[(Vec<i32>, u32)],
    first: u64,
) -> (Vec<Vec<i32>>, usize) {
    for (i, (prompt, output)) in requests.iter().enumerate() {
        engine
            .place_tokens(
                NewRequest {
                    id: RequestId(first + i as u64),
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
                tokens[(id.0 - first) as usize].push(token);
            }
            done += step.completed.len();
        }
    }
    (tokens, steps)
}

/// Three requests: the capture's prompt, whose list a drafter follows,
/// asked for the most, and two of the same tokens from other starting
/// points, which share no prefix with it, asked for less.
fn three(capture: &[i32]) -> Vec<(Vec<i32>, u32)> {
    let from = |by: usize| -> Vec<i32> {
        capture
            .iter()
            .cycle()
            .skip(by)
            .take(capture.len())
            .copied()
            .collect()
    };
    vec![(capture.to_vec(), 128), (from(5), 24), (from(11), 48)]
}

#[test]
fn a_drafter_changes_no_token_and_saves_steps() {
    let _resident = RESIDENT_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    // "The capital of France is Paris. ... The capital of Japan is": a list
    // the trunk goes on with, which a drafter can follow.
    let Some((model_path, model, drafter, capture)) = served() else {
        return;
    };
    const OUTPUT: u32 = 64;

    let plain = {
        let mut engine = engine(
            &model_path,
            &model,
            ServingConfig {
                snapshot_slots: SnapshotArenaSize::NONE,
                ..ServingConfig::new(2048)
            },
        );
        serve(&mut engine, &capture, OUTPUT)
    };
    let drafted = {
        let mut engine = engine(
            &model_path,
            &model,
            ServingConfig {
                snapshot_slots: SnapshotArenaSize::NONE,
                speculation: Speculation::DFlash,
                dflash_gguf: Some(drafter),
                ..ServingConfig::new(2048)
            },
        );
        serve(&mut engine, &capture, OUTPUT)
    };
    println!(
        "{} tokens: {} steps plain, {} drafted\n{:?}",
        plain.0.len(),
        plain.1,
        drafted.1,
        plain.0
    );
    assert_eq!(drafted.0, plain.0, "the drafter changed the tokens");
    assert!(
        drafted.1 * 4 < plain.1 * 3,
        "the drafter saved fewer than a quarter of the steps ({} against {})",
        drafted.1,
        plain.1
    );
}

/// Over a long sequence in passes of 64 rows: a prompt of 4,000 tokens,
/// of which only the last window's (from 1,952) is tapped; 256 tokens
/// after it, which cross the retention boundary at 4,096 — no verify pass
/// spans one — and outgrow the drafter's buffers (2,048 positions and two
/// passes' rows, 2,208), which slide.
#[test]
fn a_drafter_keeps_its_window_through_a_long_sequence() {
    let _resident = RESIDENT_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model_path, model, drafter, capture)) = served() else {
        return;
    };
    const OUTPUT: u32 = 256;
    let long: Vec<i32> = capture.iter().copied().cycle().take(4000).collect();
    let serving = |speculation, dflash_gguf| ServingConfig {
        snapshot_slots: SnapshotArenaSize::dense(6),
        speculation,
        dflash_gguf,
        ..ServingConfig::new(64)
    };
    let plain = {
        let mut engine = engine(&model_path, &model, serving(Speculation::None, None));
        serve(&mut engine, &long, OUTPUT)
    };
    let drafted = {
        let mut engine = engine(
            &model_path,
            &model,
            serving(Speculation::DFlash, Some(drafter)),
        );
        serve(&mut engine, &long, OUTPUT)
    };
    println!(
        "{} tokens after 4,000: {} steps plain, {} drafted",
        plain.0.len(),
        plain.1,
        drafted.1
    );
    assert_eq!(plain.0.len(), OUTPUT as usize, "the sequence stopped early");
    assert_eq!(drafted.0, plain.0, "the drafter changed the tokens");
    assert!(
        drafted.1 * 4 < plain.1 * 3,
        "the drafter saved fewer than a quarter of the steps ({} against {})",
        drafted.1,
        plain.1
    );
}

/// Three requests at once with a drafter: while two or three decode they
/// step together without drafting, tapped, and the last one left drafts
/// on the context those plain steps kept. Every token is plain decoding's,
/// and the drafted engine takes fewer steps.
#[test]
fn sequences_decoding_together_draft_only_when_one_is_left() {
    let _resident = RESIDENT_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model_path, model, drafter, capture)) = served() else {
        return;
    };
    let requests = three(&capture);
    let serving = |speculation, dflash_gguf| ServingConfig {
        snapshot_slots: SnapshotArenaSize::NONE,
        speculation,
        dflash_gguf,
        ..ServingConfig::new(2048)
    };
    let plain = {
        let mut engine = engine_slots(&model_path, &model, serving(Speculation::None, None), 3);
        serve_together(&mut engine, &requests, 1)
    };
    let drafted = {
        let mut engine = engine_slots(
            &model_path,
            &model,
            serving(Speculation::DFlash, Some(drafter)),
            3,
        );
        serve_together(&mut engine, &requests, 1)
    };
    println!(
        "three requests of {:?} tokens: {} steps plain, {} with a drafter",
        plain.0.iter().map(Vec::len).collect::<Vec<_>>(),
        plain.1,
        drafted.1
    );
    assert_eq!(drafted.0, plain.0, "the drafter changed the tokens");
    assert!(
        drafted.1 * 10 < plain.1 * 9,
        "the last request left saved too few steps ({} against {})",
        drafted.1,
        plain.1
    );
}
