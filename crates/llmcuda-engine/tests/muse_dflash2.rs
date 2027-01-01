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
//! - **A tensor-core verify pass gives a row its own bits.** Rows of three
//!   sequences in one [`MusePass::verify_many`] are, row for row, what
//!   one-row passes of it give, keys included; and batched drafting serves
//!   a request the same tokens with two others beside it as alone.
//!
//! Every test loads the model, so they take turns (`RESIDENT_MODEL`).
//! Needs a device and the model, the second the drafter
//! (`LLMCUDA_MUSE_DFLASH2`) and the capture (`muse_forward.rs` says how to
//! make it); SKIPS without them.
#![cfg(feature = "cuda")]

#[path = "golden.rs"]
mod golden;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use cudarc::driver::CudaSlice;
use llmcuda_backend::Backend;
use llmcuda_cache::CacheConfig;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::DeviceId;
use llmcuda_engine::drafting::{Kept, Wanted};
use llmcuda_engine::models::muse_glimmer::cuda::dflash2::MuseDflash2;
use llmcuda_engine::models::muse_glimmer::cuda::{
    MAX_VERIFY_ROWS, MuseModel, MusePass, MuseState, Tap,
};
use llmcuda_engine::{Engine, SamplingParams, ServingConfig, SnapshotArenaSize, Speculation};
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

/// Only a prompt's last piece has its logits read, so an earlier one runs
/// the last layer as far as its caches (`MusePass::prefill`). What follows
/// must not be able to tell: the last piece's logits and the decode steps
/// after it are, bit for bit, those of a prompt whose every piece ran whole.
/// So with the drafter tapping the prompt's last window as the server has it
/// do, and the block it then drafts is the same.
///
/// The cuts take both of the forward's products: pieces of 512 rows and
/// more, whole multiples of the library's padding and not, and narrower
/// ones, which `hgemm` splits in several ways.
#[test]
fn a_piece_nobody_samples_from_leaves_the_caches_a_whole_one_does() {
    const STEPS: usize = 3;
    let _resident = RESIDENT_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return;
    }
    let Some(model_path) = path("LLMCUDA_MUSE_MODEL", DEFAULT_MODEL, "Muse model") else {
        return;
    };
    let file = Arc::new(GgufFile::open(&model_path).expect("the model parses"));
    let ctx = Cuda::open(0).expect("device 0");
    let stream = Cuda::default_stream(&ctx);
    let model = MuseModel::load(&ctx, &stream, &file).expect("the model loads");
    let vocab = model.vocab();
    let mut pass = MusePass::new(&stream, &model, 2048, 8192).unwrap();
    let mut drafter = path("LLMCUDA_MUSE_DFLASH2", DEFAULT_DRAFTER, "Muse drafter").map(|p| {
        let drafter = Arc::new(GgufFile::open(&p).expect("the drafter parses"));
        MuseDflash2::load(&ctx, &stream, &drafter, &file, &model, 2048).expect("the drafter loads")
    });

    // A prompt cut so: its last row's logits, those of the steps after it,
    // and the drafts that follow. `whole` runs every piece to its end.
    let mut run = |cut: &[usize], whole: bool, drafted: bool| {
        let tokens = prompt(cut.iter().sum());
        let mut state = MuseState::new(&stream, &model, 8192).unwrap();
        let mut drafter = drafter.as_mut().filter(|_| drafted);
        let mut context = drafter
            .as_ref()
            .map(|d| d.new_context(&stream).expect("a drafter context"));
        let mut rows = Vec::new();
        let mut from = 0;
        for &n in cut {
            let last = from + n == tokens.len();
            let piece = &tokens[from..from + n];
            let window = drafter.as_ref().map_or(0, |d| d.window());
            let skip = tokens.len().saturating_sub(window).saturating_sub(from);
            match (&mut drafter, &mut context) {
                (Some(d), Some(context)) if skip < n => {
                    let mut tap = |layer: usize, h: &CudaSlice<f32>| {
                        d.tap(&stream, &model, layer, h, skip, n - skip)
                    };
                    pass.prefill(&stream, &model, &mut state, piece, last, Some(&mut tap))
                        .unwrap();
                    let position = from + skip;
                    if context.end() != position {
                        context.restart(position);
                    }
                    let kept = Kept {
                        context,
                        first: 0,
                        rows: n - skip,
                        position,
                    };
                    d.inject_many(&stream, &model, &mut [kept]).unwrap();
                }
                _ => {
                    let mut seen = |_: usize, _: &CudaSlice<f32>| Ok(());
                    let tap: Option<Tap<'_>> = if whole { Some(&mut seen) } else { None };
                    pass.prefill(&stream, &model, &mut state, piece, last, tap)
                        .unwrap();
                }
            }
            from += n;
        }
        let mut read = |pass: &MusePass| {
            let mut row = vec![0.0f32; vocab];
            Cuda::copy_to_host(&stream, pass.logits(), 0, &mut row).unwrap();
            assert!(row.iter().all(|v| v.is_finite()), "logits of {cut:?}");
            rows.push(bits(&row));
        };
        read(&pass);
        let mut drafts = Vec::new();
        if let (Some(d), Some(context)) = (&mut drafter, &mut context) {
            let block = Wanted {
                context,
                last: 40_171,
                position: tokens.len(),
                most: 4,
                drafts: &mut drafts,
            };
            d.draft_many(&stream, &model, &mut [block], 0.0).unwrap();
            assert!(!drafts.is_empty(), "nothing drafted after {cut:?}");
        }
        for step in 0..STEPS {
            let token = [40_171 + 977 * step as u32];
            pass.decode(&stream, &model, &mut [&mut state], &token)
                .unwrap();
            read(&pass);
        }
        (rows, drafts)
    };
    let cuts: [&[usize]; 8] = [
        &[19],
        &[700],
        &[2048],
        &[2048, 2048, 700],
        &[512, 576, 1000, 33],
        &[1984, 1, 1300],
        &[64, 300, 7, 511],
        &[200, 129, 256, 90, 128],
    ];
    for cut in cuts {
        for drafted in [false, true] {
            let (want, want_drafts) = run(cut, true, drafted);
            let (got, drafts) = run(cut, false, drafted);
            for (row, (got, want)) in got.iter().zip(&want).enumerate() {
                let differ = got.iter().zip(want).filter(|(a, b)| a != b).count();
                assert_eq!(
                    differ, 0,
                    "{cut:?}, drafted {drafted}: logits {row} after the prompt differ"
                );
            }
            assert_eq!(drafts, want_drafts, "{cut:?}: another block drafted");
        }
        println!("{cut:?}: the same bits");
    }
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
    let engine = Engine::new(&[DeviceId::cuda(0)], cache, sched, 16_384 / block, slots);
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

/// Rows of three sequences in one tensor-core verify pass, runs of 5, 3
/// and 8 at three depths past the rings' wrap, are row for row the bits
/// of one-row passes of the same kind; after the second run is taken back
/// to its first row, a further pass of a row each is too, so the keys
/// each row left are its own. The decode step sums in another order: how
/// often its choice is the same is printed, not held.
#[test]
fn a_tensor_core_verify_pass_gives_each_row_its_own_bits() {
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
    let mut pass = MusePass::with_rows(&stream, &model, 512, 8192, MAX_VERIFY_ROWS).unwrap();
    let starts: Vec<Vec<u32>> = [(2300, 0), (4400, 17), (2700, 29)]
        .into_iter()
        .map(|(len, shift)| {
            prompt(len)
                .into_iter()
                .map(|t| (t + shift) % 100_000)
                .collect()
        })
        .collect();
    let counts = [5usize, 3, 8];
    let windows: Vec<Vec<u32>> = counts
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            (0..c as u32)
                .map(|j| 4321 + 977 * j + 31 * i as u32)
                .collect()
        })
        .collect();
    let tokens: Vec<u32> = windows.concat();
    assert_eq!(tokens.len(), MAX_VERIFY_ROWS);
    let fresh = |pass: &mut MusePass| -> Vec<MuseState> {
        starts
            .iter()
            .map(|start| {
                let mut state = MuseState::new(&stream, &model, 8192).unwrap();
                for piece in start.chunks(512) {
                    pass.prefill(&stream, &model, &mut state, piece, false, None)
                        .unwrap();
                }
                state
            })
            .collect()
    };
    let logits = |pass: &MusePass, rows: usize| -> Vec<f32> {
        let mut got = vec![0.0f32; rows * vocab];
        Cuda::copy_to_host(&stream, pass.logits(), 0, &mut got).unwrap();
        got
    };

    let mut together = fresh(&mut pass);
    {
        let mut refs: Vec<&mut MuseState> = together.iter_mut().collect();
        pass.verify_many(&stream, &model, &mut refs, &tokens, &counts, None)
            .unwrap();
    }
    let got = logits(&pass, tokens.len());
    let mut alone = fresh(&mut pass);
    let mut row = 0;
    for (i, state) in alone.iter_mut().enumerate() {
        for &token in &windows[i] {
            pass.verify_many(&stream, &model, &mut [&mut *state], &[token], &[1], None)
                .unwrap();
            assert_eq!(
                bits(&got[row * vocab..][..vocab]),
                bits(&logits(&pass, 1)),
                "row {row} (sequence {i}) of a pass of three sequences is not its own"
            );
            row += 1;
        }
    }

    // The second run taken back to its first row, in both; then a row each.
    let back = starts[1].len() + 1;
    assert!(together[1].rewind_in_place(&model, back));
    assert!(alone[1].rewind_in_place(&model, back));
    let next = [7001u32, 7002, 7003];
    {
        let mut refs: Vec<&mut MuseState> = together.iter_mut().collect();
        pass.verify_many(&stream, &model, &mut refs, &next, &[1, 1, 1], None)
            .unwrap();
    }
    let got = logits(&pass, 3);
    for (i, state) in alone.iter_mut().enumerate() {
        pass.verify_many(
            &stream,
            &model,
            &mut [&mut *state],
            &next[i..=i],
            &[1],
            None,
        )
        .unwrap();
        assert_eq!(
            bits(&got[i * vocab..][..vocab]),
            bits(&logits(&pass, 1)),
            "sequence {i}'s row after a taken-back run is not its own"
        );
    }

    // The decode step's rows at the same positions.
    let mut stepped = fresh(&mut pass);
    let mut agree = 0;
    let mut worst = 0.0f32;
    let mut row = 0;
    let all = {
        let mut verified = fresh(&mut pass);
        let mut refs: Vec<&mut MuseState> = verified.iter_mut().collect();
        pass.verify_many(&stream, &model, &mut refs, &tokens, &counts, None)
            .unwrap();
        logits(&pass, tokens.len())
    };
    for (i, state) in stepped.iter_mut().enumerate() {
        for &token in &windows[i] {
            pass.decode(&stream, &model, &mut [&mut *state], &[token])
                .unwrap();
            let want = logits(&pass, 1);
            let got = &all[row * vocab..][..vocab];
            let argmax = |x: &[f32]| {
                x.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
            };
            agree += usize::from(argmax(got) == argmax(&want));
            for (a, b) in got.iter().zip(&want) {
                worst = worst.max((a - b).abs());
            }
            row += 1;
        }
    }
    println!(
        "a pass of 16 rows of three sequences: every row its own bits; against the decode \
         step, {agree} of {row} choices the same, logits within {worst:.3e}"
    );
}

/// Batched drafting serves a request the same tokens with two others
/// beside it as alone: every row of a verify pass is the tensor-core
/// product's at its position, whatever else the pass holds and however
/// many drafts each sequence had room for.
#[test]
fn batched_drafting_gives_a_request_its_tokens_at_any_concurrency() {
    let _resident = RESIDENT_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model_path, model, drafter, capture)) = served() else {
        return;
    };
    let requests = three(&capture);
    let batched = ServingConfig {
        snapshot_slots: SnapshotArenaSize::NONE,
        speculation: Speculation::DFlash,
        dflash_gguf: Some(drafter),
        dflash_batched: true,
        ..ServingConfig::new(2048)
    };
    let together = {
        let mut engine = engine_slots(&model_path, &model, batched.clone(), 3);
        serve_together(&mut engine, &requests, 1)
    };
    let mut alone = Vec::new();
    let mut steps_alone = Vec::new();
    {
        let mut engine = engine_slots(&model_path, &model, batched, 3);
        for (i, request) in requests.iter().enumerate() {
            let (mut tokens, steps) =
                serve_together(&mut engine, std::slice::from_ref(request), 10 + i as u64);
            alone.push(tokens.remove(0));
            steps_alone.push(steps);
        }
    }
    println!(
        "three requests of {:?} tokens: {} steps together, {:?} alone",
        together.0.iter().map(Vec::len).collect::<Vec<_>>(),
        together.1,
        steps_alone
    );
    assert_eq!(
        together.0, alone,
        "a request's tokens depend on what is beside it"
    );
    assert_eq!(
        together.0[0].len(),
        128,
        "the longest request stopped early"
    );
    assert!(
        together.1 * 4 < 128 * 3,
        "three requests drafting together took {} steps for 128 tokens",
        together.1
    );
}
