//! `muse-glimmer` through the serving path: the engine, its scheduler and
//! pager, and the architecture's own device runtime (`muse::serve`) behind
//! the worker.
//!
//! The forward is gated elsewhere (`muse_forward.rs`). This is the layer
//! above it: a request placed through `Engine::place_tokens` prefills, emits
//! its first token with the last prompt row, decodes in steps shared with
//! other requests, stops at its output cap, and frees its place — and what
//! it generates does not depend on who it shared a step with. Then prefix
//! reuse: a sequence that ends stays on the device, and a request that
//! begins as it did resumes it.
//!
//! Every test loads the model, so they take turns (`RESIDENT_MODEL`).
//!
//! Needs a device and the model, and the first test its capture
//! (`muse_forward.rs` says how to make it); SKIPS without them.
#![cfg(feature = "cuda")]

mod crowded;
#[path = "golden.rs"]
mod golden;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;

use llmcuda_backend::Backend;
use llmcuda_cache::CacheConfig;
use llmcuda_cuda::{Cuda, device::driver_available};
use llmcuda_engine::DeviceId;
use llmcuda_engine::image::{ImagePlacement, SequenceImage};
use llmcuda_engine::serving::runtime::RuntimeError;
use llmcuda_engine::{Engine, SamplingParams, ServingConfig, SnapshotArenaSize};
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::muse_vision::preprocess_image;
use llmcuda_kernels::vision::PreprocessedImage;
use llmcuda_model::{ModelConfig, MuseConfig, MuseVisionConfig};
use llmcuda_sched::SchedulerConfig;
use llmcuda_sched::request::{NewRequest, RequestId};

const DEFAULT_MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
);
const DEFAULT_GOLDEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.golden/muse-golden.bin");

const OUTPUT: u32 = 6;

/// Held by each test while its engine is bound: two models and their
/// caches at once do not fit the card.
static RESIDENT_MODEL: Mutex<()> = Mutex::new(());

/// The model's path and configuration, or `None` with a `SKIPPED` line.
fn served() -> Option<(PathBuf, ModelConfig)> {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return None;
    }
    let path =
        std::env::var_os("LLMCUDA_MUSE_MODEL").map_or_else(|| DEFAULT_MODEL.into(), PathBuf::from);
    if !path.exists() {
        println!("SKIPPED: no Muse model at {}", path.display());
        return None;
    }
    let file = GgufFile::open(&path).expect("the model parses");
    let model = ModelConfig::from_gguf(&file).expect("the configuration reads");
    assert!(
        model.has::<llmcuda_model::MuseConfig>(),
        "{} is not muse-glimmer",
        path.display()
    );
    Some((path, model))
}

/// One card serving the model with three slots.
fn engine_with(path: &std::path::Path, model: &ModelConfig, serving: ServingConfig) -> Engine {
    engine_over(path, model, serving, 16_384)
}

/// The same over a context of so many positions, a step's prefill grant
/// capped at the retention interval as the server caps it.
fn engine_over(
    path: &std::path::Path,
    model: &ModelConfig,
    serving: ServingConfig,
    context: u32,
) -> Engine {
    let cache = CacheConfig::with_defaults(model.clone()).expect("cache configuration");
    let block = cache.attention_block_size();
    let sched = SchedulerConfig::with_defaults(4096, block, 3)
        .expect("scheduler configuration")
        .with_prefill_slice(cache.gdn_retention_interval());
    let engine = Engine::new(&[DeviceId::cuda(0)], cache, sched, context / block, 3);
    let started = std::time::Instant::now();
    engine
        .bind_devices(path, model.clone(), serving)
        .unwrap_or_else(|(worker, failure)| panic!("{worker} failed to bind: {failure}"));
    println!("bound in {:.0} s", started.elapsed().as_secs_f64());
    engine
}

/// What the card has free and what it has in all, in bytes.
fn memory() -> (u64, u64) {
    let card = Cuda::open(0).expect("device 0");
    let memory = Cuda::memory_info(&card).expect("the card says");
    (memory.free, memory.total)
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1u32 << 30)
}

fn place(engine: &mut Engine, id: u64, prompt: &[i32], output: u32) {
    place_with(engine, id, prompt, Vec::new(), output);
}

fn place_with(
    engine: &mut Engine,
    id: u64,
    prompt: &[i32],
    images: Vec<SequenceImage>,
    output: u32,
) {
    engine
        .place_tokens(
            NewRequest {
                id: RequestId(id),
                prompt_tokens: prompt.len() as u32,
                max_output_tokens: output,
            },
            prompt.to_vec(),
            images,
            SamplingParams::GREEDY,
            None,
        )
        .unwrap_or_else(|failure| panic!("request {id} was not placed: {failure}"));
}

/// Request `id`, placed for `positions` with so many `pictures`, is refused for
/// want of room, and the card has as much free after as before: nothing that
/// is kept went for it. Each picture is encoded in a step of its own, before
/// the one that would begin the request.
fn is_refused_at_no_cost(engine: &Engine, id: u64, positions: usize, pictures: usize) {
    let (before, _) = memory();
    for _ in 0..pictures {
        for (_, step) in engine.step_devices().expect("the step runs") {
            assert!(step.refused.is_empty() && step.begun.is_empty());
        }
    }
    let steps = engine.step_devices().expect("the step runs");
    let mut refused = steps.iter().flat_map(|(_, step)| &step.refused);
    let (who, why) = refused.next().expect("it is refused");
    let (after, _) = memory();
    println!("{why}; {:.2} GiB free, then {:.2}", gib(before), gib(after));
    assert_eq!(*who, RequestId(id));
    assert!(matches!(why, RuntimeError::NoRoom { positions: asked } if *asked == positions));
    assert!(after.abs_diff(before) < 64 << 20, "matrices went for it");
}

/// Step until every request in `ids` has completed, whatever else runs beside
/// them; their tokens by request.
fn run(engine: &Engine, ids: &[u64]) -> BTreeMap<u64, Vec<i32>> {
    run_begun(engine, ids).0
}

/// [`run`], and how many of its prompt's tokens each request that began
/// meanwhile found computed already.
fn run_begun(engine: &Engine, ids: &[u64]) -> (BTreeMap<u64, Vec<i32>>, BTreeMap<u64, u32>) {
    let mut begun = BTreeMap::new();
    let mut generated: BTreeMap<u64, Vec<i32>> = ids.iter().map(|id| (*id, Vec::new())).collect();
    let mut done = 0;
    for _ in 0..200 {
        for (_, step) in engine.step_devices().expect("the step runs") {
            assert!(step.refused.is_empty(), "refused: {:?}", step.refused);
            begun.extend(step.begun.iter().map(|&(id, reused)| (id.0, reused)));
            for (id, token) in step.generated {
                generated.entry(id.0).and_modify(|all| all.push(token));
            }
            let ours = step.completed.iter().filter(|id| ids.contains(&id.0));
            done += ours.count();
        }
        if done == ids.len() {
            return (generated, begun);
        }
    }
    panic!("{done} of {} requests completed", ids.len());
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
            assert!(step.refused.is_empty(), "refused: {:?}", step.refused);
            for (_, token) in step.generated {
                first.get_or_insert(steps);
                generated.push(token);
            }
            done |= !step.completed.is_empty();
        }
    }
    (generated, first.expect("a token was emitted"))
}

#[test]
fn requests_prefill_decode_and_complete_through_the_engine() {
    let _resident = RESIDENT_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some((path, model)) = served() else {
        return;
    };
    let gpath = std::env::var_os("LLMCUDA_MUSE_GOLDEN")
        .map_or_else(|| DEFAULT_GOLDEN.into(), PathBuf::from);
    if !gpath.exists() {
        println!("SKIPPED: no Muse capture at {}", gpath.display());
        return;
    }
    let golden = golden::Golden::load(gpath).expect("the capture loads");
    let mut engine = engine_with(
        &path,
        &model,
        ServingConfig {
            snapshot_slots: SnapshotArenaSize::NONE,
            ..ServingConfig::new(2048)
        },
    );

    let capture = golden.tokens().to_vec();
    let logits = golden.f32("result_output");
    let last = &logits[logits.len() - model.vocab_size as usize..];
    let want_first = last
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as i32;
    // A second prompt of another length: a ragged prefill beside the first,
    // and a different neighbour in every decode step.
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
        assert_eq!(tokens.len(), OUTPUT as usize, "request {id}");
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

/// A sequence that ends is resumed by a request that begins as it did.
///
/// One engine, checkpoints every 2,048 positions. Each prompt is first
/// served with nothing kept that it could resume — three short strangers
/// served together push every kept sequence out, and share no first token
/// with anything after them — and then again after a sequence it shares a
/// prefix with:
///
/// - **at a checkpoint**: a prompt sharing its first 2,100 tokens with a
///   4,400-token one. The first read 2,300 positions past what they share,
///   more than its rings can go back over, so the second resumes at the
///   checkpoint the first left at 2,048 mid-prefill and prefills the rest
///   in one step. Both ways the rows are cut into the same passes, so the
///   tokens are the same to the bit;
/// - **in place**: a conversation's next turn, the 2,040-token prompt and
///   ten of the tokens it generated, resumes at its last token with the
///   rings as they stand. Those ten rows were decode steps, which a cold
///   prefill runs as one wide pass, and the two round differently: what is
///   held is that it resumed, and that it goes on with the token the first
///   sequence went on with.
#[test]
fn a_served_prefix_is_resumed_and_changes_no_token() {
    resumes(SnapshotArenaSize::dense(6), 0);
}

/// The same with the checkpoints in the card's own memory and none in the
/// host's.
#[test]
fn a_served_prefix_is_resumed_from_a_checkpoint_on_the_card() {
    resumes(SnapshotArenaSize::NONE, 6);
}

/// The same with one on the card and the rest in host memory, so that the
/// long prompt's two are one of each.
#[test]
fn a_served_prefix_is_resumed_with_checkpoints_in_both_places() {
    resumes(SnapshotArenaSize::dense(5), 1);
}

fn resumes(in_host: SnapshotArenaSize, vram_checkpoints: usize) {
    let _resident = RESIDENT_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some((path, model)) = served() else {
        return;
    };
    const LONG_OUTPUT: u32 = 12;
    let long: Vec<i32> = (0..4400).map(|i| token(1, i)).collect();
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
            snapshot_slots: in_host,
            vram_checkpoints,
            ..ServingConfig::new(2048)
        },
    );
    let mut next_id = 100u64;
    // Three live sequences leave no room for a kept one, and the runtime
    // keeps no more than it has slots.
    let mut forget = |engine: &mut Engine| {
        let ids: Vec<u64> = (0..3).map(|i| next_id + i).collect();
        next_id += 3;
        for (id, prompt) in ids.iter().zip(&strangers) {
            place(engine, *id, prompt, 2);
        }
        run(engine, &ids);
    };

    // Cold, each after nothing it could resume.
    let (want_sibling, steps) = run_counting(&mut engine, 1, &sibling, LONG_OUTPUT);
    assert!(steps > 1, "a 2,250-token prompt prefilled in one step");
    forget(&mut engine);
    let (want_short, _) = run_counting(&mut engine, 2, &short, LONG_OUTPUT);
    assert_eq!(
        want_short.len(),
        LONG_OUTPUT as usize,
        "the short prompt stopped early"
    );
    forget(&mut engine);

    // At a checkpoint: the long prompt leaves one at 2,048.
    let (_, steps) = run_counting(&mut engine, 11, &long, LONG_OUTPUT);
    assert!(steps > 2, "a 4,400-token prompt prefilled in two steps");
    let (got, steps) = run_counting(&mut engine, 12, &sibling, LONG_OUTPUT);
    assert_eq!(steps, 1, "the sibling did not resume at the checkpoint");
    assert_eq!(
        got, want_sibling,
        "resuming at a checkpoint changed the tokens"
    );

    // In place, as a conversation's next turn.
    forget(&mut engine);
    let (got, _) = run_counting(&mut engine, 13, &short, LONG_OUTPUT);
    assert_eq!(got, want_short, "a prompt served twice cold differs");
    let mut continued = short.clone();
    continued.extend(&want_short[..10]);
    let (got, steps) = run_counting(&mut engine, 14, &continued, LONG_OUTPUT);
    assert_eq!(steps, 1, "the next turn did not resume in place");
    assert_eq!(
        got[0], want_short[10],
        "a resumed sequence does not go on as the one it resumed did"
    );
    println!(
        "resumed at a checkpoint: tokens unchanged; in place: {} of {} tokens are the first \
         sequence's ({got:?} against {:?})",
        got.iter()
            .zip(&want_short[10..])
            .take_while(|(a, b)| a == b)
            .count(),
        want_short.len() - 10,
        &want_short[10..],
    );
}

/// The projector's path and the encoder's configuration, or `None` with a
/// `SKIPPED` line.
fn projector(path: &std::path::Path, model: &ModelConfig) -> Option<(PathBuf, MuseVisionConfig)> {
    let mmproj = std::env::var_os("LLMCUDA_MUSE_MMPROJ").map_or_else(
        || path.with_file_name("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"),
        PathBuf::from,
    );
    if !mmproj.exists() {
        println!("SKIPPED: no Muse projector at {}", mmproj.display());
        return None;
    }
    let file = GgufFile::open(&mmproj).expect("the projector parses");
    let tower =
        MuseVisionConfig::from_gguf(&file, model).expect("the encoder's configuration reads");
    Some((mmproj, tower))
}

fn token(seed: usize, i: usize) -> i32 {
    ((seed * 104_729 + i * 7919 + 1234) % 100_000) as i32
}

/// Picture `seed`, 333x207 pixels in 22x14 patches and 77 tokens, and a prompt
/// that ends on it, from its 231st token.
fn picture(tower: &MuseVisionConfig, seed: u32) -> (Vec<i32>, SequenceImage) {
    const IMAGE_START: i32 = 200_080;
    const IMAGE_END: i32 = 200_081;
    const PATCH: i32 = 200_092;
    let (w, h) = (333u32, 207u32);
    let rgb: Vec<u8> = (0..(w * h) as usize)
        .flat_map(|i| {
            let (x, y) = ((i % w as usize) as u32, (i / w as usize) as u32);
            match seed {
                1 => [230, 20 + (x * 40 / w) as u8, 20 + (y * 40 / h) as u8],
                _ => [if (x / 24 + y / 24) % 2 == 0 { 240 } else { 15 }; 3],
            }
        })
        .collect();
    let pre = preprocess_image(tower, &rgb, w, h, 1024).expect("preprocess");
    let image = PreprocessedImage {
        patches: pre.patches,
        grid_h: pre.grid_h,
        grid_w: pre.grid_w,
    };
    let mut prompt: Vec<i32> = (0..230).map(|i| token(1, i)).collect();
    prompt.push(IMAGE_START);
    let placement = ImagePlacement {
        start: prompt.len(),
        grid_h: image.grid_h / 2,
        grid_w: image.grid_w / 2,
        content_hash: u64::from(seed),
    };
    assert_eq!(placement.tokens(), 77);
    prompt.extend([PATCH; 77]);
    prompt.push(IMAGE_END);
    (prompt, SequenceImage::new(placement, image))
}

/// Serve [`picture`] `seed`, so that what follows is the picture's to decide.
fn serve_picture(engine: &mut Engine, tower: &MuseVisionConfig, id: u64, seed: u32) -> Vec<i32> {
    let (prompt, image) = picture(tower, seed);
    place_with(engine, id, &prompt, vec![image], OUTPUT);
    run(engine, &[id]).remove(&id).expect("served")
}

/// An image served through the engine: encoded at admission, its rows in
/// place of its placeholders through prefill pieces that cut it, and the
/// kept sequences matched on its content.
///
/// Passes of 256 rows, and the image's 77 rows start at 231, so the first
/// piece ends inside them. Image A twice gives one answer; image B in the
/// same prompt another. B served after A's sequence ended - kept, sharing
/// its text and its placeholder tokens but not its image - is what B
/// served cold is: the kept sequence is resumed no further than the
/// image's first row.
#[test]
fn an_images_rows_stand_in_the_prompt() {
    let _resident = RESIDENT_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some((path, model)) = served() else {
        return;
    };
    let Some((mmproj, tower)) = projector(&path, &model) else {
        return;
    };
    let mut engine = engine_with(
        &path,
        &model,
        ServingConfig {
            snapshot_slots: SnapshotArenaSize::dense(6),
            mmproj: Some(mmproj),
            max_image_patches: 4096,
            ..ServingConfig::new(256)
        },
    );
    // No piece of a pass this narrow goes through the library, which alone
    // reads matrices in binary16: none is kept, and the card has the rest.
    let (free, _) = memory();
    assert!(free > 16 << 30, "{:.2} GiB free", gib(free));
    let strangers: Vec<Vec<i32>> = (4..7)
        .map(|seed| (0..40).map(|i| token(seed, i)).collect())
        .collect();

    let mut next_id = 100u64;
    let mut serve = |engine: &mut Engine, seed: u32| {
        next_id += 1;
        serve_picture(engine, &tower, next_id, seed)
    };
    let mut forget_id = 1000u64;
    let mut forget = |engine: &mut Engine| {
        let ids: Vec<u64> = (0..3).map(|i| forget_id + i).collect();
        forget_id += 3;
        for (id, stranger) in ids.iter().zip(&strangers) {
            place(engine, *id, stranger, 2);
        }
        run(engine, &ids);
    };

    let a = serve(&mut engine, 1);
    let again = serve(&mut engine, 1);
    forget(&mut engine);
    let b_cold = serve(&mut engine, 2);
    forget(&mut engine);
    let _ = serve(&mut engine, 1);
    let b_after_a = serve(&mut engine, 2);
    println!("image A: {a:?}; again: {again:?}; image B: {b_cold:?}; after A: {b_after_a:?}");
    assert_eq!(a.len(), OUTPUT as usize);
    assert_eq!(a, again, "one image, one prompt, two answers");
    assert_ne!(a, b_cold, "another image changed nothing");
    assert_eq!(
        b_after_a, b_cold,
        "a kept sequence was resumed past where its image differs"
    );
}

/// An encoder that is on the card only while it works finds room for its
/// weights there: a server that has one keeps no matrix in binary16, which
/// would be made of the room that was planned for it.
#[test]
fn an_encoder_on_demand_finds_its_room() {
    let _resident = RESIDENT_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some((path, mut model)) = served() else {
        return;
    };
    let Some((mmproj, tower)) = projector(&path, &model) else {
        return;
    };
    let projector = GgufFile::open(&mmproj).expect("the projector parses");
    let weights: u64 = projector.tensors().iter().map(|t| t.n_bytes).sum();
    // What `--mmproj-on-demand` sets, of the configuration a server serves
    // by. The model's file says nothing of it.
    let muse: &mut MuseConfig = model.get_mut().expect("a muse-glimmer configuration");
    muse.vision_on_demand = true;
    let mut engine = engine_with(
        &path,
        &model,
        ServingConfig {
            snapshot_slots: SnapshotArenaSize::NONE,
            mmproj: Some(mmproj),
            max_image_patches: 4096,
            ..ServingConfig::new(2048)
        },
    );
    let (free, _) = memory();
    println!("{:.2} GiB free, {:.2} of weights", gib(free), gib(weights));
    let (a, b) = (
        serve_picture(&mut engine, &tower, 1, 1),
        serve_picture(&mut engine, &tower, 2, 2),
    );
    assert_eq!((a.len(), b.len()), (OUTPUT as usize, OUTPUT as usize));
    assert_ne!(a, b, "another picture changed nothing");
    // The weights, and the caches of three sequences of 5,461 positions.
    assert!(free > weights + (4 << 30), "{:.2} GiB free", gib(free));
}

/// The scheduler lets one request have more of the context than its share,
/// and each beside it is still given caches of a whole share: three of a
/// context of 1,572,864 ask for 1,948,576 positions here, 4.7 GiB more than
/// three shares. The matrices kept in binary16 are what makes way for that.
///
/// Before that one comes that the card would not have room for with all of them
/// gone either, and none goes for it.
///
/// First with no sequence kept, then over the long one once it has ended: a
/// request that resumes it has all of its caches and holds few of the
/// scheduler's blocks, so that another as long and a third may run beside it.
/// That is 2,324,288 positions, more than the first time.
#[test]
fn a_request_longer_than_its_share_finds_room_beside_others() {
    const CONTEXT: u32 = 1_572_864;
    const LONG: usize = 900_000;
    /// How much of the long prompt is asked for again: past its checkpoints
    /// at 2,048 and 4,096, one of which it has still however far it went on.
    const SHARED: usize = 5_000;
    let _resident = RESIDENT_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some((path, model)) = served() else {
        return;
    };
    let (_, total) = memory();
    if total < 47 << 30 {
        println!(
            "SKIPPED: a card of {:.1} GiB, and this fills 48",
            gib(total)
        );
        return;
    }
    let mut engine = engine_over(
        &path,
        &model,
        ServingConfig {
            snapshot_slots: SnapshotArenaSize::dense(6),
            ..ServingConfig::new(2048)
        },
        CONTEXT,
    );
    let (free, _) = memory();
    println!("{:.2} GiB free once bound", gib(free));
    // Three shares' caches are 20.3 GiB, and 2 GiB is left beside them: with
    // nothing kept there would be 7 more.
    assert!(free < 26 << 30, "no matrix was kept");

    // A prompt of most of the context, some 19 GiB, with so much taken that
    // the 7 GiB of matrices would not be enough for it: it is refused, and they
    // stay. No sequence has ended yet that could go first.
    {
        const LEFT: usize = 8 << 30;
        const MOST: usize = CONTEXT as usize / 20 * 19;
        let card = Cuda::new_stream(&Cuda::open(0).expect("device 0")).expect("a stream");
        let others = crowded::all_but(&card, LEFT);
        let asked: Vec<i32> = (OUTPUT as usize..MOST).map(|i| token(7, i)).collect();
        place(&mut engine, 10, &asked, OUTPUT);
        is_refused_at_no_cost(&engine, 10, MOST, 0);
        drop(others);
        Cuda::synchronize(&card).expect("it is given back");
        assert!(memory().0.abs_diff(free) < 64 << 20);
    }

    let long: Vec<i32> = (0..LONG).map(|i| token(1, i)).collect();
    let small = |seed: usize| -> Vec<i32> { (0..40).map(|i| token(seed, i)).collect() };
    place(&mut engine, 1, &long, OUTPUT);
    place(&mut engine, 2, &small(2), OUTPUT);
    place(&mut engine, 3, &small(3), OUTPUT);
    let beside = run(&engine, &[2, 3]);
    println!(
        "beside one of {LONG}: {beside:?}, {:.2} GiB free",
        gib(memory().0)
    );
    assert!(
        beside
            .values()
            .all(|tokens| tokens.len() == OUTPUT as usize)
    );

    // The long one ends early, and is kept with what it has read.
    assert!(engine.cancel(RequestId(1)));
    let other: Vec<i32> = (0..LONG).map(|i| token(5, i)).collect();
    place(&mut engine, 4, &long[..SHARED], OUTPUT);
    place(&mut engine, 5, &other, OUTPUT);
    place(&mut engine, 6, &small(6), OUTPUT);
    let (beside, begun) = run_begun(&engine, &[4, 6]);
    println!(
        "resumed beside another: {beside:?}, found computed {begun:?}, {:.2} GiB free",
        gib(memory().0)
    );
    // Without that it would have had caches of its own, of one share.
    assert!(begun[&4] >= 2048, "the long sequence was not resumed");
    assert_eq!((begun[&5], begun[&6]), (0, 0));
    assert!(
        beside
            .values()
            .all(|tokens| tokens.len() == OUTPUT as usize)
    );
    assert!(engine.cancel(RequestId(5)));
}

/// A picture's rows and its prompt's caches are room asked for at once. On a
/// card with so little free that even the rows are had of the matrices kept in
/// binary16, a picture in a prompt of most of the context, whose caches there
/// would not be room for with all of those gone, is refused and costs none.
///
/// No sequence has ended that could go first. That there were matrices to lose
/// the next request says: the same picture and a share's caches, which are
/// more than is free, are had of them.
#[test]
fn a_picture_costs_nothing_where_its_prompt_has_no_room() {
    const CONTEXT: u32 = 786_432;
    const MOST: usize = CONTEXT as usize / 20 * 19;
    /// Less than the gigabyte the matrices leave beside what they make way for.
    const LEFT: usize = 512 << 20;
    let _resident = RESIDENT_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some((path, model)) = served() else {
        return;
    };
    let Some((mmproj, tower)) = projector(&path, &model) else {
        return;
    };
    let (_, total) = memory();
    if total < 47 << 30 {
        println!(
            "SKIPPED: a card of {:.1} GiB, and this fills 48",
            gib(total)
        );
        return;
    }
    let mut engine = engine_over(
        &path,
        &model,
        ServingConfig {
            snapshot_slots: SnapshotArenaSize::dense(6),
            mmproj: Some(mmproj),
            max_image_patches: 4096,
            ..ServingConfig::new(2048)
        },
        CONTEXT,
    );
    println!("{:.2} GiB free once bound", gib(memory().0));
    let card = Cuda::new_stream(&Cuda::open(0).expect("device 0")).expect("a stream");
    let _others = crowded::all_but(&card, LEFT);

    let (mut prompt, image) = picture(&tower, 1);
    prompt.extend((prompt.len()..MOST - OUTPUT as usize).map(|i| token(7, i)));
    place_with(&mut engine, 1, &prompt, vec![image], OUTPUT);
    is_refused_at_no_cost(&engine, 1, MOST, 1);

    let served = serve_picture(&mut engine, &tower, 2, 1);
    println!("in the matrices' room: {served:?}");
    assert_eq!(served.len(), OUTPUT as usize);
}
