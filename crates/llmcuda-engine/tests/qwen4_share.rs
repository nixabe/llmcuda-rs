//! `qwen4exp` conversations across workers: a prefix one worker computed,
//! resumed by another from shared host memory, and each conversation sent
//! back to the worker that still has it.
//!
//! Two workers on one card stand for two cards: they share nothing on the
//! device — each loads the model and has its own caches — so what the second
//! resumes from came through the snapshot arena. What this cannot show is how
//! fast either is with a card of its own.
//!
//! What is held:
//!
//! - a request resumed on the other worker generates the tokens a cold
//!   prefill of the same prompt generates, with and without the MTP block
//!   drafting, and has its first token sooner;
//! - a conversation that returns to its own worker resumes in place, with
//!   the same tokens;
//! - several conversations at once each go back to the worker that has them.
//!
//! Every test loads the model more than once; run them one at a time
//! (`--test-threads=1`). Needs a device with room for two copies and
//! `LLMCUDA_QWEN4_MODEL`; SKIPS without.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use llmcuda_cache::CacheConfig;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::{
    DeviceId, Engine, Placement, SamplingParams, ServingConfig, SnapshotArenaSize, Speculation,
    WorkerId,
};
use llmcuda_gguf::GgufFile;
use llmcuda_model::ModelConfig;
use llmcuda_sched::SchedulerConfig;
use llmcuda_sched::request::{NewRequest, RequestId};

const OUTPUT: u32 = 12;

/// The model, its n-gram table read through the file's mapping, or `None`
/// with a `SKIPPED` line.
fn model() -> Option<(PathBuf, ModelConfig)> {
    let Some(path) = std::env::var_os("LLMCUDA_QWEN4_MODEL").map(PathBuf::from) else {
        println!("SKIPPED: set LLMCUDA_QWEN4_MODEL to the first shard of a qwen4exp GGUF");
        return None;
    };
    if !driver_available() {
        println!("SKIPPED: no CUDA driver present");
        return None;
    }
    let file = GgufFile::open(&path).expect("the model opens");
    let mut model = ModelConfig::from_gguf(&file).expect("the configuration reads");
    model
        .get_mut::<llmcuda_model::Qwen4Config>()
        .expect("qwen4exp")
        .engram_store = llmcuda_model::EngramStore::Mapped(Default::default());
    Some((path, model))
}

/// `workers` on card 0, each of `slots` sequences of 8,192 positions.
fn engine(
    (path, model): &(PathBuf, ModelConfig),
    workers: usize,
    slots: u32,
    drafts: u32,
    arena: SnapshotArenaSize,
) -> Engine {
    let cache = CacheConfig::with_defaults(model.clone()).expect("cache configuration");
    let block = cache.attention_block_size();
    let sched = SchedulerConfig::new(4096, block, slots, 0.01, drafts)
        .expect("scheduler configuration")
        .with_prefill_slice(cache.gdn_retention_interval());
    let engine = Engine::new(
        &vec![DeviceId::cuda(0); workers],
        cache,
        sched,
        slots * 8192 / block,
        slots,
    );
    let serving = ServingConfig {
        snapshot_slots: arena,
        speculation: if drafts > 0 {
            Speculation::Mtp
        } else {
            Speculation::None
        },
        ..ServingConfig::new(2048)
    };
    engine
        .bind_devices(path, model.clone(), serving)
        .unwrap_or_else(|(worker, failure)| panic!("{worker} failed to bind: {failure}"));
    engine
}

fn place(engine: &Engine, id: u64, prompt: &[i32], output: u32) -> Placement {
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
        .unwrap_or_else(|failure| panic!("request {id} was not placed: {failure}"))
}

/// Step until `id` completes: its tokens, and the time to its first.
fn finish(engine: &Engine, id: u64) -> (Vec<i32>, Duration) {
    let started = Instant::now();
    let (mut tokens, mut first) = (Vec::new(), None);
    for _ in 0..400 {
        for (_, step) in engine.step_devices().expect("the step runs") {
            for (from, token) in step.generated {
                if from == RequestId(id) {
                    first.get_or_insert(started.elapsed());
                    tokens.push(token);
                }
            }
            if step.completed.contains(&RequestId(id)) {
                return (tokens, first.expect("a token was emitted"));
            }
        }
    }
    panic!("request {id} did not complete");
}

fn text(model: &ModelConfig, seed: usize, len: usize) -> Vec<i32> {
    let vocab = model.vocab_size as usize - 1000;
    (0..len)
        .map(|i| ((seed * 104_729 + i * 7919 + 1234) % vocab) as i32)
        .collect()
}

/// `turns` prompts, each the one before, `reply` and something new.
fn next_turn(prompt: &[i32], reply: &[i32], new: &[i32]) -> Vec<i32> {
    [prompt, reply, new].concat()
}

fn moves_between_workers(drafts: u32) {
    let Some(served) = model() else { return };
    let model = &served.1;
    let first = text(model, 1, 5000);

    // Each turn cold: a worker that keeps nothing.
    let cold = engine(&served, 1, 1, drafts, SnapshotArenaSize::NONE);
    let run = |id, prompt: &[i32]| {
        assert_eq!(place(&cold, id, prompt, OUTPUT).reusable_prefix_tokens, 0);
        finish(&cold, id)
    };
    // The first carries what a worker does once.
    run(1, &text(model, 9, 300));
    let (want_first, _) = run(2, &first);
    let second = next_turn(&first, &want_first, &text(model, 2, 300));
    let (want_second, cold_second) = run(3, &second);
    let third = next_turn(&second, &want_second, &text(model, 3, 200));
    let (want_third, _) = run(4, &third);
    drop(cold);

    let arena = SnapshotArenaSize {
        intervals: 12,
        states: 8,
    };
    let e = engine(&served, 2, 1, drafts, arena);
    // Both have done something once.
    let warm = [
        place(&e, 10, &text(model, 9, 300), 4),
        place(&e, 11, &text(model, 8, 300), 4),
    ];
    assert_ne!(warm[0].worker, warm[1].worker);
    finish(&e, 11);

    let placed = place(&e, 12, &first, OUTPUT);
    let home = placed.worker;
    assert_eq!(finish(&e, 12).0, want_first);

    // Its card is taken, for longer than the conversation takes to go on.
    let stranger = text(model, 7, 40);
    let mut id = 20;
    let taken = loop {
        let placed = place(&e, id, &stranger, 300);
        if placed.worker == home {
            break id;
        }
        assert!(id < 21, "the idle card was not chosen");
        id += 1;
    };
    // At most one other is on the second card: it has to be free.
    if taken == 21 {
        assert!(e.cancel(RequestId(20)));
    }
    let moved = place(&e, 13, &second, OUTPUT);
    assert_ne!(moved.worker, home, "a full card was chosen");
    assert_eq!(moved.reusable_prefix_tokens, 4096);
    let (tokens, warm_second) = finish(&e, 13);
    println!(
        "second turn of {} tokens: first token after {cold_second:.2?} cold, {warm_second:.2?} \
         resumed on the other worker",
        second.len()
    );
    assert_eq!(tokens, want_second, "resuming elsewhere changed the tokens");
    assert!(warm_second < cold_second);
    e.cancel(RequestId(taken));

    // And on, on the worker it is on now: in place.
    let stays = place(&e, 14, &third, OUTPUT);
    assert_eq!(stays.worker, moved.worker);
    assert_eq!(stays.reusable_prefix_tokens, 4096);
    assert_eq!(
        finish(&e, 14).0,
        want_third,
        "resuming in place changed the tokens"
    );
}

#[test]
fn a_conversation_resumed_on_another_worker_goes_on_as_it_would_have() {
    moves_between_workers(0);
}

#[test]
fn it_does_with_the_mtp_block_drafting() {
    moves_between_workers(2);
}

/// Four conversations, two to a worker, three turns each, one turn at a time
/// and then all at once.
#[test]
fn conversations_return_to_the_worker_that_has_them() {
    let Some(served) = model() else { return };
    let model = &served.1;
    let arena = SnapshotArenaSize {
        intervals: 24,
        states: 16,
    };
    let e = engine(&served, 2, 2, 0, arena);
    let mut prompts: Vec<Vec<i32>> = (0..4).map(|c| text(model, 20 + c, 2400)).collect();
    let mut homes: Vec<WorkerId> = Vec::new();
    for turn in 0..3u64 {
        let ids: Vec<u64> = (0..4).map(|c| 100 * (turn + 1) + c).collect();
        let mut replies: Vec<Vec<i32>> = vec![Vec::new(); 4];
        let placed: Vec<Placement> = ids
            .iter()
            .zip(&prompts)
            .map(|(&id, prompt)| place(&e, id, prompt, OUTPUT))
            .collect();
        let mut done = 0;
        while done < 4 {
            for (_, step) in e.step_devices().expect("the step runs") {
                for (from, token) in step.generated {
                    replies[(from.0 % 100) as usize].push(token);
                }
                done += step.completed.len();
            }
        }
        let on: Vec<WorkerId> = placed.iter().map(|p| p.worker).collect();
        println!("turn {turn}: on {on:?}");
        if turn == 0 {
            let first = on.iter().filter(|w| w.0 == 0).count();
            assert_eq!(first, 2, "four alike did not spread over two");
            homes = on;
        } else {
            assert_eq!(on, homes, "a conversation left the worker that has it");
            assert!(placed.iter().all(|p| p.reusable_prefix_tokens >= 2048));
        }
        for (c, (prompt, reply)) in prompts.iter_mut().zip(&replies).enumerate() {
            prompt.extend(reply);
            prompt.extend(text(model, 50 + 10 * turn as usize + c, 100));
        }
    }
}
