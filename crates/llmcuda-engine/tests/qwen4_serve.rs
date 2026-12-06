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
//! Needs a device, the model and its capture; SKIPS without them.
#[allow(dead_code)]
mod qwen4_common;

use std::collections::BTreeMap;
use std::path::PathBuf;

use llmcuda_cache::CacheConfig;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::{Engine, RouterConfig, SamplingParams, ServingConfig, SnapshotArenaSize};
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
    model.qwen4.as_mut().expect("qwen4exp").engram_store = if on_host {
        llmcuda_model::config::EngramStore::Host
    } else {
        llmcuda_model::config::EngramStore::Device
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
    let mut engine = Engine::new(
        &[0],
        cache,
        sched,
        16_384 / block,
        3,
        RouterConfig::balanced(),
    );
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
