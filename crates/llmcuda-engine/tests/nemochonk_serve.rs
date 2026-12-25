//! `nemochonk` through the serving path: the engine, its scheduler and
//! pager, and the architecture's own device runtime behind the worker.
//!
//! The forward is held to llama.cpp elsewhere (`nemochonk_forward.rs`). This
//! is the layer above it: requests prefill in pieces, decode beside each
//! other and end; what one generates does not depend on its company; and a
//! request that begins as an ended sequence did resumes it, at a checkpoint
//! or where it stands.
//!
//! One test, because it loads the model. Needs a device and the model;
//! SKIPS without them.
#[allow(dead_code)]
mod nemochonk_common;

use std::collections::BTreeMap;

use llmcuda_cache::CacheConfig;
use llmcuda_cuda::device::driver_available;
use llmcuda_engine::{DeviceId, Engine, SamplingParams, ServingConfig, SnapshotArenaSize};
use llmcuda_model::ModelConfig;
use llmcuda_sched::SchedulerConfig;
use llmcuda_sched::request::{NewRequest, RequestId};

const SLOTS: u32 = 2;

/// An engine and the ids it has given out.
struct Served {
    engine: Engine,
    next: u64,
}

impl Served {
    fn place(&mut self, prompt: &[i32], output: u32) -> u64 {
        self.next += 1;
        let request = NewRequest {
            id: RequestId(self.next),
            prompt_tokens: prompt.len() as u32,
            max_output_tokens: output,
        };
        let placed = self.engine.place_tokens(
            request,
            prompt.to_vec(),
            Vec::new(),
            SamplingParams::GREEDY,
            None,
        );
        placed.unwrap_or_else(|failure| panic!("not placed: {failure}"));
        self.next
    }

    /// Serve `prompts` together: the tokens of each, and the steps until the
    /// first of them.
    fn serve(&mut self, prompts: &[&[i32]], output: u32) -> (Vec<Vec<i32>>, usize) {
        let ids: Vec<u64> = prompts.iter().map(|p| self.place(p, output)).collect();
        let mut tokens: BTreeMap<u64, Vec<i32>> = BTreeMap::new();
        let (mut steps, mut first, mut done) = (0, 0, 0);
        while done < ids.len() {
            steps += 1;
            assert!(steps < 200, "the requests did not complete");
            for (_, step) in self.engine.step_devices().expect("the step runs") {
                for (id, token) in step.generated {
                    if first == 0 {
                        first = steps;
                    }
                    tokens.entry(id.0).or_default().push(token);
                }
                done += step.completed.len();
            }
        }
        (ids.iter().map(|id| tokens[id].clone()).collect(), first)
    }

    /// Fill every slot with short strangers, which leaves no kept sequence.
    fn forget(&mut self) {
        let strangers: Vec<Vec<i32>> = (0..SLOTS as usize).map(|s| prompt(90 + s, 40)).collect();
        let strangers: Vec<&[i32]> = strangers.iter().map(Vec::as_slice).collect();
        self.serve(&strangers, 2);
    }
}

fn prompt(seed: usize, len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| 1000 + ((seed * 104_729 + i * 7919) % 100_000) as i32)
        .collect()
}

#[test]
fn company_and_resuming_change_no_token() {
    if !driver_available() {
        println!("SKIPPED: no CUDA driver on this host");
        return;
    }
    let Some((path, file)) = nemochonk_common::model_at() else {
        return;
    };
    let model = ModelConfig::from_gguf(&file).expect("the configuration reads");
    drop(file);
    let cache = CacheConfig::with_defaults(model.clone()).expect("cache configuration");
    let block = cache.attention_block_size();
    let sched = SchedulerConfig::with_defaults(4096, block, SLOTS)
        .expect("scheduler configuration")
        .with_prefill_slice(cache.gdn_retention_interval());
    let engine = Engine::new(&[DeviceId::cuda(0)], cache, sched, 16_384 / block, SLOTS);
    let serving = ServingConfig {
        snapshot_slots: SnapshotArenaSize::dense(5),
        vram_checkpoints: 1,
        ..ServingConfig::new(2048)
    };
    engine
        .bind_devices(&path, model, serving)
        .unwrap_or_else(|(worker, failure)| panic!("{worker} failed to bind: {failure}"));
    let mut s = Served { engine, next: 0 };

    // Two prompts together, then each alone after nothing it could resume.
    let (a, b) = (prompt(1, 300), prompt(2, 77));
    let (together, _) = s.serve(&[&a, &b], 8);
    assert!(together.iter().all(|t| t.len() == 8), "{together:?}");
    for (prompt, want) in [&a, &b].into_iter().zip(&together) {
        s.forget();
        let (alone, _) = s.serve(&[prompt], 8);
        assert_eq!(&alone[0], want, "company changed a sequence's tokens");
    }

    // A prompt that shares 2,100 tokens with a longer one resumes at the
    // checkpoint that one left at 2,048. Cold or resumed, the rows are cut
    // into the same passes, so the tokens are the same.
    let long = prompt(3, 4400);
    let mut sibling = long[..2100].to_vec();
    sibling.extend(prompt(4, 150));
    s.forget();
    let (cold, steps) = s.serve(&[&sibling], 12);
    assert!(steps > 1, "2,250 tokens prefilled in one step");
    s.forget();
    s.serve(&[&long], 4);
    let (resumed, steps) = s.serve(&[&sibling], 12);
    assert_eq!(steps, 1, "the sibling did not resume at the checkpoint");
    assert_eq!(resumed, cold, "resuming at a checkpoint changed the tokens");

    // A conversation's next turn resumes where the sequence stands and goes
    // on as it did.
    s.forget();
    let short = prompt(5, 2040);
    let (said, _) = s.serve(&[&short], 12);
    let mut continued = short.clone();
    continued.extend(&said[0][..10]);
    let (on, steps) = s.serve(&[&continued], 4);
    assert_eq!(steps, 1, "the next turn did not resume in place");
    assert_eq!(on[0][0], said[0][10], "it went on another way");
    println!("alone, together, at a checkpoint and in place: the same tokens");
}
