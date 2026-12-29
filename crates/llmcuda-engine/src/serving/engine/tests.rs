use std::sync::Arc;
use std::time::Duration;

use llmcuda_cache::config::CacheConfig;
use llmcuda_cache::pool::BlockId;
use llmcuda_cache::radix::PrefixBlock;
use llmcuda_model::ModelConfig;
use llmcuda_sched::config::SchedulerConfig;
use llmcuda_sched::error::AdmissionError;
use llmcuda_sched::request::{NewRequest, RequestId};
use llmcuda_sched::scheduler::Scheduler;

use super::*;
use crate::cache::prefix::SequenceChain;
use crate::cache::{Held, PrefixCache, Prompt};
use crate::serving::board::Totals;
use crate::serving::worker::{DeviceId, Worker, WorkerId};

/// A small pool, so capacity limits are reachable in a test.
fn engine(attention_blocks: u32) -> Engine {
    let cache = CacheConfig::with_defaults(ModelConfig::qwen3_6_35b_a3b()).unwrap();
    // Budget comfortably above block_size + max_concurrent_decodes, as
    // rule 3 requires.
    let sched = SchedulerConfig::with_defaults(4096, cache.attention_block_size(), 3).unwrap();
    Engine::new(
        &[DeviceId::cuda(0), DeviceId::cuda(1), DeviceId::cuda(2)],
        cache,
        sched,
        attention_blocks,
        3,
    )
}

fn req(id: u64, prompt: u32, output: u32) -> NewRequest {
    NewRequest {
        id: RequestId(id),
        prompt_tokens: prompt,
        max_output_tokens: output,
    }
}

#[test]
fn nine_sessions_arriving_at_once_still_spread_evenly() {
    // Routing reads every worker's load and then admits to the cheapest
    // one. Once the engine stopped being one lock, nothing made that
    // pair atomic, and concurrent handlers all scored the same idle
    // fleet and all chose the same card. On hardware that showed up as
    // 4/2/3 placements for nine simultaneous 64K sessions, the fourth
    // session on the oversubscribed card waiting for a free slot: a
    // 150 s first token against 113 s for its neighbours, and 269 s on a
    // worse split.
    //
    // The barrier is what gives this teeth. Nine threads spawned in a
    // loop finish microseconds apart and never overlap, so the race
    // needs them released together; repeating the round then turns a
    // possible interleaving into a near-certain one. Without the
    // routing lock this fails in the first round or two.
    for round in 0..256 {
        let e = engine(4096);
        let gate = std::sync::Barrier::new(9);
        std::thread::scope(|scope| {
            for id in 0..9u64 {
                let (e, gate) = (&e, &gate);
                scope.spawn(move || {
                    gate.wait();
                    e.place(req(id, 256, 16), &[])
                        .expect("nine small sessions fit three workers")
                });
            }
        });
        let placed: Vec<usize> = (0..3)
            .map(|i| e.worker(WorkerId(i)).unwrap().scheduler().waiting_len())
            .collect();
        assert_eq!(placed, vec![3, 3, 3], "round {round}: placements piled up");
    }
}

#[test]
fn workers_are_independent_apart_from_the_shared_tree() {
    // Admitting on one worker must not consume another's capacity. This
    // is the property that makes routing a cost decision rather than a
    // correctness one.
    let e = engine(1024);
    let before: Vec<_> = (0..3)
        .map(|i| e.worker(WorkerId(i)).unwrap().kv_utilization())
        .collect();

    e.worker(WorkerId(0))
        .unwrap()
        .admit(req(1, 2048, 256))
        .unwrap();

    let after: Vec<_> = (0..3)
        .map(|i| e.worker(WorkerId(i)).unwrap().kv_utilization())
        .collect();
    assert_eq!(before[1], after[1]);
    assert_eq!(before[2], after[2]);
}

#[test]
fn a_request_larger_than_any_pool_is_refused_rather_than_placed() {
    // Every worker refuses, and the caller is told which of the
    // scheduler's reasons applied. `AllWorkersSaturated` on its own sent
    // a 503 saying only "every worker refused admission", which is what
    // a person then has to reverse-engineer from the flags.
    let e = engine(4); // 4 blocks * 256 = 1024 tokens total
    let err = e.place(req(1, 100_000, 1024), &[]).unwrap_err();
    match err {
        PlacementError::Admission(AdmissionError::ExceedsTotalCapacity {
            total_blocks,
            needed_blocks,
            ..
        }) => {
            assert_eq!(total_blocks, 4);
            assert!(needed_blocks > total_blocks);
        }
        other => panic!("a refusal must name its reason, got {other:?}"),
    }
}

#[test]
fn a_speculative_output_ceiling_is_capped_rather_than_refused() {
    // 1024 blocks across 3 slots is 341 blocks each, so one slot may
    // reserve 87,296 tokens. A caller asking for 300,000 output tokens
    // on a 1,000-token prompt cannot be reserved in full: admission
    // reserves prompt + max_output and 301,000 tokens needs 1,176 blocks
    // of a 1,024-block pool. It is capped to the slot's share and
    // admitted; if it really generates that far it stops there and
    // reports `length`.
    let e = engine(1024);
    assert!(
        e.place(req(1, 1_000, 300_000), &[]).is_ok(),
        "a speculative output ceiling must be capped, not refused"
    );
}

#[test]
fn placement_reports_where_it_went_and_why() {
    let e = engine(1024);
    let p = e.place(req(1, 2048, 256), &[]).unwrap();
    assert_eq!(p.request, RequestId(1));
    assert!(p.seconds.is_finite() && p.seconds > 0.0);
    // Empty tree, so nothing was reusable.
    assert_eq!(p.reusable_prefix_tokens, 0);
    assert!(
        e.worker(p.worker)
            .unwrap()
            .scheduler()
            .is_waiting(RequestId(1))
    );
}

#[test]
fn an_empty_prefix_tree_still_routes() {
    // Cold start must work: with no cache anywhere, the load terms decide.
    let e = engine(1024);
    for i in 0..3 {
        assert!(e.place(req(i, 512, 128), &[]).is_ok());
    }
}

#[test]
fn capacity_is_reported_per_group_never_summed() {
    let e = engine(1024);
    let cap = e.worker(WorkerId(0)).unwrap().capacity();
    assert_eq!(cap.attention_total_blocks, 1024);
    assert_eq!(cap.gdn_total_slots, 3);
    // The GDN page must not have been padded to the attention page.
    assert_ne!(cap.gdn_bytes_per_slot, 0);
    assert!(
        cap.gdn_bytes_per_slot > u64::from(cap.attention_block_size) * 20_480 / 4,
        "GDN slot must remain its own natural size"
    );
}
#[test]
fn a_generating_sequence_grows_a_name_for_the_snapshots_it_reaches() {
    // A 20-token prompt yields no complete block, so the snapshot at 2048
    // has nothing to be filed under until the chain grows with the reply:
    // the boundary the sequence generates through is named by the time it
    // gets there.
    let cache = CacheConfig::with_defaults(ModelConfig::qwen3_6_35b_a3b()).unwrap();
    let block = cache.attention_block_size();
    let interval = cache.gdn_retention_interval() as usize;

    let mut chain = SequenceChain::new(block, &[7; 20], &[]);
    assert_eq!(chain.hashes_for(interval), None, "the prompt is 20 tokens");

    chain.extend((0..interval as i32).map(|token| token % 1000));
    assert_eq!(
        chain.hashes_for(interval).map(<[u64]>::len),
        Some(interval / block as usize),
        "generating past the boundary names every block below it"
    );
}

#[test]
fn cancellation_removes_a_waiting_request_from_its_worker() {
    let e = engine(1024);
    let hash = 11;
    e.prefix_tree(WorkerId(0)).insert(&[PrefixBlock {
        hash,
        block: BlockId(0),
        gdn_snapshot: None,
    }]);
    let placement = e.place(req(77, 2048, 16), &[]).unwrap();
    e.prefix_tree(WorkerId(0)).incr_ref_chain(&[hash]);
    e.request_refs
        .lock()
        .insert((placement.worker, placement.request), vec![hash]);
    assert_eq!(e.prefix_tree(WorkerId(0)).ref_count(hash), 1);
    assert!(
        e.worker(placement.worker)
            .unwrap()
            .scheduler()
            .is_waiting(placement.request)
    );
    assert!(e.cancel(placement.request));
    assert_eq!(e.prefix_tree(WorkerId(0)).ref_count(hash), 0);
    assert!(
        !e.worker(placement.worker)
            .unwrap()
            .scheduler()
            .is_waiting(placement.request)
    );
    assert!(!e.cancel(placement.request));
}

/// A card with room for two sequences of 4,096 tokens beside one with room
/// for two of 1,024.
fn uneven() -> Engine {
    let cache = CacheConfig::with_defaults(ModelConfig::qwen3_6_35b_a3b()).unwrap();
    let sched = SchedulerConfig::new(4096, cache.attention_block_size(), 2, 0.0, 0).unwrap();
    let plan = |device: DeviceId, attention_blocks| WorkerPlan {
        devices: device.into(),
        card: String::new(),
        cache: cache.clone(),
        sched,
        attention_blocks,
        gdn_slots: 2,
    };
    Engine::with_workers(vec![plan(DeviceId::cuda(0), 8), plan(DeviceId::hip(0), 32)])
}

#[test]
fn a_request_goes_to_a_card_that_has_room_for_it() {
    let e = uneven();
    // The first card is as idle and comes first, but holds 2,048 tokens.
    let long = e.place(req(1, 3000, 16), &[]).unwrap();
    assert_eq!(long.worker, WorkerId(1));
    let short = e.place(req(2, 500, 16), &[]).unwrap();
    assert_eq!(short.worker, WorkerId(0));
    // One no card can hold is refused by what the largest holds.
    match e.place(req(3, 9000, 16), &[]) {
        Err(PlacementError::Admission(AdmissionError::ExceedsTotalCapacity {
            total_blocks,
            ..
        })) => assert_eq!(total_blocks, 32),
        other => panic!("{other:?}"),
    }
}

#[test]
fn an_output_ceiling_is_capped_at_the_slot_of_the_card_it_lands_on() {
    let e = uneven();
    for (id, worker, blocks) in [(1, 0, 4), (2, 1, 16)] {
        let placed = e.place(req(id, 500, 60_000), &[]).unwrap();
        assert_eq!(placed.worker, WorkerId(worker));
        let mut worker = e.worker(placed.worker).unwrap();
        worker.step();
        assert_eq!(
            worker.scheduler().reserved_attention_blocks(placed.request),
            Some(blocks)
        );
    }
}

/// A card that still has a sequence of this many tokens, whatever is asked.
struct Keeps(usize);

impl PrefixCache for Keeps {
    fn held(&self, prompt: Prompt<'_>, _full: usize) -> Held {
        let resume = self.0.min(prompt.tokens.len());
        Held {
            matched: resume,
            resume,
        }
    }
}

/// Where a 20,000-token prompt goes, and how much of it is there.
fn routed(e: &Engine, id: u64) -> (WorkerId, u32) {
    let tokens = vec![1; 20_000];
    let prompt = Prompt {
        tokens: &tokens,
        images: &[],
        blocks: &[],
    };
    let r = req(id, 20_000, 256);
    let candidates = e.candidates_for(prompt, &e.held(prompt, &r), &r);
    let chosen = e.decide(&candidates, &r).unwrap();
    let at = (chosen.worker, chosen.resume);
    e.admit_on(at.0, &r, Worker::admit).unwrap();
    at
}

#[test]
fn a_conversation_goes_back_to_the_card_that_holds_it() {
    let e = engine(1024);
    e.boards[1].set_kept_here(Arc::new(Keeps(19_000)));
    assert_eq!(routed(&e, 1), (WorkerId(1), 19_000));
    // Again, though the others are idle: behind one more short prompt it is
    // still sooner than computing 20,000 tokens.
    assert_eq!(routed(&e, 2), (WorkerId(1), 19_000));
}

#[test]
fn a_card_with_work_for_longer_than_the_prompt_takes_loses_the_conversation() {
    let e = engine(1024);
    e.boards[1].set_kept_here(Arc::new(Keeps(4_000)));
    // Each takes from the other half of every step: 16,000 tokens to
    // compute behind as many against 20,000 behind nothing.
    e.worker(WorkerId(1))
        .unwrap()
        .admit(req(9, 60_000, 16))
        .unwrap();
    assert_eq!(routed(&e, 1), (WorkerId(0), 0));
}

#[test]
fn cards_of_one_kind_are_as_fast_as_each_other() {
    let routed_with = |cards: [&str; 2]| {
        let cache = CacheConfig::with_defaults(ModelConfig::qwen3_6_35b_a3b()).unwrap();
        let sched = SchedulerConfig::new(4096, cache.attention_block_size(), 3, 0.0, 0).unwrap();
        let plan = |(ordinal, card): (usize, &str)| WorkerPlan {
            devices: DeviceId::cuda(ordinal).into(),
            card: card.to_owned(),
            cache: cache.clone(),
            sched,
            attention_blocks: 1024,
            gdn_slots: 3,
        };
        let e = Engine::with_workers(cards.into_iter().enumerate().map(plan).collect());
        // One last ran a long prompt, the other, which has some of the
        // conversation, a short one.
        for (board, (tokens, ms)) in e.boards.iter().zip([(2048, 700), (300, 300)]) {
            let mut scheduler = Scheduler::new(sched, 1024);
            scheduler.observe_prompt_alone(tokens, Duration::from_millis(ms));
            board.post(&scheduler);
        }
        e.boards[1].set_kept_here(Arc::new(Keeps(6_000)));
        routed(&e, 1)
    };
    assert_eq!(routed_with(["RTX", "RTX"]), (WorkerId(1), 6_000));
    // Of two kinds the slower is slower.
    assert_eq!(routed_with(["RTX", "GTX"]), (WorkerId(0), 0));
}

#[test]
fn a_request_on_its_way_counts_before_it_arrives() {
    // Routed, and its worker in the middle of a step: the next request does
    // not see an idle card there.
    let e = engine(1024);
    let r = req(1, 8000, 16);
    let candidates = e.candidates(&r, &[]);
    assert_eq!(e.decide(&candidates, &r).unwrap().worker, WorkerId(0));
    let after = e.candidates(&req(2, 8000, 16), &[]);
    assert_eq!(after[0].sessions, 1);
    assert!(after[0].seconds > 1.9 * after[1].seconds);
    // It arrives, and is counted once.
    e.admit_on(WorkerId(0), &r, Worker::admit).unwrap();
    assert_eq!(e.candidates(&req(2, 8000, 16), &[])[0].sessions, 1);
    // Or does not.
    let lost = req(3, 8000, 16);
    let candidates = e.candidates(&lost, &[]);
    let to = e.decide(&candidates, &lost).unwrap().worker;
    let refuse = |_: &mut Worker, _| Err::<RequestId, ()>(());
    assert!(e.admit_on(to, &lost, refuse).is_err());
    assert_eq!(e.candidates(&lost, &[])[to.0 as usize].sessions, 0);
}

#[test]
fn how_a_worker_stands_is_told_while_it_is_in_a_step() {
    let e = uneven();
    let placed = e.place(req(1, 500, 60_000), &[]).unwrap();
    assert_eq!(placed.worker, WorkerId(0));
    let waits = &e.status()[0];
    assert_eq!((waits.running, waits.waiting), (0, 1));
    assert_eq!(
        (waits.context_tokens, waits.free_context_tokens),
        (2048, 2048)
    );
    // As its thread holds it for the whole of a step.
    let mut held = e.worker(WorkerId(0)).unwrap();
    held.step();
    let board = held.board();
    board.worked(Totals {
        requests: 1,
        prompt_tokens: 500,
        cached_tokens: 256,
        generated_tokens: 3,
    });
    board.failed();
    let status = e.status();
    let [first, second] = status.as_slice() else {
        panic!("{status:?}");
    };
    assert_eq!((first.running, first.waiting, first.slots), (1, 0, 2));
    // Its half of the card is its own until it ends.
    assert_eq!(first.free_context_tokens, 1024);
    assert_eq!(first.totals.cached_tokens, 256);
    assert!(first.failing && !second.failing);
    assert_eq!(second.devices, DeviceId::hip(0).into());
    assert_eq!(second.context_tokens, 32 * 256);
    assert_eq!(second.totals, Totals::default());
    board.worked(Totals::default());
    assert!(!e.status()[0].failing);
}
