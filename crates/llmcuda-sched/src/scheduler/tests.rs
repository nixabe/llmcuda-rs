use super::*;

/// A long prefill with nothing queued behind it must be unchanged.
#[test]
fn a_lone_long_prefill_still_takes_the_whole_step() {
    // The throughput case, and the reason the reserve is conditional. No
    // waiting request means no reserve, so the chunk is the full budget.
    let mut s = sched(4096, 256, 3, 100_000);
    s.admit(NewRequest {
        id: RequestId(1),
        prompt_tokens: 60_000,
        max_output_tokens: 16,
    })
    .expect("admitted");
    let mut batch = BatchDescription::default();
    s.step_into(&mut batch); // first step admits it
    for _ in 0..3 {
        batch.prefills.clear();
        s.step_into(&mut batch);
        let chunk: u32 = batch.prefills.iter().map(|p| p.tokens).sum();
        assert_eq!(chunk, 4096, "a lone prefill must keep the entire budget");
    }
}

/// The regression: a newcomer must not wait out a 60K prompt.
#[test]
fn a_waiting_request_starts_while_a_long_prefill_is_still_running() {
    let mut s = sched(4096, 256, 3, 100_000);
    s.admit(NewRequest {
        id: RequestId(1),
        prompt_tokens: 60_000,
        max_output_tokens: 16,
    })
    .expect("admitted");
    let mut batch = BatchDescription::default();
    s.step_into(&mut batch); // the long prompt starts

    // Somebody queues behind it.
    s.admit(NewRequest {
        id: RequestId(2),
        prompt_tokens: 100,
        max_output_tokens: 16,
    })
    .expect("admitted");
    batch.prefills.clear();
    s.step_into(&mut batch);

    let served: Vec<RequestId> = batch.prefills.iter().map(|p| p.id).collect();
    assert!(
        served.contains(&RequestId(2)),
        "the newcomer must get tokens in the same step, not after 60K: {served:?}"
    );
    assert!(
        served.contains(&RequestId(1)),
        "the long prompt must keep progressing too"
    );
    let total: u32 = batch.prefills.iter().map(|p| p.tokens).sum();
    assert!(
        total <= 4096,
        "the step must not overspend its budget: {total}"
    );
}

#[test]
fn a_shared_step_hands_out_retention_aligned_grants() {
    // Sharing must not become starvation in the other direction — and it
    // must not hand out a *misaligned* half either.
    //
    // This crate cannot see the retention interval; the runtime owns it.
    // But the two are coupled, because `choose_prefill_width` refuses a
    // pass that would straddle a snapshot boundary: a grant that is not a
    // whole multiple of the interval leaves a remainder the engine can
    // only spend through its prebuilt tail shapes, which stop at 256. At
    // the shipped defaults that turned a 1024 remainder into four 256-wide
    // passes on both sides of the split. So the property under test is
    // alignment, not a fraction.
    const RETENTION_INTERVAL: u32 = 2048;
    let mut s = sched(4096, 256, 3, 100_000);
    s.admit(NewRequest {
        id: RequestId(1),
        prompt_tokens: 60_000,
        max_output_tokens: 16,
    })
    .expect("admitted");
    let mut batch = BatchDescription::default();
    s.step_into(&mut batch);
    s.admit(NewRequest {
        id: RequestId(2),
        prompt_tokens: 60_000,
        max_output_tokens: 16,
    })
    .expect("admitted");
    batch.prefills.clear();
    s.step_into(&mut batch);
    let first = batch
        .prefills
        .iter()
        .find(|p| p.id == RequestId(1))
        .expect("still running");
    assert_eq!(
        first.tokens,
        4096 - 4096 / 2,
        "half the step stays with the prompt in flight"
    );
    for item in &batch.prefills {
        assert_eq!(
            item.tokens % RETENTION_INTERVAL,
            0,
            "grant for {:?} is {} — not a whole number of {RETENTION_INTERVAL}-token \
                 passes, so the runtime must spend the remainder 256 tokens at a time",
            item.id,
            item.tokens,
        );
    }
}

fn sched(
    token_budget: u32,
    block_size: u32,
    max_concurrent_decodes: u32,
    total_blocks: u32,
) -> Scheduler {
    let config =
        SchedulerConfig::new(token_budget, block_size, max_concurrent_decodes, 0.0, 0).unwrap();
    Scheduler::new(config, total_blocks)
}

fn req(id: u64, prompt: u32, max_out: u32) -> NewRequest {
    NewRequest {
        id: RequestId(id),
        prompt_tokens: prompt,
        max_output_tokens: max_out,
    }
}

#[test]
fn cancellation_removes_waiting_and_running_requests_and_releases_capacity() {
    let mut scheduler = sched(4096, 256, 3, 100);
    scheduler.admit(req(1, 512, 256)).unwrap();
    scheduler.admit(req(2, 512, 256)).unwrap();

    assert!(scheduler.cancel_request(RequestId(2)));
    assert!(!scheduler.is_waiting(RequestId(2)));
    assert_eq!(scheduler.waiting_len(), 1);

    scheduler.step();
    assert!(scheduler.is_running(RequestId(1)));
    assert!(scheduler.free_attention_blocks() < scheduler.total_attention_blocks());
    assert!(scheduler.cancel_request(RequestId(1)));
    assert_eq!(
        scheduler.free_attention_blocks(),
        scheduler.total_attention_blocks()
    );
    assert!(!scheduler.cancel_request(RequestId(1)));
}

/// AGENTS.md rule 4, the named regression: chunked prefill splits
/// compute, not memory. A request whose full lifetime exceeds capacity
/// must be rejected at admission even though its first chunk (bounded
/// by the step token budget) would easily fit.
#[test]
fn admission_rejects_full_sequence_exceeding_capacity_even_when_first_chunk_fits_regression() {
    // block_size 256, 4 total blocks -> 1024 tokens of total capacity.
    let mut s = sched(512, 256, 4, 4);
    // Prompt is 4000 tokens: far beyond the 1024-token pool, but its
    // first chunk (capped by the 512-token step budget) would fit
    // trivially if admission only looked at the first chunk.
    let err = s.admit(req(1, 4000, 0)).unwrap_err();
    match err {
        AdmissionError::ExceedsTotalCapacity {
            full_seq_len,
            needed_blocks,
            total_blocks,
        } => {
            assert_eq!(full_seq_len, 4000);
            assert_eq!(needed_blocks, 16); // ceil(4000/256)
            assert_eq!(total_blocks, 4);
        }
        other => panic!("expected ExceedsTotalCapacity, got {other:?}"),
    }
    assert_eq!(s.waiting_len(), 0, "rejected request must not be queued");
}

/// The full sequence length must include max_output_tokens, not just
/// the prompt — otherwise a short prompt with a long generation budget
/// would slip past the same check this rule requires.
#[test]
fn admission_capacity_check_counts_max_output_tokens_too() {
    let mut s = sched(512, 256, 4, 4); // 1024 tokens total capacity
    // Prompt alone (100 tokens) fits easily, but + max_output (10000)
    // does not.
    let err = s.admit(req(1, 100, 10_000)).unwrap_err();
    assert!(matches!(err, AdmissionError::ExceedsTotalCapacity { .. }));
}

#[test]
fn sequence_length_overflow_saturates_and_is_rejected() {
    let mut s = sched(512, 256, 4, 4);
    let request = req(1, u32::MAX - 10, 100);
    assert_eq!(request.full_seq_len(), u32::MAX);
    assert!(matches!(
        s.admit(request),
        Err(AdmissionError::ExceedsTotalCapacity { .. })
    ));
}

#[test]
fn admission_accepts_a_request_that_fits() {
    let mut s = sched(512, 256, 4, 4);
    assert!(s.admit(req(1, 500, 100)).is_ok());
    assert_eq!(s.waiting_len(), 1);
}

#[test]
fn decode_requests_are_always_scheduled_before_prefill() {
    // Enough budget for one decode step (1 token here, no drafts) plus
    // some prefill.
    let mut s = sched(300, 256, 2, 8);
    s.admit(req(1, 200, 50)).unwrap();
    let batch1 = s.step();
    assert_eq!(batch1.decodes.len(), 0, "nothing running yet");
    assert_eq!(batch1.prefills.len(), 1);
    assert_eq!(batch1.prefills[0].tokens, 200, "prompt fits in one chunk");

    // Now request 1 is decode-ready (computed == prompt_tokens).
    s.admit(req(2, 200, 50)).unwrap();
    let batch2 = s.step();
    assert_eq!(batch2.decodes.len(), 1, "request 1 should now decode");
    assert_eq!(batch2.decodes[0].id, RequestId(1));
    assert!(
        batch2.has_prefill(),
        "leftover budget should prefill request 2"
    );
}

#[test]
fn waiting_requests_never_overfill_the_workers_decode_slots() {
    let mut s = sched(4096, 256, 3, 64);
    for id in 1..=4 {
        s.admit(req(id, 32, 8)).unwrap();
    }
    let first = s.step();
    assert_eq!(first.prefills.len(), 3);
    assert_eq!(s.running_len(), 3);
    assert_eq!(s.waiting_len(), 1);

    let second = s.step();
    assert_eq!(second.decodes.len(), 3);
    assert!(second.prefills.is_empty());
    assert_eq!(s.running_len(), 3);
    assert_eq!(s.waiting_len(), 1);

    assert!(s.finish_request(RequestId(1)));
    let third = s.step();
    assert_eq!(third.prefills.len(), 1);
    assert_eq!(third.prefills[0].id, RequestId(4));
    assert_eq!(s.running_len(), 3);
    assert_eq!(s.waiting_len(), 0);
}

#[test]
fn bounded_waiting_queue_rejects_before_host_growth() {
    let config = SchedulerConfig::new(4096, 256, 1, 0.01, 0).unwrap();
    let mut scheduler = Scheduler::new(config, 128);
    for id in 1..=config.max_waiting_requests() {
        scheduler.admit(req(u64::from(id), 32, 8)).unwrap();
    }
    assert!(!scheduler.can_admit(&req(999, 32, 8)));
    let error = scheduler.admit(req(999, 32, 8)).unwrap_err();
    assert_eq!(
        error,
        AdmissionError::WaitingQueueFull {
            capacity: config.max_waiting_requests()
        }
    );
    assert_eq!(
        scheduler.waiting_len() as u32,
        config.max_waiting_requests()
    );
    assert!(matches!(
        scheduler.admit_with_prefix(req(1000, 32, 8), 33),
        Err(AdmissionError::InvalidReusablePrefix { .. })
    ));
}

#[test]
fn step_into_reuses_reserved_batch_storage() {
    let mut s = sched(4096, 256, 3, 64);
    for id in 1..=3 {
        s.admit(req(id, 32, 8)).unwrap();
    }
    let mut batch = BatchDescription::with_capacity(3, 3);
    let decode_ptr = batch.decodes.as_ptr();
    let prefill_ptr = batch.prefills.as_ptr();
    s.step_into(&mut batch);
    assert_eq!(batch.prefills.len(), 3);
    assert_eq!(batch.decodes.as_ptr(), decode_ptr);
    assert_eq!(batch.prefills.as_ptr(), prefill_ptr);
    s.step_into(&mut batch);
    assert_eq!(batch.decodes.len(), 3);
    assert_eq!(batch.decodes.as_ptr(), decode_ptr);
    assert_eq!(batch.prefills.as_ptr(), prefill_ptr);
}

#[test]
fn a_prompt_longer_than_the_budget_is_chunked_and_continues_next_step() {
    let mut s = sched(300, 256, 1, 8);
    s.admit(req(1, 1000, 0)).unwrap();

    let batch1 = s.step();
    assert_eq!(batch1.prefills.len(), 1);
    assert_eq!(batch1.prefills[0].tokens, 300, "chunked to the step budget");
    assert!(s.is_running(RequestId(1)));

    let batch2 = s.step();
    assert_eq!(batch2.prefills.len(), 1);
    assert_eq!(batch2.prefills[0].tokens, 300);

    let batch3 = s.step();
    assert_eq!(batch3.prefills[0].tokens, 300);

    let batch4 = s.step();
    // 1000 - 300*3 = 100 tokens left.
    assert_eq!(batch4.prefills[0].tokens, 100);
}

#[test]
fn a_chunked_request_blocks_further_admission_in_the_same_step() {
    let mut s = sched(300, 256, 1, 8);
    s.admit(req(1, 1000, 0)).unwrap(); // will be chunked
    s.admit(req(2, 50, 0)).unwrap(); // would otherwise fit in leftover budget

    let batch = s.step();
    assert_eq!(
        batch.prefills.len(),
        1,
        "chunking the first request stops further scheduling"
    );
    assert!(s.is_waiting(RequestId(2)));
}

#[test]
fn a_request_for_the_whole_pool_starts_in_an_idle_one_regression() {
    // block_size 256, 4 total blocks, watermark 25% (one block). A
    // request for all four is feasible (`admit` takes it), and with
    // nothing running it must start: it used to wait for a fifth block.
    let config = SchedulerConfig::new(1024, 256, 4, 0.25, 0).unwrap();
    let mut s = Scheduler::new(config, 4);
    s.admit(req(1, 512, 512)).unwrap();
    let batch = s.step();
    assert_eq!(batch.prefills.len(), 1, "the idle pool admits it");
    assert_eq!(s.free_attention_blocks(), 0);

    // With it running, the watermark holds again for the next one.
    s.admit(req(2, 256, 0)).unwrap();
    assert!(s.step().prefills.iter().all(|p| p.id != RequestId(2)));
}

#[test]
fn watermark_blocks_admission_until_capacity_frees_up() {
    // block_size 256, 4 total blocks. Watermark 25% -> 1 block reserved.
    let config = SchedulerConfig::new(1024, 256, 4, 0.25, 0).unwrap();
    let mut s = Scheduler::new(config, 4);

    // Request A needs ceil(768/256) = 3 blocks. Free=4, watermark=1:
    // 4 - 3 = 1 >= 1, so it's admitted.
    s.admit(req(1, 768, 0)).unwrap();
    let batch1 = s.step();
    assert_eq!(batch1.prefills.len(), 1);
    assert_eq!(s.free_attention_blocks(), 1);

    // Request B needs 1 block. Free=1, watermark=1: 1 - 1 = 0 < 1, so
    // it must NOT be admitted this step.
    s.admit(req(2, 100, 0)).unwrap();
    let batch2 = s.step();
    assert!(
        batch2.prefills.iter().all(|p| p.id != RequestId(2)),
        "watermark should block admission of request 2 while headroom is insufficient"
    );
    assert!(s.is_waiting(RequestId(2)));

    // Once request A finishes and frees its blocks, request B can be
    // admitted.
    s.finish_request(RequestId(1));
    assert_eq!(s.free_attention_blocks(), 4);
    let batch3 = s.step();
    assert!(batch3.prefills.iter().any(|p| p.id == RequestId(2)));
}

/// A queue that cannot be admitted from must not cost the step anything.
#[test]
fn a_full_worker_does_not_reserve_for_an_admission_it_would_refuse() {
    // Every slot busy and a further request queued behind them. Phase 3
    // cannot take it — `running.len() < max_concurrent_decodes` is
    // already false — so holding a slice back for it is budget nothing
    // in the step can spend, and this is exactly when the queue is
    // longest.
    let mut s = sched(4096, 256, 3, 100_000);
    for id in 1..=3 {
        s.admit(NewRequest {
            id: RequestId(id),
            prompt_tokens: 60_000,
            max_output_tokens: 16,
        })
        .expect("admitted");
    }
    let mut batch = BatchDescription::default();
    // Three steps: one admission each, since chunking the first request
    // that does not fit ends the step.
    for _ in 0..3 {
        batch.prefills.clear();
        s.step_into(&mut batch);
    }
    assert_eq!(s.running_len(), 3, "all three slots should be occupied");

    s.admit(NewRequest {
        id: RequestId(4),
        prompt_tokens: 60_000,
        max_output_tokens: 16,
    })
    .expect("admitted");
    assert!(s.is_waiting(RequestId(4)));

    batch.prefills.clear();
    s.step_into(&mut batch);
    let spent: u32 = batch.prefills.iter().map(|p| p.tokens).sum();
    assert_eq!(
        spent, 4096,
        "the step must spend its whole budget when nobody can be admitted, \
             not hold a slice back for a request phase 3 will refuse"
    );
    assert!(
        batch.prefills.iter().all(|p| p.id != RequestId(4)),
        "and the queued request is still not admitted"
    );
}

/// The same, when it is the watermark rather than the slots that refuses.
#[test]
fn a_candidate_the_watermark_refuses_does_not_earn_a_reserve() {
    // block_size 256, 40 total blocks, watermark 25% -> 10 held back.
    // A's 6000-token prompt needs ceil(6000/256) = 24 blocks and fits
    // (40 >= 24 + 10), leaving 16 free. B then needs 8, and 16 < 8 + 10,
    // so the watermark refuses it however long it waits. Decode slots are
    // deliberately plentiful so that the watermark is the only thing
    // saying no — this is the case slot-counting alone would miss.
    //
    // A's prompt spans six steps at a 1024-token budget, so there is a
    // mid-prefill step to observe. Its chunk must stay the whole budget:
    // gated on a non-empty queue alone it would be 1024 - 1024/2 = 512.
    let config = SchedulerConfig::new(1024, 256, 4, 0.25, 0).unwrap();
    let mut s = Scheduler::new(config, 40);
    s.admit(req(1, 6000, 0)).unwrap();
    s.step();
    s.admit(req(2, 2000, 0)).unwrap();
    let batch = s.step();
    assert!(s.is_waiting(RequestId(2)), "the watermark still refuses it");
    let spent: u32 = batch.prefills.iter().map(|p| p.tokens).sum();
    assert_eq!(
        spent, 1024,
        "a request the watermark will refuse must not reserve budget"
    );
}

/// The point of the whole engine: sessions admitted together must run
/// together.
#[test]
fn several_prefilling_sessions_share_a_step_and_take_turns() {
    // Three long prompts, a 4096 budget and a 2048 slice: two sessions
    // fit in a step, so the third is shorted — but a *different* third
    // each step, which is what the rotating cursor is for.
    let config = SchedulerConfig::new(4096, 256, 3, 0.0, 0)
        .unwrap()
        .with_prefill_slice(2048);
    let mut s = Scheduler::new(config, 100_000);
    for id in 1..=3 {
        s.admit(NewRequest {
            id: RequestId(id),
            prompt_tokens: 60_000,
            max_output_tokens: 16,
        })
        .expect("admitted");
    }
    let mut batch = BatchDescription::default();
    // One truncated admission per step, so three steps to get them all
    // running.
    for _ in 0..3 {
        batch.prefills.clear();
        s.step_into(&mut batch);
    }
    assert_eq!(s.running_len(), 3, "all three sessions running");

    let mut served: [u32; 4] = [0; 4];
    for _ in 0..3 {
        batch.prefills.clear();
        s.step_into(&mut batch);
        assert!(
            batch.prefills.len() > 1,
            "a step must be shared, not handed to one session: {:?}",
            batch.prefills
        );
        for item in &batch.prefills {
            assert!(
                item.tokens <= 2048,
                "no session may exceed its slice: {item:?}"
            );
            served[item.id.0 as usize] += item.tokens;
        }
    }
    for id in 1..=3 {
        assert!(
            served[id] > 0,
            "session {id} got nothing across three steps: {served:?}"
        );
    }
}

/// Regression: one long prompt must not own every step.
#[test]
fn a_long_prompt_no_longer_starves_the_sessions_beside_it() {
    let config = SchedulerConfig::new(4096, 256, 3, 0.0, 0)
        .unwrap()
        .with_prefill_slice(2048);
    let mut s = Scheduler::new(config, 100_000);
    s.admit(NewRequest {
        id: RequestId(1),
        prompt_tokens: 200_000,
        max_output_tokens: 16,
    })
    .expect("admitted");
    let mut batch = BatchDescription::default();
    s.step_into(&mut batch);
    s.admit(NewRequest {
        id: RequestId(2),
        prompt_tokens: 60_000,
        max_output_tokens: 16,
    })
    .expect("admitted");

    // Step once to admit the newcomer. Admission alone proves nothing —
    // a serial loop admits it too, then never serves it again — so the
    // assertion is about the steps *after* it is running.
    batch.prefills.clear();
    s.step_into(&mut batch);
    assert!(s.is_running(RequestId(2)), "newcomer admitted");

    let mut served_while_running = 0;
    for _ in 0..4 {
        batch.prefills.clear();
        s.step_into(&mut batch);
        if batch.prefills.iter().any(|p| p.id == RequestId(2)) {
            served_while_running += 1;
        }
    }
    assert_eq!(
        served_while_running, 4,
        "an admitted session must keep progressing while the 200K prompt \
             beside it is still prefilling, not merely be admitted and parked"
    );
}

#[test]
fn preemption_resets_progress_and_frees_blocks_then_requeues_at_the_front() {
    let mut s = sched(1024, 256, 4, 8);
    s.admit(req(1, 200, 0)).unwrap();
    s.admit(req(2, 200, 0)).unwrap();
    s.step(); // both admitted and fully prefilled (small prompts, big budget)

    assert!(s.is_running(RequestId(1)));
    let free_before = s.free_attention_blocks();

    assert!(s.preempt(RequestId(1)));
    assert!(!s.is_running(RequestId(1)));
    assert!(s.is_waiting(RequestId(1)));
    assert!(
        s.free_attention_blocks() > free_before,
        "preemption must free the preempted request's reserved blocks"
    );

    // Re-admitted request 1 must recompute from scratch.
    let batch = s.step();
    let re_admitted = batch
        .prefills
        .iter()
        .find(|p| p.id == RequestId(1))
        .expect("request 1 should be re-admitted first (front of queue)");
    assert_eq!(
        re_admitted.tokens, 200,
        "recompute starts from token 0 again"
    );
}

/// Speculative decode draft tokens (whether MTP or n-gram) must enter the per-step budget
/// calculation, sized for the drafted case rather than the accepted
/// case, or admission oscillates as the acceptance rate varies.
#[test]
fn draft_tokens_are_charged_against_the_step_budget_for_every_decode() {
    let config = SchedulerConfig::new(20, 4, 3, 0.0, 3).unwrap(); // 1 + 3 draft = 4 tokens/decode
    let mut s = Scheduler::new(config, 100);
    s.admit(req(1, 4, 10)).unwrap();
    s.admit(req(2, 4, 10)).unwrap();
    s.step(); // both prefill fully (4 tokens each, budget 20)

    // Now both are decode-ready: 2 requests * 4 tokens/decode = 8
    // tokens of the 20-token budget, leaving 12 for prefill.
    s.admit(req(3, 12, 0)).unwrap();
    let batch = s.step();
    assert_eq!(batch.decodes.len(), 2);
    assert!(batch.decodes.iter().all(|d| d.tokens == 4));
    let prefill_tokens: u32 = batch.prefills.iter().map(|p| p.tokens).sum();
    assert_eq!(
        prefill_tokens, 12,
        "exactly the budget left after both decodes"
    );
}

/// The verify pass writes a full draft window of K/V before acceptance
/// truncates anything, so a drafting scheduler must reserve that window
/// as scratch beyond `full_seq_len` — a sequence one emission short of
/// its cap still verifies a full window.
#[test]
fn draft_scratch_is_reserved_beyond_the_full_sequence_length() {
    // block_size 256, 4 total blocks. A 1024-token request exactly fills
    // capacity with drafting off...
    let plain = SchedulerConfig::new(2048, 256, 1, 0.0, 0).unwrap();
    let mut s = Scheduler::new(plain, 4);
    s.admit(req(1, 512, 512)).unwrap();
    assert!(s.step().prefills.iter().any(|p| p.id == RequestId(1)));
    assert_eq!(s.free_attention_blocks(), 0);

    // ...but with 3 draft tokens per step, the same request needs a 5th
    // block for the verify window's scratch rows and must be rejected.
    let drafting = SchedulerConfig::new(2048, 256, 1, 0.0, 3).unwrap();
    let mut s = Scheduler::new(drafting, 4);
    assert!(!s.can_admit(&req(2, 512, 512)));
    assert!(matches!(
        s.admit(req(2, 512, 512)),
        Err(AdmissionError::ExceedsTotalCapacity { .. })
    ));

    // A request whose scratch fits inside its last block's padding is
    // unaffected: 1021 + 3 still rounds to 4 blocks.
    s.admit(req(3, 512, 509)).unwrap();
    assert!(s.step().prefills.iter().any(|p| p.id == RequestId(3)));
    assert_eq!(s.free_attention_blocks(), 0);
}

#[test]
fn a_request_with_no_output_budget_is_not_scheduled_for_decode() {
    let mut s = sched(300, 256, 1, 8);
    s.admit(req(1, 10, 0)).unwrap();
    s.step();
    assert!(s.step().decodes.is_empty());
}

#[test]
fn accepted_speculative_tokens_advance_without_exceeding_the_output_limit() {
    let mut s = sched(300, 256, 1, 8);
    s.admit(req(1, 10, 3)).unwrap();
    s.step();
    assert_eq!(s.step().decodes.len(), 1);
    assert!(s.advance_speculative(RequestId(1), 99));
    assert!(s.step().decodes.is_empty());
}

#[test]
fn restored_prefix_skips_only_the_computed_prompt_tokens() {
    let mut s = sched(300, 256, 1, 8);
    s.admit_with_prefix(req(1, 600, 10), 512).unwrap();
    let batch = s.step();
    assert_eq!(batch.prefills[0].tokens, 88);
    assert!(s.step().decodes.len() == 1);
}

#[test]
fn a_prefix_credited_after_the_first_grant_shortens_the_prefill() {
    let mut s = sched(300, 256, 1, 8);
    s.admit(req(1, 900, 10)).unwrap();
    // The first grant is made against the whole prompt.
    let first = s.step().prefills[0].tokens;
    assert!(first < 400);
    // The engine resumed at 512, so 388 of the prompt were left to run,
    // the first grant among them.
    assert!(s.credit_prefix(RequestId(1), 512));
    let mut granted = first;
    loop {
        let batch = s.step();
        match batch.prefills.first() {
            Some(prefill) => granted += prefill.tokens,
            None => {
                assert_eq!(batch.decodes.len(), 1, "the prompt is complete");
                break;
            }
        }
    }
    assert_eq!(granted, 900 - 512);
    // A credit never runs past the prompt, and needs a running request.
    assert!(s.credit_prefix(RequestId(1), 10_000));
    assert!(!s.credit_prefix(RequestId(2), 1));
}

#[test]
fn restored_prefix_cannot_extend_beyond_the_prompt() {
    let mut s = sched(300, 256, 1, 8);
    assert!(matches!(
        s.admit_with_prefix(req(1, 10, 1), 11),
        Err(AdmissionError::InvalidReusablePrefix { .. })
    ));
}

#[test]
fn a_slot_may_only_speculatively_reserve_its_share_of_the_pool() {
    // 12 blocks across 3 decode slots is 4 blocks each: 1024 tokens.
    let s = sched(4096, 256, 3, 12);
    assert_eq!(s.per_slot_token_ceiling(), 1024);
    // One slot: the whole pool is its share.
    let s = sched(4096, 256, 1, 12);
    assert_eq!(s.per_slot_token_ceiling(), 12 * 256);
}

#[test]
fn a_refusal_names_itself() {
    // `can_admit` is a bool, and a caller told only "no" cannot tell a
    // prompt that will never fit from a queue that is momentarily full.
    let mut s = sched(4096, 256, 3, 12);
    let too_big = req(1, 100_000, 0);
    assert!(!s.can_admit(&too_big));
    match s.refusal_for(&too_big) {
        Some(AdmissionError::ExceedsTotalCapacity { total_blocks, .. }) => {
            assert_eq!(total_blocks, 12);
        }
        other => panic!("expected a capacity refusal, got {other:?}"),
    }
    // Fits, and nothing is queued yet.
    let fits = req(2, 512, 128);
    assert!(s.refusal_for(&fits).is_none());
    // Fill the waiting queue and the reason changes.
    while s.can_admit(&req(9, 256, 16)) {
        if s.admit(req(100 + s.waiting_len() as u64, 256, 16)).is_err() {
            break;
        }
    }
    assert!(matches!(
        s.refusal_for(&req(999, 256, 16)),
        Some(AdmissionError::WaitingQueueFull { .. })
    ));
}

#[test]
fn an_uncapped_output_ceiling_starves_the_slots_beside_it() {
    // Why `Scheduler::per_slot_token_ceiling` exists. A running request
    // reserves `prompt + max_output_tokens` of real pages for its whole
    // life, so a caller's speculative ceiling is taken out of its
    // neighbours' capacity whether or not it is ever reached.
    //
    // 1024 blocks, three decode slots, 256-token blocks: one slot's
    // share is 341 blocks, or 87,296 tokens. Three sessions with a
    // 20,000-token prompt each, asking for 200,000 output tokens, need
    // 860 blocks apiece — so the pool runs out after the first.
    let uncapped = |output| {
        let config = SchedulerConfig::new(4096, 256, 3, 0.0, 0).unwrap();
        let mut s = Scheduler::new(config, 1024);
        for id in 1..=3 {
            s.admit(NewRequest {
                id: RequestId(id),
                prompt_tokens: 20_000,
                max_output_tokens: output,
            })
            .expect("all three are feasible against the whole pool");
        }
        let mut batch = BatchDescription::default();
        for _ in 0..6 {
            batch.prefills.clear();
            s.step_into(&mut batch);
        }
        s.running_len()
    };
    assert_eq!(uncapped(200_000), 1, "an uncapped ceiling takes the pool");

    // Capped to what one slot may reserve, all three run at once.
    let config = SchedulerConfig::new(4096, 256, 3, 0.0, 0).unwrap();
    let ceiling = Scheduler::new(config, 1024).per_slot_token_ceiling();
    assert_eq!(uncapped(ceiling - 20_000), 3, "capped, every slot fits");
}

/// A prompt cut short beside decodes goes back to whole slices, not to a
/// slice's length from wherever it was left.
#[test]
fn a_grant_ends_where_a_slice_does() {
    let config = SchedulerConfig::new(4096, 256, 3, 0.0, 0)
        .unwrap()
        .with_prefill_slice(2048);
    let mut s = Scheduler::new(config, 10_000);
    s.admit_with_prefix(
        NewRequest {
            id: RequestId(1),
            prompt_tokens: 10_000,
            max_output_tokens: 16,
        },
        832,
    )
    .unwrap();
    let granted: Vec<u32> = (0..5)
        .map(|_| s.step().prefills.iter().map(|p| p.tokens).sum())
        .collect();
    assert_eq!(granted, [1216, 2048, 2048, 2048, 1808]);
}

#[test]
fn a_step_says_whether_its_prompt_was_held_to_the_limit() {
    for (limit, held) in [(Duration::from_millis(300), true), (Duration::ZERO, false)] {
        let mut s = paced(limit);
        let of = |id, prompt_tokens| NewRequest {
            id: RequestId(id),
            prompt_tokens,
            max_output_tokens: 64,
        };
        s.admit(of(101, 256)).unwrap();
        assert!(!s.step().paced, "nobody decodes yet");
        s.admit(of(102, 8000)).unwrap();
        let beside = s.step();
        assert!(!beside.decodes.is_empty() && beside.has_prefill());
        assert_eq!(beside.paced, held);
    }
}

fn paced(max_step: Duration) -> Scheduler {
    let config = SchedulerConfig::new(4096, 256, 3, 0.0, 0)
        .unwrap()
        .with_prefill_slice(2048)
        .with_max_step(max_step);
    Scheduler::new(config, 10_000)
}

/// Step `s`, on a device whose decodes take 20 ms and whose prompt tokens
/// take 0.5 ms each.
fn timed_step(s: &mut Scheduler) -> (usize, u32) {
    let batch = s.step();
    let prompt: u32 = batch.prefills.iter().map(|p| p.tokens).sum();
    let ms = if batch.decodes.is_empty() { 0.0 } else { 20.0 } + 0.5 * f64::from(prompt);
    s.observe_step(
        batch.decodes.len(),
        prompt,
        Duration::from_secs_f64(ms / 1e3),
    );
    (batch.decodes.len(), prompt)
}

/// One session decodes, another brings a long prompt: the prompt's pieces
/// settle at what fits the limit, and are whole again once nobody decodes.
#[test]
fn a_long_prompt_is_paced_only_while_somebody_decodes() {
    let mut s = paced(Duration::from_millis(300));
    s.admit(NewRequest {
        id: RequestId(1),
        prompt_tokens: 100,
        max_output_tokens: 40,
    })
    .unwrap();
    assert_eq!(timed_step(&mut s), (0, 100));
    assert_eq!(timed_step(&mut s), (1, 0));
    s.admit(NewRequest {
        id: RequestId(2),
        prompt_tokens: 60_000,
        max_output_tokens: 16,
    })
    .unwrap();
    // One block to measure with, then (300 - 20) / 0.5 less a remainder.
    assert_eq!(timed_step(&mut s), (1, 256));
    for _ in 0..5 {
        let (decodes, prompt) = timed_step(&mut s);
        assert_eq!(decodes, 1);
        // The grant that reaches a slice's end stops there.
        assert!((1..=512).contains(&prompt), "{prompt}");
    }
    assert!(s.finish_request(RequestId(1)));
    let (_, catching_up) = timed_step(&mut s);
    assert!(catching_up <= 2048);
    assert_eq!(timed_step(&mut s), (0, 2048));
}

/// Rule 3 with the limit in force: however long the decodes take, a prompt
/// beside them gets a block a step.
#[test]
fn a_step_over_its_limit_still_carries_a_block() {
    let mut s = paced(Duration::from_millis(1));
    for id in 1..=2 {
        s.admit(NewRequest {
            id: RequestId(id),
            prompt_tokens: 100,
            max_output_tokens: 400,
        })
        .unwrap();
    }
    timed_step(&mut s);
    timed_step(&mut s);
    s.admit(NewRequest {
        id: RequestId(3),
        prompt_tokens: 1024,
        max_output_tokens: 16,
    })
    .unwrap();
    for _ in 0..4 {
        assert_eq!(timed_step(&mut s), (2, 256));
    }
}

/// With a share of the time kept for it, a session that decodes goes on
/// beside a long prompt at that part of its speed, the prompt takes the rest,
/// and is alone again once nobody decodes.
#[test]
fn a_session_keeps_its_share_beside_a_long_prompt() {
    let config = SchedulerConfig::new(4096, 256, 3, 0.0, 0)
        .unwrap()
        .with_prefill_slice(2048)
        .with_max_step(Duration::from_millis(300))
        .with_decode_share(50);
    let mut s = Scheduler::new(config, 10_000);
    let of = |id, prompt_tokens, max_output_tokens| NewRequest {
        id: RequestId(id),
        prompt_tokens,
        max_output_tokens,
    };
    s.admit(of(1, 100, 4000)).unwrap();
    timed_step(&mut s);
    timed_step(&mut s);
    s.admit(of(2, 60_000, 16)).unwrap();
    let (mut decoded, mut prompt, mut run, mut longest) = (0, 0, 0, 0);
    while prompt < 50_000 {
        let (decodes, tokens) = timed_step(&mut s);
        decoded += decodes;
        prompt += tokens;
        run = if tokens == 0 { run + 1 } else { 0 };
        longest = longest.max(run);
    }
    // The prompt has 25 s of a token's 0.5 ms, and so has the decoding, in
    // steps of 20 ms.
    assert!((1180..=1280).contains(&decoded), "{decoded}");
    // No prompt waits longer than the step before it took.
    assert!(longest <= 300 / 20, "{longest}");
    assert!(s.finish_request(RequestId(1)));
    assert!(timed_step(&mut s).1 > 0);
    assert!(timed_step(&mut s).1 > 512);
}

/// A request that comes in while the time is the decoding sessions' waits for
/// its share to begin and no longer.
#[test]
fn a_new_request_starts_when_the_share_is_paid() {
    let config = SchedulerConfig::new(4096, 256, 3, 0.0, 0)
        .unwrap()
        .with_max_step(Duration::from_millis(300))
        .with_decode_share(50);
    let mut s = Scheduler::new(config, 10_000);
    let of = |id, prompt_tokens| NewRequest {
        id: RequestId(id),
        prompt_tokens,
        max_output_tokens: 400,
    };
    s.admit(of(1, 100)).unwrap();
    timed_step(&mut s);
    timed_step(&mut s);
    s.admit(of(2, 256)).unwrap();
    // The first piece of a prompt is not waited for: what it takes is paid
    // for after it. 128 ms, of which this step's own 20.
    assert_eq!(timed_step(&mut s), (1, 256));
    s.admit(of(3, 256)).unwrap();
    let waited = (0..).find(|_| timed_step(&mut s).1 > 0).unwrap();
    assert_eq!(waited, 6);
}

/// A request whose grant was taken back keeps its place and its blocks, and
/// is granted the same tokens again.
#[test]
fn a_grant_taken_back_is_made_again() {
    let mut s = sched(4096, 256, 3, 100_000);
    s.admit(req(1, 6000, 16)).expect("admitted");
    let first = s.step();
    let free = s.free_attention_blocks();
    assert!(s.take_back(RequestId(1), first.prefills[0].tokens));
    let again = s.step();
    assert_eq!(first.prefills, again.prefills);
    assert_eq!(s.free_attention_blocks(), free);
    assert!(s.is_running(RequestId(1)));
    assert!(!s.take_back(RequestId(2), 1));
}
