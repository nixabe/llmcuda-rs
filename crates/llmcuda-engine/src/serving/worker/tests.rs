use super::*;

#[test]
fn live_reservations_move_both_natural_cache_groups_together() {
    let model = ModelConfig::qwen3_6_35b_a3b();
    let cache = CacheConfig::with_defaults(model).unwrap();
    let sched = SchedulerConfig::with_defaults(4096, cache.attention_block_size(), 3).unwrap();
    let mut worker = Worker::new(WorkerId(0), DeviceId::cuda(0), cache, sched, 32, 3);
    let id = RequestId(7);
    worker
        .admit(NewRequest {
            id,
            prompt_tokens: 512,
            max_output_tokens: 256,
        })
        .unwrap();
    let batch = worker.step();
    assert_eq!(batch.prefills[0].id, id);
    worker.reserve_cache(id).unwrap();

    // 512 + 256 tokens plus the default 3-token draft window's verify
    // scratch: 771 tokens -> 4 blocks of 256.
    let live = worker.capacity();
    assert_eq!(live.attention_free_blocks, 28);
    assert_eq!(live.gdn_free_slots, 2);
    assert_eq!(worker.kv_utilization(), 4.0 / 32.0);

    assert!(worker.cancel(id));
    let released = worker.capacity();
    assert_eq!(released.attention_free_blocks, 32);
    assert_eq!(released.gdn_free_slots, 3);
}
