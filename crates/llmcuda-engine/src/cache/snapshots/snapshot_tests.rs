use super::*;

#[cfg(feature = "cuda")]
#[test]
fn default_retention_slot_keeps_natural_groups_separate() {
    let layout = layout(&ModelConfig::qwen3_6_35b_a3b(), 2048);
    assert_eq!(layout.attention_bytes(), 40 * 1024 * 1024);
    assert_eq!(layout.gdn_bytes(), 65_863_680);
    assert_eq!(layout.attention_bytes() + layout.gdn_bytes(), 107_806_720);
}

#[cfg(feature = "cuda")]
#[test]
fn q8_kv_snapshots_shrink_with_the_cache() {
    use llmcuda_model::{KvCacheType, KvCacheTypes};
    let f16 = ModelConfig::k2_horizon_36b_a4b();
    // 48 layers x 2048 positions x 2 halves x 2 KiB.
    assert_eq!(snapshot_bytes_per_interval(&f16, 2048), 384 << 20);
    assert_eq!(snapshot_bytes_per_state(&f16), 0);
    let q8 = ModelConfig {
        kv_cache: KvCacheTypes {
            k: KvCacheType::Q8_0,
            v: KvCacheType::Q8_0,
        },
        ..f16
    };
    // The same rows at 1088 bytes per half, 17/32 of binary16.
    assert_eq!(snapshot_bytes_per_interval(&q8, 2048), 48 * 2048 * 2 * 1088);
}

#[cfg(feature = "cuda")]
#[test]
fn a_budget_buys_states_for_its_sequences_and_intervals_with_the_rest() {
    let config = ModelConfig::qwen3_6_35b_a3b();
    let interval = snapshot_bytes_per_interval(&config, 2048);
    let state = snapshot_bytes_per_state(&config);
    assert_eq!((interval, state), (40 << 20, 65_863_680));

    // 8 GiB for three sequences: 24 states, and 167 intervals where the
    // same bytes held 79 when every interval carried a state of its own.
    let size = SnapshotArenaSize::for_budget(8 << 30, 3, interval, state);
    assert_eq!(size.states, 3 * SNAPSHOT_STATES_PER_SEQUENCE);
    assert_eq!(size.intervals, 167);
    assert!(size.bytes(interval, state) <= 8 << 30);
    assert_eq!((8u64 << 30) / (interval + state) as u64, 79);

    // Too little for every sequence's states: as many as the budget
    // holds with an interval each, never more states than intervals.
    let small = SnapshotArenaSize::for_budget(1 << 30, 3, interval, state);
    assert_eq!(
        small,
        SnapshotArenaSize {
            intervals: 11,
            states: 9
        }
    );

    // Full coverage of a context stops at the states its sequences use.
    assert_eq!(
        SnapshotArenaSize::covering(198, 3),
        SnapshotArenaSize {
            intervals: 198,
            states: 24
        }
    );
    assert_eq!(
        SnapshotArenaSize::covering(6, 3),
        SnapshotArenaSize::dense(6)
    );
}

#[test]
fn a_yielded_state_is_reassigned_only_when_none_is_free() {
    let pool = ClaimPool::new(vec![1u32, 2]);
    let first = pool.take().expect("a free state");
    let second = pool.take().expect("the other free state");
    assert!(pool.take().is_none(), "both are held");
    assert_eq!(pool.obtainable(), 0);

    first
        .yielded
        .store(true, std::sync::atomic::Ordering::Release);
    assert_eq!(pool.obtainable(), 1);
    assert!(first.present(), "yielding does not give the state up");

    let third = pool.take().expect("the yielded state is reassigned");
    assert!(!first.present());
    assert!(second.present() && third.present());
}

#[test]
fn the_least_recently_used_yielded_state_goes_first() {
    let pool = ClaimPool::new(vec![1u32, 2, 3]);
    let claims: Vec<_> = (0..3).map(|_| pool.take().expect("free")).collect();
    for claim in &claims {
        claim
            .yielded
            .store(true, std::sync::atomic::Ordering::Release);
    }
    // Resuming from the oldest holds it again and makes it the newest.
    assert!(pool.hold(&claims[0]));
    let _fourth = pool.take().expect("a yielded state");
    assert!(claims[0].present() && !claims[1].present() && claims[2].present());
}

#[test]
fn a_resumed_state_outlives_a_later_yield() {
    let pool = ClaimPool::new(vec![1u32]);
    let first = pool.take().expect("free");
    assert!(pool.hold(&first));
    first
        .yielded
        .store(true, std::sync::atomic::Ordering::Release);
    assert!(pool.take().is_none(), "a fork point is not reassigned");
    assert!(first.present());
}

#[test]
fn a_state_released_under_a_waiting_request_goes_when_it_settles() {
    let pool = ClaimPool::new(vec![1u32]);
    let claim = pool.take().expect("free");
    assert!(pool.hold(&claim));
    claim.release();
    assert!(claim.present(), "a queued request still has to restore it");
    assert!(!pool.hold(&claim), "but no new request may start waiting");
    claim.settle();
    assert!(!claim.present());
    assert_eq!(pool.pool.available(), 1);
}

#[test]
fn a_state_that_has_gone_cannot_be_held() {
    let pool = ClaimPool::new(vec![1u32]);
    let first = pool.take().expect("free");
    first
        .yielded
        .store(true, std::sync::atomic::Ordering::Release);
    let _second = pool.take().expect("reassigned");
    assert!(!pool.hold(&first));
}

#[test]
fn the_claim_list_never_outgrows_the_pool() {
    let pool = ClaimPool::new(vec![1u32, 2]);
    for _ in 0..100 {
        // One long-lived state and a stream of short-lived ones, as a
        // sequence's fork point and its passing boundaries are.
        drop(pool.take().expect("free"));
    }
    let kept = pool.take().expect("free");
    for _ in 0..100 {
        let passing = pool.take().expect("free");
        passing.release();
    }
    assert!(kept.present());
    assert!(pool.claims.lock().unwrap().len() <= 3);
}

#[test]
fn dropping_a_snapshot_returns_its_state() {
    let pool = ClaimPool::new(vec![1u32]);
    drop(pool.take().expect("free"));
    assert_eq!(pool.pool.available(), 1);
    assert!(pool.take().is_some());
}

#[test]
fn a_lease_returns_its_slot_only_after_drop() {
    let pool = LeasePool::new(vec![7u32]);
    let lease = pool.checkout().expect("one slot available");
    assert!(pool.checkout().is_none());
    assert_eq!(*lease, 7);
    drop(lease);
    assert_eq!(*pool.checkout().expect("slot returned"), 7);
}
