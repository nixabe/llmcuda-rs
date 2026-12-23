use super::*;

fn model() -> ModelConfig {
    ModelConfig::qwen3_6_35b_a3b()
}

#[test]
fn attention_page_bytes_follow_the_models_kv_cache_formats() {
    use llmcuda_model::{KvCacheType, KvCacheTypes};
    let f16 = ModelConfig::k2_horizon_36b_a4b();
    let q8 = ModelConfig {
        kv_cache: KvCacheTypes {
            k: KvCacheType::Q8_0,
            v: KvCacheType::Q8_0,
        },
        ..f16.clone()
    };
    let page = |m: ModelConfig| {
        CacheConfig::with_defaults(m)
            .unwrap()
            .attention_page_bytes()
    };
    // 256 tokens x 48 layers x 2 halves x 2048 B, then 1088 B per half.
    assert_eq!(page(f16), 48 << 20);
    assert_eq!(page(q8), 256 * 48 * 2 * 1088);
}

#[test]
fn zero_block_size_is_rejected() {
    assert_eq!(
        CacheConfig::new(model(), 0, 2048),
        Err(CacheConfigError::ZeroAttentionBlockSize)
    );
}

#[test]
fn zero_retention_interval_is_rejected() {
    assert_eq!(
        CacheConfig::new(model(), 256, 0),
        Err(CacheConfigError::ZeroRetentionInterval)
    );
}

#[test]
fn misaligned_retention_interval_is_rejected() {
    // 2000 is not a multiple of 256.
    assert_eq!(
        CacheConfig::new(model(), 256, 2000),
        Err(CacheConfigError::RetentionNotBlockAligned {
            retention_interval: 2000,
            attention_block_size: 256,
        })
    );
}

/// AGENTS.md rule 1: attention and GDN pages must never share a page
/// size, or the smaller group's capacity gets misreported by the ratio
/// between the two natural sizes (~7x in the upstream incident this
/// rule cites). Ported design: vLLM's `unify_kv_cache_spec_page_size`
/// existing at all is the bug shape this test forbids reintroducing.
#[test]
fn attention_and_gdn_page_sizes_are_never_unified_to_a_shared_max_regression() {
    let cfg = CacheConfig::with_defaults(model()).unwrap();
    let attn_page = cfg.attention_page_bytes();
    let gdn_page = cfg.gdn_page_bytes();

    // The two pages must differ substantially — that's the whole point
    // of keeping them separate. If a future change makes these equal
    // (e.g. by padding one to the other), this is the bug rule 1
    // exists to catch.
    assert_ne!(attn_page, gdn_page);
    let ratio = gdn_page as f64 / attn_page as f64;
    assert!(
        ratio > 5.0,
        "expected GDN page to dwarf an attention page (got ratio {ratio}); \
             if this shrank toward 1.0, something is unifying page geometry"
    );
}

/// AGENTS.md rule 1, other direction: a capacity report must not fuse
/// the two groups into one token figure. Changing GDN slot availability
/// must have zero effect on reported attention token capacity, and vice
/// versa — they are unrelated resources.
#[test]
fn capacity_report_keeps_attention_and_gdn_capacity_independent_regression() {
    let report_a = CapacityReport {
        attention_free_blocks: 100,
        attention_total_blocks: 200,
        attention_block_size: 256,
        gdn_free_slots: 0,
        gdn_total_slots: 50,
        gdn_bytes_per_slot: 60 * 1024 * 1024,
    };
    let report_b = CapacityReport {
        gdn_free_slots: 50,
        ..report_a
    };

    assert_eq!(report_a.attention_token_capacity(), 100 * 256);
    assert_eq!(
        report_a.attention_token_capacity(),
        report_b.attention_token_capacity(),
        "attention token capacity must not depend on GDN slot count"
    );
}

/// AGENTS.md rule 2: retention interval is independent of block size,
/// and shrinking it toward block size is exactly the upstream failure
/// (snapshots consuming ~80% of the pool, hit rate 85% -> 75%, ~18%
/// throughput loss, p99 ~3x worse — vLLM PR #45845). This test doesn't
/// reproduce those measurements (no GPU, no workload here) but it does
/// pin the *mechanism*: shrinking R toward block_size must make the
/// snapshot-to-KV ratio blow up, and the chosen default must keep it
/// well below that regime.
#[test]
fn tiny_retention_interval_would_make_snapshots_dominate_the_pool_regression() {
    let default_cfg = CacheConfig::with_defaults(model()).unwrap();
    let worst_case_cfg = CacheConfig::new(model(), 256, 256).unwrap();

    let default_ratio = default_cfg.snapshot_to_kv_ratio();
    let worst_ratio = worst_case_cfg.snapshot_to_kv_ratio();

    assert!(
        default_ratio < 2.0,
        "default R={} should keep snapshot overhead well under KV growth, got ratio {default_ratio}",
        DEFAULT_GDN_RETENTION_INTERVAL
    );
    assert!(
        worst_ratio > 10.0,
        "R == block_size should make snapshot bytes dwarf per-interval KV bytes, got ratio {worst_ratio}"
    );
    assert!(
        worst_ratio > default_ratio * 5.0,
        "shrinking R toward block_size must sharply worsen the ratio"
    );
}

#[test]
fn retention_floor_rounds_down_to_the_nearest_interval() {
    let cfg = CacheConfig::with_defaults(model()).unwrap(); // R = 2048
    assert_eq!(cfg.retention_floor(0), 0);
    assert_eq!(cfg.retention_floor(2047), 0);
    assert_eq!(cfg.retention_floor(2048), 2048);
    assert_eq!(cfg.retention_floor(4095), 2048);
    assert_eq!(cfg.retention_floor(4096), 4096);
}
