use super::*;

/// Build a linear chain of `n` blocks, each `block_size` tokens, with a
/// GDN snapshot retained every `retention_interval` tokens.
fn build_chain(
    block_size: u32,
    retention_interval: u32,
    n_blocks: u32,
) -> (Vec<PrefixBlock>, Vec<BlockHash>) {
    let mut parent = ROOT_HASH;
    let mut prefix = Vec::new();
    let mut hashes = Vec::new();
    for i in 0..n_blocks {
        // Distinct "tokens" per block so hashes differ; content doesn't
        // matter for these tests beyond uniqueness.
        let tokens = [i, i + 1000];
        let hash = hash_block(parent, &tokens);
        let token_end = (i + 1) * block_size;
        let gdn_snapshot = token_end
            .is_multiple_of(retention_interval)
            .then_some(BlockId(i));
        prefix.push(PrefixBlock {
            hash,
            block: BlockId(i),
            gdn_snapshot,
        });
        hashes.push(hash);
        parent = hash;
    }
    (prefix, hashes)
}

#[test]
fn insert_then_match_returns_the_full_chain() {
    let tree = RadixTree::new(256);
    let (prefix, hashes) = build_chain(256, 2048, 4);
    tree.insert(&prefix);

    let m = tree.match_prefix(&hashes);
    assert_eq!(m.matched_tokens, 4 * 256);
    assert_eq!(m.blocks.len(), 4);
    assert_eq!(m.matched_hash, Some(hashes[3]));
}

#[test]
fn match_stops_at_first_divergence() {
    let tree = RadixTree::new(256);
    let (prefix, hashes) = build_chain(256, 2048, 4);
    tree.insert(&prefix);

    let mut query = hashes[0..2].to_vec();
    query.push(0xDEAD_BEEF); // diverges after 2 matched blocks
    query.push(hashes[3]); // would-be match, but chain already broke

    let m = tree.match_prefix(&query);
    assert_eq!(m.matched_tokens, 2 * 256);
    assert_eq!(m.blocks.len(), 2);
}

#[test]
fn empty_query_matches_nothing() {
    let tree = RadixTree::new(256);
    let (prefix, _) = build_chain(256, 2048, 4);
    tree.insert(&prefix);

    let m = tree.match_prefix(&[]);
    assert_eq!(m.matched_tokens, 0);
    assert!(m.blocks.is_empty());
    assert!(m.gdn_snapshot.is_none());
}

/// AGENTS.md rule 2, the load-bearing test for this module: a matched
/// KV prefix does not imply a GDN snapshot at the same length. GDN
/// reuse must truncate down to the largest retained boundary at or
/// below the matched length, exactly like `CacheConfig::retention_floor`
/// computes — this test proves the tree actually enforces that via
/// real inserted nodes, not just the arithmetic helper.
#[test]
fn gdn_reuse_truncates_to_retained_snapshot_boundary_not_full_match_length_regression() {
    let block_size = 256;
    let retention_interval = 2048; // snapshot every 8 blocks
    let tree = RadixTree::new(block_size);
    // 20 blocks = 5120 tokens; snapshots retained at block 8 (2048) and
    // block 16 (4096). Block 20 (5120) is not itself a boundary.
    let (prefix, hashes) = build_chain(block_size, retention_interval, 20);
    tree.insert(&prefix);

    // Full match: 20/20 blocks, 5120 tokens matched.
    let m = tree.match_prefix(&hashes);
    assert_eq!(m.matched_tokens, 5120);
    assert_eq!(
        m.gdn_matched_tokens, 4096,
        "GDN reuse must truncate to the last retained snapshot (4096), \
             not the full matched length (5120)"
    );

    // Partial match landing between two snapshot boundaries (18 blocks
    // = 4608 tokens, between the 4096 and the next-would-be 6144
    // boundary) must still only offer the 4096 snapshot.
    let partial = &hashes[0..18];
    let m2 = tree.match_prefix(partial);
    assert_eq!(m2.matched_tokens, 4608);
    assert_eq!(m2.gdn_matched_tokens, 4096);

    // A match that doesn't even reach the first snapshot boundary (5
    // blocks = 1280 tokens < 2048) offers no GDN reuse at all.
    let too_short = &hashes[0..5];
    let m3 = tree.match_prefix(too_short);
    assert_eq!(m3.matched_tokens, 1280);
    assert_eq!(m3.gdn_snapshot, None);
    assert_eq!(m3.gdn_matched_tokens, 0);
}

#[test]
fn ref_counted_nodes_are_not_evicted() {
    let tree = RadixTree::new(256);
    let (prefix, hashes) = build_chain(256, 2048, 3);
    tree.insert(&prefix);
    tree.incr_ref_chain(&hashes);

    let evicted = tree.evict_unreferenced(10);
    assert!(evicted.is_empty(), "referenced nodes must not be evicted");

    tree.decr_ref_chain(&hashes);
    let evicted = tree.evict_unreferenced(10);
    assert_eq!(evicted.len(), 3, "released nodes should now be evictable");
}

#[test]
fn pinned_nodes_are_never_evicted_even_at_zero_refs() {
    let tree = RadixTree::new(256);
    let (prefix, hashes) = build_chain(256, 2048, 2);
    tree.insert(&prefix);
    tree.pin_chain(&hashes);

    let evicted = tree.evict_unreferenced(10);
    assert!(evicted.is_empty(), "pinned nodes must survive eviction");
    assert_eq!(tree.len(), 2);
}

#[test]
fn eviction_only_removes_leaves_first() {
    let tree = RadixTree::new(256);
    let (prefix, hashes) = build_chain(256, 2048, 3);
    tree.insert(&prefix);
    // Nothing referenced; root->A->B->C chain, all unreferenced.

    let evicted = tree.evict_unreferenced(1);
    assert_eq!(evicted, vec![BlockId(2)], "leaf (last block) evicted first");
    assert_eq!(tree.len(), 2);
    assert!(tree.contains(hashes[0]));
    assert!(tree.contains(hashes[1]));
    assert!(!tree.contains(hashes[2]));
}

#[test]
fn detailed_eviction_returns_the_hash_for_side_store_cleanup() {
    let tree = RadixTree::new(256);
    let (prefix, hashes) = build_chain(256, 2048, 2);
    tree.insert(&prefix);
    let evicted = tree.evict_unreferenced_entries(1);
    assert_eq!(evicted.len(), 1);
    assert_eq!(evicted[0].hash, hashes[1]);
    assert_eq!(evicted[0].block, BlockId(1));
    assert!(!tree.contains(hashes[1]));
}

#[test]
fn eviction_is_lru_ordered() {
    let tree = RadixTree::new(256);
    // Two independent single-block chains (both children of root).
    let a = PrefixBlock {
        hash: hash_block(ROOT_HASH, &[1]),
        block: BlockId(0),
        gdn_snapshot: None,
    };
    let b = PrefixBlock {
        hash: hash_block(ROOT_HASH, &[2]),
        block: BlockId(1),
        gdn_snapshot: None,
    };
    tree.insert(std::slice::from_ref(&a));
    tree.insert(std::slice::from_ref(&b));

    // Touch `a` (ref then release) after `b`, so `a` becomes more
    // recently used than `b`.
    tree.incr_ref_chain(&[b.hash]);
    tree.decr_ref_chain(&[b.hash]);
    tree.incr_ref_chain(&[a.hash]);
    tree.decr_ref_chain(&[a.hash]);

    let evicted = tree.evict_unreferenced(1);
    assert_eq!(
        evicted,
        vec![BlockId(1)],
        "b (LRU) must be evicted before a"
    );
}

#[test]
fn reinserting_an_existing_prefix_preserves_ref_count() {
    let tree = RadixTree::new(256);
    let (prefix, hashes) = build_chain(256, 2048, 2);
    tree.insert(&prefix);
    tree.incr_ref_chain(&hashes);

    // A second worker inserts the same prefix (e.g. after its own
    // prefill of the same content).
    tree.insert(&prefix);

    assert_eq!(
        tree.ref_count(hashes[0]),
        1,
        "re-inserting an existing node must not reset its ref count"
    );
}
