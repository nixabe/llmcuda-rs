use super::*;

fn speculator(n_match: usize, n_min: usize, n_max: usize) -> NgramModSpeculator {
    let table = Rc::new(RefCell::new(NgramModTable::new(n_match, 1 << 16)));
    NgramModSpeculator::new(
        NgramModConfig::new(n_match, n_min, n_max, 512).unwrap(),
        table,
    )
}

fn propose(spec: &mut NgramModSpeculator, cap: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(cap);
    spec.propose_into(&mut out);
    out
}

#[test]
fn table_records_the_newest_continuation() {
    let mut table = NgramModTable::new(2, 64);
    table.add(&[1, 2, 3]);
    assert_eq!(table.get(&[1, 2]), 3);
    assert_eq!(table.used(), 1);
    table.add(&[1, 2, 7]);
    assert_eq!(table.get(&[1, 2]), 7);
    assert_eq!(table.used(), 1, "overwrites do not grow occupancy");
    table.reset();
    assert_eq!(table.get(&[1, 2]), NGRAM_MOD_EMPTY);
}

#[test]
fn drafts_chain_through_the_table_up_to_n_max() {
    let mut spec = speculator(2, 0, 3);
    // Prompt teaches (1,2)->3, (2,3)->4, (3,4)->5; generation reaches
    // the (1, 2) tail again.
    spec.observe_all(&[1, 2, 3, 4, 5, 9, 1]);
    spec.observe(2);
    assert_eq!(propose(&mut spec, 3), [3, 4, 5]);
}

#[test]
fn a_chain_shorter_than_n_min_is_dropped() {
    // The prompt keys only up to (2,3)->4 — (3,4) is never a key, so
    // the chain from the (1,2) tail breaks after two tokens.
    let mut spec = speculator(2, 3, 4);
    spec.observe_all(&[9, 8, 1, 2, 3, 4]);
    spec.observe(1);
    spec.observe(2);
    assert_eq!(propose(&mut spec, 4), Vec::<i32>::new());
    // The same chain passes once n_min allows it.
    let mut spec = speculator(2, 2, 4);
    spec.observe_all(&[9, 8, 1, 2, 3, 4]);
    spec.observe(1);
    spec.observe(2);
    assert_eq!(propose(&mut spec, 4), [3, 4]);
}

#[test]
fn generated_tokens_are_indexed_in_chunks() {
    let mut spec = speculator(2, 0, 2);
    spec.observe_all(&[9, 9]);
    // Feed a repeating cycle as "generated" tokens; after the 32-token
    // chunk threshold the table has seen the cycle and drafts it.
    for round in 0..64 {
        spec.observe([1, 2, 3][round % 3]);
    }
    let draft = propose(&mut spec, 2);
    assert!(!draft.is_empty(), "cycle was indexed and should draft");
    // Whatever the chain drafted came from the observed cycle.
    for &token in &draft {
        assert!([1, 2, 3].contains(&token));
    }
}

#[test]
fn five_low_acceptance_rounds_reset_the_shared_table() {
    let mut spec = speculator(2, 0, 4);
    spec.observe_all(&[1, 2, 3, 4, 5, 9, 1]);
    spec.observe(2);
    assert!(!propose(&mut spec, 4).is_empty());
    for _ in 0..4 {
        spec.accept(0);
        assert!(spec.table.borrow().used() > 0, "streak not reached yet");
        assert!(!propose(&mut spec, 4).is_empty());
    }
    spec.accept(0);
    assert_eq!(spec.table.borrow().used(), 0, "fifth low round resets");
    assert_eq!(spec.i_last, 0, "history is re-indexed from scratch");
}

#[test]
fn a_good_round_clears_the_low_streak() {
    let mut spec = speculator(2, 0, 4);
    spec.observe_all(&[1, 2, 3, 4, 5, 9, 1]);
    spec.observe(2);
    for _ in 0..4 {
        assert!(!propose(&mut spec, 4).is_empty());
        spec.accept(0);
    }
    assert!(!propose(&mut spec, 4).is_empty());
    spec.accept(3); // 3 of the 4-token draft accepted — the streak resets
    assert_eq!(spec.n_low, 0);
    assert!(spec.table.borrow().used() > 0);
}

#[test]
fn sequences_share_one_table_through_the_factory_handle() {
    let table = Rc::new(RefCell::new(NgramModTable::new(2, 1 << 16)));
    let config = NgramModConfig::new(2, 0, 3, 512).unwrap();
    let mut a = NgramModSpeculator::new(config, Rc::clone(&table));
    let mut b = NgramModSpeculator::new(config, Rc::clone(&table));
    // Sequence A's prompt teaches the chain; B has never seen those
    // tokens in its own history but drafts from the shared table.
    a.observe_all(&[1, 2, 3, 4, 5]);
    a.observe(9);
    b.observe_all(&[7, 7, 7, 1]);
    b.observe(2);
    assert_eq!(propose(&mut b, 3), [3, 4, 5]);
}

#[test]
fn an_over_occupied_table_is_reset_at_generation_start() {
    let table = Rc::new(RefCell::new(NgramModTable::new(1, 8)));
    let config = NgramModConfig::new(1, 0, 2, 512).unwrap();
    let mut spec = NgramModSpeculator::new(config, Rc::clone(&table));
    // Seven distinct unigram keys into eight slots: > 25% occupied.
    spec.observe_all(&[1, 2, 3, 4, 5, 6, 7, 8]);
    spec.observe(9);
    assert_eq!(table.borrow().used(), 0, "begin reset the table");
    // And the watermark still advanced: the prompt is not re-indexed.
    assert_eq!(spec.i_last, 7);
}

#[test]
fn config_validation_rejects_degenerate_shapes() {
    assert!(NgramModConfig::new(0, 0, 4, 64).is_err());
    assert!(NgramModConfig::new(2, 0, 0, 64).is_err());
    assert!(NgramModConfig::new(24, 48, 64, 24).is_err());
    // Upstream allows n_min > n_max and n_min = 0; so do we.
    assert!(NgramModConfig::new(24, 100, 64, 512).is_ok());
}
