use super::{BlockCosts, DraftPolicy, Line, StepCosts};

const PRIOR: BlockCosts = BlockCosts::PRIOR;

#[test]
fn a_new_sequence_drafts_and_a_kept_record_asks_for_the_whole_block() {
    let mut policy = DraftPolicy::new();
    let first = policy.choose(0, 7, PRIOR);
    assert!(first >= 1, "the prior is worth a block");
    for _ in 0..40 {
        let n = policy.choose(0, 7, PRIOR);
        assert!(n >= 1);
        policy.observe(n, n);
    }
    assert_eq!(policy.choose(0, 7, PRIOR), 7);
    // Never more than the drafter's block, and never fewer than asked.
    assert_eq!(policy.choose(0, 3, PRIOR), 3);
    assert_eq!(policy.choose(5, 7, PRIOR), 7);
}

#[test]
fn a_rejected_record_stops_drafting_but_for_a_probe() {
    let mut policy = DraftPolicy::new();
    let mut drafted = Vec::new();
    for _ in 0..64 {
        let n = policy.choose(0, 7, PRIOR);
        drafted.push(n);
        if n > 0 {
            policy.observe(n, 0);
        }
    }
    // Blocks until the record says otherwise, then one draft in every
    // `PROBE_EVERY` steps.
    assert!(drafted[0] >= 1);
    let tail = &drafted[32..];
    assert_eq!(
        tail.iter().filter(|n| **n > 0).count(),
        tail.len() / DraftPolicy::PROBE_EVERY as usize
    );
    assert!(tail.iter().all(|n| *n <= 1));
    // And a record that turns comes back.
    for _ in 0..200 {
        let n = policy.choose(0, 7, PRIOR);
        if n > 0 {
            policy.observe(n, n);
        }
    }
    assert_eq!(policy.choose(0, 7, PRIOR), 7);
}

#[test]
fn a_block_is_cut_where_the_record_falls_off() {
    // The first two drafts kept nine times in ten, the third never.
    let mut policy = DraftPolicy::new();
    let mut asked = Vec::new();
    for step in 0..300 {
        let n = policy.choose(0, 7, PRIOR);
        asked.push(n);
        if n > 0 {
            let kept = if step % 10 == 0 { 0 } else { n.min(2) };
            policy.observe(n, kept);
        }
    }
    // Where blocks grow, one of two kept whole is followed by one of
    // five, which is cut at two; the record's own choice is two.
    let tail = &asked[200..];
    assert!(tail.iter().all(|n| *n == 2 || *n == 5), "{tail:?}");
    assert!(tail.contains(&2));
    assert_eq!(tail.contains(&5), DraftPolicy::GROWS);
    policy.run = 0;
    assert_eq!(policy.choose(0, 7, PRIOR), 2);
}

#[test]
fn a_block_kept_whole_is_followed_by_a_longer_one() {
    if !DraftPolicy::GROWS {
        return;
    }
    let mut policy = DraftPolicy::new();
    // A record that says one draft is not worth a step...
    for _ in 0..40 {
        policy.observe(1, 0);
    }
    assert_eq!(policy.choose(0, 7, PRIOR), 0);
    // ...and a probe that was kept: three next, then seven.
    policy.observe(1, 1);
    assert_eq!(policy.choose(0, 7, PRIOR), 3);
    policy.observe(3, 3);
    assert_eq!(policy.choose(0, 7, PRIOR), 7);
    // A block cut short ends the run.
    policy.observe(7, 2);
    assert!(policy.choose(0, 7, PRIOR) < 7);
}

#[test]
fn a_floor_above_what_is_worth_asking_for_asks_for_nothing() {
    // First drafts kept half the time: one draft is not worth its
    // step, and six are worth less.
    let mut policy = DraftPolicy::new();
    for step in 0..200 {
        let n = policy.choose(0, 7, PRIOR);
        if n > 0 {
            policy.observe(n, step % 2);
        }
    }
    // Nothing but the probes, and those honour the floor.
    let asked: Vec<usize> = (0..4 * DraftPolicy::PROBE_EVERY)
        .map(|_| policy.choose(6, 7, PRIOR))
        .filter(|n| *n > 0)
        .collect();
    assert_eq!(asked, [6; 4]);
}

#[test]
fn what_was_not_verified_is_not_recorded() {
    let mut policy = DraftPolicy::new();
    policy.observe(5, 2);
    assert!(policy.kept[0] > DraftPolicy::PRIOR);
    assert!(policy.kept[1] > DraftPolicy::PRIOR);
    assert!(policy.kept[2] < DraftPolicy::PRIOR);
    assert_eq!(policy.kept[3], DraftPolicy::PRIOR);
    assert_eq!(policy.kept[4], DraftPolicy::PRIOR);
}

#[test]
fn a_line_finds_its_slope_once_the_samples_spread() {
    let mut line = Line::default();
    // One x only: a mean, no slope.
    for _ in 0..10 {
        line.add(0.0, 20.0);
    }
    assert_eq!(line.mean(), Some(20.0));
    assert!(line.fit().is_none());
    // Steps of 0, 2 and 5 drafted rows at 20 ms and 1.5 a row.
    for x in [0.0, 2.0, 5.0].iter().cycle().take(30) {
        line.add(*x, 20.0 + 1.5 * x);
    }
    let (a, b) = line.fit().expect("spread");
    assert!((a - 20.0).abs() < 1e-9 && (b - 1.5).abs() < 1e-9, "{a} {b}");
    // And follows a step that grows: the old samples fade.
    for x in [0.0, 2.0, 5.0].iter().cycle().take(600) {
        line.add(*x, 30.0 + 1.5 * x);
    }
    let (a, _) = line.fit().unwrap();
    assert!((a - 30.0).abs() < 0.01, "{a}");
}

#[test]
fn costs_are_the_prior_until_steps_tell_them_and_then_the_steps() {
    let mut costs = StepCosts::default();
    assert_eq!(costs.costs(), PRIOR);
    // A 20 ms step, 1.6 ms a drafted row, a 3 ms pass and 0.4 a token.
    for n in [0.0, 1.0, 3.0, 7.0].iter().cycle().take(40) {
        costs.model.add(*n, 20.0 + 1.6 * n);
        if *n > 0.0 {
            costs.drafter.add(*n, 3.0 + 0.4 * n);
        }
    }
    let learned = costs.costs();
    assert!((learned.draft - 0.15).abs() < 1e-4, "{learned:?}");
    assert!((learned.row - 0.10).abs() < 1e-4, "{learned:?}");
    // Kept while the samples no longer tell the slope.
    for _ in 0..400 {
        costs.model.add(7.0, 31.2);
    }
    assert_eq!(costs.costs(), learned);
}

#[test]
fn cheaper_blocks_are_worth_drafting_where_the_prior_drafts_none() {
    // Every draft kept half the time: at the prior's costs one draft
    // is worth 1.5 tokens for 1.65 steps, and no block is worth a step.
    let mut policy = DraftPolicy::new();
    policy.kept = [0.5; DraftPolicy::LONGEST];
    assert_eq!(policy.choose(0, 7, PRIOR), 0);
    let cheap = BlockCosts {
        draft: 0.15,
        row: 0.15,
    };
    assert!(policy.choose(0, 7, cheap) >= 1);
}
