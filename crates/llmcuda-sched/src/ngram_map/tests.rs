use super::*;

fn simple(size_n: usize, size_m: usize) -> NgramSimpleSpeculator {
    NgramSimpleSpeculator::new(NgramSimpleConfig::new(size_n, size_m, 512).unwrap())
}

fn map(size_n: usize, size_m: usize, key_only: bool, min_hits: u16) -> NgramMapSpeculator {
    NgramMapSpeculator::new(NgramMapConfig::new(size_n, size_m, key_only, min_hits, 512).unwrap())
}

fn propose(spec: &mut NgramMapSpeculator, cap: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(cap);
    spec.propose_into(&mut out);
    out
}

#[test]
fn simple_drafts_the_continuation_of_the_newest_match() {
    let mut spec = simple(2, 3);
    // History long enough (`cur_len > n + m + 1`), with (7, 8) seen
    // earlier followed by 9, 10, 11.
    spec.observe_all(&[1, 2, 3, 7, 8, 9, 10, 11, 5, 7]);
    spec.observe(8);
    let mut out = Vec::with_capacity(3);
    assert_eq!(spec.propose_into(&mut out), 3);
    assert_eq!(out, [9, 10, 11]);
}

#[test]
fn simple_rejects_a_draft_shorter_than_the_lookup() {
    // The (7, 8, 9) match is found but only two continuation tokens
    // exist before the current suffix; upstream requires at least
    // `size_n` = 3 draft tokens.
    let mut spec = simple(3, 4);
    spec.observe_all(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 7, 8]);
    spec.observe(9);
    let mut out = Vec::with_capacity(4);
    assert_eq!(spec.propose_into(&mut out), 0);
}

#[test]
fn simple_needs_more_history_than_n_plus_m_plus_one() {
    let mut spec = simple(2, 3);
    spec.observe_all(&[7, 8, 9, 7]); // cur_len = 3 <= 2 + 3 + 1
    spec.observe(8);
    let mut out = Vec::with_capacity(3);
    assert_eq!(spec.propose_into(&mut out), 0);
}

#[test]
fn simple_never_grows_the_callers_buffer() {
    let mut spec = simple(2, 4);
    spec.observe_all(&[1, 2, 3, 7, 8, 9, 10, 11, 12, 5, 7]);
    spec.observe(8);
    let mut out = Vec::with_capacity(2);
    let capacity = out.capacity();
    assert_eq!(spec.propose_into(&mut out), 2);
    assert_eq!(out.capacity(), capacity);
    assert_eq!(out, [9, 10]);
}

#[test]
fn map_k_drafts_from_the_first_hit() {
    let mut spec = map(2, 2, true, 1);
    // Key (7, 8) at index 1 (index 0 must stay unused: it means "no
    // match" upstream), followed by (9, 10).
    spec.observe_all(&[0, 7, 8, 9, 10, 1, 2, 3, 4, 7]);
    spec.observe(8);
    assert_eq!(propose(&mut spec, 2), [9, 10]);
}

#[test]
fn map_k_shrinks_the_next_draft_to_what_was_accepted() {
    let mut spec = map(2, 2, true, 1);
    spec.observe_all(&[0, 7, 8, 9, 10, 1, 2, 3, 4, 7]);
    spec.observe(8);
    assert_eq!(propose(&mut spec, 2), [9, 10]);
    spec.accept(1);
    // Same key again later: the draft is capped at the accepted length.
    spec.observe_all(&[9, 5, 6, 7]);
    spec.observe(8);
    assert_eq!(propose(&mut spec, 2), [9]);
}

#[test]
fn map_k4v_needs_min_hits_before_drafting() {
    let mut spec = map(2, 2, false, 2);
    spec.observe_all(&[0, 7, 8, 9, 10, 1, 2, 3, 4, 7]);
    spec.observe(8);
    // First hit: key_num = 1 < min_hits = 2, no draft.
    assert_eq!(propose(&mut spec, 2), Vec::<i32>::new());
    spec.observe_all(&[9, 5, 6, 7]);
    spec.observe(8);
    // Second hit drafts the (9, 10) continuation.
    assert_eq!(propose(&mut spec, 2), [9, 10]);
}

#[test]
fn map_k4v_withholds_a_draft_when_no_value_dominates() {
    let mut spec = map(2, 2, false, 1);
    // (7, 8) continues as (1, 2) once and (3, 4) once: neither value
    // reaches twice the other's count, so no draft.
    spec.observe_all(&[0, 7, 8, 1, 2, 5, 7, 8, 3, 4, 5, 6, 7]);
    spec.observe(8);
    assert_eq!(propose(&mut spec, 2), Vec::<i32>::new());
}

#[test]
fn map_k4v_drafts_when_the_newest_continuation_dominates() {
    let mut spec = map(2, 2, false, 1);
    // (7, 8) continues as (1, 2) twice and (3, 4) once: the dominance
    // check passes (2 >= 2 * 1) and the draft is the continuation of
    // the newest match — upstream copies from `match_pos`, not from the
    // dominant value's own position.
    spec.observe_all(&[0, 7, 8, 1, 2, 7, 8, 3, 4, 7, 8, 1, 2, 5, 6, 7]);
    spec.observe(8);
    assert_eq!(propose(&mut spec, 2), [1, 2]);
}

#[test]
fn map_every_draft_continues_a_real_key_occurrence() {
    // The invariant target-model verification relies on for cheapness:
    // whatever the hash map or the scans matched, the drafted tokens
    // literally follow an in-history occurrence of the key n-gram.
    for key_only in [true, false] {
        let mut spec = map(2, 3, key_only, 1);
        let mut rng = 0x243f_6a88_85a3_08d3u64;
        let mut stream = Vec::new();
        for round in 0..192 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let token = ((rng >> 33) % 5) as i32;
            stream.push(token);
            if round < 24 {
                spec.observe_all(&[token]);
                continue;
            }
            spec.observe(token);
            let draft = propose(&mut spec, 3);
            if draft.is_empty() {
                continue;
            }
            let n = 2;
            let key = &stream[stream.len() - n..];
            let legal = (1..stream.len() - n)
                .any(|j| stream[j..j + n] == *key && stream[j + n..].starts_with(&draft));
            assert!(legal, "draft {draft:?} continues no occurrence of {key:?}");
            spec.accept(draft.len().saturating_sub(1));
        }
    }
}

#[test]
fn map_draft_indices_stay_in_bounds_on_random_streams() {
    // The port carries a lot of index arithmetic; drive it with random
    // small-alphabet streams (maximum repetition) so any out-of-bounds
    // slice panics here rather than in serving.
    for key_only in [true, false] {
        let mut spec = map(3, 4, key_only, 1);
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..256 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let token = ((rng >> 33) % 3) as i32;
            if round < 32 {
                spec.observe_all(&[token]);
            } else {
                spec.observe(token);
                let drafted = propose(&mut spec, 4);
                spec.accept(drafted.len().saturating_sub(1));
            }
        }
    }
}

#[test]
fn config_validation_rejects_degenerate_shapes() {
    assert!(NgramSimpleConfig::new(0, 4, 64).is_err());
    assert!(NgramSimpleConfig::new(2, 0, 64).is_err());
    assert!(NgramSimpleConfig::new(2, 4, 7).is_err());
    assert!(NgramMapConfig::new(0, 4, true, 1, 64).is_err());
    assert!(NgramMapConfig::new(2, 0, true, 1, 64).is_err());
    assert!(NgramMapConfig::new(2, 4, true, 0, 64).is_err());
    assert!(NgramMapConfig::new(12, 48, false, 1, 64).is_err());
}
