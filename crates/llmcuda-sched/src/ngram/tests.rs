use super::*;

fn config(capacity: usize) -> NgramConfig {
    NgramConfig::new(2, 4, 3, capacity).unwrap()
}

/// The reference policy: newest earlier occurrence of the longest
/// suffix, by direct backward scan. The hash index must agree whenever
/// it drafts at all.
fn scan_propose(history: &[i32], config: NgramConfig, room: usize) -> Vec<i32> {
    let len = history.len();
    let max_n = config.max_ngram.min(len);
    for n in (config.min_ngram..=max_n).rev() {
        if len <= n {
            continue;
        }
        for candidate in (0..=len - n - 1).rev() {
            let suffix = len - n;
            if (0..n).all(|i| history[candidate + i] == history[suffix + i]) {
                let available = len - (candidate + n);
                let count = room.min(available).min(config.max_draft_tokens);
                return history[candidate + n..candidate + n + count].to_vec();
            }
        }
    }
    Vec::new()
}

#[test]
fn longest_suffix_uses_the_newest_matching_continuation() {
    let mut ngram = NgramSpeculator::new(config(32));
    ngram.observe_all(&[1, 2, 7, 1, 2, 8, 1, 2]);
    let mut draft = Vec::with_capacity(3);
    assert_eq!(ngram.propose_into(&mut draft), 3);
    assert_eq!(draft, [8, 1, 2]);
}

#[test]
fn circular_history_keeps_matching_after_eviction() {
    let mut ngram = NgramSpeculator::new(config(6));
    ngram.observe_all(&[9, 9, 1, 2, 3, 1, 2]);
    let mut draft = Vec::with_capacity(3);
    ngram.propose_into(&mut draft);
    assert_eq!(draft, [3, 1, 2]);
    assert_eq!(ngram.len(), 6);
}

#[test]
fn proposal_never_grows_the_callers_buffer() {
    let mut ngram = NgramSpeculator::new(config(16));
    ngram.observe_all(&[1, 2, 3, 4, 1, 2]);
    let mut draft = Vec::with_capacity(1);
    let capacity = draft.capacity();
    assert_eq!(ngram.propose_into(&mut draft), 1);
    assert_eq!(draft.capacity(), capacity);
    assert_eq!(draft, [3]);
}

#[test]
fn concurrent_sequences_have_independent_draft_histories() {
    let mut a = NgramSpeculator::new(config(16));
    let mut b = NgramSpeculator::new(config(16));
    a.observe_all(&[1, 2, 3, 1, 2]);
    b.observe_all(&[1, 2, 9, 1, 2]);
    let (mut da, mut db) = (Vec::with_capacity(3), Vec::with_capacity(3));
    a.propose_into(&mut da);
    b.propose_into(&mut db);
    assert_eq!(da, [3, 1, 2]);
    assert_eq!(db, [9, 1, 2]);
}

#[test]
fn greedy_verification_returns_mismatch_or_bonus_token() {
    assert_eq!(
        verify_greedy(&[3, 4, 5], &[3, 4, 8, 9]),
        Some(Verification {
            accepted: 2,
            next_token: 8
        })
    );
    assert_eq!(
        verify_greedy(&[3, 4, 5], &[3, 4, 5, 9]),
        Some(Verification {
            accepted: 3,
            next_token: 9
        })
    );
    assert_eq!(verify_greedy(&[3], &[3]), None);
}

#[test]
fn a_stale_entry_whose_window_was_evicted_never_drafts() {
    // Capacity 5 with min_ngram 2: [1,2,3] indexes (1,2)->3; then enough
    // unrelated tokens evict 1 and 2 from the ring while the table entry
    // survives. Re-observing the suffix (1,2) must not draft from the
    // evicted occurrence.
    let ngram_config = NgramConfig::new(2, 2, 3, 5).unwrap();
    let mut ngram = NgramSpeculator::new(ngram_config);
    ngram.observe_all(&[1, 2, 3, 7, 8, 9, 1, 2]);
    // History ring now holds [7, 8, 9, 1, 2] — the (1,2)->3 continuation
    // is gone; only the fresh (1,2) at the tail remains, and it has no
    // continuation yet.
    let mut draft = Vec::with_capacity(3);
    // Whatever happens, it must not fabricate tokens: any draft must be a
    // verified continuation of a real in-ring occurrence.
    let drafted = ngram.propose_into(&mut draft);
    if drafted > 0 {
        // The only legal source would be an in-ring occurrence of (1,2)
        // older than the suffix; there is none besides the suffix itself.
        panic!("drafted {draft:?} from an evicted occurrence");
    }
}

#[test]
fn every_draft_is_a_verified_continuation_of_the_suffix() {
    // Pseudo-random streams over a small alphabet: whenever the index
    // drafts, the draft must equal what the direct backward scan would
    // have produced from *some* real occurrence — specifically, the
    // drafted tokens must follow an in-history match of the suffix.
    let mut rng = 0x243f_6a88_85a3_08d3u64;
    for round in 0..64 {
        let ngram_config = NgramConfig::new(2, 4, 3, 64).unwrap();
        let mut ngram = NgramSpeculator::new(ngram_config);
        let mut stream_tokens = Vec::new();
        for _ in 0..(96 + round) {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let token = ((rng >> 33) % 5) as i32;
            stream_tokens.push(token);
            ngram.observe(token);

            let mut draft = Vec::with_capacity(3);
            if ngram.propose_into(&mut draft) == 0 {
                continue;
            }
            // Reconstruct the retained window and check the draft is a
            // genuine continuation of some occurrence of the suffix.
            let window: Vec<i32> = stream_tokens[stream_tokens.len().saturating_sub(64)..].to_vec();
            let mut legal = false;
            'outer: for n in ngram_config.min_ngram..=ngram_config.max_ngram.min(window.len()) {
                let suffix = &window[window.len() - n..];
                for end in n..window.len() {
                    if &window[end - n..end] == suffix && window[end..].starts_with(&draft) {
                        legal = true;
                        break 'outer;
                    }
                }
            }
            assert!(legal, "draft {draft:?} has no supporting occurrence");
        }
    }
}

#[test]
fn the_index_agrees_with_the_scan_on_collision_free_histories() {
    // On short histories over a tiny alphabet the direct-mapped tables
    // are far from full, so the index should reproduce the scan's answer
    // token for token (the scan is the documented policy: newest earlier
    // occurrence of the longest suffix).
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut agreements = 0usize;
    let mut proposals = 0usize;
    for _ in 0..32 {
        let ngram_config = config(64);
        let mut ngram = NgramSpeculator::new(ngram_config);
        let mut tokens = Vec::new();
        for _ in 0..80 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let token = ((rng >> 33) % 4) as i32;
            tokens.push(token);
            ngram.observe(token);
        }
        let mut draft = Vec::with_capacity(3);
        ngram.propose_into(&mut draft);
        let expected = scan_propose(&tokens[tokens.len().saturating_sub(64)..], ngram_config, 3);
        if !expected.is_empty() {
            proposals += 1;
            if draft == expected {
                agreements += 1;
            }
        }
    }
    // The index may miss a draft the scan finds (collision), but on this
    // scale it should agree almost always; a systematic disagreement is
    // a logic bug, not a collision.
    assert!(
        agreements * 10 >= proposals * 9,
        "index agreed on only {agreements}/{proposals} scan proposals"
    );
}
