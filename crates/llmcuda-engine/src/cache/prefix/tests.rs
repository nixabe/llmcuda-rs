use super::*;

#[test]
fn a_chain_hashes_complete_blocks_and_holds_the_rest() {
    let tokens: Vec<i32> = (0..10).collect();
    let chain = SequenceChain::new(4, &tokens, &[]);
    assert_eq!(chain.position(), 10);
    assert_eq!(
        chain.hashes().len(),
        2,
        "8 of 10 tokens complete two blocks"
    );

    let first = hash_block(ROOT_HASH, &[0, 1, 2, 3]);
    assert_eq!(chain.hashes()[0], first);
    assert_eq!(chain.hashes()[1], hash_block(first, &[4, 5, 6, 7]));
}

#[test]
fn generating_a_block_extends_the_chain_exactly_as_a_prompt_would() {
    // The property the whole fix rests on: a sequence's name does not
    // depend on which of its tokens were prompt and which were generated.
    // A second turn that sends the first turn's reply back as prompt must
    // produce the hashes the first turn published while generating it.
    let prompt: Vec<i32> = (0..6).collect();
    let generated: Vec<i32> = (6..12).collect();

    let mut live = SequenceChain::new(4, &prompt, &[]);
    live.extend(generated.iter().copied());

    let whole: Vec<i32> = prompt.iter().chain(&generated).copied().collect();
    let replayed = SequenceChain::new(4, &whole, &[]);

    assert_eq!(live.hashes(), replayed.hashes());
    assert_eq!(live.position(), replayed.position());
}

#[test]
fn a_chain_names_only_positions_it_has_reached_and_lands_on() {
    let chain = SequenceChain::new(4, &(0..10).collect::<Vec<i32>>(), &[]);
    assert_eq!(chain.hashes_for(8).map(<[u64]>::len), Some(2));
    assert_eq!(chain.hashes_for(4).map(<[u64]>::len), Some(1));
    // Past the complete blocks, even though the chain has seen 10 tokens.
    assert_eq!(chain.hashes_for(12), None);
    // Inside a block rather than on its edge.
    assert_eq!(chain.hashes_for(6), None);
    // The empty prefix names nothing.
    assert_eq!(chain.hashes_for(0), None);
}

#[test]
fn a_chain_answers_only_for_generated_positions_it_still_holds() {
    let mut chain = SequenceChain::new(4, &(0..6).collect::<Vec<i32>>(), &[]);
    chain.extend(6..10);
    // Two blocks hashed, so positions 8 and 9 are still pending.
    assert_eq!(chain.generated_token_at(8), Some(8));
    assert_eq!(chain.generated_token_at(9), Some(9));
    // Position 10 has not been reached; 4 is inside a hashed block.
    assert_eq!(chain.generated_token_at(10), None);
    assert_eq!(chain.generated_token_at(4), None);
}

#[test]
fn a_chain_will_not_answer_for_a_position_inside_the_prompt() {
    // A snapshot taken mid-prompt records what the model *would* have
    // said next, which is not the prompt's next token. Answering here
    // would report drift on every prefill snapshot and decline to share
    // a perfectly good one.
    let chain = SequenceChain::new(4, &(0..10).collect::<Vec<i32>>(), &[]);
    assert_eq!(chain.generated_token_at(8), None);
    assert_eq!(chain.generated_token_at(9), None);
}

#[test]
fn a_short_prompt_names_nothing() {
    let chain = SequenceChain::new(256, &[1, 2, 3], &[]);
    assert!(chain.hashes().is_empty());
    assert_eq!(chain.hashes_for(256), None);
}

#[test]
fn identical_image_pads_with_different_content_hash_differently() {
    use crate::image::ImagePlacement;
    // Two prompts, byte-identical token streams (the pad id repeated),
    // different image content. Their chains must diverge in the first
    // block the image touches — this is the silent-wrong-answer case.
    let pad = 248_056i32;
    let prompt: Vec<i32> = vec![100, 101, pad, pad, pad, pad, pad, pad, 102, 103];
    let img = |hash| ImagePlacement {
        start: 2,
        grid_h: 2,
        grid_w: 3,
        content_hash: hash,
    };
    let a = SequenceChain::new(4, &prompt, &[img(1)]);
    let b = SequenceChain::new(4, &prompt, &[img(2)]);
    assert_eq!(a.hashes().len(), 2);
    assert_ne!(a.hashes()[0], b.hashes()[0], "first overlapping block");
    assert_ne!(a.hashes()[1], b.hashes()[1]);

    // Same content: identical names, so cross-request sharing works.
    let c = SequenceChain::new(4, &prompt, &[img(1)]);
    assert_eq!(a.hashes(), c.hashes());
}

#[test]
fn image_lanes_do_not_disturb_text_only_blocks() {
    use crate::image::ImagePlacement;
    // A block entirely before the image span hashes exactly as a
    // text-only chain would — prefix sharing up to the image survives.
    let pad = 248_056i32;
    let prompt: Vec<i32> = vec![1, 2, 3, 4, pad, pad, pad, pad];
    let img = ImagePlacement {
        start: 4,
        grid_h: 2,
        grid_w: 2,
        content_hash: 7,
    };
    let with_image = SequenceChain::new(4, &prompt, &[img]);
    let text_only = SequenceChain::new(4, &[1, 2, 3, 4], &[]);
    assert_eq!(with_image.hashes()[0], text_only.hashes()[0]);
}

fn shared_with_three() -> SharedSnapshots<u32> {
    let mut shared = SharedSnapshots::<u32>::default();
    shared.publish(1, WorkerId(0), 10);
    shared.publish(2, WorkerId(0), 20);
    shared.publish(3, WorkerId(0), 30);
    shared
}

/// A stand-in arena that recovers exactly one slot per drop: the nth call
/// reports n free.
fn one_slot_per_drop() -> impl FnMut() -> usize {
    let mut recovered = 0;
    move || {
        let free = recovered;
        recovered += 1;
        free
    }
}

#[test]
fn reclaim_drops_the_least_recently_used_first() {
    // Recency has to count reuse rather than insertion, or the shared
    // system prompt — old by construction, and the whole point of the
    // engine — is the first thing evicted.
    let mut shared = shared_with_three();
    shared.take_for_reuse(1).expect("entry 1 is held");

    assert!(shared.reclaim_for(WorkerId(0), 1, one_slot_per_drop(), |_| ()));

    assert_eq!(shared.len(), 2, "one drop was enough to reach the reserve");
    assert!(
        shared.contains(1),
        "the reused entry must outlive the idle ones"
    );
    assert!(
        !shared.contains(2),
        "the least recently used entry goes first"
    );
    assert!(shared.contains(3));
}

#[test]
fn reclaim_gives_up_rather_than_looping_when_it_holds_nothing_of_this_workers() {
    // Slots are per worker: dropping worker 1's entries would not free a
    // single one of worker 0's, so there is nothing to be done and the
    // caller must be told so rather than spun.
    let mut shared = SharedSnapshots::<u32>::default();
    shared.publish(1, WorkerId(1), 10);

    assert!(!shared.reclaim_for(WorkerId(0), 1, || 0, |_| ()));
    assert!(shared.contains(1));
}

#[test]
fn reclaim_does_nothing_when_there_is_already_room() {
    let mut shared = shared_with_three();
    assert!(shared.reclaim_for(WorkerId(0), 2, || 5, |_| ()));
    assert_eq!(shared.len(), 3);
}
