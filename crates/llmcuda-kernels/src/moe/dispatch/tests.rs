use super::*;

#[test]
fn matches_the_vllm_docstring_worked_example() {
    // topk_ids = [[2,3,4],[1,2,4],[1,3,4],[1,2,3]], block_size=4, num_experts=4
    let topk = vec![
        vec![2u32, 3, 4],
        vec![1, 2, 4],
        vec![1, 3, 4],
        vec![1, 2, 3],
    ];
    // vLLM's docstring example uses experts 1..4 (num_experts=4 there
    // means valid ids 0..4, but the example only uses 1..=4 — adjust to
    // 5 experts here so id 4 is in range, matching the *placement*
    // logic the docstring demonstrates rather than its literal
    // num_experts value).
    let dispatch = moe_align_block_size(&topk, 4, 5);

    // Expert 1 appears at flat indices {3, 6, 9} (ascending).
    // Expert 2 appears at flat indices {0, 4, 10}.
    // Expert 3 appears at flat indices {1, 7, 11}.
    // Expert 4 appears at flat indices {2, 5, 8}.
    let sentinel = padding_sentinel(4, 3);
    assert_eq!(
        dispatch.sorted_token_ids,
        vec![
            3, 6, 9, sentinel, // expert 1's block (padded)
            0, 4, 10, sentinel, // expert 2's block (padded)
            1, 7, 11, sentinel, // expert 3's block (padded)
            2, 5, 8, sentinel, // expert 4's block (padded)
        ]
    );
    assert_eq!(dispatch.expert_ids, vec![1, 2, 3, 4]);
    assert_eq!(dispatch.num_tokens_post_pad, 16);
}

#[test]
fn every_token_k_pair_appears_exactly_once_among_valid_slots() {
    let moe = llmcuda_model::ModelConfig::qwen3_6_35b_a3b()
        .moe()
        .expect("the routed model");
    let mut rng = crate::rng::Xorshift64Star::new(42);
    let num_tokens = 37;
    let top_k = moe.experts_per_token as usize;
    let num_experts = moe.num_experts as usize;
    let topk: Vec<Vec<u32>> = (0..num_tokens)
        .map(|_| {
            (0..top_k)
                .map(|_| rng.next_u32_below(num_experts as u32))
                .collect()
        })
        .collect();

    let dispatch = moe_align_block_size(&topk, 32, num_experts);
    let sentinel = padding_sentinel(num_tokens, top_k);

    let mut seen = vec![0u32; num_tokens * top_k];
    for &id in &dispatch.sorted_token_ids {
        if id == sentinel {
            continue;
        }
        assert!(
            (id as usize) < num_tokens * top_k,
            "id {id} out of the flat range"
        );
        seen[id as usize] += 1;
    }
    assert!(
        seen.iter().all(|&c| c == 1),
        "every (token, k) flat index must appear exactly once"
    );
}

#[test]
fn every_block_belongs_to_exactly_one_expert_and_matches_its_tokens() {
    let mut rng = crate::rng::Xorshift64Star::new(43);
    let num_tokens = 20;
    let top_k = 4;
    let num_experts = 16;
    let block_size = 8;
    let topk: Vec<Vec<u32>> = (0..num_tokens)
        .map(|_| {
            (0..top_k)
                .map(|_| rng.next_u32_below(num_experts as u32))
                .collect()
        })
        .collect();
    let flat: Vec<u32> = topk.iter().flatten().copied().collect();

    let dispatch = moe_align_block_size(&topk, block_size, num_experts);
    let sentinel = padding_sentinel(num_tokens, top_k);

    for (block_idx, &expert) in dispatch.expert_ids.iter().enumerate() {
        let slot_range = block_idx * block_size..(block_idx + 1) * block_size;
        for slot in slot_range {
            let id = dispatch.sorted_token_ids[slot];
            if id == sentinel {
                continue; // padding: ignored by consumers.
            }
            assert_ne!(
                expert, INACTIVE_EXPERT,
                "a real token landed in an inactive block"
            );
            assert_eq!(
                flat[id as usize], expert as u32,
                "token {id} in block {block_idx} does not belong to block's expert {expert}"
            );
        }
    }
}

#[test]
fn padding_slots_are_the_sentinel_and_appear_only_after_an_experts_real_tokens() {
    let topk = vec![vec![0u32], vec![0], vec![1]];
    let dispatch = moe_align_block_size(&topk, 4, 2);
    let sentinel = padding_sentinel(3, 1);
    // Expert 0: 2 tokens padded to 4 -> [t0, t1, sentinel, sentinel]
    // Expert 1: 1 token padded to 4 -> [t2, sentinel, sentinel, sentinel]
    assert_eq!(dispatch.sorted_token_ids[2], sentinel);
    assert_eq!(dispatch.sorted_token_ids[3], sentinel);
    assert_eq!(dispatch.sorted_token_ids[5], sentinel);
}

#[test]
fn experts_with_zero_tokens_consume_no_blocks() {
    // num_experts=4 but only experts 0 and 2 are ever selected.
    let topk = vec![vec![0u32], vec![2u32]];
    let dispatch = moe_align_block_size(&topk, 4, 4);
    // 2 experts * 1 padded block of 4 = 8 total slots, not 4*4=16.
    assert_eq!(dispatch.num_tokens_post_pad, 8);
    assert_eq!(dispatch.expert_ids, vec![0, 2]);
}

#[test]
fn already_block_aligned_counts_need_no_padding() {
    let topk = vec![vec![0u32], vec![0], vec![0], vec![0]];
    let dispatch = moe_align_block_size(&topk, 4, 1);
    assert_eq!(dispatch.num_tokens_post_pad, 4);
    assert!(
        dispatch
            .sorted_token_ids
            .iter()
            .all(|&id| id != padding_sentinel(4, 1))
    );
}

#[test]
#[should_panic]
fn zero_block_size_panics() {
    moe_align_block_size(&[vec![0u32]], 0, 1);
}

#[test]
#[should_panic]
fn out_of_range_expert_id_panics() {
    moe_align_block_size(&[vec![5u32]], 4, 4);
}
