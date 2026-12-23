//! `moe_align_block_size`: converts scattered per-token top-k expert
//! assignments into contiguous, block-padded per-expert runs so a single
//! grouped GEMM launch can walk blocks and gather rows, instead of issuing
//! one GEMV per (token, selected expert) pair — the 1,080-launch problem
//! described in `MoeConfig::naive_gemvs_per_token` (`llmcuda-model`).
//!
//! Contract ported from vLLM's `moe_align_block_size`
//! (`vllm/model_executor/layers/fused_moe/moe_align_block_size.py`) and its
//! CUDA kernel (`csrc/libtorch_stable/moe/moe_align_sum_kernels.cu`,
//! `_moe_align_block_size`): per-expert token counts are padded up to the
//! next multiple of `block_size`; experts with zero assigned tokens get
//! *zero* blocks (not a padded-empty one — `CEILDIV(0, block_size) == 0` in
//! the CUDA kernel); tokens within an expert's run are placed in ascending
//! order of their flat `(token, k)` index (`token * top_k + k`); padding
//! slots in `sorted_token_ids` are filled with the sentinel `num_tokens *
//! top_k` (one past the last valid flat index — matches the CUDA kernel's
//! `SENTINEL`/`numel` and the Python docstring's worked example); trailing
//! `expert_ids` blocks beyond the last real block are filled with `-1`.

/// Sentinel token id used to mark a padding slot in `sorted_token_ids`.
/// Equal to `num_tokens * top_k` — one past the last valid flat
/// `(token, k)` index — so a consumer can check `id < num_tokens * top_k`
/// to know whether a slot is real.
pub const fn padding_sentinel(num_tokens: usize, top_k: usize) -> u32 {
    (num_tokens * top_k) as u32
}

/// Marks an `expert_ids` block as inactive (no tokens, skip in the grouped
/// GEMM).
pub const INACTIVE_EXPERT: i32 = -1;

/// The dispatch tables one grouped-GEMM launch consumes.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeDispatch {
    /// Flat `(token, k)` indices, grouped by assigned expert and padded to
    /// `block_size` per expert; padding slots hold [`padding_sentinel`].
    /// Length is a multiple of `block_size`.
    pub sorted_token_ids: Vec<u32>,
    /// Expert id owning each `block_size`-sized block of `sorted_token_ids`
    /// (`expert_ids.len() == sorted_token_ids.len() / block_size`); trailing
    /// unused blocks are [`INACTIVE_EXPERT`].
    pub expert_ids: Vec<i32>,
    /// Number of valid (non-padding) slots at the front of
    /// `sorted_token_ids`, rounded up to `block_size` — i.e. the sum of
    /// every active expert's padded run length.
    pub num_tokens_post_pad: usize,
}

/// Builds the block-aligned dispatch tables for one batch's routing
/// decisions.
///
/// `topk_expert_ids` is `[num_tokens][top_k]`, matching
/// [`crate::moe::router::RoutingDecision::expert_ids`] stacked across a
/// batch; `block_size` is the grouped-GEMM tile width; `num_experts` bounds
/// the valid expert-id range (`MoeConfig::num_experts` — 256 for
/// Qwen3.6, see `llmcuda-model`).
///
/// # Panics
/// If `block_size` is zero, or any expert id is `>= num_experts`.
pub fn moe_align_block_size(
    topk_expert_ids: &[Vec<u32>],
    block_size: usize,
    num_experts: usize,
) -> MoeDispatch {
    assert!(
        block_size > 0,
        "moe_align_block_size: block_size must be non-zero"
    );

    let num_tokens = topk_expert_ids.len();
    let top_k = topk_expert_ids.first().map_or(0, Vec::len);
    for row in topk_expert_ids {
        assert_eq!(
            row.len(),
            top_k,
            "moe_align_block_size: ragged top_k across tokens"
        );
    }

    // Flatten to (flat_index, expert_id) in token-major, k-minor order —
    // this order is what "ascending flat index within an expert" sorts by.
    let flat: Vec<u32> = topk_expert_ids.iter().flatten().copied().collect();
    for &e in &flat {
        assert!(
            (e as usize) < num_experts,
            "moe_align_block_size: expert id {e} out of range"
        );
    }

    let mut counts = vec![0u32; num_experts];
    for &e in &flat {
        counts[e as usize] += 1;
    }

    let padded_counts: Vec<u32> = counts
        .iter()
        .map(|&c| c.div_ceil(block_size as u32) * block_size as u32)
        .collect();

    // Exclusive prefix sum over padded per-expert run lengths.
    let mut cumsum = vec![0u32; num_experts + 1];
    for e in 0..num_experts {
        cumsum[e + 1] = cumsum[e] + padded_counts[e];
    }
    let num_tokens_post_pad = cumsum[num_experts] as usize;

    let sentinel = padding_sentinel(num_tokens, top_k);
    let mut sorted_token_ids = vec![sentinel; num_tokens_post_pad];
    let mut running = vec![0u32; num_experts];
    for (flat_idx, &e) in flat.iter().enumerate() {
        let slot = cumsum[e as usize] + running[e as usize];
        sorted_token_ids[slot as usize] = flat_idx as u32;
        running[e as usize] += 1;
    }

    let num_blocks = num_tokens_post_pad / block_size;
    let mut expert_ids = vec![INACTIVE_EXPERT; num_blocks];
    for e in 0..num_experts {
        let first_block = (cumsum[e] as usize) / block_size;
        let last_block = (cumsum[e + 1] as usize) / block_size;
        for block in expert_ids.iter_mut().take(last_block).skip(first_block) {
            *block = e as i32;
        }
    }

    MoeDispatch {
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
    }
}

#[cfg(test)]
mod tests;
