//! The widths of the passes the server builds, and how a prompt is cut into them.

use llmcuda_cuda::kernels::qwen4::Indexer;
use llmcuda_cuda::kernels::qwen4_attn::{MIN_ROWS, MaskedAttention};
use llmcuda_cuda::kernels::qwen4_step::Qwen4SelectKernels;
use llmcuda_model::{ModelConfig, Qwen4Config};

/// The widest prefill pass the serving runtime builds, unless
/// `--prefill-chunk` asks for a narrower one.
///
/// A pass decodes every expert its rows route to once, whatever their
/// number, so the feed-forward's cost a row falls with the width until every
/// expert's tiles are full: measured on the shipped file, a 1,855-token
/// prompt prefills at 2,101 tok/s as pieces of at most 512 rows and at 2,927
/// as one of 2,048. The pass's scratch is 1.4 MiB a row.
pub const SERVING_PASS_ROWS: usize = 2048;

/// Most sequences one decode pass advances: what the blocks' batched steps
/// carry in one launch (`kernels::attention::STEP_SLOTS`,
/// `kernels::gdn::STEP_MAX_BATCH`).
pub const MAX_BATCHED_DECODES: usize = 8;

/// Most passes the serving runtime runs as one group
/// ([`Qwen4Pass::run_group`](super::pass::Qwen4Pass::run_group)): one, this forward sharing nothing across a
/// group; its wide pass takes a whole grant instead.
pub const SERVING_GROUP_PASSES: usize = 1;

/// Narrowest pass the serving runtime would run in groups. Moot here, with
/// groups of one.
pub(crate) const GROUP_MIN_ROWS: usize = MIN_PARTIAL_ROWS;

/// The widths of the prefill passes the serving runtime builds, widest
/// first, the widest at most `widest`: one wide pass, which runs any piece
/// from [`MIN_PARTIAL_ROWS`] rows up to its width, and under that a pass at
/// every power of two.
pub(crate) fn serving_widths(widest: usize) -> Vec<usize> {
    let mut widths = Vec::new();
    let mut width = widest;
    if width >= MIN_PARTIAL_ROWS {
        widths.push(width);
        width = MIN_PARTIAL_ROWS - 1;
    }
    width = next_piece(width, width);
    while width >= 1 {
        widths.push(width);
        width /= 2;
    }
    widths
}

/// The sparse attention's indexer, its rotation from `theta` and its norms
/// kept from zero by `eps`.
pub(super) fn indexer(config: &ModelConfig, q4: &Qwen4Config, theta: f32, eps: f32) -> Indexer {
    Indexer {
        heads: q4.indexer_heads as usize,
        dim: q4.indexer_head_dim as usize,
        block: q4.sparse_block as usize,
        keep: (q4.sparse_budget / q4.sparse_block) as usize,
        rope_dim: config.attention.rope_dim as usize,
        theta,
        eps,
    }
}

/// Bytes a pass of `rows` positions takes to choose the blocks of a sequence
/// of up to `max_seq`: a score a row and block, the block keys once more in
/// binary16 where they are scored on the tensor cores, and with `masked` a
/// bitmap of them a row. None while a sequence has no more blocks than the
/// indexer keeps.
pub(super) fn choosing_bytes(ix: Indexer, rows: usize, masked: bool, max_seq: usize) -> usize {
    let blocks = max_seq / ix.block;
    if blocks <= ix.keep {
        return 0;
    }
    let half = match Qwen4SelectKernels::settles(ix, rows) {
        true => Qwen4SelectKernels::half_len(ix, blocks),
        false => 0,
    };
    let mask = match masked {
        true => MaskedAttention::mask_len(ix, rows, MaskedAttention::mask_words(ix, max_seq)),
        false => 0,
    };
    size_of::<f32>() * (rows * blocks + half + mask)
}

/// [`choosing_bytes`] of every pass the serving runtime builds: the prefill
/// passes, the widest at most `widest`, and a decode batch for each number of
/// sequences up to `slots`.
pub(crate) fn serving_choosing_bytes(
    config: &ModelConfig,
    q4: &Qwen4Config,
    widest: usize,
    slots: usize,
    max_seq: usize,
) -> usize {
    // Neither number is in a size.
    let ix = indexer(config, q4, 0.0, 0.0);
    let masked = |rows| rows >= MIN_ROWS && MaskedAttention::serves(ix);
    let prefills = serving_widths(widest.min(SERVING_PASS_ROWS)).into_iter();
    prefills
        .chain(2..=slots.min(MAX_BATCHED_DECODES))
        .map(|rows| choosing_bytes(ix, rows, masked(rows), max_seq))
        .sum()
}

/// Fewest positions a wide pass runs as a piece narrower than itself: the
/// width from which a pass takes the tensor cores, so that a piece runs the
/// kernels an exact pass of its length would.
pub const MIN_PARTIAL_ROWS: usize = llmcuda_cuda::kernels::mma::MMA_SPLIT_TOKENS;

/// How many of `left` positions a runtime runs next, holding one wide pass
/// of `widest` rows and a pass at every power of two below
/// [`MIN_PARTIAL_ROWS`]: as much as the wide pass takes, less whatever keeps
/// the rest from being a tail too short for it, and under the minimum the
/// largest power of two that fits.
///
/// A prompt of at least [`MIN_PARTIAL_ROWS`] positions is so cut into wide
/// pieces alone. That matters more than its launch count suggests: a pass
/// decodes every expert a row of it routes to, once, so six narrow passes
/// over a 63-position tail read more expert weights than one pass over a
/// thousand positions does.
pub const fn next_piece(left: usize, widest: usize) -> usize {
    if widest >= MIN_PARTIAL_ROWS && left >= MIN_PARTIAL_ROWS {
        let take = if left < widest { left } else { widest };
        if left > take && left - take < MIN_PARTIAL_ROWS && left >= 2 * MIN_PARTIAL_ROWS {
            return left - MIN_PARTIAL_ROWS;
        }
        return take;
    }
    let cap = if left < widest { left } else { widest };
    if cap == 0 {
        return 0;
    }
    // The largest power of two no greater than `cap`.
    1 << (usize::BITS - 1 - cap.leading_zeros())
}

/// A pass width at which every block takes its tensor-core form. The model
/// uploads the feed-forward weights for a geometry this wide, so that the
/// shared expert's int8 repack is built once, at load, for whichever pass
/// wants it.
pub(super) const WIDE_PASS: usize = 512;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_takes_room_to_choose_blocks_from_where_it_has_to_choose() {
        let ix = Indexer {
            heads: 2,
            dim: 128,
            block: 4,
            keep: 1024,
            rope_dim: 64,
            theta: 0.0,
            eps: 0.0,
        };
        // Every block is read up to there.
        assert_eq!(choosing_bytes(ix, 2048, true, 4096), 0);
        // A score a row and block, whatever else.
        assert_eq!(choosing_bytes(ix, 1, false, 262_144), 4 * 65_536);
        let wide = choosing_bytes(ix, 2048, true, 262_144);
        assert!(wide > 4 * 2048 * 65_536, "{wide}");
        assert!(wide < 5 * 2048 * 65_536, "{wide}");
    }
}
