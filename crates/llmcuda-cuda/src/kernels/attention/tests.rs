use super::*;

#[test]
fn the_packed_query_layout_is_interleaved_not_halved() {
    // The single most likely way to get this tensor wrong. At head 0 the
    // two layouts agree, which is exactly why a spot check on head 0
    // passes and the model is still broken.
    let head_dim = 256;
    assert_eq!(attn_packed_query_offset(0, head_dim), 0);
    assert_eq!(attn_packed_gate_offset(0, head_dim), head_dim);

    // A halves split would put query head h at h * head_dim. Interleaved
    // puts it at 2 * h * head_dim. They differ for every head but the
    // first.
    for head in 1..16 {
        assert_ne!(
            attn_packed_query_offset(head, head_dim),
            head * head_dim,
            "head {head}: interleaved offset collapsed onto the halves split",
        );
    }

    // And the halves split would read query head 8's slice out of the
    // region that actually holds gates, at the real 16-head geometry.
    let q_dim = 16 * head_dim;
    assert!(attn_packed_query_offset(8, head_dim) >= q_dim);
    // The last head's gate ends exactly at the packed row's width, so the
    // two offset formulas tile the full `2 * q_dim` without a gap.
    assert_eq!(attn_packed_gate_offset(15, head_dim) + head_dim, 2 * q_dim);
}

#[test]
fn a_kv_cache_may_be_longer_than_its_filled_window_but_never_shorter() {
    // The asymmetry is the whole point: a cache is allocated for the
    // longest admissible sequence and filled one token at a time, so
    // "longer than the window" is its steady state from decode step two
    // onward. "Shorter" is the read-past-the-end bug this check exists to
    // catch, and it stays fatal.
    assert!(AttentionKernels::expect_at_least("key", 4096, 4096).is_ok());
    assert!(AttentionKernels::expect_at_least("key", 1 << 20, 4096).is_ok());

    let err = AttentionKernels::expect_at_least("key", 4095, 4096)
        .expect_err("one float short must not be accepted");
    let message = err.to_string();
    assert!(
        message.contains("4096") && message.contains("4095"),
        "{message}"
    );

    // The query and the output are indexed by the launch geometry rather
    // than by absolute position, so they keep the exact check.
    assert!(AttentionKernels::expect_len("query", 4097, 4096).is_err());
}

#[test]
fn the_staged_tiles_fit_the_shared_memory_that_was_opted_in_to() {
    // Only the K/V tile remains shared; Q and softmax state are registers.
    for head_dim in [32, 64, 128, 256] {
        let bytes = mma_shared_bytes(head_dim);
        assert!(
            bytes <= MMA_SHARED_CEILING,
            "head_dim {head_dim}: {bytes} B of staged tiles exceeds the \
                 {MMA_SHARED_CEILING} B carveout",
        );
    }
    assert_eq!(
        mma_shared_bytes(256),
        8_320,
        "the budget at this model's geometry moved; check it still buys \
             what the block shape was widened for",
    );
    // Well under 32 KiB now that Q is in registers, so shared memory is no
    // longer what holds this kernel to one block per SM -- the accumulator
    // is. Stated because the natural next question is occupancy, and the
    // answer has moved from "shared" to "registers".
    assert!(
        mma_shared_bytes(256) <= 32 * 1024,
        "two blocks per SM are no longer admitted by shared memory",
    );
}

#[test]
fn the_tensor_core_block_shape_is_one_choice_and_not_three() {
    // `MMA_HPB`, `MMA_WPH` and `MMA_KT` look like three tunables and are
    // not. The block is eight warps split evenly among the heads it serves,
    // and `Q K^T` gives each warp of a head exactly one octet of the staged
    // keys. Break either relation and the kernel still compiles: it either
    // leaves warps with no octet to score or leaves octets unscored, and
    // the wrong answer is finite and plausible rather than a crash.
    assert_eq!(
        MMA_HEADS_PER_BLOCK * MMA_WARPS_PER_HEAD,
        8,
        "the head groups no longer partition the block's eight warps",
    );
    assert_eq!(
        MMA_KEY_TILE,
        8 * MMA_WARPS_PER_HEAD * MMA_KEY_OCTETS,
        "the staged key tile is no longer MMA_KEY_OCTETS octets per warp",
    );

    // The device sees these through `#define`s, and a Rust constant that
    // drifted from its mirror would be caught by nothing else: every launch
    // parameter derived here would be self-consistent and wrong.
    assert!(
        ATTENTION_SRC.contains(&format!("#define MMA_HPB {MMA_HEADS_PER_BLOCK}"))
            && ATTENTION_SRC.contains("#define MMA_WPH (8 / MMA_HPB)")
            && ATTENTION_SRC.contains(&format!("#define MMA_KOCT {MMA_KEY_OCTETS}"))
            && ATTENTION_SRC.contains("#define MMA_KT (8 * MMA_WPH * MMA_KOCT)")
            && ATTENTION_SRC.contains("#define MMA_MAXT (256 / (8 * MMA_WPH))"),
        "the device block shape no longer mirrors the host constants",
    );

    assert_eq!(MMA_WARPS_PER_HEAD, 1, "softmax rows must stay warp-owned");
    assert_eq!(
        MMA_KEY_OCTETS, 1,
        "the fragment reduction covers eight keys"
    );

    // The value stride is the one constant with a non-obvious formula on
    // both sides, and a mismatch would be a shared-memory overrun on one
    // side or a bank conflict on the other. Check the closed forms agree
    // at every key tile the shape rule can produce.
    for wph in [1usize, 2, 4] {
        let kt = 8 * wph;
        let host = 4 + 8 * (kt / 2 - 4).div_ceil(8);
        // Transcribed from the `#define` character for character, which is
        // the whole point: rewriting it as `div_ceil` here would compare
        // the host formula against itself and prove nothing.
        #[allow(clippy::manual_div_ceil)]
        let device = 4 + 8 * (((kt / 2) - 4 + 7) / 8);
        assert_eq!(host, device, "value stride disagrees at MMA_KT {kt}");
        let mut a = host;
        let mut b = 32usize;
        while b != 0 {
            let t = b;
            b = a % b;
            a = t;
        }
        assert_eq!(a, 4, "a value stride of {host} is not a bank bijection");
        assert!(
            host >= kt / 2,
            "a value stride of {host} cannot hold {kt} keys"
        );
    }
    assert_eq!(MMA_VALUE_STRIDE, 4 + 8 * (MMA_KEY_TILE / 2 - 4).div_ceil(8));
    assert!(
        ATTENTION_SRC.contains("#define MMA_VSTRIDE (4 + 8 * (((MMA_KT / 2) - 4 + 7) / 8))"),
        "the value stride no longer mirrors MMA_VALUE_STRIDE",
    );

    // The softmax butterfly reduces over the lanes holding one row, so a
    // row's tile must not be wider than a warp and must divide it.
    assert!(
        MMA_KEY_TILE <= 32 && 32_usize.is_multiple_of(MMA_KEY_TILE),
        "a key tile of {MMA_KEY_TILE} does not divide a warp",
    );
    // And a warp's share of the query rows must divide into whole passes.
    let rows_per_warp = MMA_QUERY_TILE / MMA_WARPS_PER_HEAD;
    assert!(
        rows_per_warp.is_multiple_of(32 / MMA_KEY_TILE),
        "{rows_per_warp} rows per warp is not a whole number of softmax passes",
    );
}
