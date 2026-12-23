use super::*;

#[test]
fn the_gate_length_a_shape_demands_is_the_one_the_model_actually_has() {
    // Qwen3.6's two gates, spelled as literals because this crate does not
    // depend on `llmcuda-model`: attention q_heads 16 * head_dim 256 = 4096
    // values per token, and the MoE shared expert exactly one.
    const TOKENS: usize = 64;
    assert_eq!(
        GateShape::Elementwise.gate_len(TOKENS, 4096),
        TOKENS * 4096,
        "the attention output gate is elementwise over the q projection",
    );
    assert_eq!(
        GateShape::PerRow.gate_len(TOKENS, 2048),
        TOKENS,
        "the shared expert's gate is one scalar per token",
    );
    // A degenerate row count must not smuggle in a non-empty gate.
    assert_eq!(GateShape::Elementwise.gate_len(0, 4096), 0);
    assert_eq!(GateShape::PerRow.gate_len(0, 2048), 0);
}

#[test]
fn the_elementwise_grid_is_capped_and_does_not_track_n() {
    // Grid-stride over a fixed grid: AGENTS.md rule 5 wants the launch
    // shape independent of a host-side length so it survives graph
    // capture and replay at a different n.
    for n in [1usize, 255, 256, 1 << 20, 1 << 28] {
        let cfg = elementwise_cfg(n);
        assert_eq!(cfg.block_dim, (256, 1, 1), "at n={n}");
        assert!((1..=1024).contains(&cfg.grid_dim.0), "at n={n}");
        assert_eq!(cfg.shared_mem_bytes, 0);
    }
    // Small launches still cover every element without the stride loop,
    // and large ones saturate the cap.
    assert_eq!(elementwise_cfg(1).grid_dim.0, 1);
    assert_eq!(elementwise_cfg(1 << 28).grid_dim.0, 1024);
}

#[test]
fn the_block_width_is_always_a_whole_number_of_warps() {
    // block_reduce_sum shuffles with a full mask, so a partial warp would
    // hang or read garbage. Every width the model uses, plus the awkward
    // ones.
    for width in [1usize, 31, 32, 33, 128, 256, 2048, 4096, 8192] {
        let block = block_for_width(width);
        assert_eq!(block % 32, 0, "width {width} gave block {block}");
        assert!((32..=MAX_BLOCK).contains(&block), "width {width}");
    }
    // The three widths RMSNorm actually runs at in one forward pass.
    assert_eq!(block_for_width(2048), 1024);
    assert_eq!(block_for_width(256), 256);
    assert_eq!(block_for_width(128), 128);
}

#[test]
fn a_length_that_matches_the_geometry_is_accepted_and_one_that_does_not_is_not() {
    assert!(check_len("x", 4, 4).is_ok());
    assert!(check_len("x", 4, 5).is_err());
}
