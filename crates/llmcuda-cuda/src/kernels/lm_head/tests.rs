use super::*;

fn qwen() -> LmHeadGeometry {
    LmHeadGeometry::qwen3_6(64)
}

#[test]
fn every_global_weight_read_is_a_sector_aligned_vector_load() {
    // The arithmetic that makes the kernel's `uint4` weight loads
    // sector-aligned: a stage is a whole number of 32-byte sectors, and
    // so is a row.
    let g = qwen();
    let stage_bytes = STAGE_BLOCKS * BLOCK_Q8_0_BYTES;
    assert_eq!(stage_bytes, 544);
    assert!(stage_bytes.is_multiple_of(32), "a stage straddles sectors");
    assert!(
        stage_bytes.is_multiple_of(16),
        "a stage is not a whole uint4 count"
    );
    assert!(
        g.row_bytes().is_multiple_of(stage_bytes),
        "the last stage of a row would be ragged and read past it",
    );
    assert!(g.row_bytes().is_multiple_of(32), "rows straddle sectors");
    assert_eq!(g.row_bytes() / stage_bytes, 4, "four stages per row");
}

#[test]
fn the_batch_tiling_reads_the_weights_once_per_tile_not_once_per_token() {
    // The only lever that changes bytes/token for this kernel, stated as
    // arithmetic: 37 prefill tokens must cost 5 passes over 540 MB, not
    // 37.
    let g = qwen();
    assert_eq!(g.weight_passes(1), 1);
    assert_eq!(g.weight_passes(8), 1);
    assert_eq!(g.weight_passes(9), 2);
    assert_eq!(g.weight_passes(37), 5);
    assert_eq!(g.weight_passes(64), 8);

    // `weight_passes` is the ceiling only because every tile from 1 to 8
    // exists. Had `batch_tile` rounded down to a power of two, 3 tokens
    // would cost two passes and 7 would cost three; this checks the two
    // agree, which is what makes the ceiling claim true rather than
    // aspirational.
    for tokens in 1..=g.max_tokens {
        let mut remaining = tokens;
        let mut passes = 0;
        while remaining > 0 {
            let tile = batch_tile(remaining);
            assert!((1..=MAX_BATCH_TILE).contains(&tile));
            remaining -= tile;
            passes += 1;
        }
        assert_eq!(passes, g.weight_passes(tokens), "at {tokens} tokens");
        assert!(passes <= tokens);
    }

    assert_eq!(g.weight_bytes_read(8), g.weight_bytes());
    assert_eq!(g.weight_bytes_read(9), 2 * g.weight_bytes());
}

#[test]
fn the_real_geometry_costs_the_540_mb_per_token_the_model_docs_claim() {
    // docs/MODEL.md's bandwidth table says 540 MB for the LM head. If
    // this ever stops matching, one of the two is wrong and this says
    // which.
    let g = qwen();
    assert_eq!(g.hidden, 2048);
    assert_eq!(g.vocab, 248_320);
    assert_eq!(g.row_bytes(), 2176);
    assert_eq!(g.elements(), 508_559_360);
    assert_eq!(g.weight_bytes(), 540_344_320);
    // The header of the real file reports exactly this many bytes for
    // `output.weight`, and `output_norm.weight` starts at that offset.
    assert_eq!(g.weight_bytes() / BLOCK_Q8_0_BYTES, 15_892_480);
    // 540.3 MB at the card's 672 GB/s spec bandwidth.
    let floor_us = g.weight_bytes() as f64 / 672.0e9 * 1.0e6;
    assert!(
        (800.0..810.0).contains(&floor_us),
        "the roofline floor moved to {floor_us:.0} us",
    );
}

#[test]
fn the_grid_oversubscribes_the_card_enough_that_split_k_would_buy_nothing() {
    // The module docs reject docs/KERNELS.md's "split-K" plan on this
    // number. Asserting it means the rejection stops being true out loud
    // if the vocabulary ever shrinks to where split-K would help.
    let g = qwen();
    assert_eq!(SM_COUNT * WARPS_PER_SM, 2304);
    assert_eq!(g.occupancy_surplus(), 107);
    assert!(
        g.occupancy_surplus() >= 8,
        "one warp per row no longer fills the card by a wide margin; \
             split-K may now be worth what it costs",
    );
    // Wave quantization is not the concern either: 31,040 blocks over 72
    // SMs is 431 whole waves.
    let blocks = g.vocab.div_ceil(WARPS_PER_BLOCK as usize);
    assert_eq!(blocks, 31_040);
    assert!(blocks / SM_COUNT > 100);
}

#[test]
fn the_staged_q6_k_body_stages_what_the_host_reserves() {
    // `LM_HEAD_Q6_K_STAGE_U2` uint2 a row a stage is four superblocks,
    // exactly, and a stage that is a whole number of uint2 at a row
    // stride that is a whole number of stages is what keeps every global
    // weight load of the body 8-byte aligned.
    assert!(LM_HEAD_SRC.contains("#define LM_HEAD_Q6_K_STAGE_U2 105\n"));
    assert_eq!(Q6_K_STAGE_BYTES, 105 * 8);
    assert_eq!(Q6_K_STAGE_ELEMENTS, 1024);
    let g = qwen();
    assert!(g.hidden.is_multiple_of(Q6_K_STAGE_ELEMENTS));
    // The four-row tile's block stages 32 rows: it must fit the 48 KiB a
    // Turing block gets without opting in.
    let largest = WARPS_PER_BLOCK as usize * 4 * Q6_K_STAGE_BYTES;
    assert_eq!(largest, 26_880);
    assert!(largest <= 48 * 1024);
}

#[test]
fn arithmetic_intensity_puts_this_kernel_far_below_the_ridge_point() {
    // 2 FLOP per element over 34/32 bytes per element, against the
    // card's 16.3 TFLOP/s fp32 and 672 GB/s. If this were near the ridge
    // point the batch tiling would be the wrong optimization.
    let g = qwen();
    let intensity = 2.0 * g.elements() as f64 / g.weight_bytes() as f64;
    let ridge = 16.3e12 / 672.0e9;
    assert!((1.87..1.89).contains(&intensity), "{intensity}");
    assert!(
        intensity * 10.0 < ridge,
        "{intensity:.2} FLOP/byte is no longer an order of magnitude below \
             the {ridge:.1} FLOP/byte ridge point",
    );
}
