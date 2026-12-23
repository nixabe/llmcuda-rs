use super::*;

#[test]
fn text_only_positions_are_the_identity() {
    let (pos, next) = assign_positions(5, &[]);
    assert_eq!(next, 5);
    for (p, expect) in pos.iter().zip(0..) {
        assert_eq!(*p, MropePos::text(expect));
        assert!(p.is_scalar());
    }
}

#[test]
fn image_grid_gets_row_and_column_offsets() {
    // 2 text tokens, then a 2x3 merged grid, then 1 text token.
    let span = ImageSpan {
        start: 2,
        grid_h: 2,
        grid_w: 3,
    };
    let (pos, next) = assign_positions(9, &[span]);

    assert_eq!(pos[0], MropePos::text(0));
    assert_eq!(pos[1], MropePos::text(1));
    // Image enters at base 2. t stays 2 for the whole grid.
    assert_eq!(pos[2], MropePos { t: 2, h: 2, w: 2 });
    assert_eq!(pos[3], MropePos { t: 2, h: 2, w: 3 });
    assert_eq!(pos[4], MropePos { t: 2, h: 2, w: 4 });
    assert_eq!(pos[5], MropePos { t: 2, h: 3, w: 2 });
    assert_eq!(pos[6], MropePos { t: 2, h: 3, w: 3 });
    assert_eq!(pos[7], MropePos { t: 2, h: 3, w: 4 });
    // Base advances by max(gh, gw) = 3, to 5.
    assert_eq!(pos[8], MropePos::text(5));
    assert_eq!(next, 6);
}

#[test]
fn an_image_occupies_max_edge_positions_not_area() {
    // A 4x4 merged grid (16 tokens) advances sequence time by only 4.
    let span = ImageSpan {
        start: 0,
        grid_h: 4,
        grid_w: 4,
    };
    let (pos, next) = assign_positions(16, &[span]);
    assert_eq!(pos.len(), 16);
    assert_eq!(next, 4);
}

#[test]
fn adjacent_images_chain_their_bases() {
    let spans = [
        ImageSpan {
            start: 0,
            grid_h: 2,
            grid_w: 2,
        },
        ImageSpan {
            start: 4,
            grid_h: 2,
            grid_w: 2,
        },
    ];
    let (pos, next) = assign_positions(8, &spans);
    // First image at base 0, advances to 2; second at base 2.
    assert_eq!(pos[4], MropePos { t: 2, h: 2, w: 2 });
    assert_eq!(next, 4);
}

#[test]
fn decode_continuation_matches_vllms_delta_rule() {
    // vLLM stores mrope_position_delta = max + 1 - seq_len and decodes at
    // seq_len + delta. Our returned `next` must equal that.
    let span = ImageSpan {
        start: 1,
        grid_h: 6,
        grid_w: 4,
    };
    let seq_len = 1 + 24 + 3;
    let (pos, next) = assign_positions(seq_len, &[span]);
    let max_seen = pos.iter().map(|p| p.t.max(p.h).max(p.w)).max().unwrap();
    assert_eq!(next, max_seen + 1);
}

#[test]
fn scalar_positions_collapse_to_plain_rope_bit_exactly() {
    // The reduction the engine's text path relies on: with t == h == w,
    // interleaved section selection changes nothing, so apply_imrope must
    // equal apply_rope bit for bit — including the untouched 64..256 tail.
    use crate::rng::Xorshift64Star;
    let mut rng = Xorshift64Star::new(7);
    let head = rng.vec_f32(256, -1.0, 1.0);
    for position in [0u32, 1, 511, 131_071] {
        let plain = crate::rope::apply_rope(&head, position, 64, 10_000_000.0);
        let multi = apply_imrope(
            &head,
            MropePos::text(position),
            64,
            QWEN3_6_SECTIONS,
            10_000_000.0,
        );
        assert_eq!(plain, multi, "divergence at position {position}");
    }
}

#[test]
fn diverging_components_select_by_channel() {
    // Pair 0 is a t channel, pair 1 an h channel, pair 2 a w channel.
    // Zero out two components at a time and check the right pairs move.
    let head: Vec<f32> = (0..256).map(|i| (i as f32 * 0.13).sin()).collect();
    let base = apply_imrope(
        &head,
        MropePos { t: 0, h: 0, w: 0 },
        64,
        QWEN3_6_SECTIONS,
        10_000_000.0,
    );
    let h_only = apply_imrope(
        &head,
        MropePos { t: 0, h: 9, w: 0 },
        64,
        QWEN3_6_SECTIONS,
        10_000_000.0,
    );
    // h channels are pairs 1,4,7,...,31; all other pairs unchanged.
    for j in 0..32usize {
        let moved = base[j] != h_only[j] || base[j + 32] != h_only[j + 32];
        let is_h = j % 3 == 1;
        assert_eq!(moved, is_h, "pair {j}: moved={moved} but channel-h={is_h}");
    }
}

#[test]
#[should_panic(expected = "sorted")]
fn overlapping_spans_panic() {
    let spans = [
        ImageSpan {
            start: 0,
            grid_h: 2,
            grid_w: 2,
        },
        ImageSpan {
            start: 3,
            grid_h: 2,
            grid_w: 2,
        },
    ];
    let _ = assign_positions(16, &spans);
}
