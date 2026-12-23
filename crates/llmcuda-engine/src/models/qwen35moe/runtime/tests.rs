use super::{choose_prefill_width, widest_prefill_pass};

#[test]
fn no_piece_is_wider_than_the_retention_interval_so_no_shape_is_either() {
    let tails = [4, 8, 16, 32, 64, 128, 256];
    for position in (0..9000).step_by(97) {
        for remaining in [1, 3, 255, 2047, 2048, 2049, 4095, 4096, 4097, 9000] {
            let width = choose_prefill_width(position, remaining, 4096, 2048, tails.into_iter(), 3);
            assert!(width <= 2048, "{position}+{remaining} took {width}");
        }
    }
    assert_eq!(widest_prefill_pass(4096, 2048, false), 2048);
    assert_eq!(widest_prefill_pass(1024, 2048, false), 1024);
    assert_eq!(widest_prefill_pass(4096, 2048, true), 4096);
}

#[test]
fn ragged_prefill_uses_prebuilt_tail_shapes_not_token_at_a_time() {
    let tails = [4, 8, 16, 32, 64, 128, 256];
    let mut position = 0usize;
    let target = 3000usize;
    let mut widths = Vec::new();
    while position < target {
        let width = choose_prefill_width(
            position,
            target - position,
            4096,
            2048,
            tails.into_iter(),
            3,
        );
        assert!(position / 2048 == (position + width - 1) / 2048);
        widths.push(width);
        position += width;
    }
    assert_eq!(position, target);
    assert_eq!(widths[0], 2048);
    assert!(
        widths.len() < 10,
        "3K prefill should take a handful of passes"
    );
    assert_eq!(widths.iter().filter(|&&width| width == 1).count(), 0);
}

#[test]
fn narrow_remainder_uses_the_prebuilt_decode_widths() {
    let tails = [4, 8, 16, 32, 64, 128, 256];
    assert_eq!(
        choose_prefill_width(2048, 3, 4096, 2048, tails.into_iter(), 3),
        3
    );
    assert_eq!(
        choose_prefill_width(2051, 2, 4096, 2048, tails.into_iter(), 3),
        2
    );
}
