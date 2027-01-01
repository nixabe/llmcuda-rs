use super::batch::ArgmaxExtent;
use super::*;

#[test]
fn the_mixer_block_shapes_are_the_ones_the_kernels_define() {
    // The launches size their grids and shared memory from these; the
    // kernels index rows and shared slots from the defines.
    assert!(STEP_SRC.contains(&format!("#define Q4S_DOWN_ROWS_Q8 {DOWN_ROWS_Q8}\n")));
    assert!(STEP_SRC.contains(&format!("#define Q4S_DOWN_ROWS_BF16 {DOWN_ROWS_BF16}\n")));
    assert!(STEP_SRC.contains(&format!("#define Q4S_UP_STREAMS {UP_STREAMS}\n")));
    assert!(STEP_SRC.contains(&format!("#define Q4S_TOKENS {MIX_TOKENS}\n")));
    // `serves` asks `wide` for a multiple of 256: every down warp must
    // own a whole number of 32-element scale blocks.
    assert!(256usize.is_multiple_of(32 * DOWN_WARPS));
}

#[test]
fn a_greedy_launch_is_told_its_own_sizes() {
    let n = ArgmaxExtent::of(3, 248_320).unwrap();
    assert_eq!((n.rows, n.vocab, n.parts), (3, 248_320, 512));
    assert_eq!((n.logits, n.scratch), (3 * 248_320, 3 * 512));
    assert_eq!(ArgmaxExtent::of(1, 1).unwrap().parts, 1);
    assert_eq!(ArgmaxExtent::of(1, 257).unwrap().parts, 2);
    let most = ArgmaxExtent::of(1, i32::MAX as usize).unwrap();
    assert_eq!((most.vocab, most.parts), (i32::MAX, 512));
}

#[test]
fn greedy_sizes_that_wrap_or_do_not_fit_are_refused() {
    for (rows, vocab) in [
        (0, 1000),
        (3, 0),
        // Their product wraps to one and to zero.
        (3, usize::MAX / 3 + 1),
        (1 << 32, 1 << 32),
        // No `int`: `vocab` would be negative, and `vocab` one.
        (1, i32::MAX as usize + 1),
        (1, (1 << 32) + 1),
        // More planes than a grid has.
        (65_536, 1),
        ((1 << 32) + 1, 1),
        (usize::MAX, 1),
    ] {
        assert!(ArgmaxExtent::of(rows, vocab).is_err(), "{rows} x {vocab}");
    }
    assert!(ArgmaxExtent::of(65_535, 1).is_ok());
}
