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
