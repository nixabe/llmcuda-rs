use super::*;

#[test]
fn shared_memory_at_the_real_geometry_fits_a_turing_block() {
    // chunk_len 64 over a SOLVE_VB-wide band, plus one decay row per
    // token lane: 10.25 KiB, well inside the 48 KiB a block gets without
    // the opt-in carve-out.
    let needed = shared_bytes_for_solve(64);
    assert_eq!(
        needed,
        (64 * SOLVE_VB as usize + 64 + SOLVE_TT as usize * 64) * 4,
    );
    // The block is this wide, and the decay rows have to keep up with it.
    assert_eq!(
        SOLVE_VB * SOLVE_TT,
        256,
        "the solve block is SOLVE_VB * SOLVE_TT threads",
    );
    assert!(needed < MAX_SHARED_BYTES, "{needed} bytes");
    // A 64x64 inverse would fit beside it, so shared memory is not the
    // reason the solve substitutes; the module docs give the reasons.
    assert!(needed + 64 * 64 * 4 < MAX_SHARED_BYTES);
}

#[test]
fn the_inter_tile_constant_matches_the_kernel_define() {
    // The launch sizes shared memory from the Rust constant and the kernel
    // indexes it with the `#define`. If they disagree the kernel reads
    // past the staged tile, which is a silent wrong answer rather than a
    // fault, so this is checked rather than trusted.
    let needle = format!("#define INTER_TT {INTER_TT}\n");
    assert!(
        GDN_CHUNKED_SRC.contains(&needle),
        "the kernel's INTER_TT is not {INTER_TT}; the shared staging \
             `gdn_chunked_forward` allocates would be the wrong size",
    );
}

#[test]
fn the_scan_geometry_constants_match_the_kernel_defines() {
    for (name, value) in [("SCAN_WARPS", SCAN_WARPS), ("SCAN_COLS", SCAN_COLS)] {
        let needle = format!("#define {name} {value}\n");
        assert!(
            GDN_CHUNKED_SRC.contains(&needle),
            "the scan launch's {name}={value} disagrees with the kernel source",
        );
    }
}
