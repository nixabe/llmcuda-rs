use super::*;

fn qwen() -> MoeGeometry {
    MoeGeometry::qwen3_6(16, 64)
}

#[test]
fn the_grid_guard_bounds_the_block_count_and_not_the_slot_count() {
    // These differ by `block_size`, and guarding the wrong one cost this
    // model a factor of `block_size` in supported context. At 32,768
    // tokens and 16 slots to a block the dispatch needs 16,624 blocks of
    // an available 65,535 — comfortable — while the slot count is 265,984,
    // which the old guard compared against 65,535 and rejected.
    let g = MoeGeometry::qwen3_6(16, 32_768);
    assert_eq!(g.sorted_capacity(), 265_984);
    assert_eq!(g.expert_block_capacity(), 16_624);
    assert!(
        g.expert_block_capacity() <= 65_535,
        "32K tokens must be inside the grid.y limit, not outside it",
    );
    assert!(
        g.sorted_capacity() > 65_535,
        "this test is only meaningful while the two quantities disagree",
    );
}

#[test]
fn every_grid_dimension_is_a_function_of_the_geometry_alone() {
    // The other half of AGENTS.md rule 5: the *buffers* not being sized by
    // a per-step value is checked above, and this is the launch shapes.
    // Two geometries differing only in `max_tokens` must still each
    // produce one fixed grid, and the tiled GEMM's grid must not depend on
    // `num_tokens_post_pad` — that value exists only in device memory, so
    // anything reading it would have to synchronize and could not be
    // captured.
    for max_tokens in [1usize, 19, 128, 512] {
        let g = MoeGeometry::qwen3_6(16, max_tokens);
        // Routed GEMM: (row band, dispatch-block capacity).
        let routed_y = g.expert_block_capacity() as u32;
        assert_eq!(routed_y, (g.sorted_capacity() / g.block_size) as u32);
        // Shared expert: (row band, token-tile count).
        let shared_y = (g.max_tokens as u32).div_ceil(TILE_M as u32);
        assert_eq!(shared_y as usize, g.max_tokens.div_ceil(TILE_M));
        // Both grid.y values must fit the driver's 65535 limit for every
        // geometry `MoeKernels::new` accepts.
        assert!(routed_y <= 65_535 && shared_y <= 65_535);
        // grid.x is a band of output rows, and both contraction lengths
        // are whole tiles.
        assert_eq!((g.intermediate as u32).div_ceil(TILE_ROWS), 64);
        assert_eq!((g.hidden as u32).div_ceil(TILE_ROWS), 256);
        assert!(g.hidden.is_multiple_of(TILE_K) && g.intermediate.is_multiple_of(TILE_K));
    }
}

#[test]
fn sorted_capacity_bounds_the_worst_case_at_the_real_geometry() {
    let g = qwen();
    // 64 tokens x top-8 = 512 flat pairs. Every one of the 256 experts
    // can be active, and each active run pays up to block_size - 1 of
    // padding: 512 + 256*15 = 4352, already a multiple of 16.
    assert_eq!(g.max_flat_pairs(), 512);
    assert_eq!(g.sorted_capacity(), 4352);
    assert_eq!(g.expert_block_capacity(), 272);
    assert!(g.sorted_capacity().is_multiple_of(g.block_size));

    // Brute force the bound on a small geometry: enumerate every way of
    // splitting `numel` selections across experts is too many, so check
    // the analytic worst case instead — one expert per selection until
    // experts run out, each padded to a full block.
    let small = MoeGeometry {
        num_experts: 4,
        experts_per_token: 2,
        hidden: 8,
        intermediate: 4,
        block_size: 4,
        max_tokens: 3,
    };
    let numel = small.max_flat_pairs(); // 6
    let mut worst = 0usize;
    // All distributions of 6 selections over 4 experts.
    for a in 0..=numel {
        for b in 0..=numel - a {
            for c in 0..=numel - a - b {
                let d = numel - a - b - c;
                let total: usize = [a, b, c, d]
                    .iter()
                    .map(|&n| n.div_ceil(small.block_size) * small.block_size)
                    .sum();
                worst = worst.max(total);
            }
        }
    }
    assert!(
        small.sorted_capacity() >= worst,
        "capacity {} is below the enumerated worst case {worst}",
        small.sorted_capacity(),
    );
}

#[test]
fn every_buffer_is_sized_from_the_geometry_alone() {
    // The property AGENTS.md rule 5 is really asking for: nothing below
    // depends on a per-step token count.
    let g = qwen();
    assert_eq!(g.stack_elements(), 256 * 512 * 2048);
    // 8.9 MiB of intermediate, 4 MiB of per-(token,k) partials.
    assert_eq!(g.sorted_capacity() * g.intermediate, 4352 * 512);
    assert_eq!(g.max_flat_pairs() * g.hidden, 512 * 2048);
}

#[test]
fn shared_gemv_tile_covers_decode_widths() {
    // Smallest covering tile, same rule as `gdn.rs`'s `proj_tile_for`.
    // Three is the audit's batch width and must land on one t4 launch.
    assert_eq!(shared_gemv_tile_for(2), (0, 2));
    assert_eq!(shared_gemv_tile_for(3), (1, 3));
    assert_eq!(shared_gemv_tile_for(4), (2, 4));
    assert_eq!(shared_gemv_tile_for(5), (3, 8));
    assert_eq!(shared_gemv_tile_for(8), (3, 8));
    assert_eq!(shared_gemv_tile_for(9), (4, 16));
    assert_eq!(shared_gemv_tile_for(16), (4, 16));
    assert_eq!(shared_gemv_tile_for(17), (4, 16));
    assert_eq!(SHARED_GEMV_MAX_TOKENS, 16);
}

/// Community formats have no tuned instantiation, so asking for one is a
/// routing bug rather than something to paper over at run time.
#[test]
#[should_panic(expected = "has no tuned entry point")]
fn a_community_format_has_no_tuned_index() {
    let _ = ExpertQuant::Q4K.tuned_index();
}

#[test]
fn tile_shape_is_mirrored_in_rust() {
    // The kernel's `#define`s decide the shared-memory layout and the
    // per-lane unroll; the Rust constants decide the grid, the block and
    // the `shared_mem_bytes` handed to the driver. If the two drift, the
    // symptom is an out-of-bounds shared read, not a compile error.
    for (name, value) in [
        ("MOE_TM", TILE_M),
        ("MOE_TK", TILE_K),
        // One value per lane per Q6_K group: 128 elements over 32 lanes.
        ("MOE_TN", TILE_K / 32),
        ("MOE_ROWS", TILE_ROWS as usize),
        // The routing warp's per-lane register array. Too small and the
        // top-k silently ignores the tail of the expert list; the launch
        // path rejects a geometry above it, and this keeps the two ends
        // of that check the same number.
        ("MOE_ROUTE_LANE_EXPERTS", ROUTE_LANE_EXPERTS),
        // The tensor-core tile. `MOE_MMA_WARPS` sets the block width and
        // the rows one block covers; `MOE_MMA_M` sets the staged
        // activation tile and is the bound the launch path checks
        // `block_size` against. Both were retuned once already, and both
        // read shared memory the Rust side sized.
        ("MOE_MMA_WARPS", MMA_WARPS as usize),
        ("MOE_MMA_M", MMA_M),
        // Warps splitting one row in the one-token shared expert.
        ("MOE_SHARED_WARPS", SHARED_WARPS as usize),
    ] {
        // The source aligns its values into a column, so the separator is
        // one or more spaces rather than exactly one.
        let found = MOE_SRC
            .split(&format!("#define {name} "))
            .skip(1)
            .any(|rest| rest.trim_start().starts_with(&format!("{value}\n")));
        assert!(
            found,
            "{name} is {value} in Rust but not in the kernel source",
        );
    }
    assert!(
        MOE_SRC.contains("moe_shared_ffn_gemv_t2")
            && MOE_SRC.contains("moe_shared_ffn_gemv_t3")
            && MOE_SRC.contains("moe_shared_ffn_gemv_t4")
            && MOE_SRC.contains("moe_shared_ffn_gemv_t8")
            && MOE_SRC.contains("moe_shared_ffn_gemv_t16")
            && MOE_SRC.contains("moe_shared_down_gemv_t2")
            && MOE_SRC.contains("moe_shared_down_gemv_t3")
            && MOE_SRC.contains("moe_shared_down_gemv_t4")
            && MOE_SRC.contains("moe_shared_down_gemv_t8")
            && MOE_SRC.contains("moe_shared_down_gemv_t16"),
        "the shared-expert GEMV tile specializations are missing from MOE_SRC",
    );
    assert_eq!(GEMM_THREADS, TILE_ROWS * 32, "one warp per output row");
    // A tile is one half of a 256-element Q6_K superblock, which is what
    // makes the header read once per tile instead of once per element.
    assert_eq!(TILE_K * 2, 256, "a tile must be one Q6_K superblock half");
    assert_eq!(
        tile_shared_bytes(),
        16 * 128 * 4 + 16 * 8 + 16 * 4,
        "8 KiB of activation tile plus the row offsets and slot ids",
    );
}

/// `ExpertQuant::code`, `dequant_tile_ct`'s arms and the community
/// ladder's arms must agree.
///
/// Three independent lists -- one Rust, two inside a CUDA string -- and a
/// mismatch reads every expert of the swapped formats as the other one.
/// That produces finite, wrongly-scaled weights rather than a crash,
/// which `AGENTS.md` calls the highest-likelihood risk in this project.
#[test]
fn quant_codes_match_the_kernel() {
    for (q, code, body) in [
        (ExpertQuant::Q6K, 0, "dequant_tile_q6k(src"),
        (ExpertQuant::Q8_0, 1, "dequant_tile_q8_0_wide(src"),
        (ExpertQuant::Q4_0, 2, "dequant_tile_q4_0(src"),
        (ExpertQuant::Q4K, 3, "dequant_tile_k_affine<false>(src"),
        (ExpertQuant::Q5K, 4, "dequant_tile_k_affine<true>(src"),
    ] {
        assert_eq!(q.code(), code, "{q:?} code drifted");
        // The compile-time prologue dispatches on `Q`, the community
        // ladder on a runtime `quant`; both must map this code to this
        // unpacker.
        assert!(
            MOE_SRC.contains(&format!("(Q == {code}) {body}"))
                || (code == 4 && MOE_SRC.contains(&format!("else             {body}"))),
            "dequant_tile_ct has no arm mapping {code} to {body}",
        );
        assert!(
            MOE_SRC.contains(&format!("(quant == {code}) {body}")),
            "dequant_tile_community has no arm mapping {code} to {body}",
        );
    }
    // IQ4_XS is community-only: the last arm of the ladder, and no
    // compile-time instantiation.
    assert_eq!(ExpertQuant::Iq4Xs.code(), 5);
    assert!(MOE_SRC.contains("else                 dequant_tile_iq4_xs(src"));
}

#[test]
fn the_narrow_mma_variants_are_mirrored_in_rust() {
    // `MMA_M_NARROW` picks a Rust-side kernel name and a shared-memory
    // formula; nothing else ties it to the two device instantiations
    // that must actually exist at that width. If the device side drifts
    // -- someone reinstantiates `moe_expert_ffn_mma_narrow` at a
    // different `M`, say -- `module.load_function` still succeeds
    // (the name did not change) and the mismatch would show up as a
    // shared-memory overrun instead of a compile or link error.
    assert!(
        MOE_SRC.contains(&format!(
            "moe_expert_ffn_mma_impl<{MMA_M_NARROW}, {}>(",
            MMA_M_NARROW / 8
        )),
        "moe_expert_ffn_mma_narrow no longer instantiates the impl at MMA_M_NARROW",
    );
    assert!(
        MOE_SRC.contains(&format!(
            "moe_expert_down_mma_impl<{MMA_M_NARROW}, {}>(",
            MMA_M_NARROW / 8
        )),
        "moe_expert_down_mma_narrow no longer instantiates the impl at MMA_M_NARROW",
    );
    // The wide FFN wrapper is the fused-quantize one -- the only wide
    // Q6 entry point `new` loads -- so the third template argument is
    // part of what must not drift.
    assert!(
        MOE_SRC.contains("moe_expert_ffn_mma_impl<MOE_MMA_M, MOE_MMA_MF, true>("),
        "moe_expert_ffn_mma_fused_iq no longer instantiates the impl at MOE_MMA_M",
    );
    assert!(
        MOE_SRC.contains("moe_expert_down_mma_impl<MOE_MMA_M, MOE_MMA_MF>("),
        "moe_expert_down_mma no longer instantiates the impl at MOE_MMA_M",
    );
}
