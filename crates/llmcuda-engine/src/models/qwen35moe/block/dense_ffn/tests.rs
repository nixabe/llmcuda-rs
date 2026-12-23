use super::*;

#[test]
fn the_geometry_is_derived_from_the_model_config_not_written_out() {
    let c = ModelConfig::qwen3_8_27b();
    let g = DenseFfnBlock::geometry_for(&c, 32, 128).expect("qwen35 is dense");
    assert_eq!(g.hidden, 5120);
    assert_eq!(g.intermediate, 17_408);
    // The routed half is a placeholder, not a one-expert MoE: nothing
    // reads these, and `shared_only_buffers` is what enforces that.
    assert_eq!(g.num_experts, 1);
    assert_eq!(g.experts_per_token, 1);
}

#[test]
fn a_routed_model_has_no_dense_geometry() {
    assert!(DenseFfnBlock::geometry_for(&ModelConfig::qwen3_6_35b_a3b(), 32, 128).is_none());
}

#[test]
fn the_widths_satisfy_the_shared_expert_kernels_own_constraints() {
    // `MoeKernels::new` rejects a `hidden` or `intermediate` that is not a
    // multiple of the 128-element tile, and `shared_expert`'s GEMV
    // additionally splits `hidden` over four warps in 128-element tiles.
    // Both hold here, but not by much margin worth assuming.
    let g = DenseFfnBlock::geometry_for(&ModelConfig::qwen3_8_27b(), 32, 128).unwrap();
    assert_eq!(g.hidden % 128, 0);
    assert_eq!(g.intermediate % 128, 0);
    assert_eq!(g.hidden % 512, 0);
}

#[test]
fn the_residual_add_is_gated_on_the_device_token_count() {
    // AGENTS.md rule 5: no launch on this path may be bounded by a count
    // the host passed by value.
    assert!(GLUE_SRC.contains("const int* __restrict__ valid_tokens"));
    assert!(!GLUE_SRC.contains("int live_tokens"));
    // The residual add is Rust; it reads the same device-side count.
    let add = rust_add_residual();
    assert!(add.contains("valid_tokens: *const i32,"));
    assert!(add.contains("if t >= *valid_tokens as i64 {"));
}

/// `dense_ffn_add_residual`, which has no CUDA C++ twin.
fn rust_add_residual() -> &'static str {
    llmcuda_cuda::kernels::rust_kernel_source("dense_ffn_add_residual")
}

/// The two copies of the split-layout projection GEMV read the weights
/// in the same order, and that part must not drift.
///
/// `dense_proj_split_rows` began as a copy of `GdnBlock`'s
/// `gdn_proj_split_rows`, and the module comment above says why it is a
/// copy rather than a shared translation unit. The two are **no longer
/// identical**: this one takes its activations as halves and consumes
/// them eight at a time, and it selects its epilogue from an argument
/// instead of a template parameter. Both differences are on the
/// activation side.
///
/// What is still a copy is the *weight* traversal — the row and scale
/// base addresses, the 512-element step, the lane's 16-byte window, and
/// the hand-rolled prefetch that Turing needs for want of `cp.async`.
/// That is the half whose drift would be silent and expensive: both
/// kernels would still compile, still run, and quietly read a different
/// scale for a block. So it is compared token for token, and the
/// activation half is left to the differential test.
#[test]
fn the_split_gemv_weight_traversal_matches_the_gdn_blocks() {
    /// From the first statement of the body to the end of the prefetch
    /// block, which is the last thing either kernel does before it
    /// touches an activation.
    fn weight_half(src: &str, prefix: &str) -> String {
        let open = format!("void {prefix}_proj_split_rows(");
        let at = src
            .find(&open)
            .unwrap_or_else(|| panic!("{prefix}_proj_split_rows is missing"));
        // Both bodies open on the lane index; the GDN copy then takes
        // its first row from the entry point (so two matrices can share
        // one grid) where this one computes it in place. The window
        // opens after that, at the token index.
        assert!(
            src[at..].contains("int lane = threadIdx.x;"),
            "{prefix} body does not open on the lane index"
        );
        let from = at
            + src[at..]
                .find("int t0 = blockIdx.y * TT;")
                .unwrap_or_else(|| panic!("{prefix} body has no token index"));
        const END: &str = "(cn + off) >> 5);";
        let to = from
            + src[from..]
                .find(END)
                .unwrap_or_else(|| panic!("{prefix} body has no scale prefetch"))
            + END.len();
        src[from..to]
            .replace(&format!("{prefix}_"), "")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }
    let dense = weight_half(GLUE_SRC, "dense");
    let gdn = weight_half(crate::models::qwen35moe::block::gdn::GDN_BLOCK_SRC, "gdn");
    assert_eq!(
        dense, gdn,
        "the dense FFN's split GEMV reads weights differently from \
             GdnBlock's; that half is kept identical on purpose -- see the \
             comment above `GLUE_SRC`"
    );
}

#[test]
fn every_row_tile_the_table_selects_is_a_compiled_entry_point() {
    // `DenseFfnBlock::new` builds the entry-point name by formatting the
    // table's value, so a value with no matching `DENSE_PROJ_SPLIT_ENTRY`
    // is a runtime `load_function` failure at model load rather than a
    // compile error. This is what turns it back into one.
    for (tt, rt) in SPLIT_GEMV_ENTRIES {
        assert!(
            GLUE_SRC.contains(&format!("dense_proj_split_t{tt}_r{rt},")),
            "dense_proj_split_t{tt}_r{rt} is not instantiated",
        );
    }
    // Every width the block will accept has to land on one of them.
    for tokens in 1..=SPLIT_GEMV_MAX_TOKENS {
        let (tt, rt) = split_entry_for(tokens);
        assert!(
            tt >= tokens,
            "a {tokens}-token pass would take a {tt}-wide entry"
        );
        assert!(
            SPLIT_GEMV_ENTRIES.contains(&(tt, rt)),
            "a {tokens}-token pass selects ({tt}, {rt}), which is not a compiled entry",
        );
    }
    assert_eq!(
        SPLIT_GEMV_ENTRIES.last().expect("non-empty").0,
        SPLIT_GEMV_MAX_TOKENS,
        "the widest entry and the width gate have drifted apart",
    );
}
