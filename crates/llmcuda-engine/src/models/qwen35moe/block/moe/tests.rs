use super::*;

fn config() -> ModelConfig {
    ModelConfig::qwen3_6_35b_a3b()
}

#[test]
fn the_geometry_is_derived_from_the_model_config_not_written_out() {
    let g = MoeBlock::geometry_for(&config(), 16, 32).expect("qwen35moe is routed");
    assert_eq!(g.num_experts, 256);
    assert_eq!(g.experts_per_token, 8);
    assert_eq!(g.hidden, 2048);
    assert_eq!(g.intermediate, 512);
    // Every buffer and every grid comes from this, so it has to be an
    // upper bound rather than a typical value.
    assert_eq!(g.max_flat_pairs(), 256);
    // grid.y takes the dispatch-*block* capacity, not the slot count.
    assert!(g.expert_block_capacity() <= 65_535, "grid.y limit");
}

#[test]
fn every_launch_shape_comes_from_the_geometry_and_the_token_count_from_the_device() {
    // AGENTS.md rule 5: nothing on this path may be sized by a host-side
    // value. Every glue kernel must take the device scalar and act on it:
    // the register-tiled router's macro, the wide router's body and the
    // macro that wraps it, and the combine.
    assert_eq!(
        GLUE_SRC
            .matches("const int* __restrict__ valid_tokens")
            .count(),
        3
    );
    // The combine is Rust and takes the same device scalar.
    let combine = llmcuda_cuda::kernels::rust_kernel_source("moe_block_gate_and_combine");
    assert!(combine.contains("valid_tokens: *const i32,"));
    assert!(combine.contains("if t >= *valid_tokens as i64 {"));
    // *Reading* it, not one particular spelling of the guard. The router
    // early-returned on it until it was tiled; now a warp carries eight
    // tokens, so it reads the scalar once and gates the store instead.
    // Asserting the `return` form would have made a correct rewrite look
    // like a rule-5 violation, which is the opposite of what this test is
    // for.
    assert_eq!(GLUE_SRC.matches("*valid_tokens").count(), 2);
    // What rule 5 actually forbids: a launch bound the host had to know.
    // `max_tokens` may size a grid — it is a geometry constant — but no
    // kernel may compare against a *count* passed by value.
    assert!(!GLUE_SRC.contains("int live_tokens"));
}

#[test]
fn the_wide_router_is_one_ascending_chain_and_mirrors_its_constants() {
    // The wide kernels promise one order: a single fused multiply-add
    // chain per logit, ascending over the hidden index. The differential
    // test checks the bits; this pins the line that makes them, so a
    // rewrite into `acc += w * x` (which the compiler may or may not
    // contract) or into split accumulators fails here by name.
    assert!(
        GLUE_SRC.contains("acc[u][v] = fmaf(wv[v], xv, acc[u][v]);"),
        "the wide router no longer accumulates with an explicit fma",
    );
    for (name, value) in [
        ("ROUTER_WIDE_TT", ROUTER_WIDE_TT),
        ("ROUTER_WIDE_ET", ROUTER_WIDE_ET),
        ("ROUTER_WIDE_KC", ROUTER_WIDE_KC),
    ] {
        assert!(
            GLUE_SRC.contains(&format!("#define {name} {value}\n")),
            "the kernel's {name} no longer mirrors the Rust constant",
        );
    }
    assert!(GLUE_SRC.contains(&format!(
        "ROUTER_LOGITS_WIDE(moe_block_router_logits_wide_w8, {ROUTER_WIDE_FULL_WARPS})"
    )));
    // The staged row stride has to be odd for the eight rows a warp
    // reads at one `kk` to land on eight banks.
    assert!(GLUE_SRC.contains("#define ROUTER_WIDE_STRIDE (ROUTER_WIDE_KC + 1)"));
    assert_eq!((ROUTER_WIDE_KC + 1) % 2, 1);
    // A lane's 8x8 patch: four expert octets and eight token octets a warp.
    assert_eq!(ROUTER_WIDE_ET, 4 * 8);
    assert_eq!(ROUTER_WIDE_TT, 8 * 8);
}
