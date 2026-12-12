//! [`MoeKernels`] construction: compile, validate, load the entry points.

use super::*;

impl MoeKernels {
    /// Compile and validate for `geometry`.
    ///
    /// The geometry is checked once here so the launch path has nothing left
    /// to reject — the same reasoning as `GdnKernels::new`.
    pub fn new(ctx: &Arc<CudaContext>, geometry: MoeGeometry) -> Result<Self, MoeError> {
        let bad = |reason: &'static str| MoeError::UnsupportedGeometry {
            geometry: Box::new(geometry),
            reason,
        };
        if geometry.block_size == 0 {
            return Err(bad("block_size must be non-zero"));
        }
        if geometry.experts_per_token == 0 {
            return Err(bad("experts_per_token must be non-zero"));
        }
        if geometry.experts_per_token > geometry.num_experts {
            return Err(bad("experts_per_token must not exceed num_experts"));
        }
        if geometry.max_tokens == 0 {
            return Err(bad("max_tokens must be non-zero"));
        }
        if geometry.hidden == 0 || geometry.intermediate == 0 {
            return Err(bad("hidden and intermediate must be non-zero"));
        }
        // Both contraction lengths are walked in `TILE_K`-wide slices, and
        // the Q6_K prologue hoists the superblock header on the strength of a
        // slice never straddling a 128-element half. A row whose length is
        // not a multiple of `TILE_K` would break that, so it is rejected
        // rather than silently handled by a slower per-element path: at
        // Qwen3.6's 2048 x 512 the condition holds with room to spare, and a
        // geometry where it does not is a design question, not a fallback.
        if !geometry.hidden.is_multiple_of(TILE_K) {
            return Err(bad("hidden must be a multiple of the 128-element tile"));
        }
        if !geometry.intermediate.is_multiple_of(TILE_K) {
            return Err(bad(
                "intermediate must be a multiple of the 128-element tile",
            ));
        }
        // The tensor-core path stages a whole dispatch block at once, so a
        // `block_size` past `MMA_M` would drop its tail. Rejected rather than
        // handled: every slot past the last one staged would be silently
        // ignored, and the wrong answer would be finite and plausible.
        if geometry.block_size > MMA_M {
            return Err(bad(
                "block_size exceeds the slots the tensor-core tile stages",
            ));
        }
        // grid.y is the dispatch-block capacity or a token tile, grid.x a
        // band of output rows; both must fit the driver's per-dimension
        // limits. x is capped at 2^31-1 but y and z at 65535, which is the
        // one that can actually bite.
        //
        // The quantity to bound is `expert_block_capacity`, which is what every
        // dispatch launch puts in grid.y -- not `sorted_capacity`, the *slot*
        // count, `block_size` times larger. The slot count reaches no 65,535
        // axis: `MmaKernels::quantize_rows`, which the down projection hands
        // `sorted_capacity` as `rows`, takes rows on grid.x, where the limit is
        // 2^31-1; inside the dispatch kernels it is a loop bound, and outside
        // it is a length for `sorted_token_ids` and `inter`, both indexed by
        // `int`.
        if geometry.expert_block_capacity() > 65_535 {
            return Err(bad(
                "dispatch-block capacity exceeds the 65535 grid.y limit",
            ));
        }
        // grid.x takes `max_tokens` directly in the quantize and reduce
        // launches. The driver allows 2^31-1 there, but a token count that
        // large is a sizing mistake somewhere upstream rather than a workload,
        // and every `sorted_capacity`-sized allocation would be terabytes.
        if geometry.max_tokens > 65_535 {
            return Err(bad("max_tokens exceeds the 65535 grid limit"));
        }

        let ptx = Cuda::compile(ctx, MOE_SRC, "moe").map_err(MoeError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let rust = super::super::load_rust_kernels(ctx)?;
        // Both compiled kernels stage a whole dispatch block, so the choice
        // has to match `block_size`, not just fit under it: launching the
        // wide kernel at a `block_size` the narrow one was sized for would
        // work (it is only a ceiling), but would pay the wide kernel's
        // lower occupancy for zero traffic benefit -- the regression "Two
        // compiled widths instead of one" exists to avoid. Below the
        // crossover measured there, `block_size` itself is already picked
        // to fit the narrow ceiling (see `forward.rs`'s `moe_block_size`),
        // so this reads that choice back rather than making a second one.
        let narrow = geometry.block_size <= MMA_M_NARROW;
        let mma_m = if narrow { MMA_M_NARROW } else { MMA_M };
        let fused_iq = !narrow;
        Ok(Self {
            route: Cuda::kernel(&rust, "moe_route")?,
            dispatch_t1: Cuda::kernel(&rust, "moe_dispatch_t1")?,
            route_dispatch_t1: Cuda::kernel(&rust, "moe_route_dispatch_t1")?,
            align_count: Cuda::kernel(&rust, "moe_align_count")?,
            align: Cuda::kernel(&rust, "moe_align_block_size")?,
            expert_ffn: [
                Cuda::kernel(&module, "moe_expert_ffn_q6k")?,
                Cuda::kernel(&module, "moe_expert_ffn_q8")?,
            ],
            expert_ffn_gemv: [
                Cuda::kernel(&module, "moe_expert_ffn_gemv_q6k")?,
                Cuda::kernel(&module, "moe_expert_ffn_gemv_q8")?,
            ],
            expert_down_gemv: [
                Cuda::kernel(&module, "moe_expert_down_gemv_q6k")?,
                Cuda::kernel(&module, "moe_expert_down_gemv_q8")?,
            ],
            expert_ffn_flat: [
                Cuda::kernel(&module, "moe_expert_ffn_flat_q6k")?,
                Cuda::kernel(&module, "moe_expert_ffn_flat_q8")?,
            ],
            expert_ffn_flat_q6: Cuda::kernel(&module, "moe_expert_ffn_flat_q6")?,
            expert_down_flat: [
                Cuda::kernel(&module, "moe_expert_down_flat_q6k")?,
                Cuda::kernel(&module, "moe_expert_down_flat_q8")?,
            ],
            expert_ffn_mma: Cuda::kernel(
                &module,
                if narrow {
                    "moe_expert_ffn_mma_narrow"
                } else {
                    "moe_expert_ffn_mma_fused_iq"
                },
            )?,
            expert_ffn_mma_q8: Cuda::kernel(&module, "moe_expert_ffn_mma_q8")?,
            // Compiled eagerly so a device that cannot reach the integer
            // tensor cores fails here, at construction, rather than mid-pass.
            // A failure is not fatal: the fp32 path stays available and the
            // launch below falls back to it.
            mma: MmaKernels::new(ctx).ok(),
            kq: if geometry.block_size <= MMA_M
                && geometry.hidden.is_multiple_of(256)
                && geometry.intermediate.is_multiple_of(256)
            {
                Some(MoeKqKernels::new(ctx, geometry.block_size)?)
            } else {
                None
            },
            expert_down: [
                Cuda::kernel(&module, "moe_expert_down_q6k")?,
                Cuda::kernel(&module, "moe_expert_down_q8")?,
            ],
            expert_down_mma: Cuda::kernel(
                &module,
                if narrow {
                    "moe_expert_down_mma_narrow"
                } else {
                    "moe_expert_down_mma"
                },
            )?,
            reduce: Cuda::kernel(&rust, "moe_reduce")?,
            shared_ffn: [
                Cuda::kernel(&module, "moe_shared_ffn_q6k")?,
                Cuda::kernel(&module, "moe_shared_ffn_q8")?,
            ],
            shared_down: [
                Cuda::kernel(&module, "moe_shared_down_q6k")?,
                Cuda::kernel(&module, "moe_shared_down_q8")?,
            ],
            expert_ffn_community: Cuda::kernel(&module, "moe_expert_ffn_community")?,
            expert_down_community: Cuda::kernel(&module, "moe_expert_down_community")?,
            shared_ffn_community: Cuda::kernel(&module, "moe_shared_ffn_community")?,
            shared_down_community: Cuda::kernel(&module, "moe_shared_down_community")?,
            shared_ffn_gemv: [
                Cuda::kernel(&module, "moe_shared_ffn_gemv_q6k")?,
                Cuda::kernel(&module, "moe_shared_ffn_gemv_q8")?,
            ],
            shared_down_gemv: [
                Cuda::kernel(&module, "moe_shared_down_gemv_q6k")?,
                Cuda::kernel(&module, "moe_shared_down_gemv_q8")?,
            ],
            shared_ffn_gemv_tiled: [
                [
                    Cuda::kernel(&module, "moe_shared_ffn_gemv_t2_q6k")?,
                    Cuda::kernel(&module, "moe_shared_ffn_gemv_t2_q8")?,
                ],
                [
                    Cuda::kernel(&module, "moe_shared_ffn_gemv_t3_q6k")?,
                    Cuda::kernel(&module, "moe_shared_ffn_gemv_t3_q8")?,
                ],
                [
                    Cuda::kernel(&module, "moe_shared_ffn_gemv_t4_q6k")?,
                    Cuda::kernel(&module, "moe_shared_ffn_gemv_t4_q8")?,
                ],
                [
                    Cuda::kernel(&module, "moe_shared_ffn_gemv_t8_q6k")?,
                    Cuda::kernel(&module, "moe_shared_ffn_gemv_t8_q8")?,
                ],
                [
                    Cuda::kernel(&module, "moe_shared_ffn_gemv_t16_q6k")?,
                    Cuda::kernel(&module, "moe_shared_ffn_gemv_t16_q8")?,
                ],
            ],
            shared_down_gemv_tiled: [
                [
                    Cuda::kernel(&module, "moe_shared_down_gemv_t2_q6k")?,
                    Cuda::kernel(&module, "moe_shared_down_gemv_t2_q8")?,
                ],
                [
                    Cuda::kernel(&module, "moe_shared_down_gemv_t3_q6k")?,
                    Cuda::kernel(&module, "moe_shared_down_gemv_t3_q8")?,
                ],
                [
                    Cuda::kernel(&module, "moe_shared_down_gemv_t4_q6k")?,
                    Cuda::kernel(&module, "moe_shared_down_gemv_t4_q8")?,
                ],
                [
                    Cuda::kernel(&module, "moe_shared_down_gemv_t8_q6k")?,
                    Cuda::kernel(&module, "moe_shared_down_gemv_t8_q8")?,
                ],
                [
                    Cuda::kernel(&module, "moe_shared_down_gemv_t16_q6k")?,
                    Cuda::kernel(&module, "moe_shared_down_gemv_t16_q8")?,
                ],
            ],
            fused_ffn: [
                [
                    [
                        Cuda::kernel(&module, "moe_fused_ffn_gemv_t1_q6k_q6k")?,
                        Cuda::kernel(&module, "moe_fused_ffn_gemv_t1_q6k_q8")?,
                    ],
                    [
                        Cuda::kernel(&module, "moe_fused_ffn_gemv_t1_q8_q6k")?,
                        Cuda::kernel(&module, "moe_fused_ffn_gemv_t1_q8_q8")?,
                    ],
                ],
                [
                    [
                        Cuda::kernel(&module, "moe_fused_ffn_flat_t2_q6k_q6k")?,
                        Cuda::kernel(&module, "moe_fused_ffn_flat_t2_q6k_q8")?,
                    ],
                    [
                        Cuda::kernel(&module, "moe_fused_ffn_flat_t2_q8_q6k")?,
                        Cuda::kernel(&module, "moe_fused_ffn_flat_t2_q8_q8")?,
                    ],
                ],
                [
                    [
                        Cuda::kernel(&module, "moe_fused_ffn_flat_t3_q6k_q6k")?,
                        Cuda::kernel(&module, "moe_fused_ffn_flat_t3_q6k_q8")?,
                    ],
                    [
                        Cuda::kernel(&module, "moe_fused_ffn_flat_t3_q8_q6k")?,
                        Cuda::kernel(&module, "moe_fused_ffn_flat_t3_q8_q8")?,
                    ],
                ],
                [
                    [
                        Cuda::kernel(&module, "moe_fused_ffn_flat_t4_q6k_q6k")?,
                        Cuda::kernel(&module, "moe_fused_ffn_flat_t4_q6k_q8")?,
                    ],
                    [
                        Cuda::kernel(&module, "moe_fused_ffn_flat_t4_q8_q6k")?,
                        Cuda::kernel(&module, "moe_fused_ffn_flat_t4_q8_q8")?,
                    ],
                ],
            ],
            fused_down: [
                [
                    [
                        Cuda::kernel(&module, "moe_fused_down_gemv_t1_q6k_q6k")?,
                        Cuda::kernel(&module, "moe_fused_down_gemv_t1_q6k_q8")?,
                    ],
                    [
                        Cuda::kernel(&module, "moe_fused_down_gemv_t1_q8_q6k")?,
                        Cuda::kernel(&module, "moe_fused_down_gemv_t1_q8_q8")?,
                    ],
                ],
                [
                    [
                        Cuda::kernel(&module, "moe_fused_down_flat_t2_q6k_q6k")?,
                        Cuda::kernel(&module, "moe_fused_down_flat_t2_q6k_q8")?,
                    ],
                    [
                        Cuda::kernel(&module, "moe_fused_down_flat_t2_q8_q6k")?,
                        Cuda::kernel(&module, "moe_fused_down_flat_t2_q8_q8")?,
                    ],
                ],
                [
                    [
                        Cuda::kernel(&module, "moe_fused_down_flat_t3_q6k_q6k")?,
                        Cuda::kernel(&module, "moe_fused_down_flat_t3_q6k_q8")?,
                    ],
                    [
                        Cuda::kernel(&module, "moe_fused_down_flat_t3_q8_q6k")?,
                        Cuda::kernel(&module, "moe_fused_down_flat_t3_q8_q8")?,
                    ],
                ],
                [
                    [
                        Cuda::kernel(&module, "moe_fused_down_flat_t4_q6k_q6k")?,
                        Cuda::kernel(&module, "moe_fused_down_flat_t4_q6k_q8")?,
                    ],
                    [
                        Cuda::kernel(&module, "moe_fused_down_flat_t4_q8_q6k")?,
                        Cuda::kernel(&module, "moe_fused_down_flat_t4_q8_q8")?,
                    ],
                ],
            ],
            swiglu: Cuda::kernel(&rust, "moe_swiglu")?,
            geometry,
            mma_m,
            fused_iq,
            exact_regime: false,
            force_community: false,
        })
    }
}
