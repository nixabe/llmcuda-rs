//! The block: its kernels, its buffers, and the pass.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::layer_ops::LayerOpsKernels;
use llmcuda_cuda::kernels::moe::{MoeBuffers, MoeGeometry, MoeKernels, QuantTensor};
use llmcuda_gguf::GgufFile;
use llmcuda_model::config::ModelConfig;

use super::error::MoeBlockError;
use super::router::{ROUTER_WIDE_FULL_MIN_TOKENS, router_wide_min_tokens_from_env};
use super::weights::MoeLayerWeights;

/// Threads per block for the three glue kernels below.
pub(super) const THREADS: u32 = 256;

/// Lanes that contribute to the shared expert's gate dot product.
///
/// Mirrors `MOE_GATE_LANES`. Fixed rather than "the block
/// width" because the gate is a floating-point sum: changing how many lanes
/// carry it reassociates 2,048 products and moves the gate.
const GATE_LANES: u32 = 256;

/// Threads in the fused gate-and-combine block.
///
/// Equal to [`GATE_LANES`], which is what makes the gate's reduction the same
/// shape at any grid the combine half wants: threads past the gate's lanes
/// would add literal zeros, and `block_reduce_sum` puts those zeros in the
/// same places whatever the block's width is.
const COMBINE_THREADS: u32 = GATE_LANES;

/// Token count below which the shared expert stays on the fp32 kernel.
///
/// Higher than the routed path's threshold of 8, and measured rather than
/// reasoned. The fp32 shared expert is *two* launches with the SwiGLU fused
/// into the first; the integer path is six — two activation quantizations,
/// three projections and a separate SwiGLU — because `q8_0_proj_split` is a
/// projection and knows nothing about what its output feeds. Six launches and
/// two extra sweeps over `[tokens][intermediate]` need a wide batch to pay
/// for themselves.
///
/// Measured end to end, tok/s at each batch with the threshold at 8 (so the
/// integer path ran) against the fp32 path:
///
/// |  19 | 265.34 -> 240.42 | -9.4%  |
/// | 128 | 893.27 -> 895.87 | +0.3%  |
/// | 512 | 1248.27 -> 1352.61 | +8.4% |
///
/// 128 is where it stops costing anything. Also gates the repack itself, so a
/// decode-shaped pass does not pay 3.5 MB per layer for weights it will never
/// read.
pub(crate) const SHARED_MMA_MIN_TOKENS: usize = 128;

/// Token count from which the combine launches one block per token instead
/// of splitting each token's row over eight.
///
/// Four blocks to an SM on this card: below that the split is what keeps the
/// card busy. The two launch shapes are bit-identical, so unlike the router's
/// this threshold is purely a throughput choice.
pub const COMBINE_ROW_MIN_TOKENS: usize = 288;

/// [`COMBINE_ROW_MIN_TOKENS`], or never with `LLMCUDA_COMBINE_ROW=0` (for
/// `bench_forward`'s `LLMCUDA_BENCH_AB`). Read once, at construction.
fn combine_row_min_tokens_from_env() -> usize {
    match std::env::var("LLMCUDA_COMBINE_ROW").as_deref() {
        Ok("0") => usize::MAX,
        _ => COMBINE_ROW_MIN_TOKENS,
    }
}

/// RMS epsilon when the file does not carry one.
///
/// llama.cpp reads `f_norm_rms_eps` from
/// `qwen35moe.attention.layer_norm_rms_epsilon` and `ModelConfig` has no
/// epsilon field, so [`MoeBlock::eps_from`] prefers the file and falls back to
/// the Qwen3 family's value.
pub const DEFAULT_RMS_EPS: f32 = 1e-6;

/// The architecture-scoped GGUF key suffix llama.cpp reads the RMS epsilon
/// from.
///
/// Both `qwen35moe` and `qwen35` carry it under their own prefix, so the full
/// key comes from [`ModelConfig::hparam_key`] rather than from a literal.
pub(crate) const RMS_EPS_SUFFIX: &str = "attention.layer_norm_rms_epsilon";

/// The three operations the MoE block needs that no landed kernel provides.
///
/// All three are dense fp32 and tiny next to the grouped GEMM — the router
/// projection is 2048x256 per layer against 256 experts of 3x2048x512 — but
/// they must still run on the device, because a host round-trip for the
/// router logits would put a synchronization between every layer and its
/// successor and AGENTS.md rule 5 forbids anything on this path whose size
/// the host has to know.
///
/// Every launch shape here comes from the geometry and the token count lives
/// in the same `valid_tokens` device scalar the MoE kernels already gate on,
/// so adding these does not cost the sequence its capturability.
pub(super) const GLUE_SRC: &str = include_str!("moe_glue.cu");

/// The MoE feed-forward block, compiled and sized for one fixed geometry.
pub struct MoeBlock {
    pub(super) moe: MoeKernels,
    layer_ops: LayerOpsKernels,
    pub(super) router_logits_fn: CudaFunction,
    pub(super) router_logits_t3_fn: CudaFunction,
    pub(super) router_logits_t1_fn: CudaFunction,
    pub(super) router_logits_wide_fn: [CudaFunction; 3],
    pub(super) router_wide_min_tokens: usize,
    pub(super) router_wide_full_min_tokens: usize,
    combine_fn: CudaFunction,
    combine_row_min_tokens: usize,
    pub(super) buffers: MoeBuffers,
    pub(super) normed: CudaSlice<f32>,
    pub(super) logits: CudaSlice<f32>,
    routed: CudaSlice<f32>,
    shexp: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    pub(super) geometry: MoeGeometry,
    eps: f32,
}

impl MoeBlock {
    /// The RMS epsilon `file` declares, or [`DEFAULT_RMS_EPS`].
    ///
    /// llama.cpp reads this key with the non-optional `get_key`, so a file
    /// without it would not load there at all; the fallback exists for
    /// synthetic files, not for the real one. The key is scoped to
    /// `config`'s architecture: reading `qwen35moe.*` out of a `qwen35` file
    /// would silently take the fallback.
    pub fn eps_from(config: &ModelConfig, file: &GgufFile) -> f32 {
        file.get_f32(&config.hparam_key(RMS_EPS_SUFFIX))
            .unwrap_or(DEFAULT_RMS_EPS)
    }

    /// The real Qwen3.6 MoE geometry, for `max_tokens` per step.
    ///
    /// Derived from [`ModelConfig`] rather than written out, so a config that
    /// disagrees with the file cannot silently produce a block of the wrong
    /// shape. `None` for a model whose layers carry a dense FFN instead — see
    /// [`crate::models::qwen35moe::block::dense_ffn::DenseFfnBlock::geometry_for`].
    pub fn geometry_for(
        config: &ModelConfig,
        block_size: usize,
        max_tokens: usize,
    ) -> Option<MoeGeometry> {
        let m = config.moe()?;
        Some(MoeGeometry {
            num_experts: m.num_experts as usize,
            experts_per_token: m.experts_per_token as usize,
            hidden: config.hidden_size as usize,
            intermediate: m.expert_intermediate as usize,
            block_size,
            max_tokens,
        })
    }

    /// Compile every kernel the block needs and allocate every buffer, once.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        geometry: MoeGeometry,
        eps: f32,
    ) -> Result<Self, MoeBlockError> {
        let moe = MoeKernels::new(ctx, geometry)?;
        let layer_ops = LayerOpsKernels::new(ctx)?;
        let ptx = Cuda::compile(ctx, GLUE_SRC, "moe_block").map_err(MoeBlockError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let rust = llmcuda_cuda::kernels::load_rust_kernels(ctx)?;
        let buffers = moe.buffers(stream)?;

        let n = geometry.max_tokens * geometry.hidden;
        Ok(Self {
            router_logits_fn: Cuda::kernel(&module, "moe_block_router_logits")?,
            router_logits_t3_fn: Cuda::kernel(&module, "moe_block_router_logits_t3")?,
            router_logits_t1_fn: Cuda::kernel(&module, "moe_block_router_logits_t1")?,
            router_logits_wide_fn: [
                Cuda::kernel(&module, "moe_block_router_logits_wide")?,
                Cuda::kernel(&module, "moe_block_router_logits_wide_w4")?,
                Cuda::kernel(&module, "moe_block_router_logits_wide_w8")?,
            ],
            router_wide_min_tokens: router_wide_min_tokens_from_env(),
            router_wide_full_min_tokens: ROUTER_WIDE_FULL_MIN_TOKENS,
            combine_fn: Cuda::kernel(&rust, "moe_block_gate_and_combine")?,
            combine_row_min_tokens: combine_row_min_tokens_from_env(),
            moe,
            layer_ops,
            buffers,
            normed: Cuda::alloc_zeros::<f32>(stream, n)?,
            logits: Cuda::alloc_zeros::<f32>(stream, geometry.max_tokens * geometry.num_experts)?,
            routed: Cuda::alloc_zeros::<f32>(stream, n)?,
            shexp: Cuda::alloc_zeros::<f32>(stream, n)?,
            gate: Cuda::alloc_zeros::<f32>(stream, geometry.max_tokens)?,
            geometry,
            eps,
        })
    }

    /// Force every MoE GEMM back onto its fp32 kernel.
    ///
    /// Both the routed experts and the shared one: dropping the `MmaKernels`
    /// handle disables the routed path, and the shared path is gated on the
    /// same flag so it follows. See
    /// [`crate::models::qwen35moe::forward::Forward::disable_tensor_cores`], which calls this so
    /// `tests/int8_forward.rs` covers the MoE at all — without it the test
    /// compared an integer MoE against an integer MoE and said nothing.
    pub fn disable_tensor_cores(&mut self) {
        self.moe.disable_tensor_cores();
    }

    /// Route every expert format through the `*_community` kernels — see
    /// [`MoeKernels::force_community`]. Differential tests set this so their
    /// Q6_K/Q8_0 control exercises the same kernels as the community cases
    /// rather than a different, already-covered path.
    pub fn force_community(&mut self, on: bool) {
        self.moe.force_community(on);
    }

    /// Pin the routed-expert kernels to the flat decode regime regardless of
    /// this pass's token width — see
    /// [`MoeKernels::set_exact_decode_regime`]. Verify passes set this so a
    /// window row's floats land exactly where plain decode's would.
    pub fn set_exact_decode_regime(&mut self, on: bool) {
        self.moe.set_exact_decode_regime(on);
    }

    /// Whether the MoE GEMMs will take the integer tensor-core path.
    pub fn tensor_cores_enabled(&self) -> bool {
        self.moe.tensor_cores_enabled()
    }

    /// Move the width from which the combine launches one block per token.
    ///
    /// For the test that checks the two launch shapes agree bit for bit.
    pub fn set_combine_row_min_tokens(&mut self, tokens: usize) {
        self.combine_row_min_tokens = tokens;
    }

    /// The geometry this block was compiled for.
    pub fn geometry(&self) -> MoeGeometry {
        self.geometry
    }

    /// The RMS epsilon in use.
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// `attn_post_norm-N`: the post-mixer RMSNorm output, `[max_tokens][hidden]`.
    ///
    /// Not written by a layer with no norm of its own (`qwen4exp`), which
    /// reads its input in place.
    pub fn normed(&self) -> &CudaSlice<f32> {
        &self.normed
    }

    /// Router logits over all experts, `[max_tokens][num_experts]`.
    ///
    /// Not captured in the golden — `ffn_moe_logits` is named inside
    /// `build_moe_ffn` and the capture's filter list does not cover it — so
    /// this exists for diagnosis, not for a direct comparison.
    pub fn router_logits(&self) -> &CudaSlice<f32> {
        &self.logits
    }

    /// `ffn_moe_out-N`: the routed experts' weighted sum, before the shared
    /// expert.
    pub fn routed(&self) -> &CudaSlice<f32> {
        &self.routed
    }

    /// The shared expert's output **before** its sigmoid gate is applied.
    ///
    /// Not a graph node in llama.cpp's capture; exposed because the gate can
    /// then be recovered from the golden as
    /// `(ffn_out - ffn_moe_out) / shared_ungated`, which is how
    /// `tests/moe_block.rs` measures the gate's form instead of assuming it.
    pub fn shared_ungated(&self) -> &CudaSlice<f32> {
        &self.shexp
    }

    /// `sigmoid(ffn_gate_inp_shexp . normed)`, one scalar per token.
    pub fn shared_gate(&self) -> &CudaSlice<f32> {
        &self.gate
    }

    /// The MoE dispatch buffers, for inspecting the routing decision.
    pub fn buffers(&self) -> &MoeBuffers {
        &self.buffers
    }

    /// Where a caller whose input needs no norm writes it in fp16 as well,
    /// before [`Self::forward`] over it ([`MoeBuffers::stage_input`]).
    pub fn stage_input(&mut self) -> Option<&mut CudaSlice<u16>> {
        self.buffers.stage_input()
    }

    /// Take back a [`Self::stage_input`] no forward has read.
    pub fn unstage_input(&mut self) {
        self.buffers.unstage_input();
    }

    /// Publish this pass's token count into the device scalar the MoE kernels
    /// gate on, ahead of the pass.
    ///
    /// Idempotent, and the reason it is public: the write reads host memory,
    /// and a CUDA graph capture may not contain a copy from a pageable host
    /// pointer. `Forward::publish_inputs` calls this before capturing so that
    /// the call inside [`Self::forward`] has nothing left to do.
    pub fn publish_tokens(
        &mut self,
        stream: &Arc<CudaStream>,
        tokens: usize,
    ) -> Result<(), MoeBlockError> {
        self.moe
            .set_valid_tokens(stream, &mut self.buffers, tokens)?;
        Ok(())
    }

    /// Run the whole block over `tokens` tokens.
    ///
    /// `residual` is the mixer output already added back to the block's input
    /// — llama.cpp's `attn_residual-N` — and is both the RMSNorm's input and
    /// the residual the block's output is added to. `ffn_out` receives
    /// `ffn_out-N` and `l_out` receives `l_out-N`; every buffer is
    /// `[max_tokens][hidden]`.
    ///
    /// Rows past `tokens` are never written, which is checkable: a kernel that
    /// ran on a stale slot would leave a plausible value where the caller left
    /// a zero.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &MoeLayerWeights,
        residual: &CudaSlice<f32>,
        tokens: usize,
        ffn_out: &mut CudaSlice<f32>,
        l_out: &mut CudaSlice<f32>,
    ) -> Result<(), MoeBlockError> {
        let g = self.geometry;
        if tokens > g.max_tokens {
            return Err(MoeBlockError::TooManyTokens {
                tokens,
                max_tokens: g.max_tokens,
            });
        }
        let n = g.max_tokens * g.hidden;
        check_len("residual", n, residual.len())?;
        check_len("ffn_out", n, ffn_out.len())?;
        check_len("l_out", n, l_out.len())?;

        // A no-op after the first call at this shape — see
        // `MoeKernels::set_valid_tokens`. The forward path keeps the call so
        // a caller that never reaches `publish_tokens` is still correct.
        self.publish_tokens(stream, tokens)?;

        // 1. post-mixer RMSNorm. Every row of the buffer is normalized, not
        //    just the live ones, so the launch shape is the geometry's: a row
        //    of zeros normalizes to zeros rather than to a NaN, since the
        //    epsilon keeps the divisor positive.
        //    `qwen4exp` has none: the input is the stream mixer's output,
        //    already normalized, and is read where it is. Its `ffn_out` is
        //    what the caller reads; `l_out` is this input plus that, which
        //    that architecture does not use.
        if let Some(post_norm) = &w.post_norm {
            self.layer_ops.rms_norm(
                stream,
                residual,
                post_norm,
                &mut self.normed,
                g.max_tokens,
                g.hidden,
                self.eps,
            )?;
        }

        // 2. router logits, then softmax + top-k + renormalize on the device.
        self.launch_router(stream, &w.router, w.post_norm.is_none().then_some(residual))?;
        let normed: &CudaSlice<f32> = match &w.post_norm {
            Some(_) => &self.normed,
            None => residual,
        };

        self.moe.route_and_dispatch(
            stream,
            &mut self.buffers,
            &self.logits,
            [w.gate_quant, w.up_quant, w.down_quant],
        )?;

        let gate = QuantTensor {
            bytes: &w.gate_exps,
            quant: w.gate_quant,
        };
        let up = QuantTensor {
            bytes: &w.up_exps,
            quant: w.up_quant,
        };
        let down = QuantTensor {
            bytes: &w.down_exps,
            quant: w.down_quant,
        };
        let shared_gate = QuantTensor {
            bytes: &w.shared_gate,
            quant: w.shared_gate_quant,
        };
        let shared_up = QuantTensor {
            bytes: &w.shared_up,
            quant: w.shared_up_quant,
        };
        let shared_down = QuantTensor {
            bytes: &w.shared_down,
            quant: w.shared_down_quant,
        };

        // 4 (before 3). The shared expert's tensor-core path, gated on
        //    **this pass's** token count, not merely on the repacked weights
        //    existing. `Forward::reshape` shares one `Vec<MoeLayerWeights>`
        //    between a wide prefill pass and a one-token decode pass, so a
        //    decode step inherits whatever the prefill upload repacked.
        //    Checking only for the repack sent every decode step down the
        //    six-launch integer path to fill one slot of a 64-token tile, and
        //    cost 57% of decode throughput — 15.39 ms per step became 24.13 —
        //    while `bench_forward`'s n = 1 column, which builds its own
        //    weights and so never repacks, showed nothing wrong.
        let wide_enough = g.max_tokens >= SHARED_MMA_MIN_TOKENS;
        let shared_mma = w
            .shared_int8
            .as_ref()
            .filter(|_| wide_enough && self.moe.tensor_cores_enabled());

        // 3 + 4. At decode width the shared expert's blocks ride the routed
        //    expert's two launches instead of taking two of their own; the
        //    bodies are the same, so the outputs are. Stopping at `partial`
        //    either way: step 5 sums the top-k contributions itself, which
        //    saves a launch per layer.
        let fused = if shared_mma.is_none() {
            self.moe.grouped_forward_partial_with_shared(
                stream,
                &mut self.buffers,
                gate,
                up,
                down,
                shared_gate,
                shared_up,
                shared_down,
                normed,
                &mut self.shexp,
            )?
        } else {
            false
        };
        if !fused {
            self.moe
                .grouped_forward_partial(stream, &mut self.buffers, gate, up, down, normed)?;

            // The shared expert, ungated — the kernel implements `expert_mlp`
            // and nothing else.
            match shared_mma {
                Some(i8w) => self.moe.shared_expert_mma(
                    stream,
                    &mut self.buffers,
                    i8w,
                    normed,
                    &mut self.shexp,
                )?,
                None => {
                    self.moe.shared_expert(
                        stream,
                        &mut self.buffers,
                        shared_gate,
                        shared_up,
                        shared_down,
                        normed,
                        &mut self.shexp,
                    )?;
                }
            }
        }

        // 5. the routed sum, the shared expert's sigmoid gate, and the
        //    combine that consumes both. One launch: the gate a block needs
        //    is the one that block computes, so that dependency is a barrier
        //    rather than a kernel boundary, and the routed sum is a
        //    fused multiply-add per element the combine was going to read
        //    anyway. Still `block_reduce_sum`, so it still needs one float
        //    per warp.
        // At decode width the row is split over `gridDim.y` blocks, because
        // this kernel reads `top_k * hidden` floats per token and one block
        // per token would put 64 KiB of that on one of the card's 72 SMs. At
        // prefill width one block walks the row: there are already more
        // blocks than SMs, and the split only repeats the gate.
        // `COMBINE_THREADS` is `MOE_GATE_LANES`, which is what keeps the
        // gate's reduction the shape `tests/forward_pass.rs` gated on.
        let row_blocks = if g.max_tokens >= self.combine_row_min_tokens {
            1
        } else {
            (g.hidden as u32).div_ceil(COMBINE_THREADS)
        };
        let cfg = LaunchDims {
            grid_dim: (g.max_tokens as u32, row_blocks, 1),
            block_dim: (COMBINE_THREADS, 1, 1),
            shared_mem_bytes: ((COMBINE_THREADS as usize).div_ceil(32) * size_of::<f32>()) as u32,
        };
        let top_k_i32 = g.experts_per_token as i32;
        let hidden_i32 = g.hidden as i32;
        let mut builder = Cuda::launch(stream, &self.combine_fn);
        builder
            .arg(&w.shared_gate_inp)
            .arg(normed)
            .arg(self.buffers.partial())
            .arg(&self.shexp)
            .arg(residual)
            .arg(self.buffers.valid_tokens())
            .arg(&top_k_i32)
            .arg(&hidden_i32)
            .arg(&mut self.gate)
            .arg(&mut self.routed)
            .arg(ffn_out)
            .arg(l_out);
        // SAFETY: one block per token slot, gated on the device
        // `valid_tokens`. `w.shared_gate_inp` holds `hidden` floats and
        // `gate` holds `max_tokens`; all five `[max_tokens][hidden]` buffers
        // were length-checked above and both in-row loops are bounded by
        // `hidden`.
        unsafe { builder.launch(cfg) }?;

        Ok(())
    }
}

pub(crate) fn check_len(
    what: &'static str,
    expected: usize,
    found: usize,
) -> Result<(), MoeBlockError> {
    if found == expected {
        Ok(())
    } else {
        Err(MoeBlockError::BufferLength {
            what,
            expected,
            found,
        })
    }
}
