//! The block: its kernels, its scratch, and what its caller can ask of it.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::gdn::{GdnKernels, GdnScratch};
use llmcuda_cuda::kernels::gdn_chunked::{GdnChunkedKernels, GdnChunkedScratch};
use llmcuda_cuda::kernels::layer_ops::LayerOpsKernels;
use llmcuda_cuda::kernels::mma::MmaKernels;
use llmcuda_cuda::kernels::qwen4_wide::Qwen4WideKernels;

use super::error::GdnBlockError;
use super::scratch::Scratch;
use super::state::{GdnGeometry, GdnState, GdnTrace};
use super::weights::{GateFormat, GateProjection, GdnLayerWeights};

/// Threads per block for the elementwise kernels.
const ELEMENTWISE_BLOCK: u32 = 256;

/// The block's CUDA source: one translation unit, cut at its kernel
/// families — the scalar projections, the K-quant and bf16 ones, the
/// token-tiled ones, the gates, and the split-layout projections.
///
/// `pub(crate)` for one reason: [`crate::models::qwen35moe::block::dense_ffn`] carries a copy of
/// the split-layout projection GEMV's template body, deliberately rather than
/// sharing the translation unit, and
/// `the_split_gemv_weight_traversal_matches_the_gdn_blocks` is what keeps the
/// two copies' weight traversal from drifting. That test has to be able to
/// read this string.
pub(crate) const GDN_BLOCK_SRC: &str = concat!(
    include_str!("proj.cuh"),
    include_str!("proj_k.cuh"),
    include_str!("proj_tiled.cuh"),
    include_str!("gates.cuh"),
    include_str!("split.cuh"),
);

/// Which form of the delta rule a call used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    /// One token, one state update — the decode path.
    Recurrent,
    /// A whole sequence, `chunk_len` tokens per triangular solve.
    Chunked,
}

/// The Gated DeltaNet block.
///
/// One instance serves every Gated DeltaNet layer: the kernels are compiled
/// once and the per-layer weights travel as an argument, because the geometry
/// is identical across all 30 of them and 30 NVRTC compiles at startup would
/// be 30 driver round-trips for the same PTX.
pub struct GdnBlock {
    /// Integer tensor cores for the Q8_0 projections at prefill shapes.
    pub(super) mma: MmaKernels,
    /// Quantized activations and their scales, reused every projection.
    pub(super) xq: Option<(CudaSlice<i8>, CudaSlice<f32>)>,
    /// The fp16 tensor-core path for the same projections, when enabled; it
    /// replaces `xq` and `mma` at prefill widths. See [`crate::models::qwen35moe::block::half`].
    pub(super) half: Option<crate::models::qwen35moe::block::half::HalfStage>,
    pub(super) layer_ops: LayerOpsKernels,
    pub(super) recurrent: GdnKernels,
    pub(super) chunked: GdnChunkedKernels,
    /// Whether a batched prefill folds the convolution, SiLU, split and q/k
    /// normalization into `gdn_scan_prelude`. See [`Self::set_fused_prelude`].
    pub(super) fused_prelude: bool,
    /// Keep every width off the integer tensor cores; see
    /// [`Self::disable_tensor_cores`].
    pub(super) no_tensor_cores: bool,
    /// Whether the output norm quantizes for the output projection itself at
    /// tensor-core width. See [`Self::set_fused_tail`].
    pub(super) fused_tail: bool,
    pub(super) recurrent_scratch: GdnScratch,
    pub(super) chunked_scratch: GdnChunkedScratch,
    pub(super) proj_q8_0: CudaFunction,
    pub(super) proj_tiled: [CudaFunction; 4],
    /// The split-layout projection family, one entry per `SPLIT_TILES` width,
    /// paired with its fused-residual form.
    pub(super) proj_split: [CudaFunction; 6],
    pub(super) proj_split_add: [CudaFunction; 6],
    /// `gdn_proj_split_pair_*`: the `qkv` and `gate` projections under one
    /// grid, same widths.
    pub(super) proj_split_pair: [CudaFunction; 6],
    pub(super) proj_f32: CudaFunction,
    /// `gdn_proj_qgeneric_*`, indexed by [`ProjQuant::index`].
    pub(super) proj_quant: [CudaFunction; 7],
    /// Coalesced, token-tiled K-quant and bf16 projections (`QUANT_TILES`).
    pub(super) proj_q6_k_tiled: [CudaFunction; 5],
    /// The staged Q6_K family, for a `k_dim` that is a multiple of
    /// [`Q6K_STAGE_ELEMENTS`]; same token tiles, rows per warp in
    /// [`Q6K_STAGED_ROWS`].
    pub(super) proj_q6_k_staged: [CudaFunction; 5],
    pub(super) proj_q4_k_tiled: [CudaFunction; 5],
    pub(super) proj_q5_k_tiled: [CudaFunction; 5],
    pub(super) proj_bf16_tiled: [CudaFunction; 5],
    pub(super) alpha_beta_gates: CudaFunction,
    pub(super) alpha_beta_gates_t1: CudaFunction,
    norm_alpha_beta_gates: CudaFunction,
    pub(super) alpha_beta_gates_q8: CudaFunction,
    pub(super) alpha_beta_gates_q8_t1: CudaFunction,
    pub(super) alpha_beta_gates_q6k: CudaFunction,
    pub(super) alpha_beta_gates_q6k_t1: CudaFunction,
    pub(super) alpha_beta_gates_bf16: CudaFunction,
    pub(super) alpha_beta_gates_bf16_t1: CudaFunction,
    pub(super) silu: CudaFunction,
    pub(super) split: CudaFunction,
    pub(super) silu_split: CudaFunction,
    pub(super) conv_silu_split_step_batch: CudaFunction,
    pub(super) gates: CudaFunction,
    pub(super) scratch: Option<Scratch>,
    pub(super) mixer: Mixer,
    pub(super) geometry: GdnGeometry,
    /// The sigmoid output gate's kernel, when the geometry asks for it.
    pub(super) sigmoid_tail: Option<llmcuda_cuda::kernels::qwen4::Qwen4Kernels>,
    /// Its tail as the output projection's fp16 operand, in one launch, where
    /// the fp16 path serves that projection ([`Self::enable_half_gemm`]).
    pub(super) sigmoid_half: Option<Qwen4WideKernels>,
    /// Whether a forward writes `out`. See [`Self::set_residual_sum`].
    pub(super) residual_sum: bool,
    /// Whether the next forward finds its input staged. See
    /// [`Self::set_input_staged`].
    pub(super) input_staged: bool,
}

impl GdnBlock {
    /// Normalize the input into `s.normed`, for a layer that has a norm,
    /// returning whether its gate consumer also ran.
    pub(super) fn normalize_input(
        &self,
        stream: &Arc<CudaStream>,
        hidden: &CudaSlice<f32>,
        w: &GdnLayerWeights,
        s: &mut Scratch,
        tokens: usize,
    ) -> Result<bool, GdnBlockError> {
        let g = self.geometry;
        let Some(input_norm) = &w.input_norm else {
            // `qwen4exp`: the stream mixer already normalized this input,
            // and what follows reads it where it is (`GdnLayerWeights::normed`).
            return Ok(false);
        };
        let fused = g.hidden == 2048
            && g.value_heads == 32
            && (1..=3).contains(&tokens)
            && w.alpha.format() == GateFormat::F32
            && w.beta.format() == GateFormat::F32;
        if !fused {
            self.layer_ops.rms_norm(
                stream,
                hidden,
                input_norm,
                &mut s.normed,
                tokens,
                g.hidden,
                g.rms_eps,
            )?;
            return Ok(false);
        }
        let (GateProjection::F32(wa), GateProjection::F32(wb)) = (&w.alpha, &w.beta) else {
            unreachable!("the fused consumer requires F32 weights");
        };
        let n = tokens * g.value_heads;
        check_len("norm gates input", tokens * g.hidden, hidden.len())?;
        check_len("norm gates norm weight", g.hidden, input_norm.len())?;
        check_len(
            "norm gates alpha weight",
            g.hidden * g.value_heads,
            wa.len(),
        )?;
        check_len("norm gates beta weight", g.hidden * g.value_heads, wb.len())?;
        check_len("norm gates dt bias", g.value_heads, w.dt_bias.len())?;
        check_len("norm gates decay weight", g.value_heads, w.a.len())?;
        check_len("norm gates normed", tokens * g.hidden, s.normed.len())?;
        check_len("norm gates alpha", n, s.alpha.len())?;
        check_len("norm gates beta raw", n, s.beta_raw.len())?;
        check_len("norm gates softplus", n, s.a_softplus.len())?;
        check_len("norm gates log decay", n, s.log_decay.len())?;
        check_len("norm gates beta", n, s.beta.len())?;
        let cfg = LaunchDims {
            grid_dim: (g.value_heads as u32, tokens as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: ((g.hidden + 32) * size_of::<f32>()) as u32,
        };
        let (k, h, t) = (g.hidden as i32, g.value_heads as i32, tokens as i32);
        let mut builder = Cuda::launch(stream, &self.norm_alpha_beta_gates);
        builder
            .arg(wa)
            .arg(wb)
            .arg(hidden)
            .arg(&w.dt_bias)
            .arg(&w.a)
            .arg(&mut s.alpha)
            .arg(&mut s.beta_raw)
            .arg(&mut s.a_softplus)
            .arg(&mut s.log_decay)
            .arg(&mut s.beta)
            .arg(&k)
            .arg(&h)
            .arg(&t)
            .arg(input_norm)
            .arg(&mut s.normed)
            .arg(&g.rms_eps);
        // SAFETY: all inputs and outputs were checked against the target
        // geometry. Each block owns one (head, token), only head zero writes
        // normed, and the shared arena holds one input row plus 32 partials.
        unsafe { builder.launch(cfg) }?;
        Ok(true)
    }

    /// Compile every kernel this block needs, for `geometry`.
    ///
    /// Both mixer kernels get the model's real `qk_heads` (16), so they apply
    /// `qk_head = h % qk_heads` themselves over a narrow q and k. See the
    /// module docs.
    pub fn new(ctx: &Arc<CudaContext>, geometry: GdnGeometry) -> Result<Self, GdnBlockError> {
        let stream = Cuda::default_stream(ctx);

        let layer_ops = LayerOpsKernels::new(ctx)?;
        let recurrent = GdnKernels::new(
            ctx,
            geometry.head_dim,
            geometry.value_heads,
            geometry.qk_heads,
        )?;
        let mut chunked = GdnChunkedKernels::new(
            ctx,
            geometry.head_dim,
            geometry.value_heads,
            geometry.qk_heads,
            geometry.chunk_len,
        )?;
        chunked.set_scan_fold(env_enabled("LLMCUDA_GDN_SCAN_FOLD"));
        let recurrent_scratch = recurrent.scratch(&stream)?;
        let chunked_scratch = chunked.scratch(&stream, geometry.max_tokens)?;

        let ptx = Cuda::compile(ctx, GDN_BLOCK_SRC, "gdn_block").map_err(GdnBlockError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let rust = llmcuda_cuda::kernels::load_rust_kernels(ctx)?;

        Ok(Self {
            layer_ops,
            recurrent,
            chunked,
            fused_prelude: env_enabled("LLMCUDA_GDN_PRELUDE"),
            no_tensor_cores: false,
            fused_tail: env_enabled("LLMCUDA_GDN_TAIL"),
            recurrent_scratch,
            chunked_scratch,
            proj_q8_0: Cuda::kernel(&module, "gdn_proj_q8_0")?,
            proj_tiled: [
                Cuda::kernel(&module, "gdn_proj_q8_0_t2")?,
                Cuda::kernel(&module, "gdn_proj_q8_0_t4")?,
                Cuda::kernel(&module, "gdn_proj_q8_0_t8")?,
                Cuda::kernel(&module, "gdn_proj_q8_0_t16")?,
            ],
            proj_split: [
                Cuda::kernel(&module, "gdn_proj_split_t1")?,
                Cuda::kernel(&module, "gdn_proj_split_t2")?,
                Cuda::kernel(&module, "gdn_proj_split_t3")?,
                Cuda::kernel(&module, "gdn_proj_split_t4")?,
                Cuda::kernel(&module, "gdn_proj_split_t8")?,
                Cuda::kernel(&module, "gdn_proj_split_t16")?,
            ],
            proj_split_add: [
                Cuda::kernel(&module, "gdn_proj_split_t1_add")?,
                Cuda::kernel(&module, "gdn_proj_split_t2_add")?,
                Cuda::kernel(&module, "gdn_proj_split_t3_add")?,
                Cuda::kernel(&module, "gdn_proj_split_t4_add")?,
                Cuda::kernel(&module, "gdn_proj_split_t8_add")?,
                Cuda::kernel(&module, "gdn_proj_split_t16_add")?,
            ],
            proj_split_pair: [
                Cuda::kernel(&module, "gdn_proj_split_pair_t1")?,
                Cuda::kernel(&module, "gdn_proj_split_pair_t2")?,
                Cuda::kernel(&module, "gdn_proj_split_pair_t3")?,
                Cuda::kernel(&module, "gdn_proj_split_pair_t4")?,
                Cuda::kernel(&module, "gdn_proj_split_pair_t8")?,
                Cuda::kernel(&module, "gdn_proj_split_pair_t16")?,
            ],
            proj_f32: Cuda::kernel(&rust, "gdn_proj_f32")?,
            proj_quant: [
                Cuda::kernel(&module, "gdn_proj_qgeneric_q8_0")?,
                Cuda::kernel(&module, "gdn_proj_qgeneric_q4_0")?,
                Cuda::kernel(&module, "gdn_proj_qgeneric_q6_k")?,
                Cuda::kernel(&module, "gdn_proj_qgeneric_q4_k")?,
                Cuda::kernel(&module, "gdn_proj_qgeneric_q5_k")?,
                Cuda::kernel(&module, "gdn_proj_qgeneric_f16")?,
                Cuda::kernel(&module, "gdn_proj_qgeneric_bf16")?,
            ],
            proj_q6_k_tiled: [
                Cuda::kernel(&module, "gdn_proj_q6_k_t1")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_t2")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_t3")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_t4")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_t8")?,
            ],
            proj_q6_k_staged: [
                Cuda::kernel(&module, "gdn_proj_q6_k_staged_t1")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_staged_t2")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_staged_t3")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_staged_t4")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_staged_t8")?,
            ],
            proj_q4_k_tiled: [
                Cuda::kernel(&module, "gdn_proj_q4_k_t1")?,
                Cuda::kernel(&module, "gdn_proj_q4_k_t2")?,
                Cuda::kernel(&module, "gdn_proj_q4_k_t3")?,
                Cuda::kernel(&module, "gdn_proj_q4_k_t4")?,
                Cuda::kernel(&module, "gdn_proj_q4_k_t8")?,
            ],
            proj_q5_k_tiled: [
                Cuda::kernel(&module, "gdn_proj_q5_k_t1")?,
                Cuda::kernel(&module, "gdn_proj_q5_k_t2")?,
                Cuda::kernel(&module, "gdn_proj_q5_k_t3")?,
                Cuda::kernel(&module, "gdn_proj_q5_k_t4")?,
                Cuda::kernel(&module, "gdn_proj_q5_k_t8")?,
            ],
            proj_bf16_tiled: [
                Cuda::kernel(&module, "gdn_proj_bf16_t1")?,
                Cuda::kernel(&module, "gdn_proj_bf16_t2")?,
                Cuda::kernel(&module, "gdn_proj_bf16_t3")?,
                Cuda::kernel(&module, "gdn_proj_bf16_t4")?,
                Cuda::kernel(&module, "gdn_proj_bf16_t8")?,
            ],
            alpha_beta_gates: Cuda::kernel(&module, "gdn_alpha_beta_gates")?,
            alpha_beta_gates_t1: Cuda::kernel(&module, "gdn_alpha_beta_gates_t1")?,
            norm_alpha_beta_gates: Cuda::kernel(&rust, "gdn_norm_alpha_beta_gates")?,
            alpha_beta_gates_q8: Cuda::kernel(&module, "gdn_alpha_beta_gates_q8")?,
            alpha_beta_gates_q8_t1: Cuda::kernel(&module, "gdn_alpha_beta_gates_q8_t1")?,
            alpha_beta_gates_q6k: Cuda::kernel(&module, "gdn_alpha_beta_gates_q6k")?,
            alpha_beta_gates_q6k_t1: Cuda::kernel(&module, "gdn_alpha_beta_gates_q6k_t1")?,
            alpha_beta_gates_bf16: Cuda::kernel(&module, "gdn_alpha_beta_gates_bf16")?,
            alpha_beta_gates_bf16_t1: Cuda::kernel(&module, "gdn_alpha_beta_gates_bf16_t1")?,
            silu: Cuda::kernel(&rust, "gdn_silu")?,
            split: Cuda::kernel(&rust, "gdn_split_qkv")?,
            silu_split: Cuda::kernel(&rust, "gdn_silu_split_qkv")?,
            conv_silu_split_step_batch: Cuda::kernel(&rust, "gdn_conv_silu_split_step_batch")?,
            gates: Cuda::kernel(&rust, "gdn_gates")?,
            scratch: None,
            mixer: Mixer::Chunked,
            geometry,
            sigmoid_tail: if geometry.sigmoid_gate {
                Some(
                    llmcuda_cuda::kernels::qwen4::Qwen4Kernels::new(ctx)
                        .map_err(GdnBlockError::Qwen4)?,
                )
            } else {
                None
            },
            sigmoid_half: None,
            residual_sum: true,
            input_staged: false,
            mma: MmaKernels::new(ctx).map_err(GdnBlockError::Mma)?,
            xq: None,
            half: None,
        })
    }

    /// Choose whether a batched prefill runs `gdn_scan_prelude` (the
    /// default) or the three launches it replaces. Same bits either way; the
    /// three-launch form is what the fused one is tested against.
    pub fn set_fused_prelude(&mut self, fused: bool) {
        self.fused_prelude = fused;
    }

    /// Choose whether, at tensor-core width, the output norm writes the
    /// output projection's int8 operand directly (the default) or
    /// `final_output` is written as floats and quantized by a second launch.
    /// Same quants either way. With it on, `final_output` is not written at
    /// that width.
    pub fn set_fused_tail(&mut self, fused: bool) {
        self.fused_tail = fused;
    }

    /// Choose whether a forward leaves its input plus its output in `out`
    /// (the default). Off, `out` is not written, for a caller whose residual
    /// is another sum of [`Self::projected`].
    pub fn set_residual_sum(&mut self, sum: bool) {
        self.residual_sum = sum;
    }

    /// Say whether the fp16 staging buffer ([`Self::half_stage_buf_mut`])
    /// already holds the next forward's input, rounded, so that it is not
    /// staged again. For a layer without an input norm.
    pub fn set_input_staged(&mut self, staged: bool) {
        self.input_staged = staged;
    }

    /// Choose between the folded scan kernel (the default) and the unfolded
    /// one. Same bits either way. The fused prelude needs the folded scan and
    /// stands down without it.
    pub fn set_scan_fold(&mut self, fold: bool) {
        self.chunked.set_scan_fold(fold);
    }

    /// The geometry this block was compiled for.
    pub fn geometry(&self) -> GdnGeometry {
        self.geometry
    }

    /// The norm, convolution and activation kernels, for callers that want to
    /// drive one step of the block in isolation.
    pub fn layer_ops(&self) -> &LayerOpsKernels {
        &self.layer_ops
    }

    /// A zeroed convolution cache and recurrent state for one sequence.
    pub fn state(&self, stream: &Arc<CudaStream>) -> Result<GdnState, GdnBlockError> {
        Ok(GdnState {
            conv: Cuda::alloc_zeros::<f32>(stream, self.geometry.conv_state_len())?,
            recurrent: Cuda::alloc_zeros::<f32>(stream, self.geometry.recurrent_state_len())?,
        })
    }

    /// Every intermediate the last [`Self::forward`] produced.
    ///
    /// `None` before the first call, because the scratch is sized on demand.
    ///
    /// With the fused prelude on (the default) a forward of more than one
    /// token does not write `conv_raw`, `conv_silu`, `q` or `k`: those four
    /// then hold whatever an earlier call left. Turn it off with
    /// [`Self::set_fused_prelude`] before a forward whose trace is read.
    /// Likewise `final_output` at tensor-core width under
    /// [`Self::set_fused_tail`].
    /// `linear_attn_out-N` of the last forward: the block's output before
    /// its residual add. What `qwen4exp` reads, since its residual is the
    /// stream combine's to add.
    pub fn projected(&self) -> Option<&CudaSlice<f32>> {
        self.scratch.as_ref().map(|s| &s.projected)
    }

    pub fn trace(&self) -> Option<GdnTrace<'_>> {
        let s = self.scratch.as_ref()?;
        Some(GdnTrace {
            attn_norm: &s.normed,
            qkv_mixed: &s.qkv,
            conv_raw: &s.conv_raw,
            conv_silu: &s.conv_silu,
            q: &s.q,
            k: &s.k,
            v: &s.v,
            z: &s.z,
            alpha: &s.alpha,
            a_softplus: &s.a_softplus,
            log_decay: &s.log_decay,
            beta_raw: &s.beta_raw,
            beta: &s.beta,
            core: &s.core,
            final_output: &s.final_output,
            linear_attn_out: &s.projected,
            mixer: self.mixer,
        })
    }
}

/// A default-on switch: off only when the variable is exactly `0`. Read once,
/// at construction, so `bench_forward`'s `LLMCUDA_BENCH_AB` can build one
/// pass each way.
fn env_enabled(name: &str) -> bool {
    std::env::var(name).as_deref() != Ok("0")
}

/// A fixed grid over a grid-stride loop, so the launch shape does not depend on
/// a host-side length and stays capturable in a CUDA graph (AGENTS.md rule 5).
pub(super) fn elementwise_cfg(n: usize) -> LaunchDims {
    LaunchDims {
        grid_dim: (
            n.div_ceil(ELEMENTWISE_BLOCK as usize).min(1024) as u32,
            1,
            1,
        ),
        block_dim: (ELEMENTWISE_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Rejects a buffer whose length disagrees with the declared geometry.
pub(super) fn check_len(
    what: &'static str,
    expected: usize,
    got: usize,
) -> Result<(), GdnBlockError> {
    if got == expected {
        Ok(())
    } else {
        Err(GdnBlockError::ShapeMismatch {
            what,
            expected,
            got,
        })
    }
}
