//! The block: its kernels, its buffers, and the pass.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hgemm::HgemmKernels;
use llmcuda_cuda::kernels::layer_ops::LayerOpsKernels;
use llmcuda_cuda::kernels::moe::{MoeBuffers, MoeGeometry, MoeKernels, QuantTensor};
use llmcuda_model::config::ModelConfig;

use super::half::{HalfGemm, dense_half_gemm};
use super::split::{SPLIT_GEMV_MAX_TOKENS, SplitGemv, split_entry_for};
use super::weights::{DenseFfnLayerWeights, DenseFfnMatrices};
use crate::models::qwen35moe::block::moe::{MoeBlockError, check_len};

/// Threads per block for the residual add.
const THREADS: u32 = 256;

/// The one operation the dense block needs that no landed kernel provides.
///
/// [`LayerOpsKernels::add`] would compute the same sum, but over the whole
/// buffer: it takes an element count from the host and knows nothing about
/// which token slots are live. Writing `l_out` on a slot the pass never
/// filled would put a plausible value where the caller left a zero, which is
/// exactly the thing `tests/forward_pass.rs` checks for. So the token bound
/// comes from the same `valid_tokens` device scalar the MoE kernels gate on,
/// and the launch shape comes from the geometry — AGENTS.md rule 5.
pub(super) const GLUE_SRC: &str = include_str!("dense_ffn_glue.cu");

/// The dense feed-forward block, compiled and sized for one fixed geometry.
pub struct DenseFfnBlock {
    moe: MoeKernels,
    layer_ops: LayerOpsKernels,
    add_residual_fn: CudaFunction,
    pub(super) buffers: MoeBuffers,
    normed: CudaSlice<f32>,
    /// The narrow-batch path, when this pass shape is narrow enough to want
    /// it. `None` on a prefill shape, where `shared_expert_mma` is the right
    /// kernel and these buffers would be hundreds of megabytes.
    pub(super) split: Option<SplitGemv>,
    /// The prefill path on the fp16 tensor cores; `None` on a narrow shape,
    /// or when [`dense_half_gemm`] says the integer path. Boxed, so its
    /// kernel handles do not size every `FfnBlock` variant.
    pub(super) half: Option<Box<HalfGemm>>,
    pub(super) geometry: MoeGeometry,
    eps: f32,
}

impl DenseFfnBlock {
    /// The dense FFN geometry implied by `config`, for `max_tokens` per step.
    ///
    /// Returns `None` for a model whose layers carry a routed MoE block
    /// instead; the caller picks the block type from the same
    /// [`ModelConfig::ffn`] this reads.
    ///
    /// `num_experts` and `experts_per_token` are one because
    /// [`MoeGeometry`] describes the *shared* path too and its validation
    /// rejects zero — no routed launch ever sees these buffers, and
    /// [`MoeKernels::shared_only_buffers`](llmcuda_cuda::kernels::moe::MoeKernels::shared_only_buffers)
    /// is what makes that structural rather than a convention.
    pub fn geometry_for(
        config: &ModelConfig,
        block_size: usize,
        max_tokens: usize,
    ) -> Option<MoeGeometry> {
        let d = config.dense_ffn()?;
        Some(MoeGeometry {
            num_experts: 1,
            experts_per_token: 1,
            hidden: config.hidden_size as usize,
            intermediate: d.intermediate as usize,
            block_size,
            max_tokens,
        })
    }

    /// Compile every kernel the block needs and allocate every buffer, once.
    ///
    /// `mma` must match the `repack_int8` the weights were uploaded with: it
    /// is what decides whether the four integer staging arrays — 613 MiB at
    /// this model's width and a 2,048-token prefill — are allocated at all.
    /// A tensor-core-width block takes the fp16 GEMM unless
    /// `LLMCUDA_HALF_GEMM=0` (see [`crate::models::qwen35moe::block::half::enabled_for`]).
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        geometry: MoeGeometry,
        eps: f32,
        mma: bool,
    ) -> Result<Self, MoeBlockError> {
        Self::with_prefill_path(ctx, stream, geometry, eps, mma, dense_half_gemm())
    }

    /// [`Self::new`] with the tensor-core-width path chosen by the caller:
    /// `half` takes the fp16 GEMM, otherwise the int8 one. Ignored below that
    /// width, and without `mma`. For a test that must gate both paths in one
    /// process rather than one per environment.
    pub fn with_prefill_path(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        geometry: MoeGeometry,
        eps: f32,
        mma: bool,
        half: bool,
    ) -> Result<Self, MoeBlockError> {
        let moe = MoeKernels::new(ctx, geometry)?;
        let layer_ops = LayerOpsKernels::new(ctx)?;
        let ptx =
            Cuda::compile(ctx, GLUE_SRC, "dense_ffn_block").map_err(MoeBlockError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let rust = llmcuda_cuda::kernels::load_rust_kernels(ctx)?;
        // Exactly one of the two int8 paths is provisioned, by width. The
        // GEMV's scratch is small enough to be unconditional; the tensor-core
        // staging arrays are not.
        let narrow = mma && geometry.max_tokens <= SPLIT_GEMV_MAX_TOKENS;
        let half = mma && !narrow && half;
        let buffers = moe.shared_only_buffers(stream, mma && !narrow && !half)?;
        let half = if half {
            let n = geometry.max_tokens * geometry.intermediate;
            let mut kernels = HgemmKernels::new(ctx)?;
            if HgemmKernels::library_requested() {
                kernels.enable_library(
                    stream,
                    crate::models::qwen35moe::block::half::library_chunk(),
                )?;
            }
            let (t, h, i) = (geometry.max_tokens, geometry.hidden, geometry.intermediate);
            let ws = kernels
                .workspace_elems(t, i, h)
                .max(kernels.workspace_elems(t, h, i));
            Some(Box::new(HalfGemm {
                workspace: if ws > 0 {
                    Some(Cuda::alloc_zeros::<f32>(stream, ws)?)
                } else {
                    None
                },
                kernels,
                rms_norm_narrow: Cuda::kernel(&rust, "dense_rms_norm_narrow")?,
                swiglu_narrow: Cuda::kernel(&rust, "dense_swiglu_narrow")?,
                gate_out: Cuda::alloc_zeros::<f32>(stream, n)?,
                up_out: Cuda::alloc_zeros::<f32>(stream, n)?,
                normed_h: Cuda::alloc_zeros::<u16>(stream, geometry.max_tokens * geometry.hidden)?,
                activated_h: Cuda::alloc_zeros::<u16>(stream, n)?,
            }))
        } else {
            None
        };

        let split = if narrow {
            let n = geometry.max_tokens * geometry.intermediate;
            let (tile_tokens, rows_per_warp) = split_entry_for(geometry.max_tokens);
            let tokens = geometry.max_tokens;
            Some(SplitGemv {
                tile: Cuda::kernel(
                    &module,
                    &format!("dense_proj_split_t{tile_tokens}_r{rows_per_warp}"),
                )?,
                rows_per_warp,
                rms_norm_narrow: Cuda::kernel(&rust, "dense_rms_norm_narrow")?,
                swiglu_narrow: Cuda::kernel(&rust, "dense_swiglu_narrow")?,
                gate_out: Cuda::alloc_zeros::<f32>(stream, n)?,
                up_out: Cuda::alloc_zeros::<f32>(stream, n)?,
                normed_h: Cuda::alloc_zeros::<u16>(stream, tokens * geometry.hidden)?,
                activated_h: Cuda::alloc_zeros::<u16>(stream, n)?,
                pad_f32: Cuda::alloc_zeros::<f32>(stream, 1)?,
                pad_f32_out: Cuda::alloc_zeros::<f32>(stream, 1)?,
            })
        } else {
            None
        };

        Ok(Self {
            add_residual_fn: Cuda::kernel(&rust, "dense_ffn_add_residual")?,
            moe,
            layer_ops,
            buffers,
            normed: Cuda::alloc_zeros::<f32>(stream, geometry.max_tokens * geometry.hidden)?,
            split,
            half,
            geometry,
            eps,
        })
    }

    /// Force the FFN GEMMs back onto their fp32 kernels.
    pub fn disable_tensor_cores(&mut self) {
        self.moe.disable_tensor_cores();
    }

    /// Whether the FFN GEMMs will take the integer tensor-core path.
    pub fn tensor_cores_enabled(&self) -> bool {
        self.moe.tensor_cores_enabled()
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
    pub fn normed(&self) -> &CudaSlice<f32> {
        &self.normed
    }

    /// The buffers this block gates on, for inspection.
    pub fn buffers(&self) -> &MoeBuffers {
        &self.buffers
    }

    /// Publish this pass's token count into the device scalar the kernels
    /// gate on, ahead of the pass. See [`crate::models::qwen35moe::block::moe::MoeBlock::publish_tokens`].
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
    /// `ffn_out-N` and `l_out` receives `post_ffn-N`; every buffer is
    /// `[max_tokens][hidden]`.
    pub fn forward(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &DenseFfnLayerWeights,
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

        self.publish_tokens(stream, tokens)?;

        // 1. post-mixer RMSNorm, over every row of the buffer rather than
        //    just the live ones: a row of zeros normalizes to zeros, since
        //    the epsilon keeps the divisor positive.
        //
        //    The split path runs its own copy of that kernel, which emits the
        //    fp16 operand the projections read from the same registers rather
        //    than in a second pass over the row. See `dense_rms_norm_narrow`.
        match (&mut self.split, &mut self.half) {
            (Some(split), _) => dense_rms_norm(
                stream,
                &split.rms_norm_narrow,
                residual,
                &w.post_norm,
                &mut self.normed,
                &mut split.normed_h,
                g.max_tokens,
                g.hidden,
                self.eps,
            )?,
            (None, Some(half)) => dense_rms_norm(
                stream,
                &half.rms_norm_narrow,
                residual,
                &w.post_norm,
                &mut self.normed,
                &mut half.normed_h,
                g.max_tokens,
                g.hidden,
                self.eps,
            )?,
            (None, None) => self.layer_ops.rms_norm(
                stream,
                residual,
                &w.post_norm,
                &mut self.normed,
                g.max_tokens,
                g.hidden,
                self.eps,
            )?,
        }

        // 2. the MLP. There is no width gate here, and that is the difference
        //    from `MoeBlock::forward`. There, the weights are resident in
        //    *both* forms, so a one-token decode step can and should take the
        //    two-launch fp32 path rather than the six-launch integer one to
        //    fill one slot of a 64-token tile. Here they are resident in
        //    exactly one form — see `DENSE_REPACK_INT8` — so the residency
        //    picks the kernel, not the token count.
        match &w.matrices {
            DenseFfnMatrices::Int8(i8w) => {
                if !self.moe.tensor_cores_enabled() {
                    return Err(MoeBlockError::Int8WeightsWithoutTensorCores { layer: w.layer });
                }
                if self.split.is_some() {
                    // The down projection's epilogue writes `l_out`, so this
                    // path skips the residual-add launch below.
                    self.mlp_split_gemv(stream, i8w, residual, ffn_out, l_out)?;
                    return Ok(());
                } else if let Some(half) = self.half.as_mut() {
                    half.mlp(stream, i8w, g, tokens, ffn_out)?;
                } else {
                    self.moe.shared_expert_mma(
                        stream,
                        &mut self.buffers,
                        i8w,
                        &self.normed,
                        ffn_out,
                    )?;
                }
            }
            DenseFfnMatrices::Quantized {
                gate,
                up,
                down,
                gate_quant,
                up_quant,
                down_quant,
            } => self.moe.shared_expert(
                stream,
                &mut self.buffers,
                QuantTensor {
                    bytes: gate,
                    quant: *gate_quant,
                },
                QuantTensor {
                    bytes: up,
                    quant: *up_quant,
                },
                QuantTensor {
                    bytes: down,
                    quant: *down_quant,
                },
                &self.normed,
                ffn_out,
            )?,
        }

        // 3. the residual add, for the tensor-core path only -- the split
        //    GEMV's down projection does it in its own epilogue and returned
        //    above. `ffn_out-N` survives as its own waypoint either way,
        //    which is what the oracle comparison hangs on; what the fused
        //    form removes is a launch, not a buffer.
        let hidden_i32 = g.hidden as i32;
        let cfg = LaunchDims {
            grid_dim: (g.max_tokens as u32, (g.hidden as u32).div_ceil(THREADS), 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.add_residual_fn);
        builder
            .arg(&*ffn_out)
            .arg(residual)
            .arg(self.buffers.valid_tokens())
            .arg(&hidden_i32)
            .arg(l_out);
        // SAFETY: one block per token slot, gated on the device
        // `valid_tokens`. All three `[max_tokens][hidden]` buffers were
        // length-checked above and the in-row loop is bounded by `hidden`.
        unsafe { builder.launch(cfg) }?;

        Ok(())
    }
}

/// The block's own post-mixer RMSNorm: `normed` and `normed_h` in one pass.
///
/// Launch shape and shared memory are [`LayerOpsKernels::rms_norm`]'s,
/// because the kernel body is — one block a row, a block as wide as the row
/// rounded up to a warp and capped at 1,024, one float of scratch a warp.
#[allow(clippy::too_many_arguments)]
fn dense_rms_norm(
    stream: &Arc<CudaStream>,
    f: &CudaFunction,
    x: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    out_h: &mut CudaSlice<u16>,
    rows: usize,
    width: usize,
    eps: f32,
) -> Result<(), MoeBlockError> {
    check_len("dense_rms_norm x", rows * width, x.len())?;
    check_len("dense_rms_norm weight", width, weight.len())?;
    check_len("dense_rms_norm out", rows * width, out.len())?;
    check_len("dense_rms_norm out_h", rows * width, out_h.len())?;

    let block = width.next_multiple_of(32).clamp(32, 1024);
    let cfg = LaunchDims {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (block as u32, 1, 1),
        // One float per warp, which is the most `dense_block_reduce_sum`
        // stores.
        shared_mem_bytes: (block.div_ceil(32) * size_of::<f32>()) as u32,
    };
    let width_i32 = width as i32;
    let mut builder = Cuda::launch(stream, f);
    builder
        .arg(x)
        .arg(weight)
        .arg(&mut *out)
        .arg(&mut *out_h)
        .arg(&width_i32)
        .arg(&eps);
    // SAFETY: one block per row over buffers of `rows * width`, checked
    // above, with the in-row loop bounded by `width`, so every thread's
    // `blockIdx.x * width + j` is in range. `weight` is indexed by `j <
    // width` and holds that many floats. Shared memory covers one float per
    // warp, which is all the reduction writes.
    unsafe { builder.launch(cfg) }?;
    Ok(())
}

/// `act_h = (half)(silu(gate) * up)` in one launch.
pub(super) fn swiglu_narrow(
    stream: &Arc<CudaStream>,
    f: &CudaFunction,
    gate: &CudaSlice<f32>,
    up: &CudaSlice<f32>,
    act_h: &mut CudaSlice<u16>,
    elements: usize,
) -> Result<(), MoeBlockError> {
    let n = elements as i32;
    let cfg = LaunchDims {
        grid_dim: ((elements as u32).div_ceil(THREADS), 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut builder = Cuda::launch(stream, f);
    builder.arg(gate).arg(up).arg(&mut *act_h).arg(&n);
    // SAFETY: one thread per element over a grid that covers `elements` and
    // returns above it; all three buffers are that long by the caller's
    // geometry.
    unsafe { builder.launch(cfg) }?;
    Ok(())
}

/// The five pointers and the selector a projection's epilogue needs.
///
/// Every pointer is passed on every launch, because the kernel's selector is
/// what decides which are read and cudarc has no null device pointer to pass
/// for the rest. The unused ones are handed the block's one-element pads,
/// which exist for exactly this and are never dereferenced.
pub(super) struct EpilogueArgs<'a> {
    pub(super) kind: i32,
    pub(super) residual: &'a CudaSlice<f32>,
    pub(super) summed: &'a mut CudaSlice<f32>,
    pub(super) valid_tokens: &'a CudaSlice<i32>,
}
