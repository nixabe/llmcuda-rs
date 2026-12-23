//! The kernels: norms, rotation, gates, sums.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::error::{LayerOpsError, check_len};
use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream};

/// Largest block the RMSNorm and rotary kernels will launch.
///
/// One thread per head element for the rotary kernel, and the upper bound on
/// the strided reduction for RMSNorm.
pub(super) const MAX_BLOCK: usize = 1024;

/// The shape of the gate tensor [`LayerOpsKernels::sigmoid_gate`] is given.
///
/// Qwen3.6 has two sigmoid gates and they are not the same op. This is an
/// argument rather than an assumption because guessing wrong is not a crash:
/// a broadcast gate read elementwise walks `rows * width` floats off the end
/// of a `rows`-float buffer, and an elementwise gate read per-row applies
/// every token's first gate value to that whole token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateShape {
    /// One gate value per element: `gate` is `[rows][width]`, like `x`.
    ///
    /// The Gated Attention output gate — `attn_gate` in
    /// `src/models/qwen35moe.cpp`, `q_heads * head_dim = 4096` values per
    /// token.
    Elementwise,
    /// One gate value per row, broadcast across that row: `gate` is `[rows]`.
    ///
    /// The MoE shared expert's gate. `ffn_gate_inp_shexp` is a single
    /// `[hidden]` row, so its projection collapses to one scalar per token,
    /// which `build_layer_ffn` multiplies the whole shared-expert output by.
    PerRow,
}

impl GateShape {
    /// How many gate values a `[rows][width]` activation needs in this shape.
    ///
    /// Also the length of the `sig` output, which is the gate's shape rather
    /// than `x`'s.
    pub(super) const fn gate_len(self, rows: usize, width: usize) -> usize {
        match self {
            Self::Elementwise => rows * width,
            Self::PerRow => rows,
        }
    }
}

/// The compiled layer-op kernels.
pub struct LayerOpsKernels {
    rms_norm: CudaFunction,
    rms_norm_swiglu: CudaFunction,
    rms_norm_swiglu_q8: CudaFunction,
    rope: CudaFunction,
    swiglu: CudaFunction,
    sigmoid_gate: CudaFunction,
    add: CudaFunction,
    softplus: CudaFunction,
    pub(super) conv1d: CudaFunction,
    pub(super) conv1d_state: CudaFunction,
    pub(super) conv1d_step: CudaFunction,
    pub(super) conv1d_step_batch: CudaFunction,
}

impl LayerOpsKernels {
    /// Load the layer ops from
    /// [`RUST_KERNELS_PTX`](super::super::RUST_KERNELS_PTX).
    ///
    /// All loading happens before hot-path launches or graph capture.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, LayerOpsError> {
        let rust = super::super::load_rust_kernels(ctx)?;
        Ok(Self {
            rms_norm: Cuda::kernel(&rust, "rms_norm_rows")?,
            rms_norm_swiglu: Cuda::kernel(&rust, "rms_norm_swiglu_rows")?,
            rms_norm_swiglu_q8: Cuda::kernel(&rust, "rms_norm_swiglu_q8_rows")?,
            rope: Cuda::kernel(&rust, "rope_partial")?,
            swiglu: Cuda::kernel(&rust, "swiglu_mul")?,
            sigmoid_gate: Cuda::kernel(&rust, "sigmoid_gate_mul")?,
            add: Cuda::kernel(&rust, "tensor_add")?,
            softplus: Cuda::kernel(&rust, "softplus_elementwise")?,
            conv1d: Cuda::kernel(&rust, "conv1d_causal_depthwise")?,
            conv1d_state: Cuda::kernel(&rust, "conv1d_update_state")?,
            conv1d_step: Cuda::kernel(&rust, "conv1d_step")?,
            conv1d_step_batch: Cuda::kernel(&rust, "conv1d_step_batch")?,
        })
    }

    /// RMSNorm over `[rows][width]`, then `out = silu(gate) * normed`.
    ///
    /// One launch for what `rms_norm` and `swiglu` did in two. The normed
    /// intermediate is still written; see the kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_swiglu(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        normed: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), LayerOpsError> {
        if width == 0 {
            return Err(LayerOpsError::UnsupportedWidth { width });
        }
        let n = rows * width;
        check_len("rms_norm x", n, x.len())?;
        check_len("rms_norm weight", width, weight.len())?;
        check_len("swiglu gate", n, gate.len())?;
        check_len("rms_norm out", n, normed.len())?;
        check_len("swiglu out", n, out.len())?;
        if rows == 0 {
            return Ok(());
        }

        let block = block_for_width(width);
        let cfg = LaunchDims {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: (block.div_ceil(32) * size_of::<f32>()) as u32,
        };
        let width_i32 = width as i32;
        let mut builder = Cuda::launch(stream, &self.rms_norm_swiglu);
        builder
            .arg(x)
            .arg(weight)
            .arg(gate)
            .arg(&mut *normed)
            .arg(&mut *out)
            .arg(&width_i32)
            .arg(&eps);
        // SAFETY: as `rms_norm` below, with `gate` and `out` checked to the
        // same `rows * width` and indexed by the same expression.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`Self::rms_norm_swiglu`] followed by
    /// [`super::super::mma::MmaKernels::quantize_rows`], in one launch that writes
    /// neither float intermediate.
    ///
    /// `q` receives `rows * width` int8 and `scales` one fp32 per 32 of them,
    /// both laid out as the quantizer lays out `[rows * width / k][k]` for
    /// any `k` that is a multiple of `width`: bit-identical to the two-launch
    /// form. Both may be longer than this call fills.
    ///
    /// Returns `Ok(false)` without launching when `width` is not a whole
    /// number of 32-element blocks that fit one thread block, which is the
    /// shape the fusion needs; the caller then runs the two launches.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_swiglu_quantize(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        q: &mut CudaSlice<i8>,
        scales: &mut CudaSlice<f32>,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<bool, LayerOpsError> {
        if width == 0 || !width.is_multiple_of(32) || width > MAX_BLOCK {
            return Ok(false);
        }
        let n = rows * width;
        check_len("rms_norm x", n, x.len())?;
        check_len("rms_norm weight", width, weight.len())?;
        check_len("swiglu gate", n, gate.len())?;
        if q.len() < n {
            return Err(LayerOpsError::ShapeMismatch {
                what: "swiglu quants",
                expected: n,
                got: q.len(),
            });
        }
        if scales.len() < n / 32 {
            return Err(LayerOpsError::ShapeMismatch {
                what: "swiglu scales",
                expected: n / 32,
                got: scales.len(),
            });
        }
        if rows == 0 {
            return Ok(true);
        }

        let cfg = LaunchDims {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (width as u32, 1, 1),
            shared_mem_bytes: ((width / 32) * size_of::<f32>()) as u32,
        };
        let width_i32 = width as i32;
        let mut builder = Cuda::launch(stream, &self.rms_norm_swiglu_q8);
        builder
            .arg(x)
            .arg(weight)
            .arg(gate)
            .arg(&mut *q)
            .arg(&mut *scales)
            .arg(&width_i32)
            .arg(&eps);
        // SAFETY: one block per row and one thread per element, so every
        // thread reads `x` and `gate` and writes `q` at `row * width + j`
        // inside `rows * width`, and lane 0 of each warp writes `scales` at
        // that index over 32; all five lengths were checked above. Shared
        // memory covers one float per warp, all the reduction stores.
        unsafe { builder.launch(cfg) }?;
        Ok(true)
    }

    /// RMSNorm over `rows` independent rows of `width` elements each.
    ///
    /// `x` and `out` are `[rows][width]`; `weight` is one `width`-long vector
    /// shared by every row. Both hidden-size norms (`rows = tokens`,
    /// `width = 2048`) and per-head norms (`rows = tokens * heads`,
    /// `width = head_dim`) are this one call.
    ///
    /// `out` may alias `x`: every thread reads `x[base + j]` and writes
    /// `out[base + j]` for the same `j`, after the reduction's final
    /// `__syncthreads()`, so no thread can read an element another has
    /// already overwritten.
    ///
    /// Eight plain arguments rather than a config struct, for the same reason
    /// [`super::super::gdn_chunked::GdnChunkedKernels::prefill`] takes ten: every one
    /// is a distinct per-call tensor or shape, not related configuration that
    /// would be set once and reused.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), LayerOpsError> {
        if width == 0 {
            return Err(LayerOpsError::UnsupportedWidth { width });
        }
        check_len("rms_norm x", rows * width, x.len())?;
        check_len("rms_norm weight", width, weight.len())?;
        check_len("rms_norm out", rows * width, out.len())?;
        if rows == 0 {
            return Ok(());
        }

        let block = block_for_width(width);
        let cfg = LaunchDims {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            // One float per warp, which is the most `block_reduce_sum` stores.
            shared_mem_bytes: (block.div_ceil(32) * size_of::<f32>()) as u32,
        };
        let width_i32 = width as i32;
        let mut builder = Cuda::launch(stream, &self.rms_norm);
        builder
            .arg(x)
            .arg(weight)
            .arg(out)
            .arg(&width_i32)
            .arg(&eps);
        // SAFETY: one block per row over buffers of `rows * width` floats,
        // with the in-row loop bounded by `width`, so `blockIdx.x * width + j`
        // is in range for every thread. `weight` is indexed by `j < width` and
        // holds `width` floats. Shared memory covers one float per warp, which
        // is all the reduction writes.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Partial rotary embedding over `[seq_len][heads][head_dim]`.
    ///
    /// `positions` holds one absolute position per token. Dimensions
    /// `[rope_dim, head_dim)` are copied through bit-exactly.
    ///
    /// Unlike [`Self::rms_norm`], **`out` must not alias `x`**: element `j`
    /// of a rotated pair is written from elements `i` and `i + half`, so an
    /// in-place kernel would race. Enforced by the borrow checker taking `x`
    /// shared and `out` exclusive.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        positions: &CudaSlice<u32>,
        out: &mut CudaSlice<f32>,
        seq_len: usize,
        heads: usize,
        head_dim: usize,
        rope_dim: usize,
        theta_base: f32,
    ) -> Result<(), LayerOpsError> {
        if head_dim == 0
            || head_dim > MAX_BLOCK
            || !rope_dim.is_multiple_of(2)
            || rope_dim > head_dim
        {
            return Err(LayerOpsError::UnsupportedRotaryShape { head_dim, rope_dim });
        }
        let n = seq_len * heads * head_dim;
        check_len("rope x", n, x.len())?;
        check_len("rope out", n, out.len())?;
        check_len("rope positions", seq_len, positions.len())?;
        if seq_len == 0 || heads == 0 {
            return Ok(());
        }

        let cfg = LaunchDims {
            grid_dim: (heads as u32, seq_len as u32, 1),
            block_dim: (head_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let heads_i32 = heads as i32;
        let head_dim_i32 = head_dim as i32;
        let rope_dim_i32 = rope_dim as i32;
        let mut builder = Cuda::launch(stream, &self.rope);
        builder
            .arg(x)
            .arg(positions)
            .arg(out)
            .arg(&heads_i32)
            .arg(&head_dim_i32)
            .arg(&rope_dim_i32)
            .arg(&theta_base);
        // SAFETY: the grid is (heads, seq_len) and the block is head_dim
        // threads, so `(t * heads + h) * head_dim + j` covers exactly the
        // `seq_len * heads * head_dim` floats both buffers hold. The paired
        // reads at `i` and `i + half` stay below `rope_dim <= head_dim`.
        // `positions` is indexed by `t < seq_len` and holds `seq_len` entries.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// `out = silu(gate) * up` over `n` elements.
    ///
    /// The standalone form. [`super::super::moe`]'s grouped GEMM fuses the same
    /// activation into its epilogue; this exists for the paths that do not go
    /// through it and as the thing the fused version is checked against.
    pub fn swiglu(
        &self,
        stream: &Arc<CudaStream>,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), LayerOpsError> {
        check_len("swiglu gate", n, gate.len())?;
        check_len("swiglu up", n, up.len())?;
        check_len("swiglu out", n, out.len())?;
        if n == 0 {
            return Ok(());
        }

        let n_i64 = n as i64;
        let mut builder = Cuda::launch(stream, &self.swiglu);
        builder.arg(gate).arg(up).arg(out).arg(&n_i64);
        // SAFETY: the grid-stride loop is bounded by `n`, which is the length
        // checked above for all three buffers.
        unsafe { builder.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    /// `out = sigmoid(gate) * x` over a `[rows][width]` activation, writing
    /// the sigmoid itself to `sig`.
    ///
    /// `shape` says whether `gate` is elementwise or one scalar per row; see
    /// [`GateShape`]. `gate` and `sig` are both that shape's length —
    /// `rows * width` or `rows` — and `x` and `out` are always `rows * width`.
    /// Every one of those lengths is checked here rather than assumed, which
    /// is the point of taking the shape as an argument at all.
    ///
    /// `sig` exists so a divergence localizes to the nonlinearity or to the
    /// product rather than to "the gate", and so the caller keeps llama.cpp's
    /// `attn_gate_sigmoid` waypoint to compare against. In [`GateShape::PerRow`]
    /// it costs `rows` floats.
    ///
    /// `out` may alias `x`: each thread reads and writes the same index and
    /// reads `gate`, which is a different buffer. `sig` must not alias either.
    #[allow(clippy::too_many_arguments)]
    pub fn sigmoid_gate(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        sig: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        width: usize,
        shape: GateShape,
    ) -> Result<(), LayerOpsError> {
        if width == 0 {
            return Err(LayerOpsError::UnsupportedWidth { width });
        }
        let n = rows * width;
        let gate_len = shape.gate_len(rows, width);
        check_len("sigmoid_gate x", n, x.len())?;
        check_len("sigmoid_gate gate", gate_len, gate.len())?;
        check_len("sigmoid_gate sigmoid", gate_len, sig.len())?;
        check_len("sigmoid_gate out", n, out.len())?;
        if rows == 0 {
            return Ok(());
        }

        let n_i64 = n as i64;
        let width_i32 = width as i32;
        let broadcast_i32 = i32::from(shape == GateShape::PerRow);
        let mut builder = Cuda::launch(stream, &self.sigmoid_gate);
        builder
            .arg(x)
            .arg(gate)
            .arg(sig)
            .arg(out)
            .arg(&n_i64)
            .arg(&width_i32)
            .arg(&broadcast_i32);
        // SAFETY: the grid-stride loop is bounded by `n = rows * width`, the
        // checked length of `x` and `out`. The gate index is `i` when not
        // broadcasting and `i / width < rows` when broadcasting, which are
        // exactly the two lengths `gate` and `sig` were checked against just
        // above; `width != 0` so the division is defined.
        unsafe { builder.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    /// `out = a + b` over `n` elements — the residual add.
    ///
    /// Bit-identical to `llmcuda_kernels::norm::residual_add`, not merely
    /// close: one rounding per element, in the operand order given.
    ///
    /// `out` may alias either input; each thread touches one index of each.
    pub fn add(
        &self,
        stream: &Arc<CudaStream>,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), LayerOpsError> {
        check_len("add a", n, a.len())?;
        check_len("add b", n, b.len())?;
        check_len("add out", n, out.len())?;
        if n == 0 {
            return Ok(());
        }

        let n_i64 = n as i64;
        let mut builder = Cuda::launch(stream, &self.add);
        builder.arg(a).arg(b).arg(out).arg(&n_i64);
        // SAFETY: the grid-stride loop is bounded by `n`, which is the length
        // checked above for all three buffers.
        unsafe { builder.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    /// `out = log(1 + exp(x))` over `n` elements, with ggml's passthrough
    /// above `x = 20`.
    ///
    /// The GDN alpha gate's nonlinearity. The passthrough is not optional:
    /// without it `expf` overflows above `x ≈ 88.7` and the result is `inf`
    /// where the answer is `x`. See `llmcuda_kernels::norm::softplus`.
    ///
    /// `out` may alias `x`.
    pub fn softplus(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), LayerOpsError> {
        check_len("softplus x", n, x.len())?;
        check_len("softplus out", n, out.len())?;
        if n == 0 {
            return Ok(());
        }

        let n_i64 = n as i64;
        let mut builder = Cuda::launch(stream, &self.softplus);
        builder.arg(x).arg(out).arg(&n_i64);
        // SAFETY: the grid-stride loop is bounded by `n`, which is the length
        // checked above for both buffers.
        unsafe { builder.launch(elementwise_cfg(n)) }?;
        Ok(())
    }
}

/// Block width for a row of `width` elements: a whole number of warps, capped
/// at [`MAX_BLOCK`], with wider rows covered by the kernel's strided loop.
///
/// A whole number of warps is required, not preferred: `block_reduce_sum`
/// shuffles with a full `0xffffffff` mask, so every lane of every warp in the
/// block must reach it. Threads past `width` contribute a zero partial.
pub(super) fn block_for_width(width: usize) -> usize {
    width.next_multiple_of(32).clamp(32, MAX_BLOCK)
}

/// Launch geometry for the four grid-stride elementwise kernels.
///
/// A grid capped at 1024 blocks rather than one derived from `n`: grid-stride
/// keeps the launch shape independent of a host-side length, so the launch can
/// be captured in a CUDA graph and replayed at a different `n` (`AGENTS.md`
/// rule 5). The cap is what makes the shape *fixed*; without it the grid would
/// track `n` and every new length would need a new capture.
pub(super) fn elementwise_cfg(n: usize) -> LaunchDims {
    const BLOCK: usize = 256;
    LaunchDims {
        grid_dim: (n.div_ceil(BLOCK).min(1024) as u32, 1, 1),
        block_dim: (BLOCK as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}
