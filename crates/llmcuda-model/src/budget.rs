//! VRAM segmentation and per-token decode bandwidth, derived from
//! [`ModelConfig`].
//!
//! Every quantity here is either an exact closed-form derivation from
//! [`ModelConfig`]'s accessors, or an explicitly labeled estimate. This
//! module does not blur the two: `llmcuda-cuda` and `llmcuda-cache` are load-
//! bearing on the exact ones (KV pool size, GDN state size), while the
//! estimates (compute-buffer scratch, CUDA context overhead) exist only to
//! give an approximate VRAM picture — see `AGENTS.md`'s "Reporting results
//! honestly" section. Nothing here
//! should be read as a measurement.
//!
//! Parameter counts come from [`crate::config`], cross-checked against the
//! real tensor shapes in `Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf`. Quantization
//! assumptions are documented in
//! [`WeightBytesPerParam::observed_in_target_file`]; the VRAM examples use
//! historical reference inputs, not a measurement of current allocations.
//! See `docs/MODEL.md` for the resource model and `docs/BENCHMARKS.md` for
//! measured performance.

use crate::config::ModelConfig;

/// One gibibyte, in bytes.
const GIB: u64 = 1024 * 1024 * 1024;

// ---------------------------------------------------------------------
// VRAM segmentation
// ---------------------------------------------------------------------

/// Estimated CUDA driver context plus cuBLAS/cuBLASLt handle overhead, per
/// GPU.
///
/// **Not measured.** This is a historical 0.5 GiB budget allowance. Treat
/// it as a placeholder pending a measurement of these allocations.
pub const CUDA_CONTEXT_OVERHEAD_BYTES: u64 = GIB / 2;

/// Estimated scratch/workspace VRAM for chunked-prefill compute at the
/// reference micro-batch size (`-ub 4096`): activation buffers, the MoE
/// token-permutation scratch, and prefill intermediate tensors.
///
/// **Not measured.** This historical 2.2 GiB allowance is independent of
/// actual scratch allocations, as is [`CUDA_CONTEXT_OVERHEAD_BYTES`].
pub const COMPUTE_BUFFER_BYTES: u64 = (11 * GIB) / 5; // 2.2 GiB

/// Per-card VRAM segmentation for one worker replica.
///
/// Each worker holds an independent full copy of the model — this project's
/// three workers are three replicas sharing a host-side prefix cache — so
/// every field here is the footprint on *one* GPU, not summed across the
/// fleet. Of a model split over the cards of one worker
/// ([`crate::split`]), each card has a budget of its own.
///
/// Covers the text path and excludes the vision encoder (`mmproj-F16.gguf`).
/// Serving images requires budgeting that separate allocation as well.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramBudget {
    /// Model weights resident on this card, as reported by the loader.
    pub weights_bytes: u64,
    /// Paged KV cache pool, sized to the aggregate token capacity — see
    /// [`vram_budget`] for why this is not multiplied by slot count.
    pub kv_pool_bytes: u64,
    /// Gated DeltaNet recurrent state, one fixed-size block per concurrent
    /// slot.
    pub gdn_state_bytes: u64,
    /// Chunked-prefill compute scratch. See [`COMPUTE_BUFFER_BYTES`].
    pub compute_buffer_bytes: u64,
    /// CUDA context and library handle overhead. See
    /// [`CUDA_CONTEXT_OVERHEAD_BYTES`].
    pub cuda_context_overhead_bytes: u64,
}

impl VramBudget {
    /// Sum of every segment.
    pub const fn total_bytes(&self) -> u64 {
        self.weights_bytes
            + self.kv_pool_bytes
            + self.gdn_state_bytes
            + self.compute_buffer_bytes
            + self.cuda_context_overhead_bytes
    }

    /// Bytes left against a usable-VRAM figure. Negative means the
    /// configuration does not fit — an admission-control input, not just a
    /// reporting number.
    pub fn headroom_bytes(&self, usable_vram_bytes: u64) -> i64 {
        usable_vram_bytes as i64 - self.total_bytes() as i64
    }
}

/// Compute the per-card VRAM segmentation for `cfg` at a given serving
/// configuration.
///
/// # Why `kv_pool` is sized to `context_tokens`, not `context_tokens * slots`
///
/// The two-group pager (`llmcuda-cache`) draws pages from one shared pool of
/// aggregate token capacity; it does not reserve `context_tokens` worth of
/// pages per slot up front (that would be the page-geometry mistake
/// `AGENTS.md` rule 1 warns about, applied to slots instead of cache
/// groups). `context_tokens` here *is* that aggregate capacity, at the
/// bytes per token [`ModelConfig::kv_cache_bytes_per_token`] gives for the
/// cache formats `cfg` carries — for the reference configuration (393,216
/// tokens, f16 KV) it is exactly `20,480 B/token * 393,216 = 7.5 GiB`.
///
/// # Why `gdn_state` *is* multiplied by `slots`
///
/// Recurrent state cannot be paged the way growing KV can: it is a fixed
/// `[value_heads, head_dim, head_dim]` block that exists in full for every
/// concurrently active sequence, whether that sequence has produced one
/// token or a million. `slots` concurrent sequences need `slots` such
/// blocks, full stop — see [`ModelConfig::gdn_state_bytes_per_sequence`].
pub fn vram_budget(
    cfg: &ModelConfig,
    context_tokens: u64,
    slots: u32,
    weights_bytes: u64,
) -> VramBudget {
    VramBudget {
        weights_bytes,
        kv_pool_bytes: cfg.kv_cache_bytes_per_token() * context_tokens,
        gdn_state_bytes: cfg.gdn_state_bytes_per_sequence() * u64::from(slots),
        compute_buffer_bytes: COMPUTE_BUFFER_BYTES,
        cuda_context_overhead_bytes: CUDA_CONTEXT_OVERHEAD_BYTES,
    }
}

// ---------------------------------------------------------------------
// Per-token decode bandwidth
// ---------------------------------------------------------------------

/// Bytes read per active parameter, per weight component, at a given
/// quantization.
///
/// This is three numbers rather than one uniform figure because the real
/// target file does not use one quantization for every weight: MoE expert
/// matrices, the LM head, and the per-layer projections can each land on a
/// different `ggml_type` depending on the quant recipe. Collapsing that to
/// a single average would hide exactly the kind of per-component
/// difference that turned out to matter — see
/// [`Self::observed_in_target_file`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightBytesPerParam {
    /// Applies to [`ModelConfig::active_ffn_params`].
    pub active_ffn: f64,
    /// Applies to [`ModelConfig::lm_head_params`].
    pub lm_head: f64,
    /// Applies to [`ModelConfig::projection_params`].
    pub projections: f64,
}

impl WeightBytesPerParam {
    /// Q6_K: 210 bytes per 256-element block. Block layout transcribed from
    /// `block_q6_K` in `ggml/src/ggml-common.h` (see `llmcuda-gguf`'s
    /// `GgmlType::Q6K`).
    pub const Q6_K: f64 = 210.0 / 256.0;

    /// Q8_0: 34 bytes per 32-element block.
    pub const Q8_0: f64 = 34.0 / 32.0;

    /// Bytes-per-parameter as actually observed, tensor by tensor, in
    /// `Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf` while building `llmcuda-gguf`:
    ///
    /// - MoE expert matrices (`blk.N.ffn_{gate,up}_exps.weight`) are Q6_K
    ///   on most layers (a handful of layers use Q8_0 instead — unsloth's
    ///   "XL" recipe varies quant per layer by measured importance; Q6_K is
    ///   the modal case and is what this figure uses).
    /// - The LM head (`output.weight`) is Q8_0.
    /// - Every GDN and attention projection matrix inspected
    ///   (`attn_qkv`, `attn_gate`, `ssm_out`, `attn_q`, `attn_k`, `attn_v`,
    ///   `attn_output`) is Q8_0.
    ///
    /// [`ModelConfig::projection_params`] derives 1.305B projection
    /// parameters from the tensor geometry. At the observed Q8_0 byte rate,
    /// projection traffic is ~1.39 GB/token. Assuming Q6_K for these tensors
    /// would understate that traffic; see `docs/MODEL.md` for the arithmetic.
    pub const fn observed_in_target_file() -> Self {
        Self {
            active_ffn: Self::Q6_K,
            lm_head: Self::Q8_0,
            projections: Self::Q8_0,
        }
    }
}

/// Per-token decode bandwidth at one context length.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeBandwidth {
    /// Weight bytes read per decoded token: active experts, LM head, and
    /// all per-layer projections.
    pub weight_bytes: u64,
    /// KV bytes read per decoded token: the full attention KV cache,
    /// re-read from scratch on every step (there is no incremental
    /// re-use — the whole point of the roofline is that this term grows
    /// linearly with context).
    pub kv_bytes: u64,
    /// `weight_bytes + kv_bytes`.
    pub total_bytes: u64,
    /// `gpu_bandwidth_bytes_per_sec / total_bytes` — a ceiling, not a
    /// prediction. It assumes perfect bandwidth utilization and zero
    /// compute-bound stalls; see `docs/BENCHMARKS.md` for measured rates.
    pub roofline_tokens_per_sec: f64,
}

/// Compute per-token decode bandwidth and its roofline throughput.
pub fn decode_bandwidth(
    cfg: &ModelConfig,
    context_tokens: u64,
    kv_elem_bytes: u64,
    weight_bpp: WeightBytesPerParam,
    gpu_bandwidth_bytes_per_sec: f64,
) -> DecodeBandwidth {
    let weight_bytes = (cfg.active_ffn_params() as f64 * weight_bpp.active_ffn
        + cfg.lm_head_params() as f64 * weight_bpp.lm_head
        + cfg.projection_params() as f64 * weight_bpp.projections)
        .round() as u64;
    let kv_bytes = cfg.kv_bytes_per_token(kv_elem_bytes) * context_tokens;
    let total_bytes = weight_bytes + kv_bytes;
    DecodeBandwidth {
        weight_bytes,
        kv_bytes,
        total_bytes,
        roofline_tokens_per_sec: gpu_bandwidth_bytes_per_sec / total_bytes as f64,
    }
}

/// Context length, in tokens, past which per-token KV reads exceed
/// per-token weight reads — the point decode stops being weight-bound and
/// becomes KV-bound.
///
/// `weight_bytes` is context-independent (it is the same regardless of how
/// long the sequence is), while KV bytes grow linearly with context at
/// `cfg.kv_bytes_per_token(kv_elem_bytes)` per token. The crossover is
/// simply where the two lines meet.
pub fn kv_bound_crossover_tokens(cfg: &ModelConfig, kv_elem_bytes: u64, weight_bytes: u64) -> u64 {
    weight_bytes / cfg.kv_bytes_per_token(kv_elem_bytes)
}

#[cfg(test)]
mod tests;
