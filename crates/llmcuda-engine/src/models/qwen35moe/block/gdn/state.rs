//! The mixer's shape, one sequence's recurrent state, and a trace of a pass.

use cudarc::driver::CudaSlice;
use llmcuda_gguf::GgufFile;
use llmcuda_model::config::ModelConfig;

use super::block::Mixer;

/// The shape one Gated DeltaNet block is built for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdnGeometry {
    /// Residual stream width (2048).
    pub hidden: usize,
    /// Per-head width, shared by q, k and v (128).
    pub head_dim: usize,
    /// Value heads (32).
    pub value_heads: usize,
    /// Query/key heads (16). Value head `h` reads query/key head
    /// `h % qk_heads` — see the module docs.
    pub qk_heads: usize,
    /// Short convolution width (4).
    pub conv_kernel: usize,
    /// Tokens per triangular solve in the prefill form (64).
    pub chunk_len: usize,
    /// Longest sequence the chunked scratch is sized for.
    pub max_tokens: usize,
    /// RMSNorm epsilon, `qwen35moe.attention.layer_norm_rms_epsilon`.
    pub rms_eps: f32,
    /// Whether the output gate is `sigmoid(z)` (`qwen4exp`) rather than
    /// `silu(z)`: the one numerical difference between Qwen4's delta rule and
    /// Qwen3.5's, `build_norm_gated` in llama.cpp's `src/models/qwen4exp.cpp`.
    pub sigmoid_gate: bool,
}

impl GdnGeometry {
    /// The real Qwen3.6 geometry, for sequences of up to `max_tokens`.
    ///
    /// `rms_eps` is not in [`ModelConfig`] — it is a GGUF metadata key — so it
    /// is a parameter rather than a derived constant, and
    /// [`Self::from_gguf`] reads it from the file.
    pub fn from_config(config: &ModelConfig, max_tokens: usize, rms_eps: f32) -> Self {
        Self {
            hidden: config.hidden_size as usize,
            head_dim: config.gdn.head_dim as usize,
            value_heads: config.gdn.value_heads as usize,
            qk_heads: config.gdn.qk_heads as usize,
            conv_kernel: config.gdn.conv_kernel as usize,
            chunk_len: config.gdn.chunk_len as usize,
            max_tokens,
            rms_eps,
            sigmoid_gate: config.has::<llmcuda_model::Qwen4Config>(),
        }
    }

    /// As [`Self::from_config`], with `rms_eps` read from the model file.
    ///
    /// Falling back to a literal would let a file with a different epsilon
    /// produce a silently different normalization, so the key is required.
    pub fn from_gguf(config: &ModelConfig, file: &GgufFile, max_tokens: usize) -> Option<Self> {
        let eps = file.get_f32("qwen35moe.attention.layer_norm_rms_epsilon")?;
        Some(Self::from_config(config, max_tokens, eps))
    }

    /// Width of the fused q/k/v stream the convolution runs over (8192).
    pub const fn conv_dim(&self) -> usize {
        2 * self.qk_heads * self.head_dim + self.value_heads * self.head_dim
    }

    /// Width of the value stream, and of the output gate `z` (4096).
    pub const fn value_dim(&self) -> usize {
        self.value_heads * self.head_dim
    }

    /// Width of one token's query or key stream (2048).
    ///
    /// Half `value_dim`, because there are half as many query/key heads. This
    /// is the width [`GdnBlock::split_qkv`](super::block::GdnBlock::split_qkv) emits and both mixer kernels
    /// expect.
    pub const fn key_dim(&self) -> usize {
        self.qk_heads * self.head_dim
    }

    /// Floats in one sequence's convolution cache.
    pub const fn conv_state_len(&self) -> usize {
        self.conv_dim() * (self.conv_kernel - 1)
    }

    /// Floats in one sequence's recurrent state.
    pub const fn recurrent_state_len(&self) -> usize {
        self.value_heads * self.head_dim * self.head_dim
    }
}

/// One sequence's carried Gated DeltaNet state.
///
/// Both halves start zeroed, which is what
/// `build_layer_attn_linear`'s `state_predelta` shows for a fresh sequence.
/// Neither is ever reallocated: they are the block's only genuinely persistent
/// memory, and their size does not depend on the sequence length.
pub struct GdnState {
    /// `[conv_dim][conv_kernel - 1]`, oldest input first.
    pub conv: CudaSlice<f32>,
    /// `[value_heads][head_dim][head_dim]`, `S[v][k]` with the key contiguous.
    pub recurrent: CudaSlice<f32>,
}

/// Borrowed views of everything the last [`GdnBlock::forward`](super::block::GdnBlock::forward) computed.
///
/// This is what makes a wrong block bisectable rather than merely wrong: each
/// field is one of the tensors `docs/ORACLE.md` captured, so a test can say
/// which *step* diverged instead of only that the block did.
pub struct GdnTrace<'a> {
    /// `attn_norm-N`, `[tokens][hidden]`.
    pub attn_norm: &'a CudaSlice<f32>,
    /// `linear_attn_qkv_mixed-N`, `[tokens][conv_dim]`.
    pub qkv_mixed: &'a CudaSlice<f32>,
    /// `conv_output_raw-N`, `[tokens][conv_dim]`.
    pub conv_raw: &'a CudaSlice<f32>,
    /// `conv_output_silu-N`, `[tokens][conv_dim]`.
    pub conv_silu: &'a CudaSlice<f32>,
    /// `q_conv-N`, `[tokens][qk_heads][head_dim]` — the capture's own shape.
    /// **Not** L2-normalized: the mixer kernels do that internally.
    pub q: &'a CudaSlice<f32>,
    /// `k_conv-N`, `[tokens][qk_heads][head_dim]`.
    pub k: &'a CudaSlice<f32>,
    /// `v_conv_predelta-N`, `[tokens][value_heads][head_dim]`.
    pub v: &'a CudaSlice<f32>,
    /// `z-N`, `[tokens][value_dim]`.
    pub z: &'a CudaSlice<f32>,
    /// `alpha-N`, `[tokens][value_heads]`.
    pub alpha: &'a CudaSlice<f32>,
    /// `a_softplus-N`, `[tokens][value_heads]`.
    pub a_softplus: &'a CudaSlice<f32>,
    /// `gate-N`, `[tokens][value_heads]` — the log-decay.
    pub log_decay: &'a CudaSlice<f32>,
    /// `beta-N`, `[tokens][value_heads]`.
    pub beta_raw: &'a CudaSlice<f32>,
    /// `beta_sigmoid-N`, `[tokens][value_heads]`.
    pub beta: &'a CudaSlice<f32>,
    /// The delta rule's output, before the norm and gate.
    pub core: &'a CudaSlice<f32>,
    /// `final_output-N`, `[tokens][value_dim]`.
    pub final_output: &'a CudaSlice<f32>,
    /// `linear_attn_out-N`, `[tokens][hidden]`.
    pub linear_attn_out: &'a CudaSlice<f32>,
    /// Which form of the delta rule ran.
    pub mixer: Mixer,
}
