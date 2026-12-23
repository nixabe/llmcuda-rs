//! The block: what it holds, and how a caller sets it up.

use std::sync::{Arc, Mutex};

use cudarc::driver::{CudaContext, CudaEvent, CudaStream};
use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::attention::AttentionKernels;
use llmcuda_cuda::kernels::layer_ops::LayerOpsKernels;
use llmcuda_cuda::kernels::lm_head::{LmHeadGeometry, LmHeadKernels};
use llmcuda_cuda::kernels::mma::MMA_SPLIT_TOKENS;
use llmcuda_gguf::GgufFile;
use llmcuda_model::config::ModelConfig;
use llmcuda_model::weights::Directory;

use super::error::AttentionBlockError;
use super::weights::{AttentionLayerWeights, AttnInt8};
use crate::models::qwen35moe::weights::DeviceWeights;

pub(super) fn expect_len(
    what: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), AttentionBlockError> {
    if actual == expected {
        Ok(())
    } else {
        Err(AttentionBlockError::BufferShape {
            what,
            expected,
            actual,
        })
    }
}

/// Kernels shared by every Gated Attention block in a model.
///
/// Compiled once and shared: NVRTC compilation is a per-module cost, and ten
/// text-stack blocks plus the MTP head would otherwise pay it forty-four
/// times at startup. Everything here depends only on the geometry, never on
/// which layer it is.
pub struct AttentionKernelSet {
    pub(super) mixer: AttentionKernels,
    pub(super) ops: LayerOpsKernels,
    /// hidden -> `2 * q_heads * head_dim`, the packed query+gate projection.
    pub(super) qgate: LmHeadKernels,
    /// hidden -> `kv_heads * head_dim`. Shared by the key and the value —
    /// they have identical geometry, so one compile serves both.
    pub(super) kv: LmHeadKernels,
    /// `q_heads * head_dim` -> hidden.
    pub(super) out: LmHeadKernels,
}

impl AttentionKernelSet {
    /// Compile every kernel a Gated Attention block launches, for `tokens`
    /// positions per call.
    pub fn new(
        ctx: &Arc<CudaContext>,
        config: &ModelConfig,
        tokens: usize,
    ) -> Result<Self, AttentionBlockError> {
        let a = config.attention;
        let hidden = config.hidden_size as usize;
        let head_dim = a.head_dim as usize;
        let q_dim = a.q_heads as usize * head_dim;
        let kv_dim = a.kv_heads as usize * head_dim;

        Ok(Self {
            mixer: AttentionKernels::new(ctx, a.q_heads as usize, a.kv_heads as usize, head_dim)?,
            ops: LayerOpsKernels::new(ctx)?,
            qgate: LmHeadKernels::new(
                ctx,
                LmHeadGeometry {
                    hidden,
                    vocab: 2 * q_dim,
                    max_tokens: tokens,
                },
            )?,
            kv: LmHeadKernels::new(
                ctx,
                LmHeadGeometry {
                    hidden,
                    vocab: kv_dim,
                    max_tokens: tokens,
                },
            )?,
            out: LmHeadKernels::new(
                ctx,
                LmHeadGeometry {
                    hidden: q_dim,
                    vocab: hidden,
                    max_tokens: tokens,
                },
            )?,
        })
    }
}

/// One Gated Attention block's weights, scratch, and forward pass.
pub struct GatedAttentionBlock {
    pub(super) kernels: Arc<AttentionKernelSet>,
    pub(super) layer: u32,
    pub(super) tokens: usize,
    pub(super) hidden: usize,
    pub(super) q_heads: usize,
    pub(super) kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) rope_dim: usize,
    pub(super) rms_eps: f32,
    pub(super) rope_theta: f32,

    pub(super) weights: Arc<AttentionLayerWeights>,

    /// The four Q8_0 projections repacked into the split layout the integer
    /// tensor cores can load, plus the handle that drives them.
    ///
    /// `None` below [`MMA_SPLIT_TOKENS`]. The MMA path pays a fixed cost — a
    /// quantization sweep over the activations and a grid quantized to 8-token
    /// tiles — that a short batch cannot amortize, and a decode step of one
    /// token would pay all of it to fill an eighth of a fragment.
    pub(super) int8: Option<Arc<AttnInt8>>,

    /// Keep every projection off both the integer and fp16 tensor cores; see
    /// [`Self::disable_tensor_cores`].
    pub(super) no_tensor_cores: bool,

    /// Speculative verification must retain one-token arithmetic even when
    /// its total rows or per-sequence window reach a prefill threshold.
    pub(super) exact_decode_regime: bool,

    /// Side streams and events for the batch-prefill per-sequence fan-out.
    ///
    /// The flattened pass runs the shared projections batch-wide, but rope,
    /// the KV append and the causal attention itself are per-sequence: their
    /// launches touch disjoint scratch slices and each sequence's own cache,
    /// and at deep KV the attention launch alone is several partial waves
    /// (512 blocks over 72 SMs at the 128K cells) whose scheduling tail is
    /// paid once per launch. Running the three sequences' chains serially
    /// pays that tail three times per layer per chunk; forking them merges
    /// the blocks into one occupancy pool with a single tail. Two side
    /// streams, one fork event recorded after the last shared input is
    /// written, and one join event each before the batch-wide gate resumes
    /// on the main stream. `None` when `LLMCUDA_ATTN_PREFILL_SERIAL=1`
    /// keeps the serial order for A/B.
    pub(super) batch_fork: Option<(Vec<Arc<CudaStream>>, CudaEvent, Vec<CudaEvent>)>,
}

pub(super) fn shared_or_try_init<T, E>(
    slot: &Mutex<Option<Arc<T>>>,
    build: impl FnOnce() -> Result<T, E>,
) -> Result<Arc<T>, E> {
    let mut cached = slot.lock().expect("attention repack mutex poisoned");
    if let Some(value) = cached.as_ref() {
        return Ok(Arc::clone(value));
    }
    let value = Arc::new(build()?);
    *cached = Some(Arc::clone(&value));
    Ok(value)
}

impl GatedAttentionBlock {
    /// Whether a batch of `tokens` is wide enough to be worth the integer
    /// tensor-core path. Shared with [`crate::models::qwen35moe::block::gdn::GdnBlock`] so the
    /// two mixers never disagree about which arithmetic a pass is using.
    pub fn uses_tensor_cores(tokens: usize) -> bool {
        tokens >= MMA_SPLIT_TOKENS
    }

    /// Drop this block's repacked int8 weights and keep it off the fp16 tensor
    /// cores, forcing its four projections back to the fp32 kernels. See
    /// [`crate::models::qwen35moe::forward::Forward::disable_tensor_cores`].
    pub fn disable_tensor_cores(&mut self) {
        // Deliberately leave `weights.int8` intact: another shape may still
        // use it, and disabling this block is a shape-local A/B decision.
        self.int8 = None;
        self.no_tensor_cores = true;
    }

    pub(crate) fn enable_exact_decode(&mut self) {
        self.disable_tensor_cores();
        self.exact_decode_regime = true;
    }

    /// Whether this block has any repacked int8 weight resident.
    ///
    /// Per-projection: this is true when at least one of the four is on the
    /// integer path, not when all are. For
    /// `qwen35moe`, where every projection is Q8_0, the two readings agree.
    pub fn tensor_cores_enabled(&self) -> bool {
        self.int8.is_some()
    }

    /// Force this block's decode step off the tensor-core split-precision
    /// kernel and back onto `attn_flash_decode_warp`'s per-key online
    /// softmax. See [`crate::models::qwen35moe::forward::Forward::disable_decode_mma`].
    pub fn disable_decode_mma(&mut self) {
        self.kernels.mixer.disable_decode_mma();
    }

    /// Select which occupancy width this block's tensor-core decode kernel
    /// uses. See [`crate::models::qwen35moe::forward::Forward::set_decode_mma_wpo`].
    pub fn set_decode_mma_wpo(&mut self, wpo: usize) {
        self.kernels.mixer.set_decode_mma_wpo(wpo);
    }

    /// Set how many blocks this block's tensor-core decode launches over
    /// its logical splits — `0` restores one block per split. Bit-identical
    /// scheduling knob; see the mixer's own doc and
    /// `docs/BENCHMARKS.md` for the wave arithmetic.
    pub fn set_decode_mma_blocks(&mut self, blocks: usize) {
        self.kernels.mixer.set_decode_mma_blocks(blocks);
    }

    /// Resolve layer `layer`'s weights out of `weights` and allocate scratch.
    ///
    /// `rms_eps` is the file's `*.attention.layer_norm_rms_epsilon` and
    /// `rope_theta` its `*.rope.freq_base`; neither is in [`ModelConfig`], and
    /// guessing either produces a block that is finite and wrong, so both are
    /// arguments rather than constants.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kernels: Arc<AttentionKernelSet>,
        stream: &Arc<CudaStream>,
        weights: &DeviceWeights,
        file: &GgufFile,
        directory: &Directory<'_>,
        config: &ModelConfig,
        layer: u32,
        tokens: usize,
        rms_eps: f32,
        rope_theta: f32,
    ) -> Result<Self, AttentionBlockError> {
        let shared = Arc::new(Self::load_weights(
            stream, weights, file, directory, config, layer, false,
        )?);
        Self::from_shared(
            kernels, stream, shared, config, layer, tokens, rms_eps, rope_theta,
        )
    }

    /// [`Self::new`], with every projection the file holds in a quantized
    /// format other than Q8_0 encoded again as Q8_0 at load: for a layer
    /// whose exact values the caller gives up for the Q8_0 kernels, as
    /// `qwen4exp`'s draft block is (`qwen4exp/cuda/mtp.rs`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_as_q8_0(
        kernels: Arc<AttentionKernelSet>,
        stream: &Arc<CudaStream>,
        weights: &DeviceWeights,
        file: &GgufFile,
        directory: &Directory<'_>,
        config: &ModelConfig,
        layer: u32,
        tokens: usize,
        rms_eps: f32,
        rope_theta: f32,
    ) -> Result<Self, AttentionBlockError> {
        let shared = Arc::new(Self::load_weights(
            stream, weights, file, directory, config, layer, true,
        )?);
        Self::from_shared(
            kernels, stream, shared, config, layer, tokens, rms_eps, rope_theta,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_shared(
        kernels: Arc<AttentionKernelSet>,
        stream: &Arc<CudaStream>,
        weights: Arc<AttentionLayerWeights>,
        config: &ModelConfig,
        layer: u32,
        tokens: usize,
        rms_eps: f32,
        rope_theta: f32,
    ) -> Result<Self, AttentionBlockError> {
        let a = config.attention;
        let hidden = config.hidden_size as usize;
        let head_dim = a.head_dim as usize;
        let q_heads = a.q_heads as usize;
        let kv_heads = a.kv_heads as usize;
        let q_dim = q_heads * head_dim;
        let kv_dim = kv_heads * head_dim;

        // Build on demand at shape construction, not on the hot path. The
        // mutex makes concurrent reshape construction share the same repack.
        let int8 = if Self::uses_tensor_cores(tokens) && weights.formats.any_q8_0() {
            Some(shared_or_try_init(&weights.int8, || {
                let repacked = AttnInt8::repack(
                    Cuda::stream_device(stream),
                    stream,
                    weights.formats,
                    &weights.w_qgate,
                    &weights.w_k,
                    &weights.w_v,
                    &weights.w_out,
                    hidden * 2 * q_dim,
                    hidden * kv_dim,
                    q_dim * hidden,
                )?;
                // Publish the cache entry only after its producing stream has
                // finished. Concurrent shape construction may use another
                // stream, which otherwise has no dependency on these writes.
                Cuda::synchronize(stream)?;
                Ok::<_, AttentionBlockError>(repacked)
            })?)
        } else {
            None
        };

        Ok(Self {
            kernels,
            layer,
            tokens,
            hidden,
            q_heads,
            kv_heads,
            head_dim,
            rope_dim: a.rope_dim as usize,
            rms_eps,
            rope_theta,
            weights,
            int8,
            no_tensor_cores: false,
            exact_decode_regime: false,
            batch_fork: if std::env::var_os("LLMCUDA_ATTN_PREFILL_SERIAL").is_some() {
                None
            } else {
                let ctx = Cuda::stream_device(stream);
                Some((
                    vec![Cuda::new_stream(ctx)?, Cuda::new_stream(ctx)?],
                    Cuda::new_event(ctx, EventKind::Marker)?,
                    vec![
                        Cuda::new_event(ctx, EventKind::Marker)?,
                        Cuda::new_event(ctx, EventKind::Marker)?,
                    ],
                ))
            },
        })
    }

    pub(crate) fn shared_weights(&self) -> Arc<AttentionLayerWeights> {
        Arc::clone(&self.weights)
    }

    /// Which block this is.
    pub fn layer(&self) -> u32 {
        self.layer
    }

    /// Positions this block was sized for. See the module docs on why it is
    /// fixed.
    pub fn tokens(&self) -> usize {
        self.tokens
    }
}
