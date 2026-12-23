//! The pass itself: what it holds, and how a caller sets it up.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream};
use llmcuda_cuda::kernels::layer_ops::LayerOpsKernels;
use llmcuda_cuda::kernels::lm_head::{HeadFormat, LmHeadKernels};
use llmcuda_model::config::ModelConfig;
use llmcuda_model::weights::Role;
use smallvec::SmallVec;

use super::batch_decode::BatchAttentionStreams;
use super::error::ForwardError;
use super::placement::ForwardReport;
use super::profile::StageProfile;
use crate::models::qwen35moe::block::attention::AttnScratch;
use crate::models::qwen35moe::block::ffn::{FfnBlock, FfnLayerWeights};
use crate::models::qwen35moe::block::gdn::{GdnBlock, GdnLayerInt8, GdnLayerWeights};
use crate::models::qwen35moe::block::gdn_verify::GdnVerifyScratch;
use crate::models::qwen35moe::block::mixer::{
    MixerBlock as GatedAttentionBlock, MixerLayerWeights as AttentionLayerWeights,
};
use crate::models::qwen35moe::state::SequenceState;

/// The whole model, resident, wired end to end.
pub struct Forward {
    pub(super) config: ModelConfig,
    pub(super) tokens: usize,
    /// Rows the pass in flight runs over: `tokens`, except inside
    /// [`Self::run_prefix`].
    pub(super) active: usize,
    pub(super) hidden: usize,
    pub(super) vocab: usize,
    pub(super) rms_eps: f32,

    /// The embedding gather for whichever format the file stores
    /// `token_embd.weight` in. Chosen once at construction, because the
    /// table's format cannot change under a built `Forward`.
    pub(super) embed_fn: CudaFunction,
    /// `fwd_embed_quant`'s format code, or `-1` when [`Self::embed_fn`] is
    /// the specialized Q8_0 gather, which takes no such argument.
    pub(super) embed_code: i32,
    pub(super) layer_ops: LayerOpsKernels,
    pub(super) k2_ops: Option<Arc<llmcuda_cuda::kernels::k2::K2Kernels>>,
    pub(super) gdn: GdnBlock,
    pub(super) attention: Vec<GatedAttentionBlock>,
    /// Shape-independent attention weights and lazy split-layout repacks.
    pub(super) attention_weights: Arc<Vec<Arc<AttentionLayerWeights>>>,
    /// One set of per-pass buffers for all ten attention layers. They run in
    /// sequence and nothing crosses a layer boundary, so ten private copies
    /// were ten times the per-token VRAM for no benefit. See [`AttnScratch`].
    pub(super) attn_scratch: AttnScratch,
    pub(super) moe: FfnBlock,
    pub(super) lm_head: LmHeadKernels,

    /// Zero-copy aliases into the weight arena. Never dropped — see
    /// [`crate::models::qwen35moe::weights::ResidentTensor`].
    pub(super) w_token_embd: ManuallyDrop<CudaSlice<u8>>,
    pub(super) w_output_norm: ManuallyDrop<CudaSlice<f32>>,
    pub(super) w_lm_head: ManuallyDrop<CudaSlice<u8>>,
    /// How the file stored `output.weight`: Q8_0 on `qwen35moe`, bf16 on
    /// `qwen35`.
    pub(super) lm_head_format: HeadFormat,
    pub(super) gdn_weights: Vec<ManuallyDrop<GdnLayerWeights>>,
    /// The Q8_0 projections in the split layout, one per Gated DeltaNet
    /// layer — empty only after [`Self::disable_tensor_cores`].
    ///
    /// Three consumers share this buffer: the integer tensor cores at
    /// `tokens >= MMA_SPLIT_TOKENS`, `gdn_proj_split_gemv` at one token,
    /// and `gdn_proj_split_t*` at `1 < tokens < MMA_SPLIT_TOKENS` (batch
    /// decode). Building it only at 1 and >=64 left a 2..63 prefill with
    /// an empty vector; `reshape` then handed that empty vector to a
    /// batch-decode shape and the projections fell back to the standard
    /// Q8_0 tile, which reopens the 7.15e-7 GDN layer-0 residual the split
    /// layout closed — invisibly at context 2048, where the prefill is
    /// already >=64.
    ///
    /// `None` for a layer whose projections are not all Q8_0: those have no
    /// repack and take the generic kernels over their stored bytes.
    pub(super) gdn_int8: Arc<Vec<Option<GdnLayerInt8>>>,
    /// Shared with every other shape built over the same model.
    ///
    /// At 725 MiB per layer these are 28.3 GiB — the single largest thing on
    /// the card, and the model's only copy of those roles. A second `Forward`
    /// for a different token count must borrow them rather than upload again;
    /// two copies do not fit on a 48 GiB device, which is why this is an
    /// `Arc` rather than a `Vec`. See [`Forward::reshape`].
    pub(super) moe_weights: Arc<Vec<FfnLayerWeights>>,

    pub(super) d_tokens: CudaSlice<i32>,
    pub(super) hidden_state: CudaSlice<f32>,
    pub(super) mixer_out: CudaSlice<f32>,
    pub(super) ffn_out: CudaSlice<f32>,
    pub(super) final_norm: CudaSlice<f32>,
    pub(super) last_hidden: CudaSlice<f32>,
    pub(super) logits: CudaSlice<f32>,

    /// Scratch for [`Self::sample_argmax`]: the first pass's per-block
    /// winners, and the single `i32` the second pass reduces them to.
    pub(super) argmax_values: CudaSlice<f32>,
    pub(super) argmax_indices: CudaSlice<i32>,
    pub(super) argmax_out: CudaSlice<i32>,

    /// `None` unless [`Self::enable_profiling`] was called. The hot path pays
    /// one always-false branch per stage boundary when it is `None`.
    pub(super) profile: Option<StageProfile>,

    /// Built by [`Self::enable_batch_decode`]; `None` until then.
    ///
    /// Sized for `self.tokens` rows rather than the fixed one [`Self::lm_head`]
    /// reads: batched decode's every row is a distinct sequence's last (and
    /// only) position, so there is no "select the last row" step to narrow
    /// `self.tokens` rows down to one the way `Self::body` does for every
    /// other shape this type builds.
    pub(super) batch_lm_head: Option<LmHeadKernels>,
    /// `[tokens][vocab]`, one row per sequence in the batch.
    pub(super) batch_logits: Option<CudaSlice<f32>>,
    /// Per-sequence argmax scratch, `[tokens][ARGMAX_BLOCKS]` each. The
    /// kernels themselves are geometry-free (see [`Self::lm_head`]'s
    /// `argmax`), so these are the only new allocation batched sampling needs.
    pub(super) batch_argmax_values: Option<CudaSlice<f32>>,
    pub(super) batch_argmax_indices: Option<CudaSlice<i32>>,
    /// One sampled id per sequence.
    pub(super) batch_argmax_out: Option<CudaSlice<i32>>,
    /// Every sequence's own position, published in one copy instead of
    /// `tokens` separate ones. Gated Attention's per-sequence loop reads a
    /// one-element view of this rather than the [`SequenceState`]'s own
    /// `d_position` — see [`Self::publish_batch_inputs`].
    pub(super) batch_positions: Option<CudaSlice<i32>>,
    /// Host staging for the copy above, pre-sized once so publishing a step
    /// never allocates (`AGENTS.md` rule 6).
    pub(super) batch_positions_host: Vec<i32>,
    /// `(t, h, w)` rotary triples for one image-overlapping prefill chunk,
    /// `3 * tokens` i32. Published by [`Self::publish_mrope`] and consumed
    /// by [`Self::body`]'s attention layers when [`Self::mrope_active`];
    /// 12 KiB at the deepest chunk shape, so it is allocated
    /// unconditionally rather than gated on vision being enabled.
    pub(super) d_mrope: CudaSlice<i32>,
    /// Whether the *next* pass rotates by [`Self::d_mrope`] instead of the
    /// per-sequence scalar. Never true on a captured pass — asserted at
    /// capture — so decode graphs always bind the scalar path.
    pub(super) mrope_active: bool,
    /// Device staging for image embedding rows, `tokens * hidden` f32,
    /// allocated by [`Self::enable_image_injection`] when the server loads
    /// an mmproj — text-only serving never allocates it. Rows are copied
    /// here at chunk-preparation time and replayed over the freshly
    /// embedded `hidden_state` inside [`Self::body`], right after the
    /// token-id gather whose placeholder rows they replace.
    pub(super) image_stage: Option<CudaSlice<f32>>,
    /// `(dst_token, stage_row, n_rows)` copies pending for the next pass.
    /// Always empty on a captured pass — asserted at capture.
    pub(super) staged_rows: SmallVec<[(usize, usize, usize); 4]>,
    /// Rows of [`Self::image_stage`] already claimed by `staged_rows`.
    pub(super) stage_used: usize,
    /// Stable pageable source used only while capturing the batch graph.
    pub(super) batch_zero_tokens: Vec<i32>,
    /// Fixed fork/join resources for the sequence-local part of batched
    /// attention. Created before serving and retained with captured graphs.
    pub(super) batch_attention: Option<BatchAttentionStreams>,

    /// Allocated by `enable_verify`, once per Gated DeltaNet layer.
    pub(super) verify_scratch: Option<Vec<GdnVerifyScratch>>,

    pub(super) report: ForwardReport,
}

impl Forward {
    /// Where this pass's device memory went.
    pub fn report(&self) -> ForwardReport {
        self.report
    }

    /// Positions this pass was built for.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Output vocabulary, and so the length of [`Self::logits`].
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Drop the repacked int8 weights, forcing every projection back to fp32.
    ///
    /// Exists so a differential test can run the *same shape* both ways and
    /// compare: the tensor-core path changes the numerics (activations are
    /// quantized to int8), and the golden capture is 19 tokens — below the
    /// threshold where that path engages — so the oracle gate alone would
    /// never exercise it. See `tests/int8_forward.rs`.
    ///
    /// Drops this shape's int8 handles. Shared attention repacks remain owned
    /// by the model so sibling shapes keep their independent choice; this
    /// shape cannot re-enable them without being rebuilt.
    ///
    /// Clears **both** mixers. Clearing only the Gated DeltaNet side would
    /// leave the ten Gated Attention layers on tensor cores in the supposed
    /// fp32 twin, and the differential test would silently stop covering them.
    ///
    /// Errs when a Gated DeltaNet projection has no stored-format copy to
    /// fall back to — the engine's own load (`arena_holds_entry`) keeps a
    /// Q8_0 one only as its repack. The twin needs a load filtered by
    /// [`arena_holds`](super::placement::arena_holds), which is what the test uses.
    pub fn disable_tensor_cores(&mut self) -> Result<(), ForwardError> {
        if let Some((slot, w)) = self
            .gdn_weights
            .iter()
            .enumerate()
            .find(|(_, w)| !w.stored_projections_resident())
        {
            let role = if w.qkv.is_none() {
                Role::GdnQkv
            } else if w.gate.is_none() {
                Role::GdnGate
            } else {
                Role::GdnOut
            };
            return Err(ForwardError::ProjectionNotResident { role, slot });
        }
        self.gdn_int8 = Arc::new(Vec::new());
        for block in &mut self.attention {
            block.disable_tensor_cores();
        }
        self.moe.disable_tensor_cores();
        Ok(())
    }

    /// Force decode off `attn_flash_decode_mma_wpo{4,2}` and back onto
    /// `attn_flash_decode_warp`'s per-key online softmax, in every attention
    /// block. Exists for `bench_decode`'s A/B lever; see
    /// `AttentionKernels::disable_decode_mma`.
    pub fn disable_decode_mma(&mut self) {
        for block in &mut self.attention {
            block.disable_decode_mma();
        }
    }

    /// Select which occupancy width the tensor-core decode kernel uses, in
    /// every attention block, if it is not disabled. `wpo` must be 2 or 4.
    /// Exists for `bench_decode`'s A/B lever.
    pub fn set_decode_mma_wpo(&mut self, wpo: usize) {
        for block in &mut self.attention {
            block.set_decode_mma_wpo(wpo);
        }
    }

    /// Whether this pass has the repacked int8 weights resident, in both
    /// mixers. A pass with one side repacked and not the other is a bug, so
    /// this reports the conjunction rather than either half.
    pub fn tensor_cores_enabled(&self) -> bool {
        self.gdn_int8.iter().any(Option::is_some)
            && self.attention.iter().all(|b| b.tensor_cores_enabled())
            && self.moe.tensor_cores_enabled()
    }

    /// Allocate carried state for one sequence of up to `max_seq` positions.
    ///
    /// The state is separate from the pass because a pass is built for a fixed
    /// token count and a sequence is not: prefill and decode are two `Forward`
    /// objects of different shapes over one [`SequenceState`]. See that type's
    /// module docs.
    pub fn new_state(
        &self,
        stream: &Arc<CudaStream>,
        max_seq: usize,
    ) -> Result<SequenceState, ForwardError> {
        SequenceState::new(stream, &self.gdn, &self.config, max_seq).map_err(ForwardError::State)
    }
}
