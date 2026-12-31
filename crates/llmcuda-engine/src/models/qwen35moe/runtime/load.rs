//! The runtime, and loading a model onto its device.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::GgufFile;
use llmcuda_model::ModelConfig;
use llmcuda_model::weights::WeightSchema;
use llmcuda_sched::request::RequestId;
use llmcuda_sched::spec::{SelfSpecConfig, SelfSpecFactory};
use smallvec::SmallVec;
use tracing::debug;

use super::prefill::widest_prefill_pass;
use super::sequence::{DFlashRuntime, MtpRuntime, RuntimeSequence};
use super::shapes::Loader;
use crate::DeviceWeights;
use crate::cache::snapshots::SnapshotArena;

use crate::models::qwen35moe::block::gdn_verify::GdnSnapshotRing;
use crate::models::qwen35moe::forward::{
    BatchStepGraph, Forward, arena_holds_model_entry, host_holds,
};
use crate::models::qwen35moe::vision::cuda::VisionForward;
use crate::serving::runtime::{RuntimeConfig, RuntimeError};

/// One card's context, stream, weights, prebuilt shapes, and sequence states.
pub(crate) struct Qwen35MoeRuntime {
    /// Held, never read: what everything below was made in.
    _ctx: Arc<CudaContext>,
    pub(super) stream: Arc<CudaStream>,
    pub(super) prefill: Forward,
    pub(super) retention_prefill: Option<Forward>,
    pub(super) prefill_tails: Vec<(usize, Forward)>,
    pub(super) decode: Vec<Option<Forward>>,
    pub(super) graphs: Vec<Option<(SmallVec<[RequestId; 3]>, BatchStepGraph)>>,
    /// Speculative verify passes, indexed by decode width like `decode`.
    /// Empty `None`s when drafting is off (or `LLMCUDA_NGRAM_GATED` forces
    /// the round-gated fallback), so the non-speculative baseline allocates
    /// and runs nothing new.
    pub(super) verify: Vec<Option<Forward>>,
    /// One reusable set of per-layer GDN snapshot rings per decode slot.
    /// Rings are step-scratch, not sequence state: a verify step borrows
    /// `[..width]` and every ring is dead again once the step commits.
    pub(super) verify_rings: Vec<Vec<GdnSnapshotRing>>,
    /// Verify window width: `1 + draft_tokens`. Zero when drafting is off.
    pub(super) window: usize,
    /// The MTP draft head, present when requested and its tensors exist — the
    /// non-speculative baseline allocates and runs none of this.
    pub(super) mtp: Option<MtpRuntime>,
    /// The DFlash drafter, present iff one was configured. Same rule: off
    /// means nothing allocated, nothing run.
    pub(super) dflash: Option<DFlashRuntime>,
    /// See [`RuntimeConfig::draft_n_min`] / [`RuntimeConfig::draft_p_min`].
    pub(super) draft_n_min: usize,
    pub(super) draft_p_min: f32,
    /// Held, never read: the passes hold their own handles into it.
    _weights: DeviceWeights,
    pub(super) sequences: HashMap<RequestId, RuntimeSequence>,
    pub(super) prefill_chunk: usize,
    pub(super) max_batch: usize,
    pub(super) vocab: u32,
    pub(super) spec: Option<SelfSpecFactory>,
    pub(super) retention_interval: usize,
    pub(super) snapshot_arena: SnapshotArena,
    pub(super) sampled: Vec<i32>,
    /// One logits row copied back for host-side sampling, and the candidate
    /// scratch the sampler filters in. Both are pre-sized at load so the
    /// sampling path allocates nothing per token (AGENTS.md rule 6).
    pub(super) host_logits: crate::models::qwen35moe::forward::HostLogits,
    pub(super) sample_scratch: Vec<(f32, u32)>,
    pub(super) eos_tokens: SmallVec<[i32; 2]>,
    /// The vision tower, present iff an mmproj was configured.
    pub(super) vision: Option<VisionForward>,
    /// Reused host buffer for per-chunk `(t, h, w)` rotary triples
    /// (AGENTS.md rule 6: no per-chunk allocation).
    pub(super) mrope_host: Vec<i32>,
    /// Residual stream width.
    pub(super) hidden: usize,
    /// The decision head, present iff the model declares one (`clef`).
    pub(super) decision_head: Option<crate::models::clef::head::DecisionHead>,
}

/// Questions a decision request may carry.
pub const DECISION_MAX_QUESTIONS: usize = 256;

/// Options across all questions of a decision request.
pub const DECISION_MAX_OPTIONS: usize = 4096;

impl Qwen35MoeRuntime {
    // An unoptimized build of this function keeps every pass, cache and
    // drafter it constructs in its own frame slot before moving it into
    // `Self`, about 0.8 MB in all. It runs once, on the thread that starts
    // the device, and the engine is built and tested in release, where the
    // moves are elided. `unknown_lints` because the lint is newer than some
    // nightlies this workspace is still built with.
    #[allow(unknown_lints, clippy::large_unopt_stack_frames)]
    pub fn load(
        model_path: &Path,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        let RuntimeConfig {
            devices,
            prefill_chunk,
            max_batch,
            spec,
            mtp_drafts,
            mtp_gguf: _,
            dflash: dflash_serving,
            draft_n_min,
            draft_p_min,
            retention_interval,
            snapshot_slots,
            vram_checkpoints: _,
            sequence_ceiling: _,
            stop_on_eos,
            mmproj,
            engram_table: _,
            host_expert_layers: _,
            host_expert_cache: _,
            max_image_patches,
            // Its tower is on one card.
            vision_cards: _,
            decision_max_positions,
        } = runtime;
        let device_ordinal = devices.first().ordinal;
        let load_started = Instant::now();
        if prefill_chunk == 0 {
            return Err(RuntimeError::ZeroPrefillChunk);
        }
        if max_batch == 0 {
            return Err(RuntimeError::ZeroBatchWidth);
        }
        let prefill_chunk = widest_prefill_pass(
            prefill_chunk,
            retention_interval,
            config.has::<llmcuda_model::DecisionConfig>(),
        );
        // An opened device orders work by stream submission and nothing
        // else, which graph capture needs: an ordering event the backend
        // inserted for itself would be recorded into the graph.
        let ctx = Cuda::open(device_ordinal)?;
        let stream = Cuda::new_stream(&ctx)?;

        let snapshot_arena =
            SnapshotArena::new::<Cuda>(&ctx, &config, retention_interval.max(1), snapshot_slots)?;
        debug!(
            device = device_ordinal,
            intervals = snapshot_arena.capacity(),
            bytes_per_interval = snapshot_arena.bytes_per_interval(),
            states = snapshot_arena.state_capacity(),
            bytes_per_state = snapshot_arena.bytes_per_state(),
            "worker pinned snapshot arena ready"
        );

        let file = GgufFile::open(model_path)?;
        // Recheck at worker bind as well: callers can bypass server preflight,
        // and the model file can change between preflight and binding.
        let mtp_drafts = if mtp_drafts > 0 && !config.mtp_available(&file) {
            tracing::warn!("MTP disabled: GGUF is missing required MTP tensors");
            0
        } else {
            mtp_drafts
        };
        let eos_tokens = if stop_on_eos {
            end_of_turn_tokens(&file, &config)
        } else {
            SmallVec::new()
        };
        // MTP serving needs the last block's tensors in the directory; its
        // feed-forward weights stay out of the arena either way
        // (`arena_holds_for`) and are uploaded exactly once by the first
        // `MtpBlock` below.
        let schema = if mtp_drafts > 0 {
            WeightSchema::with_mtp(&config)
        } else {
            WeightSchema::new(&config)
        };
        let directory = schema
            .resolve(&file)
            .map_err(|errors| RuntimeError::Schema(format!("{errors:?}")))?;
        let (weights, _) = DeviceWeights::load_placed(
            &ctx,
            &stream,
            &file,
            &directory,
            |role, ty| arena_holds_model_entry(&config, role, ty),
            |role| host_holds(&config, role),
        )?;
        debug!(
            device = device_ordinal,
            elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
            "worker weights resident"
        );
        let loader = Loader {
            device: device_ordinal,
            started: load_started,
            ctx: Arc::clone(&ctx),
            stream: Arc::clone(&stream),
            file: &file,
            directory: &directory,
            weights: &weights,
            config: &config,
            prefill_chunk,
            retention_interval,
            max_batch,
        };
        let prefill = loader.prefill()?;
        let retention_prefill = loader.retention_prefill(&prefill)?;
        let prefill_tails = loader.prefill_tails(&prefill)?;
        let decode = loader.decode(&prefill)?;
        let graphs = (0..=max_batch).map(|_| None).collect();

        let window = if mtp_drafts > 0 {
            mtp_drafts + 1
        } else if let Some(serving) = &dflash_serving {
            serving.drafts + 1
        } else {
            spec.map_or(0, |config| config.max_draft_tokens() + 1)
        };
        // The gating env is the legacy n-gram A/B lever only: the other
        // drafters have no round-gated fallback (`ngram-mod`/`ngram-map-*`
        // additionally need the verify path's accept feedback), so they
        // always verify batched.
        let gated = matches!(spec, Some(SelfSpecConfig::Ngram(_)))
            && mtp_drafts == 0
            && dflash_serving.is_none()
            && std::env::var_os("LLMCUDA_NGRAM_GATED").is_some();
        let (verify, verify_rings) = loader.verify(&prefill, window, gated)?;
        let mtp = (mtp_drafts > 0)
            .then(|| loader.mtp(mtp_drafts))
            .transpose()?;
        let dflash = dflash_serving
            .as_ref()
            .map(|serving| loader.dflash(serving, window))
            .transpose()?;
        let vision = mmproj
            .as_deref()
            .map(|path| loader.vision(path, max_image_patches))
            .transpose()?;
        let decision_head = config
            .has::<llmcuda_model::DecisionConfig>()
            .then(|| loader.decision_head(decision_max_positions))
            .transpose()?;

        let host_logits = crate::models::qwen35moe::forward::HostLogits::new(
            &stream,
            config.vocab_size as usize,
        )?;
        let mut this = Self {
            _ctx: ctx,
            stream,
            prefill,
            retention_prefill,
            prefill_tails,
            decode,
            graphs,
            verify,
            verify_rings,
            window,
            mtp,
            dflash,
            draft_n_min,
            draft_p_min,
            _weights: weights,
            sequences: HashMap::with_capacity(max_batch),
            prefill_chunk,
            max_batch,
            vocab: config.vocab_size,
            spec: spec.map(SelfSpecFactory::new),
            retention_interval,
            snapshot_arena,
            sampled: Vec::with_capacity(max_batch),
            host_logits,
            sample_scratch: Vec::with_capacity(config.vocab_size as usize),
            eos_tokens,
            vision,
            mrope_host: Vec::new(),
            hidden: config.hidden_size as usize,
            decision_head,
        };
        // Loading a tower enables image-row staging on every prefill-capable
        // shape; text-only serving skips all of it, which is what keeps the
        // baseline untouched by construction.
        if this.vision.is_some() {
            let stream = Arc::clone(&this.stream);
            this.prefill.enable_image_injection(&stream)?;
            if let Some(fwd) = this.retention_prefill.as_mut() {
                fwd.enable_image_injection(&stream)?;
            }
            for (_, fwd) in this.prefill_tails.iter_mut() {
                fwd.enable_image_injection(&stream)?;
            }
            for fwd in this.decode.iter_mut().flatten() {
                fwd.enable_image_injection(&stream)?;
            }
        }
        Ok(this)
    }
}

/// The tokens that end a reply.
fn end_of_turn_tokens(file: &GgufFile, config: &ModelConfig) -> SmallVec<[i32; 2]> {
    let mut eos_tokens: SmallVec<[i32; 2]> = SmallVec::new();
    if let Some(token) = file.get_u32("tokenizer.ggml.eos_token_id") {
        eos_tokens.push(token as i32);
    }
    if config.has::<llmcuda_model::K2Config>()
        && let Some(tokens) = file.get_string_array("tokenizer.ggml.tokens")
        && let Some(id) = tokens.iter().position(|t| t == "<|ifm|im_end|>")
    {
        let id = id as i32;
        if !eos_tokens.contains(&id) {
            eos_tokens.push(id);
        }
    }
    eos_tokens
}
