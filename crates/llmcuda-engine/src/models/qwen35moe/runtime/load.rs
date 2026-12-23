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
use crate::DeviceWeights;
use crate::cache::snapshots::SnapshotArena;
use crate::drafting::dflash::{DFlashForward, load_dflash_weights};
use crate::models::qwen35moe::block::gdn_verify::GdnSnapshotRing;
use crate::models::qwen35moe::block::mtp::MtpBlock;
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
        device_ordinal: usize,
        model_path: &Path,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        let RuntimeConfig {
            prefill_chunk,
            max_batch,
            spec,
            mtp_drafts,
            dflash: dflash_serving,
            draft_n_min,
            draft_p_min,
            retention_interval,
            snapshot_slots,
            sequence_ceiling: _,
            stop_on_eos,
            mmproj,
            engram_table: _,
            host_expert_layers: _,
            host_expert_cache: _,
            max_image_patches,
            decision_max_positions,
        } = runtime;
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
        let mut eos_tokens: SmallVec<[i32; 2]> = SmallVec::new();
        if stop_on_eos {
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
        }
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
        let prefill = Forward::new(
            &ctx,
            &stream,
            &file,
            &directory,
            &weights,
            config.clone(),
            prefill_chunk,
        )?;
        debug!(
            device = device_ordinal,
            elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
            tokens = prefill_chunk,
            "worker prefill shape ready"
        );
        let retention_prefill = if retention_interval > 0 && retention_interval != prefill_chunk {
            Some(prefill.reshape(
                &ctx,
                &stream,
                &file,
                &directory,
                &weights,
                retention_interval,
            )?)
        } else {
            None
        };
        let tail_ceiling = prefill_chunk.min(retention_interval.max(1)).min(256);
        let mut prefill_tails = Vec::new();
        let mut tail = 2usize;
        while tail <= tail_ceiling {
            if tail > max_batch && tail != prefill_chunk && tail != retention_interval {
                prefill_tails.push((
                    tail,
                    prefill.reshape(&ctx, &stream, &file, &directory, &weights, tail)?,
                ));
            }
            tail *= 2;
        }
        debug!(
            device = device_ordinal,
            elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
            tail_shapes = prefill_tails.len(),
            "worker prefill tail shapes ready"
        );

        // Index by batch width. Every serving width is built at startup, so
        // switching N=1/N=2/N=3 never allocates on the decode hot path.
        let mut decode = Vec::with_capacity(max_batch + 1);
        decode.push(None);
        for width in 1..=max_batch {
            let mut pass = prefill.reshape(&ctx, &stream, &file, &directory, &weights, width)?;
            pass.enable_batch_decode(&ctx, &stream)?;
            decode.push(Some(pass));
        }
        debug!(
            device = device_ordinal,
            elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
            decode_shapes = max_batch,
            "worker decode shapes ready"
        );
        let graphs = (0..=max_batch).map(|_| None).collect();

        // Speculative verify shapes: one pass per decode width at
        // `width * (1 + draft_tokens)` tokens, plus one reusable ring set
        // per decode slot. Only when drafting is configured — the
        // non-speculative baseline must not pay a byte or a branch for
        // this — and `LLMCUDA_NGRAM_GATED` keeps the old round-gated
        // behavior for A/B measurement.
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
        let mut verify: Vec<Option<Forward>> = Vec::with_capacity(max_batch + 1);
        verify.push(None);
        let mut verify_rings = Vec::new();
        if window >= 2 && !gated {
            for width in 1..=max_batch {
                let mut pass =
                    prefill.reshape(&ctx, &stream, &file, &directory, &weights, width * window)?;
                pass.enable_batch_decode(&ctx, &stream)?;
                pass.enable_verify(&stream)?;
                verify.push(Some(pass));
            }
            for _ in 0..max_batch {
                verify_rings.push(prefill.new_verify_rings(&stream, window)?);
            }
            debug!(
                device = device_ordinal,
                window,
                ring_bytes = verify_rings
                    .iter()
                    .flatten()
                    .map(GdnSnapshotRing::bytes)
                    .sum::<u64>(),
                "speculative verify shapes ready"
            );
        } else {
            verify.extend((1..=max_batch).map(|_| None));
        }

        // The MTP draft head: one block per shape the serving loop can ask
        // for. Prefill shapes catch the draft cache up chunk by chunk;
        // widths `1..=max_batch` run the chained batch draft (and the
        // narrow catch-up remainders, which is why they exist even though
        // drafting itself only ever uses the scheduled decode width).
        let mtp = if mtp_drafts > 0 {
            let eps_key = config.hparam_key(crate::models::qwen35moe::forward::RMS_EPS_SUFFIX);
            let rope_key =
                config.hparam_key(crate::models::qwen35moe::forward::ROPE_FREQ_BASE_SUFFIX);
            let rms_eps = file
                .get_f32(&eps_key)
                .ok_or_else(|| RuntimeError::Schema(eps_key.clone()))?;
            let rope_theta = file
                .get_f32(&rope_key)
                .ok_or_else(|| RuntimeError::Schema(rope_key.clone()))?;
            // Width shapes first, with the LM head — drafting needs it.
            // Prefill shapes follow without one; a duplicate token count
            // (e.g. a prefill remainder equal to a draft width) keeps the
            // LM-head variant, whose extra argmax on a catch-up call is
            // harmless. All reshapes share the first block's one upload of
            // the block-40 expert weights.
            let first = MtpBlock::new(
                &ctx, &stream, &file, &directory, &weights, &config, 1, rms_eps, rope_theta, true,
            )?;
            let mut shapes = vec![(1usize, first)];
            let want = |tokens: usize,
                        lm_head: bool,
                        shapes: &mut Vec<(usize, MtpBlock)>|
             -> Result<(), RuntimeError> {
                if shapes.iter().all(|(t, _)| *t != tokens) {
                    let block = shapes[0].1.reshape(
                        &ctx, &stream, &file, &directory, &weights, &config, tokens, rms_eps,
                        rope_theta, lm_head,
                    )?;
                    shapes.push((tokens, block));
                }
                Ok(())
            };
            for width in 2..=max_batch {
                want(width, true, &mut shapes)?;
            }
            want(prefill_chunk, false, &mut shapes)?;
            if retention_interval > 0 {
                want(retention_interval, false, &mut shapes)?;
            }
            let tail_ceiling = prefill_chunk.min(retention_interval.max(1)).min(256);
            let mut tail = 2usize;
            while tail <= tail_ceiling {
                if tail > max_batch {
                    want(tail, false, &mut shapes)?;
                }
                tail *= 2;
            }
            let hidden = config.hidden_size as usize;
            let max_shape = shapes
                .iter()
                .map(|(t, _)| *t)
                .max()
                .expect("at least the chunk shape exists");
            debug!(
                device = device_ordinal,
                elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
                shapes = shapes.len(),
                drafts = mtp_drafts,
                "MTP draft head resident"
            );
            Some(MtpRuntime {
                shapes,
                h: Cuda::alloc_zeros::<f32>(&stream, max_shape * hidden)?,
                positions: Cuda::alloc_zeros::<i32>(&stream, max_batch)?,
                pos_host: vec![0; max_batch],
                drafts: mtp_drafts,
                hidden,
                config: config.clone(),
            })
        } else {
            None
        };

        // The DFlash drafter: its own small GGUF, resident next to the
        // target, sharing the target's embedding table and LM head by
        // alias. The trained block bounds the draft count — a count the
        // drafter cannot fill would silently draft garbage tails, so it is
        // refused here where the message can name both numbers.
        let dflash = match &dflash_serving {
            Some(serving) => {
                let dfile = GgufFile::open(&serving.gguf)?;
                let dconfig = llmcuda_model::DFlashConfig::from_gguf(&dfile, &config)
                    .map_err(|e| RuntimeError::Schema(e.to_string()))?;
                if serving.drafts > dconfig.max_draft_tokens() as usize {
                    return Err(RuntimeError::Schema(format!(
                        "draft count {} exceeds the drafter's trained block ({} drafts max)",
                        serving.drafts,
                        dconfig.max_draft_tokens(),
                    )));
                }
                let dweights = load_dflash_weights(&stream, &dfile, &dconfig)?;
                let drafter_bytes = dweights.bytes;
                let ctx_tokens = prefill_chunk
                    .max(retention_interval)
                    .max(max_batch * window);
                let fwd = DFlashForward::new(
                    &ctx,
                    &stream,
                    &weights,
                    dweights,
                    ctx_tokens,
                    // Verify injection reads from row `s * window`; the last
                    // sequence's offset is the slack the aux buffer needs.
                    max_batch.saturating_sub(1) * window,
                    config.vocab_size as usize,
                )?;
                let mut tap_at = vec![None; config.num_layers as usize];
                for (k, &t) in dconfig.target_layers.iter().enumerate() {
                    // Tap k is the residual stream *entering* layer t: the
                    // `Moe` waypoint of layer t - 1 (t >= 2 by checkpoint).
                    tap_at[t as usize - 1] = Some(k);
                }
                debug!(
                    device = device_ordinal,
                    elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
                    drafter_bytes,
                    drafts = serving.drafts,
                    "DFlash drafter resident"
                );
                Some(DFlashRuntime {
                    fwd,
                    drafts: serving.drafts,
                    tap_at,
                })
            }
            None => None,
        };

        // Vision tower: opt-in via --mmproj. Loading enables image-row
        // staging on every prefill-capable shape; text-only serving skips
        // all of it, which is what keeps the baseline untouched by
        // construction.
        let vision = match &mmproj {
            Some(path) => {
                let vision_file = GgufFile::open(path)?;
                let vision_cfg = llmcuda_model::VisionConfig::from_gguf(&vision_file, &config)
                    .map_err(|e| RuntimeError::Vision(e.to_string()))?;
                let vision_weights = crate::models::qwen35moe::vision::cuda::load_vision_weights(
                    &vision_file,
                    &vision_cfg,
                )
                .map_err(RuntimeError::Vision)?;
                let tower = VisionForward::new(
                    &ctx,
                    Arc::clone(&stream),
                    &vision_cfg,
                    &vision_weights,
                    max_image_patches.max(vision_cfg.merge_factor() as usize),
                )
                .map_err(|e| RuntimeError::Vision(e.to_string()))?;
                debug!(
                    device = device_ordinal,
                    elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
                    max_image_patches,
                    "vision tower resident"
                );
                Some(tower)
            }
            None => None,
        };

        let decision_head = if config.has::<llmcuda_model::DecisionConfig>() {
            let head = crate::models::clef::head::DecisionHead::load(
                &ctx,
                &stream,
                &file,
                &config,
                crate::models::clef::head::DecisionLimits {
                    max_positions: decision_max_positions,
                    max_questions: DECISION_MAX_QUESTIONS,
                    max_options: DECISION_MAX_OPTIONS,
                },
            )
            .map_err(|e| RuntimeError::Decision(e.to_string()))?;
            debug!(
                device = device_ordinal,
                elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
                max_positions = decision_max_positions,
                "decision head resident"
            );
            Some(head)
        } else {
            None
        };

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
