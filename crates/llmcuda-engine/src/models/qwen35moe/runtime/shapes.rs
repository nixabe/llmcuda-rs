//! The steps of loading a model: what is built on the device once its
//! weights are, each every shape serving can ask for, so that none is
//! allocated on the hot path.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::GgufFile;
use llmcuda_model::ModelConfig;
use llmcuda_model::weights::Directory;
use tracing::debug;

use super::load::{DECISION_MAX_OPTIONS, DECISION_MAX_QUESTIONS};
use super::sequence::{DFlashRuntime, MtpRuntime};
use crate::DeviceWeights;
use crate::drafting::dflash::{DFlashForward, load_dflash_weights};
use crate::models::clef::head::{DecisionHead, DecisionLimits};
use crate::models::qwen35moe::block::gdn_verify::GdnSnapshotRing;
use crate::models::qwen35moe::block::mtp::MtpBlock;
use crate::models::qwen35moe::forward::{Forward, RMS_EPS_SUFFIX, ROPE_FREQ_BASE_SUFFIX};
use crate::models::qwen35moe::vision::cuda::{VisionForward, load_vision_weights};
use crate::serving::runtime::{DFlashServing, RuntimeError};

/// A model whose weights are resident, and the widths it is to serve.
pub(super) struct Loader<'a> {
    pub(super) device: usize,
    pub(super) started: Instant,
    pub(super) ctx: Arc<CudaContext>,
    pub(super) stream: Arc<CudaStream>,
    pub(super) file: &'a GgufFile,
    pub(super) directory: &'a Directory<'a>,
    pub(super) weights: &'a DeviceWeights,
    pub(super) config: &'a ModelConfig,
    /// The widest prefill pass.
    pub(super) prefill_chunk: usize,
    pub(super) retention_interval: usize,
    pub(super) max_batch: usize,
}

/// Verify passes by decode width, and a set of snapshot rings a decode slot.
type VerifyShapes = (Vec<Option<Forward>>, Vec<Vec<GdnSnapshotRing>>);

impl Loader<'_> {
    fn elapsed_ms(&self) -> f64 {
        self.started.elapsed().as_secs_f64() * 1e3
    }

    fn reshape(&self, pass: &Forward, tokens: usize) -> Result<Forward, RuntimeError> {
        Ok(pass.reshape(
            &self.ctx,
            &self.stream,
            self.file,
            self.directory,
            self.weights,
            tokens,
        )?)
    }

    /// Widths for the end of a prompt: the powers of two that are neither a
    /// decode width nor wider than 256.
    fn tail_widths(&self) -> impl Iterator<Item = usize> + use<> {
        let ceiling = self
            .prefill_chunk
            .min(self.retention_interval.max(1))
            .min(256);
        let widest_decode = self.max_batch;
        std::iter::successors(Some(2usize), |tail| Some(tail * 2))
            .take_while(move |tail| *tail <= ceiling)
            .filter(move |tail| *tail > widest_decode)
    }

    /// The widest pass, which every other shares its weights with.
    pub(super) fn prefill(&self) -> Result<Forward, RuntimeError> {
        let prefill = Forward::new(
            &self.ctx,
            &self.stream,
            self.file,
            self.directory,
            self.weights,
            self.config.clone(),
            self.prefill_chunk,
        )?;
        debug!(
            device = self.device,
            elapsed_ms = self.elapsed_ms(),
            tokens = self.prefill_chunk,
            "worker prefill shape ready"
        );
        Ok(prefill)
    }

    /// The pass of one retention interval, where the widest is not that.
    pub(super) fn retention_prefill(
        &self,
        prefill: &Forward,
    ) -> Result<Option<Forward>, RuntimeError> {
        let interval = self.retention_interval;
        (interval > 0 && interval != self.prefill_chunk)
            .then(|| self.reshape(prefill, interval))
            .transpose()
    }

    pub(super) fn prefill_tails(
        &self,
        prefill: &Forward,
    ) -> Result<Vec<(usize, Forward)>, RuntimeError> {
        let mut tails = Vec::new();
        for tail in self.tail_widths() {
            if tail != self.prefill_chunk && tail != self.retention_interval {
                tails.push((tail, self.reshape(prefill, tail)?));
            }
        }
        debug!(
            device = self.device,
            elapsed_ms = self.elapsed_ms(),
            tail_shapes = tails.len(),
            "worker prefill tail shapes ready"
        );
        Ok(tails)
    }

    /// Decode passes, indexed by batch width. Every serving width is built at
    /// startup, so switching N=1/N=2/N=3 never allocates on the decode hot
    /// path.
    pub(super) fn decode(&self, prefill: &Forward) -> Result<Vec<Option<Forward>>, RuntimeError> {
        let mut decode = Vec::with_capacity(self.max_batch + 1);
        decode.push(None);
        for width in 1..=self.max_batch {
            let mut pass = self.reshape(prefill, width)?;
            pass.enable_batch_decode(&self.ctx, &self.stream)?;
            decode.push(Some(pass));
        }
        debug!(
            device = self.device,
            elapsed_ms = self.elapsed_ms(),
            decode_shapes = self.max_batch,
            "worker decode shapes ready"
        );
        Ok(decode)
    }

    /// Speculative verify shapes: one pass per decode width at
    /// `width * window` tokens, plus one reusable ring set per decode slot.
    /// Only when drafting is configured and verified batched — the
    /// non-speculative baseline must not pay a byte or a branch for this.
    pub(super) fn verify(
        &self,
        prefill: &Forward,
        window: usize,
        gated: bool,
    ) -> Result<VerifyShapes, RuntimeError> {
        let mut verify: Vec<Option<Forward>> = Vec::with_capacity(self.max_batch + 1);
        verify.push(None);
        let mut verify_rings = Vec::new();
        if window >= 2 && !gated {
            for width in 1..=self.max_batch {
                let mut pass = self.reshape(prefill, width * window)?;
                pass.enable_batch_decode(&self.ctx, &self.stream)?;
                pass.enable_verify(&self.stream)?;
                verify.push(Some(pass));
            }
            for _ in 0..self.max_batch {
                verify_rings.push(prefill.new_verify_rings(&self.stream, window)?);
            }
            debug!(
                device = self.device,
                window,
                ring_bytes = verify_rings
                    .iter()
                    .flatten()
                    .map(GdnSnapshotRing::bytes)
                    .sum::<u64>(),
                "speculative verify shapes ready"
            );
        } else {
            verify.extend((1..=self.max_batch).map(|_| None));
        }
        Ok((verify, verify_rings))
    }

    /// The MTP draft head: one block per shape the serving loop can ask
    /// for. Prefill shapes catch the draft cache up chunk by chunk;
    /// widths `1..=max_batch` run the chained batch draft (and the
    /// narrow catch-up remainders, which is why they exist even though
    /// drafting itself only ever uses the scheduled decode width).
    pub(super) fn mtp(&self, drafts: usize) -> Result<MtpRuntime, RuntimeError> {
        let eps_key = self.config.hparam_key(RMS_EPS_SUFFIX);
        let rope_key = self.config.hparam_key(ROPE_FREQ_BASE_SUFFIX);
        let rms_eps = self
            .file
            .get_f32(&eps_key)
            .ok_or_else(|| RuntimeError::Schema(eps_key.clone()))?;
        let rope_theta = self
            .file
            .get_f32(&rope_key)
            .ok_or_else(|| RuntimeError::Schema(rope_key.clone()))?;
        // Width shapes first, with the LM head — drafting needs it.
        // Prefill shapes follow without one; a duplicate token count
        // (e.g. a prefill remainder equal to a draft width) keeps the
        // LM-head variant, whose extra argmax on a catch-up call is
        // harmless. All reshapes share the first block's one upload of
        // the block-40 expert weights.
        let first = MtpBlock::new(
            &self.ctx,
            &self.stream,
            self.file,
            self.directory,
            self.weights,
            self.config,
            1,
            rms_eps,
            rope_theta,
            true,
        )?;
        let mut shapes = vec![(1usize, first)];
        let want = |tokens: usize,
                    lm_head: bool,
                    shapes: &mut Vec<(usize, MtpBlock)>|
         -> Result<(), RuntimeError> {
            if shapes.iter().all(|(t, _)| *t != tokens) {
                let block = shapes[0].1.reshape(
                    &self.ctx,
                    &self.stream,
                    self.file,
                    self.directory,
                    self.weights,
                    self.config,
                    tokens,
                    rms_eps,
                    rope_theta,
                    lm_head,
                )?;
                shapes.push((tokens, block));
            }
            Ok(())
        };
        for width in 2..=self.max_batch {
            want(width, true, &mut shapes)?;
        }
        want(self.prefill_chunk, false, &mut shapes)?;
        if self.retention_interval > 0 {
            want(self.retention_interval, false, &mut shapes)?;
        }
        for tail in self.tail_widths() {
            want(tail, false, &mut shapes)?;
        }
        let hidden = self.config.hidden_size as usize;
        let max_shape = shapes
            .iter()
            .map(|(t, _)| *t)
            .max()
            .expect("at least the chunk shape exists");
        debug!(
            device = self.device,
            elapsed_ms = self.elapsed_ms(),
            shapes = shapes.len(),
            drafts,
            "MTP draft head resident"
        );
        Ok(MtpRuntime {
            shapes,
            h: Cuda::alloc_zeros::<f32>(&self.stream, max_shape * hidden)?,
            positions: Cuda::alloc_zeros::<i32>(&self.stream, self.max_batch)?,
            pos_host: vec![0; self.max_batch],
            drafts,
            hidden,
            config: self.config.clone(),
        })
    }

    /// The DFlash drafter: its own small GGUF, resident next to the
    /// target, sharing the target's embedding table and LM head by
    /// alias. The trained block bounds the draft count — a count the
    /// drafter cannot fill would silently draft garbage tails, so it is
    /// refused here where the message can name both numbers.
    pub(super) fn dflash(
        &self,
        serving: &DFlashServing,
        window: usize,
    ) -> Result<DFlashRuntime, RuntimeError> {
        let dfile = GgufFile::open(&serving.gguf)?;
        let dconfig = llmcuda_model::DFlashConfig::from_gguf(&dfile, self.config)
            .map_err(|e| RuntimeError::Schema(e.to_string()))?;
        if serving.drafts > dconfig.max_draft_tokens() as usize {
            return Err(RuntimeError::Schema(format!(
                "draft count {} exceeds the drafter's trained block ({} drafts max)",
                serving.drafts,
                dconfig.max_draft_tokens(),
            )));
        }
        let dweights = load_dflash_weights(&self.stream, &dfile, &dconfig)?;
        let drafter_bytes = dweights.bytes;
        let ctx_tokens = self
            .prefill_chunk
            .max(self.retention_interval)
            .max(self.max_batch * window);
        let fwd = DFlashForward::new(
            &self.ctx,
            &self.stream,
            self.weights,
            dweights,
            ctx_tokens,
            // Verify injection reads from row `s * window`; the last
            // sequence's offset is the slack the aux buffer needs.
            self.max_batch.saturating_sub(1) * window,
            self.config.vocab_size as usize,
        )?;
        let mut tap_at = vec![None; self.config.num_layers as usize];
        for (k, &t) in dconfig.target_layers.iter().enumerate() {
            // Tap k is the residual stream *entering* layer t: the
            // `Moe` waypoint of layer t - 1 (t >= 2 by checkpoint).
            tap_at[t as usize - 1] = Some(k);
        }
        debug!(
            device = self.device,
            elapsed_ms = self.elapsed_ms(),
            drafter_bytes,
            drafts = serving.drafts,
            "DFlash drafter resident"
        );
        Ok(DFlashRuntime {
            fwd,
            drafts: serving.drafts,
            tap_at,
        })
    }

    /// The vision tower: opt-in via --mmproj.
    pub(super) fn vision(
        &self,
        path: &Path,
        max_image_patches: usize,
    ) -> Result<VisionForward, RuntimeError> {
        let vision_file = GgufFile::open(path)?;
        let vision_cfg = llmcuda_model::VisionConfig::from_gguf(&vision_file, self.config)
            .map_err(|e| RuntimeError::Vision(e.to_string()))?;
        let vision_weights =
            load_vision_weights(&vision_file, &vision_cfg, false).map_err(RuntimeError::Vision)?;
        let tower = VisionForward::new(
            &self.ctx,
            Arc::clone(&self.stream),
            &vision_cfg,
            &vision_weights,
            max_image_patches.max(vision_cfg.merge_factor() as usize),
        )
        .map_err(|e| RuntimeError::Vision(e.to_string()))?;
        debug!(
            device = self.device,
            elapsed_ms = self.elapsed_ms(),
            max_image_patches,
            "vision tower resident"
        );
        Ok(tower)
    }

    pub(super) fn decision_head(&self, max_positions: usize) -> Result<DecisionHead, RuntimeError> {
        let head = DecisionHead::load(
            &self.ctx,
            &self.stream,
            self.file,
            self.config,
            DecisionLimits {
                max_positions,
                max_questions: DECISION_MAX_QUESTIONS,
                max_options: DECISION_MAX_OPTIONS,
            },
        )
        .map_err(|e| RuntimeError::Decision(e.to_string()))?;
        debug!(
            device = self.device,
            elapsed_ms = self.elapsed_ms(),
            max_positions,
            "decision head resident"
        );
        Ok(head)
    }
}
