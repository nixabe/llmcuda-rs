//! How a worker serves, and what it is on.

use llmcuda_model::{DeviceBackend, SplitMode};
use smallvec::{SmallVec, smallvec};

/// Which speculative decoder a worker runs.
///
/// The draft *count* is deliberately absent: it comes from the scheduler,
/// which has to charge those tokens against its step budget whether or not
/// they are later accepted. Carrying it here too would let the two disagree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Speculation {
    /// One token per decode step, drafted by nothing.
    None,
    /// Suffix lookup over the sequence's own prompt and output.
    Ngram {
        /// Shortest suffix worth matching on.
        min: usize,
        /// Longest suffix matched before giving up.
        max: usize,
    },
    /// llama.cpp's `ngram-simple`: backward scan for the newest earlier
    /// occurrence of a fixed-length tail. The draft length (its `size_m`)
    /// is the scheduler's draft count, per the rule above.
    NgramSimple {
        /// Lookup n-gram length (llama.cpp `--spec-ngram-simple-size-n`).
        size_n: usize,
    },
    /// llama.cpp's `ngram-mod`: a hash table from n-gram to next token,
    /// shared by every sequence this worker serves. Its `n_max` is the
    /// scheduler's draft count.
    NgramMod {
        /// Lookup n-gram length (llama.cpp `--spec-ngram-mod-n-match`).
        n_match: usize,
        /// Drop any draft shorter than this (`--spec-ngram-mod-n-min`).
        n_min: usize,
    },
    /// llama.cpp's `ngram-map-k`: per-sequence key-n-gram map, drafting
    /// straight from the newest key match. Its `size_m` is the scheduler's
    /// draft count.
    NgramMapK {
        /// Key n-gram length (llama.cpp `--spec-ngram-map-k-size-n`).
        size_n: usize,
        /// Minimum key hits kept for llama.cpp parity (`--spec-ngram-map-k-min-hits`);
        /// the key-only draft path does not consult it, as upstream's does not.
        min_hits: u16,
    },
    /// llama.cpp's `ngram-map-k4v`: as `ngram-map-k`, but tracking up to
    /// four continuations per key and drafting only a dominant one.
    NgramMapK4v {
        /// Key n-gram length (llama.cpp `--spec-ngram-map-k4v-size-n`).
        size_n: usize,
        /// Minimum key hits before drafting (`--spec-ngram-map-k4v-min-hits`).
        min_hits: u16,
    },
    /// The model's own trained next-token-prediction head (GGUF block 40)
    /// drafts; the same batched verify pass the n-gram path uses accepts.
    /// Costs one extra layer's weights on the device and one draft-head
    /// KV cache per resident sequence.
    Mtp,
    /// A trained DFlash drafter (a separate GGUF, named in
    /// [`ServingConfig::dflash_gguf`]) in-fills a block of masked positions
    /// in one drafter pass per step; the same batched verify accepts.
    /// Costs the drafter's weights on the device and one six-layer draft
    /// KV cache per resident sequence.
    DFlash,
}

/// The bind-time knobs a worker cannot derive for itself.
///
/// Everything else the runtime needs — batch width, draft count, retention
/// interval — the worker reads off its own scheduler and cache
/// configuration, so those are not repeated here where they could disagree.
#[derive(Debug, Clone, PartialEq)]
pub struct ServingConfig {
    /// Tokens per chunked-prefill step.
    pub prefill_chunk: usize,
    /// This worker's pinned snapshot arena. No intervals disables retention,
    /// and with it prefix sharing.
    pub snapshot_slots: crate::cache::snapshots::SnapshotArenaSize,
    /// Checkpoints kept in the card's memory, for a model that takes them.
    pub vram_checkpoints: usize,
    /// Which speculative decoder to run.
    pub speculation: Speculation,
    /// The drafter's GGUF: required by [`Speculation::DFlash`], and by
    /// [`Speculation::Mtp`] for a model whose MTP block is a file of its own
    /// (`nemochonk`); ignored otherwise.
    pub dflash_gguf: Option<std::path::PathBuf>,
    /// Drop any draft shorter than this. Zero keeps every draft.
    pub draft_n_min: usize,
    /// Greedy confidence gate for the trained drafters: stop drafting at
    /// the first token whose probability under the drafter's own head
    /// falls below this. Zero disables the gate.
    pub draft_p_min: f32,
    /// `muse-glimmer` with a DFlash2 drafter: every decoding sequence
    /// drafts, and their drafts are checked together in one pass on the
    /// integer tensor cores. Without it a sequence drafts only while it
    /// decodes alone, checked in the decode step's own arithmetic.
    pub dflash_batched: bool,
    /// Vision tower (mmproj) GGUF, or `None` for text-only serving.
    pub mmproj: Option<std::path::PathBuf>,
    /// qwen4exp: a GGUF whose n-gram table replaces the model file's own.
    pub engram_table: Option<std::path::PathBuf>,
    /// qwen4exp: layers, from the first, whose routed experts stay in host
    /// memory.
    pub host_expert_layers: usize,
    /// qwen4exp: experts each of those layers keeps on the device.
    pub host_expert_cache: usize,
    /// Patch budget the vision tower is pre-allocated for.
    pub max_image_patches: usize,
    /// Cards of the worker the vision tower may be divided over.
    pub vision_cards: usize,
    /// Bytes of host memory for the rows of images lately encoded. The
    /// workers of an engine share the largest of theirs.
    pub image_row_bytes: usize,
    /// Longest prompt a decision request may carry (decision models only).
    pub decision_max_positions: usize,
}

impl ServingConfig {
    /// A configuration with the shipped snapshot budget and no drafting.
    pub fn new(prefill_chunk: usize) -> Self {
        Self {
            prefill_chunk,
            snapshot_slots: crate::cache::snapshots::SnapshotArenaSize::dense(
                crate::serving::runtime::DEFAULT_SNAPSHOT_SLOTS_PER_WORKER,
            ),
            vram_checkpoints: 0,
            speculation: Speculation::None,
            dflash_gguf: None,
            draft_n_min: 0,
            draft_p_min: 0.0,
            dflash_batched: false,
            mmproj: None,
            engram_table: None,
            host_expert_layers: 0,
            host_expert_cache: 0,
            max_image_patches: crate::serving::runtime::DEFAULT_MAX_IMAGE_PATCHES,
            vision_cards: 1,
            image_row_bytes: 0,
            decision_max_positions: crate::serving::runtime::DEFAULT_DECISION_MAX_POSITIONS,
        }
    }
}

/// Identifies a worker within the engine.
///
/// Distinct from a CUDA device ordinal, though in the normal configuration
/// they happen to coincide. Keeping them separate means the engine can run
/// fewer workers than there are GPUs, or be tested with no GPUs at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkerId(pub u32);

impl core::fmt::Display for WorkerId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "worker{}", self.0)
    }
}

/// A device a worker may have: a backend's, and which of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceId {
    pub backend: DeviceBackend,
    /// The backend's own number for it.
    pub ordinal: usize,
}

impl DeviceId {
    pub const fn cuda(ordinal: usize) -> Self {
        Self {
            backend: DeviceBackend::Cuda,
            ordinal,
        }
    }

    pub const fn hip(ordinal: usize) -> Self {
        Self {
            backend: DeviceBackend::Hip,
            ordinal,
        }
    }
}

impl core::fmt::Display for DeviceId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} device {}", self.backend, self.ordinal)
    }
}

/// The devices of one worker, in the order of their ranks, and how its model
/// lies on them.
///
/// Nearly always one, with the whole model: [`DeviceId`] converts to that.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Devices {
    pub backend: DeviceBackend,
    /// Never empty.
    ordinals: SmallVec<[usize; 4]>,
    split: SplitMode,
}

impl Devices {
    /// The devices `ordinals` of `backend`, sharing one model by `split`.
    /// One device has the whole of it, whatever `split` says.
    ///
    /// # Panics
    ///
    /// If there are none, one is there twice, or there are several and no
    /// split.
    pub fn sharing(
        backend: DeviceBackend,
        ordinals: impl IntoIterator<Item = usize>,
        split: SplitMode,
    ) -> Self {
        let ordinals: SmallVec<[usize; 4]> = ordinals.into_iter().collect();
        assert!(!ordinals.is_empty(), "a worker has a device");
        let twice = |(i, ordinal)| ordinals[..i].contains(ordinal);
        assert!(!ordinals.iter().enumerate().any(twice), "{ordinals:?}");
        let split = if ordinals.len() == 1 {
            SplitMode::None
        } else {
            assert!(split.is_split(), "{} devices, one model", ordinals.len());
            split
        };
        Self {
            backend,
            ordinals,
            split,
        }
    }

    /// The backend's own numbers for them, in the order of the ranks.
    pub fn ordinals(&self) -> &[usize] {
        &self.ordinals
    }

    /// How many there are.
    pub fn count(&self) -> usize {
        self.ordinals.len()
    }

    /// The first, or only, of them.
    pub fn first(&self) -> DeviceId {
        DeviceId {
            backend: self.backend,
            ordinal: self.ordinals[0],
        }
    }

    /// How the model lies on them: on one, whole.
    pub fn split(&self) -> SplitMode {
        self.split
    }
}

impl From<DeviceId> for Devices {
    fn from(device: DeviceId) -> Self {
        Self {
            backend: device.backend,
            ordinals: smallvec![device.ordinal],
            split: SplitMode::None,
        }
    }
}

impl core::fmt::Display for Devices {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let [ordinals @ .., last] = self.ordinals.as_slice() else {
            return Ok(());
        };
        if ordinals.is_empty() {
            return self.first().fmt(f);
        }
        write!(f, "{} devices ", self.backend)?;
        for ordinal in ordinals {
            write!(f, "{ordinal}+")?;
        }
        write!(f, "{last}, split by {}", self.split)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn devices_say_what_they_are() {
        let one = Devices::from(DeviceId::cuda(2));
        assert_eq!(one.to_string(), "CUDA device 2");
        // Split over one card is not split.
        let alone = Devices::sharing(DeviceBackend::Cuda, [2], SplitMode::Tensor);
        assert_eq!(alone, one);
        let two = Devices::sharing(DeviceBackend::Cuda, [2, 0], SplitMode::Layer);
        assert_eq!(two.to_string(), "CUDA devices 2+0, split by layer");
        assert_eq!((two.count(), two.first()), (2, DeviceId::cuda(2)));
        assert_eq!(
            (two.ordinals(), two.split()),
            (&[2, 0][..], SplitMode::Layer)
        );
    }

    #[test]
    #[should_panic(expected = "2 devices, one model")]
    fn several_devices_say_how_they_share() {
        Devices::sharing(DeviceBackend::Cuda, [0, 1], SplitMode::None);
    }
}
