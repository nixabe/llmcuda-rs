//! What each model can be served with, on each backend.
//!
//! One [`Features`] an architecture and backend, given by the model's own
//! module: the two forwards of a model differ in what they do, so neither
//! list follows from the other. The server refuses by these what a model
//! does not take, and the launcher greys it out by the same lists.

use crate::{ARCHITECTURES, Architecture, KvCacheTypes, SplitModes};

/// What a device is driven through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceBackend {
    Cuda,
    /// ROCm.
    Hip,
}

impl DeviceBackend {
    pub const ALL: [Self; 2] = [Self::Cuda, Self::Hip];

    /// What the command line calls it.
    pub const fn flag(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Hip => "hip",
        }
    }
}

impl core::str::FromStr for DeviceBackend {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|backend| backend.flag() == s)
            .ok_or_else(|| format!("unknown backend `{s}`"))
    }
}

impl core::fmt::Display for DeviceBackend {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Cuda => "CUDA",
            Self::Hip => "HIP",
        })
    }
}

/// Which formats a growing attention cache can be held in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheFormats {
    /// Binary16 only.
    F16,
    /// Binary16 or q8_0, keys and values alike.
    Alike,
    /// Binary16 or q8_0, chosen for keys and for values apart.
    Apart,
}

impl CacheFormats {
    /// Whether a q8_0 cache is one of them.
    pub const fn quantized(self) -> bool {
        !matches!(self, Self::F16)
    }

    /// Whether `types` is one of them.
    pub fn take(self, types: KvCacheTypes) -> bool {
        match self {
            Self::F16 => !types.is_quantized(),
            Self::Alike => types.k == types.v,
            Self::Apart => true,
        }
    }
}

/// What a model can draft with. Whether a file holds an MTP block is the
/// file's to say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Drafters {
    /// Lookup in the sequence's own tokens, in all its forms.
    pub ngram: bool,
    /// The file's own MTP block.
    pub mtp: bool,
    /// A trained drafter in a file of its own: DFlash, DFlash2 or DSpark,
    /// by the model.
    pub trained: bool,
}

/// What is left of a sequence for a later request to resume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixReuse {
    /// Nothing.
    None,
    /// Snapshots in host memory, which any card can resume.
    Snapshots,
    /// The sequence itself on its card, with checkpoints in host memory of
    /// what its caches do not hold.
    Checkpoints,
}

/// What one model can be served with on one backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Features {
    /// Images, with a projector file.
    pub images: bool,
    /// Video, with the same file.
    pub video: bool,
    /// The vision tower on the device only while it encodes.
    pub vision_on_demand: bool,
    /// Formats of the caches that grow with the sequence.
    pub cache: CacheFormats,
    /// A q8_0 format for sliding-window ring caches.
    pub ring_q8: bool,
    /// The token embedding table in host memory.
    pub host_embeddings: bool,
    /// A choice of where the n-gram table is held.
    pub ngram_table: bool,
    /// An n-gram table from a file of its own.
    pub ngram_table_file: bool,
    /// Routed experts of some layers in host memory.
    pub host_experts: bool,
    pub drafters: Drafters,
    /// An MTP block to draft with, in a file of its own. [`Drafters::mtp`]
    /// is one in the model's.
    pub mtp_file: bool,
    /// Every sequence's drafts verified in one pass.
    pub batched_drafts: bool,
    /// A bound on the positions a trained drafter keeps.
    pub draft_context: bool,
    /// The chat format is the file's template and nothing else.
    pub needs_template: bool,
    /// Scores answer options in place of generating text.
    pub decisions: bool,
    pub reuse: PrefixReuse,
    /// Checkpoints of its sequences in the card's own memory.
    pub vram_checkpoints: bool,
    /// The most sequences a worker can hold.
    pub max_slots: u32,
    /// One copy of the model on several cards.
    pub split: SplitModes,
    /// The part of the time, in percent, that generating sessions keep beside
    /// a prompt that is loading, where the user does not say.
    pub decode_share: u32,
}

impl Features {
    /// The Qwen3.5 family's, on CUDA.
    pub(crate) const QWEN35: Self = Self {
        images: true,
        video: false,
        vision_on_demand: false,
        cache: CacheFormats::F16,
        ring_q8: false,
        host_embeddings: false,
        ngram_table: false,
        ngram_table_file: false,
        host_experts: false,
        drafters: Drafters {
            ngram: true,
            mtp: true,
            trained: true,
        },
        mtp_file: false,
        batched_drafts: false,
        draft_context: false,
        needs_template: false,
        decisions: false,
        reuse: PrefixReuse::Snapshots,
        vram_checkpoints: false,
        max_slots: u32::MAX,
        split: SplitModes::NONE,
        decode_share: 0,
    };

    pub(crate) fn qwen35(backend: DeviceBackend) -> Option<Self> {
        match backend {
            DeviceBackend::Cuda => Some(Self::QWEN35),
            DeviceBackend::Hip => None,
        }
    }
}

impl Architecture {
    /// What it can be served with on `backend`; `None` where it does not
    /// run.
    pub fn features(&self, backend: DeviceBackend) -> Option<Features> {
        (self.features)(backend)
    }

    /// The names of those that run on `backend` and that `has` accepts, as
    /// a sentence lists them.
    pub fn listing(backend: DeviceBackend, has: impl Fn(&Features) -> bool) -> String {
        let names: Vec<&str> = ARCHITECTURES
            .iter()
            .filter(|a| a.features(backend).is_some_and(|f| has(&f)))
            .map(|a| a.name)
            .collect();
        match names.as_slice() {
            [] => "no model".to_owned(),
            [only] => (*only).to_owned(),
            [first @ .., last] => format!("{} and {last}", first.join(", ")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KvCacheType::{F16, Q8_0};

    #[test]
    fn a_cache_format_takes_what_it_says() {
        let of = |k, v| KvCacheTypes { k, v };
        assert!(CacheFormats::F16.take(of(F16, F16)));
        assert!(!CacheFormats::F16.take(of(Q8_0, Q8_0)));
        assert!(CacheFormats::Alike.take(of(Q8_0, Q8_0)));
        assert!(!CacheFormats::Alike.take(of(Q8_0, F16)));
        assert!(CacheFormats::Apart.take(of(Q8_0, F16)));
    }

    #[test]
    fn the_two_backends_of_one_model_differ() {
        let muse = Architecture::named("muse-glimmer").unwrap();
        let on = |backend| muse.features(backend).unwrap();
        assert!(on(DeviceBackend::Cuda).video && !on(DeviceBackend::Hip).video);
        assert!(on(DeviceBackend::Hip).cache.quantized());
        assert!(!on(DeviceBackend::Cuda).cache.quantized());
    }

    #[test]
    fn a_listing_names_what_runs_there() {
        assert_eq!(
            Architecture::listing(DeviceBackend::Hip, |_| true),
            "qwen4exp, muse-glimmer and inkling2_loop"
        );
        assert_eq!(
            Architecture::listing(DeviceBackend::Cuda, |f| f.decisions),
            "clef"
        );
        assert_eq!(
            Architecture::listing(DeviceBackend::Cuda, |f| f.host_experts),
            "no model"
        );
        assert_eq!(
            Architecture::listing(DeviceBackend::Cuda, |f| f.decode_share > 0),
            "hy_v4_flash and nemochonk"
        );
    }
}
