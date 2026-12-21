//! Structural description of the Qwen and K2-Horizon models this engine serves,
//! and the resource budgets that follow from it.
//!
//! The Qwen architectures are `qwen35moe` (Qwen3.6-35B-A3B, a routed
//! 256-expert MoE) and `qwen35` (Qwen3.8-27B, the dense sibling). They share
//! the hybrid Gated-DeltaNet/Gated-Attention layer pattern and differ in the
//! feed-forward block and in every width; see [`FfnConfig`].
//! `k2-horizon` adds full attention with routed values, grouped RMS norms,
//! leading dense FFNs and sigmoid MoE routing; see [`K2Config`].
//!
//! This crate holds no state and touches no device. It answers questions of
//! the form "given this architecture, how many bytes does X cost" — VRAM
//! segmentation, per-token bandwidth, cache page geometry — so that every
//! other crate derives those numbers from one place rather than embedding
//! constants of its own.
//!
//! Start at [`ModelConfig`].

pub mod budget;
pub mod config;
pub mod dflash;
pub mod dflash2;
pub mod dspark;
pub mod gguf;
pub mod inkling;
pub mod inkling_vision;
mod metadata;
pub mod muse;
pub mod muse_vision;
pub mod verify;
pub mod vision;
pub mod weights;

pub use config::{
    AttentionConfig, DecisionConfig, DenseFfnConfig, EngramConfig, FfnConfig, GdnConfig, K2Config,
    KvCacheType, KvCacheTypes, LayerKind, ModelConfig, MoeConfig, Qwen4Config, UnknownArchitecture,
};
pub use dflash::DFlashConfig;
pub use dflash2::Dflash2Config;
pub use dspark::DSparkConfig;
pub use inkling::InklingConfig;
pub use inkling_vision::InklingVisionConfig;
pub use muse::MuseConfig;
pub use muse_vision::MuseVisionConfig;
pub use vision::VisionConfig;
pub use weights::{Directory, Role, Section, TensorSpec, WeightError, WeightSchema};

pub use gguf::ConfigLoadError;
