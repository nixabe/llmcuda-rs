//! Structural configuration for Qwen3.5-family text models.
//!
//! Every derived quantity in this crate — VRAM budgets, bandwidth rooflines,
//! cache page geometry — comes from [`ModelConfig`]. It is the single place
//! the architecture is described, so that a wrong number is wrong in exactly
//! one location.
//!
//! The reference values in [`ModelConfig::qwen3_6_35b_a3b`] are transcribed from
//! Qwen's published `config.json`. [`crate::verify`] re-derives the total
//! parameter count from them as a transcription check. Runtime geometry comes
//! from [`ModelConfig::from_gguf`].

mod model;
mod parts;
#[cfg(test)]
mod tests;

pub use model::ModelConfig;
pub use parts::{
    AttentionConfig, DenseFfnConfig, FfnConfig, GdnConfig, KvCacheType, KvCacheTypes, LayerKind,
    MoeConfig,
};
