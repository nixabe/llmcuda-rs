//! Which tensors the weight arena holds, and which a block holds itself.

use llmcuda_gguf::GgmlType;
use llmcuda_model::K2Config;
use llmcuda_model::config::{FfnConfig, ModelConfig};
use llmcuda_model::weights::Role;

/// Where the pass's device memory went, measured rather than predicted.
#[derive(Debug, Clone, Copy)]
pub struct ForwardReport {
    /// Bytes in the weight arena — everything read by alias, zero-copy.
    pub arena_bytes: u64,
    /// Bytes of FFN weights held outside the arena, plus K2 mixer weights.
    ///
    /// Not a duplicate: these roles are filtered out of the arena, so this is
    /// the model's only copy of them.
    pub moe_bytes: u64,
    /// Bytes this shape newly owns for Gated Attention **in addition** to the
    /// arena's copy of the same tensors. A reshape reports zero because it
    /// shares its donor's weights.
    ///
    /// This one is genuine duplication, and under [`arena_holds_entry`] it
    /// is the three norm vectors per layer: the projections are uploaded from
    /// the file and the arena never holds them. A role-only load
    /// ([`arena_holds`]) puts the projections back in the arena and they
    /// count here again. See the module docs.
    pub attention_duplicate_bytes: u64,
    /// Free VRAM before anything was allocated.
    pub free_before: u64,
    /// Free VRAM once every block was constructed.
    pub free_after: u64,
}

impl ForwardReport {
    /// VRAM the driver actually consumed, by its own accounting.
    pub fn vram_consumed(&self) -> u64 {
        self.free_before.saturating_sub(self.free_after)
    }

    /// Total weight bytes resident, arena and MoE together.
    pub fn weight_bytes(&self) -> u64 {
        self.arena_bytes + self.moe_bytes
    }
}

/// Roles the routed MoE block uploads for itself.
///
/// Filtered out of the weight arena so the model is resident exactly once.
/// Every entry is a role
/// [`MoeLayerWeights::upload`](crate::models::qwen35moe::block::moe::MoeLayerWeights::upload)
/// reads; if that list changes and this one does not, the arena holds a
/// tensor nothing reads or omits one something does.
pub const MOE_OWNED_ROLES: [Role; 9] = [
    Role::PostMixerNorm,
    Role::MoeRouter,
    Role::MoeGateExps,
    Role::MoeUpExps,
    Role::MoeDownExps,
    Role::MoeSharedGateInp,
    Role::MoeSharedGate,
    Role::MoeSharedUp,
    Role::MoeSharedDown,
];

/// Roles the dense feed-forward block uploads for itself.
///
/// The same arrangement at the other architecture: 17.1B parameters of
/// `ffn_{gate,up,down}` are the majority of a `qwen35` file, and loading them
/// into the arena as well would need a second copy of them on the card.
pub const DENSE_FFN_OWNED_ROLES: [Role; 4] = [
    Role::PostMixerNorm,
    Role::FfnGate,
    Role::FfnUp,
    Role::FfnDown,
];

/// Whether the weight arena should hold `role`, for a model with `ffn`.
///
/// Pass this to [`DeviceWeights::load_where`](super::super::weights::DeviceWeights::load_where) before constructing a
/// [`Forward`](super::model::Forward): it is the other half of the arrangement the module docs
/// describe, and loading the full model instead would put 28.3 GiB of expert
/// weights (or 17.1B parameters of dense FFN) on the card that nothing ever
/// reads.
///
/// Taking the FFN kind rather than defaulting to the MoE list is what stops a
/// dense model from resident-loading its whole FFN twice: `FfnGate` is not in
/// `MOE_OWNED_ROLES`, so a MoE-only filter would keep it.
pub fn arena_holds_for(ffn: FfnConfig, role: Role) -> bool {
    match ffn {
        FfnConfig::Moe(_) => !MOE_OWNED_ROLES.contains(&role),
        FfnConfig::Dense(_) => !DENSE_FFN_OWNED_ROLES.contains(&role),
    }
}

/// Architecture-aware residency filter: K2 owns all layer tensors outside the
/// global arena and shares them across fixed-token shapes.
pub fn arena_holds_model_entry(config: &ModelConfig, role: Role, ty: GgmlType) -> bool {
    if config.has::<K2Config>() {
        role.is_global()
    } else {
        arena_holds_entry(config.ffn, role, ty)
    }
}

/// Whether the engine holds `role` in pinned host memory the device reads over
/// PCIe ([`DeviceWeights::load_placed`](super::super::weights::DeviceWeights::load_placed)) instead of in VRAM.
///
/// Only K2-Horizon's input embedding. A pass gathers one row of it per token,
/// so a decode step pays one PCIe round trip, about 20 us: inside K2's
/// 14.6 ms step, where its 192 KiB per token of KV makes VRAM the binding
/// limit, but 0.2-0.4% of a Qwen3.6 decode step, which keeps its table on the
/// card (docs/BENCHMARKS.md). llama.cpp keeps the table on the CPU for every
/// model. Every model this engine serves has an untied LM head; a tied one
/// would stream this table whole every step and must not be placed here.
pub fn host_holds(config: &ModelConfig, role: Role) -> bool {
    config.has::<K2Config>() && role == Role::TokenEmbedding
}

/// [`arena_holds_for`] at the routed architecture.
///
/// Role-only, so it keeps every mixer projection in the arena in every
/// format. That is the *fallback-complete* load the differential tests want
/// (`tests/int8_forward.rs` builds an fp32 twin over the stored bytes); the
/// engine loads with [`arena_holds_entry`] instead and holds ~1.3 GiB less
/// on `qwen35moe`, ~8.9 GiB less on `qwen35`.
pub fn arena_holds(role: Role) -> bool {
    !MOE_OWNED_ROLES.contains(&role)
}

/// Whether the weight arena should hold `role` stored as `ty`: the filter
/// the engine loads with, for [`DeviceWeights::load_where_entry`](super::super::weights::DeviceWeights::load_where_entry).
///
/// [`arena_holds_for`], less the tensors a block holds in a form of its own
/// and would otherwise hold twice:
///
/// - The four Gated Attention projections, in every format.
///   `GatedAttentionBlock::new` uploads its own copy from the file (the
///   decode GEMV reads the stored layout, the tensor-core path a repack of
///   it), so the arena's copy was never read.
/// - The three Gated DeltaNet projections **when stored Q8_0.** Every width
///   reads the split int8 repack ([`GdnLayerInt8`](super::super::block::gdn::GdnLayerInt8)), which `Forward::new`
///   builds from a transient upload. Any other format has no repack: its
///   stored bytes are read in place by the generic kernels, so it stays.
///
/// The norm vectors those blocks also copy stay in the arena: 20 KiB a
/// layer, and `InputNorm` is one role across both layer kinds.
pub fn arena_holds_entry(ffn: FfnConfig, role: Role, ty: GgmlType) -> bool {
    arena_holds_for(ffn, role) && !block_holds_own_copy(role, ty)
}

/// The mixer tensors that live outside the arena in a block's own form.
/// See [`arena_holds_entry`].
fn block_holds_own_copy(role: Role, ty: GgmlType) -> bool {
    match role {
        Role::AttnQGate | Role::AttnK | Role::AttnV | Role::AttnOut => true,
        Role::GdnQkv | Role::GdnGate | Role::GdnOut => ty == GgmlType::Q8_0,
        _ => false,
    }
}
