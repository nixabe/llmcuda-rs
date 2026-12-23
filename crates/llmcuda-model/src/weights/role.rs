//! What a tensor is for.

use core::fmt;

/// What a tensor is used for.
///
/// Names follow the GGUF convention where it exists, and the upstream
/// llama.cpp field name otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Role {
    /// `token_embd.weight` — input embedding table.
    TokenEmbedding,
    /// `output_norm.weight` — final RMSNorm before the LM head.
    OutputNorm,
    /// `output.weight` — untied LM head. The single most bandwidth-expensive
    /// tensor in the model; see `docs/MODEL.md`.
    LmHead,

    /// `blk.N.attn_norm.weight` — RMSNorm before the mixer, both kinds.
    InputNorm,
    /// `blk.N.post_attention_norm.weight` — RMSNorm before the MoE block.
    PostMixerNorm,

    /// `blk.N.attn_q.weight` — packed query **and** output gate, interleaved
    /// per head. See the module docs.
    AttnQGate,
    /// `blk.N.attn_k.weight`.
    AttnK,
    /// K2's query projection, without a packed output gate.
    AttnQ,
    /// K2's separate softplus attention gate.
    AttnGate,
    /// Value-router projection and selection bias.
    AttnValueRouter,
    /// Value-router bias, applied only during selection.
    AttnValueBias,
    /// Stacked value-expert projections.
    AttnValueExps,
    /// K2's grouped pre-FFN norm.
    K2FfnNorm,
    /// FFN selection bias, excluded from the combination weights.
    MoeRouterBias,
    /// `blk.N.attn_v.weight`.
    AttnV,
    /// `blk.N.attn_q_norm.weight` — per-head RMSNorm over `head_dim`.
    AttnQNorm,
    /// `blk.N.attn_k_norm.weight` — per-head RMSNorm over `head_dim`.
    AttnKNorm,
    /// `blk.N.attn_output.weight`.
    AttnOut,

    /// `blk.N.attn_qkv.weight` — fused q, k, v for the delta rule.
    GdnQkv,
    /// `blk.N.attn_gate.weight` — output gate over the value stream.
    GdnGate,
    /// `blk.N.ssm_conv1d.weight` — causal depthwise convolution of width
    /// `conv_kernel` over the q/k/v stream, applied before the delta rule.
    GdnConv1d,
    /// `blk.N.ssm_a` — per-head decay parameter.
    GdnA,
    /// `blk.N.ssm_alpha.weight` — per-head input-dependent decay projection.
    GdnAlpha,
    /// `blk.N.ssm_beta.weight` — per-head input-dependent write projection.
    GdnBeta,
    /// `blk.N.ssm_dt.bias` — per-head timestep bias.
    GdnDtBias,
    /// `blk.N.ssm_norm.weight` — RMSNorm over `head_dim` inside the gate.
    GdnNorm,
    /// `blk.N.ssm_out.weight` — output projection back to the residual stream.
    GdnOut,

    /// `blk.N.ffn_gate_inp.weight` — router logits over all experts.
    MoeRouter,
    /// `blk.N.ffn_gate_exps.weight` — stacked per-expert gate projections.
    MoeGateExps,
    /// `blk.N.ffn_up_exps.weight` — stacked per-expert up projections.
    MoeUpExps,
    /// `blk.N.ffn_down_exps.weight` — stacked per-expert down projections.
    MoeDownExps,
    /// `blk.N.ffn_gate_inp_shexp.weight` — shared-expert gate scalar
    /// projection.
    MoeSharedGateInp,
    /// `blk.N.ffn_gate_shexp.weight`.
    MoeSharedGate,
    /// `blk.N.ffn_up_shexp.weight`.
    MoeSharedUp,
    /// `blk.N.ffn_down_shexp.weight`.
    MoeSharedDown,

    /// `blk.N.ffn_gate.weight` — dense FFN gate projection.
    FfnGate,
    /// `blk.N.ffn_up.weight` — dense FFN up projection.
    FfnUp,
    /// `blk.N.ffn_down.weight` — dense FFN down projection.
    FfnDown,

    /// `blk.N.nextn.eh_proj.weight` — MTP head input projection.
    MtpEhProj,
    /// `blk.N.nextn.enorm.weight`.
    MtpENorm,
    /// `blk.N.nextn.hnorm.weight`.
    MtpHNorm,
    /// `blk.N.nextn.shared_head_norm.weight`.
    MtpSharedHeadNorm,

    /// `per_layer_token_embd.weight` — Qwen4's n-gram hash embedding table
    /// (Engram), `row_dim` wide, one row per hash bucket.
    EngramTable,
    /// `output_hc_norm.weight` — per-stream RMSNorm gains of the final
    /// stream mixer, which stands where an output norm would.
    HcHeadNorm,
    /// `output_hc_down.weight` — the final mixer's bottleneck projection.
    HcHeadDown,
    /// `output_hc_up.weight` — the final mixer's gate projection.
    HcHeadUp,
    /// `blk.N.hc_attn_norm.weight` — the pre-mixer stream mixer's gains.
    HcAttnNorm,
    /// `blk.N.hc_attn_down_inject.weight` — its bottleneck rows followed by
    /// the rows that weight each stream's share of the block output.
    HcAttnDownInject,
    /// `blk.N.hc_attn_up.weight`.
    HcAttnUp,
    /// `blk.N.hc_ffn_norm.weight` — the pre-FFN stream mixer's gains.
    HcFfnNorm,
    /// `blk.N.hc_ffn_down_inject.weight`.
    HcFfnDownInject,
    /// `blk.N.hc_ffn_up.weight`.
    HcFfnUp,
    /// `blk.N.attn_qkv_gate.weight` — the delta rule's q, k, v rows followed
    /// by its output gate's rows, one matrix because they read one input.
    GdnQkvGate,
    /// `blk.N.ssm_beta_alpha.weight` — the beta rows, then the alpha rows.
    GdnBetaAlpha,
    /// `blk.N.indexer.q_proj.weight` — the sparse-attention indexer's queries.
    IndexerQProj,
    /// `blk.N.indexer.k_proj.weight` — its one shared key head.
    IndexerKProj,
    /// `blk.N.indexer.q_norm.weight`.
    IndexerQNorm,
    /// `blk.N.indexer.k_norm.weight`.
    IndexerKNorm,
    /// `blk.N.ple_key.weight` — the n-gram embedding's per-stream key.
    EngramKey,
    /// `blk.N.ple_value.weight` — its value, shared by the streams.
    EngramValue,
    /// `blk.N.ple_norm_key.weight`.
    EngramNormKey,
    /// `blk.N.ple_norm_query.weight`.
    EngramNormQuery,
    /// `blk.N.ple_norm_conv.weight`.
    EngramNormConv,
    /// `blk.N.ple_conv1d.weight` — a causal depthwise convolution, dilated
    /// by the n-gram size, over the gated value.
    EngramConv1d,
    /// `blk.N.nextn.hc_head_norm.weight` — the MTP block's own final mixer.
    MtpHcHeadNorm,
    /// `blk.N.nextn.hc_head_down.weight`.
    MtpHcHeadDown,
    /// `blk.N.nextn.hc_head_up.weight`.
    MtpHcHeadUp,
}

/// Coarse grouping used for VRAM and bandwidth accounting.
///
/// These are the buckets `docs/MODEL.md` reports, so a resolved directory can
/// be summed per section and compared against the predicted budget directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Section {
    /// Input embedding table.
    Embedding,
    /// Untied LM head.
    LmHead,
    /// Stacked per-expert MoE matrices — the bulk of a `qwen35moe` model.
    Experts,
    /// The dense FFN's three matrices — the bulk of a `qwen35` model.
    ///
    /// Kept apart from [`Self::Experts`] rather than folded into it: the two
    /// are the same accounting bucket only in the sense that both are "the
    /// FFN", and a report that summed them would hide which architecture it
    /// was describing.
    DenseFfn,
    /// Everything else with a matrix in it: mixers, shared expert, router.
    Projections,
    /// Norm vectors and per-head scalars.
    Norms,
    /// The multi-token-prediction head.
    Mtp,
    /// Qwen4's n-gram hash embedding table: a third of the file, of which a
    /// position reads sixteen rows.
    Engram,
}

impl Role {
    /// Which accounting bucket this role falls into.
    pub const fn section(self) -> Section {
        use Role::*;
        match self {
            TokenEmbedding => Section::Embedding,
            LmHead => Section::LmHead,
            MoeGateExps | MoeUpExps | MoeDownExps => Section::Experts,
            FfnGate | FfnUp | FfnDown => Section::DenseFfn,
            OutputNorm | InputNorm | PostMixerNorm | AttnQNorm | AttnKNorm | GdnNorm | GdnA
            | GdnDtBias | K2FfnNorm | AttnValueBias | MoeRouterBias | HcHeadNorm | HcAttnNorm
            | HcFfnNorm | IndexerQNorm | IndexerKNorm | EngramNormKey | EngramNormQuery
            | EngramNormConv => Section::Norms,
            MtpEhProj | MtpENorm | MtpHNorm | MtpSharedHeadNorm | MtpHcHeadNorm | MtpHcHeadDown
            | MtpHcHeadUp => Section::Mtp,
            EngramTable => Section::Engram,
            _ => Section::Projections,
        }
    }

    /// The GGUF name suffix, without the `blk.N.` prefix.
    ///
    /// Global tensors return their whole name.
    pub const fn suffix(self) -> &'static str {
        use Role::*;
        match self {
            TokenEmbedding => "token_embd.weight",
            OutputNorm => "output_norm.weight",
            LmHead => "output.weight",
            InputNorm => "attn_norm.weight",
            PostMixerNorm => "post_attention_norm.weight",
            AttnQGate => "attn_q.weight",
            AttnK => "attn_k.weight",
            AttnQ => "attn_q.weight",
            AttnGate => "attn_gate.weight",
            AttnValueRouter => "attn_v_gate.weight",
            AttnValueBias => "attn_v_gate.bias",
            AttnValueExps => "attn_v_exps.weight",
            K2FfnNorm => "ffn_norm.weight",
            MoeRouterBias => "exp_probs_b.bias",
            AttnV => "attn_v.weight",
            AttnQNorm => "attn_q_norm.weight",
            AttnKNorm => "attn_k_norm.weight",
            AttnOut => "attn_output.weight",
            GdnQkv => "attn_qkv.weight",
            GdnGate => "attn_gate.weight",
            GdnConv1d => "ssm_conv1d.weight",
            GdnA => "ssm_a",
            GdnAlpha => "ssm_alpha.weight",
            GdnBeta => "ssm_beta.weight",
            GdnDtBias => "ssm_dt.bias",
            GdnNorm => "ssm_norm.weight",
            GdnOut => "ssm_out.weight",
            MoeRouter => "ffn_gate_inp.weight",
            MoeGateExps => "ffn_gate_exps.weight",
            MoeUpExps => "ffn_up_exps.weight",
            MoeDownExps => "ffn_down_exps.weight",
            MoeSharedGateInp => "ffn_gate_inp_shexp.weight",
            MoeSharedGate => "ffn_gate_shexp.weight",
            MoeSharedUp => "ffn_up_shexp.weight",
            MoeSharedDown => "ffn_down_shexp.weight",
            FfnGate => "ffn_gate.weight",
            FfnUp => "ffn_up.weight",
            FfnDown => "ffn_down.weight",
            MtpEhProj => "nextn.eh_proj.weight",
            MtpENorm => "nextn.enorm.weight",
            MtpHNorm => "nextn.hnorm.weight",
            MtpSharedHeadNorm => "nextn.shared_head_norm.weight",
            EngramTable => "per_layer_token_embd.weight",
            HcHeadNorm => "output_hc_norm.weight",
            HcHeadDown => "output_hc_down.weight",
            HcHeadUp => "output_hc_up.weight",
            HcAttnNorm => "hc_attn_norm.weight",
            HcAttnDownInject => "hc_attn_down_inject.weight",
            HcAttnUp => "hc_attn_up.weight",
            HcFfnNorm => "hc_ffn_norm.weight",
            HcFfnDownInject => "hc_ffn_down_inject.weight",
            HcFfnUp => "hc_ffn_up.weight",
            GdnQkvGate => "attn_qkv_gate.weight",
            GdnBetaAlpha => "ssm_beta_alpha.weight",
            IndexerQProj => "indexer.q_proj.weight",
            IndexerKProj => "indexer.k_proj.weight",
            IndexerQNorm => "indexer.q_norm.weight",
            IndexerKNorm => "indexer.k_norm.weight",
            EngramKey => "ple_key.weight",
            EngramValue => "ple_value.weight",
            EngramNormKey => "ple_norm_key.weight",
            EngramNormQuery => "ple_norm_query.weight",
            EngramNormConv => "ple_norm_conv.weight",
            EngramConv1d => "ple_conv1d.weight",
            MtpHcHeadNorm => "nextn.hc_head_norm.weight",
            MtpHcHeadDown => "nextn.hc_head_down.weight",
            MtpHcHeadUp => "nextn.hc_head_up.weight",
        }
    }

    /// Whether this role names a global (non-layer) tensor.
    pub const fn is_global(self) -> bool {
        matches!(
            self,
            Role::TokenEmbedding
                | Role::OutputNorm
                | Role::LmHead
                | Role::EngramTable
                | Role::HcHeadNorm
                | Role::HcHeadDown
                | Role::HcHeadUp
        )
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.suffix())
    }
}
