//! GGUF geometry for the supported Qwen3.5-family text architectures.
//!
//! Metadata interpretation follows llama.cpp `src/models/qwen35{,moe}.cpp`,
//! `load_arch_hparams` and `load_arch_tensors`. Architecture selects semantics;
//! widths come from metadata. Kernel tuning (GDN chunk length) stays local.
//!
//! `clef` (`src/models/clef.cpp`) is a `qwen35` trunk under its own key prefix
//! plus a decision head: its trunk geometry is read exactly as `qwen35`'s.

use core::fmt;
use llmcuda_gguf::{GgufFile, GgufValue};

use crate::{AttentionConfig, DenseFfnConfig, FfnConfig, GdnConfig, ModelConfig, MoeConfig};

/// Missing, malformed, or unsupported model metadata, reported before allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigLoadError(pub String);

impl fmt::Display for ConfigLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl core::error::Error for ConfigLoadError {}

fn invalid(key: &str, reason: &str) -> ConfigLoadError {
    ConfigLoadError(format!("GGUF `{key}`: {reason}"))
}

pub(crate) fn load(file: &GgufFile) -> Result<ModelConfig, ConfigLoadError> {
    if file.get_str("general.architecture") == Some(crate::inkling::ARCHITECTURE) {
        return crate::inkling::load(file);
    }
    if file.get_str("general.architecture") == Some(crate::muse::ARCHITECTURE) {
        return crate::muse::load(file);
    }
    let architecture = match file.get_str("general.architecture") {
        Some("qwen35moe") => "qwen35moe",
        Some("qwen35") => "qwen35",
        Some("k2-horizon") => "k2-horizon",
        Some("clef") => "clef",
        Some("qwen4exp") => "qwen4exp",
        declared => {
            return Err(ConfigLoadError(
                crate::UnknownArchitecture {
                    declared: declared.unwrap_or("<absent>").into(),
                }
                .to_string(),
            ));
        }
    };
    let key = |suffix: &str| format!("{architecture}.{suffix}");
    let optional = |suffix: &str| -> Result<Option<u32>, ConfigLoadError> {
        let k = key(suffix);
        match file.get(&k) {
            None => Ok(None),
            Some(GgufValue::U32(v)) => Ok(Some(*v)),
            Some(GgufValue::U64(v)) => u32::try_from(*v)
                .map(Some)
                .map_err(|_| invalid(&k, "integer exceeds u32")),
            _ => Err(invalid(&k, "expected an unsigned integer")),
        }
    };
    let required = |suffix: &str| -> Result<u32, ConfigLoadError> {
        match optional(suffix)? {
            Some(v) if v > 0 => Ok(v),
            Some(_) => Err(invalid(&key(suffix), "must be non-zero")),
            None => Err(invalid(&key(suffix), "required metadata is missing")),
        }
    };
    let blocks = required("block_count")?;
    let mtp = optional("nextn_predict_layers")?.unwrap_or(0);
    if mtp > 1 || mtp >= blocks {
        return Err(invalid(
            &key("nextn_predict_layers"),
            "only zero or one MTP block after a non-empty trunk is supported",
        ));
    }
    // Same family default as llama.cpp; never a model-size preset.
    let period = if architecture == "k2-horizon" {
        1
    } else {
        optional("full_attention_interval")?.unwrap_or(4)
    };
    if period == 0 {
        return Err(invalid(&key("full_attention_interval"), "must be non-zero"));
    }
    let head_dim = required("attention.key_length")?;
    if required("attention.value_length")? != head_dim {
        return Err(invalid(
            &key("attention.value_length"),
            "unequal key/value head dimensions are unsupported",
        ));
    }
    let gdn = if architecture == "k2-horizon" {
        ModelConfig::k2_horizon_36b_a4b().gdn
    } else {
        GdnConfig {
            value_heads: required("ssm.time_step_rank")?,
            qk_heads: required("ssm.group_count")?,
            head_dim: required("ssm.state_size")?,
            conv_kernel: required("ssm.conv_kernel")?,
            chunk_len: 64,
        }
    };
    if architecture != "k2-horizon"
        && gdn.value_heads.checked_mul(gdn.head_dim) != Some(required("ssm.inner_size")?)
    {
        return Err(invalid(
            &key("ssm.inner_size"),
            "must equal time_step_rank * state_size",
        ));
    }
    if !gdn.value_heads.is_multiple_of(gdn.qk_heads) {
        return Err(invalid(
            &key("ssm.time_step_rank"),
            "must be a multiple of group_count",
        ));
    }
    // `clef`'s trunk is `qwen35`'s: one dense SwiGLU MLP per layer.
    let dense = matches!(architecture, "qwen35" | "clef");
    let ffn = if !dense {
        let intermediate = required("expert_feed_forward_length")?;
        if required("expert_shared_feed_forward_length")? != intermediate {
            return Err(invalid(
                &key("expert_shared_feed_forward_length"),
                "only one shared expert with the routed expert width is supported",
            ));
        }
        FfnConfig::Moe(MoeConfig {
            num_experts: required("expert_count")?,
            experts_per_token: required("expert_used_count")?,
            shared_experts: 1,
            expert_intermediate: intermediate,
        })
    } else {
        FfnConfig::Dense(DenseFfnConfig {
            intermediate: required("feed_forward_length")?,
        })
    };
    let k2 = if architecture == "k2-horizon" {
        let scale = file.get_f32(&key("expert_weights_scale")).ok_or_else(|| {
            invalid(
                &key("expert_weights_scale"),
                "required fp32 metadata is missing",
            )
        })?;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(invalid(
                &key("expert_weights_scale"),
                "must be finite and positive",
            ));
        }
        if required("expert_gating_func")? != 2
            || file.get(&key("expert_weights_norm")) != Some(&GgufValue::Bool(true))
        {
            return Err(invalid(
                &key("expert_gating_func"),
                "K2 requires sigmoid routing and normalized selected weights",
            ));
        }
        if required("expert_shared_count")? != 1 || required("moe_every_n_layers")? != 1 || mtp != 0
        {
            return Err(invalid(
                &key("expert_shared_count"),
                "only one shared expert, consecutive MoE layers and no MTP are supported",
            ));
        }
        let k = crate::K2Config {
            leading_dense_layers: optional("leading_dense_block_count")?.unwrap_or(0),
            dense_intermediate: required("feed_forward_length")?,
            norm_groups: required("attention.group_norm_groups")?,
            value_experts: required("attention.value_expert_count")?,
            values_per_token: required("attention.value_expert_used_count")?,
            route_scale_bits: scale.to_bits(),
        };
        if k.leading_dense_layers >= blocks
            || k.value_experts > 512
            || ffn.moe().is_none_or(|m| m.num_experts > 512)
            || k.values_per_token > k.value_experts
            || !required("embedding_length")?.is_multiple_of(k.norm_groups)
        {
            return Err(invalid(
                &key("attention.value_expert_count"),
                "invalid dense-layer, normalization-group or value-router geometry",
            ));
        }
        Some(k)
    } else {
        None
    };
    let decision = if architecture == "clef" {
        let eps_key = key("attention.layer_norm_epsilon");
        let eps = file
            .get_f32(&eps_key)
            .ok_or_else(|| invalid(&eps_key, "required fp32 metadata is missing"))?;
        if !eps.is_finite() || eps <= 0.0 {
            return Err(invalid(&eps_key, "must be finite and positive"));
        }
        if file.get_str(&key("decision.type")) != Some("clef") {
            return Err(invalid(
                &key("decision.type"),
                "only the joint `clef` decision head is supported",
            ));
        }
        if mtp != 0 {
            return Err(invalid(
                &key("nextn_predict_layers"),
                "a decision model has no MTP block",
            ));
        }
        Some(crate::DecisionConfig {
            routing_layers: optional("decision.routing_block_count")?.ok_or_else(|| {
                invalid(
                    &key("decision.routing_block_count"),
                    "required metadata is missing",
                )
            })?,
            joint_layers: optional("decision.block_count")?.ok_or_else(|| {
                invalid(&key("decision.block_count"), "required metadata is missing")
            })?,
            heads: required("decision.head_count")?,
            layer_norm_eps_bits: eps.to_bits(),
        })
    } else {
        None
    };
    let qwen4 = if architecture == "qwen4exp" {
        Some(load_qwen4(file, blocks, period)?)
    } else {
        None
    };
    let tokens = file
        .get_string_array("tokenizer.ggml.tokens")
        .ok_or_else(|| {
            invalid(
                "tokenizer.ggml.tokens",
                "required string array is missing or malformed",
            )
        })?;
    let vocab_size = u32::try_from(tokens.len())
        .map_err(|_| invalid("tokenizer.ggml.tokens", "vocabulary exceeds u32"))?;
    if let Some(n) = optional("vocab_size")?
        && n != vocab_size
    {
        return Err(invalid(
            &key("vocab_size"),
            "does not match tokenizer.ggml.tokens",
        ));
    }
    let native_context = required("context_length")?;
    let config = ModelConfig {
        name: architecture,
        architecture,
        // Marketing size is not geometry and is not required GGUF metadata.
        advertised_params: 0,
        num_layers: blocks - mtp,
        hidden_size: required("embedding_length")?,
        vocab_size,
        pattern_period: period,
        attention_offset: period - 1,
        gdn,
        attention: AttentionConfig {
            q_heads: required("attention.head_count")?,
            kv_heads: required("attention.head_count_kv")?,
            head_dim,
            rope_dim: required("rope.dimension_count")?,
        },
        ffn,
        native_context,
        yarn_context: native_context,
        has_mtp: mtp == 1,
        k2,
        decision,
        inkling: None,
        qwen4,
        muse: None,
        kv_cache: crate::config::KvCacheTypes::F16,
    };
    let recurrent_key = key("attention.recurrent_layers");
    if file.get(&recurrent_key).is_some() {
        let recurrent = file
            .get_bool_array(&recurrent_key)
            .ok_or_else(|| invalid(&recurrent_key, "expected a bool array"))?;
        if recurrent.len() != blocks as usize
            || recurrent.iter().enumerate().any(|(i, &v)| {
                v != (i < config.num_layers as usize
                    && config.layer_kind(i as u32) == crate::LayerKind::GatedDeltaNet)
            })
        {
            return Err(invalid(
                &recurrent_key,
                "only the declared periodic hybrid layout is supported",
            ));
        }
    }
    if !config.attention.rope_dim.is_multiple_of(2) {
        return Err(invalid(&key("rope.dimension_count"), "must be even"));
    }
    crate::verify::check_config(&config).map_err(|e| ConfigLoadError(e.to_string()))?;
    Ok(config)
}

/// `qwen4exp`'s additions, read as llama.cpp's
/// `llama_model_qwen4exp::load_arch_hparams` reads them.
fn load_qwen4(
    file: &GgufFile,
    blocks: u32,
    period: u32,
) -> Result<crate::Qwen4Config, ConfigLoadError> {
    use crate::config::{ENGRAM_MAX_HEADS, ENGRAM_MAX_NGRAM};
    let key = |suffix: &str| format!("qwen4exp.{suffix}");
    let required = |suffix: &str| -> Result<u32, ConfigLoadError> {
        let k = key(suffix);
        match file.get(&k) {
            Some(GgufValue::U32(v)) if *v > 0 => Ok(*v),
            Some(GgufValue::U32(_)) => Err(invalid(&k, "must be non-zero")),
            Some(_) => Err(invalid(&k, "expected a u32")),
            None => Err(invalid(&k, "required metadata is missing")),
        }
    };
    let array = |suffix: &str| -> Result<Vec<u64>, ConfigLoadError> {
        let k = key(suffix);
        file.get_uint_array(&k)
            .ok_or_else(|| invalid(&k, "required integer array is missing or malformed"))
    };

    let streams = required("hyper_connection.count")?;
    if streams <= 1 {
        return Err(invalid(
            &key("hyper_connection.count"),
            "must be greater than one",
        ));
    }

    // One block size for the whole model, on exactly the attention layers.
    let ratios = array("attention.compress_ratios")?;
    if ratios.len() != blocks as usize {
        return Err(invalid(
            &key("attention.compress_ratios"),
            "expected one entry per block",
        ));
    }
    let sparse_block = ratios.iter().copied().max().unwrap_or(0);
    let sparse_budget = required("attention.indexer.top_k")?;
    if sparse_block <= 1
        || !u64::from(sparse_budget).is_multiple_of(sparse_block)
        || ratios.iter().enumerate().any(|(i, &r)| {
            let attention = (i as u32 + 1).is_multiple_of(period) || i as u32 == blocks - 1;
            r != if attention { sparse_block } else { 0 }
        })
    {
        return Err(invalid(
            &key("attention.compress_ratios"),
            "every attention layer must share one ratio above 1 that divides indexer.top_k",
        ));
    }

    let engram = match file.get_uint_array(&key("ple.layers")) {
        None => None,
        Some(layers) if layers.is_empty() => None,
        Some(layers) => {
            let &[layer] = layers.as_slice() else {
                return Err(invalid(
                    &key("ple.layers"),
                    "only one n-gram embedding layer is supported",
                ));
            };
            let layer = u32::try_from(layer)
                .ok()
                .filter(|&l| l < blocks && !(l + 1).is_multiple_of(period))
                .ok_or_else(|| invalid(&key("ple.layers"), "must name a Gated DeltaNet layer"))?;
            let ngram = required("ple.ngram_size")?;
            let heads_per_ngram = required("ple.heads_per_ngram")?;
            if ngram < 2 || ngram as usize > ENGRAM_MAX_NGRAM {
                return Err(invalid(&key("ple.ngram_size"), "out of range"));
            }
            let heads = ((ngram - 1) * heads_per_ngram) as usize;
            if heads > ENGRAM_MAX_HEADS {
                return Err(invalid(&key("ple.heads_per_ngram"), "too many hash heads"));
            }
            let multipliers_in = array("ple.layer_multipliers")?;
            let offsets_in = array("ple.head_offsets")?;
            let rows_in = array("ple.head_vocab_sizes")?;
            if multipliers_in.len() < ngram as usize
                || offsets_in.len() < heads
                || rows_in.len() < heads
            {
                return Err(invalid(
                    &key("ple.head_offsets"),
                    "fewer multipliers or head ranges than the n-gram geometry needs",
                ));
            }
            let mut multipliers = [0u64; ENGRAM_MAX_NGRAM];
            multipliers[..ngram as usize].copy_from_slice(&multipliers_in[..ngram as usize]);
            let mut head_offsets = [0u32; ENGRAM_MAX_HEADS];
            let mut head_rows = [0u32; ENGRAM_MAX_HEADS];
            for h in 0..heads {
                // llama.cpp gathers with an int32 row index.
                let (o, r) = (offsets_in[h], rows_in[h]);
                if r == 0 || o + r > i32::MAX as u64 {
                    return Err(invalid(
                        &key("ple.head_vocab_sizes"),
                        "a head range is empty or does not fit an int32 row index",
                    ));
                }
                head_offsets[h] = o as u32;
                head_rows[h] = r as u32;
            }
            let eos_token = match file.get(&key("ple.eos_token_id")) {
                Some(GgufValue::U32(v)) => *v,
                _ => return Err(invalid(&key("ple.eos_token_id"), "required u32 is missing")),
            };
            // Files written before the key existed hash an image as end-of-sequence.
            let image_token = match file.get(&key("ple.image_token_id")) {
                Some(GgufValue::U32(v)) if *v != 0 => *v,
                _ => eos_token,
            };
            let table_rows = file
                .tensor(crate::weights::Role::EngramTable.suffix())
                .and_then(|t| t.dims.get(1).copied())
                .ok_or_else(|| {
                    invalid(
                        crate::weights::Role::EngramTable.suffix(),
                        "the n-gram table tensor is missing",
                    )
                })?;
            Some(crate::EngramConfig {
                layer,
                ngram,
                heads_per_ngram,
                conv_kernel: required("ple.conv_kernel")?,
                eos_token,
                image_token,
                row_dim: required("embedding_length_per_layer_input")?,
                table_rows,
                multipliers,
                head_offsets,
                head_rows,
            })
        }
    };

    if let Some(e) = &engram
        && e.table_rows < e.min_rows()
    {
        return Err(invalid(
            crate::weights::Role::EngramTable.suffix(),
            "has fewer rows than the hash head ranges reach",
        ));
    }
    Ok(crate::Qwen4Config {
        streams,
        mixer_rank: required("hyper_connection.low_rank")?,
        indexer_heads: required("attention.indexer.head_count")?,
        indexer_head_dim: required("attention.indexer.key_length")?,
        sparse_budget,
        sparse_block: sparse_block as u32,
        engram,
        engram_store: crate::config::EngramStore::Device,
        vision_on_demand: false,
        mtp_block: false,
    })
}
