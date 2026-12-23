//! The tensors a configuration calls for, and a file's checked against them.

use core::fmt;

use llmcuda_gguf::{GgmlType, GgufFile, TensorInfo};

use super::role::{Role, Section};
use crate::config::{FfnConfig, LayerKind, ModelConfig};

/// One tensor the model requires, with the shape the config says it must have.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    /// Full GGUF tensor name.
    pub name: String,
    /// What this tensor is.
    pub role: Role,
    /// Block index, or `None` for global tensors.
    pub layer: Option<u32>,
    /// Expected dimensions in GGUF/ggml order — `dims[0]` is fastest-varying,
    /// matching `ne[0]` in `ggml_tensor`.
    pub dims: Vec<u64>,
}

impl TensorSpec {
    /// Total element count implied by [`Self::dims`].
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

/// Reasons a GGUF file can fail to satisfy the schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightError {
    /// The schema names a tensor the file does not contain.
    Missing { name: String },
    /// The tensor exists but its dimensions differ from what the config
    /// implies. This is the check that catches a wrong `ModelConfig`.
    ShapeMismatch {
        name: String,
        expected: Vec<u64>,
        found: Vec<u64>,
    },
    /// The file declares an architecture this schema was not written for.
    ///
    /// Loading the wrong model with the right-looking tensor names would
    /// produce fluent garbage, so this is checked rather than assumed.
    ArchitectureMismatch { expected: String, found: String },
}

impl fmt::Display for WeightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing { name } => {
                write!(f, "missing tensor `{name}`")
            }
            Self::ShapeMismatch {
                name,
                expected,
                found,
            } => write!(
                f,
                "tensor `{name}` has dims {found:?}, but the model config implies {expected:?}"
            ),
            Self::ArchitectureMismatch { expected, found } => write!(
                f,
                "file declares architecture `{found}`, expected `{expected}`"
            ),
        }
    }
}

impl std::error::Error for WeightError {}

/// Every tensor the model needs, derived from a [`ModelConfig`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightSchema {
    pub(super) specs: Vec<TensorSpec>,
    includes_mtp: bool,
    architecture: &'static str,
}

impl WeightSchema {
    /// Build the schema for `config`, covering the transformer layers, the
    /// embedding table, and the LM head.
    ///
    /// The MTP head is excluded. It is a complete extra attention block plus
    /// its own MoE — 20 tensors and roughly 0.75 GiB — that only MTP drafting
    /// reads, so loading it otherwise would waste VRAM the text path needs.
    /// Use [`Self::with_mtp`] when serving MTP drafts.
    pub fn new(config: &ModelConfig) -> Self {
        Self::build(config, false)
    }

    /// As [`Self::new`], but also covering the MTP head block.
    pub fn with_mtp(config: &ModelConfig) -> Self {
        Self::build(config, true)
    }

    fn build(config: &ModelConfig, includes_mtp: bool) -> Self {
        let hidden = u64::from(config.hidden_size);
        let vocab = u64::from(config.vocab_size);
        let mut specs = Vec::new();

        let mut push = |role: Role, layer: Option<u32>, dims: Vec<u64>| {
            let name = match layer {
                Some(i) => format!("blk.{i}.{}", role.suffix()),
                None => role.suffix().to_string(),
            };
            specs.push(TensorSpec {
                name,
                role,
                layer,
                dims,
            });
        };

        // Qwen4 keeps `streams` residual streams side by side and mixes them
        // through a `rank`-wide bottleneck before every block and the head.
        let q4 = config.get::<crate::Qwen4Config>().copied();
        let wide = q4.map_or(0, |q| u64::from(q.residual_dim(config.hidden_size)));
        let rank = q4.map_or(0, |q| u64::from(q.mixer_rank));
        let streams = q4.map_or(0, |q| u64::from(q.streams));

        push(Role::TokenEmbedding, None, vec![hidden, vocab]);
        if q4.is_some() {
            push(Role::HcHeadNorm, None, vec![wide]);
            push(Role::HcHeadDown, None, vec![wide, rank]);
            push(Role::HcHeadUp, None, vec![rank, wide]);
        } else {
            push(Role::OutputNorm, None, vec![hidden]);
        }
        push(Role::LmHead, None, vec![hidden, vocab]);
        if let Some(e) = q4.and_then(|q| q.engram) {
            push(
                Role::EngramTable,
                None,
                vec![u64::from(e.row_dim), e.table_rows],
            );
        }

        let g = &config.gdn;
        let key_dim = u64::from(g.qk_heads) * u64::from(g.head_dim);
        let value_dim = u64::from(g.value_heads) * u64::from(g.head_dim);

        let a = &config.attention;
        let head_dim = u64::from(a.head_dim);
        let q_dim = u64::from(a.q_heads) * head_dim;
        let kv_dim = u64::from(a.kv_heads) * head_dim;

        let mtp_blocks = if includes_mtp { config.mtp_layers() } else { 0 };
        for layer in 0..config.num_layers + mtp_blocks {
            let is_mtp = layer >= config.num_layers;
            let ffn = config.ffn_for_layer(layer);
            let ff = u64::from(ffn.intermediate());
            let l = Some(layer);

            if q4.is_some() {
                push(Role::HcAttnNorm, l, vec![wide]);
                push(Role::HcAttnDownInject, l, vec![wide, rank + streams]);
                push(Role::HcAttnUp, l, vec![rank, wide]);
                push(Role::HcFfnNorm, l, vec![wide]);
                push(Role::HcFfnDownInject, l, vec![wide, rank + streams]);
                push(Role::HcFfnUp, l, vec![rank, wide]);
            } else {
                push(Role::InputNorm, l, vec![hidden]);
                push(
                    if config.has::<crate::K2Config>() {
                        Role::K2FfnNorm
                    } else {
                        Role::PostMixerNorm
                    },
                    l,
                    vec![hidden],
                );
            }
            if let Some(e) = q4.and_then(|q| q.engram)
                && e.layer == layer
            {
                let emb = u64::from(e.embedding_dim());
                push(Role::EngramKey, l, vec![emb, wide]);
                push(Role::EngramValue, l, vec![emb, hidden]);
                push(Role::EngramNormKey, l, vec![wide]);
                push(Role::EngramNormQuery, l, vec![wide]);
                push(Role::EngramNormConv, l, vec![wide]);
                push(Role::EngramConv1d, l, vec![u64::from(e.conv_kernel), wide]);
            }

            // The MTP block is dense-attention regardless of where it falls in
            // the repeating pattern — see the `mtp_on_hybrid_qwen` branch in
            // `llama_model::create_memory`, which gives it a plain KV cache.
            let kind = if is_mtp {
                LayerKind::GatedAttention
            } else {
                config.layer_kind(layer)
            };

            match kind {
                LayerKind::GatedAttention => {
                    // Packed query + output gate: two `head_dim` slices per
                    // head, interleaved. See the module docs.
                    if let Some(k) = config.get::<crate::K2Config>().copied() {
                        push(Role::AttnQ, l, vec![hidden, q_dim]);
                        push(Role::AttnGate, l, vec![hidden, q_dim]);
                        if layer >= k.leading_dense_layers {
                            let exps = u64::from(k.value_experts);
                            push(Role::AttnValueRouter, l, vec![hidden, exps]);
                            push(Role::AttnValueBias, l, vec![exps]);
                            push(Role::AttnValueExps, l, vec![hidden, kv_dim, exps]);
                        } else {
                            push(Role::AttnV, l, vec![hidden, kv_dim]);
                        }
                    } else {
                        push(Role::AttnQGate, l, vec![hidden, q_dim * 2]);
                        push(Role::AttnV, l, vec![hidden, kv_dim]);
                        push(Role::AttnQNorm, l, vec![head_dim]);
                        push(Role::AttnKNorm, l, vec![head_dim]);
                    }
                    push(Role::AttnK, l, vec![hidden, kv_dim]);

                    push(Role::AttnOut, l, vec![q_dim, hidden]);
                    if let Some(q) = q4 {
                        let idx = u64::from(q.indexer_head_dim);
                        push(
                            Role::IndexerQProj,
                            l,
                            vec![hidden, u64::from(q.indexer_heads) * idx],
                        );
                        push(Role::IndexerKProj, l, vec![hidden, idx]);
                        push(Role::IndexerQNorm, l, vec![idx]);
                        push(Role::IndexerKNorm, l, vec![idx]);
                    }
                }
                LayerKind::GatedDeltaNet => {
                    if q4.is_some() {
                        push(
                            Role::GdnQkvGate,
                            l,
                            vec![hidden, key_dim * 2 + value_dim * 2],
                        );
                    } else {
                        push(Role::GdnQkv, l, vec![hidden, key_dim * 2 + value_dim]);
                        push(Role::GdnGate, l, vec![hidden, value_dim]);
                    }
                    push(
                        Role::GdnConv1d,
                        l,
                        vec![u64::from(g.conv_kernel), key_dim * 2 + value_dim],
                    );
                    push(Role::GdnA, l, vec![u64::from(g.value_heads)]);
                    if q4.is_some() {
                        push(
                            Role::GdnBetaAlpha,
                            l,
                            vec![hidden, 2 * u64::from(g.value_heads)],
                        );
                    } else {
                        push(Role::GdnAlpha, l, vec![hidden, u64::from(g.value_heads)]);
                        push(Role::GdnBeta, l, vec![hidden, u64::from(g.value_heads)]);
                    }
                    push(Role::GdnDtBias, l, vec![u64::from(g.value_heads)]);
                    push(Role::GdnNorm, l, vec![u64::from(g.head_dim)]);
                    push(Role::GdnOut, l, vec![value_dim, hidden]);
                }
            }

            match ffn {
                FfnConfig::Moe(m) => {
                    let experts = u64::from(m.num_experts);
                    push(Role::MoeRouter, l, vec![hidden, experts]);
                    push(Role::MoeGateExps, l, vec![hidden, ff, experts]);
                    push(Role::MoeUpExps, l, vec![hidden, ff, experts]);
                    push(Role::MoeDownExps, l, vec![ff, hidden, experts]);
                    if config.has::<crate::K2Config>() {
                        push(Role::MoeRouterBias, l, vec![experts]);
                    } else {
                        push(Role::MoeSharedGateInp, l, vec![hidden]);
                    }
                    push(Role::MoeSharedGate, l, vec![hidden, ff]);
                    push(Role::MoeSharedUp, l, vec![hidden, ff]);
                    push(Role::MoeSharedDown, l, vec![ff, hidden]);
                }
                FfnConfig::Dense(_) => {
                    push(Role::FfnGate, l, vec![hidden, ff]);
                    push(Role::FfnUp, l, vec![hidden, ff]);
                    push(Role::FfnDown, l, vec![ff, hidden]);
                }
            }

            if is_mtp {
                push(Role::MtpEhProj, l, vec![hidden * 2, hidden]);
                push(Role::MtpENorm, l, vec![hidden]);
                if q4.is_some() {
                    push(Role::MtpHNorm, l, vec![wide]);
                    push(Role::MtpHcHeadNorm, l, vec![wide]);
                    push(Role::MtpHcHeadDown, l, vec![wide, rank]);
                    push(Role::MtpHcHeadUp, l, vec![rank, wide]);
                } else {
                    push(Role::MtpHNorm, l, vec![hidden]);
                    push(Role::MtpSharedHeadNorm, l, vec![hidden]);
                }
            }
        }

        Self {
            specs,
            includes_mtp,
            architecture: config.architecture,
        }
    }

    /// The `general.architecture` a file must declare to satisfy this schema.
    pub fn architecture(&self) -> &'static str {
        self.architecture
    }

    /// Every tensor in the schema, in block order.
    pub fn specs(&self) -> &[TensorSpec] {
        &self.specs
    }

    /// Whether the MTP block is part of this schema.
    pub fn includes_mtp(&self) -> bool {
        self.includes_mtp
    }

    /// Look up one tensor by role and layer.
    pub fn find(&self, role: Role, layer: Option<u32>) -> Option<&TensorSpec> {
        self.specs
            .iter()
            .find(|s| s.role == role && s.layer == layer)
    }

    /// Match the schema against `file`, checking that every tensor exists with
    /// the shape the config implies.
    ///
    /// Returns **all** mismatches rather than the first, so a wrong config
    /// reports its full blast radius in one run instead of one tensor per
    /// edit-compile cycle.
    pub fn resolve<'a>(&'a self, file: &'a GgufFile) -> Result<Directory<'a>, Vec<WeightError>> {
        let mut errors = Vec::new();

        let declared = file.get_str("general.architecture");
        if declared != Some(self.architecture) {
            errors.push(WeightError::ArchitectureMismatch {
                expected: self.architecture.to_string(),
                found: declared.unwrap_or("<absent>").to_string(),
            });
        }

        let mut entries = Vec::with_capacity(self.specs.len());
        for spec in &self.specs {
            let Some(info) = file.tensor(&spec.name) else {
                errors.push(WeightError::Missing {
                    name: spec.name.clone(),
                });
                continue;
            };
            if info.dims != spec.dims {
                errors.push(WeightError::ShapeMismatch {
                    name: spec.name.clone(),
                    expected: spec.dims.clone(),
                    found: info.dims.clone(),
                });
                continue;
            }
            entries.push(Entry { spec, info });
        }

        if errors.is_empty() {
            Ok(Directory { entries })
        } else {
            Err(errors)
        }
    }
}

/// One resolved tensor: what the config expected, and what the file holds.
#[derive(Debug, Clone, Copy)]
pub struct Entry<'a> {
    /// The schema entry this satisfies.
    pub spec: &'a TensorSpec,
    /// The GGUF directory record, including type, offset, and byte size.
    pub info: &'a TensorInfo,
}

/// Every tensor the engine needs, resolved against a specific file.
#[derive(Debug, Clone)]
pub struct Directory<'a> {
    entries: Vec<Entry<'a>>,
}

impl<'a> Directory<'a> {
    /// All resolved tensors, in block order.
    pub fn entries(&self) -> &[Entry<'a>] {
        &self.entries
    }

    /// Number of resolved tensors.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the directory is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total bytes of tensor data this directory covers.
    ///
    /// This is the figure a device loader must fit in VRAM, before any cache
    /// or workspace allocation.
    pub fn total_bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.info.n_bytes).sum()
    }

    /// Bytes in one accounting section.
    pub fn section_bytes(&self, section: Section) -> u64 {
        self.entries
            .iter()
            .filter(|e| e.spec.role.section() == section)
            .map(|e| e.info.n_bytes)
            .sum()
    }

    /// Total parameter count — elements, not bytes.
    pub fn total_elements(&self) -> u64 {
        self.entries.iter().map(|e| e.info.n_elements).sum()
    }

    /// Elements in one accounting section.
    pub fn section_elements(&self, section: Section) -> u64 {
        self.entries
            .iter()
            .filter(|e| e.spec.role.section() == section)
            .map(|e| e.info.n_elements)
            .sum()
    }

    /// Look up one resolved tensor.
    pub fn find(&self, role: Role, layer: Option<u32>) -> Option<Entry<'a>> {
        self.entries
            .iter()
            .copied()
            .find(|e| e.spec.role == role && e.spec.layer == layer)
    }

    /// Distinct element types present, with a tensor count and byte total for
    /// each.
    ///
    /// The dequantization kernels must cover exactly this set — anything not
    /// listed here does not need a kernel, and anything listed does.
    pub fn type_histogram(&self) -> Vec<(GgmlType, usize, u64)> {
        let mut out: Vec<(GgmlType, usize, u64)> = Vec::new();
        for e in &self.entries {
            match out.iter_mut().find(|(t, _, _)| *t == e.info.ggml_type) {
                Some(slot) => {
                    slot.1 += 1;
                    slot.2 += e.info.n_bytes;
                }
                None => out.push((e.info.ggml_type, 1, e.info.n_bytes)),
            }
        }
        out.sort_by_key(|(t, _, _)| *t as i32);
        out
    }
}
