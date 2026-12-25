//! DFly2.1, the drafter Hy4.1-flash is published with: the shape this engine
//! reads from its GGUF (`tools/convert/hy4_dfly.py` writes it).
//!
//! A block drafter that keeps no cache. Its input is `[last token, mask x
//! n]`; every one of its layers is paired with one sparse layer of the
//! target and reads that layer's cache rows, at the positions the target's
//! own indexer picked for the row before the block, beside the block's rows
//! up to its own. So a row of the block depends on the rows before it alone,
//! and a shorter block is the beginning of a longer one.
//!
//! What the target gives it besides those rows is one hidden state, the last
//! consumed token's as the output head reads it: joined with the last
//! token's embedding, it is added to the block's first three rows through a
//! gate each (`fuse012`).
//!
//! Row `i` proposes token `i + 1`, the first from the last token itself
//! (`sample_from_anchor`). Its logits are the target's head's and a
//! correction of low rank computed from the row and the token proposed
//! before it; so tokens are chosen one after another, though the rows are
//! computed at once. A linear head over the row and the correction's bottleneck
//! gives the probability that the target will agree.
//!
//! Read from vLLM at `59e27f2` (`vllm/models/hy_v4/nvidia/dfly.py`,
//! `vllm/models/hy_v4/common/dfly_{speculator,inputs,target_reuse}.py`) and
//! SGLang's pull request 61121 at `fcde9ef`
//! (`python/sglang/srt/models/hunyuan_v4_dfly.py`), which agree. AngelSpec,
//! the publisher's training code, has the attention and an older fusion and
//! correction, and neither `fuse012` nor the logits' correction.

use llmcuda_gguf::{GgufFile, GgufValue};

use crate::metadata::Metadata;
use crate::{ConfigLoadError, Hy4Config, ModelConfig};

/// The architecture string of the drafter's file.
pub const ARCHITECTURE: &str = "dfly";

/// Rows of the block the target's hidden state is added to.
pub const FUSED_ROWS: usize = 3;

/// Configuration of a DFly2.1 drafter for an `hy_v4_flash` target.
#[derive(Debug, Clone, PartialEq)]
pub struct DflyConfig {
    /// Transformer blocks.
    pub num_layers: u32,
    /// Hidden width, the target's.
    pub hidden_size: u32,
    /// Query heads.
    pub heads: u32,
    /// Rank of the query projection.
    pub q_rank: u32,
    /// SwiGLU intermediate width.
    pub ffn_size: u32,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// The target layer each layer reads, counted from zero.
    pub target_layers: Vec<u32>,
    /// The trained block: the last token and the tokens it proposes.
    pub block_size: u32,
    /// Rank of the logits' correction.
    pub correction_rank: u32,
    /// Its SwiGLU intermediate width.
    pub correction_ffn: u32,
    /// The token a masked row embeds.
    pub mask_token: u32,
    /// Vocabulary, the target's.
    pub vocab_size: u32,
}

impl DflyConfig {
    /// Whether `file` is a DFly drafter, whatever target it is for.
    pub fn is_dfly(file: &GgufFile) -> bool {
        file.get_str("general.architecture") == Some(ARCHITECTURE)
    }

    /// Read the drafter and check it against the target it will draft for.
    pub fn from_gguf(file: &GgufFile, target: &ModelConfig) -> Result<Self, ConfigLoadError> {
        let m = Metadata(file);
        let c = Self::read(file)?;
        m.text("dfly.target_architecture", target.architecture)?;
        let Some(hy) = target.get::<Hy4Config>() else {
            return Err(Metadata::error(
                "dfly.target_architecture",
                "DFly drafts here for an hy_v4_flash target",
            ));
        };
        let sparse = |&l: &u32| l < target.num_layers && !hy.is_sliding(l);
        if !c.target_layers.iter().all(sparse) {
            return Err(Metadata::error(
                "dfly.target_layers",
                "must be sparse layers of the target",
            ));
        }
        // It reads the target's cache rows with the target's rotations, so
        // these are not its own to choose.
        let attention = &target.attention;
        for (key, needed) in [
            ("dfly.embedding_length", target.hidden_size),
            ("dfly.vocab_size", target.vocab_size),
            ("dfly.attention.key_length_mla", attention.head_dim),
            ("dfly.attention.value_length_mla", hy.value_dim),
            ("dfly.attention.kv_lora_rank", hy.kv_rank),
            ("dfly.rope.dimension_count", attention.rope_dim),
            ("dfly.target_top_k", hy.sparse_budget),
        ] {
            if m.uint(key)? != needed {
                return Err(Metadata::error(
                    key,
                    &format!("must be the target's {needed}"),
                ));
            }
        }
        if m.float("dfly.rope.freq_base")?.to_bits() != hy.rope_base_bits {
            return Err(Metadata::error(
                "dfly.rope.freq_base",
                "must be that of the target's sparse layers",
            ));
        }
        Ok(c)
    }

    /// Read the drafter, whatever it drafts for.
    pub fn read(file: &GgufFile) -> Result<Self, ConfigLoadError> {
        let m = Metadata(file);
        m.text("general.architecture", ARCHITECTURE)?;
        m.text("dfly.fusion", "fuse012")?;
        if !matches!(
            file.get("dfly.sample_from_anchor"),
            Some(GgufValue::Bool(true))
        ) {
            return Err(Metadata::error(
                "dfly.sample_from_anchor",
                "a block whose first row proposes nothing has no path here",
            ));
        }
        let layers = file.get_i32_array("dfly.target_layers").ok_or_else(|| {
            Metadata::error(
                "dfly.target_layers",
                "required i32 array missing or malformed",
            )
        })?;
        let mut target_layers = Vec::with_capacity(layers.len());
        for &layer in layers {
            let new = u32::try_from(layer).ok();
            let new = new.filter(|l| !target_layers.contains(l));
            target_layers.push(
                new.ok_or_else(|| Metadata::error("dfly.target_layers", "must be all different"))?,
            );
        }
        let c = Self {
            num_layers: m.positive("dfly.block_count")?,
            hidden_size: m.positive("dfly.embedding_length")?,
            heads: m.positive("dfly.attention.head_count")?,
            q_rank: m.positive("dfly.attention.q_lora_rank")?,
            ffn_size: m.positive("dfly.feed_forward_length")?,
            rms_eps: m.float("dfly.attention.layer_norm_rms_epsilon")?,
            target_layers,
            block_size: m.positive("dfly.block_size")?,
            correction_rank: m.positive("dfly.logit_correction.rank")?,
            correction_ffn: m.positive("dfly.logit_correction.feed_forward_length")?,
            mask_token: m.uint("tokenizer.ggml.mask_token_id")?,
            vocab_size: m.positive("dfly.vocab_size")?,
        };
        if c.target_layers.len() != c.num_layers as usize
            || c.block_size < 2
            || m.uint("dfly.logit_correction.slots")? != c.max_draft_tokens()
            || c.mask_token >= c.vocab_size
        {
            return Err(Metadata::error(
                "dfly",
                "needs a target layer a layer, a correction a proposed token, and a mask token",
            ));
        }
        Ok(c)
    }

    /// Most tokens one pass drafts.
    pub const fn max_draft_tokens(&self) -> u32 {
        self.block_size - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hy4::tests::flash;

    /// What `tools/convert/hy4_dfly.py` writes for the released drafter,
    /// but for the tensors.
    fn released() -> Vec<(&'static str, GgufValue)> {
        use GgufValue::{Bool, F32, String as Text, U32};
        let layers = llmcuda_gguf::GgufArray::I32(vec![25, 29, 33, 37, 41]);
        vec![
            ("general.architecture", Text("dfly".into())),
            ("dfly.target_architecture", Text("hy_v4_flash".into())),
            ("dfly.block_count", U32(5)),
            ("dfly.embedding_length", U32(3072)),
            ("dfly.feed_forward_length", U32(9216)),
            ("dfly.vocab_size", U32(120_832)),
            ("dfly.attention.head_count", U32(32)),
            ("dfly.attention.key_length_mla", U32(256)),
            ("dfly.attention.value_length_mla", U32(256)),
            ("dfly.attention.q_lora_rank", U32(1024)),
            ("dfly.attention.kv_lora_rank", U32(512)),
            ("dfly.attention.layer_norm_rms_epsilon", F32(1e-5)),
            ("dfly.rope.dimension_count", U32(64)),
            ("dfly.rope.freq_base", F32(1e7)),
            ("dfly.block_size", U32(8)),
            ("dfly.target_layers", GgufValue::Array(layers)),
            ("dfly.target_top_k", U32(2048)),
            ("dfly.fusion", Text("fuse012".into())),
            ("dfly.sample_from_anchor", Bool(true)),
            ("dfly.logit_correction.rank", U32(128)),
            ("dfly.logit_correction.feed_forward_length", U32(3072)),
            ("dfly.logit_correction.slots", U32(7)),
            ("tokenizer.ggml.mask_token_id", U32(120_009)),
        ]
    }

    /// A GGUF of `pairs` and no tensors.
    fn file(pairs: &[(&'static str, GgufValue)]) -> GgufFile {
        let text = |out: &mut Vec<u8>, s: &str| {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        };
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend((pairs.len() as u64).to_le_bytes());
        for (key, value) in pairs {
            text(&mut out, key);
            let mut put = |kind: u32, bytes: &[u8]| {
                out.extend(kind.to_le_bytes());
                out.extend(bytes);
            };
            match value {
                GgufValue::U32(v) => put(4, &v.to_le_bytes()),
                GgufValue::F32(v) => put(6, &v.to_le_bytes()),
                GgufValue::Bool(v) => put(7, &[u8::from(*v)]),
                GgufValue::String(s) => {
                    put(8, &[]);
                    text(&mut out, s);
                }
                GgufValue::Array(llmcuda_gguf::GgufArray::I32(v)) => {
                    put(9, &5u32.to_le_bytes());
                    out.extend((v.len() as u64).to_le_bytes());
                    v.iter().for_each(|v| out.extend(v.to_le_bytes()));
                }
                other => panic!("no writer for {other:?}"),
            }
        }
        out.resize(out.len().next_multiple_of(32), 0);
        GgufFile::from_bytes(out).expect("a file of metadata")
    }

    #[test]
    fn the_released_drafter() {
        let c = DflyConfig::from_gguf(&file(&released()), &flash()).unwrap();
        assert_eq!(c.target_layers, [25, 29, 33, 37, 41]);
        assert_eq!((c.num_layers, c.block_size), (5, 8));
        assert_eq!(c.max_draft_tokens(), 7);
        assert_eq!((c.mask_token, c.vocab_size), (120_009, 120_832));
    }

    /// One value away from the released drafter, each is refused: it would
    /// draft, and badly.
    #[test]
    fn a_drafter_for_something_else_is_refused() {
        use GgufValue::{Bool, F32, String as Text, U32};
        let layers = |l: [i32; 5]| GgufValue::Array(llmcuda_gguf::GgufArray::I32(l.to_vec()));
        for (key, value) in [
            // Counted from one, these would be sliding layers.
            ("dfly.target_layers", layers([24, 28, 32, 36, 40])),
            ("dfly.target_layers", layers([25, 29, 33, 37, 45])),
            ("dfly.target_layers", layers([25, 25, 33, 37, 41])),
            ("dfly.fusion", Text("slot0".into())),
            ("dfly.sample_from_anchor", Bool(false)),
            ("dfly.rope.freq_base", F32(1e4)),
            ("dfly.target_top_k", U32(1024)),
            ("dfly.logit_correction.slots", U32(5)),
            ("dfly.block_count", U32(4)),
            ("dfly.attention.kv_lora_rank", U32(256)),
            ("tokenizer.ggml.mask_token_id", U32(120_832)),
        ] {
            let mut pairs = released();
            let at = pairs.iter().position(|(k, _)| *k == key).unwrap();
            pairs[at].1 = value;
            let refused = DflyConfig::from_gguf(&file(&pairs), &flash());
            let said = refused.expect_err(key).to_string();
            assert!(said.contains("dfly"), "{key}: {said}");
        }
        let other = ModelConfig::qwen3_6_35b_a3b();
        assert!(DflyConfig::from_gguf(&file(&released()), &other).is_err());
    }
}
