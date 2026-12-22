//! The DSpark drafter trained for Inkling 2: the shape this engine reads
//! from its GGUF.
//!
//! DSpark is DFlash ([`crate::dflash`]) with a recurrent Markov head: a
//! small dense transformer in-fills a block of masked positions in one
//! pass over a context it never embeds — its keys and values there are
//! projected from the target model's own hidden states — and a rank-256
//! recurrent head then biases each drafted position's logits by the token
//! drafted before it.
//!
//! The Inkling drafter differs from the Qwen DFlash drafter in every part
//! but the transformer block:
//!
//! - no shared `fc`. Each drafter layer mixes the target's taps itself
//!   (`ctx_mix`, a weight a tap), normalizes the mix (`ctx_norm`) and
//!   projects it with context projections of its own (`attn_k_ctx`,
//!   `attn_v_ctx`, and a key norm `attn_k_ctx_norm`);
//! - the taps are indexed by layer *visit*, not by layer: Inkling runs
//!   layers 6 to 17 three times, so its 24 layers are 48 visits, and the
//!   index one past the last visit names the output norm's result;
//! - masked slots are learned rows (`mask_embd`, a row a slot) rather than
//!   the embedding of a mask token, and the committed token's embedding is
//!   normalized (`token_embd_norm`);
//! - a sliding layer masks every row of a block by the window of its first;
//! - the Markov head is the recurrent one (`joint_proj`) and reads a mix of
//!   the taps at the last committed position (`markov_ctx_mix`).
//!
//! Read from llama.cpp PR 32218, the implementation the shipped file
//! (`dspark-Inkling-2-Mini-Q8_0.gguf`) was converted for:
//! `src/models/dflash.cpp` (`load_arch_hparams`, `build_inject_ctx_mix`,
//! `build_layers`), `src/models/dspark.cpp` (`build_dspark_inp_block`,
//! `build_dspark_markov_head`), `src/models/inkling2-loop.cpp`
//! (`t_layer_inp`) and `common/speculative.cpp`
//! (`common_speculative_impl_draft_dspark`).

use llmcuda_gguf::{GgufFile, GgufValue};

use crate::ConfigLoadError;
use crate::metadata::Metadata;

/// Configuration of a DSpark drafter for an Inkling 2 target.
#[derive(Debug, Clone, PartialEq)]
pub struct DSparkConfig {
    /// Dense transformer blocks.
    pub num_layers: u32,
    /// Hidden width, the target's.
    pub hidden_size: u32,
    /// Query heads.
    pub num_q_heads: u32,
    /// Key/value heads.
    pub num_kv_heads: u32,
    /// Head dimension of q, k and v.
    pub head_dim: u32,
    /// SwiGLU intermediate width.
    pub ffn_size: u32,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// Rotary base.
    pub rope_theta: f32,
    /// Window of the layers `swa_pattern` marks: a block attends keys less
    /// than this many positions behind its first row, and all of itself.
    pub sliding_window: u32,
    /// Per layer: sliding window, or the whole context.
    pub swa_pattern: Vec<bool>,
    /// The target's residual stream entering these layer visits, in mix
    /// order; `target_visits` (one past the last) is the output norm's
    /// result.
    pub target_layers: Vec<u32>,
    /// Layer visits of the target: the largest tap index.
    pub target_visits: u32,
    /// The trained block: the committed token and `block_size - 1` masks.
    pub block_size: u32,
    /// Rank of the Markov head.
    pub markov_rank: u32,
    /// Soft cap of the biased logits, zero for none.
    pub softcap: f32,
    /// Vocabulary, the target's.
    pub vocab_size: u32,
}

impl DSparkConfig {
    /// Whether `file` is a DSpark drafter (a `dflash` file with a Markov
    /// head), whatever target it is for.
    pub fn is_dspark(file: &GgufFile) -> bool {
        file.get_str("general.architecture") == Some(crate::dflash::DFLASH_ARCHITECTURE)
            && file.tensor("markov_w1.weight").is_some()
    }

    /// Read the drafter and check it against the Inkling target it will
    /// draft for. Refuses every variant this engine has no path for rather
    /// than drafting wrongly from it.
    pub fn from_gguf(
        file: &GgufFile,
        target: &crate::ModelConfig,
    ) -> Result<Self, ConfigLoadError> {
        let m = Metadata(file);
        m.text("general.architecture", crate::dflash::DFLASH_ARCHITECTURE)?;
        let Some(inkling) = target.get::<crate::InklingConfig>().copied() else {
            return Err(Metadata::error(
                "general.architecture",
                "this DSpark path drafts for an inkling2_loop target",
            ));
        };
        let flag = |key: &str, default: bool| match file.get(key) {
            Some(GgufValue::Bool(v)) => *v,
            _ => default,
        };
        // Variants with no path here, named by what marks them.
        for (name, why) in [
            (
                "fc.weight",
                "a shared context projection (Qwen-style DFlash)",
            ),
            ("token_embd.weight", "embeddings of its own"),
            ("output.weight", "an output head of its own"),
            ("d2t", "a reduced draft vocabulary"),
            ("conf_proj.weight", "a confidence head"),
            ("selector_hidden.weight", "a DFlash2 selector"),
        ] {
            if file.tensor(name).is_some() {
                return Err(Metadata::error(name, &format!("unsupported: {why}")));
            }
        }
        for name in [
            "markov_w1.weight",
            "markov_w2.weight",
            "joint_proj.weight",
            "markov_ctx_mix.weight",
            "mask_embd.weight",
            "token_embd_norm.weight",
            "blk.0.ctx_mix.weight",
        ] {
            if file.tensor(name).is_none() {
                return Err(Metadata::error(
                    name,
                    "missing: this path reads the Inkling DSpark layout",
                ));
            }
        }
        if !flag("dflash.has_markov_context", false)
            || flag("dflash.sample_from_anchor", true)
            || flag("dflash.has_confidence_head", false)
        {
            return Err(Metadata::error(
                "dflash.has_markov_context/sample_from_anchor/has_confidence_head",
                "expected true/false/false",
            ));
        }
        let swa_pattern = file
            .get_bool_array("dflash.attention.sliding_window_pattern")
            .ok_or_else(|| {
                Metadata::error(
                    "dflash.attention.sliding_window_pattern",
                    "required bool array missing or malformed",
                )
            })?
            .to_vec();
        let target_visits = inkling.slots(target.num_layers);
        let taps = file.get_i32_array("dflash.target_layers").ok_or_else(|| {
            Metadata::error(
                "dflash.target_layers",
                "required i32 array missing or malformed",
            )
        })?;
        let mut target_layers = Vec::with_capacity(taps.len());
        for &tap in taps {
            if tap < 0 || tap as u32 > target_visits || target_layers.contains(&(tap as u32)) {
                return Err(Metadata::error(
                    "dflash.target_layers",
                    "taps must be unique layer visits of the target, or one past the last",
                ));
            }
            target_layers.push(tap as u32);
        }
        let w1 = file.tensor("markov_w1.weight").expect("checked above");
        if w1.dims.len() != 2 {
            return Err(Metadata::error("markov_w1.weight", "expected a matrix"));
        }
        let c = Self {
            num_layers: m.positive("dflash.block_count")?,
            hidden_size: m.positive("dflash.embedding_length")?,
            num_q_heads: m.positive("dflash.attention.head_count")?,
            num_kv_heads: m.positive("dflash.attention.head_count_kv")?,
            head_dim: m.positive("dflash.attention.key_length")?,
            ffn_size: m.positive("dflash.feed_forward_length")?,
            rms_eps: m.float("dflash.attention.layer_norm_rms_epsilon")?,
            rope_theta: m.float("dflash.rope.freq_base")?,
            sliding_window: m.uint("dflash.attention.sliding_window")?,
            swa_pattern,
            target_layers,
            target_visits,
            block_size: m.positive("dflash.block_size")?,
            markov_rank: w1.dims[0] as u32,
            softcap: file
                .get_f32("dflash.final_logit_softcapping")
                .unwrap_or(0.0),
            vocab_size: w1.dims[1] as u32,
        };
        if c.hidden_size != target.hidden_size || c.vocab_size != target.vocab_size {
            return Err(Metadata::error(
                "dflash.embedding_length/markov_w1.weight",
                "the drafter's width and vocabulary must be the target's",
            ));
        }
        if c.block_size < 2
            || c.target_layers.is_empty()
            || c.swa_pattern.len() != c.num_layers as usize
            || (c.sliding_window == 0 && c.swa_pattern.iter().any(|v| *v))
            || c.markov_rank == 0
        {
            return Err(Metadata::error(
                "dflash",
                "invalid block size, target taps, sliding-window pattern or Markov rank",
            ));
        }
        if !c.num_q_heads.is_multiple_of(c.num_kv_heads)
            || c.head_dim != m.positive("dflash.attention.value_length")?
            || c.head_dim != m.positive("dflash.rope.dimension_count")?
            || !c.head_dim.is_multiple_of(2)
        {
            return Err(Metadata::error(
                "dflash.attention",
                "requires integral GQA, equal even key/value head dimensions, and rope over all of one",
            ));
        }
        if !c.softcap.is_finite() || c.softcap < 0.0 {
            return Err(Metadata::error(
                "dflash.final_logit_softcapping",
                "must be finite and not negative",
            ));
        }
        Ok(c)
    }

    /// Width of the query projection's output.
    pub const fn q_dim(&self) -> u32 {
        self.num_q_heads * self.head_dim
    }

    /// Width of a key or value projection's output.
    pub const fn kv_dim(&self) -> u32 {
        self.num_kv_heads * self.head_dim
    }

    /// Most tokens one pass drafts: the block minus its committed token.
    pub const fn max_draft_tokens(&self) -> u32 {
        self.block_size - 1
    }

    /// The taps that are layer visits, in mix order, each with its place
    /// in the mix; the output norm's result is the tap these leave out.
    pub fn visit_taps(&self) -> impl Iterator<Item = (usize, u32)> + '_ {
        self.target_layers
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, tap)| *tap < self.target_visits)
    }

    /// Bytes one position of one drafter layer's cache holds: binary16
    /// keys and values.
    pub const fn cache_bytes_per_position(&self) -> u64 {
        2 * 2 * self.kv_dim() as u64
    }

    /// Rows a sliding cache keeps past its window before it slides, at
    /// most: what one slide moves is bounded by this.
    pub const SLIDE_MARGIN: usize = 4096;

    /// The cache of drafter layer `layer` for a sequence of `capacity`
    /// positions (its drafted block included): the positions its buffers
    /// hold, and how many of them stay behind a write when the buffers
    /// slide.
    ///
    /// A sliding layer's block reads the `sliding_window - 1` positions
    /// before it; a full-attention layer reads every position, or the most
    /// recent `full_keep` when the server bounds it. Past what is kept the
    /// buffers hold a margin — twice the widest write (`max_rows` injected
    /// rows, or a block), so that a slide moves the kept rows in a piece or
    /// two — and never more than the sequence itself.
    pub fn cache_shape(
        &self,
        layer: usize,
        capacity: usize,
        max_rows: usize,
        full_keep: Option<usize>,
    ) -> (usize, usize) {
        let keep = if self.swa_pattern[layer] {
            (self.sliding_window as usize).saturating_sub(1)
        } else {
            full_keep.unwrap_or(capacity)
        };
        let margin = (2 * (max_rows + self.block_size as usize)).max(keep.min(Self::SLIDE_MARGIN));
        ((keep + margin).min(capacity), keep)
    }

    /// Device bytes of one sequence's drafter caches, for a sequence of
    /// `positions` positions.
    pub fn context_bytes(
        &self,
        positions: usize,
        max_rows: usize,
        full_keep: Option<usize>,
    ) -> u64 {
        let capacity = positions + self.block_size as usize;
        (0..self.num_layers as usize)
            .map(|l| self.cache_shape(l, capacity, max_rows, full_keep).0 as u64)
            .sum::<u64>()
            * self.cache_bytes_per_position()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shipped `dspark-Inkling-2-Mini-Q8_0.gguf`, transcribed.
    fn shipped() -> DSparkConfig {
        DSparkConfig {
            num_layers: 3,
            hidden_size: 2304,
            num_q_heads: 24,
            num_kv_heads: 8,
            head_dim: 128,
            ffn_size: 9216,
            rms_eps: 1e-6,
            rope_theta: 1e6,
            sliding_window: 1025,
            swa_pattern: vec![true, false, true],
            target_layers: vec![5, 23, 41, 48],
            target_visits: 48,
            block_size: 8,
            markov_rank: 256,
            softcap: 30.0,
            vocab_size: 200_058,
        }
    }

    #[test]
    fn the_output_norm_tap_is_not_a_layer_visit() {
        let c = shipped();
        assert_eq!(
            c.visit_taps().collect::<Vec<_>>(),
            [(0, 5), (1, 23), (2, 41)]
        );
        assert_eq!(c.max_draft_tokens(), 7);
        assert_eq!(c.cache_bytes_per_position(), 4096);
    }

    #[test]
    fn a_sliding_layer_keeps_its_window_and_a_margin_whatever_the_sequence() {
        let c = shipped();
        // A window of 1,025 reads 1,024 positions behind a block. The
        // margin is twice the widest write, or the window when that is
        // more.
        assert_eq!(c.cache_shape(0, 262_152, 256, None), (2048, 1024));
        assert_eq!(c.cache_shape(2, 262_152, 2048, None), (1024 + 4112, 1024));
        // Never more than the sequence.
        assert_eq!(c.cache_shape(0, 300, 256, None), (300, 1024));
    }

    #[test]
    fn the_full_layer_keeps_everything_unless_bounded() {
        let c = shipped();
        assert_eq!(c.cache_shape(1, 262_152, 256, None), (262_152, 262_152));
        assert_eq!(
            c.cache_shape(1, 262_152, 256, Some(32_768)),
            (32_768 + 4096, 32_768)
        );
        // A bound past the sequence bounds nothing.
        assert_eq!(c.cache_shape(1, 5000, 256, Some(32_768)), (5000, 32_768));

        // 262,144 positions: 4 KiB each for the full layer, and two short
        // buffers.
        let all = c.context_bytes(262_144, 256, None);
        assert_eq!(all, (262_152 + 2 * 2048) * 4096);
        let bounded = c.context_bytes(262_144, 256, Some(32_768));
        assert_eq!(bounded, (36_864 + 2 * 2048) * 4096);
        assert!(bounded < all / 6);
    }
}
