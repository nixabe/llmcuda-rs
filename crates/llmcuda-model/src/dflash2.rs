//! The DFlash2 drafters trained for Qwen4-35B-A3B and for Muse Glimmer 1.5:
//! the shape this engine reads from their GGUFs.
//!
//! DFlash2 is a block drafter of the DFlash family ([`crate::dflash`]): a
//! small dense transformer reads `[last token, mask x n]` over a context it
//! never embeds — its keys and values there are projected from the target's
//! own hidden states — and proposes the block in one pass. It differs from
//! the first DFlash in three ways:
//!
//! - every layer's window slides, and its attention may be causal (the
//!   Qwen4 drafter's) or see the whole block (the Muse drafter's,
//!   `dflash.attention.causal = false`: a row reads every row of its block
//!   and the context its window reaches);
//! - each layer's attention and feed-forward are wrapped in a *dynamic
//!   convolution* over the block: a projection of the sublayer's normalized
//!   input (`attn_conv_proj`, `ffn_conv_proj`) gives every position a
//!   weight a channel group and tap, added to a learned base
//!   (`attn_conv_base`, `ffn_conv_base`), and the sublayer's input and
//!   output are each replaced by that weighting of themselves and the
//!   position before them;
//! - tokens are chosen by a *selector* rather than from the logits alone:
//!   the head's `top_k` candidates a position are scored against the token
//!   chosen before them through a low-rank pairwise term
//!   (`selector_successor`, `selector_predecessor`, gated by
//!   `selector_hidden` of the position's hidden row), and the block is the
//!   greedy walk of that lattice.
//!
//! Read from llama.cpp at `6dfe9daa38d` (`b13050`), the implementation the
//! shipped file (`dflash-Qwen4-35B-A3B-Q8_0.gguf`, a conversion of
//! `RadixArk/Qwen4-35B-A3B-Dflash2`) is for: `src/models/dflash.cpp`
//! (`load_arch_hparams`, `build_inject`, `build_layers`, `build_logits`),
//! `src/models/dflash2.cpp` (`build_dflash2_conv`,
//! `build_dflash2_selector`) and `common/speculative.cpp`
//! (`common_speculative_impl_draft_dflash2`). Which of the target's rows a
//! tap names is from unslothai/llama.cpp PR 544: for Qwen4-35B-A3B the
//! mixed rows a tapped layer's block reads (`attn_mix.cur`), not the mean
//! of its streams. For `muse-glimmer` a tap is a layer's input, the residual
//! stream (llama.cpp `79513e8`, `src/models/muse-glimmer.cpp`:
//! `t_layer_inp[il] = inpL`), and the file
//! (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`) has no
//! `dflash.rope.dimension_count`: the rotation is over all of a head, as
//! llama.cpp's `n_rot` defaults.

use llmcuda_gguf::GgufFile;

use crate::ConfigLoadError;
use crate::metadata::Metadata;

/// Configuration of a DFlash2 drafter for a `qwen4exp` or `muse-glimmer`
/// target.
#[derive(Debug, Clone, PartialEq)]
pub struct Dflash2Config {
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
    /// A row attends keys fewer than this many positions behind it.
    pub sliding_window: u32,
    /// Whether a row of the block reads only the rows before it; without,
    /// it reads all of them.
    pub causal: bool,
    /// The target layers whose block input the drafter reads, in the order
    /// the shared projection (`fc`) takes them.
    pub target_layers: Vec<u32>,
    /// The trained block: the committed token and `block_size - 1` masks.
    pub block_size: u32,
    /// Taps of a dynamic convolution: a position and those before it.
    pub conv_kernel: u32,
    /// Channels that share one dynamic weight.
    pub conv_group: u32,
    /// Rank of the selector's pairwise term.
    pub selector_rank: u32,
    /// Candidates a position the selector scores.
    pub selector_top_k: u32,
    /// The token a masked position embeds.
    pub mask_token: u32,
    /// Vocabulary, the target's.
    pub vocab_size: u32,
}

impl Dflash2Config {
    /// Whether `file` is a DFlash2 drafter (a `dflash` file with a
    /// selector), whatever target it is for.
    pub fn is_dflash2(file: &GgufFile) -> bool {
        file.get_str("general.architecture") == Some(crate::dflash::DFLASH_ARCHITECTURE)
            && file.tensor("selector_hidden.weight").is_some()
    }

    /// Read the drafter and check it against the target it will draft for:
    /// `qwen4exp`, whose path runs the causal block, or `muse-glimmer`,
    /// whose path runs the block that sees itself whole. Refuses every
    /// variant this engine has no path for rather than drafting wrongly
    /// from it.
    pub fn from_gguf(
        file: &GgufFile,
        target: &crate::ModelConfig,
    ) -> Result<Self, ConfigLoadError> {
        let m = Metadata(file);
        m.text("general.architecture", crate::dflash::DFLASH_ARCHITECTURE)?;
        if !target.has::<crate::Qwen4Config>() && !target.has::<crate::MuseConfig>() {
            return Err(Metadata::error(
                "general.architecture",
                "DFlash2 drafts here for a qwen4exp or muse-glimmer target",
            ));
        }
        // Variants with no path here, named by what marks them.
        for (name, why) in [
            ("token_embd.weight", "embeddings of its own"),
            ("output.weight", "an output head of its own"),
            ("d2t", "a reduced draft vocabulary"),
            ("markov_w1.weight", "a Markov head (DSpark)"),
            ("blk.0.ctx_mix.weight", "per-layer context mixes"),
            ("token_embd_norm.weight", "a norm of the committed token"),
            ("blk.0.post_attention_norm.weight", "post-sublayer norms"),
            ("blk.0.attn_sinks.weight", "attention sinks"),
        ] {
            if file.tensor(name).is_some() {
                return Err(Metadata::error(name, &format!("unsupported: {why}")));
            }
        }
        for name in [
            "fc.weight",
            "enc.output_norm.weight",
            "output_norm.weight",
            "selector_hidden.weight",
            "selector_predecessor.weight",
            "selector_successor.weight",
            "blk.0.attn_conv_base",
            "blk.0.attn_conv_proj.weight",
            "blk.0.ffn_conv_base",
            "blk.0.ffn_conv_proj.weight",
            "blk.0.attn_v.weight",
        ] {
            if file.tensor(name).is_none() {
                return Err(Metadata::error(name, "missing: not the DFlash2 layout"));
            }
        }
        // Scales and caps this path does not apply: refused unless they
        // are the identity.
        for (key, identity) in [
            ("dflash.embedding_scale", 0.0f32),
            ("dflash.attention.scale", 0.0),
            ("dflash.attention.value_scale", 0.0),
            ("dflash.final_logit_softcapping", 0.0),
        ] {
            if file.get_f32(key).is_some_and(|v| v != identity) {
                return Err(Metadata::error(key, "unsupported: must be absent or zero"));
            }
        }
        if file
            .get_f32("dflash.logit_scale")
            .is_some_and(|v| v != 1.0 && v != 0.0)
        {
            return Err(Metadata::error(
                "dflash.logit_scale",
                "unsupported: must be one",
            ));
        }
        if file
            .get_str("dflash.hidden_act")
            .is_some_and(|a| a != "silu")
        {
            return Err(Metadata::error("dflash.hidden_act", "expected silu"));
        }
        let causal = match file.get("dflash.attention.causal") {
            Some(llmcuda_gguf::GgufValue::Bool(causal)) => *causal,
            _ => {
                return Err(Metadata::error(
                    "dflash.attention.causal",
                    "required bool missing or malformed",
                ));
            }
        };
        // Each target's path runs one form of the block.
        if causal != target.has::<crate::Qwen4Config>() {
            return Err(Metadata::error(
                "dflash.attention.causal",
                if causal {
                    "this target's path runs the block that sees itself whole"
                } else {
                    "this target's path runs the causal block"
                },
            ));
        }
        let swa = file
            .get_bool_array("dflash.attention.sliding_window_pattern")
            .ok_or_else(|| {
                Metadata::error(
                    "dflash.attention.sliding_window_pattern",
                    "required bool array missing or malformed",
                )
            })?;
        let taps = file.get_i32_array("dflash.target_layers").ok_or_else(|| {
            Metadata::error(
                "dflash.target_layers",
                "required i32 array missing or malformed",
            )
        })?;
        let mut target_layers = Vec::with_capacity(taps.len());
        for &tap in taps {
            if tap < 0 || tap as u32 >= target.num_layers || target_layers.contains(&(tap as u32)) {
                return Err(Metadata::error(
                    "dflash.target_layers",
                    "taps must be unique layers of the target",
                ));
            }
            target_layers.push(tap as u32);
        }
        let selector = file
            .tensor("selector_predecessor.weight")
            .expect("checked above");
        if selector.dims.len() != 2 {
            return Err(Metadata::error(
                "selector_predecessor.weight",
                "expected a matrix",
            ));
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
            sliding_window: m.positive("dflash.attention.sliding_window")?,
            causal,
            target_layers,
            block_size: m.positive("dflash.block_size")?,
            conv_kernel: m.positive("dflash.conv_kernel_size")?,
            conv_group: m.positive("dflash.conv_group_size")?,
            selector_rank: m.positive("dflash.selector_rank")?,
            selector_top_k: m.positive("dflash.selector_top_k")?,
            mask_token: m.uint("tokenizer.ggml.mask_token_id")?,
            vocab_size: selector.dims[1] as u32,
        };
        if c.hidden_size != target.hidden_size || c.vocab_size != target.vocab_size {
            return Err(Metadata::error(
                "dflash.embedding_length/selector_predecessor.weight",
                "the drafter's width and vocabulary must be the target's",
            ));
        }
        if c.block_size < 2
            || c.target_layers.is_empty()
            || swa.len() != c.num_layers as usize
            || swa.iter().any(|sliding| !sliding)
            || c.mask_token >= c.vocab_size
        {
            return Err(Metadata::error(
                "dflash",
                "invalid block size, target taps or mask token, or a layer whose window does not slide",
            ));
        }
        let rotated = match file.get("dflash.rope.dimension_count") {
            None => c.head_dim,
            Some(_) => m.positive("dflash.rope.dimension_count")?,
        };
        if !c.num_q_heads.is_multiple_of(c.num_kv_heads)
            || c.head_dim != m.positive("dflash.attention.value_length")?
            || c.head_dim != rotated
            || !c.head_dim.is_multiple_of(2)
        {
            return Err(Metadata::error(
                "dflash.attention",
                "requires integral GQA, equal even key/value head dimensions, and rope over all of one",
            ));
        }
        // The convolution this path runs is a position and the one before
        // it; the selector's rows are read a token.
        if c.conv_kernel != 2
            || !c.hidden_size.is_multiple_of(c.conv_group)
            || selector.dims[0] as u32 != c.selector_rank
            || c.selector_top_k > c.vocab_size
        {
            return Err(Metadata::error(
                "dflash.conv_kernel_size/conv_group_size/selector_rank",
                "requires a two-tap convolution over whole channel groups and a selector of the stated rank",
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

    /// Width of a dynamic convolution's projection: a weight a channel
    /// group, tap and side (the sublayer's input, then its output).
    pub const fn conv_dim(&self) -> u32 {
        2 * self.conv_kernel * (self.hidden_size / self.conv_group)
    }

    /// Positions a sequence's cache holds a layer: the window a row reads,
    /// and a margin of twice the widest write (`max_rows` injected rows, or
    /// a block) so that a slide moves the kept rows in a piece or two.
    pub fn cache_rows(&self, max_rows: usize) -> usize {
        self.sliding_window as usize + 2 * (max_rows + self.block_size as usize)
    }

    /// Device bytes of one sequence's drafter caches: binary16 keys and
    /// values, every layer.
    pub fn context_bytes(&self, max_rows: usize) -> u64 {
        self.num_layers as u64 * self.cache_rows(max_rows) as u64 * 2 * 2 * self.kv_dim() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shipped `dflash-Qwen4-35B-A3B-Q8_0.gguf`, transcribed.
    fn shipped() -> Dflash2Config {
        Dflash2Config {
            num_layers: 5,
            hidden_size: 2048,
            num_q_heads: 16,
            num_kv_heads: 2,
            head_dim: 128,
            ffn_size: 6144,
            rms_eps: 1e-6,
            rope_theta: 1e7,
            sliding_window: 2048,
            causal: true,
            target_layers: vec![20, 24, 28, 32, 36],
            block_size: 8,
            conv_kernel: 2,
            conv_group: 16,
            selector_rank: 256,
            selector_top_k: 16,
            mask_token: 248_077,
            vocab_size: 248_320,
        }
    }

    #[test]
    fn the_shipped_drafter_s_derived_shapes() {
        let c = shipped();
        assert_eq!(c.q_dim(), 2048);
        assert_eq!(c.kv_dim(), 256);
        assert_eq!(c.max_draft_tokens(), 7);
        assert_eq!(c.conv_dim(), 512);
        // A window, and twice a 512-row injection and a block.
        assert_eq!(c.cache_rows(512), 2048 + 1040);
        // Five layers of binary16 keys and values, 1 KiB a position.
        assert_eq!(c.context_bytes(512), 5 * 3088 * 1024);
    }

    /// The shipped `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, transcribed.
    #[test]
    fn the_muse_drafter_s_derived_shapes() {
        let c = Dflash2Config {
            num_layers: 5,
            hidden_size: 6656,
            num_q_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            ffn_size: 19968,
            rms_eps: 1e-5,
            rope_theta: 5e5,
            sliding_window: 2048,
            causal: false,
            target_layers: vec![2, 14, 26, 38, 50],
            block_size: 16,
            conv_kernel: 2,
            conv_group: 16,
            selector_rank: 256,
            selector_top_k: 16,
            mask_token: 201_818,
            vocab_size: 202_048,
        };
        assert_eq!(c.q_dim(), 4096);
        assert_eq!(c.kv_dim(), 1024);
        assert_eq!(c.max_draft_tokens(), 15);
        assert_eq!(c.conv_dim(), 1664);
        // Five layers of binary16 keys and values, 4 KiB a position.
        assert_eq!(c.context_bytes(2048), 5 * (2048 + 2 * 2064) * 4096);
    }
}
