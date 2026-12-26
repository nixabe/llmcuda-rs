//! `hy_v4_flash` (Hy4.1-flash): latent attention over sparse and
//! sliding-window layers, 512 routed experts in a narrower latent space,
//! parallel residual streams and an n-gram hash embedding.
//!
//! What a layer is, following llama.cpp's
//! `llama_model_hy_v4_flash::load_arch_hparams` and its graph
//! (`src/models/hy-v4-flash.cpp`) at 79513e8:
//!
//! - **Attention** is one multi-head latent geometry for every layer. A
//!   position leaves one cache row, [`Hy4Config::cache_row`] wide, that
//!   every head reads. Three layers in four see a window of
//!   [`Hy4Config::sliding_window`] positions; the others see the
//!   [`Hy4Config::sparse_budget`] positions a pooled indexer picks. Only the
//!   latter's caches grow with the sequence.
//! - **Feed-forward** is one dense SwiGLU at the front and routed experts
//!   after it, which take and give vectors of [`Hy4Config::latent`].
//! - **The residual** is [`Hy4Config::streams`] parallel copies of the
//!   hidden state, read through a gate before each block and written with
//!   one weight a stream after it.
//! - **Engram**: at four layers, rows of one hashed table, chosen by the
//!   last two and three tokens, are added to the streams. The table is a
//!   third of the file and stays in host memory.

use std::sync::Arc;

use llmcuda_gguf::GgufFile;

use crate::ModelConfig;
use crate::config::{
    AttentionConfig, DenseFfnConfig, FfnConfig, GdnConfig, KvCacheType, KvCacheTypes, MoeConfig,
};
use crate::features::{CacheFormats, DeviceBackend, Drafters, Features, PrefixReuse};
use crate::gguf::{ConfigLoadError, Keys, check, invalid};
use crate::qwen4::EngramStore;
use crate::settings::{ModelSettings, Settings};
use crate::split::SplitModes;

/// The architecture string.
pub const ARCHITECTURE: &str = "hy_v4_flash";

/// The n-gram table's tensor.
pub const ENGRAM_TABLE: &str = "per_layer_token_embd.weight";

/// What each row of an image stands under in a prompt, the newline rows that
/// end its lines among them, and what a video's would.
pub const IMAGE_TOKEN: &str = "<｜hy_image▁pad:opensource｜>";
pub const VIDEO_TOKEN: &str = "<｜hy_video▁pad:opensource｜>";

/// The most layers a file may hold: the layer kinds are a bit mask.
pub const MAX_LAYERS: u32 = 64;

/// The n-gram hash embeddings: one table, and a hash of its own for each
/// layer that reads it.
///
/// A position hashes itself with its predecessors, newest first, as
/// `llama_model_hy_v4_flash::engram_hash` does:
///
/// ```text
/// mixed_n = (id[p] * m[0]) ^ ... ^ (id[p - n + 1] * m[n - 1])   (u64, wrapping)
/// row     = mixed_n % head_rows[h] + head_offsets[h]
/// ```
///
/// where `id` is the token's entry in [`Self::token_map`], which folds
/// tokens that spell alike onto one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy4Engram {
    /// The layers whose input the embedding is added to, ascending.
    pub layers: Vec<u32>,
    /// Longest n-gram hashed; orders `2..=ngram` each have their own heads.
    pub ngram: u32,
    /// Hash heads an order.
    pub heads_per_ngram: u32,
    /// Width of one table row.
    pub row_dim: u32,
    /// Rows the file's table holds.
    pub table_rows: u64,
    /// What a position before the sequence hashes as: a token, looked up in
    /// `token_map`.
    pub pad_token: u32,
    /// The tokens an image's and a video's rows stand under in a prompt.
    pub visual_tokens: Arc<[u32]>,
    /// The hashed id of every token.
    pub token_map: Arc<[u32]>,
    /// `[layer of layers][ngram]`, newest token first.
    pub multipliers: Arc<[u64]>,
    /// `[layer of layers][heads]`: first table row of a head's range.
    pub head_offsets: Arc<[u32]>,
    /// `[layer of layers][heads]`: rows in it, the modulus of its hash.
    pub head_rows: Arc<[u32]>,
}

impl Hy4Engram {
    /// Hash heads in all, and so table rows a position gathers a layer.
    pub const fn heads(&self) -> usize {
        ((self.ngram - 1) * self.heads_per_ngram) as usize
    }

    /// Width of a position's gathered rows side by side.
    pub const fn width(&self) -> usize {
        self.heads() * self.row_dim as usize
    }

    /// Which of the hashing layers `layer` is, if it is one.
    pub fn module(&self, layer: u32) -> Option<usize> {
        self.layers.iter().position(|&l| l == layer)
    }

    /// The id `token` is hashed as; `None` outside the map.
    fn id(&self, token: u32) -> Option<u64> {
        self.token_map.get(token as usize).copied().map(u64::from)
    }

    /// The rows one position gathers for hashing layer `module`, in head
    /// order. `window` is the position's token and its predecessors, newest
    /// first, `ngram` long; `None` before the sequence. An image's rows are
    /// among a later token's predecessors, as the token they stand under.
    ///
    /// The rows of a position whose token is not hashed ([`Self::hashes`])
    /// do not count, and its embedding must be left out.
    pub fn rows(&self, module: usize, window: &[Option<u32>], out: &mut [u32]) {
        let (n, heads) = (self.ngram as usize, self.heads());
        assert_eq!(window.len(), n, "one window entry per n-gram position");
        assert_eq!(out.len(), heads, "one row per head");
        let pad = self.id(self.pad_token).expect("checked when read");
        let id = |s: usize| window[s].and_then(|t| self.id(t));
        let multiplier = &self.multipliers[module * n..][..n];
        let offsets = &self.head_offsets[module * heads..][..heads];
        let moduli = &self.head_rows[module * heads..][..heads];
        let mut mixed = id(0).unwrap_or(pad).wrapping_mul(multiplier[0]);
        for (order, out) in out.chunks_mut(self.heads_per_ngram as usize).enumerate() {
            let s = order + 1;
            mixed ^= id(s).unwrap_or(pad).wrapping_mul(multiplier[s]);
            for (g, row) in out.iter_mut().enumerate() {
                let h = order * self.heads_per_ngram as usize + g;
                *row = (mixed % u64::from(moduli[h])) as u32 + offsets[h];
            }
        }
    }

    /// Whether a position of `token` has an n-gram: an image's and a
    /// padding token's have none.
    ///
    /// The publisher's rule, `no_hash` in `FlashEngramHasher::forward`
    /// (SGLang, `models/hunyuan_v4_flash.py`). llama.cpp's is another: there
    /// an image's rows are no tokens at all, and the ones after them hash
    /// the padding token in their place.
    pub fn hashes(&self, token: u32) -> bool {
        token != self.pad_token && !self.visual_tokens.contains(&token) && self.id(token).is_some()
    }
}

/// What `hy_v4_flash` adds to [`ModelConfig`].
///
/// Floats are stored as their bits so the configuration stays `Eq`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy4Config {
    /// Bit `i`: layer `i` attends over a sliding window. The other layers
    /// attend over what their indexer picks.
    pub sliding_layers: u64,
    /// Positions a sliding layer reads, its own included.
    pub sliding_window: u32,
    /// Query heads of a sliding layer; a sparse one has
    /// [`AttentionConfig::q_heads`].
    pub sliding_heads: u32,
    /// Rank of the query projection.
    pub q_rank: u32,
    /// Width of the latent a position's key and value are both read from.
    pub kv_rank: u32,
    /// Width of a value head after its projection from the latent.
    pub value_dim: u32,
    /// Bits of the rotary base of the sparse and of the sliding layers.
    pub rope_base_bits: u32,
    pub sliding_rope_base_bits: u32,
    /// Rotary pairs turned by a position's time, row and column.
    pub rope_sections: [u32; 3],
    /// Bits of the epsilon of every RMS norm but the n-gram embedding's.
    pub rms_eps_bits: u32,
    /// Layers at the front with a dense feed-forward block.
    pub leading_dense: u32,
    /// Its width.
    pub dense_intermediate: u32,
    /// Width of what the routed experts take and give.
    pub latent: u32,
    /// Bits of the factor on the normalized routing weights.
    pub route_scale_bits: u32,
    /// Bits of the bound on the routed experts' gate and up values; zero for
    /// none.
    pub expert_clamp_bits: u32,
    /// Parallel residual streams.
    pub streams: u32,
    /// Bits of what is added to every stream gate.
    pub stream_eps_bits: u32,
    /// Bits of the factor on the gates a block's output is written with.
    pub stream_magnitude_bits: u32,
    /// Query heads of a sparse layer's indexer, over one key.
    pub indexer_heads: u32,
    /// Width of an indexer head.
    pub indexer_dim: u32,
    /// Positions an indexer pool holds, in sequence order.
    pub pool: u32,
    /// Most positions a sparse layer reads, the query's own pool included.
    pub sparse_budget: u32,
    /// The n-gram hash embeddings, when the file has them.
    pub engram: Option<Hy4Engram>,
    /// Where their table is held. A serving choice.
    pub engram_store: EngramStore,
    /// The widest prefill pass served, in rows, which a sliding layer's ring
    /// leaves room for. A serving choice.
    pub serving_pass_rows: u32,
}

impl Hy4Config {
    /// The widest pass any server builds, in rows.
    pub const SERVING_PASS_ROWS: u32 = 2048;

    /// The epsilon of the n-gram embedding's norms, which is not the file's:
    /// `HY_V4_FLASH_ENGRAM_EPS` in llama.cpp's graph.
    pub const ENGRAM_EPS: f32 = f32::EPSILON;

    /// Whether `layer` attends over a sliding window.
    pub const fn is_sliding(&self, layer: u32) -> bool {
        self.sliding_layers >> layer & 1 == 1
    }

    /// Layers that attend over a sliding window.
    pub const fn sliding_count(&self, layers: u32) -> u32 {
        let mask = if layers >= 64 {
            u64::MAX
        } else {
            (1u64 << layers) - 1
        };
        (self.sliding_layers & mask).count_ones()
    }

    /// Query heads of `layer`.
    pub const fn heads(&self, config: &ModelConfig, layer: u32) -> u32 {
        if self.is_sliding(layer) {
            self.sliding_heads
        } else {
            config.attention.q_heads
        }
    }

    /// Elements a position leaves in a layer's cache: the latent, then the
    /// rotated key.
    pub const fn cache_row(&self, config: &ModelConfig) -> u32 {
        self.kv_rank + config.attention.rope_dim
    }

    /// Rows of a sliding layer's ring: the window and the widest pass, so
    /// that a pass never overwrites what its first row reads.
    pub const fn ring_rows(&self) -> u32 {
        self.sliding_window + self.serving_pass_rows
    }

    /// Pools an indexer picks besides the query's own.
    pub const fn picked_pools(&self) -> u32 {
        self.sparse_budget / self.pool - 1
    }

    /// Bytes a position takes in one sparse layer: its row in `format`, and
    /// its share of its pool's key in binary16.
    pub fn sparse_bytes_per_token(&self, config: &ModelConfig, format: KvCacheType) -> u64 {
        format.row_bytes(u64::from(self.cache_row(config)))
            + (2 * u64::from(self.indexer_dim)).div_ceil(u64::from(self.pool))
    }

    pub fn rope_base(&self, layer: u32) -> f32 {
        f32::from_bits(if self.is_sliding(layer) {
            self.sliding_rope_base_bits
        } else {
            self.rope_base_bits
        })
    }

    pub fn rms_eps(&self) -> f32 {
        f32::from_bits(self.rms_eps_bits)
    }

    pub fn route_scale(&self) -> f32 {
        f32::from_bits(self.route_scale_bits)
    }

    pub fn expert_clamp(&self) -> f32 {
        f32::from_bits(self.expert_clamp_bits)
    }

    pub fn stream_eps(&self) -> f32 {
        f32::from_bits(self.stream_eps_bits)
    }

    pub fn stream_magnitude(&self) -> f32 {
        f32::from_bits(self.stream_magnitude_bits)
    }
}

impl ModelSettings for Hy4Config {
    fn ffn_for_layer(&self, config: &ModelConfig, layer: u32) -> FfnConfig {
        if layer < self.leading_dense {
            FfnConfig::Dense(DenseFfnConfig {
                intermediate: self.dense_intermediate,
            })
        } else {
            config.ffn
        }
    }

    /// The sparse layers, the ones with a cache that grows.
    fn attention_layers(&self, config: &ModelConfig) -> u32 {
        config.num_layers - self.sliding_count(config.num_layers)
    }

    fn recurrent_layers(&self, _config: &ModelConfig) -> u32 {
        0
    }

    fn cache_bytes_per_token(&self, config: &ModelConfig) -> Option<u64> {
        let layer = self.sparse_bytes_per_token(config, config.kv_cache.k);
        Some(layer * u64::from(self.attention_layers(config)))
    }

    /// The sliding layers' rings, in binary16 whatever `kv_cache` says.
    fn fixed_bytes(&self, config: &ModelConfig) -> u64 {
        KvCacheType::F16.row_bytes(u64::from(self.cache_row(config)))
            * u64::from(self.ring_rows())
            * u64::from(self.sliding_count(config.num_layers))
    }

    fn attention_params(&self, config: &ModelConfig, layer: u32) -> u64 {
        let h = u64::from(config.hidden_size);
        let heads = u64::from(self.heads(config, layer));
        let (key, rope) = (
            u64::from(config.attention.head_dim),
            u64::from(config.attention.rope_dim),
        );
        let (q_rank, kv_rank) = (u64::from(self.q_rank), u64::from(self.kv_rank));
        let value = heads * u64::from(self.value_dim);
        h * q_rank
            + q_rank * heads * key
            + h * (kv_rank + rope)
            + heads * (key - rope) * kv_rank
            + value * kv_rank
            // The output projection and its gate.
            + 2 * h * value
    }
}

/// What it can be served with, on CUDA alone. The model is larger than one
/// card of 48 GiB, so it is served split.
pub(crate) fn features(backend: DeviceBackend) -> Option<Features> {
    (backend == DeviceBackend::Cuda).then_some(Features {
        cache: CacheFormats::Alike,
        ngram_table: true,
        drafters: Drafters {
            ngram: false,
            mtp: false,
            trained: true,
        },
        needs_template: true,
        reuse: PrefixReuse::Checkpoints,
        vram_checkpoints: true,
        split: SplitModes::BOTH,
        decode_share: 50,
        ..Features::QWEN35
    })
}

pub(crate) fn load(file: &GgufFile) -> Result<ModelConfig, ConfigLoadError> {
    let keys = Keys::new(file, ARCHITECTURE);
    let layers = keys.required("block_count")?;
    if keys.optional("nextn_predict_layers")?.unwrap_or(0) != 0 {
        return Err(invalid(
            &keys.key("nextn_predict_layers"),
            "an MTP block is not supported for this architecture",
        ));
    }
    if layers > MAX_LAYERS {
        return Err(invalid(&keys.key("block_count"), "more than 64 layers"));
    }
    let attention = attention(&keys, layers)?;
    let vocab_size = vocabulary(&keys)?;
    let native_context = keys.required("context_length")?;
    let settings = settings(&keys, layers, vocab_size)?;
    check(ModelConfig {
        name: ARCHITECTURE,
        architecture: ARCHITECTURE,
        advertised_params: 0,
        num_layers: layers,
        hidden_size: keys.required("embedding_length")?,
        vocab_size,
        // The layer kinds are the bit mask; the generic period is unused.
        pattern_period: 1,
        attention_offset: 0,
        // Unused: this architecture has no recurrent layers.
        gdn: GdnConfig {
            value_heads: 1,
            qk_heads: 1,
            head_dim: 128,
            conv_kernel: 4,
            chunk_len: 64,
        },
        attention,
        ffn: FfnConfig::Moe(MoeConfig {
            num_experts: keys.required("expert_count")?,
            experts_per_token: keys.required("expert_used_count")?,
            shared_experts: keys.required("expert_shared_count")?,
            expert_intermediate: keys.required("expert_feed_forward_length")?,
        }),
        native_context,
        yarn_context: native_context,
        has_mtp: false,
        settings: Settings::new(settings),
        kv_cache: KvCacheTypes::F16,
    })
}

/// An array of one entry a layer.
fn per_layer<T: Clone>(
    keys: &Keys<'_>,
    suffix: &str,
    layers: u32,
    read: Option<Vec<T>>,
) -> Result<Vec<T>, ConfigLoadError> {
    match read {
        Some(v) if v.len() == layers as usize => Ok(v),
        Some(_) => Err(invalid(&keys.key(suffix), "must hold one entry a layer")),
        None => Err(invalid(&keys.key(suffix), "required array is missing")),
    }
}

/// Which layers slide, as a mask.
fn sliding_mask(keys: &Keys<'_>, layers: u32) -> Result<u64, ConfigLoadError> {
    let suffix = "attention.sliding_window_pattern";
    let read = keys.file.get_bool_array(&keys.key(suffix));
    let pattern = per_layer(keys, suffix, layers, read.map(<[bool]>::to_vec))?;
    let bit = |(i, &s): (usize, &bool)| u64::from(s) << i;
    Ok(pattern.iter().enumerate().map(bit).sum())
}

/// Query heads of the sparse and of the sliding layers.
fn head_counts(keys: &Keys<'_>, layers: u32) -> Result<(u32, u32), ConfigLoadError> {
    let suffix = "attention.head_count";
    let mask = sliding_mask(keys, layers)?;
    let counts = per_layer(
        keys,
        suffix,
        layers,
        keys.file.get_uint_array(&keys.key(suffix)),
    )?;
    let of = |sliding: bool| -> Result<u32, ConfigLoadError> {
        let mut kind = counts
            .iter()
            .enumerate()
            .filter(|&(i, _)| (mask >> i & 1 == 1) == sliding)
            .map(|(_, &n)| n);
        let first = kind
            .next()
            .ok_or_else(|| invalid(&keys.key(suffix), "both kinds of layer must be present"))?;
        if first == 0 || kind.any(|n| n != first) {
            return Err(invalid(
                &keys.key(suffix),
                "must be one count for the sliding layers and one for the others",
            ));
        }
        u32::try_from(first).map_err(|_| invalid(&keys.key(suffix), "exceeds u32"))
    };
    Ok((of(false)?, of(true)?))
}

fn attention(keys: &Keys<'_>, layers: u32) -> Result<AttentionConfig, ConfigLoadError> {
    let (q_heads, _) = head_counts(keys, layers)?;
    let kv_heads = keys.required("attention.head_count_kv")?;
    if kv_heads != 1 {
        return Err(invalid(
            &keys.key("attention.head_count_kv"),
            "every head reads one latent row: must be 1",
        ));
    }
    let head_dim = keys.required("attention.key_length_mla")?;
    let rope_dim = keys.required("rope.dimension_count")?;
    if rope_dim >= head_dim || !rope_dim.is_multiple_of(2) {
        return Err(invalid(
            &keys.key("rope.dimension_count"),
            "must be even and below attention.key_length_mla",
        ));
    }
    Ok(AttentionConfig {
        q_heads,
        kv_heads,
        head_dim,
        rope_dim,
    })
}

fn vocabulary(keys: &Keys<'_>) -> Result<u32, ConfigLoadError> {
    let name = "tokenizer.ggml.tokens";
    let tokens = keys
        .file
        .get_string_array(name)
        .ok_or_else(|| invalid(name, "required string array is missing"))?;
    u32::try_from(tokens.len()).map_err(|_| invalid(name, "vocabulary exceeds u32"))
}

/// A finite float under the prefix: `None` when it is absent.
fn float(keys: &Keys<'_>, suffix: &str) -> Result<Option<f32>, ConfigLoadError> {
    let key = keys.key(suffix);
    match (keys.file.get(&key), keys.file.get_f32(&key)) {
        (None, _) => Ok(None),
        (_, Some(v)) if v.is_finite() && v >= 0.0 => Ok(Some(v)),
        _ => Err(invalid(&key, "must be a finite, non-negative float")),
    }
}

/// A float that must be there and above zero.
fn positive(keys: &Keys<'_>, suffix: &str) -> Result<f32, ConfigLoadError> {
    match float(keys, suffix)? {
        Some(v) if v > 0.0 => Ok(v),
        Some(_) => Err(invalid(&keys.key(suffix), "must be positive")),
        None => Err(invalid(&keys.key(suffix), "required float is missing")),
    }
}

fn settings(keys: &Keys<'_>, layers: u32, vocab: u32) -> Result<Hy4Config, ConfigLoadError> {
    let sliding_layers = sliding_mask(keys, layers)?;
    let (_, sliding_heads) = head_counts(keys, layers)?;
    let kv_rank = keys.required("attention.kv_lora_rank")?;
    let rope = keys.required("rope.dimension_count")?;
    // What the file calls a key and a value are the cache row's halves.
    if keys.required("attention.key_length")? != kv_rank + rope
        || keys.required("attention.value_length")? != kv_rank
    {
        return Err(invalid(
            &keys.key("attention.key_length"),
            "a cache row must be the latent and the rotated key",
        ));
    }
    let sparse_budget = keys.required("attention.indexer.top_k")?;
    let pool = keys.required("attention.indexer.kpool")?;
    if pool < 2 || !sparse_budget.is_multiple_of(pool) || sparse_budget / pool < 2 {
        return Err(invalid(
            &keys.key("attention.indexer.top_k"),
            "must be at least two whole pools",
        ));
    }
    indexed_layers(keys, layers, sliding_layers)?;
    if !matches!(
        keys.file
            .get(&keys.key("attention.indexer.kpool_select_tail")),
        Some(llmcuda_gguf::GgufValue::Bool(true))
    ) {
        return Err(invalid(
            &keys.key("attention.indexer.kpool_select_tail"),
            "only an indexer that always keeps the query's own pool is supported",
        ));
    }
    let indexer_dim = keys.required("attention.indexer.key_length")?;
    if indexer_dim <= rope {
        return Err(invalid(
            &keys.key("attention.indexer.key_length"),
            "must exceed rope.dimension_count",
        ));
    }
    if keys.required("expert_gating_func")? != 2
        || !matches!(
            keys.file.get(&keys.key("expert_weights_norm")),
            Some(llmcuda_gguf::GgufValue::Bool(true))
        )
    {
        return Err(invalid(
            &keys.key("expert_gating_func"),
            "only normalized sigmoid routing is supported",
        ));
    }
    if keys.required("expert_shared_count")? != 1 {
        return Err(invalid(
            &keys.key("expert_shared_count"),
            "only one shared expert is supported",
        ));
    }
    Ok(Hy4Config {
        sliding_layers,
        sliding_window: keys.required("attention.sliding_window")?,
        sliding_heads,
        q_rank: keys.required("attention.q_lora_rank")?,
        kv_rank,
        value_dim: keys.required("attention.value_length_mla")?,
        rope_base_bits: positive(keys, "rope.freq_base")?.to_bits(),
        sliding_rope_base_bits: positive(keys, "rope.freq_base_swa")?.to_bits(),
        rope_sections: rope_sections(keys, rope)?,
        rms_eps_bits: positive(keys, "attention.layer_norm_rms_epsilon")?.to_bits(),
        leading_dense: keys.optional("leading_dense_block_count")?.unwrap_or(0),
        dense_intermediate: keys.required("feed_forward_length")?,
        latent: keys.required("expert_latent_length")?,
        route_scale_bits: positive(keys, "expert_weights_scale")?.to_bits(),
        expert_clamp_bits: expert_clamp(keys, layers)?.to_bits(),
        streams: keys.required("hyper_connection.count")?,
        stream_eps_bits: positive(keys, "hyper_connection.epsilon")?.to_bits(),
        stream_magnitude_bits: positive(keys, "hyper_connection.magnitude")?.to_bits(),
        indexer_heads: keys.required("attention.indexer.head_count")?,
        indexer_dim,
        pool,
        sparse_budget,
        engram: engram(keys, layers, vocab)?,
        engram_store: EngramStore::Host,
        serving_pass_rows: Hy4Config::SERVING_PASS_ROWS,
    })
}

/// Every layer that does not slide has an indexer, and no other has.
fn indexed_layers(keys: &Keys<'_>, layers: u32, sliding: u64) -> Result<(), ConfigLoadError> {
    let suffix = "attention.indexer.types";
    let read = keys.file.get_bool_array(&keys.key(suffix));
    let indexed = per_layer(keys, suffix, layers, read.map(<[bool]>::to_vec))?;
    let matches = |(i, &has): (usize, &bool)| has != (sliding >> i & 1 == 1);
    if indexed.iter().enumerate().all(matches) {
        Ok(())
    } else {
        Err(invalid(
            &keys.key(suffix),
            "must name exactly the layers that do not slide",
        ))
    }
}

/// Rotary pairs by a position's time, row and column. The file's fourth
/// section is unused.
fn rope_sections(keys: &Keys<'_>, rope: u32) -> Result<[u32; 3], ConfigLoadError> {
    let key = keys.key("rope.dimension_sections");
    let read = keys
        .file
        .get_uint_array(&key)
        .ok_or_else(|| invalid(&key, "required array is missing"))?;
    match read.as_slice() {
        &[t, y, x, 0] if 2 * (t + y + x) == u64::from(rope) => Ok([t as u32, y as u32, x as u32]),
        _ => Err(invalid(
            &key,
            "three sections of half of rope.dimension_count, and a zero, are supported",
        )),
    }
}

/// The bound on the routed experts' values, one for every routed layer.
fn expert_clamp(keys: &Keys<'_>, layers: u32) -> Result<f32, ConfigLoadError> {
    let key = keys.key("swiglu_clamp_exp");
    let bounds = match keys.file.get(&key) {
        None => return Ok(0.0),
        Some(llmcuda_gguf::GgufValue::F32(v)) => vec![*v],
        Some(_) => keys
            .file
            .get_f32_array(&key)
            .filter(|v| v.len() == layers as usize)
            .ok_or_else(|| invalid(&key, "expected one float a layer"))?
            .to_vec(),
    };
    let first = bounds[0];
    if !first.is_finite() || first < 0.0 || bounds.iter().any(|b| b.to_bits() != first.to_bits()) {
        return Err(invalid(&key, "one bound for every layer is supported"));
    }
    Ok(first)
}

fn engram(keys: &Keys<'_>, layers: u32, vocab: u32) -> Result<Option<Hy4Engram>, ConfigLoadError> {
    let array = |suffix: &str| -> Result<Vec<u64>, ConfigLoadError> {
        let key = keys.key(suffix);
        let read = keys.file.get_uint_array(&key);
        read.ok_or_else(|| invalid(&key, "required integer array is missing or malformed"))
    };
    let at = match keys.file.get_uint_array(&keys.key("ple.layers")) {
        Some(at) if !at.is_empty() => at,
        _ => return Ok(None),
    };
    if at.windows(2).any(|w| w[0] >= w[1]) || at.iter().any(|&l| l >= u64::from(layers)) {
        return Err(invalid(
            &keys.key("ple.layers"),
            "must be layers of the model, ascending",
        ));
    }
    let ngram = keys.required("ple.ngram_size")?;
    let heads_per_ngram = keys.required("ple.heads_per_ngram")?;
    if !(2..=8).contains(&ngram) {
        return Err(invalid(&keys.key("ple.ngram_size"), "out of range"));
    }
    let heads = ((ngram - 1) * heads_per_ngram) as usize;
    let multipliers = array("ple.layer_multipliers")?;
    let offsets = array("ple.head_offsets")?;
    let rows = array("ple.head_vocab_sizes")?;
    if multipliers.len() != at.len() * ngram as usize
        || offsets.len() != at.len() * heads
        || rows.len() != at.len() * heads
    {
        return Err(invalid(
            &keys.key("ple.head_offsets"),
            "multipliers and head ranges must cover every layer and head",
        ));
    }
    let table = keys
        .file
        .tensor(ENGRAM_TABLE)
        .ok_or_else(|| invalid(ENGRAM_TABLE, "the n-gram table tensor is missing"))?;
    let row_dim = keys.required("embedding_length_per_layer_input")?;
    let table_rows = table.dims.get(1).copied().unwrap_or(0);
    let past_end = |(&o, &r): (&u64, &u64)| r < 2 || o.saturating_add(r) > table_rows;
    if table.dims.first() != Some(&u64::from(row_dim))
        || table_rows > i32::MAX as u64
        || offsets.iter().zip(&rows).any(past_end)
    {
        return Err(invalid(
            ENGRAM_TABLE,
            "does not have the rows its hash heads reach",
        ));
    }
    let token_map = array("engram.token_map")?;
    let pad_token = keys.required("engram.pad_token_id")?;
    if token_map.len() != vocab as usize || pad_token >= vocab {
        return Err(invalid(
            &keys.key("engram.token_map"),
            "must hold an id for every token, the padding token's among them",
        ));
    }
    // A vocabulary without them is one that no image can be put in.
    let vocabulary = keys.file.get_string_array("tokenizer.ggml.tokens");
    let visual_tokens = [IMAGE_TOKEN, VIDEO_TOKEN].iter().filter_map(|name| {
        let at = vocabulary?.iter().position(|token| token == name)?;
        u32::try_from(at).ok()
    });
    let narrow = |v: Vec<u64>, suffix: &str| -> Result<Arc<[u32]>, ConfigLoadError> {
        v.into_iter()
            .map(|x| u32::try_from(x).map_err(|_| invalid(&keys.key(suffix), "exceeds u32")))
            .collect()
    };
    Ok(Some(Hy4Engram {
        layers: at.into_iter().map(|l| l as u32).collect(),
        ngram,
        heads_per_ngram,
        row_dim,
        table_rows,
        pad_token,
        visual_tokens: visual_tokens.collect(),
        token_map: narrow(token_map, "engram.token_map")?,
        multipliers: multipliers.into(),
        head_offsets: narrow(offsets, "ple.head_offsets")?,
        head_rows: narrow(rows, "ple.head_vocab_sizes")?,
    }))
}

#[cfg(test)]
pub(crate) mod tests;
