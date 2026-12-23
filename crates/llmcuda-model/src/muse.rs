//! `muse-glimmer` (Muse Glimmer 1.5 30B): a dense transformer whose layers
//! alternate a sliding window with full attention.
//!
//! Every layer is the same block: sandwich RMS norms around a gated
//! attention and around a SwiGLU MLP. Three layers in four attend over the
//! most recent [`MuseConfig::sliding_window`] positions and carry rotary
//! embeddings; the fourth attends over everything and carries no position
//! at all. Only that fourth layer's cache grows with the sequence, which is
//! what lets one card hold three sequences of half a million positions.
//!
//! Keys and their meaning follow llama.cpp's
//! `llama_model_muse_glimmer::load_arch_hparams` and its graph
//! (`src/models/muse-glimmer.cpp`) at 79513e8:
//!
//! - `attention.sliding_window_pattern` is one bool a layer, true where the
//!   layer slides (`load_swa_pattern`, `hparams.is_swa_impl`); RoPE runs on
//!   exactly those layers (`hparams.rope_pattern = hparams.is_swa_impl`).
//! - A position `p1` reads `p0` on a sliding layer unless
//!   `p1 - p0 >= sliding_window` (`LLAMA_SWA_TYPE_STANDARD`).
//! - RoPE is `LLAMA_ROPE_TYPE_NORM`: adjacent dimensions are rotated as a
//!   pair, over the whole head.
//! - The post-attention and post-FFN norms use an epsilon of 1e-8, not the
//!   file's ([`MuseConfig::POST_NORM_EPS`]).
//! - The logits are multiplied by `logit_scale` and then soft-capped.

use llmcuda_gguf::{GgufFile, GgufValue};

use crate::config::{AttentionConfig, DenseFfnConfig, FfnConfig, GdnConfig, KvCacheTypes};
use crate::features::{CacheFormats, DeviceBackend, Drafters, Features, PrefixReuse};
use crate::gguf::ConfigLoadError;
use crate::settings::{ModelSettings, Settings};
use crate::{KvCacheType, ModelConfig};

/// The architecture string.
pub const ARCHITECTURE: &str = "muse-glimmer";

/// The most layers a file may hold: the sliding pattern is a bit mask.
pub const MAX_LAYERS: u32 = 64;

/// What `muse-glimmer` adds to [`ModelConfig`].
///
/// Floats are stored as their bits so the configuration stays `Eq`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseConfig {
    /// Bit `i`: layer `i` attends over a sliding window and rotates its
    /// queries and keys. The other layers attend over every position and
    /// carry no position embedding.
    pub sliding_layers: u64,
    /// Positions a sliding layer reads, its own included.
    pub sliding_window: u32,
    /// Bits of the rotary frequency base of the sliding layers.
    pub rope_base_bits: u32,
    /// Bits of the RMS norm epsilon of the pre-norms, the QK norms, the
    /// embedding norm and the output norm.
    pub rms_eps_bits: u32,
    /// Bits of the factor the logits are multiplied by before the cap.
    pub logit_scale_bits: u32,
    /// Bits of the final logit soft cap; zero disables it.
    pub softcap_bits: u32,
    /// The widest prefill pass a served sequence's ring caches leave room
    /// for, in rows: at most [`Self::SERVING_PASS_ROWS`], which a file's
    /// configuration starts at, and less when the server is asked for a
    /// narrower prefill chunk. See [`Self::ring_rows`].
    pub serving_pass_rows: u32,
    /// Whether the perception encoder, with `--mmproj`, holds its weights on
    /// the device only while it encodes (`--mmproj-on-demand`), rather than
    /// for the server's life. The file says nothing of it; false there.
    pub vision_on_demand: bool,
}

impl MuseConfig {
    /// The widest pass any server builds, in rows.
    pub const SERVING_PASS_ROWS: u32 = 2048;

    /// The epsilon of the norms after the attention and the MLP, which is
    /// not the file's: `post_norm_eps` in llama.cpp's graph.
    pub const POST_NORM_EPS: f32 = 1e-8;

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

    /// Layers that attend over every position: the caches that grow.
    pub const fn full_count(&self, layers: u32) -> u32 {
        layers - self.sliding_count(layers)
    }

    /// Rows of a sliding layer's ring cache when served. A pass appends its
    /// rows before it attends and its first row reads back a window, so a
    /// ring holds the window and the widest pass, rounded up to a power of
    /// two: 4,096 rows at passes of 2,048.
    pub const fn ring_rows(&self) -> u32 {
        (self.sliding_window + self.serving_pass_rows).next_power_of_two()
    }

    /// The rotary frequency base of the sliding layers.
    pub fn rope_base(&self) -> f32 {
        f32::from_bits(self.rope_base_bits)
    }

    /// The epsilon of the pre-norms and the QK norms.
    pub fn rms_eps(&self) -> f32 {
        f32::from_bits(self.rms_eps_bits)
    }

    /// The factor the logits are multiplied by.
    pub fn logit_scale(&self) -> f32 {
        f32::from_bits(self.logit_scale_bits)
    }

    /// The final soft cap, or zero for none.
    pub fn softcap(&self) -> f32 {
        f32::from_bits(self.softcap_bits)
    }

    /// Bytes of one sequence's ring caches: keys and values of every
    /// sliding layer, binary16.
    pub const fn ring_bytes(&self, layers: u32, kv_row: u64) -> u64 {
        2 * KvCacheType::F16.row_bytes(kv_row)
            * self.ring_rows() as u64
            * self.sliding_count(layers) as u64
    }
}

impl ModelSettings for MuseConfig {
    /// The full layers, the ones with a cache that grows.
    fn attention_layers(&self, config: &ModelConfig) -> u32 {
        self.full_count(config.num_layers)
    }

    fn recurrent_layers(&self, _config: &ModelConfig) -> u32 {
        0
    }

    /// The sliding layers' rings, in binary16 whatever `kv_cache` says.
    fn fixed_bytes(&self, config: &ModelConfig) -> u64 {
        self.ring_bytes(config.num_layers, config.attention.kv_row())
    }
}

fn invalid(key: &str, reason: &str) -> ConfigLoadError {
    ConfigLoadError(format!("GGUF `{key}`: {reason}"))
}

/// What it can be served with. The CUDA forward reads video and can put
/// its vision tower away; the HIP one keeps q8_0 caches.
pub fn features(backend: DeviceBackend) -> Option<Features> {
    let cuda = backend == DeviceBackend::Cuda;
    Some(Features {
        video: cuda,
        vision_on_demand: cuda,
        cache: if cuda {
            CacheFormats::F16
        } else {
            CacheFormats::Alike
        },
        drafters: Drafters {
            ngram: false,
            mtp: false,
            trained: true,
        },
        batched_drafts: true,
        needs_template: true,
        reuse: PrefixReuse::Checkpoints,
        vram_checkpoints: true,
        ..Features::QWEN35
    })
}

pub(crate) fn load(file: &GgufFile) -> Result<ModelConfig, ConfigLoadError> {
    let key = |suffix: &str| format!("{ARCHITECTURE}.{suffix}");
    let int = |suffix: &str| -> Result<u32, ConfigLoadError> {
        let k = key(suffix);
        let v = match file.get(&k) {
            Some(GgufValue::U32(v)) => *v,
            Some(GgufValue::U64(v)) => {
                u32::try_from(*v).map_err(|_| invalid(&k, "integer exceeds u32"))?
            }
            Some(GgufValue::I32(v)) if *v >= 0 => *v as u32,
            None => return Err(invalid(&k, "required metadata is missing")),
            _ => return Err(invalid(&k, "expected an unsigned integer")),
        };
        if v == 0 {
            return Err(invalid(&k, "must be non-zero"));
        }
        Ok(v)
    };
    let float = |suffix: &str| -> Result<Option<f32>, ConfigLoadError> {
        let k = key(suffix);
        match file.get(&k) {
            None => Ok(None),
            Some(_) => match file.get_f32(&k) {
                Some(v) if v.is_finite() && v >= 0.0 => Ok(Some(v)),
                _ => Err(invalid(&k, "must be a finite, non-negative float")),
            },
        }
    };
    let positive = |suffix: &str| -> Result<f32, ConfigLoadError> {
        match float(suffix)? {
            Some(v) if v > 0.0 => Ok(v),
            Some(_) => Err(invalid(&key(suffix), "must be positive")),
            None => Err(invalid(&key(suffix), "required float is missing")),
        }
    };

    let layers = int("block_count")?;
    if layers > MAX_LAYERS {
        return Err(invalid(&key("block_count"), "more than 64 layers"));
    }
    let head_dim = int("attention.key_length")?;
    if int("attention.value_length")? != head_dim {
        return Err(invalid(
            &key("attention.value_length"),
            "unequal key/value head dimensions are unsupported",
        ));
    }
    let q_heads = int("attention.head_count")?;
    let kv_heads = int("attention.head_count_kv")?;
    if !q_heads.is_multiple_of(kv_heads) {
        return Err(invalid(
            &key("attention.head_count"),
            "must be a multiple of head_count_kv",
        ));
    }
    // RoPE covers the whole head unless the file says otherwise; a partial
    // rotation is not this architecture and is refused rather than guessed.
    if let Some(GgufValue::U32(dims)) = file.get(&key("rope.dimension_count"))
        && *dims != head_dim
    {
        return Err(invalid(
            &key("rope.dimension_count"),
            "only rotation over the whole head is supported",
        ));
    }
    if file.get(&key("rope.scaling.type")).is_some()
        || file.get(&key("rope.scaling.factor")).is_some()
    {
        return Err(invalid(
            &key("rope.scaling.type"),
            "rotary scaling is not part of this architecture",
        ));
    }

    let pattern_key = key("attention.sliding_window_pattern");
    let sliding_layers = match file.get(&pattern_key) {
        Some(GgufValue::Array(_)) => {
            let pattern = file
                .get_bool_array(&pattern_key)
                .ok_or_else(|| invalid(&pattern_key, "expected a bool array"))?;
            if pattern.len() != layers as usize {
                return Err(invalid(&pattern_key, "must hold one entry per layer"));
            }
            pattern
                .iter()
                .enumerate()
                .fold(0u64, |m, (i, s)| m | u64::from(*s) << i)
        }
        // A period: every layer but the last of each period slides, as
        // `llama_hparams::set_swa_pattern` with `dense_first` false.
        Some(_) => {
            let period = int("attention.sliding_window_pattern")?;
            (0..layers)
                .filter(|l| l % period < period - 1)
                .fold(0u64, |m, l| m | 1 << l)
        }
        None => (0..layers)
            .filter(|l| l % 4 < 3)
            .fold(0u64, |m, l| m | 1 << l),
    };

    let tokens = file
        .get_string_array("tokenizer.ggml.tokens")
        .ok_or_else(|| invalid("tokenizer.ggml.tokens", "required string array is missing"))?;
    let vocab_size = u32::try_from(tokens.len())
        .map_err(|_| invalid("tokenizer.ggml.tokens", "vocabulary exceeds u32"))?;

    let rope_base = positive("rope.freq_base")?;
    // llama.cpp: the sliding layers' base defaults to the file's base.
    let rope_base_swa = float("rope.freq_base_swa")?.unwrap_or(rope_base);
    if rope_base_swa <= 0.0 {
        return Err(invalid(&key("rope.freq_base_swa"), "must be positive"));
    }
    let muse = MuseConfig {
        sliding_layers,
        sliding_window: int("attention.sliding_window")?,
        rope_base_bits: rope_base_swa.to_bits(),
        rms_eps_bits: positive("attention.layer_norm_rms_epsilon")?.to_bits(),
        logit_scale_bits: positive("logit_scale")?.to_bits(),
        softcap_bits: float("final_logit_softcapping")?.unwrap_or(0.0).to_bits(),
        serving_pass_rows: MuseConfig::SERVING_PASS_ROWS,
        vision_on_demand: false,
    };
    if muse.full_count(layers) == 0 {
        return Err(invalid(
            &pattern_key,
            "at least one layer must attend over every position",
        ));
    }
    let native_context = int("context_length")?;
    let config = ModelConfig {
        name: ARCHITECTURE,
        architecture: ARCHITECTURE,
        advertised_params: 0,
        num_layers: layers,
        hidden_size: int("embedding_length")?,
        vocab_size,
        // The pattern is the bit mask; the generic period is unused.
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
        attention: AttentionConfig {
            q_heads,
            kv_heads,
            head_dim,
            rope_dim: head_dim,
        },
        ffn: FfnConfig::Dense(DenseFfnConfig {
            intermediate: int("feed_forward_length")?,
        }),
        native_context,
        yarn_context: native_context,
        has_mtp: false,
        settings: Settings::new(muse),
        kv_cache: KvCacheTypes::F16,
    };
    crate::verify::check_config(&config).map_err(|e| ConfigLoadError(e.to_string()))?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Muse Glimmer 1.5's geometry: 52 layers, every fourth one full.
    fn glimmer() -> MuseConfig {
        MuseConfig {
            sliding_layers: (0..52u32)
                .filter(|l| l % 4 < 3)
                .fold(0u64, |m, l| m | 1 << l),
            sliding_window: 2048,
            rope_base_bits: 500_000f32.to_bits(),
            rms_eps_bits: 1e-5f32.to_bits(),
            logit_scale_bits: 0.196_116_13f32.to_bits(),
            softcap_bits: 20f32.to_bits(),
            serving_pass_rows: MuseConfig::SERVING_PASS_ROWS,
            vision_on_demand: false,
        }
    }

    fn model() -> ModelConfig {
        let mut c = ModelConfig::qwen3_6_35b_a3b();
        c.num_layers = 52;
        c.hidden_size = 6656;
        c.pattern_period = 1;
        c.attention_offset = 0;
        c.attention = AttentionConfig {
            q_heads: 32,
            kv_heads: 2,
            head_dim: 128,
            rope_dim: 128,
        };
        c.ffn = FfnConfig::Dense(DenseFfnConfig {
            intermediate: 19_968,
        });
        c.kv_cache = KvCacheTypes::F16;
        c.settings = Settings::new(glimmer());
        c
    }

    #[test]
    fn three_layers_in_four_slide() {
        let m = glimmer();
        assert!(m.is_sliding(0) && m.is_sliding(1) && m.is_sliding(2));
        assert!(!m.is_sliding(3) && !m.is_sliding(51));
        assert_eq!(m.sliding_count(52), 39);
        assert_eq!(m.full_count(52), 13);
    }

    #[test]
    fn a_ring_covers_the_window_and_the_widest_served_pass() {
        let m = glimmer();
        assert_eq!(m.ring_rows(), 4096);
        for (pass, ring) in [(1024, 4096), (512, 4096), (1, 4096)] {
            let narrow = MuseConfig {
                serving_pass_rows: pass,
                ..m
            };
            assert_eq!(narrow.ring_rows(), ring);
        }
    }

    /// The cache's two groups: 13 KiB a token for the thirteen full layers,
    /// 156 MiB a sequence of rings for the 39 sliding ones.
    #[test]
    fn cache_geometry_counts_full_layers_per_token_and_rings_per_sequence() {
        let c = model();
        assert_eq!(c.num_attention_layers(), 13);
        assert_eq!(c.num_gdn_layers(), 0);
        // 2 KV heads x 128 x 2 bytes, keys and values, thirteen layers.
        assert_eq!(c.kv_cache_bytes_per_token(), 13 * 1024);
        assert_eq!(c.gdn_state_bytes_per_sequence(), 39 * 4096 * 1024);
        assert_eq!(c.gdn_state_bytes_per_sequence(), 156 << 20);
        // Three sequences of 512Ki positions: 19.5 GiB of full caches.
        assert_eq!(3 * 524_288 * c.kv_cache_bytes_per_token(), 39 << 29);
    }
}
