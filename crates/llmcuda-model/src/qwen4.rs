//! `qwen4exp` (Qwen4-35B-A3B): the Qwen3.5 hybrid layout with parallel
//! residual streams, sparse attention and an n-gram hash embedding.

use llmcuda_gguf::{GgufFile, GgufValue};

use crate::ModelConfig;
use crate::features::{CacheFormats, DeviceBackend, Drafters, Features, PrefixReuse};
use crate::gguf::{ConfigLoadError, Keys, Trunk, check, invalid, trunk};
use crate::settings::{ModelSettings, Settings};

/// The architecture string.
pub const ARCHITECTURE: &str = "qwen4exp";

/// Most n-gram orders a file may declare (llama.cpp's `LLAMA_MAX_PLE_NGRAM`).
pub const ENGRAM_MAX_NGRAM: usize = 8;
/// Most hash heads a file may declare (llama.cpp's `LLAMA_MAX_PLE_HEADS`).
pub const ENGRAM_MAX_HEADS: usize = 64;

/// The n-gram hash embedding Qwen4 adds to the residual at one layer, the
/// table Qwen calls Engram and llama.cpp calls PLE (`per_layer_token_embd`).
///
/// Every position hashes its last `2..=ngram` tokens, `heads_per_ngram`
/// times each, and gathers one `row_dim`-wide row of the table per hash:
///
/// ```text
/// mixed_n = (t[p] * m[0]) ^ ... ^ (t[p - n + 1] * m[n - 1])     (u64, wrapping)
/// row     = mixed_n % head_rows[h] + head_offsets[h]
/// ```
///
/// Read from `qwen4exp.ple.*`, following
/// `llama_model_qwen4exp::load_arch_hparams` and
/// `llm_graph_input_qwen4exp_ple::set_input` in llama.cpp's
/// `src/models/qwen4exp.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramConfig {
    /// The one layer whose input the embedding is added to.
    pub layer: u32,
    /// Longest n-gram hashed; orders `2..=ngram` each get their own heads.
    pub ngram: u32,
    /// Hash heads per n-gram order.
    pub heads_per_ngram: u32,
    /// Taps of the causal depthwise convolution over the gated value, which
    /// is dilated by `ngram`.
    pub conv_kernel: u32,
    /// The token that resets the n-gram window and stands in for positions
    /// before the sequence start.
    pub eos_token: u32,
    /// The token an image position hashes as.
    pub image_token: u32,
    /// The token a position of a video's frames hashes as. The files do not
    /// say; it is the vocabulary's `<|video_pad|>`, which is what the
    /// publisher's model has in the prompt there.
    pub video_token: u32,
    /// Width of one table row.
    pub row_dim: u32,
    /// Rows the file's table holds; converters pad it past [`Self::min_rows`].
    pub table_rows: u64,
    /// One multiplier per position of the window, newest token first.
    pub multipliers: [u64; ENGRAM_MAX_NGRAM],
    /// First table row of each head's range.
    pub head_offsets: [u32; ENGRAM_MAX_HEADS],
    /// Rows in each head's range, the modulus of its hash.
    pub head_rows: [u32; ENGRAM_MAX_HEADS],
}

impl EngramConfig {
    /// Hash heads in all: `(ngram - 1) * heads_per_ngram`.
    pub const fn heads(&self) -> u32 {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Width of one position's gathered embedding, every head concatenated.
    pub const fn embedding_dim(&self) -> u32 {
        self.heads() * self.row_dim
    }

    /// Table rows the head ranges reach; the file's table may be padded past it.
    pub fn min_rows(&self) -> u64 {
        (0..self.heads() as usize)
            .map(|h| u64::from(self.head_offsets[h]) + u64::from(self.head_rows[h]))
            .max()
            .unwrap_or(0)
    }

    /// Positions of convolution history a sequence carries:
    /// `(conv_kernel - 1) * ngram`.
    pub const fn conv_history(&self) -> u32 {
        (self.conv_kernel - 1) * self.ngram
    }

    /// The table rows one position gathers, in head order.
    ///
    /// `window` is the position's own token followed by its predecessors,
    /// newest first, `ngram` entries long; `None` is a position before the
    /// sequence start. An end-of-sequence token among the predecessors hides
    /// itself and everything older, which all read as that token; the
    /// position's own token never cuts its window.
    pub fn rows(&self, window: &[Option<u32>], out: &mut [u32]) {
        let n = self.ngram as usize;
        assert_eq!(window.len(), n, "one window entry per n-gram position");
        assert_eq!(out.len(), self.heads() as usize, "one row per head");
        let mut ctx = [0u64; ENGRAM_MAX_NGRAM];
        ctx[0] = u64::from(window[0].expect("a position has its own token"));
        let mut cut = false;
        for s in 1..n {
            cut = cut || window[s].is_none_or(|t| t == self.eos_token);
            ctx[s] = u64::from(if cut {
                self.eos_token
            } else {
                window[s].expect("checked above")
            });
        }
        let per = self.heads_per_ngram as usize;
        let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
        for order in 2..=n {
            mixed ^= ctx[order - 1].wrapping_mul(self.multipliers[order - 1]);
            for g in 0..per {
                let h = (order - 2) * per + g;
                out[h] = (mixed % u64::from(self.head_rows[h])) as u32 + self.head_offsets[h];
            }
        }
    }
}

/// What `qwen4exp` adds to the Qwen3.5 hybrid layout.
///
/// Read from `qwen4exp.hyper_connection.*`, `qwen4exp.attention.indexer.*`
/// and `qwen4exp.attention.compress_ratios`, following
/// `llama_model_qwen4exp::load_arch_hparams`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4Config {
    /// Parallel residual streams. Each block reads a gated mean of them and
    /// writes its output back to every stream with a per-stream weight; there
    /// are no layer norms and no output norm.
    pub streams: u32,
    /// Bottleneck width of the stream mixers.
    pub mixer_rank: u32,
    /// Query heads of the sparse-attention indexer, over one shared key head.
    pub indexer_heads: u32,
    /// Width of an indexer head.
    pub indexer_head_dim: u32,
    /// Most positions an attention layer reads besides its incomplete last
    /// block: the indexer keeps the best `sparse_budget / sparse_block` blocks.
    pub sparse_budget: u32,
    /// Positions per indexer block, in sequence order.
    pub sparse_block: u32,
    /// The n-gram hash embedding, when the file has one.
    pub engram: Option<EngramConfig>,
    /// Where the n-gram table is held. A serving choice, not a property of
    /// the file: the table is a third of the weights and a position reads
    /// sixteen rows of it.
    pub engram_store: EngramStore,
    /// Whether the vision tower is put on the device only while a
    /// request's images are encoded. A serving choice.
    pub vision_on_demand: bool,
    /// Whether the MTP block is loaded to draft with. A serving choice too:
    /// a sequence then has caches for one attention layer more.
    pub mtp_loaded: bool,
    /// Whether the MTP block is loaded, to draft with. A serving choice:
    /// it is weights and a cache the trunk does not need.
    pub mtp_block: bool,
}

/// Where a `qwen4exp` model's n-gram table is held while serving.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngramStore {
    /// In device memory, with the rest of the weights.
    #[default]
    Device,
    /// Copied into host memory at load.
    Host,
    /// Read through the file's memory mapping: from the page cache, or from
    /// the disk on a miss. Costs no memory of its own, so a table larger
    /// than the host's free memory can serve from an SSD.
    Mapped(EngramMapping),
}

/// What is done for a mapped n-gram table to be in memory when it is read:
/// nothing, either of these, or both. The page cache's copy is the only one,
/// shared by every worker and process that maps the same file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EngramMapping {
    /// The whole table is read into the page cache at load, rather than a
    /// page at a time by the first requests.
    pub preload: bool,
    /// What has been read stays: the OS may not drop it under memory
    /// pressure while the model is served.
    pub lock: bool,
}

impl EngramMapping {
    /// For a preflight's or a log's line on the table.
    pub const fn describe(self) -> &'static str {
        match (self.preload, self.lock) {
            (false, false) => "read from the file as asked for",
            (true, false) => "read into the page cache at load",
            (false, true) => "read from the file as asked for, and locked in memory from then on",
            (true, true) => "read into the page cache at load and locked there",
        }
    }
}

impl Qwen4Config {
    /// Width of the residual: every stream side by side.
    pub const fn residual_dim(&self, hidden: u32) -> u32 {
        self.streams * hidden
    }
}

impl ModelSettings for Qwen4Config {}

/// What it can be served with. The DFlash2 drafter, the q8_0 caches and the
/// experts in host memory are the HIP forward's.
pub fn features(backend: DeviceBackend) -> Option<Features> {
    let hip = backend == DeviceBackend::Hip;
    Some(Features {
        // The HIP forward's tower has not been run on a pair of frames.
        video: !hip,
        vision_on_demand: true,
        cache: if hip {
            CacheFormats::Alike
        } else {
            CacheFormats::F16
        },
        ngram_table: true,
        ngram_table_file: hip,
        host_experts: hip,
        drafters: Drafters {
            ngram: false,
            mtp: true,
            trained: hip,
        },
        // Its snapshots are written and read by code both forwards share, and
        // checked on CUDA alone.
        reuse: if hip {
            PrefixReuse::Checkpoints
        } else {
            PrefixReuse::Snapshots
        },
        vram_checkpoints: true,
        ..Features::QWEN35
    })
}

pub(crate) fn load(file: &GgufFile) -> Result<ModelConfig, ConfigLoadError> {
    let mut config = trunk(&Keys::new(file, ARCHITECTURE), Trunk::HybridMoe)?;
    config.settings = Settings::new(additions(file, config.num_blocks(), config.pattern_period)?);
    check(config)
}

/// `qwen4exp`'s additions, read as llama.cpp's
/// `llama_model_qwen4exp::load_arch_hparams` reads them.
fn additions(file: &GgufFile, blocks: u32, period: u32) -> Result<Qwen4Config, ConfigLoadError> {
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
            let vocabulary = file.get_string_array("tokenizer.ggml.tokens");
            let video_token = vocabulary
                .and_then(|tokens| tokens.iter().position(|token| token == "<|video_pad|>"))
                .map_or(eos_token, |at| at as u32);
            let table_rows = file
                .tensor(crate::weights::Role::EngramTable.suffix())
                .and_then(|t| t.dims.get(1).copied())
                .ok_or_else(|| {
                    invalid(
                        crate::weights::Role::EngramTable.suffix(),
                        "the n-gram table tensor is missing",
                    )
                })?;
            Some(EngramConfig {
                layer,
                ngram,
                heads_per_ngram,
                conv_kernel: required("ple.conv_kernel")?,
                eos_token,
                image_token,
                video_token,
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
    Ok(Qwen4Config {
        streams,
        mixer_rank: required("hyper_connection.low_rank")?,
        indexer_heads: required("attention.indexer.head_count")?,
        indexer_head_dim: required("attention.indexer.key_length")?,
        sparse_budget,
        sparse_block: sparse_block as u32,
        engram,
        engram_store: EngramStore::Device,
        vision_on_demand: false,
        mtp_loaded: false,
        mtp_block: false,
    })
}
