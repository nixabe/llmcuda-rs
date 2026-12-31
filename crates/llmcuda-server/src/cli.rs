//! The `llmcuda` server's command line: every flag it accepts, with its
//! default, its help text and the environment variable it reads.
//!
//! It lives in the library rather than in `main.rs` so that a program which
//! launches the server — `llmcuda-gui` — builds its form from the same
//! definition the server parses with, instead of a copy that drifts. Nothing
//! here links a device backend: what a flag *does* is `main.rs`'s business.
//! The flags are documented in `docs/CLI.md`.

// The lint fires on the code `#[derive(Parser)]` generates for `Args`, which a
// lint level on the struct does not reach. An unoptimized `llmcuda --help`
// and a full parse both run on Windows' 1 MiB main-thread stack.
#![allow(
    clippy::large_unopt_stack_frames,
    reason = "clap's derive for a struct of this many flags; not our code to split"
)]

use clap::{Parser, ValueEnum};
use llmcuda_model::{DeviceBackend, KvCacheType, SplitMode};
use std::path::PathBuf;

/// `--model` when it is not given, relative to the working directory.
pub const DEFAULT_MODEL_PATH: &str = "models/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf";

/// Where an n-gram embedding table (`qwen4exp`'s, `hy_v4_flash`'s) is held.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EngramHome {
    /// In VRAM, with the rest of the weights.
    Device,
    /// In host RAM.
    Host,
    /// Read through the model file's memory mapping: from the page cache,
    /// or the disk on a miss. Needs neither VRAM nor RAM of its own.
    #[value(alias = "mapped")]
    Mmap,
    /// The older way to say `mmap` with `--engram-preload`.
    #[value(hide = true)]
    MappedPreload,
}

/// Which speculative decoder to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SpecType {
    /// One token per decode step.
    None,
    /// Suffix lookup over the sequence's own prompt and output.
    Ngram,
    /// llama.cpp's ngram-simple: backward scan for a fixed-length tail.
    NgramSimple,
    /// llama.cpp's ngram-mod: worker-shared n-gram-to-next-token table.
    NgramMod,
    /// llama.cpp's ngram-map-k: key-n-gram map, drafts the newest match.
    NgramMapK,
    /// llama.cpp's ngram-map-k4v: as ngram-map-k, tracking up to four
    /// continuations per key and drafting only a dominant one.
    NgramMapK4v,
    /// The model's own multi-token-prediction head.
    DraftMtp,
    /// A trained DFlash drafter (block in-fill; needs --spec-draft-model).
    SpecDflash,
}

/// `--help` addendum for the flag clap never sees (see [`Args`] docs).
pub fn log_flag_help() -> String {
    format!("Logging:\n{}", llmcuda_log::FLAG_HELP)
}

/// Single-process inference engine for CUDA and HIP (ROCm) devices.
//
// `--log-level` is absent on purpose: `init_from_args` in `llmcuda_log` strips it
// from the argument list before clap runs, so every binary in the workspace
// parses it identically. It is appended to `--help` via `log_flag_help`.
#[derive(Clone, Parser)]
#[command(
    name = "llmcuda",
    version,
    no_binary_name = true,
    after_help = log_flag_help(),
)]
pub struct Args {
    /// Path to the GGUF model file
    #[arg(short, long, env = "LLMCUDA_MODEL", default_value = DEFAULT_MODEL_PATH)]
    pub model: PathBuf,

    /// Serve on the cards of this backend alone. Without it, on every card
    /// of the host that can run the model, NVIDIA's and AMD's together
    #[arg(long, env = "LLMCUDA_BACKEND", value_parser = backend_parser())]
    pub backend: Option<DeviceBackend>,

    /// How the model lies on the cards (also -sm): `none`, a whole copy on
    /// each, which answer requests of their own; `layer`, one copy with its
    /// layers spread over them; `tensor`, one copy with every layer spread
    /// over them. A model has to be made for the last two
    #[arg(
        long,
        env = "LLMCUDA_SPLIT_MODE",
        default_value = "none",
        value_parser = split_mode_parser()
    )]
    pub split_mode: SplitMode,

    /// With --split-mode layer or tensor: how many cards share one copy of
    /// the model. More cards than that hold further copies. Defaults to all
    /// of them, sharing one
    #[arg(long, env = "LLMCUDA_SPLIT_CARDS", value_name = "N")]
    pub split_cards: Option<usize>,

    /// Path to the multimodal projector GGUF (the `mmproj-*.gguf` shipped
    /// beside the model); enables image input
    #[arg(long, env = "LLMCUDA_MMPROJ")]
    pub mmproj: Option<PathBuf>,

    /// Path to the drafter's GGUF: required by --spec-type spec-dflash, and
    /// for nemochonk by draft-mtp, its MTP block being a file of its own
    #[arg(
        long = "spec-draft-model",
        value_name = "GGUF",
        alias = "spec-dflash",
        env = "LLMCUDA_SPEC_DRAFT_MODEL"
    )]
    pub spec_dflash: Option<PathBuf>,

    /// muse-glimmer with spec-dflash only: draft for every decoding sequence
    /// and check all their drafts in one pass on the integer tensor cores.
    /// Without it a sequence drafts only while it decodes alone. A
    /// request's tokens are then that product's, which may differ from
    /// plain decoding's where two tokens nearly tie
    #[arg(
        long = "spec-draft-batched",
        alias = "spec-dflash-batched",
        env = "LLMCUDA_SPEC_DRAFT_BATCHED", value_parser = switch())]
    pub spec_dflash_batched: bool,

    /// inkling2_loop, qwen4exp and muse-glimmer only: hold the vision
    /// tower's device memory only while a request's images are encoded, not
    /// between them. For qwen4exp the tower is built from the mapped file
    /// for each request with images. For inkling2_loop and muse-glimmer its
    /// weights stay in host memory, converted, and are uploaded for each
    /// request that carries an image (0.6 GB for inkling2_loop, 3.6 GB for
    /// muse-glimmer). What it gives back is the tower's
    /// weights and the activations `--image-max-tokens` sizes: about 1 GiB
    /// at the default 1,024 tokens
    #[arg(long, env = "LLMCUDA_MMPROJ_ON_DEMAND", value_parser = switch())]
    pub mmproj_on_demand: bool,

    /// Most language-model tokens one image may occupy; larger images are
    /// resized down to fit
    #[arg(long, env = "LLMCUDA_IMAGE_MAX_TOKENS", default_value_t = 1024)]
    pub image_max_tokens: u32,

    /// Host memory for images lately seen (e.g. 2GiB): half for them as they
    /// were read, half for what the vision tower made of them, both across all
    /// workers. A conversation sends its images again with every turn, and one
    /// whose cache was given up has all of them encoded again; from here they
    /// are neither read nor encoded twice. An image of 1,024 tokens is about
    /// 10 MiB of either half. 0 keeps none, `full` all
    #[arg(
        long,
        env = "LLMCUDA_IMAGE_CACHE_RAM",
        value_name = "SIZE",
        default_value = "1GiB",
        value_parser = crate::size::parse_bytes
    )]
    pub image_cache_ram: u64,

    /// Fetch the images and videos a request names by an http or https URL.
    /// Off, such a request is refused. The server then connects to where its
    /// callers say, so only addresses of the public internet are taken, also
    /// after a redirect: none of this host, its network or its cloud
    #[arg(long, env = "LLMCUDA_MEDIA_URLS", value_parser = switch())]
    pub media_urls: bool,

    /// Disk for what is uploaded to `/v1/files` and for videos fetched by
    /// --media-urls (e.g. 10GiB), in a directory of the system's temporary
    /// one (`TMPDIR`) that goes with the server. When it is full, uploads are
    /// refused until files are deleted. 0 takes none
    #[arg(
        long,
        env = "LLMCUDA_MEDIA_DISK",
        value_name = "SIZE",
        default_value = "4GiB",
        value_parser = crate::size::parse_bytes
    )]
    pub media_disk: u64,

    /// Decision models only: the longest `/v1/systemone` prompt, in tokens.
    /// A longer state is truncated to fit, as the model's reference encoder
    /// does; the decision head's workspace is sized for this many positions.
    #[arg(long, env = "LLMCUDA_DECISION_MAX_TOKENS", default_value_t = 16_384)]
    pub decision_max_tokens: u32,

    /// Host the HTTP server binds
    #[arg(long, env = "LLMCUDA_HOST", default_value = "127.0.0.1")]
    pub host: String,

    /// Port the HTTP server binds
    #[arg(long, env = "LLMCUDA_PORT", default_value_t = 8000)]
    pub port: u16,

    /// Per-step token budget (also -tb); must exceed block_size +
    /// max_concurrent_decodes. Defaults to 4096, or for a decision model to
    /// slots-per-worker x prefill chunk
    #[arg(long, env = "LLMCUDA_TOKEN_BUDGET")]
    pub token_budget: Option<u32>,

    /// Concurrent slots per worker, matching the llama.cpp baseline's -np 3
    #[arg(short, long, env = "LLMCUDA_SLOTS_PER_WORKER", default_value_t = 3)]
    pub slots_per_worker: u32,

    /// Total context across slots, matching the baseline's -c 393216
    #[arg(
        short = 'c',
        long = "ctx-size",
        value_name = "N",
        env = "LLMCUDA_CTX_SIZE",
        alias = "total-context",
        default_value_t = 393_216
    )]
    pub total_context: u32,

    /// KV cache format for keys (also -ctk): f16, or q8_0 at 17/32 the
    /// bytes. q8_0 is implemented for k2-horizon only
    #[arg(
        long,
        env = "LLMCUDA_CACHE_TYPE_K",
        default_value = "f16",
        value_parser = kv_cache_type_parser()
    )]
    pub cache_type_k: KvCacheType,

    /// KV cache format for values (also -ctv), chosen independently of keys
    #[arg(
        long,
        env = "LLMCUDA_CACHE_TYPE_V",
        default_value = "f16",
        value_parser = kv_cache_type_parser()
    )]
    pub cache_type_v: KvCacheType,

    /// inkling2_loop only: format of the sliding-window layers' ring caches,
    /// independent of --cache-type-k/-v. q8_0 is 17/32 the bytes: 150 MiB
    /// less a sequence at prefill passes of up to 1,024
    #[arg(
        long,
        env = "LLMCUDA_CACHE_TYPE_SWA",
        default_value = "f16",
        value_parser = kv_cache_type_parser()
    )]
    pub cache_type_swa: KvCacheType,

    /// inkling2_loop only: keep the token embedding table in host memory
    /// instead of on the device (0.46 GiB of VRAM for a Q8_0 table). A step
    /// reads one row a token, widened on the host to the same values
    #[arg(long, env = "LLMCUDA_HOST_EMBEDDINGS", value_parser = switch())]
    pub host_embeddings: bool,

    /// qwen4exp and hy_v4_flash: where the n-gram embedding table (Engram) is
    /// held. It is a third of the file: 10.7 GiB of qwen4exp's at IQ4_NL, of
    /// which a position reads sixteen rows of 72 bytes, and 33.2 GiB of
    /// Hy4.1-flash's, of which it reads 64 of 54 bytes. `host` copies it into page-locked RAM at
    /// load and uploads each position's rows; `device` holds it in VRAM and
    /// gathers rows with a kernel; `mmap` reads the rows through the
    /// file's memory mapping, from the page cache or the disk — for a host
    /// with too little free memory to copy the table, and a fast SSD, or
    /// with --engram-preload and --engram-lock one copy in RAM that every
    /// worker and process shares that maps the same file.
    /// `host` and `device` read nothing from the disk while serving and
    /// measured the same speed on the CUDA build, so the default is the one
    /// that leaves the VRAM free. The HIP build has no room for the table on
    /// its card and holds `device` in host memory, as `host`. No card has it
    /// for Hy4.1-flash, for which `device` is refused, and whose rows have to
    /// come from RAM: `mmap` from a slow disk took some 230 ms a token
    /// until the file cache had the table.
    #[arg(long, env = "LLMCUDA_ENGRAM", value_enum, default_value_t = EngramHome::Host)]
    pub engram: EngramHome,

    /// With --engram mmap: read the whole table into the page cache at
    /// startup, so that the first requests do not wait on the disk. The OS
    /// may drop it again under memory pressure, unless --engram-lock is
    /// given too.
    #[arg(long, env = "LLMCUDA_ENGRAM_PRELOAD", value_parser = switch())]
    pub engram_preload: bool,

    /// With --engram mmap: keep in RAM what has been read of the table for
    /// as long as the server runs — all of it with --engram-preload, and
    /// without it each part from the first request that reads it. For a host
    /// where something else reads large files, which would push the table out
    /// of the page cache. The limit of locked memory (`ulimit -l`, Docker's
    /// `--ulimit memlock=-1`) has to allow the whole table, or the server
    /// does not start. Not on Windows.
    #[arg(long, env = "LLMCUDA_ENGRAM_LOCK", value_parser = switch())]
    pub engram_lock: bool,

    /// qwen4exp only: a GGUF holding the n-gram table to serve in place of
    /// the model file's own — one of the tables published beside a quant in
    /// another format (Unsloth's `Qwen4-35B-A3B-engram-Q8_0.gguf` and its
    /// siblings, which llama.cpp loads with `--ple`). It must have the
    /// model's shape, in any format the host decoders read, and is held
    /// where --engram says. The model's own split set must still be whole.
    /// The HIP build only.
    #[arg(long, alias = "ple", env = "LLMCUDA_ENGRAM_TABLE", value_name = "GGUF")]
    pub engram_table: Option<PathBuf>,

    /// qwen4exp only: keep the routed experts of the first N layers in host
    /// memory, where the device reads the experts a pass selects across the
    /// bus — for a context whose cache does not fit beside every expert.
    /// llama.cpp's `--n-cpu-moe` keeps them off the card the same way, but
    /// runs them on the processor. The HIP build only; 0 keeps all of them
    /// on the device.
    #[arg(
        long,
        env = "LLMCUDA_HOST_EXPERT_LAYERS",
        default_value_t = 0,
        value_name = "N"
    )]
    pub host_expert_layers: u32,

    /// qwen4exp with --host-expert-layers only: how many of its 256 experts
    /// each of those layers also keeps on the device — the ones its decode
    /// steps selected last, which text selects again and again, so that a
    /// step reads across the bus only the experts a layer has not used
    /// lately. A multiple of 32 up to 256, or 0 for none; 32 is about an
    /// eighth of what the layer's experts would take on the device (33 MiB
    /// a layer of Qwen4-35B-A3B at UD-IQ2_S). It changes nothing that is
    /// computed. The HIP build only.
    #[arg(
        long,
        env = "LLMCUDA_HOST_EXPERT_CACHE",
        default_value_t = 32,
        value_name = "N"
    )]
    pub host_expert_cache: u32,

    /// inkling2_loop with --spec-type spec-dflash only: positions of
    /// context the drafter's full-attention layer keeps for a sequence
    /// (also -cd). 0, the default, keeps every position: 4 KiB each, 1 GiB
    /// at 262,144. Fewer truncates what that one layer of the drafter
    /// sees, which can only change how many drafted tokens are accepted,
    /// never what is generated.
    #[arg(
        long,
        alias = "cd",
        env = "LLMCUDA_CTX_SIZE_DRAFT",
        default_value_t = 0
    )]
    pub ctx_size_draft: u32,

    /// Widest prefill pass in tokens (also -pc). Passes stop at every
    /// snapshot retention boundary, so above the retention interval only a
    /// decision model uses the extra width
    #[arg(long, env = "LLMCUDA_PREFILL_CHUNK", default_value_t = 4096)]
    pub prefill_chunk: usize,

    /// Most prefill tokens one session may be granted per step, so several
    /// sessions share a step instead of queueing behind the first; 0 gives
    /// the whole step to one session. Defaults to the snapshot retention
    /// interval, which is the widest pass the engine can issue — or for a
    /// decision model, which keeps no snapshots, to the prefill chunk.
    #[arg(long, env = "LLMCUDA_PREFILL_SLICE")]
    pub prefill_slice: Option<u32>,

    /// Longest a step may take, in milliseconds, that loads a prompt while
    /// another session on the card is generating: the pause between two of
    /// that session's tokens. How much prompt fits is measured as the server
    /// runs, and is never less than one cache block. Shorter is smoother and
    /// loads the prompt slower; a prompt loading with nobody generating is
    /// not affected. 0 sets no limit
    #[arg(
        long,
        env = "LLMCUDA_MAX_STEP_MS",
        default_value_t = llmcuda_sched::pace::DEFAULT_MAX_STEP.as_millis() as u32
    )]
    pub max_step_ms: u32,

    /// Part of the time, in percent, that sessions which are generating keep
    /// while a prompt loads beside them on the card: at 50 they write at about
    /// half their speed and the prompt loads at about half of its own. 0 keeps
    /// none, so they get a token with every piece of the prompt, a few a
    /// second. A prompt loading with nobody generating is not affected
    #[arg(
        long,
        env = "LLMCUDA_DECODE_SHARE",
        value_name = "PERCENT",
        default_value_t = llmcuda_sched::pace::DEFAULT_DECODE_SHARE,
        value_parser = clap::value_parser!(u32).range(0..=llmcuda_sched::pace::MAX_DECODE_SHARE as i64)
    )]
    pub decode_share: u32,

    /// Host RAM for the prefix cache's pinned snapshots, across all workers
    /// (e.g. 8GiB); `full` sizes it so every slot can restore anywhere in its
    /// context; 0 disables snapshot retention and prefix sharing. For qwen4exp
    /// it buys checkpoints of a sequence's recurrent state, which is what a
    /// request resumes an earlier one's cache from
    #[arg(long, env = "LLMCUDA_CACHE_RAM", value_parser = crate::size::parse_bytes)]
    pub cache_ram: Option<u64>,

    /// Memory of each card for checkpoints of its sequences (e.g. 12GiB).
    /// muse-glimmer, qwen4exp and hy_v4_flash only. It counts in the VRAM
    /// budget. Cards that share a model each keep their part of every
    /// checkpoint, so that several hold more in the same memory each. Given
    /// with --cache-ram, host memory holds those the card has no room for;
    /// given alone, none are kept there. When both run out a sequence keeps
    /// its newest checkpoint and thins the earlier ones. 0, the default,
    /// keeps them all in host memory
    #[arg(
        long,
        env = "LLMCUDA_CACHE_VRAM",
        default_value = "0",
        value_parser = crate::size::parse_bytes
    )]
    pub cache_vram: u64,

    /// Speculative decoder to run
    #[arg(long, env = "LLMCUDA_SPEC_TYPE", value_enum, default_value_t = SpecType::None)]
    pub spec_type: SpecType,

    /// draft-mtp/spec-dflash: maximum tokens the drafter proposes per step
    #[arg(long, env = "LLMCUDA_SPEC_DRAFT_N_MAX", default_value_t = llmcuda_sched::config::DEFAULT_DRAFT_TOKENS_PER_STEP)]
    pub spec_draft_n_max: u32,

    /// Drop any draft that comes out shorter than this (0 keeps every draft)
    #[arg(long, env = "LLMCUDA_SPEC_DRAFT_N_MIN", default_value_t = 0)]
    pub spec_draft_n_min: u32,

    /// draft-mtp/spec-dflash: stop drafting at the first token whose
    /// probability under the drafter's own head falls below this (0 disables)
    #[arg(long, env = "LLMCUDA_SPEC_DRAFT_P_MIN", default_value_t = 0.0)]
    pub spec_draft_p_min: f32,

    /// Accepted for llama.cpp flag compatibility; no current speculative
    /// decoder uses a split probability (llama.cpp's ignore it too)
    #[arg(long, env = "LLMCUDA_SPEC_DRAFT_P_SPLIT", default_value_t = 0.1)]
    pub spec_draft_p_split: f32,

    /// ngram: maximum tokens proposed from a suffix match per step
    #[arg(long, env = "LLMCUDA_SPEC_NGRAM_N_MAX", default_value_t = llmcuda_sched::config::DEFAULT_DRAFT_TOKENS_PER_STEP)]
    pub spec_ngram_n_max: u32,

    /// ngram: shortest suffix worth matching on
    #[arg(
        long = "spec-ngram-size-min",
        value_name = "N",
        env = "LLMCUDA_SPEC_NGRAM_SIZE_MIN",
        alias = "spec-ngram-min",
        default_value_t = 2
    )]
    pub spec_ngram_min: usize,

    /// ngram: longest suffix matched before giving up
    #[arg(
        long = "spec-ngram-size-max",
        value_name = "N",
        env = "LLMCUDA_SPEC_NGRAM_SIZE_MAX",
        alias = "spec-ngram-max",
        default_value_t = 4
    )]
    pub spec_ngram_max: usize,

    /// ngram-simple: ngram size N, length of the lookup n-gram
    #[arg(long, env = "LLMCUDA_SPEC_NGRAM_SIMPLE_SIZE_N", default_value_t = 12)]
    pub spec_ngram_simple_size_n: u32,

    /// ngram-simple: ngram size M, length of the draft m-gram
    #[arg(long, env = "LLMCUDA_SPEC_NGRAM_SIMPLE_SIZE_M", default_value_t = 48)]
    pub spec_ngram_simple_size_m: u32,

    /// Accepted for llama.cpp flag compatibility; ngram-simple keeps no
    /// hit statistics (llama.cpp's ignores it too)
    #[arg(long, env = "LLMCUDA_SPEC_NGRAM_SIMPLE_MIN_HITS", default_value_t = 1)]
    pub spec_ngram_simple_min_hits: u32,

    /// ngram-mod: lookup n-gram length
    #[arg(long, env = "LLMCUDA_SPEC_NGRAM_MOD_N_MATCH", default_value_t = 24)]
    pub spec_ngram_mod_n_match: u32,

    /// ngram-mod: minimum number of ngram tokens to draft; a chain that
    /// breaks earlier is dropped
    #[arg(long, env = "LLMCUDA_SPEC_NGRAM_MOD_N_MIN", default_value_t = 48)]
    pub spec_ngram_mod_n_min: u32,

    /// ngram-mod: maximum number of ngram tokens to draft per step
    #[arg(long, env = "LLMCUDA_SPEC_NGRAM_MOD_N_MAX", default_value_t = 64)]
    pub spec_ngram_mod_n_max: u32,

    /// ngram-map-k: ngram size N, length of the lookup n-gram
    #[arg(long, env = "LLMCUDA_SPEC_NGRAM_MAP_K_SIZE_N", default_value_t = 12)]
    pub spec_ngram_map_k_size_n: u32,

    /// ngram-map-k: ngram size M, length of the draft m-gram
    #[arg(long, env = "LLMCUDA_SPEC_NGRAM_MAP_K_SIZE_M", default_value_t = 48)]
    pub spec_ngram_map_k_size_m: u32,

    /// ngram-map-k: minimum hits at ngram lookup for a draft; kept for
    /// llama.cpp flag parity (its key-only draft path ignores it too)
    #[arg(long, env = "LLMCUDA_SPEC_NGRAM_MAP_K_MIN_HITS", default_value_t = 1)]
    pub spec_ngram_map_k_min_hits: u32,

    /// ngram-map-k4v: ngram size N, length of the lookup n-gram
    #[arg(long, env = "LLMCUDA_SPEC_NGRAM_MAP_K4V_SIZE_N", default_value_t = 12)]
    pub spec_ngram_map_k4v_size_n: u32,

    /// ngram-map-k4v: ngram size M, length of the draft m-gram
    #[arg(long, env = "LLMCUDA_SPEC_NGRAM_MAP_K4V_SIZE_M", default_value_t = 48)]
    pub spec_ngram_map_k4v_size_m: u32,

    /// ngram-map-k4v: minimum hits at ngram lookup for a draft
    #[arg(long, env = "LLMCUDA_SPEC_NGRAM_MAP_K4V_MIN_HITS", default_value_t = 1)]
    pub spec_ngram_map_k4v_min_hits: u32,

    /// Fraction of the KV pool held back as admission headroom, in [0, 1)
    #[arg(long, env = "LLMCUDA_WATERMARK", default_value_t = llmcuda_sched::config::DEFAULT_WATERMARK_FRACTION)]
    pub watermark: f64,

    /// API key callers must present; with none set, every caller is accepted
    #[arg(long, env = "LLMCUDA_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,

    /// Administrator MCP server configuration; enables session/tool endpoints
    #[arg(long, env = "LLMCUDA_MCP_SERVERS_CONFIG")]
    pub mcp_servers_config: Option<std::path::PathBuf>,

    /// Model name reported by /v1/models and echoed in responses; defaults
    /// to the GGUF's own `general.name`
    #[arg(
        short,
        long,
        visible_alias = "served-model-name",
        env = "LLMCUDA_SERVED_MODEL_NAME"
    )]
    pub alias: Option<String>,

    /// Output token limit for requests that do not set one [default: none
    /// but the slot's context, and 16 for `/v1/completions`]
    #[arg(long, env = "LLMCUDA_MAX_TOKENS")]
    pub max_tokens: Option<u32>,

    /// Answer without extended thinking unless a request asks for it
    #[arg(long, env = "LLMCUDA_NO_REASONING", value_parser = switch())]
    pub no_reasoning: bool,

    /// Render prompts with the model's own `tokenizer.chat_template` (the
    /// default; asking for it explicitly also makes a model that has no
    /// template a startup failure rather than a fallback)
    #[arg(long, env = "LLMCUDA_JINJA", overrides_with = "no_jinja", value_parser = switch())]
    pub jinja: bool,

    /// Render prompts with this server's hand-written ChatML instead
    #[arg(long, overrides_with = "jinja", env = "LLMCUDA_NO_JINJA", value_parser = switch())]
    pub no_jinja: bool,

    /// Render prompts with the chat template in this file, not the model's own
    ///
    /// For a model file with none, or one cut down to plain text: a
    /// requantized file may have lost the tools, the images or the reasoning
    /// of the publisher's.
    #[arg(
        long,
        env = "LLMCUDA_CHAT_TEMPLATE_FILE",
        value_name = "PATH",
        conflicts_with = "no_jinja"
    )]
    pub chat_template_file: Option<PathBuf>,

    /// Sampling temperature for requests that do not set one; 0 is greedy
    #[arg(
        long,
        visible_alias = "temp",
        env = "LLMCUDA_TEMPERATURE",
        default_value_t = 1.0
    )]
    pub temperature: f32,

    /// Nucleus cutoff for requests that do not set one; 1 disables it
    #[arg(
        long,
        visible_alias = "top_p",
        env = "LLMCUDA_TOP_P",
        default_value_t = 1.0
    )]
    pub top_p: f32,

    /// Keep only tokens at least this likely relative to the most likely
    /// token, for requests that do not set it; 0 disables it
    #[arg(
        long,
        visible_alias = "min_p",
        env = "LLMCUDA_MIN_P",
        default_value_t = 0.0
    )]
    pub min_p: f32,

    /// Keep only this many top candidate tokens for requests that do not set it; 0 disables it
    #[arg(
        long,
        visible_alias = "top_k",
        env = "LLMCUDA_TOP_K",
        default_value_t = 0
    )]
    pub top_k: u32,

    /// Which of the four above were given, on the command line or in the
    /// environment: the others may be the model file's to say.
    #[arg(skip)]
    pub sampling_given: SamplingGiven,
}

/// The sampling flags that were given a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SamplingGiven {
    pub temperature: bool,
    pub top_p: bool,
    pub min_p: bool,
    pub top_k: bool,
}

/// How the variable of a flag without a value is read: `1`, `true`, `yes` and
/// `on` set it, `0`, `false`, `no` and `off` do not.
fn switch() -> clap::builder::BoolishValueParser {
    clap::builder::BoolishValueParser::new()
}

/// `--cache-type-k`/`-v` values, listed in `--help` by their llama.cpp names.
pub fn kv_cache_type_parser() -> impl clap::builder::TypedValueParser<Value = KvCacheType> {
    use clap::builder::TypedValueParser as _;
    clap::builder::PossibleValuesParser::new(KvCacheType::ALL.map(KvCacheType::name))
        .map(|name| name.parse::<KvCacheType>().expect("listed by name"))
}

/// `--split-mode` values, by their llama.cpp names.
fn split_mode_parser() -> impl clap::builder::TypedValueParser<Value = SplitMode> {
    use clap::builder::TypedValueParser as _;
    clap::builder::PossibleValuesParser::new(SplitMode::ALL.map(SplitMode::flag))
        .map(|name| name.parse::<SplitMode>().expect("listed by name"))
}

/// `--backend` values.
fn backend_parser() -> impl clap::builder::TypedValueParser<Value = DeviceBackend> {
    use clap::builder::TypedValueParser as _;
    clap::builder::PossibleValuesParser::new(DeviceBackend::ALL.map(DeviceBackend::flag))
        .map(|name| name.parse::<DeviceBackend>().expect("listed by name"))
}
