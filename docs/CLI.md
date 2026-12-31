# Command-line arguments

The `llmcuda` binary (crate `llmcuda-server`) parses its command line with
[clap](https://docs.rs/clap). Run it with:

```sh
cargo run -p llmcuda-server -- [OPTIONS]
# or, once built:
./target/release/llmcuda [OPTIONS]
```

`--help` prints the full list with defaults; `--version` prints the crate
version. The definition lives in `llmcuda_server::cli`, which is also what
`llmcuda-gui` builds its launch form from ([GUI.md](GUI.md)). This document
explains what the options mean and why their defaults are what they are.

The container image takes the same arguments — its entrypoint *is* this
binary, and `command:` in `docker-compose.yml` is the argument list. See
[DOCKER.md](DOCKER.md) for the configuration it ships with.

## Environment variables and earlier names

Every option reads an environment variable too: `LLMCUDA_` and the long
flag's name, `--ctx-size` being `LLMCUDA_CTX_SIZE`. One is named otherwise,
`LLMCUDA_SERVED_MODEL_NAME` for `--alias` (also `--served-model-name`), and
`--log-level` is the logger's, whose variable is `RUST_LOG`. A flag without a
value is set by `1`, `true`, `yes` or `on`, and left off by `0`, `false`, `no`
or `off`.

These had other names, which still work; a variable by its earlier name is
read where the new one is not set, and startup says so:

| Now | Earlier |
| --- | --- |
| `--ctx-size` | `--total-context` |
| `--spec-draft-model`, `LLMCUDA_SPEC_DRAFT_MODEL` | `--spec-dflash`, `LLMCUDA_DFLASH` |
| `--spec-draft-batched`, `LLMCUDA_SPEC_DRAFT_BATCHED` | `--spec-dflash-batched`, `LLMCUDA_DFLASH_BATCHED` |
| `--spec-ngram-size-min`, `--spec-ngram-size-max` | `--spec-ngram-min`, `--spec-ngram-max` |
| `LLMCUDA_TEMPERATURE` | `LLMCUDA_TEMP` |

## Precedence

The order is:

1. the flag on the command line,
2. the environment variable,
3. the built-in default, or for `nemochonk`'s sampling the model file's own.

A variable that is set but empty counts as unset, so `LLMCUDA_MMPROJ=""`
serves text only and `LLMCUDA_TEMPERATURE=""` takes the default.
`LLMCUDA_API_KEY` is the exception: an empty key is still a key (see below).

`LLMCUDA_MODEL` selects the model when `--model` is absent. The combined
`host:port` variable is no longer supported; use `LLMCUDA_HOST` and
`LLMCUDA_PORT`.

`--api-key` is the exception to preferring the flag: an argument is visible in
`ps` output to every user on the host, so prefer `LLMCUDA_API_KEY`. Neither
the value nor the variable's contents appear in `--help` or in any log line.
An empty `LLMCUDA_API_KEY` is not read as unset: it is a key that happens to be
the empty string, and callers must present it, so a key that failed to load
does not quietly become "accept every caller".

## Options

### Model and network

| Flag | Env | Default | Meaning |
| --- | --- | --- | --- |
| `-m, --model <PATH>` | `LLMCUDA_MODEL` | `models/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf`, relative to the working directory | GGUF model file to load. The architecture comes from the file's own `general.architecture`: `qwen35moe` (Qwen3.6-35B-A3B), `qwen35` (Qwen3.8-27B), `k2-horizon` (K2-Horizon-MoVA-36B-A4B, Q4_K_M or Q6_K), `qwen4exp` (Qwen4-35B-A3B), `muse-glimmer` (Muse Glimmer 1.5 30B), `inkling2_loop` (Inkling 2 Mini), `hy_v4_flash` (Hy4.1-flash), `nemochonk` (NemoChonk Nano 95B A7B) and `clef` (Clef-Flash, a decision model served on `/v1/systemone` only) are implemented, and anything else is refused at preflight by name rather than guessed at. Of a file in several parts, name the first. Other quantizations of the two Qwen models are fine. |
| `--backend <cuda\|hip>` | `LLMCUDA_BACKEND` | every card of the host that can run the model | Serve on the cards of one backend alone. One the build does not have is refused, with the ones it has. See [Which cards serve](#which-cards-serve). |
| `-sm, --split-mode <none\|layer\|tensor>` | `LLMCUDA_SPLIT_MODE` | `none` | How the model lies on the cards: `none` puts a whole copy on each, `layer` and `tensor` share one copy between several. A model that cannot be split is refused. See [One model on several cards](#one-model-on-several-cards). |
| `--split-cards <N>` | `LLMCUDA_SPLIT_CARDS` | every card | With `--split-mode layer` or `tensor`: how many cards share one copy. More cards than that hold further copies. |
| `--mmproj <PATH>` | `LLMCUDA_MMPROJ` | none | Multimodal projector GGUF (the `mmproj-*.gguf` shipped beside the model). Loads the vision tower on every worker and enables image input; without it the server is text-only and image parts get a 400. See [API.md](API.md#image-input). `k2-horizon` takes none. With `muse-glimmer` and `qwen4exp` on CUDA it enables [video](API.md#video-input) too. |
| `--mmproj-on-demand` | `LLMCUDA_MMPROJ_ON_DEMAND` | off | `inkling2_loop`, `qwen4exp`, `nemochonk`, and `muse-glimmer` on CUDA: keep the vision tower's weights in host memory and put it on the device only while a request's images are encoded, giving it back after. For `qwen4exp` the projector file stays mapped and the tower is built for each request with images; the plan then leaves the tower out and says so, and its 0.84 GiB has to be free at that moment. `nemochonk`'s passes through the memory a forward pass works in, a block at a time, so nothing has to be free. The resident tower holds its weights and activations sized for `--image-max-tokens`: on a Radeon RX 9070 at the default 1,024, `inkling2_loop`'s server measured 0.84 GiB less loaded and idle on demand, and a request with a 512×512 image took 1.7 s either way. Rejected for other architectures. |
| `--image-max-tokens <N>` | `LLMCUDA_IMAGE_MAX_TOKENS` | `1024` | Most prompt tokens one image may occupy; larger images are resized down to fit. Bounded by the model's own `[8, 4096]` budget. On `/v1/systemone` an image smaller than 64 tokens is grown to 64, as Clef's processor does, and the processor itself would keep up to 16,384. Note this is a *ceiling*; the llama.cpp baseline's `--image-min-tokens 1024` is a floor, so at defaults the two spend image tokens differently. |
| `--image-cache-ram <SIZE\|full>` | `LLMCUDA_IMAGE_CACHE_RAM` | `1GiB` | Host memory for images lately seen, across all workers: half for their pixels as the tower takes them, half for the rows the tower made of them. A conversation sends all its images again with every turn, and one whose kept sequence gave way to another's reads them all again; what is found here is neither decoded nor encoded a second time. An image of 1,024 tokens takes about 10 MiB of each half, so the default holds the last 50 or so. The least recently used go first. `0` keeps none, `full` sets no limit. The rows are not kept with `--mmproj-on-demand`, but for `nemochonk`. |
| `--media-urls` | `LLMCUDA_MEDIA_URLS` | off | Fetch the images and videos a request names by an `http` or `https` URL; off, such a request is a 400. The server then connects to where its callers say, so it connects to addresses of the public internet alone, whatever a name resolves to and wherever a redirect leads. See [API.md](API.md#media-by-url). |
| `--media-disk <SIZE\|full>` | `LLMCUDA_MEDIA_DISK` | `4GiB` | Disk for the files uploaded to `/v1/files` and for videos while a request that named their URL is answered. They lie in a directory of the server's own in the system's temporary one (`TMPDIR`), which goes with the server; what a killed server left is removed when the next one starts. When it is full, uploads are refused until files are deleted. `0` takes no uploads and fetches no videos, `full` sets no limit. See [API.md](API.md#files). |
| `--host <HOST>` | `LLMCUDA_HOST` | `127.0.0.1` | Host the HTTP server binds. |
| `--port <PORT>` | `LLMCUDA_PORT` | `8000` | Port the HTTP server binds. |
| `--chat-template-file <PATH>` | `LLMCUDA_CHAT_TEMPLATE_FILE` | — | Render prompts with the Jinja template in this file, not the model file's own. For a model file that has none, or one cut down to plain text, as some requantized files have: tools, images and reasoning reach the model only if the template has a place for them, and startup warns about one that drops tool calls. `bos_token` and `eos_token` are the model file's. A file that cannot be read or does not parse fails startup. |
| `--jinja` / `--no-jinja` | `LLMCUDA_JINJA` / `LLMCUDA_NO_JINJA` | `--jinja` | Render prompts with the model's own `tokenizer.chat_template`, as llama.cpp does by default. The alternative is the hand-written ChatML in `http::chat`, which is a *copy* of that template and can drift from it silently; a test renders both ways against the served model's own template and requires them byte-identical, but only for the models it is run against. `--no-jinja` (or `LLMCUDA_NO_JINJA=1`) picks the hand-written renderer. A model file with no usable template falls back to the hand-written renderer with a warning — unless `--jinja` was passed by name, which turns the same situation into a startup failure. The template evaluation costs about 35 µs a request against the hand-written renderer's 1 µs, both far under the tokenization that follows. |
| `--api-key <KEY>` | `LLMCUDA_API_KEY` | none | Key callers must present, in `Authorization: Bearer <key>` or `x-api-key: <key>`. With none set the server is open. See [API.md](API.md#authentication). |

`--mcp-servers-config <PATH>` (`LLMCUDA_MCP_SERVERS_CONFIG`) enables configured MCP sessions and tool execution.
It requires an API key; see [Server-side MCP](MCP.md) for the configuration and
opt-in Responses loop.

### Capacity and scheduling

| Flag | Env | Default | Meaning |
| --- | --- | --- | --- |
| `-tb, --token-budget <N>` | `LLMCUDA_TOKEN_BUDGET` | `4096`; a decision model: slots × prefill chunk | Per-step token budget for the scheduler. Must exceed `block_size + max_concurrent_decodes`; see below. A decision model serves no decodes, so its default holds every slot's whole prompt in one step. |
| `-s, --slots-per-worker <N>` | `LLMCUDA_SLOTS_PER_WORKER` | `3` | Concurrent request slots per worker. The default matches the llama.cpp baseline's `-np 3` (see [DEVELOPMENT.md](DEVELOPMENT.md)). |
| `-c, --ctx-size <N>` | `LLMCUDA_CTX_SIZE` | `393216` | Total context tokens across all slots, used to size the KV pool and the VRAM budget. The default matches the baseline's `-c 393216`. |
| `-ctk, --cache-type-k <TYPE>` | `LLMCUDA_CACHE_TYPE_K` | `f16` | KV cache format for keys: `f16`, or `q8_0` — llama.cpp's `block_q8_0` arithmetic (32 int8 codes sharing one binary16 scale), 17/32 of `f16`'s bytes. `q8_0` is implemented for `k2-horizon`, for `inkling2_loop` (whose full-attention caches take it, both halves together), for `hy_v4_flash` and `nemochonk` (both halves together; their indexers' keys stay `f16`), and in the HIP build for `qwen4exp` and `muse-glimmer` (whose full-attention layers' caches take it, both halves together; its sliding layers' rings stay `f16`), and refused at preflight for any other architecture. The VRAM budget, the attention page size and prefix-snapshot sizes all follow it; preflight prints the resulting bytes per token. What it costs in model output and speed is measured in [BENCHMARKS.md](BENCHMARKS.md#kv-cache-q8_0-is-capacity-not-a-default). |
| `-ctv, --cache-type-v <TYPE>` | `LLMCUDA_CACHE_TYPE_V` | `f16` | The same for values, chosen independently of keys. |
| `--cache-type-swa <TYPE>` | `LLMCUDA_CACHE_TYPE_SWA` | `f16` | `inkling2_loop` only: format of the sliding-window layers' ring caches, `f16` or `q8_0`, independent of `--cache-type-k`/`-v` (which set the full-attention caches). `q8_0` is 17/32 the bytes: 150 MiB less a sequence at prefill passes of up to 1,024 rows. On the IQ2_S file it adds about 0.002 to the mean KL divergence against binary16 caches and costs about 1% of prefill and decode speed ([MODEL.md](MODEL.md#fitting-256k-positions-in-16-gib)). Refused for other architectures. |
| `-pc, --prefill-chunk <N>` | `LLMCUDA_PREFILL_CHUNK` | `4096` | Widest prefill pass, in tokens. A pass never straddles a snapshot retention boundary, so outside a decision model a value above the retention interval (2048) changes nothing and builds no wider pass; preflight says so. A decision model runs each prompt whole and uses the full width. |
| `--host-embeddings` | `LLMCUDA_HOST_EMBEDDINGS` | off | `inkling2_loop` only: keep the token embedding table in host memory instead of on the device (0.46 GiB for a Q8_0 table). A step reads one row a token, widened on the host to the same values. Refused for other architectures. |
| `--engram <WHERE>` | `LLMCUDA_ENGRAM` | `host` | `qwen4exp` and `hy_v4_flash`: where the n-gram embedding table is held — `host` (a page-locked copy in RAM, rows dequantized there and uploaded a pass), `device` (VRAM, rows gathered by a kernel; on the HIP build, which has no room for it, as `host`) or `mmap` (rows read through the file's mapping, from the page cache or the disk: one copy shared by every worker and process mapping the same file, and the two switches below say what is done for it to be in memory). For `hy_v4_flash` the table is 33.2 GiB, `device` is refused, and `mmap` without `--engram-preload` is for a file the page cache already holds: a token reads 64 rows from all over it, some 230 ms from a slow disk. `qwen4exp`'s is 10.7 GiB of a `UD-Q4_K_M` file and the VRAM budget follows the choice; `host` and `device` read nothing from the disk while serving and serve at the same speed on the CUDA build ([BENCHMARKS.md](BENCHMARKS.md#qwen4-35b-a3b-qwen4exp)). `device` and `mmap` are refused for other architectures. The older `mapped` is `mmap`, and `mapped-preload` is `mmap` with `--engram-preload`. See MODEL.md: [`qwen4exp`](MODEL.md#engram-where-the-table-lives), [`hy_v4_flash`](MODEL.md#what-is-where). |
| `--engram-preload` | `LLMCUDA_ENGRAM_PRELOAD` | off | With `--engram mmap`: the whole table is read into the page cache at startup rather than by the first requests. The OS may drop it again under memory pressure, which another process reading a large file is enough for. |
| `--engram-lock` | `LLMCUDA_ENGRAM_LOCK` | off | With `--engram mmap`: what has been read of the table stays in RAM while the server runs. With `--engram-preload` that is all of it from the start: **the two to use beside anything else that reads large files**. Alone, startup reads nothing and each part stays from the first request that reads it (on Linux; elsewhere the lock reads it all). The limit of locked memory has to allow the whole table — `ulimit -l unlimited`, Docker's `--ulimit memlock=-1`, systemd's `LimitMEMLOCK=infinity` — or the server says so before it loads the model and does not start. Not on Windows. |
| `--host-expert-layers <N>` | `LLMCUDA_HOST_EXPERT_LAYERS` | `0` | `qwen4exp` on the HIP build only: keep the routed experts of the first N layers in host memory (0.26 GiB a layer of a `UD-IQ2_S` file), where the device reads the experts a decode step selects across the bus and copies a layer's in for a wide pass — for a context whose cache does not fit beside every expert. llama.cpp's `--n-cpu-moe` keeps them off the card the same way, but runs them on the processor. Refused for other architectures and on the CUDA build. |
| `--host-expert-cache <N>` | `LLMCUDA_HOST_EXPERT_CACHE` | `32` | With `--host-expert-layers`: how many of its 256 experts each of those layers also keeps on the device — the ones its decode steps selected last, which text selects again and again, so a step reads across the bus only what a layer has not used lately. A multiple of 32 up to 256, or `0` for none; 32 is an eighth of what the layer would take on the device, and the plan counts it. Nothing computed changes. Measured in [TOOLCHAIN.md](TOOLCHAIN.md#qwen4exp-on-this-card): at 200K, ten host layers 81–84 tokens/s without, 92–96 at 32, 97–102 at 64; every layer in host memory with 64 cached, 86–90 in 9.4 GiB. |
| `--prefill-slice <N>` | `LLMCUDA_PREFILL_SLICE` | the GDN retention interval (2048); a decision model: the prefill chunk | Most prefill tokens one session is granted per step, so several sessions share a step; `0` gives the whole step to one session. A decision model keeps no snapshots, so nothing stops its pass at the retention interval. |
| `--cache-vram <SIZE\|full>` | `LLMCUDA_CACHE_VRAM` | `0` (host memory) | Memory of each card for checkpoints of its sequences; `--cache-ram`, if given too, holds the rest. `muse-glimmer`, `qwen4exp`, `hy_v4_flash` and `nemochonk` only. Counted in the VRAM budget. See [Checkpoints](#checkpoints). |
| `--max-step-ms <N>` | `LLMCUDA_MAX_STEP_MS` | `300` | Longest a step may take that loads a prompt while another session on the card is generating: the pause between two of that session's tokens. How much prompt fits is measured from the steps themselves, so the same limit suits any model and card, and is never less than one cache block (256 tokens). Shorter is smoother and loads the prompt slower; a prompt that loads with nobody generating is not affected. `0` sets no limit. See [SCHEDULER.md](SCHEDULER.md#the-step-limit). |
| `--decode-share <PERCENT>` | `LLMCUDA_DECODE_SHARE` | `50` | Part of the time that generating sessions keep while a prompt loads beside them on the card, 0 to 90. At 50 they write at about half their speed and the prompt loads at about half of its own; at `0` they get a turn with every piece of the prompt and none between, a few tokens a second. A prompt that fits one step, or that loads with nobody generating, is not held up. See [SCHEDULER.md](SCHEDULER.md#the-decode-share). |
| `--decision-max-tokens <N>` | `LLMCUDA_DECISION_MAX_TOKENS` | `16384` | Decision models only: the longest `/v1/systemone` prompt. A longer one is truncated to fit, as the model's reference encoder does; the decision head's workspace is sized for this many positions. |
| `--cache-ram <SIZE\|full>` | `LLMCUDA_CACHE_RAM` | full coverage, capped at a quarter of the host's available memory | Host RAM the prefix cache may pin for retained snapshots, across all workers. See below. |
| `--spec-type <TYPE>` | `LLMCUDA_SPEC_TYPE` | `none` | Speculative decoder: `none`, `ngram`, `ngram-simple`, `ngram-mod`, `ngram-map-k`, `ngram-map-k4v`, `draft-mtp`, or `spec-dflash`. See below. |
| `--spec-ngram-n-max <N>` | `LLMCUDA_SPEC_NGRAM_N_MAX` | `3` | `ngram`: most tokens proposed from one suffix match. |
| `--spec-ngram-size-min <N>` | `LLMCUDA_SPEC_NGRAM_SIZE_MIN` | `2` | `ngram`: shortest suffix worth matching on. |
| `--spec-ngram-size-max <N>` | `LLMCUDA_SPEC_NGRAM_SIZE_MAX` | `4` | `ngram`: longest suffix matched before giving up. |
| `--spec-ngram-simple-size-n <N>` | `LLMCUDA_SPEC_NGRAM_SIMPLE_SIZE_N` | `12` | `ngram-simple`: length of the lookup n-gram. |
| `--spec-ngram-simple-size-m <N>` | `LLMCUDA_SPEC_NGRAM_SIMPLE_SIZE_M` | `48` | `ngram-simple`: length of the draft m-gram, and so the per-step draft budget. |
| `--spec-ngram-simple-min-hits <N>` | `LLMCUDA_SPEC_NGRAM_SIMPLE_MIN_HITS` | `1` | Accepted for llama.cpp flag compatibility; `ngram-simple` keeps no hit statistics (llama.cpp's ignores it too). |
| `--spec-ngram-mod-n-match <N>` | `LLMCUDA_SPEC_NGRAM_MOD_N_MATCH` | `24` | `ngram-mod`: lookup n-gram length. |
| `--spec-ngram-mod-n-min <N>` | `LLMCUDA_SPEC_NGRAM_MOD_N_MIN` | `48` | `ngram-mod`: drop a draft whose chain breaks before this many tokens. |
| `--spec-ngram-mod-n-max <N>` | `LLMCUDA_SPEC_NGRAM_MOD_N_MAX` | `64` | `ngram-mod`: longest chain drafted per step, and so the per-step draft budget. |
| `--spec-ngram-map-k-size-n <N>` | `LLMCUDA_SPEC_NGRAM_MAP_K_SIZE_N` | `12` | `ngram-map-k`: key n-gram length. |
| `--spec-ngram-map-k-size-m <N>` | `LLMCUDA_SPEC_NGRAM_MAP_K_SIZE_M` | `48` | `ngram-map-k`: draft m-gram length, and so the per-step draft budget. |
| `--spec-ngram-map-k-min-hits <N>` | `LLMCUDA_SPEC_NGRAM_MAP_K_MIN_HITS` | `1` | Kept for llama.cpp flag parity; the key-only draft path ignores it, as llama.cpp's does. |
| `--spec-ngram-map-k4v-size-n <N>` | `LLMCUDA_SPEC_NGRAM_MAP_K4V_SIZE_N` | `12` | `ngram-map-k4v`: key n-gram length. |
| `--spec-ngram-map-k4v-size-m <N>` | `LLMCUDA_SPEC_NGRAM_MAP_K4V_SIZE_M` | `48` | `ngram-map-k4v`: draft m-gram length, and so the per-step draft budget. |
| `--spec-ngram-map-k4v-min-hits <N>` | `LLMCUDA_SPEC_NGRAM_MAP_K4V_MIN_HITS` | `1` | `ngram-map-k4v`: key hits required before a draft is proposed. |
| `--spec-draft-n-max <N>` | `LLMCUDA_SPEC_DRAFT_N_MAX` | `3` | `draft-mtp`/`spec-dflash`: most tokens the drafter proposes per step. |
| `--spec-draft-n-min <N>` | `LLMCUDA_SPEC_DRAFT_N_MIN` | `0` | Drop any draft that comes out shorter than this; `0` keeps every draft. |
| `--spec-draft-p-min <P>` | `LLMCUDA_SPEC_DRAFT_P_MIN` | `0` | `draft-mtp`/`spec-dflash`: stop drafting at the first token whose probability under the drafter's own head falls below this; `0` disables the gate. |
| `--spec-draft-p-split <P>` | `LLMCUDA_SPEC_DRAFT_P_SPLIT` | `0.1` | Accepted for llama.cpp flag compatibility; no current speculative decoder uses a split probability (llama.cpp's ignore it too). |
| `--spec-draft-model <PATH>` | `LLMCUDA_SPEC_DRAFT_MODEL` | — | The drafter's GGUF. `spec-dflash`: the trained drafter, required by that type. `draft-mtp`: only for `nemochonk`, and required there, for its MTP block is a file of its own. |
| `--spec-draft-batched` | `LLMCUDA_SPEC_DRAFT_BATCHED` | off | `muse-glimmer` with `spec-dflash` only: every decoding sequence drafts, and all their drafts are checked in one pass on the integer tensor cores. A request's tokens are that product's: the same at any concurrency, not guaranteed to be plain decoding's. See [below](#spec-dflash). |
| `-cd, --ctx-size-draft <N>` | `LLMCUDA_CTX_SIZE_DRAFT` | `0` | `inkling2_loop` with `spec-dflash` only: positions of context the DSpark drafter's full-attention layer keeps for a sequence; `0` keeps every position (4 KiB each, 1 GiB at 262,144). Fewer truncates what that one drafter layer sees, which changes how many drafts are accepted and never what is generated. Fewer is also less to read every step: at 188,518 tokens on a 16 GiB Radeon RX 9070, 8,192 decoded at 56.1 tok/s and 32,768 at 30.5 ([TOOLCHAIN.md](TOOLCHAIN.md#200k-context-with-the-drafter-and-the-vision-tower)). |
| `--watermark <F>` | `LLMCUDA_WATERMARK` | `0.01` | Fraction of the KV pool held back as admission headroom, in `[0, 1)`. Raise it if admission thrashes under load. |

### Serving defaults

Each of these is a default a request may override; they exist so a deployment
can set its own without every client having to. For `nemochonk` the sampling a
file recommends (`general.sampling.*`) takes the place of the built-in default
of each of the four sampling flags that is not given.

| Flag | Env | Default | Meaning |
| --- | --- | --- | --- |
| `-a, --alias <NAME>` | `LLMCUDA_SERVED_MODEL_NAME` | the file's `general.name` | The name `/v1/models` reports and responses echo. The engine serves one model per process; this is a label, not a selector. Unset, it is what the GGUF calls itself — *not* the architecture's configuration name, which would advertise a second `qwen35moe` checkpoint as Qwen3.6-35B-A3B. Falls back to the configuration name only if the file has no `general.name`. |
| `--max-tokens <N>` | `LLMCUDA_MAX_TOKENS` | none | Output limit for a request that sets none. Unset, a chat completion or a response may fill what its prompt leaves of its slot, and `/v1/completions` keeps OpenAI's documented 16. Set it to bound clients that send no limit, with the *reservation* in mind: a request holds `prompt + max output` of KV for its whole life, so a large ceiling here — or from a client that sends one — is taken out of the other slots whether or not it is reached. Anything above one slot's share of the pool is capped to it, and a sequence that reaches the cap stops with `length`. |
| `--no-reasoning` | `LLMCUDA_NO_REASONING` | off | Answer without extended thinking unless a request asks for it. A request that names a mode still wins, either way. See [API.md](API.md#reasoning). |
| `--temperature <T>` (alias `--temp`) | `LLMCUDA_TEMPERATURE` | `1.0` | Sampling temperature for a request that sets none; `0` makes silent requests greedy, which is what this server always did before it had a sampler. See [API.md](API.md#sampling). |
| `--top-p <P>` (alias `--top_p`) | `LLMCUDA_TOP_P` | `1.0` | Nucleus cutoff for a request that sets none; `1` disables the filter. |
| `--min-p <P>` (alias `--min_p`) | `LLMCUDA_MIN_P` | `0` | Keep only tokens at least this likely relative to the most likely token, for a request that sets none; `0` disables the filter. |
| `--top-k <N>` (alias `--top_k`) | `LLMCUDA_TOP_K` | `0` | Keep only this many top candidate tokens for a request that sets none; `0` disables the filter. |

The two-letter shorts `-pc`, `-tb` and `-sm`, and llama.cpp's `-ctk` and
`-ctv`, are rewritten to their long forms before clap parses (clap itself only supports single-character shorts), so they accept
a space-separated or `=`-joined value (`-pc 2048`, `-pc=2048`) but not the
attached form single-character shorts allow (`-c393216` works, `-pc2048` does
not).

## `--cache-ram`

The prefix cache's retained snapshots live in **pinned host memory**, not
VRAM, and that pool is the one thing sizing it costs. `--cache-ram` sets how
much of it the process may hold across all workers:

```sh
llmcuda --cache-ram 8GiB      # also 8G, 8GB, 8192MiB, or a bare byte count
llmcuda --cache-ram full      # every slot can restore anywhere in its context
llmcuda --cache-ram 0         # retain nothing; no prefix sharing
```

`full` (spelled `max` or `-1` too, the last because llama.cpp's `-cram -1`
means the same thing) sizes the arena from the serving configuration instead
of a byte budget: `--slots-per-worker` slots, each needing one attention
interval per retention interval of its share of `--ctx-size`, plus eight
recurrent states per slot. That is what the
default computes as well, capped at a quarter of the host's available
memory (`MemAvailable` on Linux, available physical memory on Windows) so
the arena cannot displace the page cache the weights are read through. The
default never goes below the bytes of 24 intervals and 24 states a worker,
which is also what it takes when it cannot read the host's memory; those
bytes are split as an explicit size is, so a model whose state outweighs an
interval spends them on intervals.

**Size this generously.** The arena does not degrade gracefully when it is
too small: publishing yields rather than evicts, so a worker that cannot hold
its sessions' retention points publishes *nothing at all* and every turn
re-prefills from zero. Measured with three growing conversations on one card,
the old fixed 24-snapshot default gave **0% prefix reuse on every request**
and 319 s of wall clock, against 73–86% and 132 s once the arena covered the
context. There is no partial-credit region between those: it is not "a bit
less caching", it is none.

Units are powers of 1024 (`B`, `KiB`, `MiB`, `GiB`, `TiB`, and the `K`/`KB`
spellings of each). A number with an unrecognised unit is refused rather than
read as bytes, because a budget silently taken as a thousandth of what was
meant would surface as a puzzling cache miss rate rather than a message.

The budget is divided by the worker count, and preflight prints what it
bought:

```
cache ram        8.00 GiB pinned — per worker, 167 intervals at 40.00 MiB and 24 recurrent states at 62.81 MiB
```

The two are bought separately because they are needed at different densities.
An *interval* is one GDN retention interval of attention KV (40 MiB for this
model at the default `R`), and a slot needs one for every `R` tokens it can
restore. A *recurrent state* (62.8125 MiB) is needed only where a request
resumes, so a worker keeps eight per slot whatever the context depth, and the
rest of the budget is intervals; [CACHE.md](CACHE.md#a-state-is-kept-where-a-request-can-resume-and-nowhere-else)
has which states are kept. A budget too small for eight states a slot buys as
many as it can pair with an interval. Sizing is per worker because the arenas
are per worker; a snapshot pinned on one card's arena is no use to another.

Preflight also states the number that predicts whether a conversation keeps
hitting — how far into its context a slot can restore from:

```
                 135168 tokens of restore coverage per slot, of 135168 served (100% of the context)
```

Below full coverage it names the shortfall and what `full` would cost, rather
than leaving the miss rate to be inferred from latency.

Two warnings preflight will give you:

- **`0` disables retention and prefix sharing.** Nothing breaks: a sequence
  that cannot check out a slot simply stops snapshotting and serves normally,
  which also makes this the way to measure what the cache is worth.
- **Fewer snapshots than concurrent sequences** turns sharing off just as
  completely, and less obviously. The engine keeps one slot per concurrent
  sequence free before it will publish anything, so below that line it
  publishes nothing — and whichever sequence loses the race for the remaining
  slots stops retaining *for the rest of its life*, because that switch is
  sticky per sequence. Keep at least `--slots-per-worker` snapshots per
  worker, and preferably several times that: a long sequence holds one slot
  per retention interval it has reached, not one in total.

More RAM is not linearly more hit rate. The cache yields slots back to live
sequences before it starves them, so past the point where live work is
comfortable the extra buys only a longer history of *other* requests'
prefixes. [CACHE.md](CACHE.md#why-the-shared-snapshot-cache-yields) has the
policy.

### qwen4exp

On CUDA `qwen4exp` files snapshots as the models above do, and the budget buys
intervals and states of its own sizes, which preflight prints. Its ended
sequences also stay on their card, so a conversation that returns there needs
only a snapshot's state, and one that goes to another card, or whose sequence
has given way to others, is restored from the snapshot whole
([CACHE.md](CACHE.md#a-card-that-still-has-the-sequence)).

### Checkpoints

`muse-glimmer`, `hy_v4_flash`, `nemochonk`, and `qwen4exp` on the HIP build,
publish no snapshots. Their
sequences stay on the device when they end, and what `--cache-ram` buys is
*checkpoints* of what a sequence's caches do not hold, in ordinary host
memory, one for each retention boundary a sequence passes;
[MODEL.md](MODEL.md) has how a request resumes from one. Preflight prints the
count:

```
cache ram        6.01 GiB — per worker, 98 checkpoints of a sequence's recurrent state at 62.81 MiB
                 a sequence that ends stays on the device, and a request that begins as it did resumes at its last checkpoint
                 one every 2048 tokens, at any depth of a slot's 200000
```

`full` is one for every boundary of every slot's share of the context, and a
size buys no more than that. With fewer, a sequence that runs out keeps its
newest checkpoint — the one a conversation's next turn resumes from — and
thins the earlier ones to twice their spacing, so a small budget costs
re-prefill only for a request that parts from the conversation early.
Without `--cache-ram` it is a quarter of the host's available memory at
most, and none when that cannot be read; `0` keeps nothing, and every
request prefills its whole prompt.

`--cache-vram` keeps them in each card's own memory, for a host with
less RAM to spare than its cards:

```
llmcuda -m Muse-Glimmer-1.5-30B-IQ4_XS.gguf -c 1048576 -s 1 --cache-vram 12GiB
```

The budget is per card, holds as many checkpoints as fit in it and no more
than there are boundaries, and counts in the VRAM preflight checks before
anything loads, so one that does not fit beside the context is refused there.
A budget smaller than one checkpoint is refused as well. Alone, it is all
there is: nothing is kept in host memory, and when it runs out the newest is
kept and the earlier ones are thinned, as above. With `--cache-ram` as well,
the card's are used first and host memory holds as many of the rest as its
budget buys, so `--cache-vram 8GiB --cache-ram full` covers every
boundary for 8 GiB less RAM a card. A sequence resumes from either alike.
`qwen4exp` on CUDA has no checkpoints in host memory: `--cache-ram` is for its
snapshots there, which are what another card resumes from.

A kept sequence's caches are a slot's share of the context, so a request
takes one over only if it fits there: **a conversation longer than a
slot's share is prefilled whole each turn.** A prompt that needs more than
a share is given caches of exactly its own length, and the next turn,
which is longer, cannot use them. `hy_v4_flash` takes no prompt that needs
more than a share: it is answered with status 400 and both lengths. For the
other three the longest-ended of the kept sequences are freed for it, as many
as its caches need. Where all of them would not be enough beside the sessions
that are running, none is: the request fails alone, with 500 and `out of
memory`, the sessions beside it go on, and what is kept can be resumed as
before. While a prompt that long is being served, a new conversation can fail
the same way: its caches are a whole share however short it is.

## Speculative decoding

`--spec-type` chooses how a decode step gets more than one token out of one
weight-read pass. It ships as `none`.

| Type | What drafts | Status |
| --- | --- | --- |
| `none` | nothing — one token per step | the default |
| `ngram` | a variable-length suffix match against the sequence's own prompt and output | works |
| `ngram-simple` | llama.cpp's fixed-length backward scan for the same tail | works; see below |
| `ngram-mod` | llama.cpp's n-gram → next-token table, shared across the worker's sequences | works; see below |
| `ngram-map-k` | llama.cpp's key-n-gram map, drafting from the newest key match | works; see below |
| `ngram-map-k4v` | as `ngram-map-k`, but tracking four continuations per key and drafting only a dominant one | works; see below |
| `draft-mtp` | the model's own multi-token-prediction head, which for `nemochonk` is a file of its own (`--spec-draft-model`) | works; see below |
| `spec-dflash` | a trained block drafter in a separate GGUF (`--spec-draft-model`): DFlash for `qwen35moe`, DSpark for `inkling2_loop`, DFlash2 for `qwen4exp` (HIP build) and `muse-glimmer`, DFly2.1 for `hy_v4_flash` | works; see below |

Whatever the type, **the output is the same**. A drafted token is accepted
only if it equals the token the target model itself chose there — its argmax
under greedy decoding, its sample under sampling — and a rejected draft is
replaced by that token rather than dropped, so speculation changes how many
weight reads a token costs and never what the token is (under sampling it just
accepts fewer drafts). That
is a contract, not a hope: `crates/llmcuda-engine/tests/speculative_identity.rs`
holds the MTP driver to it, and `--spec-type ngram` was checked against
`--spec-type none` on the same prompt and came back byte-identical.

Drafts are not free before they are accepted. Each one consumes a slot of the
per-step token budget and reserves KV that is discarded on rejection, which is
why the scheduler charges `1 + n` tokens per decoding request and why raising
the count too far is refused rather than allowed to starve prefill.

### `ngram`

Suffix lookup, needing no second model: the sequence's own history is indexed
by n-gram (a hash lookup, not a scan — the history is the whole context), the
longest recent suffix that occurred before is found, and what followed it
last time is proposed. It costs almost nothing to run and pays off on
repetitive output — code, tables, quoted text — and very little on prose.

```sh
llmcuda --spec-type ngram --spec-ngram-n-max 4 --spec-ngram-size-min 2 --spec-ngram-size-max 6
```

`--spec-ngram-size-min` and `--spec-ngram-size-max` bound the suffix length tried;
`--spec-ngram-n-max` bounds how many tokens one match may propose.

Drafted tokens are fed through one **batched verify pass**: every scheduled
sequence's window (`1 + n` positions) runs through the target in a single
weight-read pass, and each sequence keeps its accepted prefix plus the
target's own token at the first mismatch. That is where the weight-read
saving comes from, and it is what
`crates/llmcuda-engine/tests/serving_speculative_identity.rs` gates: identical
output to `--spec-type none`, fewer steps. The verify machinery costs VRAM —
one snapshot ring set per decode slot (~300 MiB each at `n = 3`) plus the
per-width verify passes — allocated only when `--spec-type ngram` is on.
`LLMCUDA_NGRAM_GATED=1` falls back to the older round-gated loop (drafts
gate extra one-token rounds and are never model inputs), kept as the A/B
lever for measuring the verify path against.

### The llama.cpp n-gram family

`ngram-simple`, `ngram-mod`, `ngram-map-k` and `ngram-map-k4v` are ports of
llama.cpp's own self-speculative drafters (upstream PRs #18471 and #19164),
flag names and defaults included, so a head-to-head runs the same policy on
both sides. They share `ngram`'s machinery from the draft outward: the same
batched verify pass, the same exactness contract, the same VRAM cost — only
the choice of what to draft differs.

```sh
llmcuda --spec-type ngram-simple  --spec-ngram-simple-size-n 12 --spec-ngram-simple-size-m 48
llmcuda --spec-type ngram-mod     --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64
llmcuda --spec-type ngram-map-k   --spec-ngram-map-k-size-n 12 --spec-ngram-map-k-size-m 48
llmcuda --spec-type ngram-map-k4v --spec-ngram-map-k4v-size-n 12 --spec-ngram-map-k4v-size-m 48 --spec-ngram-map-k4v-min-hits 1
```

Each type's draft cap — `size-m`, or `n-max` for `ngram-mod` — **is** the
scheduler's per-step draft budget, so it is charged against the token budget
like any other draft count. llama.cpp's defaults are large (48 and 64 against
this engine's `ngram` default of 3), and which way that cuts depends entirely
on batch width.

**These have been measured; see
[BENCHMARKS.md](BENCHMARKS.md#speculative-decode-exact-arithmetic-before-acceptance)
for the numbers and the method.** The short version, and the qualifier
matters more than the numbers: at **N=1 with short prompts they are the best
drafters this engine has**, because the verify pass costs about the same at
49 rows as at 4, so the wider window is nearly free — `ngram-map-k` and
`ngram-map-k4v` +20.9%/+20.8%, `ngram-simple` +16.3%, `ngram-mod` +11.1%,
against `ngram`'s +9.2%. At **N=3 every one of them loses**, from −22.8%
(`ngram-simple`) to −78.8% (`ngram-map-k4v`).

**At long context the picture is worse, and it is the one to plan against.**
At three slots of ~120K, `ngram-map-k4v` is −80.6% on decode and −9.3% on
prefill, and that is at a draft cap of 8 — the wide llama.cpp defaults do
not fit in VRAM at that depth at all. Acceptance there is *perfect* (27 of
27 tokens per step) and loses anyway, because a verify step costs ~1.4 s
against a 30 ms plain decode step whatever it carries. Serving defaults to
`--spec-type none`, and for a full house at long context that default is
simply the fastest thing measured. Reach for a drafter for shallow
single-stream work, and do not extrapolate a shallow win to a deep one.

**Check VRAM before running the defaults.** The verify path holds one GDN
snapshot ring set per decode slot, and it is sized by the draft count: 30 GDN
layers × (32·128·128 + 8192·3) fp32 × `(drafts + 2)` slots, per decoding
sequence. This is arithmetic from the model geometry that lands on the
~300 MiB per slot quoted above for `n = 3` — and the top row of it has since
been confirmed the hard way: `--spec-type ngram-mod` at its default `n-max`
64 fails with `CUDA_ERROR_OUT_OF_MEMORY` before the first step at `-s 3` on
this card.

| Draft cap | Per decode slot | Per worker at `-s 3` | At `-s 3` on this card |
| --- | --- | --- | --- |
| 3 (`ngram` default) | 0.31 GiB | 0.92 GiB | runs |
| 12 | 0.86 GiB | 2.58 GiB | runs |
| 48 (`size-m` default) | 3.07 GiB | 9.20 GiB | runs |
| 64 (`n-max` default) | 4.05 GiB | 12.15 GiB | **out of memory** |

Against a 29.6 GiB model on a 48 GiB card, llama.cpp's defaults leave little
room for the KV pool, so expect to lower `size-m`/`n-max`, `-s`, or `-c`
rather than to run all three at their defaults at once. Lowering the cap is
the cheapest of the three, and for `ngram-simple` it must still stay at or
above `size-n` or that type can never draft.

Two behaviors carried over verbatim, because changing them would change what
is drafted:

- **`ngram-simple` drops any draft shorter than its own `size-n`.** With
  `--spec-ngram-simple-size-m` below `--spec-ngram-simple-size-n` it can
  therefore never draft at all. That is upstream's rule, not a port artifact.
- **`ngram-mod`'s table is shared by every sequence a worker serves**, as
  upstream shares one `common_ngram_mod` across a context's sequences: what
  one request teaches the table, a concurrent request drafts from. It resets
  itself when occupancy passes 25% at a sequence's start, or after five
  consecutive rounds with under a quarter of the draft accepted.

#### `ngram` versus `ngram-simple`

They are different algorithms, not two names for one. Both look for an
earlier occurrence of the sequence's current tail and draft what followed it,
and they differ in four ways that matter:

| | `ngram` | `ngram-simple` |
| --- | --- | --- |
| Tail length | variable: tries `--spec-ngram-size-max` down to `--spec-ngram-size-min` (default 4 → 2), longest match wins | fixed at `--spec-ngram-simple-size-n` (default 12) |
| Lookup | hash index per length, one probe, collision-verified against the history before drafting | backward linear scan of the whole history, newest match wins |
| History | fixed-capacity ring; the oldest tokens are evicted | append-only, the whole context |
| Short drafts | proposed — any length from 1 up to the cap | dropped entirely below `size-n` tokens |

The practical split: `ngram` matches short tails, so it fires often and
proposes a few tokens; `ngram-simple` demands a 12-token repeat, so it fires
rarely and proposes up to 48 when it does. `ngram`'s index also makes its
per-step host cost independent of context length, where `ngram-simple`'s scan
grows with it — which is why `ngram` was written that way in the first place
(see the module docs in `crates/llmcuda-sched/src/ngram.rs`). The port keeps the
scan, because parity with upstream's draft choice is the point of having it.

### `draft-mtp`

Qwen3.6 ships a trained multi-token-prediction head (GGUF block 40), and
`--spec-type draft-mtp` serves it: the head drafts
`--spec-draft-n-max` tokens per step for every scheduled sequence in one
chained batch, and the same batched verify pass the `ngram` type uses
accepts them. Unlike `ngram` it drafts *every* step, on any content — the
trade is what it costs:

```sh
llmcuda --spec-type draft-mtp --spec-draft-n-max 3
```

- **One extra layer resident.** Block 40's expert weights are loaded once
  (they are not part of text serving otherwise).
- **One draft KV cache per resident sequence**, sized to that request's
  `prompt + max_output`, allocated at admission.
- **Catch-up rides prefill.** The draft head's own cache must be filled over
  the whole prompt, pairing each token with the target's hidden state one
  position back; this runs as one extra block-40 pass per prefill chunk.
- The verify machinery is the same as `ngram`'s (ring sets, per-width verify
  passes) and is allocated only when a speculative type is on.

Two classes of request decode plain under this type, by design: sequences
restored from a prefix snapshot (the snapshot carries no draft-head cache,
and drafting over the hole would propose from zeroed state) and image-bearing
sequences (the draft head embeds token ids; image spans have none).

An earlier milestone measured the single-sequence, unbatched driver at 65.2%
acceptance for about +7% and did not adopt it; the serving path above is the
batched re-attempt that measurement asked for.

**Measured:** the batched path is **+1.4% at N=1** on short prompts — the
only trained drafter that is not a loss, and far behind the model-free
`ngram-map-k`'s +20.9% — and **−27.2% at N=3**. As with `spec-dflash`,
raising `--spec-draft-n-max` to 15 makes it much worse (−55.4% at N=1),
because the draft head's own pass scales with the block while the verify
pass does not. At three slots of ~120K it is **−90.8% on decode and −21.8%
on prefill**, the latter because its catch-up pass runs on every prefill
chunk; it accepts every token it drafts there and loses anyway.
See [BENCHMARKS.md](BENCHMARKS.md#speculative-decode-exact-arithmetic-before-acceptance).

#### `qwen4exp`

`qwen4exp` has an MTP block too, and on either build `--spec-type
draft-mtp` drafts with it. On the HIP build it also takes a DFlash2
drafter ([`spec-dflash`](#spec-dflash)); it takes no other decoder. It
differs from the above in three ways:

- **The window is a whole pass.** The trunk verifies the last token and the
  drafts as one prebuilt pass. The prefill passes are powers of two wide
  (up to 32 on the CUDA build, whose next is the 2,048-row prefill pass),
  and `--spec-draft-n-max` gets a pass of its own when it is not one less
  than a power of two, so `2` is a window of three rows. A chain
  `--spec-draft-p-min` cut short is rounded down to the widest pass it
  fills.
- **A miss is run again.** The state is copied on the device before the
  window; if the trunk keeps every draft the block is given the window's
  rows, and if not the state goes back and the kept rows are run again.
  Tokens are the trunk's own choices either way, grammar and sampler
  included.
- **The block's caches are written from the trunk only.** A chain's rows
  are scratch; every committed position is given to the block again with
  the trunk's residual one position back, at prefill and after every step.
  A sequence with images is not given to the block and decodes a token a
  step. A drafting sequence steps alone: on the CUDA build, where sequences
  otherwise decode together, `draft-mtp` gives that up.

It costs the block's weights (0.46 GiB in `UD-IQ2_S`), one more attention
layer's caches, and a device copy of a sequence's carried state; the plan
prints them as `mtp`. On a 16 GiB card that holds a 200K context only with
experts in host memory, that is room the configuration may not have.
A request logs how many of its drafts were kept and in how many windows.

It has run on the HIP build only, and there **what it is worth depends on
the text**: with one draft it was 4–15% ahead of not drafting on code, a
copied passage, JSON and a summary, and 5–8% behind on a story and a
chat reply, where the trunk keeps seven drafts in ten — a two-row window
costs that card a third more than a step, and a draft not kept costs a
step again. The numbers, for one to three drafts and for the block as
Unsloth re-released it on 2026-12-07, are in
[TOOLCHAIN.md](TOOLCHAIN.md#qwen4exp-on-this-card).

On the CUDA build, one Quadro RTX 8000 and `UD-Q4_K_M`, **draft one
token** (`--spec-draft-n-max 1`): the default of three is slower than not
drafting. Four greedy requests of 256 tokens through the server, three
essays and a Python function, each generating the text it generates
without drafting:

| | Essay | Essay | Essay | Code |
| --- | --- | --- | --- | --- |
| Not drafting, tok/s | 102.7 | 97.7 | 97.7 | 97.2 |
| One draft, tok/s | 115.9 | 95.4 | 113.9 | 118.6 |
| One draft, drafts kept | 82% | 71% | 86% | 90% |
| Three drafts, tok/s | 74.7 | 59.0 | 68.9 | 69.7 |
| Three drafts, drafts kept | 50% | 38% | 50% | 55% |

One session each, so differences of a few percent are not resolved. The
block's first draft is kept seven to nine times in ten and its second and
third much less often, and a window not kept whole costs its kept rows
again: by the windows counted and the rates above, a two-row window is
about 14 ms against a step's 10, and a draft not kept about 11 more. A drafting sequence steps alone, so this is for
one request at a time — three requests decoding together without drafting
are faster than three drafting in turn.

#### `nemochonk`

The publisher's MTP block, `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`,
is the only decoder this model takes:

```sh
llmcuda -m NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --spec-draft-model mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
```

- **It changes no token**, greedy or sampled, with images or without.
- `--spec-draft-n-max` is the most it drafts a step, 3 at most. How many it
  does draft and how many of those are verified follows the text and what the
  passes of this server take, down to none. The default of 3 is the setting.
  `--spec-draft-p-min` ends a draft before the first token of a lower
  confidence, before that decision. It is not needed.
- **Sequences that decode at once share a pass**, a token each, up to six of
  them and then six at a time, with a drafter or without. A sequence alone is
  drafted for as above, two or three that share a pass by a token each at most,
  and more not at all. No option is needed, and sharing a pass changes no
  token. How a prompt is cut beside others can
  ([BENCHMARKS.md](BENCHMARKS.md#two-and-four-slots)).
- It costs 1.68 GiB, a layer more of a sequence's caches, and 0.09 GiB.
  Preflight counts them and prints them as `drafter`. A checkpoint is 30.6 MiB
  instead of 30.2, and a prompt takes 2 to 6% longer to read.
- From half a million tokens on it no longer pays for prose (0.97), and still
  does for code (1.2 to 1.3 times plain decoding).

[MODEL.md](MODEL.md#drafting---spec-type-draft-mtp) describes it and
[BENCHMARKS.md](BENCHMARKS.md#drafts) has what it brings. Over two cards
(`--split-mode layer` or `tensor`) the block is on the last one, and all of
this holds there too.

### `spec-dflash`

Block in-fill drafting (arXiv 2602.06036): a small trained drafter — six
dense layers in a separate GGUF — predicts every drafted position in **one**
drafter pass per step, instead of one pass per token. Its picture of the
context is not tokens at all: the target's own residual stream is captured
at eight fixed layers, fused through the drafter's `fc`, and projected
directly into the drafter's KV caches. The query is
`[last_token, MASK × n]`, attended non-causally; the same batched verify as
the other types accepts.

```sh
llmcuda --spec-type spec-dflash --spec-draft-model qwen36-35b-a3b-dflash-Q8_0.gguf --spec-draft-n-max 3
```

- `--spec-draft-model` names the drafter checkpoint and is required. The
  drafter's trained block bounds `--spec-draft-n-max` (15 for the shipped
  checkpoint); a larger ask is refused at startup.
- Costs: the drafter's weights resident (~420 MB at Q8_0), six small KV
  caches per resident sequence, and one strided feature-tap copy per
  configured target layer on every prefill chunk and verify pass. The
  drafter shares the target's token embeddings and LM head by alias.
- The same two classes decode plain as under `draft-mtp`:
  snapshot-restored sequences and image-bearing sequences.

The two upstream implementations disagree about which residual-stream tap
`target_layers` names (off by one layer) and about causal masking on the
sliding-window layers; this engine follows llama.cpp, whose ecosystem the
GGUF comes from — `llmcuda_model::dflash`'s module docs carry the details.

**Measured, and it does not currently pay:** −14.8% at N=1 and −39.5% at
N=3 against plain decode, at the default 3-token block, on short prompts.
Raising the block makes it worse, not better — −65.8% at N=1 and −54.8% at
N=3 at the trained maximum of 15 — because one drafter pass per step is
cheap only while the block is short: 3 → 15 adds ~52.6 ms to a step whose
plain form is 9.64 ms. **At long context it does not run at all:** its six
draft-layer KV caches are sized to the full sequence, so they scale with
context rather than with the draft count, and three slots of ~120K is out
of memory even at a 2-token block.
That is the opposite of how the n-gram types behave, where a wider window is
nearly free, and it is the thing to know before reaching for
`--spec-draft-n-max`. See
[BENCHMARKS.md](BENCHMARKS.md#speculative-decode-exact-arithmetic-before-acceptance)
for the method and the full table.

**On `inkling2_loop` the drafter is DSpark** — the same flags, another
checkpoint (`dspark-Inkling-2-Mini-Q8_0.gguf`) and another reading of it:
three layers, per-layer context projections of the model's hidden states,
learned mask rows, and a recurrent Markov head over the drafted tokens.
[MODEL.md](MODEL.md#dspark) describes it.

```sh
llmcuda -m Inkling-2-Mini-UD-Q4_K_XL.gguf --spec-type spec-dflash \
  --spec-draft-model dspark-Inkling-2-Mini-Q8_0.gguf --spec-draft-n-max 7
```

- `--spec-draft-n-max` is the most it drafts a step (7 for the shipped
  checkpoint; a larger ask is cut to that). The block actually asked for
  follows what the sequence has been accepting, down to none.
- Its sliding layers' caches are short buffers; its full-attention layer
  keeps 4 KiB a position unless `--ctx-size-draft` bounds it, so unlike
  the Qwen drafter it runs at long context.
- `--spec-draft-p-min` is ignored (the checkpoint has no confidence head).
- A prefix snapshot does not hold the drafter's context. A request that
  begins as the sequence before it did keeps that sequence's context up
  to where it resumes; one that resumes any other sequence's prefix starts
  with an empty context, and drafts little until it has run a few hundred
  positions of its own.

**On `qwen4exp` the drafter is DFlash2**, on the HIP build only
(`dflash-Qwen4-35B-A3B-Q8_0.gguf`, Unsloth's conversion of
`RadixArk/Qwen4-35B-A3B-Dflash2`): five layers that read the trunk's
hidden states at five of its layers, a dynamic convolution around each
sublayer, the trunk's own output matrix, and a selector that picks among
each position's sixteen largest candidates given the token before.
[MODEL.md](MODEL.md#dflash2) describes it.

```sh
llmcuda --backend hip -m Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf --spec-type spec-dflash \
  --spec-draft-model dflash-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 7 --spec-draft-p-min 0.7
```

- `--spec-draft-n-max 7` is its trained block of 8, the last token and
  seven drafts; a larger ask is cut to that. The window, the miss and the
  sequences that do not draft are as under [`draft-mtp`](#qwen4exp-1).
- `--spec-draft-p-min` ends a block before the first token the selector
  gives less than that among its candidates. Without it most of a block is
  thrown away on ordinary text; `0.7` was the best of 0.5, 0.7 and 0.9.
- Its layers' windows slide over the last 2,048 positions, so it costs the
  same at any context: 0.27 GiB of weights and 15 MiB a sequence. Only the
  last window of a prompt is given to it.
- On the one card it has run on, with the gate at 0.7, it is ahead of
  not drafting where the output repeats its context or follows a form
  (a copied passage 220 tokens/s against 127, JSON 150 against 125),
  level on code and 10–15% behind on prose; without the gate it is behind
  on everything but the copy. See
  [TOOLCHAIN.md](TOOLCHAIN.md#qwen4exp-on-this-card).

**On `muse-glimmer` the drafter is DFlash2 too**
(`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, from the model's own
repository): the same five-layer form, its block seeing itself whole
rather than causally. It is the only decoder this model takes.
[MODEL.md](MODEL.md#drafting-dflash2) describes it.

```sh
llmcuda -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --spec-type spec-dflash \
  --spec-draft-model dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-draft-n-max 2
```

- **Two drafts a step is the setting**, unbatched. The trunk checks a
  block in the decode step's own arithmetic, whose cost jumps at the
  fourth row: 3 and 7 were slower on every prompt measured. A
  `--spec-draft-p-min` (0.5 at two drafts, 0.7 at three, 0.9 at seven)
  gained nothing over two drafts without it. The default of 3 works and
  is slower. Most it takes is 7 (batched, below: 15, in an even share of
  sixteen rows).
- **On the HIP build three drafts, the default, is the setting**: 1.44–2.26
  times plain decoding on UD-IQ3_M at two rounds of the same prompts
  against 1.42–1.94 at two, and it changes no token, batched or not
  ([TOOLCHAIN.md](TOOLCHAIN.md#muse-glimmer-on-this-card)).
- **It changes no token**, unbatched. Each row of the verify pass has the
  logits a decode step at its position has, to the bit, not merely the
  same argmax, so a drafted request emits what a plain one does.
- **A sequence drafts only while it decodes alone.** Sequences decoding
  together step as one plain decode pass, a row each, which keeps each
  one's drafter context going; the last one left drafts. Three requests
  decode at 0.96–0.99 of plain decoding's aggregate, in the same tokens
  ([BENCHMARKS.md](BENCHMARKS.md#dflash2-at-three-sequences)).
- **`--spec-draft-batched` drafts every sequence at once**: one drafter
  pass for all their blocks, and one verify pass for all their rows on
  the integer tensor cores — at most sixteen, so three sequences take up
  to four drafts each under `--spec-draft-n-max`. At
  `--spec-draft-n-max 3`, three requests decode at 1.24–1.55× plain
  decoding's aggregate and one at 1.14–1.26× the two-draft default. The
  tensor-core product sums in another order from the decode step, so the
  tokens are its own. They are the same whatever is served beside a
  request, and were plain decoding's on every prompt measured, but are
  not guaranteed to be where two tokens nearly tie. Three drafts is its
  setting: four were slower at three sequences.
- A request that resumes a kept sequence takes over that sequence's
  drafter context too, and drafts from what it holds before the position
  it resumes at. A context reaches back about 2,048 positions from where
  its sequence ended; a request that resumes further back than that starts
  it over there, with nothing before it.
- It costs 1.55 GiB of weights (the selector's two tables are read from
  the file's mapping), 121 MiB a slot, whose sequence is running or kept,
  and a pass's tapped rows, 136 MiB at 2,048-row prefill pieces; preflight
  counts all three. Its layers' windows slide over the last 2,048
  positions, so the drafter costs the same at any depth and only a prompt's
  last window is given to it.

With it, one sequence decodes 1.29–1.78× as fast on the prompts measured,
1.46–1.79× at 40,000 positions, and ahead of llama.cpp's DFlash2 at its
best draft count: [BENCHMARKS.md](BENCHMARKS.md#dflash2-at-one-sequence).

**On `hy_v4_flash` the drafter is DFly2.1**, the publisher's
(`tools/convert/hy4_dfly.py` makes the GGUF from its release). It is the only
decoder this model takes. [MODEL.md](MODEL.md#drafting-dfly21) describes it.

```sh
llmcuda -m Hy4.1-flash-IQ3_S-00001-of-00002.gguf --split-mode tensor --split-cards 2 \
  --spec-type spec-dflash --spec-draft-model Hy4.1-flash-DFly2.1-Q8_0.gguf --spec-draft-n-max 7
```

- `--spec-draft-n-max` is the most it drafts a step, 7 at most. How many it
  does draft and how many of those are checked follows the text and what the
  passes of this server take, down to none. **Seven is the setting**: it is
  the default of 3's equal on most texts and 8% ahead on tool calls.
- `--spec-draft-p-min` ends a draft before the first token of a lower
  confidence, before that decision. It is not needed.
- **It changes no token**, greedy or sampled.
- **A sequence drafts only while it decodes alone.** Sequences decoding
  together step as without a drafter.
- It costs 850 MiB on each of two cards that share the model by tensor, and
  nothing a sequence or a position. Preflight counts it.

## Which cards serve

Every card found at startup has a worker, NVIDIA's and AMD's behind one
router, without either going first. Left out, each with a line that says why:

- a backend that does not run the model, or not with an option that was given
  (Qwen3.6 runs on CUDA only; `--host-expert-layers` is HIP only);
- a card the engine's kernels do not run on, and the graphics unit of a
  processor beside a real card;
- among the cards of one backend, those of another architecture than the ones
  with the most memory: they would resume each other's prefixes, which has
  been checked between cards of one architecture only;
- a card the model's weights do not fit.

If none is left, startup fails with every reason. `CUDA_VISIBLE_DEVICES` and
`HIP_VISIBLE_DEVICES` hide cards from the server as from any other program.

`--ctx-size` is what each card is asked to hold. A card with less memory
beside one that holds it all takes as much of it as fits, and requests too
long for it go to the others. Where no card holds it, startup fails, on one
card as on several.

Cards of different backends do not resume each other's prefixes.

## One model on several cards

By default every card has a whole copy of the model and answers requests of its
own (`--split-mode none`). That is the mode to use when the model fits a card:
three cards then answer three times as many requests, and one that is busy
does not hold up another. The other two modes share one copy between cards, for
a model that does not fit one:

- `--split-mode layer`: each card has some of the layers, in order: as many on
  one as on another where each then keeps 6 GiB free, since a prompt goes at
  the pace of the card with the most, and else as their memory divides them. A
  token passes through the cards one after the other.
- `--split-mode tensor`: every card has a part of each layer, and the cards sum
  their results as they go.

For `hy_v4_flash` on two cards `tensor` decodes a token in 13 ms where `layer`
takes 20, and `layer` reads a long prompt about a sixth faster
([BENCHMARKS.md](BENCHMARKS.md#hy41-flash-hy_v4_flash)): `tensor`, unless the
answers are short and the prompts long and new. For `nemochonk` it is the same
choice: `tensor` writes 16 to 28% faster for one sequence and 26 to 45% for
several, `layer` reads a long prompt 16 to 21% faster and has room for twice
the context ([MODEL.md](MODEL.md#q4_k_m-over-two-cards)).

The names are llama.cpp's. **A model has to be written for a mode.**
`hy_v4_flash` and `nemochonk` are, for both, on CUDA; `nemochonk`'s `tensor`
is over two cards exactly. Every other model takes `none` alone, and preflight
refuses the others by name, listing the models that do take them.

`--split-cards N` sets how many cards share a copy; without it, all of them do.
With more cards than that there are more copies, each a worker by itself: four
cards and `--split-cards 2` are two workers of two cards. Cards are taken in
the order `CUDA_VISIBLE_DEVICES` gives them, so list a pair joined by NVLink
together. Cards left over are not used, with a warning.

Preflight reports a budget for each card. Cards that share a copy have one
context, so where the fullest of them has no room for `--ctx-size` the context
is cut for all of them, or, if no other worker holds it whole, startup fails.
Where a model fits no card whole and could be split, the failure names the
modes that would hold it on the cards there are.

`--cache-vram` is each card's memory here as well. Every card keeps its own
part of each checkpoint, so the card with the largest part decides how many
there are: two cards with half the layers each hold twice as many as one
would. In host memory (`--cache-ram`) the parts add up to one checkpoint
under `layer`, and are a copy a card under `tensor`. It is page-locked there
and so taken whole at startup, for a copy to ordinary memory would hold up
every card behind it.

## Validation happens at preflight, not at first request

The values feed the same constructors the preflight checks, so an invalid
combination fails at startup with a message naming the rule it broke, and the
server never comes up. In particular:

- `--token-budget` at or below `block_size + max_concurrent_decodes` is
  rejected by `SchedulerConfig` — at budget == block size a single decoding
  request starves prefill admission and execution serializes to batch 1. This
  is design rule 3 in [AGENTS.md](../AGENTS.md).
- A configuration whose VRAM budget (weights + KV for `--ctx-size` +
  activations) exceeds every card's measured memory fails preflight with the
  computed shortfall.
- `--watermark` outside `[0, 1)` is rejected by `SchedulerConfig`.
- A draft count high enough that a full house of decodes leaves less than one
  block for prefill is rejected. `SchedulerConfig` charges one token per
  decode, which is only true with drafting off, so this is design rule 3's
  arithmetic re-run against the draft count you actually asked for:

  ```
  scheduler        FAIL — 3 decodes drafting 1500 tokens each consume 4503
                   of a 4096 token budget, leaving less than one 256-token
                   block for prefill
  ```
- `--spec-ngram-size-min`/`--spec-ngram-size-max` that do not satisfy `0 < min <= max`,
  or a `max` at least as long as `--ctx-size`, are rejected by name.
- `--spec-type draft-mtp` with `--spec-draft-n-max 0` is rejected by name
  (drafting nothing is `--spec-type none`).
- `--cache-ram` with an unrecognised unit is rejected by clap, before
  anything starts.

`--cache-ram` is the one that cannot fail: every value it accepts is
servable, so an unhelpfully small one is a preflight *warning* rather than an
error. Read those warnings — `0 intervals` is a working server with
the prefix cache switched off, and nothing later will remind you.

## `--log-level`

```
--log-level <info|debug|trace>    console verbosity (default: info)
```

This flag is deliberately *not* parsed by clap. `llmcuda_log::init_from_args`
strips it from the argument list before clap runs, so every binary in the
workspace — the server, `gguf-info`, the bench tools — parses it identically.
It still appears at the bottom of `--help`.

Interaction with `RUST_LOG`: with no `--log-level` given, `RUST_LOG` (if set)
controls the filter; an explicit `--log-level` wins outright and a warning
says `RUST_LOG` was ignored. Levels and their meaning are documented in
[CONTRIBUTING.md](../CONTRIBUTING.md#console-output).

## What is not configurable

The KV cache element size (f16, matching the baseline's `-ctk f16 -ctv f16`)
and the weights size used by the VRAM budget are constants in
`crates/llmcuda-server/src/main.rs`. The cache geometry — attention block size,
GDN retention interval — comes from `CacheConfig::with_defaults`; exposing
those as flags would invite exactly the misconfigurations design rules 1 and 2
exist to prevent, so they stay out of the CLI until there is a reason.

That is a real restriction and worth naming: `--cache-ram` sizes *how many*
snapshots are kept, not *how far apart* they are taken. Retention granularity
is `R = 2048` tokens, so a prefix match is always truncated down to a multiple
of it, and no amount of RAM changes that. Rule 2 is why: snapshotting at every
block boundary once consumed ~80% of the pool and collapsed hit rate.

The admission queue depth (`max_waiting_requests`, four times
`--slots-per-worker`) is also derived rather than exposed. It would be a
reasonable flag; nothing needed it yet.
