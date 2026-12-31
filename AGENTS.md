# AGENTS.md

Operating instructions for AI agents working in this repository. Humans should
read [CONTRIBUTING.md](CONTRIBUTING.md) instead; it covers the same ground with
less prescription.

## What this project is

`llmcuda-rs` is a single-process, three-worker CUDA inference engine for
`Qwen3.6-35B-A3B` on 3× Quadro RTX 8000 (sm_75, 48 GB, 672 GB/s each).

It is not CUDA-only. A second device backend, HIP (ROCm), runs on AMD
hardware — one Radeon RX 9070 (`gfx1201`, 16 GiB) — and serves
`inkling2_loop` there, and `qwen4exp` (Qwen4-35B-A3B at a 2-bit quant) and
`muse-glimmer` (Muse Glimmer 1.5 30B at a 3-bit quant) on forwards of their
own; no other Qwen architecture runs on it. CUDA is still the
target every rule and number below is about. See "Device backends are
features" under the crate map.

It also serves `Qwen3.8-27B`, the dense sibling — same hybrid layer pattern,
one SwiGLU MLP per layer instead of a 256-expert mixture, every width
different. The architecture is chosen from the file's own
`general.architecture` (`qwen35moe` or `qwen35`); there is no default and no
inference from tensor shapes. **Qwen3.6-35B-A3B remains the target**: the
standing in `docs/BENCHMARKS.md`, every kernel-level measurement, and the
`forward_pass` golden are all about it, and a change that helps the dense
model at its expense is a regression. `docs/MODEL.md` has the delta.

Nine architectures are served in all; `llmcuda_model::ARCHITECTURES` is the
list and `Features` says what each takes on each backend. Besides those above
they are `k2-horizon`, `clef` (a decision model, not chat) and two large
low-bit mixtures, on CUDA alone: `hy_v4_flash` (Hy4.1-flash, split over
several cards by tensor or by layer, with a 33 GiB n-gram table in host
memory) and `nemochonk` (NemoChonk Nano 95B A7B, on one card, split by layer
over several or by tensor over two). Those two have forwards of their own and
share kernels with others: `moe_low` is both's, and `hgemm` most models'. Test
a change to a shared kernel on every model that runs it.

Its one *structural* advantage over running three `llama-server` processes is
that the prefix cache lives in one address space. Every other claim — fused MoE
dispatch, CUDA graph capture, compile-time shape specialization — is a
performance bet whose size is unknown until measured. Do not write documentation,
commit messages, or comments that assert those wins as fact.

## Current standing — read this before trusting any number you find

The head-to-head against llama.cpp moves, and every stale copy of it in these
documents has misled someone. The current numbers live in **"Current standing"
at the top of [docs/BENCHMARKS.md](docs/BENCHMARKS.md)**, and that section is
the only place they belong — do not restate a ratio anywhere else without a
link to it.

The standing is no longer that every cell is clear. Against llama.cpp's
current head the 2K prefill and 2K decode margins are both thin;
the other cells have only been measured against a build that predates
llama.cpp's fused MoE and GDN work, and are unknown until re-measured. Treat
thin margins as parity you have to keep, not as headroom, and an unmeasured
cell as unmeasured.

**BENCHMARKS.md records the latest state only.** The "Current standing" table
holds the current numbers and nothing else: when a measurement supersedes a
cell, replace the cell — never append a dated note, a before/after delta, or
any "improved from X" narrative to the standing section. The change story
(what moved, from what, measured how) belongs in the commit message; the
durable reasoning belongs in WHY, and measured rejections in WHY NOT. Those
two lists are the only parts of the file that accumulate.

Two standing corrections to older text you may encounter below or elsewhere:

- **CUDA graph capture is not "the largest expected win".** It was measured:
  ~0.4% at prefill shape, and bounded above by 5.8% on a decode step. The
  design rules that keep the engine graph-capturable stay, because they cost
  nothing — but do not rank work by that old claim.
- **Compare against llama.cpp's best settings, not its defaults.** Its prefill
  wants `-ub 4096` at depth (its default `-ub 512` is ~40% slower at 8K+), and
  its decode wants `-fa 1` and backend sampling. A ratio measured against its
  defaults is not a result; this mistake was made three times before it was
  named in BENCHMARKS.md ("The baseline was llama.cpp's default, not its
  best").

## Non-negotiable design rules

These encode failure modes that were paid for in someone else's production
system. Each one has a regression test. Do not relax them to make a test pass.

1. **Never unify page geometry across cache groups.** Attention blocks are
   ~32 KiB; a Gated DeltaNet state block is ~1.1 MiB — about 35×. Padding every
   group to the max produced ~7× KV capacity misreporting upstream. Allocate at
   natural per-group page sizes and report capacity per group.
   Enforced by `llmcuda-cache`.

2. **GDN snapshot retention interval `R` is independent of attention block
   size.** Snapshotting recurrent state at every block boundary let snapshots
   consume ~80% of the pool, collapsing prefix hit rate ~85% → ~75% and
   tripling p99. `R` defaults to 2048 tokens against a 256-token attention
   block. Enforced by `llmcuda-cache`.

3. **Per-step token budget must exceed `block_size + max_concurrent_decodes`.**
   At budget == block size, a single decoding request starves prefill admission
   and execution serializes to batch 1 (~7× throughput loss). This is asserted
   at startup, not documented and hoped for. Enforced by `llmcuda-sched`.

4. **Admission checks the full sequence length, not the first chunk.** Chunked
   prefill splits compute, not memory. A 32K request reserves 32K of KV for its
   whole life. Enforced by `llmcuda-sched`.

5. **MoE indirection tables are built on-device into fixed-size buffers.**
   Anything sized by a host-side value breaks CUDA graph capture. Capture has
   since been *measured* at near-zero value for today's shapes (see
   [docs/BENCHMARKS.md](docs/BENCHMARKS.md)) — the rule stays anyway, because
   device-side gating on a `valid_tokens` scalar costs nothing now and reverting
   it would foreclose capture later. Fix grids by packing to a device-side live
   count, not by host-sized launches.

6. **No allocation on the hot path.** Pinned arenas are pre-allocated at
   startup. Three workers contending on the host allocator produce latency
   spikes that read like GPU stalls and cost days to diagnose.

## Correctness before speed

Numerics drift is the highest-likelihood risk in this project: the engine stays
fluent while getting quietly worse, and no benchmark catches it.

Every kernel ships with a CPU reference implementation in `llmcuda-kernels` and a
differential test against it. Thresholds are per-tensor max-abs and cosine
similarity, not eyeball comparison of generated text. See
[docs/TESTING.md](docs/TESTING.md).

A kernel without a passing differential test is not done, regardless of how fast
it runs.

## Crate map

| Crate | Owns | Depends on |
| --- | --- | --- |
| `llmcuda-gguf` | GGUF container parsing, tensor layout, mmap | — |
| `llmcuda-model` | Qwen3.6 config, VRAM and bandwidth budgets | `llmcuda-gguf` |
| `llmcuda-cache` | Two-group pager, radix prefix tree, snapshot retention | `llmcuda-model` |
| `llmcuda-sched` | Chunked prefill, decode priority, admission control | `llmcuda-model`, `llmcuda-cache` |
| `llmcuda-kernels` | CPU reference kernels, differential harness | `llmcuda-gguf`, `llmcuda-model` |
| `llmcuda-grammar` | Tool-call grammar, vocabulary mask for constrained decoding | — |
| `llmcuda-backend` | The device backend contract (device, stream, alloc, kernel launch, graph capture, library GEMM, collectives) and its conformance checks | — |
| `llmcuda-cuda` | Driver API, streams, graphs, device probe; the CUDA implementation of the backend contract; teams of cards that share one model (`comm`) | `llmcuda-backend` |
| `llmcuda-hip` | HIP runtime, comgr compilation, kernel dialect header; the HIP implementation of the backend contract, the `inkling2_loop` kernel sets on it, the ggml-format products (`gq`) `qwen4exp` and `muse-glimmer` run on, and `muse-glimmer`'s attention and row kernels (`gq::GqMuse`) and vision tower kernels (`gq::GqMuseVision`) | `llmcuda-backend` |
| `llmcuda-engine` | Worker, cache-aware router, orchestration; the models, a folder each | all of the above |
| `llmcuda-server` | HTTP surface, admission queue; its command line (`cli`, feature `cli`) for programs that launch it | `llmcuda-engine`, `llmcuda-monitor` |
| `llmcuda-log` | `tracing` setup, `--log-level`, output format | — |
| `llmcuda-monitor` | What the host is doing: processor, memory, GPUs (NVML, Windows counters, amdgpu sysfs), one process. For `/v1/status` and the GUI's monitor | — |
| `llmcuda-gui` | Desktop launcher and monitor (GPUI): runs the server binary as a child process, form built from `llmcuda_server::cli`. Outside `default-members` | `llmcuda-server` (library, `cli` only), `llmcuda-monitor`, `llmcuda-gguf`, `llmcuda-model` |

Dependencies point one way only. If you need `llmcuda-cache` to know something
about scheduling, the abstraction is wrong — fix the boundary, do not add the
edge.

### Device backends are features

`llmcuda-engine` and `llmcuda-server` take one feature a backend, `cuda` and
`hip`, and `all`, the default, is both. They are independent — either, both
or neither. Which cards a build finds is asked when it runs, never when it
is built.

- **A backend is a choice per worker.** The server starts a worker on every
  card whose backend runs the model, each sized for its own card
  (`startup/fleet.rs`), or on one backend's with `--backend`. A worker's
  `DeviceId` says which it is on, and nothing above the device thread asks:
  it holds the model through `ModelRuntime`. Workers of the two backends do
  not share prefixes.
- **A worker is one card, or several that share one copy of the model**
  (`--split-mode`, CUDA only, and only for a model whose `Features::split`
  says so). `Devices` lists them. Code above the runtime must not assume one;
  a runtime that does is never given more. "Nothing crosses PCIe on the decode
  path" is a rule between workers, not between the cards of one.
- **A model has a module a backend**: `models/<model>/{cuda,hip}`, each
  importing its own kernel crate by its own name. A source both backends
  run — all of `inkling2_loop`, the serving runtimes of `muse-glimmer` and
  `qwen4exp`, the Qwen vision tower — is compiled as a child of both, and
  takes `Device`, `Buffer`, `Stream` and `kernels` from `super::device`; see
  `llmcuda-engine/src/device/mod.rs`. So a CUDA-only type in such a file
  breaks HIP, and only a build with `hip` says so.
- **What runs on HIP is narrow, and say so exactly.** On one Radeon RX 9070:
  `inkling2_loop` with its DSpark drafter and its vision tower; `qwen4exp`,
  a forward of its own over llama.cpp-format weights
  (`models/qwen4exp/hip`), not the CUDA one beside it; and `muse-glimmer`
  the same way (`models/muse_glimmer/hip`), with its DFlash2 drafter and its
  vision tower. No other Qwen architecture runs there. Status and what was
  verified are in
  [docs/TOOLCHAIN.md](docs/TOOLCHAIN.md#hip-the-amd-backend). A change that
  helps HIP at CUDA's expense is a regression.
- **A launcher under `llmcuda-cuda/src/kernels` may be compiled twice.** The
  ones `llmcuda-hip` includes by path take their backend and handle types
  from `crate::dev` and their source through `crate::dev::source`. Keep it
  that way when editing one, and build `-p llmcuda-hip` after: a CUDA-only
  type in such a file breaks the other backend silently.
- **A change to either manifest, or to what the engine's `lib.rs` exports,
  must be clean under all four combinations**, not just the default — the
  gating is attributes and `required-features`, and it rots silently:

  ```
  cargo clippy -p llmcuda-engine -p llmcuda-server --all-targets
  cargo clippy -p llmcuda-engine -p llmcuda-server --all-targets --no-default-features --features cuda
  cargo clippy -p llmcuda-engine -p llmcuda-server --all-targets --no-default-features --features hip
  cargo clippy -p llmcuda-engine -p llmcuda-server --all-targets --no-default-features
  ```

  A new engine integration test or binary gets a manifest entry with the
  backend it drives as `required-features`; one for whichever backend is
  there is a source under `both/`, as its neighbours are.
- **Code that can be written against `B: Backend` should be.** That is how
  the gap closes; `llmcuda_engine::backends` is the first of it.

## Where the answers live

Do not design from first principles. Two upstream projects have already made
the mistakes in this exact architecture class.

- **llama.cpp** (`/home/nixabe/llama.cpp`) is the source for anything that must
  run on sm_75. It is the only one validated on Turing. Relevant:
  `ggml/src/ggml-cuda/gated_delta_net.cu`, `fattn-mma-f16.cuh` (the path this
  model's head_dim 256 actually takes on Turing — an older note here pointed at
  `fattn-tile.cu`/`fattn-vec.cuh`, which was wrong for this geometry),
  `dequantize.cuh`, `vecdotq.cuh`, `mmvq.cu`, `src/llama-memory-recurrent.cpp`.
- **vLLM** (`/home/nixabe/vllm`) is the source for everything above the kernel:
  dispatch strategy, cache group structure, scheduling policy, admission
  control. Relevant: `vllm/model_executor/layers/fused_moe/fused_moe.py`,
  `vllm/v1/core/kv_cache_utils.py`, `vllm/v1/core/sched/scheduler.py`, and
  `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` for how
  per-sequence recurrent state is indexed by a device-side index tensor.
- **exllamav3** (`/home/nixabe/exllamav3`) is a third reference for
  quantized-kernel and attention tricks; check it before concluding an idea is
  novel.

**Port algorithms, not kernels.** vLLM's grouped-GEMM paths assume fp8 or bf16
and Ampere-or-later features. Reimplement its *indexing strategy* against
llama.cpp's Turing-proven primitives.

Turing has no `cp.async`. Double-buffering is by hand — and it has mattered:
software-pipelined prefetch was worth 12% on prefill attention. "This workload
is bandwidth-bound" is true of decode's weight path and nothing else; prefill
attention is on the tensor cores and traffic/issue-bound, decode attention is
bound by its softmax rather than its loads (a calibration kernel with the
identical grid and loads reaches 90% of streaming roofline), and the decode
MoE GEMVs are bound by the integer pipe unpacking Q6_K. Establish which bound
you are under before optimizing — BENCHMARKS.md's WHY NOT list records several
optimizations that were correct for the wrong bound and measured slower.

## Working rules

- **Rust 2024 edition.** Nightly is pinned in `rust-toolchain.toml`.
- **[Conventional Commits](https://www.conventionalcommits.org/), scoped to
  the crate, one logical change per commit:**

  ```
  feat(llmcuda-cache): add two-group pager with per-group page geometry
  fix(llmcuda-sched): reject token budget <= block size at construction
  docs: document snapshot retention interval rationale
  test(llmcuda-kernels): add cosine threshold for chunked delta rule
  perf(llmcuda-cuda): hoist shared expert out of the routed path
  ```

  A commit should build and pass tests on its own. The commit message body is
  where the blow-by-blow lives, so it carries the numbers and the method;
  BENCHMARKS.md carries only what outlives the change. Negative results get
  commits too. When you port something, cite the source in the commit
  message — file and function, not just project name; upstream paths drift.
  (A stretch of recent history used sentence-style subjects; that experiment
  is over and survives only in those log entries.)
- **Never commit local design drafts.** Keep them ignored; settled content
  belongs in `docs/`.
- **Never commit model weights**, captured goldens, or benchmark output.
- `cargo fmt --all` and `cargo clippy --workspace --all-targets` must be clean
  before you commit.
- `cargo test --workspace` must pass before you commit.
- **Keep source files under 500 lines of code, and never over 800 without
  saying why.** Tests do not count. `tools/check_file_sizes.sh`, which CI runs,
  lists the files over the limit; a file that must stay whole says so in a
  comment that starts `Over 800 lines:`.
- **Run tests in release builds only** (`cargo test --workspace --release`) — a debug-build test run is not a signal.
- **Never `println!` outside a test.** Binaries and examples log through
  `tracing`; libraries emit events and never install a subscriber. Tool
  output — tables, results — is `info!`, because `INFO` is the level that
  means "appears by default". `llmcuda-log`'s `tests/layering.rs` scans the
  workspace and fails the build otherwise. Levels are documented in
  [CONTRIBUTING.md](CONTRIBUTING.md#console-output).
- **Before delegating, read [.t3/instructions.md](.t3/instructions.md).** It
  sets the per-model concurrency caps and provider routing rules for
  `delegate_task` and for creating sub-agent threads.

## How to measure

The project's measurement discipline is what has kept it honest; follow it.

- **Kernel-level first.** `bench_attention` (~6 s per A/B) exists because
  whole-forward A/Bs are so expensive that the honest response to a small
  change was to not measure it. Prefer the narrow bench, then confirm
  end-to-end: `bench_forward` (chunked prefill via `LLMCUDA_BENCH_CHUNK`),
  `bench_decode`, `bench_decode_batch`, `bench_dense_ffn` (the `qwen35` FFN
  alone, and it prints the card's measured streaming ceiling), `bench_moe`,
  `bench_mma`, `bench_vision` (an image encoder alone), `profile_forward`. **A
  narrow bench that wins is a candidate, not a result** — confirm it in the
  model, because the two disagree about cache state and at least one change has
  won every interleaved pair of the former while losing the latter.
- **Interleaved A/B pairs**, at least three, spreads reported. A single pair
  proves nothing on this host; run-to-run drift has eaten 10%+ "wins" before.
- **CUDA events, not `Instant`**, for anything inside a pass. Host clocks
  measure enqueue latency.
- **`ncu` does not work on this host** (`ERR_NVGPUCTRPERM`). The working
  substitutes are `nsys`, `cuobjdump -sass` on the cubin, roofline arithmetic
  from the GGUF tensor directory, and ablation. Do not burn time re-trying
  `ncu`.
- **Pin a GPU and check it is idle.** Three cards; sibling agents may be
  benchmarking. `nvidia-smi` first, then `CUDA_VISIBLE_DEVICES=<n>` on every
  run.
- **Record rejects with their numbers** in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)'s
  **WHY NOT** section, in its voice, one row with the mechanism. A rejected
  attempt that is not written down will be re-attempted by the next agent;
  those tables have already prevented repeat work several times.
- **BENCHMARKS.md is not a journal.** It carries the current standing, the
  method, and the two durable lists — why the engine is shaped as it is, and
  what was measured and rejected. When a new measurement supersedes an old
  number, **replace it**; when a change lands, fold its *mechanism* into WHY
  rather than appending a dated section. The blow-by-blow belongs in commit
  messages, which is what `git log` is for.

## Reporting results honestly

Overstated progress reports are actively harmful — they erode the only signal
that says whether the remaining gaps are closing. Two of this project's three
original performance bets turned out to be things the baseline already did;
that was only discovered because measurements were reported against the
baseline's best configuration rather than around it.

- Do not describe a component as working because it compiles.
- Do not describe a kernel as correct because it produced plausible text.
- If you did not run it on the GPU, say that you did not run it on the GPU.
- If a test is skipped because no device is present, say it was skipped. A
  skipped test is not a passing test.

State what you measured, on what input, and what you did not check.
