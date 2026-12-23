# Architecture

## The shape

```
+-- single process, one address space -------------------------+
|   HTTP / admission queue                                     |
|            |                                                 |
|   cache-aware router  -- the card with the first token       |
|            |             soonest: uncached prompt / measured |
|            |             speed + work ahead + restore        |
|      +-----+-----+                                           |
|      v     v     v                                           |
|   worker0 worker1 worker2   each: own CUDA context, stream,  |
|    GPU 0   GPU 1   GPU 2    two-group paged pool, captured   |
|      |     |     |          graph, chunked-prefill scheduler |
|      +-----+-----+                                           |
|            v                                                 |
|   shared prefix cache -- radix tree in host RAM              |
|   (pinned arena, cross-worker, no serialization)             |
+--------------------------------------------------------------+
```

Three workers, one per GPU, each holding a complete copy of the model. Workers
never touch each other's device memory: no P2P, no NCCL, nothing crosses PCIe
on the decode path.

What makes them one engine lives entirely above the device — one admission
queue, one router, one radix tree.

## Why one process

The obvious alternative is three `llama-server` processes. That is the
baseline, it works, and it is not obviously worse. The difference is the prefix
cache.

Sharing a prefix cache across OS processes was the design that prompted this
project: `--slot-save-path` on tmpfs as an L2 tier behind each process's
private `-cram`. Its risk list ran to six items — silent blob corruption from
parameter drift, weak-hash privacy leakage on a multi-user platform, tmpfs
competing with the page cache, torn reads needing atomic rename, no reaper, and
restore latency blocking sibling slots.

**All six are artifacts of the replicas being separate OS processes.** In one
address space:

| Cross-process problem | In-process resolution |
| --- | --- |
| Blob corruption from parameter drift | No serialization format, so no version to drift |
| Weak-hash collision / privacy leak | No filenames, so no collision surface |
| tmpfs competing with page cache | No tmpfs |
| Torn reads needing atomic rename | Tree mutation behind an `RwLock` |
| No reaper | The arena allocator already owns eviction |
| Restore latency blocking siblings | A device copy on a dedicated low-priority stream |

This is the project's one *architectural* claim, and the only one made without
qualification. It is a structural property, not a measurement — though it is
now supported by one: resubmitting a 25,136-token prompt drops
time-to-first-token from 9.7 s to 0.3 s, a 32× improvement that is currently
confined to a single process.

Everything else is a performance bet, and benchmarking has since resolved two
of them against the project: fused MoE dispatch and graph capture are **already
implemented in llama.cpp**, so they are the bar rather than the advantage. What
remains is the measured 44.5% efficiency of the MoE weight path, and
compile-time specialization on fixed shapes, which is still unmeasured. See
[BENCHMARKS.md](BENCHMARKS.md).

## Crate boundaries

Dependencies point one way. If `llmcuda-cache` needs to know something about
scheduling, the boundary is wrong.

```
llmcuda-gguf ──> llmcuda-model ──┬──> llmcuda-cache ──┐
                           ├──> llmcuda-sched ──┼──> llmcuda-engine ──> llmcuda-server
                           └──> llmcuda-kernels ┘
llmcuda-backend ─┬> llmcuda-cuda ───────────────────┤   (feature `cuda`, default)
                 └> llmcuda-hip ────────────────────┘   (feature `hip`)
```

| Crate | Owns | Deliberately does not know |
| --- | --- | --- |
| `llmcuda-gguf` | Container parsing, tensor layout, mmap | Anything about Qwen |
| `llmcuda-model` | Architecture, VRAM and bandwidth budgets | Anything about devices |
| `llmcuda-cache` | Two-group pager, radix prefix tree | Scheduling policy |
| `llmcuda-sched` | Chunked prefill, admission, preemption | Device memory |
| `llmcuda-kernels` | CPU reference kernels, differential harness | CUDA |
| `llmcuda-backend` | The device contract: device, stream, allocation, kernel launch, graph capture, library GEMM; conformance checks | Any driver |
| `llmcuda-cuda` | Driver API, NVRTC, graphs, capability gate; the contract's CUDA implementation | Layers and experts |
| `llmcuda-hip` | HIP runtime, comgr compilation, the kernel dialect header; the contract's HIP implementation; the `inkling2_loop` kernel sets | Layers and experts |
| `llmcuda-engine` | Worker lifecycle, router, orchestration | HTTP |
| `llmcuda-server` | HTTP surface, admission queue | Everything below the engine |
| `llmcuda-log` | `tracing` setup, `--log-level` parsing, output format | Every other crate |

`llmcuda-backend` states what the engine asks of a device without naming the
driver that answers, and `llmcuda-cuda`'s `backend::Cuda` implements it. The
kernel sets and the engine reach the device through it: allocation, copies,
kernel load and launch, events, graph capture and the library GEMM are calls
on `Cuda`, and `Cuda`'s handles are the driver wrapper's own types, so the
types those calls pass around are unchanged. The contract is checked by
`llmcuda_backend::conformance`, which `llmcuda-cuda` runs on the device in
`tests/backend_conformance.rs`.

A second implementation, `llmcuda-hip`'s `Hip`, answers the same contract
with AMD's HIP runtime and runs the same conformance checks. Which backends a
build holds is a feature each of `llmcuda-engine` and `llmcuda-server`,
`cuda` and `hip`, and the two are independent: either, both (`all`, the
default) or neither. `llmcuda_engine::backends` lists every compiled-in
backend's devices.

One engine serves from either. A kernel set's launcher is one source in both
kernel crates: `llmcuda-hip` supplies types of the CUDA driver's names
(`llmcuda_hip::dev`) and compiles the CUDA crate's launcher files against
them, with its own kernels behind them. The engine's model code imports the
crate of the backend it is for, in a module named after it
(`models/<model>/{cuda,hip}`), and a source both backends run is compiled as
a child of both modules (`llmcuda-engine/src/device/mod.rs`). Above that,
nothing is a backend's: a worker's `DeviceId` names the device, its thread
holds the model as a `ModelRuntime`, and a snapshot's page-locked buffers
are opened by the backend that took them. So a process may have workers on
both; they share an engine, a router and an HTTP surface, and not their
prefixes, which are filed apart by backend.

The server does that by itself (`llmcuda-server/src/startup/fleet.rs`). It
asks every backend whose driver is on the host for its cards, reads the model
as each of them would serve it, and leaves out, saying why, a backend that
does not run the model or one of the options given, a card its kernels do not
run on, and a card the weights do not fit. The cards that remain have a
worker each, with a context of its own: the one asked for, or as much of it
as the card holds where another holds it all. The router sends a request
only where it fits. Which models run on HIP is in
[TOOLCHAIN.md](TOOLCHAIN.md#hip-the-amd-backend).

Four things still talk to the driver directly, each because it is about the
driver rather than through it: the toolchain spike (`llmcuda-cuda::spike`),
which exists to test the wrapper; the low-VRAM weight slab in
`llmcuda_engine::models::qwen35moe::weights`, which is host memory mapped into the device's
address space; `models::k2_horizon::block`'s unpooled staging allocation, which is there to
step around the driver's memory pool; and the vision tower's batched cuBLASLt
calls, whose batching and separate bias operand the contract's GEMM does not
describe. `llmcuda-trt` is TensorRT and is outside the contract altogether.

`llmcuda-log` sits outside the dependency chain above: it is a leaf that anything
may depend on and that depends on nothing in the workspace.

The rule that matters is about *who installs the subscriber*. Binaries call
`llmcuda_log::init_from_args()` exactly once at startup; **library code emits
`tracing` events and never installs a subscriber**, so an embedding process
keeps control of where output goes and a test binary is free to install its
own. No `llmcuda_log` symbol appears outside a `src/bin/`, `examples/` or
`main.rs` file, and `crates_do_not_install_a_subscriber` in `llmcuda-log`'s test
module asserts that by scanning the workspace.

Cargo has no per-target dependency section, so the crates whose *binaries*
need `llmcuda-log` list it as an ordinary dependency even though their libraries
do not use it. That is a manifest limitation, not a layering claim.

The split that earns its keep is `llmcuda-kernels` knowing nothing about CUDA.
Reference implementations are the oracle for every GPU kernel, and they must be
runnable and debuggable on a machine with no GPU. See [TESTING.md](TESTING.md).

## What a model brings

Shared code — the engine, the router, the scheduler, the workers and the
server — knows no model by name. A model is a folder under
`llmcuda-engine/src/models/`, called after the `general.architecture` it
serves, and meets the rest at five traits, each called once a step at most:

| Trait | Answers | Where |
| --- | --- | --- |
| `ModelSpec` | What the model takes and does on each backend, the memory it needs, how to load it | `models/spec.rs`, listed in `models/mod.rs` |
| `ModelRuntime` | Admit, step and drop the sequences of one card | `serving/model_runtime.rs` |
| `PrefixCache` | Which kept sequence or checkpoint a prompt can go on from | `cache/mod.rs` |
| `SequenceSave` | Copy a sequence's state out and back | `cache/mod.rs` |
| `Drafter` | Propose tokens, and take in the rows that stood | `drafting/drafter.rs` |

A new model is therefore its settings and features in `llmcuda-model`, a
folder with a `spec.rs` and a runtime for each backend it runs on, and a line
in the registry. A model close to one already served names that one's runtime
instead of having its own, as `qwen35`, `k2_horizon` and `clef` do
`qwen35moe`'s. A model on both backends has a `cuda` and a `hip` module with
one API, and its serving code is written once against that.

A drafted step is `Drafter::propose`, one pass of the trunk over the proposed
window, `rows_kept` for how many of its rows stand, and `Drafter::keep` with
those. The four trained drafters differ in what they keep of a sequence and
in what they read of a pass, which are the trait's associated types.

## The worker

Each worker owns one GPU and, on it:

- a CUDA context and a small set of streams,
- the full model weights in Q6_K (~29.6 GiB),
- a two-group paged cache pool ([CACHE.md](CACHE.md)),
- a captured decode graph,
- a chunked-prefill scheduler ([SCHEDULER.md](SCHEDULER.md)).

Any request that fits a worker can go to it; the router's job is only to pick
the one that will answer soonest.

### Why decode is one graph replay

A decoded token naively costs 1,080 small GEMVs in the MoE blocks alone — nine
active experts × three matrices × forty layers — plus attention, GDN, norms,
and the LM head. That is hundreds of kernel launches per token, on a workload
where each kernel is memory-bound and short.

Capturing the whole decode step and replaying it once per token removes launch
overhead from the critical path, and it is why the MoE indirection tables must
be built **on-device into fixed-size buffers**: anything sized by a host value
makes the graph topology vary between replays, and the capture becomes
worthless.

> This was originally described as the largest single expected win.
> Benchmarking showed **llama.cpp already captures graphs on every decode
> step** — server logs report `graphs reused = 1195` over a 1,200-token
> generation — and already fuses MoE dispatch. Graph capture is therefore the
> bar to clear, not an advantage to claim. The measured headroom is elsewhere:
> the MoE weight path runs at 44.5% of peak bandwidth against flash attention's
> ~80%. See [BENCHMARKS.md](BENCHMARKS.md).

The technique is to gate work on a `valid_tokens` scalar held in device memory,
so the topology stays static while routing content varies freely. See
[KERNELS.md](KERNELS.md).

Graph capture also imposes a constraint the safe Rust wrapper does not survive
— see [TOOLCHAIN.md](TOOLCHAIN.md#the-event-tracking-constraint).

## The router

A request goes to the worker expected to have its first token soonest
(`serving/router.rs`). The estimate for each
([`llmcuda-sched`'s `Outlook`](../crates/llmcuda-sched/src/outlook.rs)) is the
sum of

- **the part of the prompt it would compute**, at the speed its card has been
  computing prompts. What it need not compute it either has itself, in a
  sequence it still keeps (`qwen4exp`, `muse-glimmer`), or restores from the
  tree every card of its backend shares; the runtime of a model says which
  through `PrefixCache`, and the router asks no model by name;
- **the work already there**: the prompts it is loading, each for no more than
  an equal part, since a step is shared; and the slower pace of a prompt
  beside sessions that are generating ([SCHEDULER.md](SCHEDULER.md#the-step-limit));
- **a restore** from shared memory, at what restores have been taking;
- **the wait for a slot** where it has none free, from how much of a typical
  answer its sessions still have to generate.

Speeds are measured as the server runs and are averaged over the cards of one
kind, by product name: a slower card beside a faster one is sent less, and
what one of two alike happened to run last is not taken for a difference
between them.

A worker without a free slot or the cache space is passed over while another
has both. Estimates within a twentieth of the best, or 30 ms, count as equal,
and the worker with fewer requests is chosen among them, then the one with
more of the prompt on its card already. So a conversation
returns to the card that holds it, unless that card is busy for longer than
another would take to compute the prompt again; and requests that share a
prefix every card can restore spread over the cards. The choice is logged at
`INFO`, with each card's part in it:

```
request 7 goes to worker1 (cuda device 1): worker0 holds none, 9.80 s; worker1 holds 30720 of 31002, 0.31 s
```

**The router reads boards, not workers.** A worker is held for the whole of a
GPU step. Each leaves its state on a board after every step
(`serving/board.rs`), with an index of the sequences its card keeps, and the
router decides from those; only the admission that follows waits for the
chosen card. A request that has been routed and not yet admitted is on the
board already, so requests that arrive together see each other.

**Pinned system prefix.** The platform's system prompt is prefilled once per
worker at boot into an eviction-exempt slot. Three prefills at startup, zero at
steady state.

## Scope

**Two model architectures.** The engine serves `qwen35moe`
(Qwen3.6-35B-A3B) and `qwen35` (Qwen3.8-27B), chosen at startup from the
file's own `general.architecture`. They share the hybrid
Gated-DeltaNet/Gated-Attention layer pattern, the tokenizer, the two-group
cache geometry and the vision tower; they differ in the feed-forward block —
routed 256-expert MoE against one dense SwiGLU MLP — and in every width. See
[MODEL.md](MODEL.md). Everything in this document that says "40 layers" or
"2048 wide" is describing the routed model; the shape of the engine is the
same either way.

**Text, and images behind `--mmproj`.** The model's vision tower (the
`mmproj-F16.gguf` shipped beside the weights) is implemented: a SigLIP
encoder plus merger runs per worker on the device, image embeddings are
injected over the `<|image_pad|>` positions after the token embedding, and
attention layers switch to interleaved M-RoPE on image-bearing chunks. The
prefix cache stays correct under images by substituting per-slot content-hash
lanes for pad tokens when naming blocks. All of it is opt-in: without
`--mmproj` nothing vision-related is allocated, decode graphs capture the
scalar-rope path unchanged, and image requests are refused with a 400.

Video stays out of scope, and so does fetching remote image URLs.

## Reading order

0. [BENCHMARKS.md](BENCHMARKS.md) — what the baseline actually achieves
1. [MODEL.md](MODEL.md) — what the architecture costs, and why decode is
   KV-bound at long context
2. [CACHE.md](CACHE.md) — the two-group pager and prefix sharing
3. [SCHEDULER.md](SCHEDULER.md) — chunked prefill and admission
4. [KERNELS.md](KERNELS.md) — what has to be written, and in what order
5. [TESTING.md](TESTING.md) — how any of it is known to be correct

## MCP serving layer

`llmcuda-mcp` owns session-scoped MCP connections, bounded discovery, tool routing,
and execution. It depends on neither the engine nor the cache. `llmcuda-server`
adds authenticated session/tool endpoints and an opt-in Responses loop above
normal generation. Each model turn releases its inference request before tool
execution. See [MCP.md](MCP.md) for lifecycle, limits, and verification.
