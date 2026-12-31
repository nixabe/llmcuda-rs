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

One worker per GPU, each holding a complete copy of the model; the drawing is
the target host, with three. Workers never touch each other's device memory: no
P2P, no NCCL, and between workers nothing crosses PCIe on the decode path.

That is `--split-mode none`, the default. A worker may also be **several
cards with one copy between them**, for a model that supports it, which today
is `hy_v4_flash` alone: see
[One model on several cards](#one-model-on-several-cards). Between *workers*
all of the above still holds. Inside such a worker it does not: its cards
write to each other's memory on every step.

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

Everything else is a performance bet. Two of the original ones, fused MoE
dispatch and graph capture, turned out to be **already implemented in
llama.cpp**, so they are the bar rather than the advantage. What each bet
measured is in [BENCHMARKS.md](BENCHMARKS.md).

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
| `llmcuda-backend` | The device contract: device, stream, allocation, kernel launch, graph capture, library GEMM, collectives; conformance checks | Any driver |
| `llmcuda-cuda` | Driver API, NVRTC, graphs, capability gate; the contract's CUDA implementation; teams of cards and their collectives | Layers and experts |
| `llmcuda-hip` | HIP runtime, comgr compilation, the kernel dialect header; the contract's HIP implementation; the kernel sets of the models that run there | Layers and experts |
| `llmcuda-engine` | Worker lifecycle, router, orchestration | HTTP |
| `llmcuda-server` | HTTP surface, admission queue | Everything below the engine |
| `llmcuda-log` | `tracing` setup, `--log-level` parsing, output format | Every other crate |
| `llmcuda-monitor` | What the host's processor, memory and GPUs are doing | Every other crate |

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

- a context and a small set of streams,
- the full model weights,
- its sequences' caches: for the Qwen3.6 family a two-group paged pool
  ([CACHE.md](CACHE.md)), for the others the model's own,
- for the Qwen3.6 family, a captured decode graph,
- a chunked-prefill scheduler ([SCHEDULER.md](SCHEDULER.md)).

Any request that fits a worker can go to it; the router's job is only to pick
the one that will answer soonest.

### One model on several cards

`--split-mode` says how the model lies on a worker's cards, and `--split-cards`
how many those are ([CLI.md](CLI.md#one-model-on-several-cards)):

| Mode | Each card has | They exchange |
| --- | --- | --- |
| `none` | the whole model, and is a worker by itself | nothing |
| `layer` | some of the layers, one after the other | the hidden state, card to card |
| `tensor` | a part of every layer | sums of what each made of a layer |

Which modes a model takes on a backend is `llmcuda_model::Features::split`. A
model that names none is refused the option at preflight, and so is every
model on HIP. What the exchanges cost by themselves is in
[BENCHMARKS.md](BENCHMARKS.md#cards-that-share-a-model-meet-on-the-device).

Above the worker nothing changes. It has one scheduler, one set of slots and
one place in the router, and `Devices`, its ordered list of cards, where
others have one. Its context is what the fullest of its cards holds
(`ModelSpec::plan_cards` gives a budget for each).

Below, the runtime of `hy_v4_flash` has a `Team` (`llmcuda-cuda::comm`): a
thread for each card, with its own context and stream, all running the same
code on their own part. One thread does not drive two cards that work on a
layer together, because submitting launches is a good part of a decode step
and they would wait for it in turn. In that code a rank asks
its `Comm` for `llmcuda_backend::Collective`'s operations, and for a model on
one card those do nothing, so its forward is written once.

An operation is one kernel, which sends this card's part to the others'
mailboxes and waits on the device for theirs. The host threads never wait for
each other. A mailbox is memory of the card that reads it where the other can
write there, over NVLink or PCIe, and page-locked host memory where it cannot;
the kernels are the same. Every rank adds the terms of a sum in one order, so
what is computed from it on each card is the same to the bit. A rank whose job
fails sets a word that every waiting kernel reads, so the others stop too, and
the first error is the one reported.

**One thread drives the cards of `nemochonk`** (`nemochonk/cuda/cards.rs`),
in either split. Each card has a pass and its part of a sequence's state, as
the only card of an unsplit model has.

Split by layer, the cards take turns at a pass, so what is submitted to the
second is submitted while the first computes. Between two of them is a `Link`
(`llmcuda-cuda::comm::link`), an inbox on the second card's memory. The first
copies its hidden states there on its own stream, over NVLink or PCIe or by way
of the host, the second waits for that on its own, and an event each way keeps
them in order.

**A prompt goes through a layer split as a pipeline**, a piece on every card
at once, if nothing on the way makes the host wait for one. The device thread
gives the runtime its next prompt step while the last ones are unfinished, up
to `ModelRuntime::steps_ahead` (one a card and one more), and waits for the
oldest. A step that decodes is not given out ahead: what is before it is
waited for first and left out of its time, or the pace that `--max-step-ms`
sets would be learned from the wrong steps. The runtime must not wait either,
so its checkpoints in host memory are page-locked, and so are the embeddings
of a prompt on their way to a card: a copy to or from ordinary memory
waits for all its card was given before, and one after every step made the
cards take turns
([BENCHMARKS.md](BENCHMARKS.md#a-layer-split-is-a-pipeline-while-the-host-waits-for-none-of-it)).
On one card nothing is counted and nothing more is waited for: its next step
could not start sooner.

**A decoded token has no such overlap, so the other card helps with it**
(`nemochonk/cuda/share.rs`). With two cards, and room for it on both, each has
a copy of some of the other's dense matrices: about half the rows of a mixer's
projections, of a dense block and of the head, and the whole MLP that stands
beside a layer's routed experts. In a pass of up to six rows the card whose
layer it is contracts with the first rows and the other with the last, at the
same time. A row of a product is the same sum wherever it is computed, so the
pass has the same bits shared or not, and it is shared whenever the other card
is free. Prompts, caches and checkpoints know nothing of it.

**A layer's routed experts run beside its mixer**, on a second stream of the
card (`device/beside.rs`), with any split and none: both read the streams as
the layer finds them. In a pass of a few rows they begin with the layer. In one
of a prompt's they begin with the recurrent scan, which takes long and uses
little of the card. So their part of a pass's scratch is no other block's.

**Split by tensor, both cards run every layer** (`nemochonk/cuda/halves.rs`),
each with half of the recurrent heads and half the inner width of every
feed-forward block. The streams, the router and the attention layers' caches
are on both. They add up what they made one to three times a layer. Deep into a
sequence each looks through half of the positions that a decoded row may read,
and the lists of what is best there cross the link (`nemo/few.cuh`).

**What two cards exchange within a layer goes inside the kernels**
(`llmcuda-cuda::comm::wire`, `words.cuh`). A launch costs some 3 us whatever it
does, and a decode step split by tensor has 92 exchanges, each of 12 KiB or
less. So the kernel that makes a value writes it to the other card's memory
with the number of its message beside every word, and the kernel that reads it
there waits for that number. Passes of a prompt add up as a `Team`'s do, a run
of rows at a time.

One thread driving both sides has a rule to keep: a card whose last kernel
waits for the other must be given nothing more until the other has been given
what it waits for. A launch can block the thread, when its kernel is loaded for
the first time or the queue is full, and the thread is what the other card is
waiting for. A layer is therefore submitted in parts (`layer.rs`, `Phase`), one
card's and then the other's, each with its waiting kernel last.

### Why decode is one graph replay

This is `qwen35moe`'s runtime, which `qwen35` and `k2-horizon` share.

A decoded token naively costs 1,080 small GEMVs in the MoE blocks alone — nine
active experts × three matrices × forty layers — plus attention, GDN, norms,
and the LM head. That is hundreds of kernel launches per token, on a workload
where each kernel is memory-bound and short.

Capturing the whole decode step and replaying it once per token removes launch
overhead from the critical path, and it is why the MoE indirection tables must
be built **on-device into fixed-size buffers**: anything sized by a host value
makes the graph topology vary between replays, and the capture becomes
worthless.

> This was originally described as the largest single expected win. It is not:
> llama.cpp captures graphs on every decode step too, and on Turing replay
> saves host time rather than wall clock. See
> [BENCHMARKS.md](BENCHMARKS.md#cuda-graph-capture-kept-for-the-host-not-for-throughput).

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
  sequence it still keeps (`qwen4exp`, `muse-glimmer`, `hy_v4_flash`,
  `nemochonk`), or restores from the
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

## Scope

**Nine model architectures**, chosen at startup from the file's own
`general.architecture`. What each takes on each backend is one table in the
code, `llmcuda_model::Features`; this is its outline, and
[MODEL.md](MODEL.md) has the detail.

| Architecture | Model | CUDA | HIP | Resumes a prefix from |
| --- | --- | --- | --- | --- |
| `qwen35moe` | Qwen3.6-35B-A3B | text, images | — | snapshots |
| `qwen35` | Qwen3.8-27B | text, images | — | snapshots |
| `k2-horizon` | K2-Horizon-MoVA-36B-A4B | text | — | snapshots |
| `clef` | Clef-Flash | decisions, over text and images | — | nothing |
| `inkling2_loop` | Inkling 2 Mini | text, images | text, images | snapshots |
| `qwen4exp` | Qwen4-35B-A3B | text, images, video | text, images (not yet run there) | snapshots on CUDA, checkpoints on HIP |
| `muse-glimmer` | Muse Glimmer 1.5 30B | text, images, video | text, images | checkpoints |
| `hy_v4_flash` | Hy4.1-flash | text, images, over several cards | — | checkpoints |
| `nemochonk` | NemoChonk Nano 95B A7B | text, images | — | checkpoints |

*Snapshots* are in host memory and any card of the backend can resume them;
*checkpoints* go with a sequence that stays on its card
([CACHE.md](CACHE.md#a-card-that-still-has-the-sequence)). Where this document
says "forty layers" it means `qwen35moe`, the model the engine is tuned for.

**Images and video are behind `--mmproj`**, the projector file shipped beside
the weights. Each worker runs the model's vision tower on its device, and the
embeddings take the place of the prompt's image tokens. The prefix cache stays
correct under images because blocks are named by the image's content and not by
its pad tokens. Without `--mmproj` nothing of it is allocated, and a request
with an image is refused with a 400. A request may also name an uploaded file
([API.md](API.md#files)) and, with `--media-urls`, a URL
([API.md](API.md#media-by-url)).

A client sends every image of a conversation again with every turn. The server
decodes them several at once, off the threads that serve connections, and
remembers those it has lately seen; the worker has only those encoded that the
request will read, one a step, and remembers the rows
([SCHEDULER.md](SCHEDULER.md#images-go-first-one-a-step)).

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
