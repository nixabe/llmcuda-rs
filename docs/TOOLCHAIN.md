# Toolchain

**Decision: `cudarc` 0.19 + NVRTC, with CUDA C++ kernel sources compiled at
load time.**

This resolves milestone 00. The evidence below was produced by
`cargo run -p llmcuda-cuda --bin probe` on the target host, and the same checks
run as a test (`spike::tests::milestone_00_gating_spike`), skipping loudly
when no device is present.

## The choice

The design plan offered two options.

| Option | For | Against |
| --- | --- | --- |
| `cudarc` + CUDA C++ via NVRTC | Stable on sm_75; JIT specialization at load; inline PTX always available | Two languages; kernel code outside Rust's type system |
| NVIDIA `cuda-oxide` | Single-source Rust; compile-time kernel policies; monomorphization; PTX interop with existing launchers | Alpha; separate pinned toolchain and a CUDA 13 toolkit to compile; sm_75 needs an explicit target and workload validation |
| NVIDIA `cutile-rs` | Rust tile DSL; compiler-managed layout; stable Rust; graph replay | Explicitly excludes sm_75; cannot target the deployment cards |

The decision rule was explicit: any "no" on the inline-PTX question collapses
the choice to cudarc, because without an escape hatch you cannot reach
`mma.sync.m16n8k8.f16` or `ldmatrix`, and you cannot route around a codegen
bug.

**cuda-oxide is obtainable from NVIDIA** (`NVIDIA/cuda-rust`, which absorbed
`NVlabs/cuda-oxide` and `NVlabs/cutile-rs`). The original availability rejection
is obsolete. Do not confuse it with Protryon's older `cuda-oxide` driver
wrapper. Availability alone does not validate a replacement kernel.

## Rust compiler evaluation

Source revision checked on 2026-11-25: both compilers now live in one
repository, [NVIDIA/cuda-rust `f35d6ccc`](https://github.com/NVIDIA/cuda-rust/tree/f35d6ccc2e03a54e73e3796f415f11313e439d50).

- `cuda-oxide/` declares version 0.4.0 and pins Rust 1.99.1 with `rustc-dev`
  (no longer a nightly). Building its host crates needs a CUDA 13.0+ toolkit;
  the generated PTX has no such requirement. Its installation guide lists
  sm_80+, but `cargo-oxide/src/commands/codegen_env.rs` explicitly handles
  Turing and accepts `--arch sm_75`. Its `ptx_asm!` macro supplies an inline-PTX
  escape hatch. Eight layer kernels run on sm_75; this does not establish
  support or performance for our tensor-core kernels.
- `cutile-rs/` declares version 0.6.0. Its README still states that GPUs below
  sm_80, naming sm_70 and sm_75, are unsupported. Its backend is CUDA Tile IR:
  13.2 for Ampere, Ada and Blackwell, 13.3 for Hopper. Nothing in it can be
  built for or run on the deployment cards, so it has never been measured here.

[`device-kernels`](../device-kernels) holds the Rust source
of the ported kernels, with the raw-pointer ABIs and supported input/output
aliasing their launchers in `layer_ops.rs` and `attention.rs` expect. For most
of them it is the only source: the CUDA C++ was deleted once the port matched
it bit for bit.
It uses a separate Cargo workspace so the kernel compiler does not change the
engine's nightly or dependency graph. The engine embeds the generated PTX and
loads it through its existing cudarc runtime, so it requires neither
cuda-oxide nor its host runtime at build or run time. Source changes require
regeneration.

Which kernels launch from Rust and what a port must show first is in the
[build instructions](DEVELOPMENT.md#rust-cuda-kernels); there is no runtime
switch, and no kernel exists in both languages. A Rust kernel is held by its
CPU-reference differential test and, where a fused CUDA C++ kernel shares its
arithmetic, by the test that compares the two exactly.

[The paired measurements](BENCHMARKS.md#rust-kernel-authoring-can-keep-the-existing-launcher)
show model-level parity. The first normalization ports were faster at narrow
rows and one ulp away from the fused CUDA C++ paths; the ones in the tree
reduce in the original's order and are bit-identical.

The compiler's host crates (`cuda-core`/`cuda-bindings`) require a CUDA 13.0+
toolkit, which the engine does not; the crate's README records how one
was assembled beside the host's CUDA 12.8. Ordinary engine builds continue to
use NVRTC for every kernel that is not embedded PTX.

## Gating results

Measured on 3× Quadro RTX 8000, driver 595.84, CUDA 12.4, Rust nightly.

| # | Question | Result |
| --- | --- | --- |
| Q1 | Does the toolchain emit sm_75 PTX? | **Pass** — NVRTC accepts `compute_75` and the emitted PTX carries `.target sm_75` |
| Q2 | Is inline PTX available inside kernels? | **Pass** — `asm volatile("fma.rn.f32 …")` compiled, launched, and matched host arithmetic exactly over 1024 elements |
| Q3 | Do warp shuffle/vote intrinsics lower correctly? | **Pass** — `__shfl_xor_sync` butterfly reduction and `__ballot_sync`/`__popc` matched host results across 8 warps (max abs error 1.9e-6) |
| Q4 | Are CUDA Graphs reachable? | **Pass** — a captured launch replayed 5× with the accumulator advancing exactly once per replay |

Each check verifies numerical output. None is satisfied by the API returning
`Ok`, and a check that cannot run reports `Skipped` rather than `Pass` — see
[`CheckOutcome`](../crates/llmcuda-cuda/src/spike.rs).

Q1 was answered more strictly than "it compiled": NVRTC accepting
`--gpu-architecture=compute_75` does not by itself prove the right target came
out, so the `.target` directive in the emitted PTX is inspected directly.

Q4 is the one that mattered most. Graph capture over on-device MoE indirection
is the thesis of this project (milestone 06), and the plan flagged graphs as
"not in the crate list; `cuda-bindings` raw FFI is the fallback". That turned
out to be unnecessary — cudarc 0.19 exposes a safe graph API
(`begin_capture`, `end_capture`, `CudaGraph::launch`) over 90 `cuGraph*`
bindings.

## The event-tracking constraint

Q4 failed on first attempt with:

```
CUDA_ERROR_STREAM_CAPTURE_ISOLATION
  "dependency created on uncaptured work in another stream"
```

This is **not** a hardware or driver limitation, and it is worth understanding
because it constrains milestone 06 permanently.

cudarc tracks a read event and a write event per device allocation. When the
context is in multi-stream mode it injects `cuStreamWaitEvent` before any
launch touching a buffer that another stream last used. For ordinary work that
is exactly right — it is what makes the safe API safe.

During stream capture it is fatal. The injected wait refers to an event
recorded *before* capture began, so the captured graph would depend on
uncaptured work, and CUDA rejects the entire capture.

The resolution is `CudaContext::disable_event_tracking()`, which is `unsafe`
precisely because it hands responsibility for cross-stream ordering back to the
caller.

**Consequence for the engine.** The decode step cannot rely on the wrapper for
ordering. It must:

- own its buffers for the lifetime of the captured graph,
- fully synchronize before capture begins,
- order its own streams explicitly, and
- keep event tracking disabled only across the captured region.

That is consistent with the design anyway — §"No allocation on the hot path"
in [AGENTS.md](../AGENTS.md) already requires pre-allocated arenas, and a
captured graph requires stable device pointers regardless. But it means the
safe wrapper's guarantees do not extend into the hot path, and reviewers should
treat capture-region code as manually ordered.

## What this does not settle

- **Kernel language.** CUDA C++ through NVRTC means kernel code sits outside
  Rust's type system. Shapes are passed as scalars and validated at the call
  boundary in `llmcuda-cuda`, not by the compiler.
- **Tensor-core paths.** Q2 proves inline PTX works; it does not prove any
  particular `mma.sync` shape is correct or profitable on this workload. The
  MoE decode shapes are extremely skinny (batch 3 against 2048×512), so SplitK
  is expected to matter more than MMA. Unmeasured.
- **cuBLASLt.** Enabled as a cudarc feature for the prefill GEMM path but not
  yet exercised by any code here.

## Reproducing

```sh
cargo run -p llmcuda-cuda --bin probe    # full device inventory + gate
cargo test -p llmcuda-cuda               # same checks as tests
```

Exits non-zero if the fleet fails the capability gate or a check that ran did
not pass. On a host with no CUDA driver, the binary reports that and exits
non-zero; the test skips with a printed message.

## HIP: the AMD backend

`llmcuda-hip` answers the backend contract with AMD's HIP runtime. **Three
models are served from it, on one card**, a Radeon RX 9070: `inkling2_loop`
(Inkling 2 Mini), with its DSpark drafter (`--spec-type spec-dflash`) and
its vision tower (`--mmproj`); `qwen4exp` ([below](#qwen4exp-on-this-card));
and `muse-glimmer` ([below](#muse-glimmer-on-this-card)), each of the last
two on a forward of its own. The Qwen3 architectures have no kernels here.
Everything above this section is about CUDA and is unchanged by it.

### What it needs

Two libraries, found when first used and neither needed to build: the HIP
runtime (`amdhip64`) and the code object manager (`amd_comgr`). The Radeon
display driver installs both. No HIP SDK is required — which decided how
kernels are compiled.

### The compiler is comgr, not hiprtc

HIP's counterpart to NVRTC is `hiprtc`. The driver does not ship it; it ships
only with the SDK. But `hiprtc` is a wrapper: it adds a header of HIP's
spellings to the caller's source and hands both to comgr, which holds the
actual compiler — clang with the AMDGPU backend — and the device libraries.
`llmcuda_hip::comgr` is that wrapper done directly: the same two comgr
actions (source to relocatable, relocatable to executable) with the same
options, taken from `hipamd/src/hiprtc/hiprtcInternal.cpp` and
`hipamd/src/hip_comgr_helper.cpp` at ROCm 7.1.

What `hiprtc` embeds and this cannot borrow is the header. HIP's headers are
SDK files, so the crate carries its own, `crates/llmcuda-hip/src/runtime.h`,
force-included ahead of every kernel. It is the kernel dialect on this
backend: `__global__` and the other attributes, `blockIdx` / `threadIdx` /
`blockDim` / `gridDim`, `__syncthreads`, `warpSize`, and the `_sync` wave
shuffles, each over the builtin HIP's own header uses. It holds what has been
run on a device (`tests/dialect.rs`), not everything CUDA accepts.

Declarations are for HIP 7.x and comgr 3.x and other majors are refused
rather than tried: comgr renumbered its language enum between 2 and 3, so a
library that exports the right names is not known to mean the same thing by
them.

### What was measured

One machine: Radeon RX 9070 (`gfx1201`, 16 GiB), Windows 11, driver
32.0.32029.2010, comgr 3.5, release build.

| | |
| --- | --- |
| Conformance | Every `conformance` check but the library GEMM's — device, buffers, kernel launch, events, graph capture — and ten tests of the backend's own pass (twelve consecutive runs without a failure when there were eight; the two since are a small upload and carved buffers). What a page-locked buffer does when the runtime will not say that a copy is over was not seen here: a runtime of the tests' own stands in for it, on any Unix machine (`backend/host_tests.rs`) |
| Dialect | Every coordinate axis, a shared-memory reduction across `__syncthreads`, and each wave shuffle match a host computation |
| Wavefront | 32 lanes — the width the CUDA kernels' reductions are written for |
| Compile | About 0.1 s for the conformance kernels |
| Streaming read | 594–615 GB/s over ten grids, sd 1.9–3.4%, no grid distinguishable from another; the pin rate is 640 GB/s (256-bit at 20 Gbit/s) |

The streaming figure is `hip_probe`'s: a coalesced 16-byte read over 4 GiB,
timed with device events — the calibration kernel `bench_dense_ffn` uses on
a CUDA card. It is what a bandwidth-bound kernel on this card is read
against, and it has to be measured: `Backend::describe` returns no peak
bandwidth here, because the runtime's memory-clock figure (1259 MHz on a
256-bit bus) comes to 81 GB/s by the arithmetic that is right for an NVIDIA
card's.

Three things the runtime does that the contract had to be held against, each
with a test: a nominally asynchronous copy from an ordinary slice has read
the slice by the time it returns; a capture that recorded nothing yields a
graph with no nodes rather than none; and the default stream refuses capture
with an error.

### How the engine is built for it

Three mechanisms, each chosen so that CUDA's source is the source:

- **Launchers are compiled twice.** A kernel set's launcher — argument list,
  grid, shape checks — imports its backend and handle types from
  `crate::dev`. In `llmcuda-cuda` that module re-exports the CUDA types; in
  `llmcuda-hip` it aliases the same names to HIP's, and the launcher files
  are included by path. What a launcher *loads* is each backend's own.
- **Kernels are this backend's.** The engine's Rust device kernels, which
  CUDA launches from precompiled PTX, are C++ renderings here
  (`src/kernels/ported/`), statement for statement and compiled with
  contraction off so a fused multiply-add happens only where the Rust says
  `mul_add`. The tensor-core kernels have counterparts written on the wave
  matrix multiply (`src/kernels/native/`, `wmma.h` for the measured operand
  layout): the fp16 GEMM, the decode GEMM, Inkling's attention, the decode
  half of the generic attention set and the vision tower's f16 GEMMs (which
  CUDA hands to cuBLASLt). A set with no counterpart compiles to an `#error`
  that says so; a set here in part loads the entries it lacks as kernels
  whose launch fails by name (`dev::kernel`). A set whose CUDA source is
  plain dialect — the DSpark glue, the Gated DeltaNet scan and chunked
  form — is compiled as the launcher carries it.
- **The engine's sources name a device, not a backend.** What both backends
  run — the whole of `inkling2_loop`, the serving runtimes of `qwen4exp` and
  `muse-glimmer` — is compiled once for each in the build
  (`llmcuda-engine/src/device/mod.rs`); the forwards those two have of their
  own here import `llmcuda-hip` directly.

### What was run on the model

`Inkling-2-Mini-LV-IQ2_S.gguf` (10.44 GB; the low-VRAM recipe of
`tools/requant/inkling_low_vram.py`), on the machine above.

| | |
| --- | --- |
| Kernel differentials | The engine's own test files for the layer ops, fp16 GEMM, low-bit expert GEMMs, Inkling attention and decode glue pass on the card |
| Forward against the CPU reference | All 48 layer applications, the final state and the logits within the floors the CUDA device is held to; same argmax (`inkling_device_reference`) |
| Serving | `llmcuda -s 1 -c 200704 --cache-type-k q8_0 --cache-type-v q8_0 --host-embeddings --prefill-chunk 256` loads and answers; a 185,060-token prompt was prefilled and a fact from its first line recalled |
| Determinism | Greedy output identical across repeats, across a resumed prefix, and between prefill chunks of 256 and 96, on three prompts |
| Memory | The server's own dedicated memory by the OS counter, at 200,704 positions, q8_0 caches, host embeddings, the drafter and `--mmproj-on-demand`, loaded and idle: 10,641 MiB at `--prefill-chunk 512`, a chunk of 256 156 MiB less and 1,024 321 more; the drafter's 98 MiB Markov table is in mapped host memory (`Backend::upload_host_resident`); 10.4 GiB after short requests, text or image, freed memory going back (`GPU_RESOURCE_CACHE_SIZE`, below). A sequence's caches are allocated at admission for its whole length: during a 188,518-token request the counter read 14.17 GiB in both drafter settings measured, 0.25 GiB apart in what they allocate, so it reads as a ceiling the OS set beside the desktop's 4.3 GiB rather than the process's size |
| Speed, decode | `bench_inkling <depth> 64 1`, q8_0 caches, ms a step: 11.95–12.05 at 2,048 (three runs), 12.6–13.0 at 32,768, 19.9–20.2 at 196,608. Through the server, 400 tokens after a short prompt: 78.3–78.7 tok/s plain, measured before the commits that took the step from 13.0 ms to 12.0 |
| Speed, prefill | `bench_inkling <depth> 64 1`, q8_0 caches, tok/s over the whole prompt by `--prefill-chunk`: at 32,768, 1,378–1,385 at 256, 1,642–1,653 at 512, 1,811 at 1,024 and 1,762–1,778 at 2,048; at 196,608, not measured since the Q8_0 records and the wide expert block, 828 at 512 and 867 at 1,024. A pass's scratch grows with the chunk |
| Drafter | `--spec-type spec-dflash --spec-draft-model dspark-Inkling-2-Mini-Q8_0.gguf --spec-draft-n-max 7 --ctx-size-draft 32768`: output identical to plain decoding on three prompts of 400 tokens. Its kernels pass `attention_decode_differential` and `dspark_kernels_differential`; `inkling_dspark`'s sliding-cache case passes over 17,900 positions, on both sides of the generic decode attention's 16,384-key switch |
| Drafter, speed | `-c 8192 -s 1`, greedy, 300 tokens (400 for a copy), streamed tokens over the time from the first, two requests a launch; story / chat / code / copy a passage twice / JSON extraction / summary of 6,648 tokens. No drafter, three launches: 86–89 on the first five, 81 on the last. `--spec-draft-n-max 7`: 86 / 85–88 / 98–101 / 99 / 116–120 / 106, and at 3: 84–86 / 82–84 / 103 / 101–103 / 117–119 / 107; the same text as without on every prompt. That is with a block no longer grown after one kept whole on this build (it was 82–85 / 80–82 / 97–98 / 97–98 / 111 / 94 at 7). A 68,226-token prompt at `-c 106496`, q8_0 caches, host embeddings, `--ctx-size-draft 8192`: 69–70 without, 75–76 at 3 drafts. A request repeating the one before it resumes from a snapshot and keeps that sequence's drafter context: 107 at 6,648 tokens and 75–76 at 68,226, where starting it empty gave 77–79 and 68–69 |
| Prefill chunk at depth | The 68,226-token prompt, plain, two interleaved rounds, seconds to the first token by `--prefill-chunk`: 62.4–62.6 at 256, 50.1–50.5 at 512, 45.0–45.3 at 1,024, 45.7–46.0 at 2,048; the plan is 12.10, 12.32, 12.77 and 13.98 GiB |
| Image input | `--mmproj mmproj-F16.gguf` (`unsloth/Inkling-2-Mini-GGUF`): the device tower against the CPU reference at three image sizes, cosine 0.99999 (`inkling_vision`); through the server, two generated pictures (a red disc on blue, the digits "7 3 9") answered correctly and identically on repeat |

#### 200K context with the drafter and the vision tower

`llmcuda --backend hip -s 1 -c 200704 --cache-type-k q8_0 --cache-type-v q8_0
--host-embeddings --mmproj mmproj-F16.gguf --mmproj-on-demand`, then by
row. One prompt of 188,518 tokens (this repository's docs and sources, a
fact planted at its top), a question about its start and its middle, up to
800 tokens out; every row answered both correctly, and with the same
text but for the one with q8_0 rings. Each
row is one request on a fresh server, Firefox closed, Discord and the
desktop running (4.3 GiB of the card between them).

| Settings | First token | Decode |
| --- | --- | --- |
| `--prefill-chunk 512`, no drafter | 234.9 s | 48.8 tok/s |
| `--prefill-chunk 512 --spec-type spec-dflash --spec-draft-model dspark-Inkling-2-Mini-Q8_0.gguf --spec-draft-n-max 7 --ctx-size-draft 8192` | 235.4 s | **56.1 tok/s** |
| the same at `--ctx-size-draft 4096` | 236.1 s | 55.5 tok/s |
| the same at `--ctx-size-draft 16384` | 323.8 s | 30.4 tok/s |
| the same at `--ctx-size-draft 32768` | 320–367 s, four runs | 30.5 tok/s |
| the same at `--prefill-chunk 256` | 287.0 s | 55.9 tok/s |
| the same at `--prefill-chunk 1024` | 1,161.9 s | 16.3 tok/s |
| Discord and Radeon Software closed (2.4 GiB beside, not 4.3): `--ctx-size-draft 16384` | 235.4 s | 55.4 tok/s |
| the same apps closed: `--prefill-chunk 1024 --ctx-size-draft 4096` | **221.8 s** | 55.2 tok/s |
| A second prompt, the same material with its halves swapped, apps closed: no drafter, chunk 512 | 234.6 s | 48.6 tok/s |
| the same prompt: drafter, `--prefill-chunk 512 --ctx-size-draft 4096` | 236.0 s | 60.5 tok/s |
| the same prompt: drafter, `--prefill-chunk 1024 --ctx-size-draft 4096` | **221.7 s** | 60.3 tok/s |
| Today's build, the first prompt, apps closed: drafter, `--prefill-chunk 1024 --ctx-size-draft 4096` | **183.1 s** | **61.6 tok/s** |
| the second prompt, the same | **184.1 s** | **66.0 tok/s** |
| the first prompt, the same and `--cache-type-swa q8_0` | 183.5 s | 57.3 tok/s |
| the second prompt, the same | 183.3 s | 65.0 tok/s |
| the first prompt, the pass sharing its buffers, binary16 rings | 184.2 s | 60.1 tok/s |
| the first prompt, the same and `--cache-type-swa q8_0` — **the setting** | **183.6 s** | 57.6 tok/s |

The first row of the drafter's is the setting for this card, and it is
at an edge: the server plans 14.55 GiB at these settings, and during the
request the OS counter stopped at 14.17, what the process was let have
beside the desktop (Discord 1.6 GiB, the compositor 1.3, AMD's software
1.1). Whatever adds to the plan past it pages: a drafter context of
16,384 or more, or a chunk of 1,024 (0.32 GiB more scratch), however
much faster that chunk is in the bench. Under it the drafter's context
is nearly free: 4,096 and 8,192 kept the same drafts, 115 of 225 at
3.5 ms a step. Prefill with the drafter takes as long as without it at
67,733 tokens too (59.7 s against 59.3), where a context of 32,768 also
fits. Closing apps raises the process's share: with Discord and
Radeon Software's window closed the counter reached 14.36 GiB at a
drafter context of 16,384 and 14.59 at a chunk of 1,024, and both ran at
speed, the chunk of 1,024 prefilling 6% faster. A drafter context past
4,096 kept no more drafts on this prompt either way. The last six rows are today's build; the rows above them are
the build each choice was made with. What moved the first token and the
decode rate between them is in the kernels and the draft policy, not
the settings: the attention kernels no longer spill their state, a
q8_0 cache's int8 becomes binary16 in a third of the instructions, and
the policy learns what a block of drafts costs from the server's own
steps ([BENCHMARKS.md](BENCHMARKS.md#inkling2_loop-dspark-a-block-is-paid-for-whether-or-not-it-is-kept)).
The last two rows have a prefill pass that shares the buffers of
stages whose lifetimes do not overlap: 544 MiB of passes where there
were 646, the same text, the same first token.

The setting for this card is the last row: drafter,
`--prefill-chunk 1024 --ctx-size-draft 4096 --cache-type-swa q8_0`,
the vision tower on demand. It plans 14.81 GiB (1.11 GiB of headroom),
where binary16 rings plan 14.96 and this table's first chunk-1024 row
planned 15.06. `--cache-type-swa q8_0` keeps the sliding layers' rings
as q8_0 ([MODEL.md](MODEL.md#the-rings-as-q8_0)): 150 MiB, no cost in
speed that `bench_inkling` resolves (three pairs at 49,152 positions,
decode 74.3-75.5 tok/s against 74.4-74.7, prefill within 0.4%), and
0.002 of mean KLD. Its answers are right in other words, so its decode
rate here is not the rings' cost: the other text took other steps, 204
to 800 tokens against 190. Leave it out for binary16's numerics; with
these apps closed they fit too.
The pinned prefix cache takes 6 GiB of host memory beside the
server's own; a build alongside a loaded server ran this 32 GiB host low
enough that a run was stopped.

What that does not cover: the llama.cpp comparison (`inkling_forward`'s
first test, `inkling_serve`'s first and its image test, and
`inkling_dspark`'s tap test
skip here, there being no capture for this file), so the bit-exact
chunking assertions in them have not run on HIP, nor has the drafter's
acceptance been compared with llama.cpp's (the ring and prefix-resume
assertions need no capture, and pass here with binary16 and q8_0 rings); more than one slot; and image quality
beyond two pictures. No CUDA card was beside this one: the CUDA figures for
this architecture are in [BENCHMARKS.md](BENCHMARKS.md#inkling-2-mini-inkling2_loop),
measured on another machine, another file for most of them and through
another harness, and nothing here is a ratio against them.

### `qwen4exp` on this card

`Qwen4-35B-A3B-UD-IQ2_S` (two shards, 14.0 and 11.5 GB; Unsloth's), which
is the best-quality quant of that set that fits: its trunk is 12.6 GiB on
the card once the n-gram table (10.7 GiB of IQ4_NL, all of the second
shard) is held off it — `--engram mmap` reads a position's sixteen rows
through the file's mapping, `host` copies the table into RAM. The next
size up does not leave room for a cache beside the desktop's share of
16 GiB. The forward is `llmcuda-engine/src/models/qwen4exp/hip`, not the CUDA
one beside it in `qwen4exp/cuda`: the file's own block formats are read in place by `gq`,
llama.cpp's `mmvq` / `vecdotq` ported over q8_1 activations for one
position, and a gfx12 wave-matrix product over the same blocks decoded to
binary16 for a pass of 16 or more (`gq_mma.h`).

| | |
| --- | --- |
| Kernel differentials | `gq_differential`: the fused mixer steps bit for bit against the launches they replace; every format the set reads in the vector-dot and wave-matrix products, the routed mixture both ways, float products, routing and the expert sort at 256 and 600 experts, the indexer kernels against the ported ones to 36,706 positions |
| Forward against the CPU reference | `hip_qwen4_reference`: a prefill of 8 and four steps, the logits at cosine 0.983–0.998 to `llmcuda_kernels::qwen4`, argmax equal; 40 positions layer by layer (the wave-matrix paths), every operator at layer 0 to 1.00000, the residual 0.9927 at worst. The device's products round activations as llama.cpp's do and the reference does not |
| Serving | `llmcuda --backend hip -m <shard 1> --engram mmap -c 8192 -s 1` loads and answers; a needle at 7,748 tokens (sparse attention) was recalled. `--engram-table <gguf>` serves a table from another file |
| Serving 200K | `llmcuda --backend hip -m <shard 1> -c 200704 -s 1 --cache-type-k q8_0 --cache-type-v q8_0 --host-expert-layers 11 --engram host` (plan 14.74 GiB of 15.92). A needle 700 notes into a 187,111-token prompt was recalled; streamed at 187,120 tokens, first token 189.3 s (988 tokens/s), then 72.3 tokens/s for 276 tokens of coherent text — measured before a grant's routed experts ran as one product, and not since. With `-c 131072 --host-expert-layers 8 --prefill-chunk 2048 --cache-ram 8GiB`, a needle 700 notes into a 118,743-token prompt was recalled: first token 79.3–79.5 s (1,494–1,498 tokens/s), then 90.1–90.6 tokens/s |
| Speed | `bench_qwen4_hip`, device time: prefill 1,853–1,871 positions/s over 4,096 in passes of 512 (1,529 in the session's first run); decode 8.2–8.3 ms a step after 512 and 8.6–8.7 after 4,096, by the host clock unprofiled, three runs each; in the 200K configuration 1,687 positions/s over 200,704 by the wall clock (passes of 512 four at a time, `--group 4`, as the server runs a grant) and 12.5–12.8 ms a step after them, two runs. [BENCHMARKS.md](BENCHMARKS.md#on-hip-one-radeon-rx-9070-ud-iq2_s) has where the time goes |
| Drafting | Ahead of plain decode where the text is predictable, behind it on prose. Greedy, 300 tokens (400 for copy), `-c 8192 -s 1 --engram mmap`, streamed tokens over the time from the first, two requests a launch, launches in turn; prompts story / chat / code / copy a passage twice / JSON extraction / summary of a 7,037-token document. No drafter, two launches: 117–128 / 121–128 / 122–128 / 127–128 / 122–128 / 116–120 tokens/s. MTP as re-released 2026-12-07, `--spec-draft-n-max 1`: 109–114 / 117–120 / 132–136 / 144 / 143 / 124–126, keeping 71 / 76 / 88 / 95 / 94 / 87% of its drafts; at 2: 95–99 / 106–108 / 116–119 / 168–169 / 131–133 / 120–121, keeping 55–96% (2.1–2.9 tokens a pass), and with `--spec-draft-p-min 0.7` 110–114 / 111–114 / 132–133 / 161 / 145–146 / 119–123; at 3 with p-min 0.7: 95–108 / 108–119 / 120–125 / 169–171 / 142–150 / 120–121. DFlash2, block of 8 (`--spec-draft-n-max 7`) with `--spec-draft-p-min 0.7`: 103–107 / 112 / 128–129 / 220–221 / 150–151 / 107, keeping 86–100% (1.7–6.0 tokens a pass); without the gate 64–65 / 59–60 / 77–78 / 199 / 101–103 / 72–73, keeping 22–89%. The block as first released was last measured before windows took the instance of their width (below), at 2 drafts 60–62 / 60–62 / 65–66 / 87–89 / 72–73 / 67–68 against 59–67 / 64–71 / 74–79 / 109 / 83–87 / 79–82 for the re-release then. Not measured since that change: a 13,795-token prompt at `-c 16384` (114–118 without, DFlash2 52–53 and 77–78 gated; the MTP block does not fit there, plan 16.01 GiB of 15.92) and a 70,656-token prompt at `-c 106496 --cache-type-k q8_0 --cache-type-v q8_0 --host-expert-layers 11` (83–85 without, DFlash2 65–70 gated, MTP at 2 drafts 77–79 gated). A window of 2 / 3 / 4 / 8 rows is 11.6 / 13.8 / 16.0 / 26.3 ms where a step is 8.6 (`bench_qwen4_hip --windows 10` after 2,048 positions, two runs), and a window with a draft the trunk does not keep is followed by a pass over the rows it does. A window's rows are a pass's, which differ from steps' by rounding (`hip_qwen4_reference`: cosine 0.9948 at the fourth row), so drafted text is not plain decode's text: of the six prompts only the copy matched. The load log's device count: DFlash2 298 MiB and 15 MiB a sequence; the MTP block 466 MiB of weights and 48 MiB more of passes, besides its caches |
| Host experts, cached | `--host-expert-cache N` keeps N of each host layer's 256 experts on the device, the ones its decode steps selected last (`GqKernels::cache_admit`, `cache_fill`; 33 MiB a layer at 32). The same 199,847-token prompt three times at `-c 200704 -s 1 --cache-type-k q8_0 --cache-type-v q8_0 --engram mmap`, tokens/s after the first token and the plan: 10 host layers and no cache 81–84, 14.81 GiB; 32 cached 92–96, 15.13; 64 cached 97–102, 15.45; 20 host layers with 64 cached 92–97, 13.53; all 40 with 64 cached 86–90, 9.37 GiB (first token after 146–148 s at 10 layers, 169 at 20, 175 at 40). A 70,656-token prompt at `-c 106496` with 11 host layers, two launches each: 83–85, 97–101 at 32 and 102–106 at 64. The text is the same in every one of them, and `hip_qwen4_reference` holds a pass and twelve steps with six layers cached to the logits of the model with every expert on the device, bit for bit. Routing on text, 1,897 steps of the six prompts above: a layer's step repeats 29–49% of the experts of the step before (12% in layer 0, 21% in the last), and the 32 used last hold 56–81% of what layers 1–11 select, the 64 used last 75–91% (layer 0: 33 and 59%) |

**200K on this card.** The trunk and a 200K sequence do not fit beside
the desktop's ~3.2 GiB, so the configuration above takes the caches to
q8_0 and puts the first 11 layers' routed experts (2.81 GiB) in host
memory, read in place by a decode step and copied to the card for a wide
pass. Each layer moved costs a decode step about 0.35 ms, or a third of
that and less with some of its experts cached on the card
(`--host-expert-cache`, the table above: with it every layer's experts
can be in host memory and the 200K sequence served faster than with ten
uncached, in 9.4 GiB); with Discord
and the Radeon Software window closed fewer may fit, which was not
measured. `--engram host` holds the 10.7 GiB table in RAM, 13.7 GiB of
host memory in all with the experts. `--engram mmap` leaves the table
to the file cache, which on this 32 GiB host keeps it once read; it was
measured at 4,096 positions only (792–928 positions/s, the experts at
normal speed only since its rows are prefetched a pass at once), not at
200K. One run of about twenty (`--engram mmap`, prefetching) ran its
expert stage at half speed, 2.9 s over 4,096 positions against 1.5;
no cause was isolated.

**Past 200K.** With the desktop at about 1.3 GiB of the card, plain decode
at `-c 200704 --cache-type-k q8_0 --cache-type-v q8_0 --host-expert-layers
10 --engram mmap` took a 199,847-token prompt three times over (plan
14.81 GiB of 15.92, 14,574 MiB dedicated by the system's counter; first
token 142 s, then 80–83 tokens/s), and at `-c 301056` with 11 layers in
host memory a 282,504-token one twice (plan 15.70 GiB, 15,490 MiB
dedicated; 212 s, then 76–78 tokens/s). The second leaves nothing for a
desktop that takes more. Two or three requests each, not a soak.

Not done: a comparison with llama.cpp on this card and file (no capture,
no head-to-head), more than one slot, prefix sharing, and the quant's own
table shard left out when `--engram-table` is given (llama.cpp's `--ple`
allows it; the split set is opened whole here). Unsloth's Q5_1, Q8_0 and
BF16 table files were not downloaded; `--engram-table` was run with a copy
of the IQ4_NL table.

**Stage events overstate a short step.** `Profile` records a HIP event at
each stage of a pass; on this host a record costs the host enough that
marking every product (about 450 events a step) took a 14.9 ms decode step
to 36.5 ms of device time, the device waiting for the host. A product's
cost was measured instead by running it ten extra times a step and
differencing the unprofiled wall time `bench_qwen4_hip` prints last.

### `muse-glimmer` on this card

`Muse-Glimmer-1.5-30B-UD-IQ3_M` (12.44 GiB; Unsloth's), the largest of
that set that leaves room for a quarter-million positions: 11.71 GiB of
matrices on the card (12,031 MiB by the device's count), the token
embedding (0.70 GiB of Q4_K) read through the file's mapping, a row a
position. `UD-Q4_K_XL`, which the CUDA forward is measured on, is 14.61
GiB and does not fit beside the desktop's share. The forward is
`llmcuda-engine/src/models/muse_glimmer/hip`, not the CUDA one in `muse_glimmer/cuda`: the
quants that fit mix IQ2_S, IQ3_XXS, IQ3_S and the K formats within one
layer (`attn_q` Q4_K beside `attn_gate` IQ3_XXS), which the CUDA
forward's load-time stacking and its Q4_K/IQ4_XS kernels cannot take. So
every projection is a `gq` product in its own format, neighbours of one
format (q, k and v; the feed-forward's gate and up) stacked into one matrix — the vector dots
over q8_1 activations for a decode step, the wave matrix multiply over
binary16 ones for a piece of 25 rows or more — and the rest of a layer
is `gq::GqMuse` (`native/gq_muse.h`, `gq_muse_attn.h`): the row norms and the heads' norms
and rotation (the CUDA set's arithmetic), and an attention of its own.
A wave of it takes one key-value head of one row and scores the sixteen
query heads of its group against sixteen keys a step on the wave matrix
multiply, so each key is read once a group; a row's keys are cut into
spans by its own position, so prefill and decode are one kernel and a
row's attention is the same bits beside any other rows. The full layers'
caches may be q8_0 (`--cache-type-k q8_0 --cache-type-v q8_0`, 7,072
bytes a position for the thirteen of them), which is what lets 262,144
positions fit; the rings stay binary16.

| | |
| --- | --- |
| Kernel differentials | `gq_muse_differential`: the row norms and the post-norm residual (max-abs within 8e-7 of the scale), the heads' norms and rotation at position 600,121 with the ring append and at a q8_0 linear cache (the queries within one binary16 step, the cache rows exact), the attention of a 40-row prefill piece across the ring's wrap and of a decode step's rows of three sequences at depths 1, 300 and 5,000, binary16 and q8_0 (within 3.3e-4 of the scale), each decode row the same bits launched alone, and the cap and argmax |
| Forward against the CPU reference | `hip_muse_reference`: a prefill piece of 32 (the wave matrix multiply) and four decode steps (the vector dots) against `llmcuda_kernels::muse` over the file's matrices dequantized to fp32, free-running from the embedding: the residual stream after every one of the 52 layers at cosine 0.99998 at worst, every position's logits at 0.99888 or better, the argmax the same at all five |
| A row's bits | `hip_muse_steps`: eight steps of one sequence, against the same tokens as the rows of verify passes of 2, 3, 4 and 8, as eight of the sixteen rows of a pass over two sequences, and decoded beside two others: every row's logits the plain step's, bit for bit. Run on UD-IQ3_M and on both GSQ-RCO files: this forward asks for the wide vector-dot product in every format it reads (`WideFormats::All`) |
| q8_0 caches | Twelve greedy tokens the same as with binary16 caches; the first step's logits at cosine 0.99996 |
| Serving | `llmcuda --backend hip -m <file> -c 262144 -s 1 --cache-type-k q8_0 --cache-type-v q8_0 --prefill-chunk 512` plans 14.30 GiB of 15.92 (the pass 0.20 GiB, as `MusePass::scratch_bytes` counts it and the device's count agrees: 204 MiB), and held 14,381 MiB by the OS counter during a long prefill, 13 MiB of shared memory beside it: nothing paged. With other programs holding 2.2 GiB, 404 MiB of a 250,000-position `bench_muse` was in shared memory and a step took 43 ms. A prompt of 248,578 tokens (`tools/serving/long_needles.py --tokens 250000 --needles 3`, Firefox and the desktop running) gave its first token after 266.1 s (934 tok/s over the whole prompt), recalled all three passphrases, at 2%, 50% and 98% of its depth, and decoded at 39.2–39.4 tok/s there; each later question resumed from the cached prefix and gave its first token in 0.5–0.7 s, and the last, the three in order and a story, 300 tokens in all, ran at 37.2 tok/s. One request each, not a soak |
| Speed | `bench_muse 512 128 1`, `LLMCUDA_BENCH_CHUNK=512`, wall clock: prefill 0.363 s a piece of 512 (1,409–1,413 tok/s), decode 22.9–23.0 ms a step after a piece of 64; with 32,768 positions claimed in q8_0 caches, a piece 0.41 s and a step 24.1–24.2 ms; with 131,072, 0.52 s and 25.2–25.3 ms. Verify passes of 2 / 3 / 4 / 8 rows 23.6 / 24.9 / 27.0 / 34.7 ms. Against llama.cpp: [BENCHMARKS.md](BENCHMARKS.md#on-hip-one-radeon-rx-9070-ud-iq3_m) |
| DFlash2 drafter | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` through `muse_glimmer/hip/dflash2/`. `hip_muse_dflash2`, 64 greedy tokens of a list of capitals: all the plain run's in 13 steps against 64; three requests with `--spec-draft-batched`, all 64 each, 21 steps against 64. A request that resumes an ended one drafts from its context: 7.88 tokens a step copying a list of numbers, as with nothing kept, against 2.10 when the context started over. Served at `-c 131072 -s 1`, q8_0 caches, `tools/serving/spec_decode.py --max-tokens 256`, `--prefill-chunk 512` (without it the plan is 15.75 GiB and the driver pages: about a tenth slower), two rounds, tok/s for code / arithmetic / summary / list / prose: plain 43.7 for each; at `--spec-draft-n-max 2` 76.1 / 73.4 / 92.2 / 76.6 / 60.6 (1.39–2.11×); at 3, the default, 81.6 / 87.1 / 111.4 / 87.1 / 60.6 (1.39–2.55×); at 5, 75.7 / 85.1 / 125.3 / 83.5 / 53.0; at 7, 79.5 / 87.9 / 151.7 / 85.2 / 52.1 (1.19–3.48×). At `-c 32768`, with the split pick and the stacked gate and up, three drafts give medians of 82.4 / 88.4 / 112.3 / 88.2 / 61.3 over three servers; `--spec-draft-n-max 7 --spec-draft-p-min 0.5` gave 80.3 / 91.3 / 157.5 / 89.8 / 60.6 (one server), and a cut at 0.7, or five drafts at 0.6, less on every prompt. All twenty texts are the plain ones |
| Vision tower | `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` or `-Q4_K_M`, through `muse_glimmer/hip/vision.rs` (`gq::GqMuseVision` and `gq` products in the file's formats). Kernels (`gq_muse_vision_differential`): LayerNorm and biases within 5e-7, the rotated heads within a binary16 step, global and windowed attention over a 36 × 34 grid cosine 1.0000000 (max-abs 1.7e-4 of the largest), the merge exact. The tower (`hip_muse_vision`, 34 × 12 patches) against the reference in fp32: Q8_0, 0.999957 whole, rows 0.999998 at the median and 0.990 at the worst; Q4_K_M, 0.999857 and 0.9985. The worst rows are where the tower's residual grows a few channels to ~2e5 and the last norm passes on rounding's choice; llama.cpp disagrees with itself there (flash attention on against off, a row at 0.37). An encode of 408 patches 79 ms (Q8_0), 129 ms (Q4_K_M). Served at `-c 65536`: a 640 × 420 picture of three coloured shapes and "HELLO 42" described right, shapes, colours, places and text, and again with red and blue swapped. Fits with one slot and q8_0 caches: 131,072 positions beside the Q8_0 projector (15.61 GiB planned), 196,608 beside Q4_K_M (15.68); not beside the drafter |

The file is Unsloth's: a requantization for this card from the Q8_0
diverged from Q8_0 more than it does (mean KL 0.0592 against 0.0381) and
prefilled slower ([BENCHMARKS.md](BENCHMARKS.md#on-hip-one-radeon-rx-9070-ud-iq3_m)).
llama.cpp b13574's ROCm build for Windows sees no device on this host
(`--list-devices`: none); its Vulkan build sees the card and made the KL
measurements.

**The smaller files.** `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS` and
`-IQ2_S` (ISTA-DASLab's) hold 9.24 and 8.47 GiB on the card and run on the
same forward; they mix fourteen formats, among them IQ1_S, IQ1_M and Q2_0,
and name their tokenizer's split `llama4`, the same split as `inkling2`.
`hip_muse_reference` on IQ3_XXS: worst residual cosine 0.99999, logits 0.99984,
argmax the same at all five; not run on IQ2_S. What the room buys, by the
server's own plan with `-s 1`, q8_0 caches, `--prefill-chunk 512` and the
Q4_K_M drafter, of 15.92 GiB; every one that fits was started and answered
a request:

| | UD-IQ3_M | IQ3_XXS | IQ2_S |
| --- | ---: | ---: | ---: |
| 262,144 positions, drafter | 15.95, refused | 13.47 | 12.70 |
| 131,072, drafter, images (Q8_0 tower) | 17.26, refused | 14.78 | 14.02 |
| 262,144, drafter, images | 18.12, refused | 15.65 | 14.88 |

IQ3_XXS at 262,144 with the drafter: `spec_decode.py --max-tokens 256`,
two rounds, 60.2–103.7 tok/s; a prompt of 248,578 tokens, its three
passphrases all recalled, the last request decoding at 58.4 tok/s there.
Quality against UD-IQ3_M is in
[BENCHMARKS.md](BENCHMARKS.md#on-hip-one-radeon-rx-9070-ud-iq3_m): further
from Q8_0 by KL, level on the tasks tried.

**Which formats go wide is the model's choice.** The wide product and the
narrow ones add a row's floats in different orders. `GqKernels::new` keeps
the four formats `qwen4exp` was verified with; sending its Q8_0 matrices
wide as well failed two of `hip_qwen4_reference`'s tests by rounding.

Not done: more than one slot at depth, and images at 262,144 positions
beyond one text request.

### What bounds a kernel here

Measured on the one card above. Each of these decided a kernel's shape, and
each was found by reading what the compiler emitted
(`LLMCUDA_HIP_ASM_DIR`, this backend's `cuobjdump -sass`) or by ablation,
not from the roofline.

- **A wave waits for a load where it first uses the value.** Loads issued
  together overlap their latencies; a load behind a test of the lane's own
  is waited for alone, because the test ends the basic block. The first
  kernels read an operand an element at a time behind `row < rows` and its
  kind: the q8_0 decode attention had 233 load instructions and 384 waits,
  and a sliding layer cost 40 µs however few keys it saw. Reading
  unconditionally — a lane with no row of its own reads a neighbour's and
  discards it — and in runs took that to 8 µs, and a decode step from 18.2
  ms to 14.0 with the same change in the row kernels and the decode GEMM.
- **What a wave has in flight is what it streams.** A wave with one
  64-element chunk of Q8_0 in flight has 1,056 bytes of it and the card
  reads 560 GB/s; with one chunk of Q2_0, 288 bytes and 200 GB/s. The decode
  GEMM takes a two-bit format's chunks five at a time. Past that the
  two-bit formats are bound by the arithmetic of unpacking them: IQ2_S is
  166 instructions a 32-element operand set after its codebook bytes went
  through a table, and reads 275 GB/s.
- **A bench that reads the same weights every launch measures the cache.**
  The 21 MB projection pack read at 1,080 GB/s that way, more than the
  memory streams. `bench_inkling_dg` cycles through copies; a narrow bench
  here is a candidate until the model agrees, as on CUDA.
- **A queued launch is 1.5 µs and a stream wait about 50** (`hip_launch`).
  A graph replay costs a launch what a launch costs, so capture buys
  nothing. A copy from the host costs a wait however small it is: 53 µs for
  64 bytes from a slice, 19 from page-locked memory. Uploads of up to 16
  KiB therefore travel as the arguments of kernels that write them, 3 KiB
  a launch (2.3 µs for 128 bytes, 28 for 9 KiB against 188 copied).
- **The bus reads 28 GB/s, and a copy from host-resident memory is the
  host's.** A kernel reading mapped host memory in place gets 28.3 GB/s
  whole and 25–27 in a decode step's scattered runs, at 56 workgroups as
  at 4,096 (`hip_host_read`); coherent memory, read around the device's
  cache, 26. A copy from it is 28.3 GB/s, made on the calling thread
  before the call returns: events around it time nothing of it, and the
  host enqueues nothing meanwhile.
- **The compiler has 192 vector registers and spills past them** into
  scratch memory, inside loops. The attention scan issues its value loads
  after the score multiplies for that reason and no other.
- **The allocator rounds a request of up to 4 MiB to a power of two**, and
  to 64 KiB past that. Buffers from 128 KiB to 4 MiB that would lose a
  sixteenth or more are carved from 16 MiB slabs (`slab.rs`): 240 MiB on
  this model.
- **The Windows runtime keeps what is freed.** `hipFree` of 1,204 MiB in
  71 allocations gave 64 MiB back to the system by default; the rest
  stayed the process's until it exited. The backend sets
  `GPU_RESOURCE_CACHE_SIZE` to 64 MB unless the user has, after which the
  same test gives back 921 MiB and a server gives back a finished
  sequence's caches and an on-demand vision tower.
- **An allocation is not free on a hot path.** A one-element placeholder
  allocated and freed four times a looped layer cost a prefill pass 4%
  (1,325 → 1,380 tok/s at chunk 256 without it).
- **Constant tables in a kernel source load and work**, 256 KiB of one
  included.
- **A dispatch's padding is a tile an expert, so a small pass wants a
  small tile.** At the CUDA block's 128 slots a 256-row pass is 2,048
  pairs in 18,432 slots, and the expert scratch and the grouped GEMM's
  work are by the slot. A second block of four waves over 32 tokens is
  used up to 128 pairs an expert (`dev::dispatch_tile`): 190 MiB less and
  1,112 → 1,281 tok/s at 256 rows, level at 1,024.
- **The wave matrix multiply is not what bounds a GEMM; the lines its
  loads touch are.** Sixteen multiplies a step on operands in registers
  are 82–85 T MAC/s (`hip_wmma`), and with the activations loaded 77–79.
  Q8_0 weights loaded as stored, a lane a row, sixteen row fragments
  2,304 bytes apart: 8 streaming an 8,608-row matrix and 30–39 from
  cache. The same bytes with a 16-row tile's block of 32 contiguous
  (`Q8_RECORDS`: 512 bytes a tile a block and its sixteen scales
  together, a lane's one 16-byte load serving both steps of the block):
  44–52. The dense Q8_0 matrices are uploaded that way
  (`kernels::hgemm::q8_records`), read by the prefill GEMM and the decode
  GEMM alike and bit for bit what the stored rows give. `hip_hgemm`, 1,024
  tokens: the 8,608-row projection pack 0.78 → 0.52 ms, q or gate 0.33 →
  0.17, k or v 0.21 → 0.09; in the model the q, gate, k and v stage of a
  32,768-token prefill 7.6 → 6.2 s. Activations are the other way about:
  row-major they cost 5% and tile-major 16-by-16 nothing from cache, but
  a third of the rate once the tiles pass the cache (65,536 tokens).
- **An instance contracts every column it was built for.** The
  vector-dot products came at one column and at eight, a column past a
  pass's own reading the first and storing nothing: a window of two rows
  paid for eight in every dense product, and its experts for chunks of
  eight pairs that held one. At the narrowest of 1, 2, 3, 4 and 8 columns
  that holds the pass (`fit_width`), and a pair a chunk up to eight rows,
  a window of 2 / 3 / 4 / 8 rows went from 19.2 / 21.3 / 23.2 / 29.3 ms to
  12.1 / 14.3 / 16.5 / 27.2 (`bench_qwen4_hip --windows 10`, two interleaved
  rounds, a step 8.6–8.7 and a 512-row pass unchanged), and to 11.6 /
  13.8 / 16.0 / 26.3 with the last row's logits no longer made twice.
- **A wave-matrix product over low-bit weights is bound by decoding
  them, so a block decodes them once.** `gq`'s dense product
  (`gq_mma_dense`) is eight waves of 64 tokens by two tiles of 64 rows;
  every 128 `k` the waves of a row tile decode a share each into shared
  memory and then contract all of it, a lane decoding 32 values of one row
  from loads a word at a time, the next share's codes asked for before
  this one's contraction. When a wave decoded for its own 128 tokens, a
  `muse-glimmer` prefill piece of 512 (UD-IQ3_M) took 1.21 s; so, 0.41,
  and with k and v stacked under q (256 rows alone are two blocks) 0.38.
  A wave holds sixteen accumulators and no more: twenty, or sixteen beside
  two steps' activations, spill, and take two to six times as long. Each
  output's sum runs over `k` in the same order at any shape, so the logits
  hash the same. `qwen4exp`'s dense products are the same kernel, 2 to 2.7
  times faster timed alone at its shapes; its forward was not re-measured,
  its file not being on this host since.
- **A byte-wise negation is a dozen instructions; a dot product is one.**
  The IQ3 vector dots were at 425 GB/s of the 600 the Q4_K ones read, and
  stayed there with whole-word loads, activations shared between rows and
  the codebook in shared memory. `Σ ±g·y = dot(g ^ m, y) + dot(ones, y)`
  took them to 527–583 (`native/gq_wide.h`).
- **A small launch in a one-row step costs 5 to 10 µs** beside the 1.5 to
  queue it: the card drains and refills. A kernel whose output only the
  next product reads writes that product's q8_1 itself.
- **What a step reads across the bus, it reads again next step.** See
  "Host experts, cached" above: the experts a layer selects repeat, so 32
  slots a layer take two-thirds of the bus out of a step.
- **A loop over a wave's operands is unrolled by name or not at all.**
  The prefill GEMM's loop over four weight operands stayed a loop, its
  operands in scratch memory: an IQ2_S gate and up at 64 rows a wave took
  10.1 s of a prefill of 8,192 where unrolled (`#pragma unroll`) it takes
  2.7. Unrolled, that block is the better one for IQ2_S at 32-slot tiles
  (`dev::grouped_wide`): an activation load for four operands, not two,
  3.35 → 2.74 s; Q2_0 and NVFP4, half the contraction, are level or
  slower with it.

Measured and not kept:

| Tried | Result |
| --- | --- |
| The decode GEMM's unpack tables (Q2_0 by byte, IQ2_S by sign-and-magnitude pair) in the prefill GEMM | 830 tok/s against 880 by arithmetic at chunk 256, three interleaved pairs, with the loads conditional and again with them unconditional. A prefill wave's loads are a step at a time, and a table lookup behind each is a second wait |
| Chunks in groups for Q8_0, bf16 and NVFP4 in the decode GEMM | Dense Q8_0 37.5 → 39.5 µs; NVFP4 gate/up 83 → 154 µs, its unpack spilling registers once five chunks' operands are live. They have a kilobyte a chunk in flight already |
| One, three, four, six or CUDA's eight-and-four waves a block in the decode GEMM | 14.23, 13.67, 13.33, 13.52, 13.59 ms a step against 13.22 at two |
| Issuing the attention scan's value loads with its key loads | 2% slower than the element-at-a-time kernel at 32,768 keys and 3–7% at 127,000, by spilling; issued after the scores, 5% faster than it at both |
| Device-side graph replay of a decode step | 1.44–1.97 µs a launch replayed against 1.46–1.95 queued, three grid sizes |
| Sixteen or twenty-four iterations' loads ahead in the decode glue kernels (`DEC_AHEAD`) | 12.6–12.8 ms a step against 12.47 at eight |
| 32-bit offsets for the decode GEMM's codebook table loads, for scalar-base addressing | No change in a step |
| A grouped GEMM wave of one weight operand by eight token tiles at 128-slot tiles, an unpack for eight multiplies where it was for four | Gate and up 5.78–5.79 s → 6.27–6.31 and down 3.24–3.25 → 3.68–3.75 over a prefill of 16,384 at chunk 2,048, two interleaved pairs. The unpack is not what bounds it |
| 128 weight rows a wave (eight operands by two token tiles) for IQ2_S at 32-slot tiles | Gate and up 2.75 → 3.84 s over a prefill of 8,192 at chunk 1,024, two pairs: 26 scratch accesses, eight operands' unpacks past the register file, four at a time as well |
| The grouped GEMM's activations stored tile-major, 16 slots by 16 elements contiguous, by the gather and the activation kernel | Gate and up 2.67 s against 2.68 and down 1.94 against 1.96, one run: those loads were in cache already |
| The 256-row block at 128-slot tiles | IQ2_S gate and up 2.87–2.89 s against 2.84–2.88, and Q2_0 and NVFP4 down 2.99 against 1.59–1.61, chunk 2,048, two pairs |
| `qwen4exp`'s dense wave-matrix product (`gq_mma_dense`, 64 tokens by 32 rows a wave) at 128 tokens by 16 rows, and at 32 by 64 | `bench_qwen4_hip --depth 4096 --pass 512 --group 4`, two interleaved pairs each: 1,867–1,877 positions/s and 1,747–1,749 against 1,958–1,964. Its loops' operands are in registers as it is |
| `gq`'s shared-decode prefill block at other shapes (`bench_muse 512`, chunk 512, before the wider decoding: 0.439 s) | Four waves of 128 tokens by 32 rows 2.52 s, 64 tokens by 80 rows 2.66 (both spill); 64 by 48 0.55; four waves of 64 by 64, one or two row tiles, 0.55 and 0.49; sixteen of 32 by 64 0.45; one row tile 0.48. Sixteen waves of 64 over one row tile at 2,048 tokens, 2.24 s against 1.49 |
| Activations in 16 by 16 tiles for it | 0.418 s against 0.406: faster into `attn_output`, slower into the small matrices |
| `muse-glimmer`'s shared-decode prefill attention (`gm_attn_wide`) at other shapes, 250,000 positions, all thirteen full layers | Eight rows a block 351 ms, sixteen 306; sixteen, each step decoded twice, 345; two rows a wave 336–343, its accumulators past a wave's registers. It is bound by instructions: about 480 issue cycles a step a row, 256 of them the sixteen multiplies |
| Its softmax with the scale and log2 e in one fused operation, and no value product where every weight rounds to nothing | 177–178 ms against 167–168 at 131,072, two interleaved pairs, on claimed (uniform) keys; not tried on a text's |
| More spans for a `muse-glimmer` decode row at 131,072 | Full attention in a step, by stage, the merge as it is now: 128 spans 2.21 ms, 256 2.39, 512 3.19. Before the merge was rewritten 256 spans took 2.83–2.88 and 512 3.90 |
| A dense product's activations asked for a step ahead, or a turn's loads at constant offsets from one address | `bench_muse 512 4 1`, same bits: 930–936 tok/s ahead (971–973 with the weights loaded late) and 994–1,001 at constant offsets, against 1,405–1,421. The look-ahead's operands do not fit a wave's 192 registers and spill inside the loop (329–364 scratch instructions); why the offsets lose was not looked into |
| `muse-glimmer`'s query and key kernel (`gm_qk`) as nine groups of four heads, not one of 36 | A step level, 23.33–23.46 ms against 23.34–23.51, three interleaved pairs. All the step's small kernels are 1.3 ms of it (each kind skipped in turn), an empty launch 1.2 µs of its 570 |
| Two steps' activations loaded together in it | 0.93 s against 0.38: spills |
| Two, four or eight waves a block in `gq`'s dense product at 2, 4 and 8 columns, as its one-column instance has eight | A window of 2 / 4 / 8 rows 12.5 / 17.3 / 30.4 ms at two waves, 13.4 / 18.9 / 32.8 at four and 14.7 / 20.0 / 35.8 at eight, against 12.6 / 17.2 / 28.9 at one (`bench_qwen4_hip --windows 10`, one run each beside two of the baseline) |
| Expert chunks of two pairs, or of the window's rows, for a window of up to eight rows | 12.6 / 17.7 / 27.0 ms and 12.6 / 17.2 / 28.9 at 2 / 4 / 8 rows against 12.3 / 16.5 / 27.3 a pair a chunk: a window's pairs seldom share an expert |
| Starting the drafter's context at the prompt's last `--ctx-size-draft` rows, the rows before them never computed | First token after 356 s against 320–367 at 188,518 tokens; the context's cost was not what made that prefill slow |

### What is not here

- **A library GEMM.** rocBLAS and hipBLASLt ship with the SDK, not the
  driver, so `Hip` has no `Gemm` impl. The one place the engine served here
  uses one on CUDA, the vision tower, has a kernel of this backend's own.
- **The generic attention set's prefill half.** Only its one-row (decode)
  entry points exist, which is all the drafter calls. A prefill call fails
  naming the kernel.
- **The Qwen3 architectures.** The MoE dispatch and the int8 GEMMs are
  not ported, and `Qwen3.6-35B-A3B` at the target file's quantization is
  29.6 GiB of weights against this card's 16. The server refuses any
  model but `inkling2_loop`, `qwen4exp` and `muse-glimmer` at preflight.
  `qwen4exp` runs on the Gated DeltaNet sets (`gdn`, `gdn_chunked`), its
  own operations (`qwen4`) and `gq`, above; `muse-glimmer` on `gq` and
  `gq::GqMuse`.
- **Every bound has to be re-established.** The WHY and WHY NOT lists in
  [BENCHMARKS.md](BENCHMARKS.md) were measured on sm_75. Which of those
  entries carry over to `gfx1201` is unmeasured, except where "What bounds
  a kernel here" above says what was found instead.

### What this does not settle

- **Linux.** Library names for it are declared and were never loaded.
- **More than one device, or a 64-lane wavefront.** One card was available.
  That a call taking a stream needs no current device is read from the
  runtime's source, not measured.
- **Memory at a full-length sequence.** The figures above are for short
  requests; the 185,060-token prompt was run before the allocator and
  loader changes that lowered them, and has not been repeated since.
- **Decode at depth.** The decode step was tuned at 2,048 positions. The
  attention kernel alone was measured to 127,000 keys (2.80 ms a full
  layer at three rows, 515 GB/s of cache); a whole step at that depth was
  not.
- **Workgroup-processor mode.** Kernels are compiled for the mode the
  runtime runs by default, as `hiprtc` does; `-mcumode` was not compared.
- **`long`.** Integer widths follow the host ABI, so `long` is 32 bits when
  the engine runs on Windows. Kernel parameter lists are written in `int`
  and `long long`.

### Reproducing

```sh
cargo test --release -p llmcuda-hip                                  # conformance, dialect and kernel differentials, on device 0
cargo run --release -p llmcuda-hip --bin hip_probe                   # inventory and the streaming ceiling
cargo run --release -p llmcuda-engine --bin backends                 # every backend in the build, through the contract
cargo build --release -p llmcuda-server                               # the server: target/release/llmcuda
LLMCUDA_INKLING_MODEL=<file> cargo test --release -p llmcuda-engine --no-default-features --features hip --test inkling_device_reference

cargo run --release -p llmcuda-hip --bin hip_launch                  # what a launch, a wait, a replay and a small copy cost
cargo run --release -p llmcuda-hip --bin hip_wmma                    # the wave matrix multiply alone, and with each operand loaded each way
cargo run --release -p llmcuda-hip --bin hip_hgemm                   # the prefill GEMM over Q8_0 as stored and in records, every plan
cargo build --release -p llmcuda-engine --no-default-features --features hip --bins   # bench_inkling, bench_inkling_dg, bench_inkling_attn, bench_muse, bench_qwen4_hip
LLMCUDA_MODEL=<file> LLMCUDA_CACHE_TYPE_K=q8_0 LLMCUDA_CACHE_TYPE_V=q8_0 LLMCUDA_HOST_EMBEDDINGS=1 \
  LLMCUDA_BENCH_CHUNK=256 target/release/bench_inkling 2048 64 1     # LLMCUDA_PROFILE=1 for the stages
LLMCUDA_HIP_ASM_DIR=<dir> target/release/bench_inkling_dg            # and each kernel source's assembly in <dir>

LLMCUDA_QWEN4_MODEL=<shard 1> cargo test --release -p llmcuda-engine --no-default-features --features hip --test hip_qwen4_reference
target/release/bench_qwen4_hip <shard 1> --depth 4096 --pass 512 --steps 32 --engram mapped
```

On a host with no HIP runtime the tests skip with a printed message and
`hip_probe` exits non-zero.
