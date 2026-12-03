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

`llmcuda-hip` answers the backend contract with AMD's HIP runtime. **One
model is served from it, on one card:** `inkling2_loop` (Inkling 2 Mini) on a
Radeon RX 9070, with its DSpark drafter (`--spec-type spec-dflash`) and its
vision tower (`--mmproj`). The Qwen architectures have no kernels here.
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
| Conformance | Every `conformance` check but the library GEMM's — device, buffers, kernel launch, events, graph capture — and eight tests of the backend's own pass; 12 consecutive runs without a failure |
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
  plain dialect — the DSpark glue — is compiled as the launcher carries it.
- **The engine and server are packages, not features.** Serving from another
  backend means linking another engine under the names the source imports,
  and a Cargo feature cannot rename a dependency. `llmcuda-engine-hip` and
  `llmcuda-server-hip` have no source: they are `llmcuda-engine`'s and
  `llmcuda-server`'s, built with `llmcuda-hip` linked in the CUDA crate's
  place and without the `qwen` feature. The `hip` *feature* of the CUDA
  engine and server is only the device inventory.

### What was run on the model

`Inkling-2-Mini-LV-IQ2_S.gguf` (10.44 GB; the low-VRAM recipe of
`tools/requant/inkling_low_vram.py`), on the machine above.

| | |
| --- | --- |
| Kernel differentials | The engine's own test files for the layer ops, fp16 GEMM, low-bit expert GEMMs, Inkling attention and decode glue pass on the card |
| Forward against the CPU reference | All 48 layer applications, the final state and the logits within the floors the CUDA device is held to; same argmax (`inkling_device_reference`) |
| Serving | `llmcuda-hip -s 1 -c 200704 --cache-type-k q8_0 --cache-type-v q8_0 --host-embeddings --prefill-chunk 256` loads and answers; a 185,060-token prompt was prefilled and a fact from its first line recalled |
| Determinism | Greedy output identical across repeats, across a resumed prefix, and between prefill chunks of 256 and 96, on three prompts |
| Memory | 13.65 GiB budgeted of 15.92 GiB at 200,704 positions; 13.2–13.5 GiB dedicated in use, by the OS counter, during the runs above |
| Drafter | `--spec-type spec-dflash --spec-dflash dspark-Inkling-2-Mini-Q8_0.gguf --spec-draft-n-max 7 --ctx-size-draft 32768`: output identical to plain decoding on three prompts of 400 tokens. Its kernels pass `attention_decode_differential` and `dspark_kernels_differential`; `inkling_dspark`'s sliding-cache case passes over 17,900 positions, on both sides of the generic decode attention's 16,384-key switch |
| Image input | `--mmproj mmproj-F16.gguf` (`unsloth/Inkling-2-Mini-GGUF`): the device tower against the CPU reference at three image sizes, cosine 0.99999 (`inkling_vision`); through the server, two generated pictures (a red disc on blue, the digits "7 3 9") answered correctly and identically on repeat |

What that does not cover: the llama.cpp comparison (`inkling_forward`,
`inkling_serve` and `inkling_dspark`'s tap test skip here, there being no
capture for this file), so the bit-exact chunking and prefix-resume
assertions in them have not run on HIP, nor has the drafter's acceptance
been compared with llama.cpp's; more than one slot; and image quality
beyond two pictures. The native kernels are first versions — direct global
loads in the GEMMs, values gathered an element at a time in attention, a
planner tuned for 72 SMs — and which bound each is under on `gfx1201` is
unmeasured.

### What is not here

- **A library GEMM.** rocBLAS and hipBLASLt ship with the SDK, not the
  driver, so `Hip` has no `Gemm` impl. The one place the engine served here
  uses one on CUDA, the vision tower, has a kernel of this backend's own.
- **The generic attention set's prefill half.** Only its one-row (decode)
  entry points exist, which is all the drafter calls. A prefill call fails
  naming the kernel.
- **The Qwen architectures.** Gated DeltaNet, the MoE dispatch and the int8
  GEMMs are not ported, and `Qwen3.6-35B-A3B` at the target file's
  quantization is 29.6 GiB of weights against this card's 16.
  `llmcuda-hip` refuses any model that is not `inkling2_loop` at preflight.
- **Every bound has to be re-established.** The WHY and WHY NOT lists in
  [BENCHMARKS.md](BENCHMARKS.md) were measured on sm_75. Which of those
  entries carry over to `gfx1201` is unmeasured for every one of them.

### What this does not settle

- **Linux.** Library names for it are declared and were never loaded.
- **More than one device, or a 64-lane wavefront.** One card was available.
  That a call taking a stream needs no current device is read from the
  runtime's source, not measured.
- **Graph replay.** Capture and replay are correct; what a replay costs
  against the launches it replaces is unmeasured.
- **Workgroup-processor mode.** Kernels are compiled for the mode the
  runtime runs by default, as `hiprtc` does; `-mcumode` was not compared.
- **`long`.** Integer widths follow the host ABI, so `long` is 32 bits when
  the engine runs on Windows. Kernel parameter lists are written in `int`
  and `long long`.

### Reproducing

```sh
cargo test --release -p llmcuda-hip                                  # conformance, dialect and kernel differentials, on device 0
cargo run --release -p llmcuda-hip --bin hip_probe                   # inventory and the streaming ceiling
cargo run --release -p llmcuda-engine --bin backends --features hip  # every backend in the build, through the contract
cargo build --release -p llmcuda-server-hip                          # the server: target/release/llmcuda-hip
LLMCUDA_INKLING_MODEL=<file> cargo test --release -p llmcuda-engine-hip --test inkling_device_reference
```

On a host with no HIP runtime the tests skip with a printed message and
`hip_probe` exits non-zero.
