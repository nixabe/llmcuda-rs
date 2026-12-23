# llmcuda-rs

A single-process inference engine with cross-GPU prefix-cache sharing,
optimized for Turing (sm_75) and limited models. It runs on NVIDIA GPUs
through CUDA and on AMD GPUs through HIP (ROCm); the HIP backend serves a
narrower set of models — see [Hardware](#hardware).

> **Experimental.** This project was built entirely by AI agents. It is not
> production-ready and has been tested on two machines only, one per backend.
> Expect bugs.

## Status

- **Faster than llama.cpp at its own best settings** in every measured
  Qwen3.6 and K2-Horizon cell. Qwen3.6 was measured on one card with three
  sequences: prefill 512–128K, decode 2K and 32K. Qwen3.8-27B is ahead or
  level. Numbers are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- **Accuracy is a hard gate.** Output matches llama.cpp's argmax on captured
  golden data, and a sequence decodes bit-identically batched or alone. No
  speedup was bought with a looser tolerance.
- **Serves OpenAI and Anthropic APIs:** completions, chat completions,
  responses and messages. Streaming, sampling, tool calls and an optional API
  key work in every dialect, and images with `--mmproj`.

## Models

The architecture comes from the file's `general.architecture`; nothing is
inferred from tensor shapes.

| Model | Architecture | Notes |
| --- | --- | --- |
| [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | `qwen35moe` | The tuned target, `unsloth` `UD-Q6_K_XL` |
| [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | `qwen35` | Dense sibling |
| [K2-Horizon-MoVA-36B-A4B](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B-GGUF) | `k2-horizon` | Q4_K_M and Q6_K; see [MODEL.md](docs/MODEL.md#k2-horizon) |
| [Clef-Flash](https://huggingface.co/ggml-org/Clef-Flash-GGUF) | `clef` | Decision model, served on `/v1/systemone` only |
| [Inkling 2 Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | `inkling2_loop` | `UD-Q4_K_XL` and `UD-Q8_K_XL`. Chat with thinking, tool calls, images (`--mmproj`), the prefix cache, n-gram speculation and the trained DSpark drafter, on every endpoint — see [MODEL.md](docs/MODEL.md#inkling-2-mini). A requantized two-bit file serves one 262,144-position sequence with the drafter in under 16 GiB: [how, and what it costs](docs/MODEL.md#fitting-256k-positions-in-16-gib) |
| [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `qwen4exp` | `UD-Q4_K_M`. Text chat and tool calls, with the Engram table in host RAM or VRAM (`--engram`), sparse attention past 2,048 positions, batched decode, prefix reuse, images (`--mmproj`) and MTP drafting (`--spec-type draft-mtp`) — all three run on the CUDA build; images and MTP drafting not yet run on HIP. [How it stands against llama.cpp](docs/BENCHMARKS.md#qwen4-35b-a3b-qwen4exp) — see [MODEL.md](docs/MODEL.md#qwen4-35b-a3b-qwen4exp) |
| [Muse Glimmer 1.5 30B](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | `muse-glimmer` | `UD-Q4_K_XL` on CUDA. Text chat with reasoning and tool calls, batched decode and prefix reuse; three sequences of 524,288 positions on one card, or one of its whole 1,048,576; DFlash2 speculative decoding, which changes no token (or, opt-in, drafts for three sequences at once in the tensor-core product's tokens). On CUDA images and video with `--mmproj`, and no quantized KV cache. On HIP, a 3-bit quant (`UD-IQ3_M`) with q8_0 full-attention caches, 262,144 positions on one 16 GiB card; or 131,072 beside the DFlash2 drafter; or images (`--mmproj`) with 131,072 positions (Q8_0 projector) or 196,608 (Q4_K_M) ([TOOLCHAIN.md](docs/TOOLCHAIN.md#muse-glimmer-on-this-card)). [How it stands against llama.cpp](docs/BENCHMARKS.md#muse-glimmer-15-30b-muse-glimmer) — see [MODEL.md](docs/MODEL.md#muse-glimmer-15-30b-muse-glimmer) |

## Why one process

Three `llama-server` processes, one per card, each keep a private prefix
cache. A shared system prompt is cached three times, and a request sent to the
wrong replica pays full prefill. In one address space the shared cache is a
radix tree behind a lock. Resubmitting a 25,136-token prompt takes 0.3 s warm
against 9.7 s cold, 32× faster to first token.

## Architecture

```
+-- single process, one address space -------------------------+
|   HTTP / admission queue                                     |
|            |                                                 |
|   cache-aware router  -- score(w) = a*prefix_match(w)        |
|            |                       - b*queued_tokens(w)      |
|            |                       - c*kv_utilization(w)     |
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

Each worker holds a full copy of the model; the three are replicas sharing a
host-side prefix cache, not a tensor-parallel split. Workers never touch each
other's device memory: no P2P, no NCCL, nothing crosses PCIe on the decode
path.

## Hardware

Two backends, each tested on one machine:

| | CUDA (the tuned target) | HIP (ROCm) |
| --- | --- | --- |
| GPUs | 3× Quadro RTX 8000: 48 GB, sm_75 (Turing), 672 GB/s | 1× Radeon RX 9070: 16 GiB, `gfx1201` (RDNA 4), 640 GB/s pin rate |
| Host | Linux, 125 GB RAM, 20 vCPU | Windows 11 |
| Runtime | CUDA 12.4 | HIP 7.x and comgr 3.x from the Radeon display driver; no SDK |
| Models | All of the table above | `inkling2_loop` only, with its drafter and image input |

Every performance number in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) is a
CUDA number unless it says otherwise. What was run and measured on HIP is in
[docs/TOOLCHAIN.md](docs/TOOLCHAIN.md#hip-the-amd-backend).

Turing has no `cp.async`, so double-buffering is done by hand. Its tensor
cores offer fp16 `m16n8k8` and int8 `m8n8k16` MMA. Why the model's shape
drives the design is in [docs/MODEL.md](docs/MODEL.md);
`cargo run -p llmcuda-model --example budget` prints VRAM and bandwidth
tables for any context length.

## Build and run

```sh
cargo build --release --workspace
cargo test --workspace --release                        # device tests skip without a GPU, and say so
cargo run --release -p llmcuda-cuda --bin probe         # device inventory and sm_75 gate
cargo run --release -p llmcuda-server -- --model path/to/model.gguf   # serves on 127.0.0.1:8000
docker compose up --build                               # container: models mounted, images enabled
```

Device backends are features of `llmcuda-engine` and `llmcuda-server`:
`cuda` for NVIDIA GPUs and `hip` for AMD's. The default, `all`, is both:
neither needs its vendor's SDK to build, and each finds its driver when the
program runs, so one `llmcuda` serves on either kind of host. On one with both
it serves from every card that runs the model, behind one router; `--backend`
keeps it to one kind. `--no-default-features --features cuda` (or `hip`)
builds one alone.
**Three models run on HIP, on one card**, a Radeon RX 9070:
`inkling2_loop` (Inkling 2 Mini) with its drafter and image input,
`qwen4exp` (Qwen4-35B-A3B, `UD-IQ2_S`, its n-gram table in host memory or
read from the file) and `muse-glimmer` — and no other Qwen architecture;
see [docs/TOOLCHAIN.md](docs/TOOLCHAIN.md#hip-the-amd-backend).

```sh
cargo run --release -p llmcuda-engine --bin backends                  # every backend in the build and its devices
cargo run --release -p llmcuda-hip --bin hip_probe                    # HIP inventory and the card's measured streaming rate
cargo run --release -p llmcuda-server -- --backend hip --model path/to/inkling.gguf   # the server on AMD cards alone
```

The workspace builds and tests without a GPU; that is what CI runs. Tests
that need the real model read `$LLMCUDA_MODEL`. Every binary takes
`--log-level info | debug | trace`. Options are documented in
[docs/CLI.md](docs/CLI.md), endpoints in [docs/API.md](docs/API.md) and the
container in [docs/DOCKER.md](docs/DOCKER.md).

## Documentation

| | |
| --- | --- |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | **Start here for performance:** the current standing, and why / why not |
| [AGENTS.md](AGENTS.md) | Instructions for AI agents and the binding design rules |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Setup, workflow, logging, commit conventions |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Component design and scope |
| [docs/MODEL.md](docs/MODEL.md) | Model structure, VRAM and bandwidth analysis |
| [docs/CACHE.md](docs/CACHE.md) | The two-group cache and prefix sharing |
| [docs/SCHEDULER.md](docs/SCHEDULER.md) | Chunked prefill, admission, preemption |
| [docs/KERNELS.md](docs/KERNELS.md) | Kernel inventory and porting notes |
| [docs/OPTIMIZATION.md](docs/OPTIMIZATION.md) | The performance model and the remaining work |
| [docs/OPTIMIZATION_CAMPAIGN.md](docs/OPTIMIZATION_CAMPAIGN.md) | The finished optimization campaign, against the original |
| [docs/TESTING.md](docs/TESTING.md) | Differential harness and numerics thresholds |
| [docs/ORACLE.md](docs/ORACLE.md) | Capturing llama.cpp's logits as a test oracle |
| [docs/API.md](docs/API.md) | HTTP endpoints, streaming, authentication |
| [docs/CLI.md](docs/CLI.md) | Server command-line options |
| [docs/DOCKER.md](docs/DOCKER.md) | Running the container image |
| [docs/GUI.md](docs/GUI.md) | The desktop launcher and monitor |
| [docs/MCP.md](docs/MCP.md) | Calling tools on configured MCP servers |
| [docs/SANDBOX.md](docs/SANDBOX.md) | Sandboxed tool calls for Rust harnesses |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Environment, reference checkouts, the llama.cpp baseline |
| [docs/MILESTONES.md](docs/MILESTONES.md) | Milestone plan and status |
| [docs/TOOLCHAIN.md](docs/TOOLCHAIN.md) | Toolchain gate, the cudarc decision, and the HIP backend |
| [docs/HARDCODING.md](docs/HARDCODING.md) | Audit of model-dependent constants |

## License

Apache-2.0; see [LICENSE](LICENSE), [NOTICE](NOTICE) and
[docs/LICENSE.md](docs/LICENSE.md). Model weights are not distributed here
and keep their publishers' terms.
