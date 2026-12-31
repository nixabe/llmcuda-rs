# llmcuda-rs

An LLM inference server written in Rust. One process serves a GGUF model from
every GPU in the machine, and the cards share what they have already computed:
a prompt that one card has read does not have to be read again by the next. A
model too large for one card can be split over several.

It runs on NVIDIA GPUs (CUDA, Turing or newer) and on AMD GPUs (HIP), and
speaks the OpenAI and Anthropic APIs.

> **Experimental.** This project was built entirely by AI agents. It has been
> tested on three machines, two with NVIDIA cards and one with an AMD card, and
> is not production-ready. Expect bugs.

## Features

- **One prefix cache for all cards.** A system prompt or a long conversation
  is kept after its first use and resumed from there. The cache lives in host
  memory; some models can also keep it in VRAM.
- **Requests go where they start soonest.** The router weighs what each card
  has cached, how fast it is and how busy it is.
- **One model over several cards**, by layers or by tensors, for models written
  for it: today Hy4.1-flash.
- **Up to a million tokens in one conversation** on Muse Glimmer, Hy4.1-flash
  and NemoChonk, on the cards below.
- **Long prompts do not freeze other chats.** While someone is generating, a
  new prompt is loaded in short steps between their tokens.
- **Works with existing clients.** Chat completions, completions, responses
  and messages endpoints, with streaming, reasoning, tool calls and an optional
  API key.
- **Images** on most models, and video on Muse Glimmer and Qwen4.
- **Speculative decoding** with n-gram lookup, the model's own MTP head or a
  trained drafter, depending on the model.
- **A desktop app** that starts the server and monitors the GPUs, for those
  who would rather not use a terminal.

## Models

| Model | Tested files | NVIDIA | AMD |
| --- | --- | :---: | :---: |
| [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | `UD-Q6_K_XL` | ✓ | |
| [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | `UD-Q8_K_XL` | ✓ | |
| [K2-Horizon-MoVA-36B-A4B](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B-GGUF) (text only) | `Q4_K_M`, `Q6_K` | ✓ | |
| [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `UD-Q4_K_M`; AMD: `UD-IQ2_S` | ✓ | ✓ |
| [Muse Glimmer 1.5 30B](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | `UD-Q4_K_XL`; AMD: `UD-IQ3_M` | ✓ | ✓ |
| [Inkling 2 Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | `UD-Q4_K_XL`, `UD-Q8_K_XL`; AMD: [a 2-bit requant](docs/MODEL.md#fitting-256k-positions-in-16-gib) | ✓ | ✓ |
| [Hy4.1-flash](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (over two cards) | `IQ3_S` | ✓ | |
| [NemoChonk Nano 95B A7B](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) | `IQ3_S`; over two cards: [`Q4_K_M`, `MXFP4_MOE`](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) | ✓ | |
| [Clef-Flash](https://huggingface.co/ggml-org/Clef-Flash-GGUF) (decision model, not chat) | `Q8_0` | ✓ | |

Qwen3.6-35B-A3B is the model the engine is tuned for. Other architectures are
refused at startup. [docs/MODEL.md](docs/MODEL.md) says what works for each
model and which formats it reads.

## Hardware

| | NVIDIA | AMD |
| --- | --- | --- |
| Tested on | 3× and 1× Quadro RTX 8000 (48 GB, Turing), Linux | 1× Radeon RX 9070 (16 GB, RDNA 4), Windows 11 |
| Needs | NVIDIA driver, and NVRTC from CUDA 12.4 | Radeon display driver |

One binary covers both. It looks for cards when it starts, not when it is
built, and `--backend cuda` or `--backend hip` keeps it to one kind. NVIDIA is
the main target; the state of the AMD side is in
[docs/TOOLCHAIN.md](docs/TOOLCHAIN.md#hip-the-amd-backend).

## Build and run

You need [rustup](https://rustup.rs); the repository selects its own
toolchain.

```sh
cargo build --release

# Qwen3.6-35B-A3B, about 30 GB
hf download unsloth/Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf --local-dir models

./target/release/llmcuda -m models/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf
```

The server listens on `127.0.0.1:8000`:

```sh
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

Common options are `-c` for the context each card holds, `-s` for how many
requests share it, and `--mmproj` for image input. Every option can also be
set by an environment variable; [docs/CLI.md](docs/CLI.md) has them all.

The two largest models have settings of their own for one long conversation:
614,400 tokens with images, on two cards and some 40 GiB of host memory for
Hy4.1-flash, and on one card and with drafting for NemoChonk:

```sh
llmcuda -m Hy4.1-flash-IQ3_S-00001-of-00002.gguf --split-mode tensor --split-cards 2 \
  -c 614400 -s 1 --cache-ram 4GiB --engram mmap --engram-preload --engram-lock \
  --mmproj mmproj-Hy4.1-flash-Q8_0.gguf

llmcuda -m NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --spec-type draft-mtp --spec-draft-model mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -c 614400 -s 1 -ctk q8_0 -ctv q8_0 -pc 2048
```

`--engram-lock` needs an unlimited `ulimit -l` (Docker: `--ulimit memlock=-1`);
without it the table can be pushed out of memory by other programs.
[docs/MODEL.md](docs/MODEL.md#hy41-flash-hy_v4_flash) says what each option is
for, how to add Hy4.1-flash's drafter, and how to get its full 1,048,576 tokens.
NemoChonk's larger `Q4_K_M` and `MXFP4_MOE` run over two cards, with
[commands of their own](docs/MODEL.md#q4_k_m-over-two-cards).

There is also a [container](docs/DOCKER.md) for NVIDIA hosts
(`docker compose up --build`) and the [desktop app](docs/GUI.md)
(`cargo build --release -p llmcuda-gui`).

## Architecture

```
              HTTP API
                 |
               router
        +--------+--------+
        |        |        |
      GPU 0    GPU 1    GPU 2     a full copy of the model on each
        |        |        |
        +--------+--------+
                 |
       shared prefix cache        in host memory
```

Each card runs on its own and never waits for another while generating: the
model is replicated, not split, so it has to fit on one card. Running one
server per GPU would work the same way, except that each would keep a private
cache and compute every shared prompt again. That is the reason for a single
process.

`--split-mode layer` or `tensor` shares one copy between cards instead, and
those cards then work as one. It is for a model that fits no card whole, and
the model has to be written for it, as Hy4.1-flash and NemoChonk are
([docs/CLI.md](docs/CLI.md#one-model-on-several-cards)).

Two limits: cards of different vendors do not share a cache, and Muse Glimmer,
Hy4.1-flash and NemoChonk (on AMD, Qwen4 too) resume a conversation only on
the card, or the cards, that ran it.
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) goes further.

## Performance and accuracy

The baseline is llama.cpp at its best settings, not its defaults. Results,
method and what has yet to be re-measured are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#current-standing).

Accuracy comes before speed: kernels are tested against CPU reference
implementations, and models against captured reference results. See
[docs/TESTING.md](docs/TESTING.md).

## Documentation

- **Using it:** [options](docs/CLI.md), [HTTP API](docs/API.md),
  [Docker](docs/DOCKER.md), [desktop app](docs/GUI.md),
  [MCP servers](docs/MCP.md)
- **How it works:** [architecture](docs/ARCHITECTURE.md),
  [models](docs/MODEL.md), [cache](docs/CACHE.md),
  [scheduler](docs/SCHEDULER.md), [kernels](docs/KERNELS.md),
  [benchmarks](docs/BENCHMARKS.md)
- **Working on it:** [contributing](CONTRIBUTING.md),
  [development setup](docs/DEVELOPMENT.md), [testing](docs/TESTING.md),
  [toolchain](docs/TOOLCHAIN.md), [rules for AI agents](AGENTS.md)

The rest is in [docs/](docs).

## License

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights are not
included and keep their publishers' terms.
