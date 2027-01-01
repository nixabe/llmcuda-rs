# Model structure and resource budgets

Everything here derives from
[`llmcuda_model::ModelConfig`](../crates/llmcuda-model/src/config/mod.rs). Run the
tables yourself:

```sh
cargo run -p llmcuda-model --example budget
```

## Qwen architectures

The two Qwen models share the hybrid layer pattern, the
tokenizer, the partial rotary geometry and the vision tower, and differ in the
feed-forward block and in every width:

| | `qwen35moe` | `qwen35` |
| --- | --- | --- |
| Model | Qwen3.6-35B-A3B | Qwen3.8-27B |
| Feed-forward | 256 experts, 8 routed + 1 gated shared | one dense SwiGLU MLP |
| Layers (+ MTP) | 40 (+1) | 64 (+1) |
| Hidden | 2048 | 5120 |
| GDN heads | 32 V, 16 QK, head dim 128 | 48 V, 16 QK, head dim 128 |
| Attention heads | 16 Q, 2 KV, head dim 256 | 24 Q, 4 KV, head dim 256 |
| FFN intermediate | 512 per expert | 17,408 |
| Total / active params | 35 B / ~3 B | 27 B / 27 B |
| KV per token, f16 | 20 KiB (10 layers) | 64 KiB (16 layers) |
| GDN state per sequence | ~60 MiB (30 layers) | ~144 MiB (48 layers) |

`ModelConfig::from_gguf` selects semantics from `general.architecture`, one of
[`ARCHITECTURES`](../crates/llmcuda-model/src/architecture.rs), and reads
geometry from architecture-scoped GGUF metadata. For these two that is layer
count minus MTP blocks, hidden width, attention and GDN heads, rotary width,
hybrid interval, FFN dimensions, and native context. Vocabulary size comes from
`tokenizer.ggml.tokens`. Tensor shapes are then checked by `WeightSchema`; they
do not select the architecture.

The named constructors and `for_architecture` remain reference presets for
tests and budget examples. Loading does not use their dimensions or marketing
parameter counts. Loaded configurations use native context as the context
budget, without assuming a preset's YaRN extension; GDN chunk length remains
an engine tuning choice. Missing or malformed required metadata fails loading.
The family default for an absent attention interval is four; an absent MTP
count means zero, following llama.cpp.

This is geometry-driven loading within the implemented architectures,
not support for arbitrary GGUF architectures. The current representation requires
whole hybrid periods, matching attention K/V head widths, at most one MTP
block, and one shared MoE expert with the routed expert width. Explicit recurrent
layer arrays must agree with the periodic layout. Kernel and tensor-format
constraints still apply; new model sizes need GPU differential validation.
MTP serving requires both `--spec-type draft-mtp` and the complete declared
MTP block's tensor set. If those weights are absent or incomplete, startup
logs that MTP is disabled and uses ordinary decode, with no draft token budget
or MTP weight/cache allocation. Tensor availability never enables MTP by itself.
The metadata's MTP count still excludes that block from the main transformer
stack even when an export strips its weights.

## K2-Horizon

[IFM's K2-Horizon-MoVA-36B-A4B GGUF](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B-GGUF)
is supported in Q4_K_M and Q6_K. Q4_K_M is a mixed file: each projection's
own GGUF type selects its dequantization, including Q6_K down projections.
The architecture is explicitly `k2-horizon`; tensor shapes never select it.

| Property | Value |
| --- | --- |
| Layers / hidden / vocabulary | 48 / 2560 / 250624 |
| Attention | 32 query heads, 8 KV heads, dimension 128 |
| Rotary | all 128 dimensions, Neox ordering, base 10000000 |
| First three layers | ordinary values; dense SwiGLU, intermediate 6144 |
| Remaining layers | 64 value experts, top 4; 100 FFN experts, top 8 |
| FFN expert / shared width | 768 / 768; one ungated shared expert |
| Normalization | two contiguous RMS groups, epsilon 0.000001 |
| Attention gate | separate projection; softplus with beta ln(2) |
| Router | sigmoid; bias affects selection only; normalize then scale by 2.5 |
| Value aggregation | SiLU on each selected projection before weighted summation |
| KV per token | 192 KiB across all 48 layers at `f16`; 102 KiB with `--cache-type-k q8_0 --cache-type-v q8_0` |
| Resident after load | one idle card at default flags: 22.7 GiB (Q4_K_M) or 31.6 GiB (Q6_K), before any KV; the input embedding is read from mapped host memory |
| Recurrent state / MTP | none / none |
| Native context | 524288 tokens; usable context depends on allocated memory |

Serve either file with the usual `--model` flag. Choose a context that fits
alongside the weights: 8192 tokens require 1.5 GiB of KV per sequence, or
816 MiB with a `q8_0` cache. Every layer is attention, so K2's KV is about ten
times Qwen3.6's per token, and a `-c` sized for Qwen3.6 does not fit; the
preflight's VRAM line says by how much. The `q8_0` cache (K2 only) is what
buys context back; its cost is measured in
[BENCHMARKS.md](BENCHMARKS.md#kv-cache-q8_0-is-capacity-not-a-default).
For example:

```sh
cargo run -p llmcuda-server --release -- --model /absolute/path/model.gguf \
  --ctx-size 8192 --slots-per-worker 1 --prefill-chunk 64 --cache-ram 0
```

Chat uses the file's IFM template and special tokens; `--no-jinja` is rejected
for this architecture. Raw completions add the file's BOS token. Both IFM
end-of-text and end-of-turn tokens stop generation. IFM XML tool calls are
parsed; the Qwen tool grammar does not constrain IFM calls.

The numerical semantics follow the publisher's llama.cpp fork,
[`src/models/k2-horizon.cpp`](https://github.com/MBZUAI-IFM/llama.cpp/blob/model/K2Horizon/src/models/k2-horizon.cpp),
including final grouped normalization. CPU
references and GPU differential tests cover the new operations. Real-weight
validation is opt-in:

```sh
CUDA_VISIBLE_DEVICES=0 LLMCUDA_K2_MODEL=/absolute/path/model.gguf \
  cargo test -p llmcuda-engine --release --test k2_model k2_full_model -- --nocapture
```

Set `LLMCUDA_K2_GOLDEN` to a capture from the publisher's fork using
`tools/oracle/capture.cpp` to also compare all block boundaries and final logits.
Capture the fixed prompt and K2 waypoint names:

```sh
CUDA_VISIBLE_DEVICES=0 capture /absolute/path/model.gguf /tmp/k2-golden.bin \
  'The capital of Japan is' 'l_out-.*,result_norm,result_output'
```

Captures and model weights stay outside version control. K2 throughput, decode
latency and the publisher comparison are recorded in
[Current standing](BENCHMARKS.md#k2-horizon-on-one-card). Qwen3.6 remains the
performance target.

The rest of this document describes `qwen35moe` unless stated otherwise.

The remaining serving-path assumptions and their treatment are listed in
[the model-dependent constants audit](HARDCODING.md). Auxiliary vision and
DFlash configuration now comes from each auxiliary file's own GGUF metadata.

## Structure

| Property | Value |
| --- | --- |
| Total / active params | 35B / ~3B |
| Layers | 40 |
| Hidden layout | 10 × ( 3 × (Gated DeltaNet → MoE) + 1 × (Gated Attention → MoE) ) |
| Gated DeltaNet layers | 30 |
| Gated Attention layers | 10 |
| Hidden dimension | 2048 |
| GDN heads | 32 V, 16 QK — head dim 128 |
| Attention heads | 16 Q, 2 KV — head dim 256, RoPE dim 64 (25%) |
| MoE | 256 experts, 8 routed + 1 shared, expert intermediate 512 |
| Vocabulary (untied) | 248,320 in and out |
| MTP | trained multi-step |
| Context | 262,144 native, 1,010,000 with YaRN |

`verify::check_config` re-derives the parameter count from these fields and
rejects anything outside a plausible band, which catches a transcription error
in a field that is individually plausible — setting `hidden_size` to 4096, for
instance.

### Three consequences

1. **MoE is on every layer**, including all 30 GDN layers. No dense-layer
   shortcut.
2. **Only 10 layers hold growing KV.** A 384K pool costs 7.5 GiB, not the
   30 GiB a full-attention 35B would need.
3. **30 layers hold fixed-size recurrent state** — ~2 MiB per layer, ~60 MiB
   per sequence, constant regardless of position.

## Verified against the real file

The following were checked against
`Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf` (32.6 GB, 753 tensors, 55 metadata keys)
rather than taken on trust.

| Quantity | `ModelConfig` | Real GGUF | Verdict |
| --- | --- | --- | --- |
| Embeddings (in + out) | 1.017 B | 1.017 B | **exact** |
| LM head alone | 0.509 B | 0.509 B | **exact** |
| Expert weights | 32.338 B | 32.212 B | +0.39% |
| Total (text path) | 34.660 B | 34.661 B | **−0.001%** |

These are now produced by a test rather than by hand:
`llmcuda_model::weights::WeightSchema` derives every expected tensor name and
shape from `ModelConfig` alone, and
`crates/llmcuda-model/tests/real_model_weights.rs` resolves it against the file.
All 753 tensors match, with none left unclaimed.

Tensor type histogram: `q6_K` 80 tensors / 16.41 GiB, `q8_0` 303 / 13.86 GiB,
`f32` 368 / 0.10 GiB, `bf16` 2. Total tensor data 30.36 GiB.

**Quantization is mixed.**
The LM head *and the projections* are Q8_0. That matters for the bandwidth
arithmetic below.

It is also mixed *within the expert stacks*, which an earlier revision of this
document got wrong by calling them simply "Q6_K". Verified tensor by tensor
against the file's directory, not inferred:

| Expert tensor | Blocks 0–38 | Block 39 | Block 40 (MTP) |
|---|---|---|---|
| `ffn_gate_exps` | `q6_K` | **`q8_0`** | `q6_K` |
| `ffn_up_exps` | `q6_K` | **`q8_0`** | `q6_K` |
| `ffn_down_exps` | `q8_0` | `q8_0` | `q8_0` |

That accounts for the histogram exactly: 80 `q6_K` tensors is 40 blocks × 2
(gate and up) with block 39 excluded, and the 41 down projections plus block
39's gate and up are 43 of the `q8_0` count.

Two consequences, both load-bearing:

- A dequantization prologue that hard-codes Q6_K reads every expert down
  projection as garbage. The format must travel with the pointer — see
  `QuantTensor` in `crates/llmcuda-cuda/src/kernels/moe/`.
- Nothing may assume a uniform format *per layer* either. Block 39 is the
  counterexample, and it sits between two blocks that do match the pattern, so
  a spot check on layers 0 and 20 would miss it.

The shared-expert tensors (`ffn_*_shexp`) are Q8_0.

### Which formats the engine actually reads

The rule above — the format travels with the pointer — is about not *assuming*
a format. This is the complement: which formats each kernel family has a
reader for at all. They are not the same set, and the gap decides whether a
given GGUF loads.

| Consumer | Reads | Does not read |
| --- | --- | --- |
| MoE experts and shared expert (`kernels::moe`, `ExpertQuant`) | Q6_K, Q8_0, Q4_K, Q5_K, Q4_0 | f16, bf16, f32 |
| LM head and attention projections at decode (`kernels::lm_head`, `HeadFormat`) | Q8_0, bf16, Q6_K, Q4_K, Q5_K, Q4_0, f16 | f32 |
| Token embedding gather (`forward/`, `fwd_embed_*`) | Q8_0, Q6_K, Q4_K, Q5_K, Q4_0, f16 | **bf16** |
| GDN alpha/beta gates (`GateProjection`) | f32, Q8_0, Q6_K | Q4_K, Q5_K, Q4_0, f16, bf16 |
| The GDN block's own projections (`Projection`: `attn_qkv`, `attn_gate`, `ssm_out`) | f32, Q8_0, Q6_K, Q4_K, Q5_K, Q4_0, f16, bf16 | — |
| The split int8 tensor-core repack (`MmaKernels::repack`) | Q8_0 | everything else |
| Dense-model prefill projections on fp16 tensor cores (`HgemmKernels`; `qwen35`, `clef`) | Q8_0 (through the split repack), bf16 | everything else |

**A uniformly Q6_K file now has a reader at every row.** That was the case
this work set out to close and it is closed — but read the table rather than
that sentence, because the rows are not uniform. The gate row still stops at
f32, Q8_0 and Q6_K, so a file storing `ssm_alpha`/`ssm_beta` as Q4_K stops
there; the gather still refuses bf16; the experts still refuse the float
formats. Which of those matters depends on what a given recipe actually
produces, and the way to find out is to load one and read the error, not to
reason from this paragraph.

All of it is a statement about readers, not a test result on a real file: no
file on this host stores these tensors in these formats, which is exactly why
each reader's differential is built by requantizing a real tensor rather than
by reading a fixture.

The rows still differ in *cost*, and the repack row is why. `Projection` reads
eight formats but only Q8_0 reaches the token-tiled kernels and the int8
repack; the other seven take one plain warp-per-(row, token) kernel that
re-reads the weight once per token. At prefill that is the 59.1% the tiled
kernels were written to remove. The same asymmetry holds for the experts,
where only Q6_K and Q8_0 have tuned instantiations. So a reader existing is
not a reason to *prefer* a format — it is the difference between slow and not
running.

The embedding gather is a **separate row from the LM head**, and on this model
that is not a technicality: the head is untied from the embedding, so they are
different tensors, read by different kernels, and a file may quantize them
differently. An earlier revision of this table folded them together, which made
the failure below look like a head problem when it is not one.

Neither shipped file stores a *projection* as Q6_K; it appears only in the
expert stacks. A GGUF that is **uniformly Q6_K** — the ordinary community
quant — used to load its experts and then stop at the embedding:

```
device 0: 373 tensors, 1.761 GiB
ERROR: `token_embd.weight` is q6_K, this pass unpacks q8_0
```

Those readers now exist, and so do Q4_K, Q5_K, Q4_0 and f16 alongside them, in
both the head GEMV and the gather — which is what a `Q4_K_M` file needs, since
llama.cpp's heuristics make that a *mixture* of Q4_K, Q5_K and Q6_K rather
than a uniform quant. All of them are checked against the `llmcuda-kernels`
scalar references, which are themselves bit-identical to gguf-py's independent
implementation.

Such a file used to stop later, at the GDN alpha/beta gates. It no longer
does: `gdn_alpha_beta_gates_q6k{,_t1}` unpacks Q6_K in the fused gate's inner
loop. Those two tensors are the smallest matrices in the layer, so the
kernel's speed is beside the point; its correctness is not, because alpha and
beta feed the recurrent decay, and an error there degrades every token that
follows rather than one.

It then stops at `attn_qkv`, and **until recently it did not stop at all** —
which was worse. `alias_q8_0`'s body was `alias_projection(..)?.0`: it read
the stored format and discarded it, and `alias_projection` accepts Q8_0,
bf16, Q6_K and f16 because the head GEMV reads all four. Its three callers
hand those bytes to the GDN block, which reads them as `Projection::Q8_0`. A
Q6_K `attn_qkv` was therefore unpacked with the 34-byte Q8_0 unpacker over
210-byte superblocks — fluent, wrong text and no error anywhere. It now
returns `WrongQuant`. Neither shipped file could reach it, which is exactly
why it survived, and why the table above lists consumers rather than
formats.

A `Q4_K_M` file's experts now load too. Readers for Q4_K, Q5_K and Q4_0 were
written once and **reverted** (`40f7fc6`) because `dequant_tile` was
`__forceinline__` over a *runtime* format: three added arms emitted all five
at all nine call sites, moved twenty kernels' register allocation, and cost
5.05% end to end. The formats were never the problem; the sharing was.

The prologue is now `dequant_tile_ct<Q>`, a template, so each instantiation
contains one unpacker and the branch is gone before ptxas sees it. Every tuned
family is compiled once per shipped format — `moe_expert_ffn_q6k`,
`moe_expert_ffn_q8`, and so on — and the kernel is chosen by format on the
host instead of a code being handed to a kernel that branches on it. The three
community formats have no tuned instantiation and take four plain
`*_community` kernels at every width, which is the right trade for tensors no
shipped file stores and which have no route to the integer tensor cores
anyway.

**Removing a branch is not automatically free**, and that is the durable part:
see "Compile-time formats free registers that ptxas then spends" in
[BENCHMARKS.md](BENCHMARKS.md)'s WHY.

**Adding the readers did not make any of these a good format to store a
projection in**, and the last two rows are why: the engine's prefill comes from
repacking Q8_0 projections into the split layout its tensor-core kernels load —
int8 MMAs on `qwen35moe`, fp16 MMAs over a per-tile dequantize on the dense
models — and **Q6_K has no path there**. A Q6_K projection falls back to the
fp32 GEMV. The Q6_K body is also the plainest of the three: no staging pass,
no row tile, no prefetch, because a 210-byte superblock stride defeats the
alignment trick the Q8_0 body is built around.

bf16 used to share that fate: `qwen35`'s shipped `attn_q`/`k`/`v` are bf16,
and the GEMV they fell back to cost that model 47% of its prefill. On the
dense models they now reach the fp16 tensor cores directly, scaled by a
per-tensor power of two that makes the conversion exact for all but a dozen
subnormal-tiny values of the shipped file — see "Arithmetic" in
[BENCHMARKS.md](BENCHMARKS.md)'s WHY.

So the mixed recipe the shipped files use (Q8_0 projections, Q6_K experts) is
still what a file should be requantized *to* rather than away from. What
changed is the failure mode: a community quant now runs slower instead of not
running.

None of this moves a number in `docs/BENCHMARKS.md`. The head GEMV and the
gather reach the added formats through their own entry points — a compiled
kernel per format, not an arm inside a shared one — so neither shipped file's
kernel selection or codegen changes. `ExpertQuant` was deliberately left at
Q6_K and Q8_0 for the reason above, which is the strongest form of that
guarantee: the expert path has no new code in it at all. The `dflash` speculative drafter is a
separate matter — it refuses anything but Q8_0 by name at load, deliberately,
and adding formats there would be a different decision from this one.

### Serving a second `qwen35moe` checkpoint

`ornith-ai/Ornith-1.5-35B-A3B` is a different finetune of the same
architecture. Its GGUF metadata is byte-identical to Qwen3.6's on every
`qwen35moe.*` hyperparameter, with the same 753 tensor names. The tokenizer
vocabulary also matches, but provenance, `tokenizer.ggml.padding_token_id`,
and the embedded chat template differ. Ornith's template always replays
assistant reasoning; Qwen3.6's normally drops reasoning from turns before
the last user query unless `preserve_thinking` is enabled. Serve each file
with its own embedded template and compare correctness against llama.cpp
loading that same checkpoint. It needs no architecture change. What it needs
is the recipe above, because its published quantizations are uniform.

Reproducing the shipped mix from full weights, read off the reference file
rather than guessed at:

```sh
# Emit one override per tensor whose target differs from a plain q8_0 run.
# `ref.types` is `<name>\t<ggml type>` dumped from Qwen3.6-35B-A3B-UD-Q6_K_XL.
awk -F'\t' '$2=="Q6_K"{print $1"=q6_K"}
             /ssm_alpha|ssm_beta|ffn_gate_inp/{if($2=="F32"||$2=="BF16")print $1"=f32"}' \
  ref.types > ud_recipe.txt          # 222 lines: 80 q6_K, 142 f32

llama-quantize --tensor-type-file ud_recipe.txt \
  Ornith-1.5-35B-BF16.gguf Ornith-1.5-35B-A3B-UD-Q6_K_XL.gguf q8_0 12
```

The 80 `q6_K` overrides are `ffn_gate_exps` and `ffn_up_exps` for 40 blocks —
block 39 is absent, so it falls through to the `q8_0` base, which is exactly
the exception the table above records.

**Validate the recipe before spending an hour on it.** `--dry-run` against the
*reference* file must be an identity transform; if the recipe is right, quant
size equals model size to the decimal:

```
llama_model_quantize_impl: model size  = 31090.47 MiB (7.35 BPW)
llama_model_quantize_impl: quant size  = 31090.47 MiB (7.35 BPW)
```

Applied to Ornith's BF16 it produced 31091.47 MiB and matched the reference
on 751 of 753 tensors. The two exceptions are `blk.40.ffn_gate_inp{,_shexp}`
landing f32 where Unsloth left them bf16 — more precise, and what the other
40 blocks already are.

Two caveats worth stating rather than discovering later. No imatrix was used:
Ornith's is unpublished and Unsloth's is calibrated on different weights, so
the 80 Q6_K expert tensors are quantized from BF16 without importance
weighting. And requantizing from a *published Q6_K* file instead of BF16
would put Q6_K-rounded values into Q8_0 containers — it loads and runs, but
the projections would carry Q6_K precision under a Q8_0 name, which is the
kind of thing that misleads a later reader.

Its `mmproj` needs converting too, for a different reason. Ornith publishes
`mmproj-Ornith-1.5-35B-BF16.gguf`; the loader in `llmcuda-engine`'s `vision`
module reads F32, F16 and Q8_0 and rejects everything else, so a BF16 mmproj
fails at load rather than at first image. Rewriting the 110 BF16 tensors as
F16 is safe by inspection — the largest magnitude anywhere in the tower is 1.45,
nowhere near F16's 65504, and F16's wider mantissa means every normal-range
BF16 value survives exactly; only 0.03% of elements move, all of them in the
subnormal region below 6.1e-5.

The reason to bother is smaller than it looks: **Ornith's vision tower is
Qwen3.6's, unmodified.** Converted to F16 and stored under the same
`mmproj-F16.gguf` name, all 334 tensors are bit-identical to the Qwen3.6
file, and the tower's device-vs-reference differential reports the same
`max_abs 1.020e-2, cosine 0.999990` for either. The finetune left the encoder
alone and Unsloth re-exported it into BF16 containers. Keep Ornith's own
metadata anyway — `general.name` is what the server reports the model as.


### Three findings from the real file

1. **The GDN state shape is confirmed, not merely derived.** The
   32 × 128 × 128 × fp32 state per layer matches llama.cpp's `n_embd_s()` formula
   (`ssm_d_state 128 × ssm_d_inner 4096`) computed from the file's metadata,
   and every GDN weight tensor shape agrees.

2. **`block_count` is 41, not 40.** Block 40 is an extra attention-type layer
   carrying the MTP (`nextn.*`) tensors — about 0.008 B parameters.
   `ModelConfig::num_layers = 40` correctly describes the repeating base
   stack, so this is not a bug, but a loader that assumes `num_layers` covers
   every `blk.N` tensor in the file will be wrong.

3. **There is a short convolution the kernel inventory did not list.**
   Every GDN layer carries `ssm_conv1d.weight` of shape `[4, 8192]` —
   `qwen35moe.ssm.conv_kernel = 4` — a causal depthwise convolution over the
   fused q/k/v stream, applied before the delta rule. `ModelConfig` counts its
   parameters, but [KERNELS.md](KERNELS.md) had no entry for the kernel and
   `gdn_state_bytes_per_sequence()` does not model its cache: llama.cpp keeps
   a separate conv cache (`n_embd_r()`) of roughly 96 KiB per layer, ~2.8 MiB
   per sequence across 30 layers. That is ~5% on top of the 60 MiB state —
   small, but structurally missing rather than rounded away.

> **A previously reported 2.4% gap was an accounting error, not a config
> error.** An earlier hand-rolled comparison put `ModelConfig` 2.4% below the
> file. The whole difference was `blk.40`: the MTP head is a complete
> dense-attention block with its own 256-expert MoE — 0.84 B parameters — and
> it was being counted on the file side but not the config side. Compared like
> for like on the text path, the derivation is accurate to **0.001%**.

## VRAM budget per card

At context 393,216, 3 slots, f16 KV, Q6_K_XL weights, against 47.3 GiB usable
(measured — see [DEVELOPMENT.md](DEVELOPMENT.md)):

| Segment | GiB | Confidence |
| --- | --- | --- |
| Weights | 29.60 | measured |
| KV pool | 7.50 | derived |
| GDN recurrent state × 3 slots | 0.18 | derived |
| Compute buffers | 2.20 | **estimate** |
| CUDA context + cuBLAS workspace | 0.50 | **estimate** |
| **Total** | **39.98** | |
| **Headroom** | **7.52** | |

This budget covers the text path and **excludes the vision encoder**.
Serving images requires budgeting the separate `mmproj` allocation as well.

The two estimate rows are inherited unmeasured and are the next thing to
measure.

**Trade available:** `UD-Q5_K_XL` (26.6 GB) frees ~4.9 GiB — another ~250K
tokens of KV pool, or a fourth slot. The quality cost is a measurement, not an
argument.

## Bandwidth

This is the section that most changed on contact with the real file.

### Per-token weight read

Using the quantization actually observed tensor by tensor — Q6_K experts,
Q8_0 LM head and projections:

| Component | Params | Bytes/token |
| --- | --- | --- |
| Active experts (9 × 3 mats × 40 layers) | 1.132 B | 929 MB |
| LM head (248,320 × 2048, Q8_0) | 0.509 B | 540 MB |
| GDN + attention projections (Q8_0) | 1.305 B | 1,387 MB |
| **Total weights** | | **2.86 GB** |

The projection traffic uses the structurally derived 1.305 B parameters
and the Q8_0 format observed in the file. Since the config's projection
count is itself ~9% below what the real file holds, 2.86 GB is a floor,
not a ceiling.

### Per-token KV read

20,480 B/token × context, re-read every decoded token:

| Context | KV GB/tok | Weights GB/tok | Total | Roofline @ 672 GB/s |
| --- | --- | --- | --- | --- |
| 4K | 0.084 | 2.856 | 2.94 | 229 tok/s |
| 32K | 0.671 | 2.856 | 3.53 | 191 tok/s |
| 128K | 2.684 | 2.856 | 5.54 | **121 tok/s** |
| 256K | 5.369 | 2.856 | 8.23 | 82 tok/s |

**These are ceilings derived from bandwidth.** They have now been measured
against llama.cpp on this hardware — see [BENCHMARKS.md](BENCHMARKS.md):

| Context | Roofline | Measured (llama.cpp) | Fraction |
| ---: | ---: | ---: | ---: |
| 4K | 229 | 103.4 | 45.2% |
| 32K | 191 | 92.4 | 48.5% |
| 128K | 121 | 68.8 | 56.7% |

The gap decomposes cleanly: the weight path achieves 44.5% of peak bandwidth,
the KV path about 80%. The rooflines are sound; the MoE weight path is what
falls short of them.

### Conclusions

1. **KV reads overtake weight reads at about 139K tokens** in this model.
   The hybrid architecture saves 4× on KV compared with attention on every
   layer, but the remaining KV traffic still grows with context.

2. **`-ctk q8_0 -ctv q8_0` was benchmarked, and it is worse.** −15.5% at 32K
   and −35.8% at 128K. The roofline argument for it assumed the KV path had
   headroom; it does not, running already at ~80% of peak. Turing
   dequantization inside the attention kernel costs more than halving the term
   saves. Keep f16.

3. **The LM head deserves its own optimization.** 540 MB/token for a single
   matrix — roughly 58% of what all forty MoE layers read combined. Either
   keep it at Q6_K rather than Q8_0, or split it across cards and all-reduce
   the argmax (2 KB of traffic, viable even over PCIe, but it breaks the
   otherwise-absolute rule that nothing crosses PCIe on the decode path). See
   [KERNELS.md](KERNELS.md#the-lm-head).

4. **Projections are now the largest single weight term**, at 1,387 MB/token —
   larger than the active experts. That is a direct consequence of their being
   Q8_0, and it makes requantizing them the most obvious available bandwidth
   win. Unmeasured.

---

# Qwen3.8-27B (`qwen35`)

The dense sibling. Everything above describes `qwen35moe`; this section is the
delta, and only the delta — the layer pattern, the partial rotary, the
tokenizer, the two-group cache geometry and the vision tower are the same
design at different widths.

## Structure

| Property | Value |
| --- | --- |
| Total / active params | 27 B / 27 B (26.90 B derived) |
| Layers | 64 (+ 1 MTP block, `block_count` 65) |
| Hidden layout | 16 × ( 3 × (Gated DeltaNet → FFN) + 1 × (Gated Attention → FFN) ) |
| Gated DeltaNet layers | 48 |
| Gated Attention layers | 16 |
| Hidden dimension | 5120 |
| GDN heads | 48 V, 16 QK — head dim 128 |
| Attention heads | 24 Q, 4 KV — head dim 256, RoPE dim 64 (25%) |
| Feed-forward | one dense SwiGLU MLP, intermediate 17,408 |
| Vocabulary (untied) | 248,320 in and out — byte-identical to Qwen3.6's |
| MTP | trained multi-step |
| Context | 262,144 native |

The GDN head split is **derived, not stated**. The file gives
`ssm.inner_size 6144`, `ssm.time_step_rank 48`, `ssm.group_count 16` and
`ssm.state_size 128`; llama.cpp's `qwen35.cpp` reads `n_v_heads` from
`ssm_dt_rank` and `n_k_heads` from `ssm_n_group`, with both head dimensions
equal to `ssm_d_state`. That gives 48 value heads and 16 q/k heads of 128, and
it is checked against the file's own tensor shapes rather than trusted:
`attn_qkv.weight` is `[5120, 10240]` and `2·16·128 + 48·128 = 10240`.
`crates/llmcuda-model/tests/real_dense_model_weights.rs` asserts all of it.

## Verified against the real file

`Qwen3.8-27B-UD-Q8_K_XL.gguf` — 29.29 GiB, **866 tensors**, 51 metadata keys.
`WeightSchema::with_mtp(&ModelConfig::qwen3_8_27b())` resolves against it with
zero mismatches and nothing left unclaimed.

Tensor type histogram: `q8_0` 453 tensors / 24.49 GiB, `bf16` 53 / 4.79 GiB,
`f32` 360 / 0.01 GiB.

**The bf16 tensors are the interesting part**, and they are not a curiosity:
they are 53 of the file's largest.

| Tensor | Count | Format |
| --- | ---: | --- |
| `output.weight` | 1 | **bf16**, 2.54 GiB |
| `blk.N.attn_q` / `attn_k` / `attn_v` | 51 | **bf16** |
| `blk.64.nextn.eh_proj.weight` | 1 | **bf16** |
| `blk.N.ffn_gate` / `ffn_up` / `ffn_down` | 195 | `q8_0` |
| `blk.N.attn_output`, `attn_qkv`, `attn_gate`, `ssm_out` | — | `q8_0` |
| `blk.N.ssm_alpha` / `ssm_beta` | 96 | **`q8_0`** (f32 in Qwen3.6) |
| norms, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d` | 360 | `f32` |

Two of those rows cost kernel work rather than a config field:

- The LM head and the attention q/k/v projections go through the *same*
  GEMV (`llmcuda_cuda::kernels::lm_head`), which read Q8_0 only. It now has a
  bf16 body as well, selected per tensor from the file's directory — see
  [KERNELS.md](KERNELS.md). Widening those on the host was rejected on
  arithmetic: it would put 5.1 GiB on the card for the head alone and double
  the per-token read of the most bandwidth-expensive tensor in the model.
  Reading them where they are is correct, and at prefill it is no longer a
  cost: bf16 has no integer tensor-core path but it has an fp16 one, and the
  dense prefill projections run there (`HgemmKernels`), each bf16 tensor at a
  power-of-two scale that makes its conversion exact. The shipped file and
  Unsloth's plain Q8_0 one now prefill within 1% of each other, where
  requantizing used to buy 1.84×; at decode the bf16 tensors still cost what
  their extra bytes cost, 6.5% — measured, in [BENCHMARKS.md](BENCHMARKS.md).
- `ssm_alpha` / `ssm_beta` are f32 in Qwen3.6 and Q8_0 here. The fused gate
  kernel has a Q8_0 instantiation rather than a host-side widening, because
  the forward path *aliases* the weight arena and an owned widened copy inside
  a `ManuallyDrop<GdnLayerWeights>` would leak once per pass shape.

## Per-token cost, and why the smaller model is the expensive one

This is the number to carry away, and it is the opposite of what the parameter
counts suggest:

| | Qwen3.6-35B-A3B | Qwen3.8-27B |
| --- | ---: | ---: |
| File | 30.36 GiB | **29.29 GiB** |
| FFN params read per token | 1.13 B | **17.11 B** |
| KV read per token per 1K context, f16 | 20 MiB | **64 MiB** |
| GDN state per slot | 60 MiB | **144 MiB** |

The dense model is the smaller file and reads **15× the feed-forward weight
per token**. That is the entire point of an A3B mixture, seen from the other
side, and it means no decode expectation may be carried across: a roofline
built for 2.86 GB/token does not describe a model that reads roughly ten times
that.

# Clef-Flash (`clef`)

Cloudflare's decision model: a `qwen35` trunk (Qwen3.5-9B) with its LM head
replaced, for serving purposes, by a joint schema decision head. It generates
no text. A request is a `state` and a schema of typed questions (`noul`,
`choice`, `score`); the answer is a softmax over each question's allowed
options, from one forward pass over one prompt.

## Structure

| Property | Value |
| --- | --- |
| Trunk | `qwen35`, 9.1 B: 32 layers, 8 ( 3 × GDN + 1 × attention ), no MTP |
| Hidden / FFN | 4096 / 12,288, one dense SwiGLU MLP per layer |
| GDN heads | 32 V, 16 QK — head dim 128 (`ssm.inner_size` 4096) |
| Attention heads | 16 Q, 4 KV — head dim 256 |
| Vocabulary | 248,320, the Qwen tokenizer; the untied `output.weight` is kept |
| Head | width 1024, 16 heads, FFN 4096; 2 evidence-routing blocks + 4 joint blocks |
| Head epsilon | LayerNorm 1e-5 (`clef.attention.layer_norm_epsilon`), the trunk's RMSNorm 1e-6 |

`ModelConfig::from_gguf` reads the trunk exactly as it reads `qwen35`, under
the `clef.` key prefix, and `DecisionConfig` from `clef.decision.*`. The
head's widths are tensor shapes, checked when it loads.

## What the head reads, and what that rules out

The head reads the trunk's final RMS-normed hidden state at **every** prompt
position — not the last one — and the output's index is a set of token spans
in the prompt: each question's instruction span and each option's description
span. Four serving consequences follow, and each is enforced rather than
documented:

- **No prefix reuse.** A restored prefix carries recurrent state and KV for
  the skipped positions but not their final hidden states, so a decision
  request is placed without a prefix match and publishes no snapshots, and
  the server keeps no snapshot arena for a decision model at all.
- **The prompt is built piece by piece.** Cloudflare's `encode_record`
  tokenizes each fixed piece separately, without special-token insertion;
  tokenizing the whole prompt at once merges tokens across piece boundaries
  and moves the spans. `/v1/systemone` builds it the same way.
- **No LM head.** The trunk's last-token logits are skipped (llama.cpp's
  `clef` graph computes none). The head's lexical prior still gathers
  `output.weight` rows by token id, from the stored bytes.
- **One pass, not prebuilt widths.** Nothing resumes a decision prompt, so it
  need not end its pieces where a snapshot could be restored from: each piece
  runs whole as the prefix of a wider prebuilt pass (`Forward::run_prefix`),
  and the server's defaults give one session the whole prefill chunk per step
  and the step every slot's whole prompt. See "A decision prompt is one pass"
  in [BENCHMARKS.md](BENCHMARKS.md)'s WHY.

The head runs on the device in fp32 (`models::clef::head::DecisionHead`, weights
dequantized at load): 464 MiB of weights, and a workspace sized by
`--decision-max-tokens` (493 MiB at the default 16,384 positions). Its
differential test against the scalar oracle in
`llmcuda_kernels::decision` is `tests/decision_differential.rs`.

## The mmproj

Clef-Flash's vision tower is the shared qwen3vl tower with
`projection_dim` 4096. Its Q8_0 export (`convert_hf_to_gguf.py --mmproj
--outtype q8_0`) stores `attn_qkv`, `attn_out`, `ffn_up` and the merger as
Q8_0, `ffn_down` as F16 (4304 is not a whole number of 32-blocks) and the
patch conv as F32. The loader dequantizes the Q8_0 matrices to f16 at load,
exactly as llama.cpp's CUDA `to_fp16` does, so the resident tower is f16
whichever file it came from: the Q8_0 file saves disk, not VRAM. Against
the F16 export of the same checkpoint, every Q8_0 matrix is within 0.502
quantization steps, and the two device towers' embeddings of a 96×96 test
image agree at cosine 0.999973 (`tests/vision_differential.rs`).

With `--mmproj`, `/v1/systemone` takes `images` (see
[API.md](API.md#image-input)). An image-bearing decision prompt runs as the
generation path runs one: the tower encodes each image before it, and a
prefill piece that overlaps an image takes the prebuilt widths with the
projector rows injected and per-token M-RoPE positions, not
`Forward::run_prefix`, which refuses both. Pieces after the last image go
back to `run_prefix`. The head reads the image positions' hidden states as
part of its memory; its lexical prior reads only option spans, which are
text. The images themselves are sized by
`llmcuda_kernels::vision::preprocess_hf`, the reference processor's resize,
rather than the llama.cpp fit-and-pad the chat path uses.

# Inkling 2 Mini

[`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF),
`general.architecture = inkling2_loop`, in `UD-Q4_K_XL` and `UD-Q8_K_XL` (the
repository's root files, which are byte-identical to its
`Mainline_Support/` copies), and in a requantized file made here that serves
262,144 positions in under 16 GiB
([below](#fitting-256k-positions-in-16-gib)). It has its own forward and its
own device runtime behind the same scheduler, pager and HTTP surface as the
other models, and serves text chat. What it does not do yet is listed at the
end of this section.

## Structure

| Property | Value |
| --- | --- |
| Layers | 24 of weights; layers 6–17 run three times, so **48 layer applications**, each with its own cache |
| Hidden | 2304 |
| Attention heads | 24 Q, 8 KV (head `h` reads KV head `h / 3`), head dim 128, no rotary embedding |
| Window | sliding, 1024, on every layer but 5, 11, 17 and 23, which attend over everything |
| Position | a learned relative bias (16 features a head, 1024 distances) added to the logits unscaled; on the full layers a `1 + 0.1 ln(max(1, (pos + 1) / 8192))` scale on queries and bias features |
| Sink | a zero logit attending to nothing, `p_j = exp(s_j) / (1 + Σ exp(s))`, less a per-row sink projection |
| Clips | queries and keys L2-clipped at 22.627, bias features at 8, values RMS-normed |
| Convolutions | four causal taps on keys, values, attention output and feed-forward output, each carrying three rows; the taps are input-dependent on the full layers |
| Depth mixing | every layer input is a softmax mix over the residual blocks so far (six layers a block) |
| Loop controllers | rank 64, on passes two and three: a gain and a forget gate on each of Q, K, V and the feed-forward input, read from messages mixed out of the pass before |
| Experts | 128, top-8 by sigmoid score plus a selection bias, weights normalized and scaled by 8; merged gate/up 2304 → 2304, down 1152 → 2304, SiTU activation |
| Head | logits soft-capped at 30 |
| Vocabulary | 200,058 (tables padded to 201,024), GPT-2 BPE with the `inkling2` pre-tokenizer |

`ModelConfig::from_gguf` returns the usual configuration with
[`InklingConfig`](../crates/llmcuda-model/src/inkling.rs) in `inkling`; the
keys and their validation follow llama.cpp's `inkling2.cpp` and
`inkling2-loop.cpp` at `ae6a7ad2c`.

## Formats

| File | Dense matrices | Experts | Resident |
| --- | --- | --- | ---: |
| `UD-Q4_K_XL` | Q8_0 | NVFP4 in layers 0–19, Q8_0 in 20–23 | 16.7 GiB |
| `UD-Q8_K_XL` | bf16 | NVFP4 in layers 0–19, bf16 in 20–23 | 22.3 GiB |

NVFP4 (GGML type 40) is 64 elements in 36 bytes: four unsigned-E4M3 scale
bytes, one a 16-element sub-block, then 32 bytes of E2M1 nibbles, where byte
`j` of a sub-block holds element `j` low and element `j + 8` high. A tensor
may carry a per-expert `.scale` beside it. Nothing is requantized at load:
every format is contracted from its stored bytes, converted to binary16
exactly.

Two more expert formats are read, for files smaller than the shipped ones:

| Format | GGML type | Block | Bits a weight | A value is |
| --- | ---: | --- | ---: | --- |
| IQ2_S | 22 | 256 elements in 82 bytes | 2.5625 | a binary16 block scale `d`, times `(2 ls + 1) / 8` for a 4-bit `ls` a 32-element sub-block, times one of 8, 25 or 43 from a 1,024-entry codebook of 8-element groups, times a sign |
| Q2_0 | 42 | 64 elements in 18 bytes | 2.25 | a binary16 block scale times a code of -1, 0, 1 or 2 |

Both are turned, on the device, into sixteen int8 codes and one binary16
scale a thread and contracted through the Q8_0 arithmetic. For IQ2_S the
scale is the sub-block step rounded to binary16, so the contract is
`half(code * half(d (2 ls + 1) / 8))` — `quant::half_row_iq2_s`, what the
differential test's oracle multiplies; a Q2_0 value is exact in binary16.
The codebook is llama.cpp's `iq2s_grid` (`ggml-common.h`). A down expert's
rows are 1,152 long, which no 256-element format divides: IQ2_S serves
gate/up only, and below NVFP4 the down experts have Q2_0.

## Fitting 256K positions in 16 GiB

One sequence of 262,144 positions with the DSpark drafter, measured on a
Quadro RTX 8000 as the server process's own device memory: **15,624 MiB**
with a 254,087-token prompt and 256 generated tokens (14,822 without the
drafter). The cache is reserved for a request's whole length at admission,
so a full 262,144 is 130 MiB more. Five things make it fit; each is a
switch, and the arithmetic of each is below.

```sh
llmcuda -m Inkling-2-Mini-LV-IQ2_S.gguf -s 1 -c 262144 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --host-embeddings --prefill-chunk 256 \
  --spec-type spec-dflash --spec-draft-model dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-draft-n-max 7 --ctx-size-draft 32768
```

| What | f16 cache, shipped `UD-Q4_K_XL` | As above |
| --- | ---: | ---: |
| Weights | 16.7 GiB | 9.4 GiB, the 0.46 GiB embedding table on the host |
| Full-attention cache, 262,144 positions | 8.0 GiB (32 KiB a token) | 4.25 GiB (17 KiB a token) |
| Sliding rings | 640 MiB (passes of 2,048) | 320 MiB (passes of 256) |
| Prefill passes and a decode step | 1.9 GiB | 0.44 GiB |
| DSpark: weights, context, and steps of eight rows to verify in | — | 0.78 GiB |
| The driver's context and kernel modules | 0.16 GiB | 0.16 GiB |
| **Total at 262,144 positions** | 27.4 GiB | **15.4 GiB** |

**The file.** Every dense matrix Q8_0 (as `UD-Q4_K_XL` has them), gate/up
experts IQ2_S, down experts Q2_0 on layers 0–4, 6, 12–14 and 21–23 and NVFP4
on the rest: 10.44 GB. It is made in two steps from `UD-Q8_K_XL` and the
repository's `imatrix_unsloth.gguf_file`:

```sh
llama-quantize --allow-requantize --imatrix imatrix_unsloth.gguf_file \
  --tensor-type "ffn_gate_up_exps=iq2_s" --tensor-type "ffn_down_exps=nvfp4" \
  --token-embedding-type q8_0 --output-tensor-type q8_0 \
  Inkling-2-Mini-UD-Q8_K_XL.gguf stage.gguf Q8_0 12
uv run --with numpy tools/requant/inkling_low_vram.py \
  --stage stage.gguf --source Inkling-2-Mini-UD-Q8_K_XL.gguf \
  --imatrix imatrix_unsloth.gguf_file \
  --q2-layers 0,1,2,3,4,6,12,13,14,21,22,23 --out Inkling-2-Mini-LV-IQ2_S.gguf
```

The second step exists because llama.cpp's Q2_0 quantizer takes a block's
scale from its largest magnitude, which rounds most of a bell-shaped block
to zero. The script picks each block's scale by weighted least squares
over both signs (the code set is lopsided) under the importance matrix's
column weights: a weighted relative error of 0.33–0.35 a layer where the
max-abs scale gives 0.72. It reads the best copy of each tensor at hand —
the shipped NVFP4, or bf16 for layers 20–23 — and copies everything else
from the stage file byte for byte.

What the smaller file costs, against `UD-Q8_K_XL` with a binary16 cache
over the first 2,048 positions of wikitext-2's test split
(`inkling_quality`, the measurement `llama-perplexity --kl-divergence`
makes, through this engine's prefill):

| File and cache | Perplexity | Mean KLD | Top-1 agreement |
| --- | ---: | ---: | ---: |
| `UD-Q8_K_XL`, f16 (the reference) | 4.958 | — | — |
| `UD-Q4_K_XL`, f16 | 4.968 | 0.0015 | 98.7% |
| IQ2_S gate/up, NVFP4 down, f16 | 5.160 | 0.0365 | 91.9% |
| the same, q8_0 cache | 5.163 | 0.0370 | 92.1% |
| the file above (Q2_0 down on twelve layers), f16 | 5.303 | 0.0544 | 90.4% |
| the same, q8_0 cache | 5.283 | 0.0532 | 90.2% |

That is one text and 2,048 positions: enough to rank these, not to quote a
third digit. It is the cost of two-bit experts — of the order the model's
repository reports for its own two-bit files (a KLD of 0.06 to 0.07,
measured there on other text) — and it is not small: `UD-Q4_K_XL` is the
file to serve wherever 17 GiB of weights fit. The q8_0 cache costs nothing
this measurement can see.

**The cache** (`--cache-type-k q8_0 --cache-type-v q8_0`). The eight
full-attention applications keep llama.cpp's `block_q8_0` rows — 32 int8
codes and a binary16 scale, `d = amax / 127`, `q = round(x / d)` — for all
eight KV heads of a position: 136 bytes a head, 17 KiB a token against 32.
A reader converts a code to `half(q * d)` and contracts as it does a
binary16 cache. The sliding applications' rings stay binary16 unless
`--cache-type-swa q8_0` asks for the same rows there ([below](#the-rings-as-q8_0)).
Both halves are q8_0 or neither is.

**Passes** (`--prefill-chunk 256`). A ring holds the window and the widest
pass, rounded up to a power of two, so passes of at most 256 rows halve
the rings; and every prebuilt pass's buffers scale with its width, with
the expert scratch shared across widths. Narrow passes cost prefill speed
where the weights dominate and nothing where attention does.

**Embeddings** (`--host-embeddings`). The 200K-row table is read a row a
token; kept in host memory and widened there to the same values, it is 469
MiB the device does not hold.

**The drafter** is DSpark, below. Its full-attention layer would keep 4 KiB
a position — 1 GiB at 262,144 — and `--ctx-size-draft 32768` bounds it to
the most recent 32,768.

A 254,087-token prompt took about ten minutes to prefill in this
configuration; the eight full-attention applications read the whole cache
for every row.

**Not done.** One row of the table above could be smaller. It is
deferred, not rejected:

- **Narrower dispatch tiles, on CUDA.** A dispatch pads each expert's run
  to a whole tile, and the expert scratch is by the slot: at the grouped
  GEMM's 128 slots a 256-row pass is 2,048 pairs in 18,432 slots, 283 MiB;
  at 32-slot tiles it is 6,144 slots, about 190 MiB less. The tile is the
  dispatch's own and the backend's to choose (`dev::dispatch_tile`), and
  the dispatch, gather, SiTU and combine kernels take it as an argument.
  HIP has a grouped GEMM block for 32-token tiles and uses it up to 128
  pairs an expert ([TOOLCHAIN.md](TOOLCHAIN.md#hip-the-amd-backend)); the
  CUDA block is 128 tokens and nothing else, so CUDA's rows above stand.

### The rings as q8_0

`--cache-type-swa q8_0` (off by default) keeps the 40 sliding
applications' rings as the same q8_0 rows: 17/32 of their 320 MiB at
passes of up to 1,024 rows, 150 MiB less a sequence. Prefill and the decode
step write a row at its position's place in the ring and every reader masks
the row index the same way, so a ring of q8_0 rows reads as a q8_0 cache of
every position does, to the bit (`bounded_sliding_caches_change_no_bits`
with `LLMCUDA_CACHE_TYPE_SWA=q8_0`). The pager and the prefix snapshots
count the rings in their format.

What it costs, measured on a Radeon RX 9070 only (the CUDA path was not
run): the IQ2_S file above against itself with binary16 caches, over
4,096 positions of this repository's documentation in passes of 512
(`inkling_quality`, a run `file@cache/rings`):

| Full caches / rings | Perplexity | Mean KLD | p99 KLD | Top-1 agreement |
| --- | ---: | ---: | ---: | ---: |
| f16 / f16 (the reference) | 4.780 | — | — | — |
| q8_0 / f16 | 4.784 | 0.0038 | 0.035 | 97.7% |
| f16 / q8_0 | 4.779 | 0.0058 | 0.048 | 96.8% |
| q8_0 / q8_0 | 4.772 | 0.0057 | 0.049 | 97.3% |

About 0.002 of mean KLD on top of the full caches' q8_0, more than those
cost on their own (40 sliding applications against 8 full ones); the two
together, 0.006, are a tenth of the 0.054 the two-bit file costs above
(another text, another reference). Speed: none measured on the RX 9070
(`bench_inkling` at 49,152 positions in passes of 1,024, three
interleaved pairs: prefill 1,573–1,577 tok/s against 1,577–1,582,
decode 74.3–75.5 against 74.4–74.7). A switch for when 150 MiB decides
what fits, not a default: it changes what the model computes.

## DSpark

`dspark-Inkling-2-Mini-Q8_0.gguf` (the model repository's
`Mainline_Support/`) is a trained drafter for this model:
`general.architecture = dflash` with a Markov head. `--spec-type spec-dflash
--spec-draft-model <file>` serves it; the Qwen DFlash drafter and this one are
told apart by their files.

| Property | Value |
| --- | --- |
| Layers | 3 dense blocks, hidden 2304, SwiGLU 9216, 24 Q / 8 KV heads of 128, rotary base 1e6 |
| Windows | layers 0 and 2 sliding, 1,025; layer 1 over everything |
| Context | no token ever enters: each layer mixes four of the model's hidden states (`ctx_mix`), normalizes, and projects keys and values of its own (`attn_k_ctx`, `attn_v_ctx`) |
| Taps | the residual stream entering layer *visits* 5, 23 and 41 — the model's layers 5, 11 on its second trip through the loop and 17 on its third — and the output norm's result |
| Block | the last token's normalized embedding and up to seven learned mask rows, attended non-causally; every row reads the window of the first |
| Head | the model's own output head, then a rank-256 recurrent head: a gated state over the tokens drafted so far, the drafter's hidden row and a mix of the taps at the last position, biasing the logits; soft cap 30 |
| Size | 0.47 GiB resident (Q8_0 projections, bf16 Markov matrices) |

Every pass and step of the model keeps the four tapped hidden states of its
rows (`InklingModel::keep_features`); `DSpark::inject` turns the rows a
sequence commits into drafter context, and `DSpark::draft` proposes a
block. The model then verifies the block in one step of windows, as it
does an n-gram draft: what is emitted is what plain decoding emits, and a
draft only decides how many rows of a step are kept. The reading of the
checkpoint is llama.cpp's (PR 32218: `src/models/dflash.cpp`,
`src/models/dspark.cpp`, `common/speculative.cpp`), and against that build
on the same two files the acceptance is the same
([TESTING.md](TESTING.md#the-looped-architecture-inkling2_loop)).

**Context windows.** A sliding layer's block reads 1,024 positions behind
it, so its cache is a short buffer that slides along the sequence (8 MiB).
The full layer reads everything it is given; bounded
(`--ctx-size-draft N`), it keeps the most recent `N` positions and a
margin. Bounding it changes what that layer sees past `N` positions and so
how many drafts are accepted, never what is generated.

**How long a block.** A step that verifies drafts costs more whether or not
they are kept, and this drafter has no confidence head to stop a block by.
Each sequence keeps a record instead — how often the first draft was kept,
and each later one given those before it — and asks for the length with
the most expected tokens for its cost, up to `--spec-draft-n-max`; where
that is no block at all it tries one draft in every eight steps. Numbers
are in [BENCHMARKS.md](BENCHMARKS.md#inkling-2-mini-inkling2_loop).

**What it does not do.** A sequence resumed from a prefix snapshot starts
with an empty drafter context — a snapshot holds the model's state only —
and drafts from what it runs after that. Sampling is greedy inside the
block (llama.cpp can draw the block at the request's temperature and
verify by rejection; here a draft is kept only where the model's own draw
equals it). `--spec-draft-p-min` is ignored: there is no confidence to
compare.

## What exists, and what does not

- **Forward**: `llmcuda_engine::models::inkling2_loop` — `InklingPass` (prefill, any
  cut of a prompt into passes and any batch of sequences bit-identical to
  one pass) and `InklingDecode` (up to eight sequences a step). Numbers are
  in [BENCHMARKS.md](BENCHMARKS.md#inkling-2-mini-inkling2_loop); gates in
  [TESTING.md](TESTING.md#the-looped-architecture-inkling2_loop).
- **Tokenizer**: the server's tokenizer reads the `inkling2` pre-tokenizer
  and matches llama.cpp on the capture prompt.
- **Cache**: keys and values are binary16 (or, for the full-attention
  applications, q8_0: [above](#fitting-256k-positions-in-16-gib)), 4,096
  bytes a position for each
  of the 48 applications. `InklingState::new` keeps every position for all
  of them, 196 KiB a token. `InklingState::bounded` gives the 40 sliding
  applications a ring instead — the next power of two above the window plus
  the widest pass, since a pass appends its rows before it attends — and
  computes the same bits: 32 KiB a token for the eight full applications
  plus 640 MiB of rings at passes of up to 2,048 rows. At 128K positions
  that is 4.6 GiB a sequence against 24.0.
- **Serving**: `llmcuda_engine::models::inkling2_loop::serve` answers a worker's device
  thread in place of the Qwen runtime — admit, remove, execute a scheduler
  step — so admission, the token budget and the pager are the shared ones.
  The pager's two groups are this model's two kinds of cache: 32 KiB a
  token for the full slots, 640 MiB a sequence for the rings. Prefill
  passes are prebuilt at every power of two up to the chunk (at most 2,048
  rows) and decode steps at every width up to `-s` (at most 8); every token
  is chosen on the host from a row of logits, greedy or sampled.
- **Chat format**: the file's own template, always (`--no-jinja` is
  refused). The model writes its turn as blocks —
  `<|message_model|><|content_thinking|>…<|end_message|>` then
  `<|message_model|><|content_text|>…<|end_message|>` — and the server
  routes them to reasoning and answer by block token. The template has no
  thinking switch, only an effort level: thinking off renders effort 0,
  which shortens the thinking block rather than removing it.
- **Tool calls**: the template declares the tools in a block of its own
  and the model answers with one block a call,
  `<|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>`,
  which the server's block router turns into a tool call (several in one
  turn are several blocks). The name is the JSON's, as in llama.cpp's
  parser. The body is **not grammar-constrained**: a body that is not that
  JSON goes out as text. `tool_choice` `required` and a named function are
  refused, as for the other models.
- **Prefix cache**: a sequence leaves a snapshot every 2,048 positions,
  in the engine's own arena and prefix tree, and a request whose prompt
  begins with a retained prefix resumes there. What a later row can still
  read is all a snapshot holds: the full slots' keys and values for the
  interval (64 MiB at 2,048 positions, chained to the snapshot before),
  and as fixed-size state the sliding slots' last 1,024 rows and every
  slot's convolution carries (196 MiB). Rows are stored by position, so a
  resume does not depend on the ring size of the sequence that left it.
- **Speculation**: the five n-gram drafters (`--spec-type ngram`,
  `ngram-simple`, `ngram-mod`, `ngram-map-k`, `ngram-map-k4v`) and the
  trained [DSpark](#dspark) drafter (`spec-dflash`); there is no MTP head.
  A sequence's next token and
  its drafts are verified as consecutive positions in one *decode* step,
  which computes each row as a step of its own would, to the bit, so what
  is accepted is what plain decoding emits. A step holds eight rows:
  drafts are cut, longest first, until every sequence's window fits.
- **Images**: `--mmproj mmproj-F16.gguf` loads the `inkling2v` tower
  (patch 20, 23 blocks, class token, layer scale, exact GELU, 2D rotary
  positions, a 2x2 merge and a bias-free projector to the model's width).
  An image is padded to whole 40-pixel cells, never resized below 4096
  tokens' worth, and encoded before its prompt is read. The template renders it as a
  block of its own, `<|message_user|><|content_image|>…<|end_message|>`,
  holding one placeholder the server expands to a token a row; in prefill
  the tower's rows stand where those tokens are, past the token
  embedding's norm, as llama.cpp feeds them.

# Qwen4-35B-A3B (`qwen4exp`)

[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF),
`general.architecture = qwen4exp`, in `UD-Q4_K_M` (two shards, 23.7 GB and
11.5 GB; `GgufFile::open` follows `split.count` from the first). It runs
Qwen3.6's three blocks — the same Gated DeltaNet, gated attention and routed
MoE code — inside a different residual, with its own forward
(`llmcuda_engine::models::qwen4exp`) and device runtime behind the shared scheduler,
pager and HTTP surface. The arithmetic follows llama.cpp's
`src/models/qwen4exp.cpp` at `59b716523`. **Qwen3.6 remains the engine's
target**: this model's forward has been tuned against llama.cpp on one card
([BENCHMARKS.md](BENCHMARKS.md#qwen4-35b-a3b-qwen4exp)), and what it does
not do is listed at the end.

## Structure

| Property | Value |
| --- | --- |
| Layers | 40 in the trunk (the file's `block_count` is 41: block 40 is an MTP head, not run), three Gated DeltaNet then one attention, as Qwen3.6 |
| Hidden | 2048 |
| Residual | **4 streams** of 2048 (`hyper_connection.count`). Before each block a mixer reads them: RMS-normalize every stream, a rank-256 bottleneck (`down`, SiLU, `up`) gives a gate, and the block's input is the mean over streams of `norm * sigmoid(gate)`. After it, stream `s` takes `out * 2 * sigmoid(inject[s])`, `inject` being four more rows of the same `down` projection. There are **no layer norms and no output norm**: the head reads a last mixer |
| Gated DeltaNet | Qwen3.6's, except the output gate is `sigmoid(z)` where that has `silu(z)`; `attn_qkv_gate` and `ssm_beta_alpha` are stored merged and split by row range at load |
| Attention | 16 Q heads, 2 KV, head dim 256, rotary over 64 dimensions with base 1e7 |
| Sparse attention | past 2,048 positions a query reads the 512 blocks of four positions its **indexer** scores highest, and the open block it sits in: at most 2,051 positions however long the sequence. See below |
| Experts | 256, top 8 and a gated shared one, intermediate 512 |
| Engram | at layer 1, an n-gram hash embedding: sixteen rows of a 160,003,584 × 128 table, chosen by hashing the last one, two and three tokens, are projected to a key and a value; each stream is gated by its agreement with the key, and a dilated causal convolution (kernel 4, dilation 3) runs over the gated values. See below |
| Context | 1,048,576 trained |
| Vocabulary | 248,320, GPT-2 BPE with the `qwen4` pre-tokenizer: the `qwen35` split with `ignore_merges` |

`ModelConfig::from_gguf` returns the usual configuration with
[`Qwen4Config`](../crates/llmcuda-model/src/qwen4.rs) among its settings.

## Formats

912 tensors. The projections are Q4_K, Q5_K, Q6_K and Q8_0; sixteen routed
gate and up stacks are **IQ4_XS** and the Engram table is **IQ4_NL**; the
mixers, the indexer and the Engram projections are BF16, F16 and F32. Both IQ4
formats have a scalar dequantizer in `llmcuda_kernels::quant`; the routed-MoE
kernels read IQ4_XS as another arm of their community-format ladder, and the
table is gathered row by row and never widened whole.

## Engram: where the table lives

The table is 10.73 GiB, a third of the file, and a position reads sixteen
72-byte rows of it — 1.2 KiB. `--engram` (`LLMCUDA_ENGRAM`) says where it is
held while serving:

- `host` (the default): copied into page-locked host RAM at load (the device
  driver's pinned allocation, so the kernel cannot swap it out — an ordinary
  copy lost 1 GiB to swap while the rest of the file loaded, and paid for it
  on the first prompt that hashed there). A pass hashes its positions on the
  host, dequantizes their rows there and uploads 2,048 floats a position.
  The VRAM budget drops the table's bytes: 25.5 GiB in use after a
  28,379-token prompt at `-c 98304 -s 3`, against 36.2 with the table on
  the device.
- `device`: in VRAM with the rest of the weights. Rows are gathered and
  dequantized by a kernel.
- `mmap`: rows read through the file's memory mapping while serving,
  from the page cache or the disk; nothing copied at load. For a host with
  too little free memory to copy the table and an SSD: on a slow disk a row
  outside the page cache costs a seek, sixteen times a token. The page cache
  is the OS's and shared: every worker and every server process that maps the
  same file reads one copy, where `host` pins one a worker.

Two switches say what is done for a mapped table to be in memory, together or
alone:

- `--engram-preload` reads all of it into the page cache at load
  (`GgufFile::preload`, a 64 MiB piece at a time, each out of the process's
  working set once read), so that the first prompts do not wait on the disk.
  Under memory pressure the OS may drop pages again, and a row read after
  that comes from the disk. That pressure need not be the server's: another
  process reading a large file is enough.
- `--engram-lock` keeps what has been read in memory for as long as the model
  is served (`GgufFile::lock`): all of the table after a preload (`mlock`),
  and otherwise each page from its first read (`mlock2` with
  `MLOCK_ONFAULT`). Still the page cache's one copy. Preflight asks the OS
  whether the process may lock the whole table before anything is loaded;
  each worker's mapping counts against the limit by itself.

`host` is the default because it costs nothing that was measured: every
cell of the CUDA head-to-head came out the same with the table on the host
or the device ([BENCHMARKS.md](BENCHMARKS.md#qwen4-35b-a3b-qwen4exp)). It
does want the RAM — 10.7 GiB that cannot be swapped.

`device` and `host` generate the same tokens (`qwen4_serve.rs`). The HIP
build has no room for the table on its card and holds `device` in host
memory, as `host`; it decodes rows on the host, so the table may be in any
format `llmcuda_kernels::quant` reads.

`--engram-table <gguf>` (alias `--ple`) serves a table from another file in
place of the model's own — Unsloth publishes this one beside its quants in
IQ4_NL, Q5_1, Q8_0 and BF16 (`engram/Qwen4-35B-A3B-engram-*.gguf`), which
llama.cpp loads with `--ple`. The file must hold one table of the model's
shape (`per_layer_token_embd.weight`, or its only tensor); it is held where
`--engram` says. The HIP build only: the CUDA device gather reads IQ4_NL.
The model's split set must still be whole.

## Sparse attention

A sequence carries, for each attention layer, one **block key** of 128 floats
for every four positions: the mean of the members' raw indexer keys,
RMS-normalized, rotated to the first member's position. A pass folds its
positions into those. While a query has no more complete blocks behind it
than the indexer keeps (512), it reads every earlier position and the pass is
Qwen3.6's dense attention. Past that, each query scores every visible block
(`sum over 4 heads of max(q_h . key, 0) / sqrt(128)`), keeps the 512 best —
ties to the earlier block — and attends over those blocks' cache rows and its
own open block.

That costs, a sequence, 1.25 KiB of block keys a position across the ten
attention layers (160 MiB at 131,072), and for the prefill passes a score a
block and row. The selection is two launches a pass: every visible block
scored across the card, a thread a block key, then a bisection of the
score's bit pattern and a compaction a row, no sort.

The read has two forms. A pass of sixteen rows or more reads the whole
cached window in **one** launch of the dense tensor-core kernel, each row's
keys narrowed by a bitmap of its blocks (`kernels::qwen4_attn`) — llama.cpp's
own shape for this model. It steps over the key tiles that no row of a
sixteen-row query tile reads, which at 24,576 positions is more than half
of them, so its cost grows with the depth more slowly than dense
attention's does. A narrower pass, which
is a decode step, gathers its selected rows into one dense run and attends
over that, so a step's attention does not grow with the context.

## What exists, and what does not

- **Forward**: `Qwen4Model`, `Qwen4Pass` and `Qwen4State`. A pass is built
  for a width; one of 64 rows or more also runs any piece from 64 rows up
  to it.
- **Precision follows the width.** A pass under 64 rows — every decode step
  — is fp32 throughout, against the file's own values, but for its routed
  experts in Q4_K, Q5_K and IQ4_XS: those are integer dot products against
  activations rounded to 22 bits a block of 32, which the fp32 gates hold
  to the fp32 kernels' own error (`kernels::moe_kq`). A wider one takes
  the tensor cores: the attention block's projections and the routed
  experts with activations quantized to int8 (the experts in the file's
  own K-quant and IQ4_XS formats, `kernels::moe_kq`), the Gated DeltaNet's
  and the mixers' projections and the n-gram embedding's with activations
  rounded to fp16. So two cuts of a prompt agree to that rounding and to
  an expert routed on a near-tie, not bit for bit: measured, hidden states
  at cosine 0.991 of each other after the forty layers, each as close to
  llama.cpp — which quantizes activations in its own quantized matmuls —
  as the other. Gates are in
  [TESTING.md](TESTING.md#the-stream-architecture-qwen4exp).
- **Serving**: `llmcuda_engine::models::qwen4exp::serve` answers the worker's device
  thread. One prefill pass of 2,048 rows is prebuilt (`--prefill-chunk`
  narrows it; its scratch is 1.4 MiB a row) and one at every power of two
  under 64; a prompt of 64 tokens or more is cut into wide pieces alone,
  because a pass decodes every expert its rows route to once, however few
  the rows. A decode step advances its sequences **together**, a row each
  of one pass, up to eight; a request generates the tokens it generates
  alone. The HIP build holds a pass at every power of two up to 512 rows,
  runs the widest in groups of up to four, layer by layer, and steps its
  sequences one after another; there a piece of a prompt before its last
  makes no logits and stops the last layer at what the sequence keeps of
  it, its cache rows and its indexer's keys, unless the MTP block is to
  read that layer's residual. Tokens are chosen on the host, greedy or
  sampled, grammar first. A sequence that drafts or has images steps alone.
- **Prefix reuse** has two forms. A sequence that ends stays on the device,
  and what its state overwrites as it advances — each Gated DeltaNet
  layer's recurrent state and convolution inputs, each indexer's open
  block, the n-gram history — was copied to the host at every retention
  boundary it passed. A request whose prompt begins as that sequence did
  takes the state over and prefills from the last boundary the two share;
  the caches are left as they are, rows past that boundary and all, and
  written over as it advances. So a turn of a growing conversation costs
  its new tokens and at most one retention interval of old ones.
  On CUDA those host copies are snapshots in the shared tree and hold the
  caches' rows too (`share.rs`), so any card resumes the conversation, and
  so does this one after the sequence itself has given way
  ([CACHE.md](CACHE.md#a-card-that-still-has-the-sequence)). On HIP they are
  checkpoints of the overwritten state alone (`checkpoint.rs`), found only on
  the card that served the sequence, and one that outgrows its share of
  `--cache-ram` ([CLI.md](CLI.md#checkpoints)) keeps its newest and thins the
  rest. A kept sequence holds a slot's whole share of the caches, so there
  are never more of them, live ones included, than slots. On the CUDA build
  a prompt resumed mid-prompt, one resumed from a boundary passed while
  decoding, and one resumed by another worker generate the tokens a cold
  prefill of the same prompt does (`qwen4_serve.rs`, `qwen4_share.rs`).
- **Images**, on both builds (`qwen4exp/cuda/images.rs` and
  `qwen4exp/hip/images.rs`). The projector is the Qwen3.6 family's
  (`qwen3vl_merger`, 2,048 wide) and runs through the same tower
  (`llmcuda_engine::models::qwen35moe::vision`), before the request is admitted and only
  for the images it does not resume past. An image position's input is
  the tower's row in place of the token's embedding, before the streams are
  made; its cache row, indexer block and n-gram window are by row as text's
  are, the n-gram embedding reading the `<|image_pad|>` the prompt holds
  there (the file's `ple.image_token_id`), or in a clip the
  `<|video_pad|>`; a request whose image positions hold anything else is
  refused. What changes is what is rotated — the
  attention's queries and keys and the indexer's queries go to the
  position's `(t, h, w)`, and a block key to its first member's — by the
  rule Qwen3.6 uses (`llmcuda_kernels::mrope`). A text sequence passes no
  positions and runs the launches it always did. Prefix reuse stops at the
  first image two prompts do not both hold, at the same place with the
  same content. Ported from llama.cpp `src/models/qwen4exp.cpp`
  (`llm_graph_input_qwen4exp_ple::set_input`, `build_layer_attn`'s
  `build_rope` calls with `inp_pos` and `new_pool_pos`). On CUDA the
  attention takes the positions through its own per-token rotation, the
  one Qwen3.6's images use; the indexer's kernels normalize an image
  sequence's keys and queries without rotating and `q4s_mrope_rotate`
  turns them, its differential against `apply_imrope` in
  `qwen4_cuda_kernels_differential.rs`. An image sequence steps alone, never in
  a batched decode. On the CUDA build that differential has run, and a
  request whose prompt ends in an image generates other tokens than the
  text alone and than the same prompt with another image
  (`qwen4_serve.rs`), and a chat request through the server with a
  448 × 448 picture — a red left half, a blue right half, a yellow disc
  in the middle — described it as that, sides included. Neither is a
  comparison with llama.cpp's output for the same image, which has not
  been made. **Not run** on HIP: neither the
  kernels' differentials for image positions nor a request with an image.
- **Video**, on the CUDA build ([below](#video)).
- **MTP drafting**, on both builds (`qwen4exp/cuda/mtp.rs` and
  `qwen4exp/hip/mtp.rs`, with `--spec-type draft-mtp`). Block 40 is one more
  attention layer and
  routed feed-forward with its own caches. A row of it is the token at
  position `p` and the trunk's wide residual at `p - 1` — the residual
  before the final mixer, not a normalized one, which is where this
  differs from Qwen3.6 — each RMS-normalized, the residual over all its
  streams at once, and projected a stream by `nextn.eh_proj`; its own
  final mixer and the shared output matrix make the logits of `p + 1`
  (llama.cpp `src/models/qwen4exp.cpp`, `graph_mtp`). Every position the
  trunk commits is given to the block that way (catch-up), so its caches
  hold the sequence; a draft chain then starts from the trunk's last
  residual and feeds each link its own output residual and its own most
  likely token. The chain's rows are scratch — catch-up writes them again
  — and its open indexer block is put back. The trunk verifies the last
  token and the drafts as one pass with every row's logits, the sequence
  chooses at each row as it would at a step, and a window not kept whole
  is undone from a device copy of the carried state and its kept rows run
  again ([CLI.md](CLI.md#qwen4exp-1)). The residual the block reads next
  and its open indexer block are part of a checkpoint. On CUDA the block's
  layer runs through the trunk's own attention and feed-forward code, and
  a window's head over every row is the batched step's, made at load for
  each pass a window can take. The file stores the block's attention and
  input projections as Q5_K where the trunk's are Q8_0, a format the
  attention's kernels read only a row at a time and its tensor-core path
  not at all; the CUDA build re-encodes them as Q8_0 at load — each weight
  moves by at most 1/254 of its block of 32's largest, in the drafter
  only, where a token the trunk does not choose is never emitted — and so
  runs the block as it runs a trunk layer at every width
  (`LLMCUDA_QWEN4_MTP_EXACT=1` keeps the file's formats and the generic
  kernels). Catch-up is the block's keys alone: a committed position's
  row is projected to its key, value and indexer key and appended, and
  the query, the read and the feed-forward, whose output nothing reads,
  are not run (`LLMCUDA_QWEN4_MTP_FULL_CATCHUP=1` runs them). A drafting
  sequence steps alone, so with `draft-mtp` the CUDA build decodes no
  sequences together. The input kernel is held to
  `llmcuda_kernels::qwen4::mtp_input` by `gq_differential` on HIP and
  `qwen4_cuda_kernels_differential.rs` on CUDA; the CPU reference has no MTP
  block, so the block as a whole has no differential, only the check that
  a window's rows are the steps' and that a chain leaves a sequence as it
  found it (`qwen4_reference` on HIP, `qwen4_mtp.rs` on CUDA). On HIP that
  check and served requests have run, with the block as first released
  and as re-released on 2026-12-07
  ([TOOLCHAIN.md](TOOLCHAIN.md#qwen4exp-on-this-card)). On the CUDA build
  `qwen4_mtp.rs` has run on a Quadro RTX 8000, and two drafting requests
  emitted the 48 tokens each that plain decoding emits, in 17 steps
  against 48 (`qwen4_serve.rs`).
- <a id="dflash2"></a>**DFlash2 drafting**, on the HIP build only
  (`qwen4exp/hip/dflash2/`, with `--spec-type spec-dflash`; the CUDA build
  refuses the file). The drafter is a separate GGUF
  (`general.architecture = dflash` with a `selector_hidden` tensor;
  `llmcuda_model::dflash2`): five layers, 2,048 wide, 16 query and 2
  key-value heads of 128, every layer's window sliding over 2,048
  positions, and no embedding or output matrix of its own. Its context is
  the trunk's: the mixed rows that the blocks of layers 20, 24, 28, 32 and
  36 read, side by side through `fc` and a norm, then through each drafter
  layer's own key and value projections into that layer's cache. The
  trunk's pass does the first half as it runs — `fc` is cut into its five
  taps' columns at load and each tapped layer adds its product into one
  feature row a position — so no tapped layer's rows are held, and only
  the last window of a prompt is tapped. A block is the last token and up
  to seven mask tokens at the positions that follow, causal over the
  context and itself; each sublayer's input and output pass through a
  two-tap convolution along the block whose weights are a learned base
  plus a projection of the normed input, a group of 16 channels at a time
  (`df2_conv`). The trunk's output matrix gives each masked row logits;
  the sixteen largest (`df2_top_k`) are rescored on the host with a
  rank-256 pairing of each candidate and the token chosen before it, read
  a row at a time from the drafter's two selector tables in its file's
  mapping, and the best is taken, left to right. Verification is the MTP
  block's window, with the same copy of the carried state to go back to.
  Follows llama.cpp at `6dfe9daa38d` (`src/models/dflash2.cpp`,
  `common/speculative.cpp`) and, for which rows of this model are the
  taps, unslothai/llama.cpp PR 544. The two kernels are held to
  `llmcuda_kernels::dflash2` by `dflash2_kernels_differential`; the
  drafter as a whole has no differential — it has no CPU reference — and
  what it was checked by is that a server's requests keep the share of its
  drafts its authors report. A sequence with images does not draft.
- **Not implemented**, and refused at preflight or admission rather than
  approximated: the shared prefix tree's snapshots (nothing is published to
  it, and no snapshot arena is pinned), speculative decoding by anything but
  the MTP block, batched decode on the HIP forward or of a sequence that
  drafts or has images, video on HIP, and on the CUDA forward a quantized KV cache,
  `--engram-table` and `--host-expert-layers` (with its
  `--host-expert-cache`).
- **Run end to end** through the HTTP server on one RTX 8000
  (`-c 98304 -s 3`), when the model was first supported: a chat turn with
  its reasoning split out, a tool call returned as `tool_calls`, three
  concurrent requests, and a 10,226-token prompt answered from a row deep
  inside it. Since the forward was tuned, the server has been exercised by
  the head-to-head's completion requests only — prompts of 20 to 28,379
  tokens, one and three at a time — not by a chat turn or a tool call.
- **Speed**: ahead of llama.cpp at prefill (1.16–1.26x at 1,855 tokens),
  level at depth (0.96–0.97x at 28,379), steady at decode where llama.cpp
  ranges from ahead to behind, and behind its best session by a quarter
  with three sequences decoding together —
  [BENCHMARKS.md](BENCHMARKS.md#qwen4-35b-a3b-qwen4exp) has the table and
  what the remaining gaps are made of.

## Video

With `--mmproj`, on CUDA. The server decodes a clip as it does
[for `muse-glimmer`](#images-and-video---mmproj); which frames, how large and
what the prompt says of them is the model's own processor's, transformers'
`Qwen3VLVideoProcessor` and `Qwen3VLProcessor` under the released
`video_preprocessor_config.json` (`llmcuda_kernels::vision::video`):

- **Frames**: two a second, at least 4 and at most 768, evenly spaced from the
  first to the last; an odd count repeats its last one.
- **Size**: all frames of a clip together stay within 25,165,824 pixels, so a
  frame shrinks as the clip gets longer and a clip never takes more than some
  12,300 rows: 16:9 frames keep 880 rows a pair at 720p up to 13 seconds, and
  have 190 of them in a minute. A pair also takes no more rows than an image
  may (`--image-max-tokens`), which is this project's bound: the tower's memory
  is made for that many.
- **Rows**: two frames are one input to the tower, each through a temporal
  slice of the patch embedding of its own. The rest of the tower does what it
  does for an image, for the checkpoint attends within a pair and never across.
- **In the prompt**: for each pair `<X.X seconds>`, the time halfway between
  its frames, then `<|vision_start|>`, a `<|video_pad|>` a row and
  `<|vision_end|>`. The template's own `<|vision_start|>` and `<|vision_end|>`
  around the clip are dropped, as by transformers, vLLM and llama.cpp; the
  `processing_qwen4.py` in the model's repository, copied from an older
  version, keeps them. Each pair is placed as an image is.

llama.cpp's `mtmd` (`79513e8`) makes the same of a clip but for two things. It
halves an odd frame count the other way in the size's budget, and it puts
`<|image_pad|>` at every row, which this model alone can tell apart: the n-gram
embedding reads the token. transformers and vLLM keep `<|video_pad|>`, and so
does this.

A pair of 880 rows encodes in 100 ms on a Quadro RTX 8000, one of 190 in 19 ms:
ten seconds at 720p are 8,900 prompt tokens and a second of encoding, a minute
12,000 and 1.2 s. The pairs are encoded like images, one a step before the
request's first prefill piece, so another sequence goes on decoding
([SCHEDULER.md](SCHEDULER.md#images-go-first-one-a-step)). A clip already seen
in the conversation is resumed past as an image is.

The prompt and the grids of five clips are llama.cpp's, the pixels are its to
the bit in the six pairs that were captured of three of them, and the encoder is
held to its rows of those ([TESTING.md](TESTING.md#video)). Through the server,
Swift-Qwen4-35B-A3B at Q4_K_M told the colours of a clip and when they change,
described ten seconds of an animated film, and read the counter in the last of
768 frames. What the trunk makes of a clip's rows has not been compared with
another implementation's.

# Muse Glimmer 1.5 30B (`muse-glimmer`)

[`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF),
`general.architecture = muse-glimmer`, in `UD-Q4_K_XL` (14.60 GiB of
tensors). A dense transformer whose layers alternate a sliding window with
full attention. It has its own forward (`llmcuda_engine::models::muse_glimmer`), kernels
(`llmcuda_cuda::kernels::muse`) and serving runtime, behind the shared
scheduler, pager and HTTP surface. On HIP it has a second forward
(`muse_glimmer/hip`), over a 3-bit quant that fits a 16 GiB card, behind the same
runtime ([TOOLCHAIN.md](TOOLCHAIN.md#muse-glimmer-on-this-card)); what
follows is the CUDA forward's unless it says otherwise. The arithmetic follows llama.cpp's
`src/models/muse-glimmer.cpp` at `79513e8`. **Qwen3.6 remains the
engine's target.** How it compares with llama.cpp is in
[BENCHMARKS.md](BENCHMARKS.md#muse-glimmer-15-30b-muse-glimmer).

## Structure

| Property | Value |
| --- | --- |
| Layers | 52: three sliding-window layers, then one full-attention layer, repeating (13 full) |
| Hidden / FFN | 6,656 / 19,968, one SwiGLU MLP per layer |
| Attention | 32 Q heads, 2 KV heads, head dim 128; an RMS norm on each query and key head; the output gated by `sigmoid` of a projection of its own (`attn_gate`) |
| Sliding layers | a window of 2,048 positions, its own included; RoPE `NORM` (adjacent pairs) over the whole head, base 500,000 |
| Full layers | every earlier position, and **no position embedding** at all |
| Norms | sandwich: a pre-norm (eps 1e-5) and a post-norm (eps 1e-8, not the file's) around both the attention and the MLP; the token embedding is RMS-normalized with no weight |
| Head | untied `output.weight`; logits times 0.19611613 (`1/sqrt(26)`), then soft-capped at 20 |
| Context | 1,048,576 trained |
| Vocabulary | 202,048; BOS `<\|begin_of_text\|>`, end of turn `<\|eot\|>` |

`ModelConfig::from_gguf` returns the usual configuration with
[`MuseConfig`](../crates/llmcuda-model/src/muse.rs) in `muse`; the sliding
pattern is the file's `attention.sliding_window_pattern`, one bool a layer.

## Formats

Every matrix of `UD-Q4_K_XL` is Q4_K, the norms F32. The forward reads a
block matrix or the head in Q4_K or IQ4_XS, and refuses another format at
load; the embedding is Q4_K. The query, gate, key and value projections
are stacked into one matrix at load, and the MLP's gate and up into
another, so each stack's parts must share a format. Q4_K's bytes are the
file's; IQ4_XS's indices are put in sequence order on the way
(`hgemm::iq4xs_sequential`), so that a word of them is eight adjacent
weights.

The published file was quantized without an importance matrix. Made with
the repository's own, from its Q8_0, the same format diverges from Q8_0
half as much at the same speed, and IQ4_XS a little more than that, in 5%
fewer bytes and faster
([BENCHMARKS.md](BENCHMARKS.md#quantizations-of-the-weights)):

```sh
llama-quantize --allow-requantize --pure --imatrix imatrix_unsloth.gguf_file \
  Muse-Glimmer-1.5-30B-Q8_0.gguf Muse-Glimmer-1.5-30B-Q4_K-imatrix.gguf Q4_K
llama-quantize --allow-requantize --pure --imatrix imatrix_unsloth.gguf_file \
  --tensor-type attn_q=iq4_xs --tensor-type attn_k=iq4_xs --tensor-type attn_v=iq4_xs \
  --tensor-type attn_gate=iq4_xs --tensor-type attn_output=iq4_xs \
  --tensor-type ffn_gate=iq4_xs --tensor-type ffn_up=iq4_xs --tensor-type ffn_down=iq4_xs \
  Muse-Glimmer-1.5-30B-Q8_0.gguf Muse-Glimmer-1.5-30B-IQ4_XS-imatrix.gguf Q4_K
```

Prefill contracts the projections on the tensor cores in fp16 with fp32
sums: a piece of 512 rows or more through cuBLASLt, each weight first
turned into the binary16 `hgemm` would stage it as, in one 254 MiB scratch
(`muse::library`), or kept so where the card has memory its slots are not
planned for (`kept.rs`; all but 2 GiB of that, so a second program on the card
has to be there first), until a request needs more than was planned and they
make way for it; a narrower one through `kernels::hgemm`, shared with
the other dense models. Attention is fp16 with fp32 accumulation. A
decode step contracts the projections on integer dot products against
activations rounded to 22 bits a block of 32 (`muse/gemv.cuh`, the form
of `kernels::moe_kq`'s narrow pass), and its attention on the tensor
cores. The caches are fp16; a q8_0 cache is refused.

**Precision follows the route.** A decode row's bits do not depend on the
rows beside it. A prefill row's do depend on the piece's width, by the
summation order the library or `hgemm`'s split chooses for that shape; a
prompt cut into the same pieces gives the same bits, which is what prefix
reuse relies on.

## Three sequences of half a million on one card

Only a full layer's cache grows with the sequence: 13 layers × 2 KV heads
× 128 × 2 (key, value) × 2 bytes = **13 KiB a position**. A sliding layer
keeps a ring of the window plus a pass's rows, 156 MiB a sequence for all
39. So three sequences of 524,288 positions want 19.5 GiB of linear cache
and 0.5 GiB of rings beside 14.6 GiB of weights:

```sh
llmcuda -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf -c 1572864 -s 3
```

plans 37.25 GiB of the 47.27 a Quadro RTX 8000 has free, and pins about
25 GiB of host memory, sized from what the host has available, for the
checkpoints prefix reuse restores from.
Matrices in binary16 take all but 2 GiB of what the plan leaves free.
What it was run with is in
[BENCHMARKS.md](BENCHMARKS.md#three-sequences-of-524288-on-the-card).

Positions past 500,000 on a sliding layer rotate by angles of about 5e5
radians in its fastest pair; the rotation is computed so that the phase
survives there (`muse_qk`, tested at position 600,123).

## One sequence of a million

The trained context, 1,048,576 positions, is one slot's:

```sh
llmcuda -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf -c 1048576 -s 1 \
  --spec-type spec-dflash --spec-draft-model dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-draft-n-max 2
```

plans 32.25 GiB of the card's 47.27: 13 GiB of linear cache beside the
weights, the rings, a pass's scratch and the drafter. A decode step there
reads about as much cache as weights, so its attention is half the step;
a verify pass's rows read the cache about once between them
([Drafting](#drafting-dflash2)). What it was run with is in
[BENCHMARKS.md](BENCHMARKS.md#one-sequence-of-1048576-on-the-card).

## Chat format

The file's template is a harmony-like header format, rendered by the
server's Jinja (`--no-jinja` is refused):
`<|start|>assistant to=R<|message|>…<|eom|>`, the turn closed by `<|eot|>`.
The recipient routes the text: `to=self` is reasoning, `to=user` (or none)
and `to=commentary` are content, and any other recipient, when tools were
offered, is a tool call whose body is ATEM markup
(`<atem:invoke name="…"><atem:parameter name="…">…`), typed by the tool's
schema (`http::tools::parse_atem_call`). Reasoning effort is the
template's `reasoning_effort` (low, medium, high, xhigh — its default);
turning thinking off sends `low`, the least it has, since the template has
no off. The template writes the BOS itself.

## What exists, and what does not

- **Forward**: `MuseModel`, `MusePass` and `MuseState`. A prefill pass is
  built for a width and runs any piece up to it; a decode step advances up
  to eight sequences as rows of one pass, and a row's arithmetic does not
  depend on the rows beside it.
- **Serving**: `llmcuda_engine::models::muse_glimmer::serve`, the device thread's runtime
  for this architecture. Prefix reuse by `qwen4exp`'s route: an ended
  sequence stays resident, with checkpoints of its rings at the retention
  boundaries it passed, in host memory and, with `--cache-vram`
  ([CLI.md](CLI.md#checkpoints)), on the card.
- **Drafting**: a DFlash2 drafter (below), `llmcuda_engine::models::muse_glimmer::cuda::dflash2`.
- **Images and video** (on CUDA): the perception encoder of
  `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` behind `--mmproj` (below),
  `llmcuda_engine::models::muse_glimmer::cuda::vision`.
- **On HIP**: `llmcuda_engine::models::muse_glimmer::hip` is a forward of its own,
  with the same API. Every matrix is read in the file's own format by
  `gq`'s products (the quants that fit 16 GiB mix formats within a layer,
  so only neighbours of one format are stacked), its attention and
  row kernels are `gq::GqMuse`, and the token embedding is read through
  the file's mapping. The full layers' caches may be q8_0, both halves
  together (`--cache-type-k q8_0 --cache-type-v q8_0`), 7,072 bytes a
  position for the thirteen layers against binary16's 13,312; the rings
  stay binary16. A piece of a prompt before its last stops the last layer
  once its keys and values are cached, nothing reading the rest, unless a
  drafter taps the piece. The DFlash2 drafter runs on the same products
  (`muse_glimmer/hip/dflash2/`); a drafted sequence is the plain one where every
  matrix is Q4_K, Q5_K, IQ3_XXS or IQ3_S, as in UD-IQ3_M, and otherwise up
  to near-ties.
  Images (`--mmproj`) run on a tower of its own, `muse_glimmer/hip/vision.rs` on
  `gq::GqMuseVision`, which reads the projector in its own formats; its
  reference is `llmcuda_kernels::muse_vision::raster` (llama.cpp b13574's
  mtmd path). It takes no video.
- **Not implemented**, and refused at startup or admission rather than
  approximated: speculative decoding by anything but the DFlash2 drafter,
  a quantized KV cache on CUDA, video on HIP, the shared prefix tree's
  snapshots, decision requests, and on CUDA every matrix format but Q4_K
  and IQ4_XS.

## Images and video (`--mmproj`)

`mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` (`clip.projector_type =
muse-glimmer-1.5`, `llmcuda_model::MuseVisionConfig`) is a ViT of 50
blocks, 1,536 wide with 16 heads of 96 and a GELU MLP of 8,960, ported
from llama.cpp's `tools/mtmd/models/muse-glimmer.cpp` at `79513e8`:

- **Preprocessing** is llama.cpp's to the bit: a Pillow Lanczos resize to
  a grid of 28-pixel cells under `--image-max-tokens` (default 1,024, as
  llama.cpp's), 14-pixel patches, each channel `(v/255 - 0.5)/0.5`.
- **Patches** are embedded by two convolutions (an image's one frame
  through both, summed), given a learned 32×32 position grid resized
  bilinearly, and grouped into windows of 32×32 patches. Blocks 3, 7, …,
  47 and 49 attend over every patch, the rest within their window; every
  block rotates query and key by the patch's 2D position (θ 10,000).
- **Out**: each 2×2 cell of patches becomes one row of 6,144 (the pixel
  shuffle), and a three-layer GELU adapter takes it to the trunk's 6,656.
- **In the prompt**: `<|image_start|>`, a `<|patch|>` a row, `<|image_end|>`,
  where the template renders `<|patch|>` alone. The rows stand in for the
  placeholders' embeddings and are RMS-normalized as an embedding is
  (llama.cpp's `embd_norm` reads its input either way). Positions are
  plain: llama.cpp gives this model `MTMD_POS_TYPE_NORMAL`.

The device encoder works in binary16 with fp32 accumulation. From block
33 two channels carry massive activations, about 194,000 in the last
block's residual; binary16 holds them because the residual stream is
scaled by 1/16, folded into the weights that write it and the norms that
read it. Those blocks amplify any arithmetic difference — llama.cpp's own
CPU reference parts from an fp32 one by `1 - cosine` 5.8e-3 at the output
— so the device is held to the CPU reference (`muse_vision::encode`,
tested node by node against llama.cpp captures in
`llmcuda-kernels/tests/muse_vision_golden.rs`) to `1 - cosine` 1e-4 on
its worst patch through block 32 (measured 5e-5), and to `1 - cosine`
1e-2 at the output (worst measured 2.4e-3 against llama.cpp). A 1,000×600
image (735 tokens) encodes in 189 ms.

A request's images are encoded before it is admitted, one a step
([SCHEDULER.md](SCHEDULER.md#images-go-first-one-a-step)), and at its
admission go into one binary16 buffer it holds until its prefill has read
them.
A kept sequence holds a key from each image's content hash at its
positions, so a request is resumed only as far as its images match.
Resident, the encoder holds 4.2 GiB; `--mmproj-on-demand` keeps its
weights on the host and uploads them for each request with images.

**Video** ([API.md](API.md#video-input)) is what the template renders as
`<|video|>`. The server decodes it as llama.cpp's `mtmd-helper` does, with
the `ffmpeg` and `ffprobe` on its `PATH` (the Docker image has them; without
them a video is a 400), but for three things. It reads the probe from
`-show_streams`: the `-show_entries` list llama.cpp asks for names a section
ffprobe before 5.0 lacks, so there every clip fails to open. Where the
container has no count of its frames, as Matroska, WebM, FLV and MPEG-TS have
none, the packets are counted. And `ffmpeg` itself drops the frames that are not sampled, before it
converts any (`select`): the same bytes, and of a long clip far fewer through
the pipe. Frames at their displayed
size, two a second, at least two and at
most 600, an even count, frame `i` of `n` the clip's `trunc(i (N - 1) /
(n - 1))`. Each pair of frames is one encoder input, a frame through each
convolution, on a grid of 56-pixel cells (at most 256 rows a pair) pooled
2×2 before the shuffle. The prompt holds `<|vid_start|>`, then for each
pair `Time: X.Xs` (its first frame's time, after `<|vid_frame_separator|>`
for all but the first) and its rows, then `<|vid_end|>`. A clip's pairs
are encoded like images, a pair a step and all of them before the request's
first prefill piece: a minute of video at 720p, 60 pairs of 252 rows at
282 ms a pair, is about 17 s of encoding, twice that beside sequences that
decode and keep their share of the time, and 0.4 GB of rows held in host
memory. With `--mmproj-on-demand` they are encoded in one go at admission,
and the card's other sequences do not step meanwhile.

## Drafting (DFlash2)

`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`general.architecture =
dflash` with a `selector_hidden` tensor, `llmcuda_model::dflash2`) is the
[`qwen4exp` drafter](#dflash2)'s form at this model's width: five layers,
6,656 wide, 32 query and 8 key-value heads of 128, an FFN of 19,968,
every window sliding over 2,048 positions, NEOX rotation with base
500,000 over the whole head. Three things differ:

- **Its taps are layer inputs.** `target_layers` is `[2, 14, 26, 38,
  50]`, and llama.cpp's `muse-glimmer` graph names a tap
  `t_layer_inp[il] = inpL`: what the layer reads, the residual stream
  after the layer before it. `fc` (Q4_K) is cut into its five taps'
  columns at load, and each is applied after trunk layer `il - 1`.
- **Its block sees itself whole** (`dflash.attention.causal = false`):
  every row of `[last token, mask × n]` reads every row of the block and
  the context its window reaches, as llama.cpp's mask for this file does.
  `Dflash2Config` requires this form of a `muse-glimmer` drafter and the
  causal one of a `qwen4exp` drafter.
- **Its logits are raw.** The trunk's logits are scaled and soft-capped;
  the file carries neither key, and llama.cpp applies a drafter's own, so
  the trunk's output matrix is applied to the block's rows without them.

The products of a block's rows (sixteen at most) and of the trunk's head
over them are the integer tensor-core product, `MuseKernels::mma`; so are a
verify pass's taps and its rows' keys and values. A prefill piece's are
the fp16 GEMM. The two convolution projections and the selector's gate,
which the file stores in bf16, are the fp16 GEMM at any width. Attention
is the generic decode kernel at the drafter's geometry, a call a row; the
candidates are `MuseKernels::top_k`, and the selector's walk is the
`qwen4exp` drafter's, on the host. The block's embeddings are rows of the
trunk's table, raw, gathered on the card (`MuseKernels::gather`).

**The trunk checks a block in the decode step's arithmetic.**
`MusePass::verify` runs `[token, drafts]` of one sequence as the rows of a
decode step, each row's table segment the sequence's own caches at its
position: the GEMV and the decode attention give a row the same bits
whatever rows are beside it, so every row's logits are the ones a decode
step there would give. The decode attention launches every row's block
for a run of keys side by side, so the rows of one sequence read its keys
from memory about once, not once a row. The rows not kept are taken back
in place (`MuseState::rewind_in_place`); `MuseState` keeps how far it has
written, so a ring slot a rejected row overwrote counts against the rings'
slack. A drafted step never spans a retention boundary.

**Only a sequence decoding alone drafts.** Sequences decoding together
step as one decode pass (`MusePass::decode_tapped`) whose taps give each
row's features to its own sequence's context (`MuseDflash2::inject_many`,
each matrix one product over every run's rows). A context has no gap
when its sequence comes to decode alone. Each sequence has its own
context, made at admission.

**Batched drafting** (`--spec-draft-batched`) drafts for every decoding
sequence. `MuseDflash2::draft_many` runs up to three sequences' blocks as
one drafter pass: a block's rows attend within it and to its own context
only, its convolutions run over its own rows, and its candidates and
selector walk are its own. `MusePass::verify_many` then runs every
sequence's `[token, drafts]` on `MuseKernels::mma`, a table segment a
row, in a pass built for sixteen rows (`MusePass::with_rows`). Each
sequence keeps its rows as a single sequence's verify does, and the rest
are taken back in place. A row's bits do not depend on the rows beside
it, but they are the tensor-core product's, not the decode step's.

Measured: [BENCHMARKS.md](BENCHMARKS.md#dflash2-at-one-sequence), and
[three sequences](BENCHMARKS.md#dflash2-at-three-sequences).
Tested: the verify pass against decode steps; served tokens with the
drafter against without, alone and three at once; the tensor-core verify
pass of three sequences row for row against one-row passes; and batched
drafting's tokens together against alone (`muse_dflash2.rs`).

---

# Hy4.1-flash (`hy_v4_flash`)

[`Xylolabs/Hy4.1-flash-GGUF`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF),
`general.architecture = hy_v4_flash`, in `IQ3_S`: two shards, 67.27 GiB of
what a card needs and an n-gram table of 33.19 GiB that is read from host
memory. No card here holds it, so it is served split over two
([CLI.md](CLI.md)). It has its own forward
(`llmcuda_engine::models::hy_v4_flash`), on CUDA alone, over kernels in
`llmcuda_cuda::kernels::{hy4, hy4_trunk, moe_low}`. The arithmetic follows
llama.cpp's `src/models/hy-v4-flash.cpp` at `79513e8`. **Qwen3.6 remains the
engine's target.**

## Structure

| Property | Value |
| --- | --- |
| Layers | 42: twelve sparse-attention layers (0, 1, 5, 9, …, 41), thirty sliding-window layers |
| Residual | four parallel streams of 3,072. A block reads one mixture of them and writes its output back to each by a weight, both from a gate over all four; the head reads a last mixture |
| Attention | latent (MLA): a row caches 512 latent channels and a 64-channel rotary key, for all heads together. Queries through a rank of 1,024; query heads of 256, value heads of 256; a learned sink a head, which takes weight and gives nothing; the output gated by `sigmoid` of a projection of its own |
| Sliding layers | 64 heads, a window of 512 positions, rotary base 10,000 |
| Sparse layers | 32 heads, rotary base 10,000,000. Positions are pooled by four; an indexer of 16 heads of 128 scores every whole pool, and a row attends the best 511 and its own: 2,048 positions at most, whatever the length |
| Rotary positions | three components (time, row, column), equal for text |
| FFN | layer 0 dense, SwiGLU of 13,824. The others 512 experts of 1,536 in a latent space of 1,536, 16 a token, `sigmoid` routing with a bias for the choice alone, beside one shared expert of 1,536 in the model's own width |
| N-gram embedding (Engram) | before layers 1, 11, 21 and 31: sixteen rows of 96 a layer, found by hashing a token with those before it, in a table of 660,006,416 rows |
| Context | 1,048,576 trained |

[`Hy4Config`](../crates/llmcuda-model/src/hy4.rs) has what of this the usual
configuration has no field for.

## Formats

Attention's matrices, the shared expert and the token embedding are Q8_0,
the head BF16, the router and the stream gates F32. The experts are IQ2_XXS,
IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS, a format a stack and a mix a layer; the
n-gram table is IQ4_NL.

A pass of up to eight rows contracts the Q8_0 matrices by a GEMV in fp32,
several matrices of the same input in one launch; a wider one on the tensor
cores in binary16, by `kernels::hgemm` and from 512 rows by cuBLASLt. The
router goes with them. The experts have a narrow and a wide path of their
own (`kernels::moe_low`). So a decode row's bits do not depend on the rows
beside it, and a prefill row's do on its pass's width.

## What is where

Neither the token embedding nor the n-gram table is on a card. A pass
gathers its rows of both on the host: 64 rows of 54 bytes a token of the
second. `--engram` says where the table is read from: `host`, a copy in the
process's memory, or `mmap`, the file cache, which `--engram-preload` fills at
load and `--engram-lock` keeps filled. `device` is refused: the table is larger
than what a card has left.

| | A layer split | A tensor split |
| --- | --- | --- |
| A card has | some of the layers whole | of every layer, a run of the query heads, of the inner width of the shared and the routed experts, and of the vocabulary |
| Both have | nothing twice | the caches, the routing; the streams and the indexer of a decode step, where of a prompt's pass each of two cards has the streams of half the rows and picks for half |
| They exchange | the four streams of a pass, once | 3,072 values a row, twice a layer: their parts of a block's output, or of a prompt's pass half as many of those and as many of the next block's input; the indexer's 511 picks a row of a prompt, in the twelve sparse layers |

A sparse layer's caches grow with the sequence: 1,152 bytes a position of
keys and values in fp16 (612 in q8_0) and 64 of pooled keys. Over the twelve
that is 14.25 GiB for 1,048,576 positions, or 7.92. A sliding layer keeps a
ring of its window and one pass's rows. A layer split has each layer's
caches on one card, a tensor split all of them on every card.

A checkpoint of a sequence, what prefix reuse resumes from, is the 512 rows
behind it of each sliding layer: 16.9 MiB. The sparse layers' caches stay
where they are, and going back in them is forgetting the rows past the
position.

## One long conversation

One slot of 614,400 tokens on two cards of 48 GB, with images, the drafter and
the caches as they are computed:

```sh
llmcuda -m Hy4.1-flash-IQ3_S-00001-of-00002.gguf --split-mode tensor --split-cards 2 \
  -c 614400 -s 1 --cache-ram 4GiB --engram mmap --engram-preload --engram-lock \
  --mmproj mmproj-Hy4.1-flash-Q8_0.gguf \
  --spec-type spec-dflash --spec-draft-model Hy4.1-flash-DFly2.1-Q8_0.gguf --spec-draft-n-max 7
```

- `--split-mode tensor` decodes a token sooner, `layer` reads long prompts
  faster ([CLI.md](CLI.md#one-model-on-several-cards)).
- **The caches are in binary16**, the default. `-ctk q8_0 -ctv q8_0` is as fast
  to 1% and a little less exact
  ([BENCHMARKS.md](BENCHMARKS.md#binary16-caches-or-q8_0)): it is for lengths
  that binary16 does not fit.
- **All 1,048,576 positions it was trained for** fit with `-c 1048576 -ctk q8_0
  -ctv q8_0`, images and drafter included. In binary16 the most is some
  700,000 with both, and 850,000 with neither.
- **The host needs some 40 GiB of memory to spare**, 33.2 of them the n-gram
  table. `--cache-ram 4GiB` bounds the checkpoints, which left alone take
  9.9 GiB at this length and 16.9 at the longest.
- `--engram-lock` needs a limit of locked memory that allows the table
  (`ulimit -l unlimited`, Docker's `--ulimit memlock=-1`). Without the option
  the server runs, and slows to the disk's pace when something else pushes the
  table out of the page cache.
- The third line is for [images](#images) and the last is the
  [drafter](#drafting-dfly21). Either may be left out.

- **Two such conversations** fit with `-c 1228800 -s 2 -ctk q8_0 -ctv q8_0`,
  images and drafter included. Both writing, each has some 60 to 66 tok/s and
  neither drafts. While one reads a long prompt the other writes at about half
  of its speed, and the prompt takes twice as long for it
  ([BENCHMARKS.md](BENCHMARKS.md#several-slots));
  [`--decode-share`](SCHEDULER.md#the-decode-share) moves that balance.

What prompts that long take and return, and what other settings fit, is in
[BENCHMARKS.md](BENCHMARKS.md#one-long-sequence).

## Drafting (DFly2.1)

`Hy4.1-flash-DFly2.1` is the publisher's drafter for this model
(`llmcuda_model::dfly`; the GGUF is made by `tools/convert/hy4_dfly.py`):
five layers, 0.85 B weights and a block of eight rows, so seven tokens at
most. It has no embedding and no head of its own, and no caches.

- **Its layers read the target's.** Each is one of the model's sparse layers
  in form, paired with one of them (25, 29, 33, 37, 41), and attends that
  layer's own cache rows: the positions the target picked for the last row it
  ran and that row's pool, then the block's rows up to the one that reads.
  So it costs the same at any length, and going back in a sequence is
  nothing to it. A pass leaves the picks and the final hidden state of its
  last eight rows on the cards; a sequence whose last row is no longer among
  them, because another's pass came between, takes one plain step first.
- **The block** is the last token and seven masks. The target's hidden state,
  joined to the last token's embedding, is added to its first three rows by a
  learned gate each. Every row sees those before it alone, so a shorter
  block is the beginning of a longer one, to the bit.
- **Its tokens are chosen one after another.** Row `i`'s logits have a
  correction of rank 128 from the token chosen before it. A sigmoid over the
  row and that same state says how likely the target is to agree, given it
  did so far.

A tensor split shares the drafter as it does the model: a card has a half of
each layer's heads and channels and of the vocabulary. The file is Q8_0. In
bf16 (its layers and `fuse012`, not `k_b`, `v_b` and the correction's
output) it kept 2.992 of 7 tokens a position in place of 2.991, over 1,588
positions of seven texts.

**The model checks a draft in one pass** of `[last token, drafts]`, eight
rows at most, whose rows have the bits of steps of their own. So the text is
the one it writes without drafts, sampled text too: a row's token is chosen
or drawn as in a step, and the draft is kept where it is that token. The rows
after the first miss are taken back in place. They have been written, though,
up to seven past an answer's end, so a request that resumes some 20 to 30 rows
before that end can start up to three rows earlier than after a plain answer,
and reads its prompt's rest cut as from there.

**How many are drafted and checked is decided a step at a time**
(`drafting::length::Lengths`). A row more costs a sixth of a pass or so, since
it reads experts that the others do not. So a draft is checked as far as the chance that
its next token is kept is worth more than the time its row takes, at the rate
the steps so far have run at. The chance is the product of the drafter's
confidences, each corrected first, for they are too high: where it says 0.75
the target agrees 0.48 of the time. What passes cost by their rows is a table
that the server's own steps correct as they run. The next draft is one token
longer than was worth checking of the last. What the drafter says counts only
as far as the first tokens of this text's drafts were right, which every step
shows, and a text whose drafts lose is given one every thirteenth step. How
that was chosen is in
[BENCHMARKS.md](BENCHMARKS.md#hy_v4_flash-a-draft-is-checked-as-far-as-its-next-row-pays).

Only a sequence decoding alone drafts. Tested: [the reference, the kernels,
whole drafts and the served text](TESTING.md#hy41-flashs-drafter-dfly21).

## Images

`--mmproj mmproj-Hy4.1-flash-Q8_0.gguf`, the projector beside the weights,
0.83 GiB on the first card and some 0.25 GiB of work beside it. The tower is
Qwen3-VL's in form, 27 blocks of 1,152 in cells of 2 by 2 patches; behind it a
convolution halves lines and columns, two matrices bring a cell to the model's
3,072, and **every line ends in a learned newline row**. So an image of `w` by
`h` patches is `(w / 2 + 1) * (h / 2)` tokens: one of 512 by 512 pixels is 272,
one of 1,024 by 1,024 is 1,056. `--image-max-tokens` counts them without the
newlines.

**Where the publisher's code and llama.cpp part, the engine follows the
publisher** (SGLang's `models/hunyuan_v4_flash.py`, `models/hunyuan_v4_vl.py`
and `multimodal/processors/hy_v4_vl.py`). They part in four things, none of
which text has:

| | The publisher, and the engine | llama.cpp at `79513e8` |
| --- | --- | --- |
| A sliding layer's window | the last 512 tokens, an image's among them | 512 of rotary time, in which an image is as long as its longer side |
| The n-grams of a token after an image | hash the token that the image stands under | hash the padding token |
| The activation in the tower's blocks | GELU by the error function | its `tanh` form |
| An image's size | 32 pixels a cell, half rounded to even, up to 4,096 cells | 2,116 cells unless told otherwise |

Both agree on the rest. The image has rotary positions of a time, a line and a
column, the newline one column past its line, and the text after it goes on
from the larger of its lines and columns. An image's rows have no n-gram
embedding.

The tower runs when the request is admitted, and its rows wait in host memory:
a pass gathers them there with its token embeddings and the n-gram rows, on
every card. So a chunk may begin or end inside an image, and so may what a
later turn resumes. A resident sequence remembers where its images stand and a
digest of each, and only a prompt with the same ones goes on from behind them.
Requests with images draft like any others; the drafter reads the model's
caches and has no need to know.

What was checked is in [TESTING.md](TESTING.md#hy41-flashs-images).

## Text

What the server does with this model's text: its tokenizer, template, tool
calls and stop token. It was checked against llama.cpp at `79513e8` on the
file's metadata alone. Replies the model itself wrote have been through it
since, streamed and whole, with reasoning and with two tool calls in one
turn; those were read, not compared with another server's.

- **Tokenizer**: 120,832 tokens, GPT-2 BPE with the `hy_v4` pre-tokenizer.
  The publisher's `tokenizer.json` and llama.cpp (`src/llama-vocab.cpp`,
  `LLAMA_VOCAB_PRE_TYPE_HY_V4`) make three splits, each of every piece of
  the one before: digits in threes, runs of kana and ideographs, then words,
  punctuation and whitespace. The server makes them with one pattern. Ids
  are llama.cpp's but for some characters new in Unicode 16, which the
  regex library in `tokenizers` 0.22 does not know yet. No BOS is added:
  the BOS token opens every turn, and the template writes it.
  `<｜hy_end:opensource｜>` (120,025) is the only end of a turn.
- **Template**: the file's, rendered by the server's Jinja. It has two
  reasoning efforts, `high` and `no_think`. The reasoning of turns before
  the last user message is kept only where tools are offered, and under
  `no_think` none is. Tool results are put in the order of their calls by
  the calls' ids.
- **Calls and reasoning**: `<think:opensource>…</think:opensource>`, then the
  answer, then tagged calls ([API.md](API.md#tool-calling)). The server
  finds the format, the suffix included, by rendering a call and reading the
  tags off it (`http::jinja`, `written_call_syntax`); the parser and the
  grammar are built from what it read
  (`llmcuda_grammar::CallSyntax::ArgTags`).
- **Images**: the template writes
  `<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>`
  for one, and the pad stands for [its rows](#images), as many times as it has
  them.

What checks it is in [TESTING.md](TESTING.md#hy41-flashs-text).

## What exists, and what does not

- **Forward**: `HyModel`, `HyState` and `HyCheckpoint`, written once for one card
  and for several, whose exchanges do nothing on one.
- **Serving**: chunked prefill, decode, drafting, and prefix reuse by
  checkpoints, as `muse-glimmer`'s; under a layer split a prompt's pieces go
  through the cards as a pipeline.
- **Images**, by `--mmproj`, with drafting or without.
- **Not done**: video, `--mmproj-on-demand`, HIP, and any drafter but DFly2.1.

# NemoChonk Nano 95B A7B (`nemochonk`)

[`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF),
`general.architecture = nemochonk`, in `IQ3_S` (37.2 GiB of tensors), which one
card holds, and in llama.cpp's `Q4_K_M` (55 GiB), which takes two
([below](#q4_k_m-over-two-cards)). A
hybrid: most layers are recurrent, eight attend sparsely, and the routed
experts work in a narrow latent space. It has its own forward
(`llmcuda_engine::models::nemochonk`), kernels (`llmcuda_cuda::kernels::nemo`,
and `moe_low` for the experts), and serving runtime, on CUDA alone. The
arithmetic follows llama.cpp's `src/models/nemochonk.cpp` at `0fd7adf8e`;
the CPU reference, whose module page draws a layer, is
`llmcuda_kernels::nemochonk`. **Qwen3.6 remains the engine's target.**

## Structure

| Property | Value |
| --- | --- |
| Layers | 40, not periodic: lists in the file say which attend (3, 7, 12, 17, 22, 27, 32, 36), which have a dense MLP (0, 1, 38, 39), which have none (2, 6, 11, 16, 21, 26, 31, 35) and which have experts (the other 28) |
| Hidden | 3,072, in three residual streams: a block reads a weighted sum of them and writes back to all three through a 3x3 mix |
| Recurrent layers | 32: 24 heads with 128-wide keys and 64-wide values, a causal convolution of 4 taps, and **three** delta-rule updates a token |
| Attention layers | 8: 16 query heads of 256 over **one** key and value head, no position embedding. Past 2,048 positions a row reads the 2,048 its indexer scores best: 4 query heads of 128 over one key |
| Experts | 512, 10 a token, 768 -> 4,096 -> 768 between two latent projections, beside a shared expert of 4,096. Router by sigmoid; the bias is added to the scores that pick, not to the weights, which are normalized over the ten and scaled by 3.16 |
| Order | the router and the routed experts read the streams from **before** the layer's mixer, the shared expert from after it |
| Activation | `relu(16 tanh(x / 16))^2` in every MLP. The bound is in llama.cpp's code, not in the file |
| Dense MLP | 12,288, ungated |
| Context | 1,048,576 trained |
| Vocabulary | 262,144; BOS 1, end of turn 2 |

`ModelConfig::from_gguf` returns the usual configuration with
[`NemoConfig`](../crates/llmcuda-model/src/nemochonk.rs) among its settings.

## Formats

| Tensors | Format |
| --- | --- |
| routed experts, up and down | IQ2_XXS, IQ2_S, IQ3_XXS or IQ3_S, by layer and stack |
| recurrent projections, shared expert | IQ2_XXS to IQ4_XS and Q4_K, by tensor |
| attention's query and output, the latent projections, the dense MLPs | Q8_0 |
| attention's key and value, the indexer's, the decays' and rates', the embedding | BF16 |
| the router, the indexer's weights, the convolutions, norms and stream weights | F32 |
| the head | Q4_K |

Those are the `IQ3_S` file's. A file of llama.cpp's own mix, `Q4_K_M`, has Q4_K
nearly throughout, the embedding with it, and Q6_K for the head and for some of
the value projections and of the matrices that write back; its stream mixes are
F16. The four rows of the indexer's weights are Q4_K there and are widened to
F32 at load, for the products over blocks take eight rows at a time. Another,
`MXFP4_MOE`, has every layer's routed experts in MXFP4 and every other matrix in
Q8_0, the head and the embedding with them; its router is F32.

The experts are `moe_low`'s, packed at load. A pass of up to six rows
contracts everything else on GEMVs against activations rounded to 22 bits a
block of 32, and a row's bits do not depend on the rows beside it. A wider
pass is on the tensor cores in binary16 with fp32 sums (`hgemm`, which reads
the codebook formats inside its loop; from 512 rows cuBLASLt for the wide
matrices, each turned into binary16 just before), its router and its
recurrence with them. How a prompt is cut into passes therefore changes the
last bits of what follows it.
The embedding table, 1.5 GiB in BF16, 0.80 in Q8_0 and 0.42 in Q4_K, stays in
host memory.

## One long sequence

A position is 2 KiB of indexer keys and, of keys and values over the eight
layers, 8 KiB in binary16 or 4.25 in `q8_0`; a sequence is 30.2 MiB of
recurrent state besides, whatever its length. To serve one conversation of
614,400 tokens with images and drafts on one Quadro RTX 8000:

```sh
llmcuda -m NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --spec-type draft-mtp --spec-draft-model mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -c 614400 -s 1 --prefill-chunk 2048 --cache-type-k q8_0 --cache-type-v q8_0
```

What the server plans of the card's 47.27 GiB leaves of it, in GiB:

| One slot of | Cache | Text only | Image tower | MTP block | Both |
| ---: | --- | ---: | ---: | ---: | ---: |
| 614,400 | `q8_0` | 6.53 | 4.84 | 4.30 | **2.62** |
| 614,400 | binary16 | 4.33 | 2.65 | 1.83 | 0.15 |
| 1,048,576 | `q8_0` | 3.94 | 2.26 | 1.39 | does not fit; 1.33 with the tower on demand |
| 1,048,576 | binary16 | 0.19 | does not fit | does not fit | does not fit |

1,048,576 is the trained context. Binary16, the default without the
two cache flags, is at most 2% faster and predicts a text no better at
614,000 tokens; with a million positions it runs on a card that nothing else
touches. A pass of 4,096 rows beside `q8_0` takes 0.52
GiB more and is no faster at a million positions. The figures, and what a
prompt that long returns, are in
[BENCHMARKS.md](BENCHMARKS.md#nemochonk-nano-95b-a7b-nemochonk).

**Two and four conversations** take the same command with other slots. Two of
614,400 tokens, images and drafts included, want `--mmproj-on-demand` and leave
0.09 GiB, so nothing else can use the card; four of 307,200 leave as much, with
the drafter and without images:

```sh
llmcuda -m NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --mmproj-on-demand \
  --spec-type draft-mtp --spec-draft-model mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -c 1228800 -s 2 --prefill-chunk 2048 --cache-type-k q8_0 --cache-type-v q8_0

llmcuda -m NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --spec-type draft-mtp --spec-draft-model mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -c 1228800 -s 4 --prefill-chunk 2048 --cache-type-k q8_0 --cache-type-v q8_0
```

Two that write at once have 84 to 92 tok/s each at 2,300 tokens and 56 to 62 at
592,000, four have 53 and, at 299,000, 41
([BENCHMARKS.md](BENCHMARKS.md#two-and-four-slots)). While one reads a long
prompt the others write at about half of their speed, and the prompt takes
twice as long for it; [`--decode-share`](SCHEDULER.md#the-decode-share) moves
that balance. For four with images, `-c 1048576 -s 4` with the first command's options is planned
with 1.24 GiB left.

Of the plan 0.85 GiB is a pass's scratch: one allocation in which blocks that
never run together lie over each other (`nemochonk/cuda/scratch.rs`), laid
out before there is a device, so the plan is what is allocated.

## `Q4_K_M` over two cards

[`AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF)
is an edit of the model's weights, in llama.cpp's `Q4_K_M`: 55 GiB in two
files, which a card of 48 GB does not hold and two do. With images, drafts and
one conversation of 614,400 tokens:

```sh
M=NemoChonk-Nano-95B-A7B-Preview
hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF \
  --include '*Q4_K_M/*.gguf' --include 'mmproj-*.gguf' --local-dir models
hf download ISTA-DASLab/$M-GSQ-RCO-GGUF mtp-$M-MXFP4.gguf --local-dir models
curl -O https://raw.githubusercontent.com/ggml-org/llama.cpp/master/models/templates/mistralai-NemoChonk.jinja

CUDA_VISIBLE_DEVICES=1,2 llmcuda \
  -m models/$M-Uncensored-Q4_K_M/$M-Uncensored-Q4_K_M-00001-of-00002.gguf \
  --split-mode tensor --split-cards 2 --chat-template-file mistralai-NemoChonk.jinja \
  --mmproj models/mmproj-$M-BF16.gguf \
  --spec-type draft-mtp --spec-draft-model models/mtp-$M-MXFP4.gguf \
  -c 614400 -s 1 --prefill-chunk 2048
```

- **The cards** are the two that NVLink joins; `nvidia-smi topo -m` names them.
  Without it use `--split-mode layer`, of which 72 MiB cross for a pass of
  2,048 rows and 36 KiB for a token. A tensor split sends each way some 0.9 GiB
  for such a pass, and a decode step waits for the link 92 times.
- **The template** is not optional for tools and images: the file's own is cut
  down to text ([below](#chat-format)).
- **The drafter** is the publisher's, made for the weights before the edit. It
  changes no token, and it brings about as much here.

**`--split-mode` is a choice between answers and long prompts:**

| | `tensor` | `layer` |
| --- | --- | --- |
| A card has | half of the recurrent heads, half the inner width of every feed-forward block, routed experts' too, and the attention layers' caches whole | layers 0 to 19, or 20 to 39, with their caches |
| A prompt | is read by both cards, layer by layer: 5,600 to 5,900 tok/s from 7,000 tokens on | by both at once, one pass behind the other: 5,600 to 6,900 |
| A token | both write, half of each layer: 149 to 174 tok/s, with drafts 167 to 231 | one card's layers after the other's, the idle card helping: 128 to 150, with drafts 142 to 182 |
| Four sequences | 270 to 321 tok/s in all | 196 to 222 |
| Positions of cache, over all slots | about 1.4 million in binary16, 2.4 in `q8_0` | 2.6 and 4.2 |

([BENCHMARKS.md](BENCHMARKS.md#q4_k_m-over-two-cards) has the figures by
length.) So `tensor` unless most of the work is reading long prompts that are
new, or many long conversations are to be kept. With drafts, a new prompt of
144,000 tokens has its first token after 25 seconds and not 21, which some
4,500 written tokens make up for; one of 30,000 has it after 5.2 and not 4.4,
which 600 do, and one of 7,000 as soon. A conversation's next turn reads only
what is new in it.

Either way the second card has the head and the MTP block. The image tower is
on the first, or in a tensor split half on each, which encodes a picture in two
thirds of the time, as long as the second has room for it
([below](#images---mmproj)). What the server plans leaves of their 47.27 GiB
each, in GiB, with the tower and the block loaded:

| Slots | Cache | `tensor` | `layer` |
| --- | --- | ---: | ---: |
| 1 of 614,400 | binary16 | 10.89 and 8.17 | 12.05 and 12.32 |
| 1 of 1,048,576 | binary16 | 6.75 and 3.51 | 9.98 and 9.73 |
| 4 of 262,144 | binary16 | 6.70 and 3.46 | 9.93 and 9.69 |
| 3 of 614,400 | `q8_0` | 5.73 and 2.37 | 9.45 and 9.09 |
| 4 of 600,064 | `q8_0` | 1.16 and 0.19, the tower on the first | 7.78 and 7.00 |
| 4 of 614,400 | binary16 | does not fit | 3.21 and 1.29 |
| | `q8_0` | does not fit | 7.61 and 6.78 |
| 2 of 1,048,576 | binary16 | does not fit | 4.96 and 3.47 |
| | `q8_0` | 4.23 and 0.68 | 8.71 and 8.15 |
| 4 of 1,048,576 | `q8_0` | does not fit | 2.43 and 0.31 |

Loaded and used, of these: one slot of 614,400 under either, with a prompt of
589,000 tokens; the tensor split's three of 614,400 and four of 600,064, with
555,000 in each; and without the tower four of 262,144 under either, with
133,000 in each; the layer split's two of 1,048,576 and four of 614,400 before
the cards helped each other, which takes 0.5 to 0.8 GiB of each. Where that is
not left, a layer split does without it, and writes 115 tok/s where it would
write 147 (3,231 tokens in, no drafts).

**Three or four conversations of 600,000 tokens** take the command above with
`-c 1843200 -s 3` or `-c 2400256 -s 4`, and `-ctk q8_0 -ctv q8_0`. Three that
write at once have 94 to 97 tok/s each up to 30,000 tokens and 58 at 557,000;
four have 75 to 81 and 45. Four leave 0.2 GiB of the second card, so nothing
else can use it.

A tensor split is over two cards, no more and no fewer. In a layer split only
two that reach each other's memory help each other.

### `MXFP4_MOE`, for several conversations at once

The same repository has the same weights as `MXFP4_MOE`, the routed experts in
MXFP4 and the rest in Q8_0: 49.7 GiB in two files. It runs over the same two
cards, with images and drafts. Three conversations of 614,400 tokens:

```sh
hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF \
  --include '*MXFP4_MOE/*.gguf' --local-dir models

CUDA_VISIBLE_DEVICES=1,2 llmcuda \
  -m models/$M-Uncensored-MXFP4_MOE/$M-Uncensored-MXFP4_MOE-00001-of-00002.gguf \
  --split-mode tensor --split-cards 2 --chat-template-file mistralai-NemoChonk.jinja \
  --mmproj models/mmproj-$M-BF16.gguf \
  --spec-type draft-mtp --spec-draft-model models/mtp-$M-MXFP4.gguf \
  -c 1843200 -s 3 -ctk q8_0 -ctv q8_0 --prefill-chunk 2048
```

The template, the projector and the MTP block are the ones above.

| | `MXFP4_MOE` | `Q4_K_M` |
| --- | ---: | ---: |
| Tensors, GiB | 49.7 | 55.0 |
| One writes, with drafts, up to 30,000 tokens | 177 to 220 tok/s | 182 to 218 |
| Two write, in all | 282 to 306 | 256 to 274 |
| Three write, in all | 349 to 376 | 291 to 321 |
| Left of each card, three slots of 614,400 in `q8_0`, planned, GiB | 8.48 and 5.02 | 5.73 and 2.37 |
| Of that, dense weights in binary16 too, all but 2 GiB at most | 3.4 and 3.0 | |

Without the MTP block, one conversation alone writes 140 to 148 tok/s with this
file, less than with `Q4_K_M`: a row alone reads 5.5 GB of weights and not 4.0.
Prompts from 7,000 to 30,000 tokens are read at 6,650 to 6,850 tok/s. Three slots
of 520,000 tokens each are read in a little over four minutes, and write some
300 tok/s in all then
([BENCHMARKS.md](BENCHMARKS.md#mxfp4_moe-over-two-cards)).

What a server has left once it has loaded, but for what its slots are planned
for and 2 GiB, it keeps the dense weights in, in binary16 beside their blocks:
prompts are read 3 to 4% faster for it, and answers are the same. They make way
for a request that takes more of the context than its slot's share, or that
resumes such a one, and are not had back before the server starts again; the log
says how much went.

## Images (`--mmproj`)

`mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (`clip.projector_type =
pixtral`, `llmcuda_model::PixtralConfig`) is a ViT of 30 blocks, 2,048 wide
with 16 heads of 128 and a gated SiLU MLP of 6,144, no biases and every norm
an RMS norm, ported from llama.cpp's `tools/mtmd/models/pixtral.cpp` at
`0fd7adf8e`. Its Q8_0 and BF16 files are read. The numbers here are the Q8_0
file's; the BF16 one has been run on the `Q4_K_M` model, over two cards.

- **Preprocessing** is llama.cpp's to the bit: OpenCV's bicubic resize to a
  grid of 28-pixel cells, sides rounded up, within 1,540 pixels a side and
  `--image-max-tokens` cells (default 1,024), in 14-pixel patches.
- **Blocks** attend over the whole image. The rotary turns a head's first half
  by the patch's row and its second by the column.
- **Out**: the four patches of a 2×2 cell through one matrix, and a two-matrix
  GELU adapter to the trunk's 3,072.
- **In the prompt**: an `[IMG]` a cell, `[IMG_BREAK]` after each row of them
  and `[IMG_END]` after the last, where the template renders `[IMG]` alone. So
  an image is `(columns + 1) * rows` tokens: 380 for 512×512, 432 for 640×480,
  at most 1,024 cells and their rows' ends. The tower's rows take the place of
  the `[IMG]` embeddings; the other two are ordinary tokens (the projector's
  `v.token_embd.img_break` is the model's own embedding of `[IMG_BREAK]`, bit
  for bit).

The device's tower (`nemochonk/cuda/vision`) contracts in binary16 with sums
in fp32 and keeps its residual in fp32. It holds 1.68 GiB, its matrices in the
file's Q8_0, each turned into binary16 where it is used (3.1 GiB of a BF16
file), and works in the scratch of a forward pass, which no pass uses while an
image is encoded. So nothing is reserved for it but its weights; with
`--mmproj-on-demand` not even those, but 0.06 GiB, the blocks passing through
that scratch from page-locked host memory. Either way gives the same bits.

Over two cards by tensor each has half of every block: half of the heads, half
of the feed-forward's inner columns, and half of the weights. Both keep the
whole residual, and send each other their parts of what is added to it, in
binary16, 16 MB each way for each of 60 sums of a 1920×1080 picture; so without
NVLink it is as poor a choice as the split itself. The server plans it so where
both cards have room for their halves with the context asked for, and else, as
in a layer split, has all of the tower on the first card: its start says which,
"half of the tower". The rows are not the same bits as one card's, and as near
to the reference: 3.6e-5 of `1 - cosine` where one card has 2.2e-5.

The last blocks carry activations
of up to 363,000 in the pictures seen, past binary16's 65,504, so what goes
between the feed-forward's two matrices is held in units of 64. They amplify any
difference in arithmetic: the residual stays
within 8.2e-6 of `1 - cosine` of an fp32 reference and the output within
2.5e-4, where llama.cpp's eight-bit rounding turns it by up to 1.6e-2
([ORACLE.md](ORACLE.md#its-image-tower)).

A request's images are encoded before it is admitted, one a step
([SCHEDULER.md](SCHEDULER.md#images-go-first-one-a-step)), and wait in host
memory, where the embeddings of its tokens are too. A kept sequence knows an
image by its content, so a request resumes only as far as its images are the
same. Those it resumes past are not encoded again, nor are those that were
encoded lately.

## Drafting (`--spec-type draft-mtp`)

`mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` is the publisher's MTP block,
one more layer in a file of its own (`nemochonk/cuda/mtp.rs`, ported from
llama.cpp's `build_mtp`). Its row at a position is made of the trunk's last
row there and the embedding of the token after it, and its logits are of the
token after that; to draft further it reads its own last row in the trunk's
place. The layer attends as the trunk's sparse ones do, over one residual
stream, and has 512 routed experts in MXFP4: a block is 32 four-bit floats
under a power of two, which `moe_low` packs at load without changing a weight.

**No token changes**, whether it is chosen greedily or drawn from a seed. A
drafted token is verified in the decode step's own arithmetic, in which a
row's bits do not depend on the rows beside it, so the row after a draft that
was kept is the row plain decoding has. What a draft that was not kept leaves
behind is taken back:

- **Recurrent layers** carry 30.2 MiB from token to token. A pass that
  verifies drafts keeps what is carried after each of its rows, and the state
  becomes that of the last row that stands.
- **Caches**, the indexer's keys and the block's own among them, are written
  over from the first position that did not stand.
- **The block reads only the trunk's rows.** What it wrote while drafting is
  its own guess and is written over once the trunk's rows are there; a prompt
  goes through it a pass behind the trunk, and an image's rows with it.
- **A checkpoint** has the trunk's rows that the block has not read yet
  beside the recurrent state, 30.6 MiB in all, so a resumed sequence drafts
  what it would have.

How long a draft is follows the text (`drafting/length.rs`, which Hy4.1-flash
uses too). A row more in a pass costs a third of a step, for it reads experts
of its own, and nearly half of one 600,000 tokens in, where it scores as many
positions for itself. The block says how likely each token is, and it goes on
while another would pay for itself; of what it drafted, as much is verified as
is expected to pay at the rate the text is running at, down to none. What
passes cost is taken from the server's own steps. `--spec-draft-n-max` is the
most, 3 at most, which is the default and the setting.

A sequence that decodes alone is drafted for so. Two or three that share a
pass are drafted for together, in one pass of the block, a token each at most,
where the row that verifies it is worth its time
([BENCHMARKS.md](BENCHMARKS.md#nemochonk-sequences-that-decode-together-read-the-weights-once)).
More are not, for a pass has six rows,
and the block goes over the rows it has missed some 30 at a time, so that it
can draft again once the others are done. The file repeats the model's
embedding and head in Q8_0. They are not loaded: the model's own serve the
block as well, and that is 0.8 GiB less. What the block costs is 1.68 GiB of
weights, one more layer of caches (0.46 GiB at 614,400 positions in `q8_0`)
and 0.09 GiB for taking back. [BENCHMARKS.md](BENCHMARKS.md#drafts) has what
it brings: more on maths, code and edits than on prose, and least on Chinese.
From half a million tokens on a story is written 2 to 3% slower with it and
code still 1.2 to 1.3 times as fast, so leave its two options out for long
prose alone.

## Chat format

Mistral's: `[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]` with the
reasoning effort, `[INST]`. The model writes `[THINK]..[/THINK]` itself, and a
call as `[TOOL_CALLS]NAME[ARGS]{..}`, its arguments one JSON object. The
server tells the spans apart by those tokens (`http::generate::spans`), and
with tools offered holds a call to an offered name and its declared
parameters (`llmcuda_grammar::CallSyntax::Json`). Efforts are `low`, `high`
(the default) and `max`; thinking off is `low`, the least the template has.
The pre-tokenizer is `tekken-num3`, which groups digits in threes from the
right. The file recommends a sampling (temperature 1, min-p 0.005), and a
flag or a request that names none gets it.

Some requantized files have the template cut down to its text: it renders
turns and the effort, and drops tools, calls and images without a word. The
server warns at startup when a template drops calls.
`--chat-template-file` gives it a whole one: the publisher's file has it, and
so does llama.cpp, as `models/templates/mistralai-NemoChonk.jinja`.

## What exists, and what does not

- **Forward**: `NemoModel`, `NemoPass`, `NemoState`. A pass is one
  sequence's consecutive positions, or the next token of each of up to six
  sequences (`run_together`), or that of two or three with a draft behind each
  (`verify_together`): a row then reads and writes its own sequence's caches
  and states, whose addresses go with the launch, and the weights are read
  once for all.
- **Serving**: chunked prefill, decode, plain or drafted, a pass for up to
  six sequences together, and prefix reuse by checkpoints of the recurrent
  states, as `muse-glimmer`'s.
- **Several cards**: split by layer (`cuda/cards.rs`, `cuda/share.rs`) over
  two or more, or by tensor (`cuda/halves.rs`) over two, with everything above.
  What a layer split computes is what one card does, to the bit; a tensor split
  adds in another order, so its last bits differ (`tests/nemochonk_split.rs`).
- **Not done**: HIP, and a split by tensor over more than two cards.
