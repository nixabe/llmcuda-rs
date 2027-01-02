# Benchmarks

Where `llmcuda-rs` stands against `llama.cpp` on the target host, the method
behind it, and two durable lists: **WHY** and **WHY NOT**.

## Setup

| | |
| --- | --- |
| Hardware | 3× Quadro RTX 8000, sm_75 (Turing), 47.3 GiB usable, 672 GB/s, 72 SMs, 6 MiB L2 |
| Host | 125 GB RAM, 12 vCPU, CUDA 12.4, driver 595.84 |
| llama.cpp | build 10456, commit `fd6863a69`; the † rows of the standing, build 12688, commit `ae6a7ad2c` |
| Model | `Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf` — 30.36 GiB, 35.51 B params |
| Second model | `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`qwen35`, dense) — 29.30 GiB, 26.90 B params |
| Third model | `Inkling-2-Mini-UD-Q4_K_XL.gguf` (`inkling2_loop`) — its own section below |
| Fourth model | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (`muse-glimmer`, dense) — 14.60 GiB, its own section below |
| Fifth model | `Hy4.1-flash-IQ3_S` (`hy_v4_flash`, over two cards) — 67 GiB and a 33 GiB n-gram table, its own section below |
| Sixth model | `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` (`nemochonk`) — 37.2 GiB, measured on another host with one Quadro RTX 8000, its own section below, and a `Q4_K_M` and an `MXFP4_MOE` of it over two cards of this one |

llama.cpp at its own best settings, three parallel sequences, one card:

```sh
llama-batched-bench -m Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf \
  -ngl 99 -sm none -fa on -b 4096 -ub 4096 -ctk f16 -ctv f16 \
  -npl 3 -npp <ctx> -ntg 32
```

The bar is the faster of `-ub 2048` (llama.cpp's better decode setting) and
`-ub 4096` (its better prefill setting at most depths). Its decode bars at
`-ub 2048`, N=3: **187.90 tok/s** at 2K, **153.79 tok/s** at 32K.

## Current standing

One card, N=3, llama.cpp at `-np 3 -b 4096 -ub 4096`; prefill on GPU 2,
decode on GPU 1. Apart from the † rows, not re-measured since the
[engine-only campaign](OPTIMIZATION_CAMPAIGN.md#final-comparison-with-the-original-implementation),
which has its own pairs and the single-sequence numbers.

| cell | llmcuda-rs tok/s | llama.cpp tok/s | margin |
| :--- | ---: | ---: | ---: |
| prefill 512 | 3,281.0 ± 8.6 | 3,007.5 | **+9.1%** |
| prefill 2K † | 4,254.3–4,287.2 | 3,975–4,170 | **+2.0% to +7.8%** |
| prefill 8K | 3,665.5 ± 16.8 | 3,201.8 | **+14.5%** |
| prefill 32K | 2,790.3 ± 5.8 | 2,655.1 | **+5.1%** |
| prefill 65K | 2,226.0 ± 0.2 | 2,142.8 | **+3.9%** |
| prefill 128K | 1,564.5 ± 0.3 | 1,551.6 | **+0.8%** |
| decode 2K † | 217.5 / 217.9 | 205.2–210.2 | **+3.5–6.2%** |
| decode 32K | 165.7 / 166.5 / 165.2 | 151.0 / 150.4 / 150.8 | **+9.5–10.7%** |

**† The two 2K rows are against llama.cpp build 12688 (`ae6a7ad2c`), and both
margins are thin.** Every other row is still against build 10456 and has
not been re-measured; do not read a margin from them. Between the two builds
llama.cpp's Turing path gained a fused MoE gate/up/SwiGLU GEMM, a device-built
expert tile list, a four-column GDN recurrence and MoE fusion at multi-token
decode widths (`mmq.cuh`, `mmid.cu`, `gated_delta_net.cu`, `mmvq.cu`).

Where a 6,138-token pass goes, as kernel milliseconds (`nsys -t cuda`,
whole-process sums over six engine passes and four llama.cpp passes;
llama.cpp's include its cold first pass, so its column is high):

| work | llmcuda-rs | llama.cpp 12688 |
| :--- | ---: | ---: |
| routed experts, gate/up with SwiGLU | 352.4 | 341.4 |
| routed experts, down | 221.9 | 186.4 |
| expert dispatch, weighting and combine | 64.4 | 53.5 |
| MoE router | 38.6 | ≤ 31.0 |
| GDN recurrence | 171.2 | 194.6 |
| Q8_0 projections with every activation quantize | 445.7 | 401.8 |
| every kernel | 1,427 | 1,458 |

The engine is ahead in one row, the recurrence, and behind in every other,
and the two totals are closer than the cell: llama.cpp's column carries a cold
pass the engine's does not, so the table places the work and does not by
itself account for the margin. The engine's
recurrence row is its folded scan (138.5 ms) and the fused prelude ahead of it
(32.8 ms), and the prelude also carries the causal convolution and the SiLU,
so the row overstates the engine's side. Its projections row includes the GDN
output norm that quantizes in place (18.8 ms), which is a norm and a SwiGLU as
well as a quantize. What is left is in the routed-expert down projection and
the dense projections, 35 to 44 ms each. llama.cpp's router is three cuBLAS
`sgemm` shapes that the profile does not separate from its other fp32 GEMMs,
hence the bound; its `concat_non_cont` (41.3 ms) is in no row. Its expert
activation quantize (14.0 ms) is in the projections row, while the engine's
is inside its expert kernels.

The two columns do not run the same shapes. llama.cpp at `-ub 4096` splits
the 6,144 tokens into a 4,096-token and a 2,048-token pass, so its experts see
128 and 64 tokens each on average and it picks 128- and 64-token tiles for them
(`mmq.cu`, `ggml_cuda_mmq_get_J_best`); the engine runs one 6,138-token pass
through 64-slot blocks. Read llama.cpp's rows by the launch grid as well as
the kernel name: its routed down projection and its dense projections are the
same `mul_mat_q<Q8_0, 128>` instantiation, and a table that splits them by
name alone credits the 2,048-token pass's gate/up to the down projection.

The † rows were taken on a different host: one RTX 8000, 31 GB RAM, driver
595.99. Processes alternated rather than paired within a process: six
`bench_forward` processes (4,287.2 ± 13.8, 4,268.3 ± 14.0, 4,267.2 ± 15.1,
4,254.3 ± 13.5, 4,272.1 ± 6.4, 4,265.0 ± 11.4) and two `bench_decode_batch`
processes for the engine, two `llama-batched-bench` processes at
`-npl 3,3,3,3,3,3,3,3,3,3,3,3 -npp 2048 -ntg 128`, one per `-ub`. The
llama.cpp ranges are the sixth to twelfth passes of both processes: its first
pass is a cold start and it is still rising for four more (3,424 → 3,739 →
3,954 → 3,884 → 4,084 tok/s at `-ub 4096`), so a process given only four N=3
passes reads 3,959–4,076 on its last and flatters the engine. Warmed, its
passes scatter more than the engine's processes do, 4,043–4,113 at `-ub 4096`
and 3,975–4,170 at `-ub 2048`, and the margin's width is that scatter. Its
decode settles by the fourth pass. At N=1: decode 114.5–115.3 against
104.4–104.7 tok/s (**+10%**), from the fourth N=1 row of four further llama.cpp processes at
`-npl 3,1,3,1,3,1,3,1`; llama.cpp prefills 2K at 3,800–3,865 tok/s there and
the engine's N=1 prefill was not measured.

The 512–32K prefill rows ran a binary predating the per-sequence prefill fork
(an effect orders of magnitude inside the margins); the 65K row ran while
gates used a neighbouring card, so its margin is a floor; 128K ran
uncontended. Both decode rows are three same-hour alternating pairs (middle
pair reversed) on a quiet box, listed pair by pair.

### Capability

| | |
| --- | --- |
| Max context, one card | 131,072 positions, peak ~35.6 GiB of 47.27 |
| KV cache | binary16, 20 KiB/token over 10 attention layers |
| Recurrent state | fixed ~2 MiB per GDN layer per sequence, independent of depth |
| Parallel sequences | batched decode and flattened batch prefill at N=1–8 |
| Speculative decode | seven drafters (`ngram`, `ngram-simple`, `ngram-mod`, `ngram-map-k`, `ngram-map-k4v`, `draft-mtp`, `spec-dflash`), each bit-exact against plain decode; off by default. On `qwen35` `draft-mtp` is now a win at N=1 **and** N=3; it stays opt-in because on the shipped `UD-Q8_K_XL` file its extra layer and per-sequence draft cache do not fit beside three 128K-capable caches. See WHY. |

### K2-Horizon on one card

GPU 0, IFM's Q4_K_M and Q6_K files, engine at `90b2a35`, three alternating
process pairs per cell on an idle box, against
[MBZUAI-IFM/llama.cpp `42adf019`](https://github.com/MBZUAI-IFM/llama.cpp/tree/42adf019f76013dac873b5b43950d54d5ab27216)
(branch `model/K2Horizon`, sm_75) at its faster of `-ub 2048` and `-ub 4096`,
`-sm none -fa on -b 4096`, f16 KV. Synthetic token streams: timings, not
quality.

Prefill: N=1, cold cache; ± is the SD of three process means.

| quant | prompt tokens | engine tok/s | publisher tok/s | publisher ubatch | margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 512 | 2663.20 ± 11.47 | 1783.62 ± 10.36 | 2048 | **+49.3%** |
| Q4_K_M | 2,048 | 2953.03 ± 4.86 | 2565.55 ± 14.19 | 2048 | **+15.1%** |
| Q6_K | 512 | 2137.19 ± 20.70 | 1627.75 ± 5.53 | 2048 | **+31.3%** |
| Q6_K | 2,048 | 2439.53 ± 19.25 | 2405.35 ± 10.80 | 2048 | **+1.4%** |

Decode: greedy, 64 timed steps per process; the engine replays its CUDA
graph, the reference runs
[`tools/oracle/bench_decode.cpp`](../tools/oracle/bench_decode.cpp).
Throughput is aggregate across N.

| quant | starting context | N | engine tok/s | publisher tok/s | publisher ubatch | margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 512 | 1 | 85.8 | 76.9 | 4096 | **+11.6%** |
| Q4_K_M | 512 | 3 | 169.5 | 144.4 | 2048 | **+17.4%** |
| Q4_K_M | 2,048 | 1 | 81.9 | 73.4 | 2048 | **+11.7%** |
| Q4_K_M | 2,048 | 3 | 142.0 | 133.9 | 4096 | **+6.1%** |
| Q6_K | 512 | 1 | 72.0 | 65.2 | 2048 | **+10.4%** |
| Q6_K | 512 | 3 | 135.7 | 125.0 | 2048 | **+8.6%** |
| Q6_K | 2,048 | 1 | 69.1 | 62.7 | 2048 | **+10.2%** |
| Q6_K | 2,048 | 3 | 119.7 | 114.7 | 4096 | **+4.4%** |

Latency in ms; mean ranges span the process means, p95 ranges each process's
64 steps:

| quant | starting context | N | engine mean (range) | engine p95 range | publisher mean (range) | publisher p95 range |
| --- | ---: | ---: | --- | --- | --- | --- |
| Q4_K_M | 512 | 1 | 11.66 (11.62–11.68) | 11.65–12.06 | 13.01 (13.00–13.02) | 13.04–13.07 |
| Q4_K_M | 512 | 3 | 17.69 (17.69–17.70) | 18.07–18.11 | 20.77 (20.73–20.83) | 20.98–21.10 |
| Q4_K_M | 2,048 | 1 | 12.21 (12.18–12.23) | 12.23–12.48 | 13.63 (13.62–13.64) | 13.64–13.68 |
| Q4_K_M | 2,048 | 3 | 21.13 (21.09–21.19) | 21.59–21.62 | 22.40 (22.37–22.43) | 22.71–22.75 |
| Q6_K | 512 | 1 | 13.89 (13.87–13.92) | 13.90–13.97 | 15.35 (15.32–15.37) | 15.50–15.57 |
| Q6_K | 512 | 3 | 22.10 (22.06–22.13) | 22.43–22.56 | 23.99 (23.97–24.02) | 24.40–24.46 |
| Q6_K | 2,048 | 1 | 14.48 (14.45–14.50) | 14.49–14.54 | 15.96 (15.95–15.96) | 15.98–16.12 |
| Q6_K | 2,048 | 3 | 25.06 (25.02–25.08) | 25.33–25.48 | 26.16 (26.15–26.17) | 26.35–26.41 |

Q6_K prefill at 2,048 won its pairs by only +2.1%, +1.5% and +0.7%: parity to
keep. The engine uses sixteen-bit activation codes, the publisher `q8_1`.
N=3 decode peaks at **22.65 GiB** (Q4_K_M) and **31.46 GiB** (Q6_K) at 2K.
Both quants pass the publisher capture's gates at all 48 block boundaries and
final logits ([TESTING.md](TESTING.md#k2-projection-and-routing-gates)). Not
measured: HTTP time to first token, mixed contention, three-card serving,
deeper contexts.

## How these numbers are measured

- **Same card, same hour, alternating processes.** llama.cpp drifts about a
  point a day, cold-to-warm drift is ~1.3%, and cards differ by ~1.5% (GPU 2
  fast, GPU 1 the house standard).
- **At least three interleaved pairs; report the pairs, not the mean.** A
  change must win every pair. Arms of 208.7/206.3, 207.9/201.4 and
  207.3/205.3 average +1.79% but read about +1.1%: the 201.4 is a bad
  baseline reading.
- **A sweep only chooses where to put pairs.** One run per point resolves
  nothing below roughly 1.5%. An `ET = 4` win of +1.31% read
  +0.24 / −0.19 / −0.05% against a baseline built from the same commit.
- **Numbers need the whole box, not just the card.** Never bench two GPUs at
  once (~6% host contention). Inside a pairs window nothing else runs
  anywhere, correctness runs and builds included.
- **Arms of one process share the box's state, and differ by where their
  buffers lie.** Two sets of passes alike in everything are up to 0.3% apart
  at prefill and 0.5% at decode, the later of a round the slower. Under that,
  balance them: four sets in the order A, B, B, A, the round reversed each
  time, the middle two against the outer two (`LLMCUDA_BENCH_AB` in
  `bench_qwen4`), which leaves 0.2% a round, of either sign. An absolute rate
  still wants the box to itself.
- **A rate at a depth starts at that depth.** What a benchmark runs to warm up
  or to attribute a pass moves the sequence on, so it is taken back before
  anything is timed, as `bench_qwen4` does. Its figures here are from before it
  did, all but QUASAR Q4_K_M's rates: an A/B's decode ran its warm-up's steps
  past the depth named, and a run that attributed a pass had its first
  sequence, and no other, that pass's rows further. Both arms of a comparison
  did so alike.
- **Re-measure after a rebase.** A +1.1% branch landed on a `main` that had
  meanwhile gone −5.0%.
- **CUDA events, not `Instant`**, inside a pass.
- **Kernel-level first, then confirm in the model.** A narrow bench and a real
  step disagree about cache state (`ld.global.cs` in WHY NOT).
- **`ncu` does not work here** (`ERR_NVGPUCTRPERM`). Use `nsys`,
  `cuobjdump -sass`, roofline arithmetic from the GGUF tensor directory, and
  ablation.
- **A target directory a source tree.** Two checkouts built into one share the
  workspace's artifacts by time stamp: a build of one commit ran another's
  kernels, and read as 7–10% slower than itself. Look in the binary for a
  kernel only one of them has.
- **Rebuild through Cargo.** Running `target/release/<bin>` directly has twice
  benchmarked a stale binary.
- **Compare against llama.cpp's best settings, never its defaults:** `-ub 4096`
  for prefill at depth, `-fa 1` and backend sampling for decode. See
  "The baseline was llama.cpp's default, not its best" in WHY NOT.

## A second `qwen35moe` checkpoint

`ornith-ai/Ornith-1.5-35B-A3B`, a different finetune requantized to the
shipped mix ([MODEL.md](MODEL.md#serving-a-second-qwen35moe-checkpoint)),
shows the standing belongs to the engine, not one file. Same method as
Current standing.

| cell | Ornith | sd | llama.cpp | margin |
| :--- | ---: | ---: | ---: | ---: |
| prefill 512 | 3,322.8 | 0.00% | 2,910.3 | **+14.2%** |
| prefill 2K | 3,869.9 | 0.04% | 3,251.4 | **+19.0%** |
| prefill 8K | 3,563.2 | 0.17% | 3,180.0 | **+12.0%** |
| prefill 32K | 2,803.4 | 0.06% | 2,649.3 | **+5.8%** |
| prefill 65K | 2,218.4 | 0.11% | 2,152.3 | **+3.1%** |
| prefill 128K | 1,567.1 | 0.20% | 1,555.9 | **+0.7%** |
| decode 2K | 207.8 | 0.05% | 187.3 | **+10.9%** |
| decode 32K | 158.6 | 0.22% | 151.6 | **+4.6%** |

Every cell won all three pairs, including 128K prefill: 1,567.6 v 1,555.9,
1,570.0 v 1,555.8, 1,563.7 v 1,553.0. They were measured before the current Qwen3.6
decode re-measurement, so their decode margins are not comparable with it.
The 512 margin is quoted against llama.cpp's best of three (2,770.8–2,910.3,
`-c` ruled out); against its mean it reads +16.6%.

## Qwen3.8-27B (`qwen35`)

**Not comparable to the Qwen3.6 standing**: the dense model reads 15× the
feed-forward weight per token (17.11 B parameters against 1.13 B) and 3.2×
the KV. GPU 1, alternating processes, three interleaved reps, llama.cpp
same-hour; our spread is under 1.2% per cell. **Every cell is clear of
llama.cpp or level with it, on both files.**

| cell | file | llmcuda-rs agg | per slot | llama.cpp agg | per slot | margin |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| prefill 512, N=1 | UD-Q8_K_XL | 846.2 | 846.2 | 674.1 | 674.1 | **+25.5%** |
| prefill 512, N=1 | Q8_0 | 841.7 | 841.7 | 760.7 | 760.7 | **+10.6%** |
| prefill 512, N=3 | UD-Q8_K_XL | 889.9 | 296.6 | 749.7 | 249.9 | **+18.7%** |
| prefill 512, N=3 | Q8_0 | 892.4 | 297.5 | 851.5 | 283.8 | **+4.8%** |
| decode, N=1 | UD-Q8_K_XL | 18.11 | 18.11 | 18.12 | 18.12 | parity |
| decode, N=1 | Q8_0 | 19.37 | 19.37 | 19.34 | 19.34 | +0.2% |
| decode, N=3 | UD-Q8_K_XL | 47.82 | 15.94 | 43.58 | 14.53 | **+9.8%** |
| decode, N=3 | Q8_0 | 50.31 | 16.77 | 48.20 | 16.07 | **+4.4%** |
| decode, N=1, `draft-mtp` | Q8_0 | 35.1 | 35.1 | 19.40 | 19.40 | **+81%** |
| decode, N=3, `draft-mtp` | Q8_0 | 50.0 | 16.7 | 48.15 | 16.05 | **+3.8%** |

- `UD-Q8_K_XL` is the shipped Unsloth file (Q8_0, with bf16 `output.weight`
  and `attn_q`/`attn_k`/`attn_v`); `Q8_0` is Unsloth's plain Q8_0 (27.05
  GiB), whose logits have not been compared against llama.cpp's.
- llama.cpp's N=1 prefill on the shipped file spread 18.8%, so that row is
  three further alternating pairs; that re-run also turned N=1 decode's +1.1%
  into parity. Per slot is aggregate / N by construction.
- The `draft-mtp` rows are opt-in, not re-run with the rest, and not
  like-for-like: the engine drafts with the file's next-token-prediction head,
  which llama.cpp discards
  (`model has unused tensor blk.64.nextn.eh_proj.weight -- ignoring`).
- **Prefill wins** because dense prefill projections run on the fp16 tensor
  cores ("Arithmetic: on a dense projection, the fp16 tensor cores beat the
  integer ones" in WHY). llama.cpp's int8 `mmq` (Q8_0) and fp32 (bf16) paths
  make its two files differ by 13% at N=1; ours differ by 0.5%. bf16 still
  costs decode its bytes: 18.11 against 19.37 tok/s, 6.5%.
- **N=1 decode is parity to keep**: both engines are at the streaming wall.
  llama.cpp's best on this model is neither file (see quantization below);
  do not quote these rows against the MoE standing.

llama.cpp `abeada3` ran
`-b 2048 -ub 2048 -fa on -ctk f16 -ctv f16 -sm none -npp 512 -ntg 64` with
`-npl 1` or `-npl 3`; ours
is `bench_forward`'s 512-token column (`LLMCUDA_PREFILL_SEQUENCES=3` for N=3)
and `bench_decode_batch 512 64`. Peak VRAM 31.42 GiB of 47.27 at N=3 prefill
on the shipped file, 30.42 on Q8_0.

### `-ub` is not a knob on this workload

Three reps each, `-npl 1,3 -npp 512 -ntg 64`:

| llama.cpp config | PP N=1 | TG N=1 | PP N=3 | TG N=3 |
| :--- | ---: | ---: | ---: | ---: |
| default `-c`, `-ub 2048` | 693.1 | 18.05 | **744.7** | **43.98** |
| `-c 6144 -ub 2048` | 692.6 | 18.05 | 741.6 | 42.33 |
| `-c 6144 -ub 4096` | 692.0 | 18.05 | 742.9 | 43.89 |
| `-c 6144 -ub 512` | 692.2 | 18.03 | 674.3 | 42.65 |

At `-npp 512 -npl 3` the batch is 1536 rows, under the 2048 cap, so
`-ub 4096` has nothing to raise (at the default `-c` its 4.04 GiB compute
buffer does not fit). `-ub 512` loses 9% of N=3 prefill; decode
ignores `-ub`. So `-b 2048 -ub 2048` is llama.cpp's best here.

### Speculative decode: what the width band was hiding

`bench_worker_spec`, `all-Q8_0`, GPU 1, context 256, 512 tokens per sequence:

| drafter | N=1 tok/s | tokens/step | N=3 tok/s | tokens/step |
| :--- | ---: | ---: | ---: | ---: |
| none | 19.2 | 1.000 | 49.1 | 3.000 |
| `ngram` | 20.2 | 1.101 | 23.5 | 4.152 |
| `draft-mtp` | **35.1** | 2.860 | **50.0** | 9.350 |

**`draft-mtp` is +83% at N=1** (+21% for the same class of change on
`qwen35moe`): a dense verify step reads the same 27 GB for one token or nine.
`ngram` loses at N=3: its twelve-row verify pass has almost no acceptance.
N=3 won once both kernel families served the verify shape, a few rows
against a deep window:

- **FFN:** the GEMV now covers up to 16 rows instead of falling to
  `shared_expert_mma` above four: 1.374 -> 0.974 ms a layer at twelve rows,
  N=3 from 42.2 to 48.2.
- **Attention:** at twelve query rows the GQA-shared prefill kernel launches
  only `kv_heads` (two) blocks, 433 us a layer. Routing those rows through
  the flash-decode split took N=1 from 32.0 to 35.5 and N=3 from 48.2 to 50.5.

**Off by default for memory, not speed.** On the shipped `UD-Q8_K_XL` (2.25
GiB larger than `all-Q8_0`) the head's extra layer and per-sequence draft
cache make N=3 die in the Gated DeltaNet state allocation, with 34.99 GiB
free after the weights. Enabling it needs admission (AGENTS.md rule 4) to
count the drafter's reservation: scheduler work, not kernel work.

### A whittled MoE is the structural version of requantizing

`Qwen3.8-Whittle-MoE-27B-A17.8B` (community) swaps the dense MLP for 64
experts (16 active) plus a shared expert: ~17.8 B of 26.9 B parameters read
per token. llama.cpp, same card, three interleaved reps, Q8_0 except
Qwen3.6:

| model | GiB | PP N=1 | TG N=1 | PP N=3 | TG N=3 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B dense (`all-Q8_0`) | 27.05 | 792.3 | 19.25 | 851.9 | 48.37 |
| Qwen3.8-Whittle-MoE A17.8B | 26.71 | 665.5 | **25.73** | 889.5 | 51.51 |
| Qwen3.6-35B-A3B (Q6_K) | 30.36 | 2101.7 | **102.57** | 2912.1 | **194.19** |

Whittle buys **+33.7% decode at N=1** for −16% prefill (+6.5% at N=3) by
reading ~32% fewer bytes, at lower efficiency (72% of peak against 79%).
**Qwen3.6-35B-A3B is 4x Whittle and 5.3x the dense model on decode, and 3x on
prefill.**

This engine cannot load Whittle, though every kernel it needs exists:
`general.architecture = qwen35moe` maps to the hardcoded Qwen3.6-35B-A3B geometry, and the schema fails on about a
thousand shapes. **`general.architecture` names a family, not a model.**
Reading the geometry from metadata would be a design change.

### What the quantization is worth, and where the ceiling is

Decode reads the whole model per token: **27.93 GiB = 29.99 GB**, a
**22.4 tok/s ceiling** at 672 GB/s. llama.cpp's 18.11 is 542 GB/s (80.7% of
peak), our 17.2 is 516 GB/s (76.8%). Requantizing is the only large decode
lever (llama.cpp, three interleaved reps per file):

| file | GiB | PP N=1 | TG N=1 | PP N=3 | TG N=3 | achieved BW at N=1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-Q8_K_XL (shipped) | 29.30 | 689.7 | 18.11 | 746.2 | 44.09 | 542 GB/s |
| all-Q8_0 | 27.05 | 779.0 | 19.41 | 837.2 | 48.22 | 538 GB/s |
| Q6_K | 20.89 | 669.3 | 22.13 | 674.0 | 52.64 | 463 GB/s |
| Q4_K_M | 15.66 | 714.1 | **29.51** | 718.2 | **60.11** | 453 GB/s |

**+63% decode from Q4_K_M**, despite less efficient streaming (453 against
538 GB/s: k-quant unpacking is integer-pipe work). **We cannot load either
k-quant**: the dense FFN accepts Q6_K, but the embedding gather, the LM-head
GEMV (`HeadFormat` is Q8_0 or bf16) and the attention projections do not, and
the build refuses them by name. The fastest way to serve
Qwen3.8-27B on this card today is llama.cpp at Q4_K_M.

### Where the dense decode step goes, and what the card can actually stream

`bench_dense_ffn`'s calibration kernel, a coalesced `uint4` read of the
resident weights, streams **604.5 GB/s, 90.0% of the 672 GB/s pin rate**:
that is the ceiling. One `bench_decode` step, `all-Q8_0`, N=1, from
`nsys --cuda-graph-trace=node`, bytes from the tensor directory:

| stage | launches | ms | weight bytes | GB/s | of 604.5 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| dense FFN GEMVs | 192 | 31.70 | 18.18 GB | 573 | 95% |
| GDN projections | 144 | 11.07 | 5.85 GB | 528 | 87% |
| attention projections | 64 | 3.36 | 1.78 GB | 530 | 88% |
| LM head | 1 | 2.23 | 1.35 GB | 606 | **100%** |
| GDN alpha/beta gates | 48 | 1.02 | 0.03 GB | 25 | 4% |
| everything else | ~596 | 2.60 | — | — | — |
| **step** | ~1,045 | **51.98** | 27.19 GB | 523 | **87%** |

- **The LM head is at 100% of calibration**; the GEMV families are at 87–95%
  (97% weighted). The shortfall is the tail.
- **llama.cpp is at the same wall**: 19.40 tok/s is 528 GB/s, 87%. The 1.0%
  between us is 0.43 ms of launch tail, not bandwidth.
- **The tail** is 2.60 ms over ~596 launches (5.0%). The gates are 1.02 ms of
  it for 30 MB (48 warps on 72 SMs; attempts in WHY NOT). Tail fusions that
  worked were ~0.13 ms each.

Attention projections and the LM head share `LmHeadKernels::forward`; merged
they read 94%, and only a duration histogram separated them.

### What the FFN residency is worth

Both layouts are 271 MiB a layer; holding both did not fit
(`CUDA_ERROR_OUT_OF_MEMORY`), so the residency picks the kernel. All rows
predate removing the split layout's fp32 scales and are kept for their
ranking; the first two are single runs, the shipped row a three-pair figure.

| residency | prefill 512 | decode | note |
| :--- | ---: | ---: | :--- |
| Q8_0, fp32 `moe_shared_ffn` everywhere | 76.2 | 15.74 | 9.1× behind llama.cpp on prefill |
| split int8, `shared_expert_mma` everywhere | 321.3 | 9.17 | prefill 4.2×; decode −47% |
| split int8, GEMV at ≤ 16 tokens (**shipped**) | 317.5 | 17.26 | both |

`shared_expert_mma` stages a 64-token tile and discards 63/64 of it at one
token: 63.5 ms became 109.0. The shipped GEMV reuses `GdnBlock`'s
split-layout projection GEMV and is the accurate path (fp16 activations):
`max_abs` 4.18e-3, cosine 1.000000 against the CPU reference, versus 6.45e-2
and 0.999997 for the int8 GEMM, and 4.62e-3 for prefill's fp16 GEMM.

### Greedy agreement with llama.cpp

Greedy (`--temp 0 --top-k 1`) against `llama-completion`, same file, 160
tokens, no chat template. Prompts: "The capital of France is" (5 tokens);
"Explain how a B-tree stays balanced when keys are inserted and deleted, and
why databases use B-trees for indexes." (25); a 917-token operations log
ending in a request to summarize it (the only one wide enough for the fp16
GEMM).

| prompt | UD-Q8_K_XL | Q8_0 |
| :--- | :--- | :--- |
| capital, 5 tokens | identical, 690/690 chars | identical, 690/690 chars |
| B-tree, 25 tokens | diverges at char 190 of 711 | diverges at the first token |
| operations log, 917 tokens | identical, 690/690 chars | diverges at char 82 of 707 |

Every divergence is a near-tie in llama.cpp's own logits:

| divergence | llama.cpp's top two | gap | we chose |
| :--- | :--- | ---: | :--- |
| UD, B-tree, char 190 | " standard" 19.938, " backbone" 19.921 | 0.017 | " backbone" |
| Q8_0, B-tree, first token | "Here" 14.115, "\n\n" 13.728 | 0.387 | "\n\n" |
| Q8_0, operations log, char 82 | "," 23.6089, " and" 23.6085 | 0.0004 | "," |

The engines' last-token logits differ by 0.13–0.43 max-abs, so smaller gaps
flip on rounding; llama.cpp breaks the third tie both ways itself. Our int8
prefill path (`LLMCUDA_HALF_GEMM=0`) takes llama.cpp's token in all three,
the fp16 path in the third: agreement in rounding, not accuracy, since the
fp16 path's error against the CPU reference is 14× smaller (TESTING.md).

## Clef-Flash (`clef`)

A decision model: a 9.1B `qwen35` trunk plus a head that scores each
question's options, served on `/v1/systemone`. One prefill, no decode:
**nothing here is comparable to the tables above**. Against `llama-server`
build 12688 (`ae6a7ad2c`), GPU 0 of a one-card host, `Clef-Flash-Q8_0.gguf`,
same requests (`tools/serving/bench_systemone.py`), prompt tokens/s over a
set (median request latency at concurrency 1):

| set | conc. | llmcuda-rs | llama-server | margin |
| :--- | ---: | ---: | ---: | ---: |
| short, 16 × 830–1,190 tokens | 1 | **2,809–2,814** (349 ms) | 2,460–2,463 (402 ms) | **+14%** |
| short | 4 | **2,823–2,830** | 2,489–2,491 | **+13%** |
| long, 8 × 2,968–3,632 tokens | 1 | **3,082–3,088** (1,036 ms) | 2,430–2,432 (1,309 ms) | **+27%** |
| long | 4 | **3,096–3,100** | 2,448–2,454 | **+26%** |

Three alternating server pairs, each cell the range of their medians over
three timed rounds; every set runs once untimed first, so llama-server's
graph re-reservation for a new longest prompt is outside the figures.

- llama-server serializes decisions:
  `-ngl 99 -fa on -c 20480 -b 16384 -ub 4096 -np 1`. It takes a decision
  prompt as one ubatch and refuses one longer than `-ub`, so the long set
  stops under 4,096 tokens.
- The engine's default three slots serve concurrency 4; its throughput is
  flat in concurrency because a decision is one pass on one card either way.

Both servers pick the same option on all 192 labels of the two sets. Over
the 264 probabilities and scores they return, the engine is a median
**1.1e-3** and at most **1.7e-2** from llama-server on the short set, and
**1.5e-3** and **2.3e-2** on the long (the engine rounds to four decimals).
`confidence` is left out: llama-server rescales it against chance and the
engine reports the winning probability.

**Against the publisher's PyTorch model, not re-measured on this host.** The
last measurement predates the tensor-core attention this trunk now runs
(WHY, "prefill belongs on the tensor cores") and used other request sets:
there the engine was a median 4.6e-4 to 8.9e-4 and at most 1.6e-2 from
PyTorch fp16 and bf16, nearer than llama-server on every summary, and
PyTorch fp16 ran 1,638–1,809 prompt tokens/s. The attention change moved
the engine's own answers by at most 5e-4 on the sets above.

The trunk alone is 290 ms at 877 tokens and 1,016 ms at 3,350
(`bench_forward`); head, template, tokenization and HTTP are the rest of a
request. The prefill is the request (WHY: "A decision prompt is one pass, at
the width it is").

## Inkling 2 Mini (`inkling2_loop`)

A looped MoE: 24 layers of weights run as 48 layer applications, 128 experts
top-8 with NVFP4 expert weights, attention with a relative-position bias and
a zero-logit sink. **Nothing here is comparable to the standing table** —
another model, on GPU 0 of a one-card host, through the engine's forward
alone (`bench_inkling`), not the server, against llama.cpp build 12688
(`ae6a7ad2c`):

```sh
llama-batched-bench -m <file> -ngl 99 -sm none -fa on -b <ub> -ub <ub> \
  -ctk f16 -ctv f16 -c <3 x (ctx + 64) + 256> -npp <ctx> -ntg 64 -npl 3,1,3,1,3
LLMCUDA_BENCH_CHUNK=2048 bench_inkling <ctx> 64 1,3
```

**`<ub>` is llama.cpp's best for the depth, and for this model that is
small.** Swept on `UD-Q4_K_XL` at 128 to 4,096: at 512 tokens the whole
prompt in one batch is its fastest (942 tok/s at N=3 against 835 at
`-ub 512`); at 2K and 8K `-ub 512` is (677 and 557 tok/s, against 598 and 355
at `-ub 4096`, and 615 and 518 at `-ub 256`). The rows below use those:
one batch at 512, `-ub 512` deeper. Its first row of each process is a cold
start and is dropped. The engine prefills in passes of 2,048 rows a
sequence, the widest a server builds.

Three interleaved pairs, tok/s as the range over them (decode is the
aggregate over the N sequences). `Inkling-2-Mini-UD-Q4_K_XL.gguf` (16.7 GiB
resident):

| cell | llmcuda-rs | llama.cpp | margin |
| :--- | ---: | ---: | ---: |
| prefill 512, N=1 | 1,305–1,349 | 819–828 | **+58% to +65%** |
| prefill 512, N=3 | 1,789–1,828 | 942–950 | **+88% to +94%** |
| prefill 2K, N=1 | 1,762–1,777 | 674–675 | **+161% to +164%** |
| prefill 2K, N=3 | 1,910–1,915 | 677–679 | **+181% to +183%** |
| prefill 8K, N=1 | 1,673–1,677 | 555–556 | **+201% to +202%** |
| prefill 8K, N=3 | 1,798–1,804 | 556–557 | **+223% to +224%** |
| decode after 512, N=1 | 71.8–72.1 | 40.3–41.0 | **+75% to +79%** |
| decode after 512, N=3 | 139.3–139.9 | 88.5–89.5 | **+56% to +58%** |
| decode after 2K, N=1 | 70.6–70.7 | 39.1–39.2 | **+80% to +81%** |
| decode after 2K, N=3 | 134.9–135.4 | 83.8–84.1 | **+60% to +62%** |
| decode after 8K, N=1 | 68.5–68.7 | 38.0–38.6 | **+77% to +81%** |
| decode after 8K, N=3 | 128.4–128.7 | 79.6–80.2 | **+60% to +62%** |

`Inkling-2-Mini-UD-Q8_K_XL.gguf` (bf16 dense matrices, bf16 experts in the
last four layers; 22.3 GiB resident):

| cell | llmcuda-rs | llama.cpp | margin |
| :--- | ---: | ---: | ---: |
| prefill 512, N=1 | 1,310–1,336 | 629–642 | **+104% to +112%** |
| prefill 512, N=3 | 1,796–1,834 | 772–780 | **+130% to +138%** |
| prefill 2K, N=1 | 1,768–1,774 | 536–541 | **+227% to +231%** |
| prefill 2K, N=3 | 1,904–1,911 | 538–542 | **+251% to +255%** |
| prefill 8K, N=1 | 1,671–1,679 | 457–459 | **+264% to +267%** |
| prefill 8K, N=3 | 1,787–1,794 | 457–458 | **+290% to +292%** |
| decode after 512, N=1 | 60.5–60.7 | 21.8–27.2 | **+122% to +178%** |
| decode after 512, N=3 | 121.1–122.0 | 53.1–62.5 | **+94% to +130%** |
| decode after 2K, N=1 | 59.7–59.8 | 26.4–33.0 | **+81% to +127%** |
| decode after 2K, N=3 | 118.0–118.3 | 59.8–61.3 | **+92% to +98%** |
| decode after 8K, N=1 | 58.3–58.5 | 26.5–32.7 | **+78% to +121%** |
| decode after 8K, N=3 | 112.5–112.8 | 57.9–58.2 | **+93% to +95%** |

Deeper, the engine alone on `UD-Q4_K_XL` (three runs; prefill is the rate
over the whole prompt in passes of 2,048 rows, decode 64 steps after it,
4.6 GiB of cache a sequence at 127K):

| depth | prefill N=1 | prefill N=3 | decode N=1 | decode N=3 |
| :--- | ---: | ---: | ---: | ---: |
| 32,768 | 1,507–1,511 | 1,615–1,617 | 61.6–61.8 | 108.8–109.0 |
| 126,976 | 1,084–1,085 | 1,146–1,147 | 46.0–46.1 | 69.7–69.7 |

At 127K a decode step is 43.0 ms at N=3 and 21.7 at N=1, against 22.2 and
14.1 after 2K: the difference is the eight full-attention applications
reading 4.2 GB of keys and values a sequence, at about 550–600 GB/s (by
subtraction) where a bare coalesced read of the same caches streams 606
(WHY: "`inkling2_loop`: at depth, decode attention is the bus").

What the tables do not say:

- **Decode is not like for like at the edges.** The engine's step ends at the
  soft-capped logits; `llama-batched-bench` also samples. llama.cpp does not
  take its flash-attention path for this model (the bias goes in through the
  mask), so `-fa on` is inert here.
- **The decode columns were not measured side by side.** The engine's is
  three runs alone; llama.cpp's stands from the interleaved pairs the
  prefill rows still come from.
- **Nothing deeper than 8K has been measured against llama.cpp**, and
  llama.cpp's `-ub` was swept on `UD-Q4_K_XL` only: on `UD-Q8_K_XL` one
  run each put `-ub 512` ahead at 8K (459 against 322 at `-ub 4096`), and
  at 2K one `-ub 2048` run read 520 where the `-ub 512` pairs read 537–541.
- **llama.cpp's decode on `UD-Q8_K_XL` is unsteady** (21.8 to 27.2 tok/s
  across pairs at N=1 after 512, 26.4 to 33.0 after 2K); the margin there
  is a range, not a number.
- **Forward only.** The model is served, but nothing here went through the
  server: no scheduler, sampling or HTTP in either column.

Agreement with llama.cpp on a 12-token capture (`inkling_forward`; Q8_K_XL
reads 0.99918 and 0.85, where llama.cpp itself sits further from exact
arithmetic): logits cosine 0.99994, max-abs 0.20, same argmax; the 48 layer outputs between
0.99883 and 0.99998. The residue is routing, not arithmetic: the sigmoid top-8
router has near-ties, and any change of summation order sends one to four of
a position's 48 applications to a different eighth expert on two to five of
the twelve positions. llama.cpp against the CPU reference does the same.
Until the first such flip the engine's decode and prefill paths agree to
1e-7 in cosine.

Where a decode step goes at N=3 after 2K tokens on `UD-Q4_K_XL` (22.2 ms
unprofiled; CUDA events with a sync at every stage, ms): expert gate/up
6.5, expert down 3.3, attention projections 2.6, attention 2.3, loop
controllers 2.1, feed-forward input 1.25, routing 1.0, attention inputs
1.0, output projection 0.9, head 0.9, loop messages 0.8. At N=1 everything
but the experts is nearly the same and the experts are a third: they are
what a second and third sequence cost. The expert contractions run at
477–533 GB/s of stored weights against the card's 672, the Q8_0
projection pack at 485.

### One sequence of 262,144 positions in 16 GiB

A different measurement from the tables above: the **server**, one slot,
streamed `/v1/completions`, greedy, on the requantized two-bit file with a
q8_0 cache, passes of 256 rows, the embedding table on the host and the
DSpark drafter ([MODEL.md](MODEL.md#fitting-256k-positions-in-16-gib) has
the command, the recipe and what the file costs in output). Memory is the
server process's own, from the driver.

| | plain | with DSpark |
| :--- | ---: | ---: |
| device memory, 254,087-token prompt + 256 generated | 14,822 MiB | 15,624 MiB |
| prefill, 254,087 tokens (time to first token) | 580.3 s, 438 tok/s | 582.0 s |
| decode after 254,087 | 39.2 tok/s | 38.4 tok/s |

One run each at depth; a run is ten minutes. Preflight's budget for the
drafter configuration at a full 262,144 is 15.41 GiB.

Decode after short prompts, 400 tokens, tok/s after the first token as the
range over three interleaved server pairs, and what the drafter had kept:

| prompt | plain | with DSpark | kept / drafted |
| :--- | ---: | ---: | ---: |
| a history-book opening, 30 tokens | 70.5–71.6 | 65.8–68.1 | 86 / 211 |
| a `quicksort` signature, 19 tokens | 69.3–71.5 | 105.5–114.8 | 321 / 429 |
| wikitext, 2,015 tokens | 67.4–70.0 | 67.7–71.0 | 154 / 328 |
| Rust source, 1,298 tokens | 67.2–69.7 | 103.2–103.3 | 309 / 431 |

Pair by pair the drafter is **5% to 7% slower than plain on that prose
prompt**, level on wikitext (within 2.5% either way), and 48% to 65%
faster on code. The drafter's own time is a sequence's whole drafting divided by its
steps: 1.6–1.7 ms on the history prompt, where it mostly stands down, to
7.9–8.1 on the `quicksort` one. Why the block length follows the sequence is in
WHY ("`inkling2_loop` DSpark: a block is paid for whether or not it is
kept").

What this does not say:

- **Nothing here is against llama.cpp.** Its PR build serves the same two
  files, but its CUDA backend has no fast path for IQ2_S and Q2_0 experts
  (6.8 and 22.7 tok/s on the first two prompts, beside other work on the
  card), so a ratio would measure that. Only its acceptance counts were
  compared ([TESTING.md](TESTING.md#the-looped-architecture-inkling2_loop)).
- **Four prompts and one long text.** Acceptance is a property of the
  text; these bracket it, they do not average it.
- **The drafter's full-attention layer was bounded to 32,768 positions** at
  depth (`--ctx-size-draft`), which is what fits. What keeping all 254K
  would have accepted was not measured.
- **Greedy only.** A sampled request keeps a draft only where the model's
  own draw equals it; how often that is was not measured.

## Qwen4-35B-A3B (`qwen4exp`)

**Ahead of llama.cpp in every cell: prefill, shallow and deep, and decode,
one sequence and three together, shallow and at depth.** Nothing
here is comparable to the standing table: another model, one card of a
one-card host, through each engine's HTTP server, timed by wall clock from
the client.

`UD-Q4_K_M`, one Quadro RTX 8000, three slots of 32,768, llama.cpp
`59b716523`. Three sessions of each engine, alternating; a session is a
fresh load. The range is over sessions.

```sh
llama-server -m <file> -ngl 99 -sm none -fa on -b 4096 -ub 4096 -ctk f16 -ctv f16 \
  -np 3 -c 98304 -bs --no-cache-prompt --load-mode none --lazy-mode off
llmcuda -m <file> -c 98304 -s 3 --engram host
python3 tools/serving/qwen4_head_to_head.py
```

| Cell | Tokens | llama.cpp | llmcuda | llmcuda / llama.cpp |
| --- | --- | --- | --- | --- |
| Prefill, tok/s | 1,855 | 2,702–2,722 | 3,121–3,124 | 1.15–1.16 |
| Prefill at depth, tok/s | 28,533 | 2,418–2,431 | 2,909–2,913 | 1.20 |
| Decode N=1, tok/s | 256 | 85.6–86.3 | 96.6–97.5 | 1.12–1.14 |
| Decode N=3, aggregate tok/s | 768 | 182.5–190.3 | 197.7–200.1 | 1.05–1.10 |
| Decode N=1 after 28,533, tok/s | 128 | 73.9–75.1 | 83.4–86.7 | 1.11–1.16 |
| Decode N=3 after 28,533 each, aggregate tok/s | 1,152 | 162.1–163.9 | 180.2–180.3 | 1.10–1.11 |
| VRAM in use after the last cell, GiB | | 25.7 | 26.6 | |

A prefill cell is the faster of two identical requests asking for one token.
A decode cell is the difference of two requests with one prompt, one asking
for 1 token and one for 1 + N, so the prefill cancels; neither server reuses
a prefix between them. The last decode cell is three streamed requests,
each the deep prompt behind a first line of its own: tokens a second from
the last sequence's first token to the first sequence's last. VRAM is
`nvidia-smi`'s figure for the card with the one server on it; llama.cpp
takes its caches at load, the engine as its sequences fill them (24.2 GiB
loaded).

**What depth costs is the streamed figure, not the difference.** At depth a
difference is 1.5 s of decoding between two requests of 10 s, and it reads
low for both engines. Every decode shape as a stream, the same sessions
(shallow, where both methods hold, a stream is within 4% of the difference
for either engine):

| Streamed decode, tok/s | llama.cpp | llmcuda |
| --- | --- | --- |
| N=1 | 82.8–83.3 | 95.8–96.1 |
| N=1 after 28,533 | 77.9–78.1 | 88.6–89.0 |
| N=3 | 183.8–184.8 | 191.4 |
| N=3 after 28,533 each | 162.1–163.9 | 180.2–180.3 |

Where the rest of it goes is in
[WHY](#qwen4exp-the-indexer-was-a-different-bound-in-every-kernel).

Both engines keep the n-gram table in host memory here: it is where
llama.cpp keeps it, and `--engram host` is the engine's default.
With the table on the device (`--engram device`), three sessions of an
earlier build against three of the same build with it in host memory: the
1,855-token prefill 3,119–3,145 tok/s against 3,048–3,050, three sequences
decoding 193.1–195.6 against 196.4–201.3, the other cells overlapping, for
10.7 GiB of the card. Not retaken on this build.

Three things about the method:

- **`--lazy-mode off` is llama.cpp's best setting on this host, not a
  handicap removed.** llama.cpp keeps the n-gram table on the CPU and by
  default reads the rows of a tensor over 4 GiB from the mapped file as
  they are asked for, whatever `--load-mode` says. From a disk that reads
  60 MB/s those are page faults, and its decode was whatever the page
  cache held: 84, 67 and 62 tok/s at N=1 over three sessions alternating
  with an engine that left the cache alone, 28–36 alternating with one
  that had just filled host memory with its own copy of the table, and a
  first 1,855-token prefill of 15–27 s against 0.7–1.0 s repeated. With
  the table resident it is the column above, the same to 1% session after
  session. A ratio against the lazy read is a measurement of the disk.
- `-ub 4096` was not swept for this model; llama.cpp's best may be elsewhere.
- A prefill cell is each engine's better of two; llama.cpp's first request
  of a session was the slower by up to a factor of two (1.57 s against
  0.77), the engine's by none.

What the thinnest cell is made of:

- **A step of three reads three times the experts**, and they are the
  largest part of what a batched step adds: 3.7 ms of a 16 ms step, at
  about three quarters of the card's streaming rate where llama.cpp's
  int8 kernels are near all of it. The cells and that share are of the
  kernels as they were before they took IQ4_XS's sixteen weights a thread
  ([WHY](#qwen4exp-a-narrow-passs-experts-are-bound-by-instructions-so-count-in-integers))
  and have not been retaken.
- **Decode is greedy here.** Both servers choose the token on the device.
  A sampled or grammar-constrained request copies its logits to the host
  in this engine, which adds a tenth to a sixth to a step of three
  ([WHY](#sampling-select-on-the-way-past-and-land-the-row-in-pinned-memory)).

### The QUASAR quants

`Swift-Qwen4-35B-A3B-QUASAR-Q4_K_M` and `-Q4_K_XL` choose a format a
tensor: Q6_K for the head, `token_embd`, ten layers' `attn_q` and the
Gated DeltaNet's `attn_qkv_gate` on 22 layers of Q4_K_M and 11 of
Q4_K_XL; bf16 for `ssm_beta_alpha`, `attn_k` and `attn_v`, and for both
stream mixers of 40 of Q4_K_XL's 41 layers; and on a few layers an
expert's gate and up in two formats. Every one of them has a kernel that names it
([WHY](#qwen4exp-a-quasar-quant-chooses-a-format-a-tensor-so-every-reader-names-it)).
Not compared with llama.cpp, nor with `UD-Q4_K_M` in the same session:
the engine's own figures, `bench_qwen4` on one card, `--engram host`,
2,048-row passes over `docs/*.md` through the file's vocabulary, 64 steps of
decode from the depth named: the range over eight processes at one sequence,
with its median where a run or more fell well short, and over three at three.
Q4_K_XL's are an earlier build's, three processes each, by a `bench_qwen4`
that timed decode past the depth named: the first sequence some 2,100
positions past it, by the pass it attributed and the decode's warm-up, and the
other two of three by the warm-up's 64 alone. Each began the next stretch of
prefill where its steps had left it. The two columns are not each other's
comparison. A `bench_qwen4` rate has no server around it, so read it apart
from the head-to-head above.

| Cell | Q4_K_M | Q4_K_XL |
| --- | --- | --- |
| Prefill to 2,048, tok/s | 4,004–4,151, median 4,143 | 3,526–3,642 |
| Prefill 2,048 → 32,768, tok/s | 3,743–3,766 | 3,405–3,410 |
| Prefill to 2,048, three sequences, tok/s | 4,049–4,059 | 3,716–3,762 |
| Prefill 2,048 → 32,768, three sequences, tok/s | 3,706–3,721 | 3,327–3,334 |
| Decode N=1 at 2,048, tok/s | 94.5–100.2, median 99.9 | 93.5–93.8 |
| Decode N=1 at 32,768, tok/s | 97.4–98.4 | 91.3–91.7 |
| Decode N=3 at 2,048, aggregate tok/s | 204.2–205.1 | 194.5–194.7 |
| Decode N=3 at 32,768, aggregate tok/s | 197.3–197.8 | 182.3–182.5 |

### Three slots of 262,144 on the card

**Three sequences of 262,144 positions each fit one Quadro RTX 8000, and a
step of three at 259,000 positions decodes at nine tenths of what it does at
32,768.** Not compared with llama.cpp at this depth: these are the engine's
own figures. The checkpoint is `Swift-Qwen4-35B-A3B` `Q4_K_M`, a fine-tune
with `UD-Q4_K_M`'s tensor formats, which the engine loads unchanged and
serves at the table's rates (one session of the head-to-head above:
3,104 and 2,899 tok/s prefill, 97.0 and 196.6 decode).

```sh
llmcuda -m <file> -c 786432 -s 3 --engram host
```

The plan is 40.30 GiB of the 47.27 the card has free, 6.96 to spare; the
card holds 30.1 GiB loaded and **41.3 GiB** with three sequences of 250,000
positions on it. One session through the server, greedy:

| Cell | |
| --- | --- |
| Three prompts of about 250,000 tokens together, to the last one's first token | 297.7 s |
| Decode N=3 after them, streamed, aggregate tok/s | 160.2 |
| A turn appended to a conversation of 250,377 tokens, to its reply's end | 0.83 s |
| One prompt of 238,687 tokens alone, tok/s | 2,599 |
| Decode N=1 after it, streamed, tok/s | 83.2 |

By depth, `bench_qwen4` with three sequences in 2,048-row passes over text
that does not repeat, two runs of one process:

| Positions | Prefill to there, tok/s | Decode N=3 there, aggregate tok/s |
| --- | --- | --- |
| 32,768 | 2,825–2,912 | 179.6–182.4 |
| 131,072 | 2,669–2,681 | 171.0–171.2 |
| 200,000 | 2,575–2,576 | 165.8–166.0 |
| 259,000 | 2,504–2,505 | 161.5–161.7 |

A prefill figure is the stretch from the row above. What a row loses to
its depth is, largest first, the masked read's staging, the scoring of
every block key and what is left of the selection, which was most of it
([WHY](#qwen4exp-the-indexer-was-a-different-bound-in-every-kernel)).
Past 262,144 positions a sequence the read and the selection fall back to
kernels that were not measured there.

### Images

Swift-Qwen4 QUASAR Q4_K_M with its Q8_0 projector, served on one card with
three slots of 65,536 and passes of 4,096, screenshots of 1920×1080 as PNG
(some 1,010 tokens each), one run each. An encode is 93 ms (`bench_vision`; 52
of 1000×600, 8 of 333×207):

| | First token |
| --- | ---: |
| 4 pictures | 1.7 s |
| 4 new ones in a conversation with 20 | 2.4 s |
| the next turn, none new, 24 in all | 0.75 s |
| 10 pictures | 4.1 s |
| the same 10 again after four other chats | 0.67 s |
| 10 pictures beside a chat that writes, whose longest pause was 270 ms | 11.6 s |

A turn reads up to 2,048 tokens again before what is new, which is where a kept
sequence can be resumed. One run of four with an earlier build had that chat wait
1,687 ms, while another model was loading from the disk; why was not found out.

### On HIP: one Radeon RX 9070, `UD-IQ2_S`

No ratio: llama.cpp has not been run on this card with this file. Device
figures from `bench_qwen4` (the HIP forward, `--engram mapped`, one
sequence), RX 9070 driving the desktop as well:

| Cell | |
| --- | --- |
| Prefill, 4,096 positions in passes of 512 | 1,853–1,871 positions/s, device time, two runs; the first of the session 1,529 |
| Decode a step after 512 | 8.2–8.3 ms by the host clock, unprofiled (121–123 tok/s), three runs |
| Decode a step after 4,096 | 8.6–8.7 ms by the host clock, unprofiled (115–117 tok/s), three runs |
| Prefill, 200,704 positions in passes of 512 run four at a time (`--group 4`), the 200K configuration | 1,687 positions/s by the wall clock, 119.0 s, two runs; 25 s of it attention, 18 routed experts, 17 the mixers, 16 the indexer |
| Decode a step after 200,704, the 200K configuration | 12.5–12.8 ms by the host clock, unprofiled (78–80 tok/s), two runs; about 5 ms of it routed experts, 1.9 the mixers, 1.1 the indexer |
| Prefill, 129,024 positions, `--group 4`, the 131K configuration | 1,769–1,770 positions/s by the wall clock, 72.9–73.0 s, two runs |
| Decode a step after 129,024, the 131K configuration | 11.6–11.8 ms by the host clock, unprofiled (85–86 tok/s), two runs |
| The server in the 131K configuration (`-c 131072 -s 1 --prefill-chunk 2048 --cache-ram 8GiB`), a 118,743-token prompt streamed | first token 79.3–79.5 s (1,494–1,498 tokens/s), then 90.1–90.6 tokens/s, three runs; the same prompt with another ending resumed at 116,736, first token 2.1 s |
| The server at 200K (`-c 200704 -s 1 --cache-type-k q8_0 --cache-type-v q8_0 --engram mmap --host-expert-layers 10`), a 199,847-token prompt streamed three times | without `--host-expert-cache` 81–84 tokens/s after a first token at 146 s; 32 experts a layer cached 92–96; 64 cached 97–102; all 40 layers in host memory with 64 cached 86–90, 9.37 GiB planned against 14.81 |

The 200K configuration is what fits beside the desktop: q8_0 attention
caches, `--engram host`, and the first 11 layers' routed experts in host
memory (`--host-expert-layers 11`) — 12.56 GiB on the card, a sequence of
200,768 positions 2.36 GiB of it. The 131K configuration is the same with
eight layers in host memory and a sequence of 131,072: 12.53 GiB on the
card, 16.5 GiB of host memory resident in the server. The 4,096-position
cells have every expert on the card and binary16 caches. The bench's
200K cells are without `--host-expert-cache`, which it leaves off unless
asked; the server's row is with and without. The server's two rows are older
than the bench's: they were not measured again after a prompt's pieces
stopped at the last layer's caches
([WHY](#qwen4exp-and-muse-glimmer-a-piece-nobody-samples-from-stops-at-the-last-layers-caches)).

Prefill at 4,096 is 32% routed experts on the wave-matrix product; at
depth attention's share passes it (22% at 129,024 against 16%). A decode step is
spread thin: costs measured by repeating one product ten extra times a step
after 512 positions, the largest the GDN input projection (Q4_K, 0.43 GB a
step: 1.0 ms against 0.7 at the card's 640 GB/s) and the LM head (Q5_K,
0.35 GB: 0.85 ms against 0.55); the routed experts are about 2 ms of
device time a step for about 0.35 GB of weights. Enqueuing a step costs the host
about 1.9 ms of the 9–10, so the step is the device's.

## Muse Glimmer 1.5 30B (`muse-glimmer`)

**Ahead of llama.cpp in every cell measured: prefill 1.5–1.8×, decode
1.03–1.12×.** The decode margins at one sequence are thin: parity to keep,
not headroom. With its DFlash2 drafter one sequence decodes 1.29–1.78× as
fast, the same tokens to the bit, ahead of llama.cpp's own DFlash2
([below](#dflash2-at-one-sequence)); three decode at 0.96–0.99 of plain
decoding's aggregate, the same tokens, or with `--spec-draft-batched` at
1.24–1.55× it, in tokens that are not guaranteed to be plain decoding's
([below](#dflash2-at-three-sequences)). Another model, so nothing here is
comparable to the standing table.

`UD-Q4_K_XL`, GPU 0 of the three (GPUs 1 and 2 held an idle server),
llama.cpp `79513e8` built for sm_75, all in one hour but the engine's side
of the prefill at 131,072, which is `10134d1`'s, measured later. The
engine is `bench_muse` at `9938230`; llama.cpp is `llama-bench` and `llama-batched-bench` at
`-fa 1 -ub 2048 -b 2048`, its best here (a 2,048-token prompt is one
ubatch at any larger `-ub`). Three rounds alternating, the range over
rounds; a cell marked *once* ran once, for its cost.

```sh
bench_muse 2048 64 1,3 [depth]          # LLMCUDA_BENCH_FAKE_DEPTH=1 claims the depth
bench_muse 32768 64 3                   # three prompts prefilled for real
llama-bench -m <file> -ngl 99 -fa 1 -ub 2048 -b 2048 -p 2048 -n 64 [-d depth]
llama-batched-bench -m <file> -ngl 99 -fa on -ub 2048 -b 2048 -npp 2048 -ntg 64 -npl 1,3
llama-batched-bench -m <file> -ngl 99 -fa on -ub 2048 -b 2048 -c 98688 -npp 32768 -ntg 64 -npl 3
```

| Cell | llmcuda | llama.cpp | ratio |
| --- | ---: | ---: | ---: |
| Prefill 2,048, N=1, tok/s | 1,363–1,417 | 882–891 | 1.53–1.61 |
| Prefill 2,048 each, N=3, aggregate | 1,303–1,362 | 839–863 | 1.51–1.62 |
| Decode N=1 after 2,048 | 34.78–35.03 | 33.70–33.73 | 1.03–1.04 |
| Decode N=3 after 2,048 each, aggregate | 77.9–80.6 | 72.1–72.4 | 1.08–1.12 |
| Prefill 2,048 at 32,768 | 1,122–1,123 | 675–680 | 1.65–1.66 |
| Decode N=1 at 32,768 | 33.63–33.65 | 32.29–32.38 | 1.04 |
| Prefill 3 × 32,768 from empty, aggregate | 1,166–1,167 | 726–733 | 1.59–1.61 |
| Decode N=3 after 32,768 each, aggregate | 73.75–73.78 | 66.81–66.95 | 1.10 |
| Prefill 2,048 at 131,072 | 873–876 | 482 *once* | 1.81–1.82 |
| Decode N=1 at 131,072 | 31.24–31.31 | 29.60 *once* | 1.06 |
| Decode N=3 at 131,072 each, aggregate | 64.85–64.98 | not measured | |

- Of llama.cpp's two tools, the better is quoted: `llama-batched-bench`'s
  prefill (882–891 against `llama-bench`'s 861–867) and `llama-bench`'s
  decode (33.70–33.73 against 33.51–33.59).
- At 32,768 and 131,072 the engine claims the depth
  (`LLMCUDA_BENCH_FAKE_DEPTH`) rather than prefilling it: what a step costs
  does not depend on what the cached keys hold. `llama-bench` prefills its
  depth. The engine's decode follows its 2,048-token prefill, so it runs
  2,048 positions deeper than `llama-bench`'s.
- The 3 × 32,768 rows prefill for real on both sides, from empty, in
  pieces (engine) and ubatches (llama.cpp) of 2,048.

The prefill margin is the library GEMM's (WHY, "a wide prefill is the
library's") and, at depth, the attention's: what 131,072 positions add
to a 2,048-token pass (13 full layers, 5.8e13 floating-point
operations) takes 0.87 s here and 1.89 in llama.cpp (`llama-bench`'s two
depths), about 67 TFLOP/s against 30 (WHY, "at depth a prefill pass is
its full layers' attention"). A decode step at one sequence reads
its 14.9 GB of weights in 28.6 ms, 521 GB/s, 86% of the card's measured
604.5; what is left of that margin is small (WHY, "a decode step is one
row of a dense model").

### DFlash2 at one sequence

**With its DFlash2 drafter, one sequence decodes 1.29–1.78× as fast as
without it, the same tokens to the bit, and 1.05–1.27× as fast as
llama.cpp's own DFlash2 at that one's best draft count**, whose tokens are
not its plain decoding's. `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, the
engine at two drafts a step (WHY, "a drafted step is verified in the
decode step's own arithmetic"), servers on GPU 0 side by side and taken in
turn, the engine at the tip of this change. `tools/serving/spec_decode.py`:
five chat prompts, one at a time, 256 tokens each, greedy, reasoning
effort low; the rate is tokens after the first over the time from the
first streamed to the last. Three rounds alternating, the range over
rounds.

```sh
llmcuda -m <file> -c 32768 -s 1 [--spec-type spec-dflash --spec-draft-model <drafter> --spec-draft-n-max 2]
llama-server -m <file> -ngl 99 -fa on -c 32768 -np 1 --jinja -md <drafter> -ngld 99 \
  --spec-type draft-dflash2 --spec-draft-n-max 3
python3 tools/serving/spec_decode.py --port <port> --max-tokens 256 [--context docs/BENCHMARKS.md]
```

| Prompt | plain, tok/s | drafted | ratio | drafts kept | llama.cpp drafted | drafted / llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 34.93–34.97 | 50.39–51.55 | 1.44–1.48 | 143 of 222 | 46.51–48.06 | 1.08–1.12 |
| arithmetic | 34.91–34.99 | 55.97–56.00 | 1.60 | 151 of 205 | 52.52–53.28 | 1.05–1.07 |
| summary | 34.91–34.93 | 61.99–62.06 | 1.77–1.78 | 162 of 185 | 56.07–56.93 | 1.09–1.11 |
| list | 34.92–34.96 | 55.55–55.75 | 1.59–1.60 | 151 of 207 | 46.05–49.35 | 1.13–1.21 |
| prose | 34.87–34.97 | 45.09–45.36 | 1.29–1.30 | 127 of 254 | 35.98–36.90 | 1.24–1.27 |
| code, 39,936 deep | 27.56–33.48 | 47.07–48.83 | 1.46–1.71 | 142–144 of 222–224 | | |
| arithmetic, 39,918 deep | 33.39–33.45 | 56.17–56.72 | 1.68–1.70 | 159 of 192 | | |
| summary, 40,020 deep | 33.30–33.44 | 59.51–59.55 | 1.78–1.79 | 164 of 180 | | |
| list, 39,910 deep | 33.38–33.41 | 53.23–53.30 | 1.59–1.60 | 153 of 203 | | |
| prose, 39,906 deep | 33.37–33.40 | 55.09–55.12 | 1.65 | 157 of 196 | | |

- Plain against drafted and drafted against llama.cpp are two sessions of
  three pairs; the engine's drafted rates in the second were 51.76–52.01,
  55.88–56.20, 62.27–62.33, 55.88–55.95 and 45.29–45.58, and each ratio is
  taken within its pair. The deep rows are two pairs, the prompts after
  the first 120,000 characters of this file; the first pair's plain code
  run, 27.56, was not seen again (33.48 in the second).
- Every drafted text is the plain one, byte for byte, at both depths.
  llama.cpp's drafted text differs from its own plain text on four of the
  five prompts at every draft count tried.
- llama.cpp's best: its five rates summed are highest at three drafts
  (2, 3, 4 and 7 tried once each). Each prompt's own best of the four is
  49.99 (code, 3), 54.91 (arithmetic, 3), 59.92 (summary, 4), 50.65
  (list, 2) and 39.79 (prose, 2); against those single runs the engine's
  drafted rates are 1.01–1.15×. Its plain decoding ran 33.44–33.83 in that
  hour, the engine's 34.87–34.99, as the standing table has it.
- Each verify row reads its own position's cache, so at 40,000 positions
  a two-draft step reads the full layers' caches three times, 1.6 GB
  against a plain step's 0.53; the drafter's cost does not grow, its
  windows sliding over 2,048 positions. The deep prompts are other
  prompts — a document before each — and their answers other text, so a
  deep ratio is not the shallow one's to compare.
- With `--spec-draft-batched --spec-draft-n-max 3` a sequence's drafts
  are verified on the integer tensor cores (WHY), which take a third draft
  that the GEMV cannot afford: 59.36–59.69, 74.46–74.86, 74.10–74.25,
  63.82–63.97 and 51.85–51.93 tok/s, 1.14–1.26× the two-draft rates above
  in the session that measured both. Its tokens were plain decoding's on
  these prompts; that is not guaranteed ([below](#dflash2-at-three-sequences)).
- Not measured: 131,072.

### DFlash2 at three sequences

**Three sequences decoding together with the drafter run at 0.96–0.99 of
plain decoding's aggregate, in the same tokens; with
`--spec-draft-batched`, at 1.24–1.55× it, in tokens that are the
tensor-core product's.** By default a sequence drafts only while it
decodes alone, and sequences decoding together step as one plain pass
(WHY, "a drafted step is verified in the decode step's own arithmetic").
Before that rule, three drafted sequences took turns, at 0.61–0.71 of plain
(WHY NOT). Batched, every sequence drafts three tokens, and one pass on the
integer tensor cores checks them all.

`tools/serving/spec_decode.py --parallel 3`: the five prompts above in
groups of three sent at once (consecutive, the fifth wrapping to the
first), 256 tokens each, greedy. The rate is every request's tokens after
its first, over the span from the group's first streamed token to its
last. Servers on GPU 0 one at a time, GPUs 1 and 2 holding an idle server;
three rounds alternating, the range over rounds.

```sh
llmcuda -m <file> -c 98304 -s 3 [--spec-type spec-dflash --spec-draft-model <drafter> --spec-draft-n-max 2]
llmcuda -m <file> -c 98304 -s 3 --spec-type spec-dflash --spec-draft-model <drafter> \
  --spec-draft-n-max 3 --spec-draft-batched
python3 tools/serving/spec_decode.py --port <port> --max-tokens 256 --parallel 3
```

| Prompts at once | plain, tok/s | drafted | ratio | batched | ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| code, arithmetic, summary | 84.3 | 82.8–83.0 | 0.98 | 129.2–129.5 | 1.53–1.54 |
| arithmetic, summary, list | 81.7–82.0 | 78.4–80.7 | 0.96–0.98 | 122.1–126.5 | 1.49–1.55 |
| summary, list, prose | 80.8–81.0 | 78.8–79.7 | 0.97–0.99 | 103.5–104.3 | 1.28–1.29 |
| list, prose, code | 80.3–80.4 | 78.8–79.1 | 0.98–0.99 | 99.4–101.2 | 1.24–1.26 |
| prose, code, arithmetic | 79.6–79.9 | 78.4–78.7 | 0.98–0.99 | 100.5–102.5 | 1.26–1.29 |
| mean of the five | 81.4–81.5 | 79.7–80.1 | | 111.0–112.4 | |

- Plain and drafted are one session's three rounds, alternating with the
  turn-taking build (`f421284`). Batched is a second session's three pairs
  against its build before the tensor-core product's wide block (WHY), so
  its ratios are across sessions. That earlier build's mean was
  104.8–105.6 in the first session and 105.4–108.7 in the second.
- Every text was plain decoding's, alone and in groups, drafted, batched
  and turn-taking alike. For batched that is what these prompts showed,
  not what the mode guarantees: its logits differ from the decode step's
  by up to 2.3e-3 (`muse_dflash2.rs`), so a near tie can fall the other
  way. Batched, a request's tokens do not depend on what is served
  beside it.
- Batched drafts kept, a round of the five groups: 2,430–2,448 of
  4,098–4,150 drafted, in 1,372–1,390 windows, about 1.8 of a window's
  three.
- What the drafted column pays is the taps and the injection that keep
  each sequence's drafter context whole while it is not drafting: about
  0.5 ms of a 36 ms step (nsys).

### Three sequences of 524,288 on the card

**Three sequences of 524,288 positions fit one Quadro RTX 8000, and three
prompts of 511,000 tokens each, prefilled together, each return the one
sentence placed 5% of the way in.** Not compared with llama.cpp at this
depth: these are the engine's own figures, one session through the
server, the engine at `201af15`.

```sh
llmcuda -m <file> -c 1572864 -s 3
python3 tools/serving/long_needles.py --port <port> --tokens 515000
```

The plan is 37.25 GiB of the 47.27 the card has free; the card holds
**35.7 GiB** with the three sequences on it (`nvidia-smi`). Greedy,
`reasoning_effort` low:

| Cell | |
| --- | --- |
| Prompts | 511,798, 511,703 and 511,383 tokens, nothing reused |
| Prefill of all three together, to the first token | 3,142 s, 488 tok/s aggregate |
| Decode N=3 after them, streamed, each | 15.13–15.21 tok/s, 45.5 aggregate |
| Passphrases returned | 3 of 3, the answer the passphrase alone |

A pass of three 2,048-token pieces took 12.6 s on average here (3,142 s
over 250), against 4.5–4.7 s from empty: at this depth most of prefill is
the full layers' attention, which the library route does not touch. A
decode step reads 20.4 GB of cache (1,534,884 positions at 13 KiB) and
14.9 GB of weights in 66 ms, 536 GB/s, 89% of the card's measured 604.5.

### One sequence of 1,048,576 on the card

**One slot holds the trained context, and a prompt of 1,033,233 tokens
returns each of eight like passphrases placed from 2% to 98% of the way
in; drafted, it decodes at 28.1 tok/s there.** The engine's own figures,
not compared with llama.cpp: two sessions through the server on GPU 0
(GPUs 1 and 2 holding an idle server), the engine at `7bd89bf`, and one
before it.

```sh
llmcuda -m <file> -c 1048576 -s 1 --spec-type spec-dflash --spec-draft-model <drafter> --spec-draft-n-max 2
python3 tools/serving/long_needles.py --port <port> --tokens 1040000 --needles 8
```

The plan is 32.25 GiB of the 47.27 the card has free. Greedy,
`reasoning_effort` low; each question after the first resumes from the
cached prompt:

| Cell | |
| --- | --- |
| Prompt | 1,033,233 tokens, nothing reused |
| Prefill, to the first token | 2,843 and 2,882 s, 359–363 tok/s |
| Passphrases returned, asked one at a time | 8 of 8, the answer the passphrase alone; the eight together, 8 of 8 |
| A later question | resumed at 1,033,222; 2.6–5.3 s to its first token |
| Decode, drafted, a 512-token answer | **28.07 tok/s**, 256 of 509 drafts kept |
| Decode, plain, at 1,046,528 (`bench_muse`, claimed depth) | 19.1 tok/s, 52.3 ms a step |

Both sessions returned every answer to the token. The first ran a server
built before `7bd89bf`, whose verify pass read the cache once a row: it
decoded the same 512 tokens at 16.46 tok/s, slower than plain decoding
(WHY, "a drafted step is verified in the decode step's own arithmetic").
A 2,048-token piece at 1,044,480 takes 8.2 s against 2.3 at 131,072
(`bench_muse`): the prefill is mostly the full layers' attention. An
11-token piece there takes 0.32 s, so most of a later question's wait is
not its pass; what it is was not measured. A plain step reads 13.9 GB of
cache and 14.9 GB of weights, 551 GB/s, 91% of the card's 604.5.

### Quantizations of the weights

**The published `UD-Q4_K_XL` was quantized without an importance matrix,
and requantized with the repository's own it diverges from Q8_0 half as
much, in the same format, at the same speed. IQ4_XS made the same way
diverges a little more than that, and the engine decodes it 1.05× as fast
at one sequence and 1.24× at three.** The file has no
`quantize.imatrix.*` keys (`general.file_type` 14, Q4_K_S, every matrix
Q4_K). Each candidate below was made from the repository's Q8_0 with
`imatrix_unsloth.gguf_file` by llama.cpp `79513e8`'s `llama-quantize
--allow-requantize --pure`, the types named given with `--tensor-type`,
the rest Q4_K; Q8_0 is the reference. `llama-perplexity` over 20 chunks of
2,048 of wikitext-2's test set (Q8_0's PPL 5.8107), and `llama-bench -fa
1 -ub 2048` on GPU 0 for llama.cpp's speed of each, three repetitions:

| Weights | GiB | KL from Q8_0 | KL 99% | same top token | PPL / Q8_0's | llama.cpp prefill 2,048 | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `UD-Q4_K_XL`, as published | 14.61 | 0.0511 | 0.606 | 91.24% | 1.0356 | 874 | 33.77 |
| Q4_K, requantized | 14.61 | **0.0232** | 0.271 | 94.11% | 1.0152 | 870 | 33.73 |
| Q4_K, head Q6_K, embedding Q8_0 | 15.56 | 0.0215 | 0.250 | 94.29% | 1.0137 | 875 | 33.04 |
| IQ4_XS, head and embedding Q4_K | 13.88 | 0.0272 | 0.313 | 93.40% | 1.0204 | 992 | 35.72 |
| FFN gate and up Q3_K | 12.90 | 0.0620 | 0.697 | 90.68% | 1.0619 | 780 | 30.45 |
| FFN gate and up IQ3_S | 12.90 | 0.0446 | 0.509 | 91.76% | 1.0289 | 845 | 26.31 |
| gate and up Q3_K, head Q6_K, embedding Q8_0 | 13.85 | 0.0601 | 0.685 | 90.97% | 1.0595 | 781 | 29.97 |

The perplexity, scored against the text and not the reference, says the
same: 6.014 as published, 5.899 requantized. The requantized Q4_K is read
by the engine as the published file is: the same speed over three
interleaved pairs (`bench_muse 2048 64 1,3`: prefill 1,386–1,390 against
1,388–1,390 tok/s, decode 34.82–34.84 against 34.82–34.91, three
sequences 77.79–77.93 against 78.06–79.51), `muse_serve` and
`muse_dflash2` pass on it, and the drafter keeps about as many of its
drafts (`spec_decode.py`, 0.97–1.06× the drafted rate by prompt, three
alternating rounds).
`muse_forward`'s layer-by-layer capture is the published file's. A step
at one sequence reads the weights at 86% of the card's ceiling, so there a
format speeds decode only by its bytes: what each saves, and why the 3-bit
ones do not pay on this card, is in WHY NOT ("Rejected on arithmetic").

The engine reads IQ4_XS too. It is faster than its bytes alone would make
it once a step has more than one row, because past one row the GEMV is
bound by its instructions (WHY, "past one row a decode step is
instructions"). Against the requantized Q4_K, three interleaved pairs of
`bench_muse`:

| Cell | Q4_K, requantized | IQ4_XS |
| --- | ---: | ---: |
| Prefill 2,048, N=1, tok/s | 1,368–1,389 | 1,377–1,393 |
| Decode N=1 after 2,048 | 34.68–34.79 | 36.32–36.40 |
| Decode N=3 after 2,048 each, aggregate | 77.65–77.85 | 96.40–96.77 |
| Decode N=1 at 524,288 | 24.62–24.72 | 25.39–25.42 |
| Decode N=3 at 524,288 each, aggregate | 42.68–42.80 | 45.53–45.60 |
| A verify pass of 3 rows at 526,336, ms | 49.23–50.46 | 44.47–44.62 |

Deep cells claim their depth (`LLMCUDA_BENCH_FAKE_DEPTH`).

- **Drafting.** With the DFlash2 drafter at `-c 32768`, one sequence
  decodes IQ4_XS at 48.3–71.7 tok/s by prompt, against plain decoding's
  36.6–37.1 on the same file: 1.32× (prose) to 1.95× (summary), the
  same tokens on every prompt. That is 1.10–1.42× the drafted rate on the
  requantized Q4_K, which keeps as many drafts (1.82 a window against
  1.77). `spec_decode.py`, prompts of 176–290 tokens and 256 generated,
  three alternating rounds with both servers on the card.
- **Against llama.cpp on the same IQ4_XS file**, same hour, three
  alternating rounds, the commands of the
  [table above](#muse-glimmer-15-30b-muse-glimmer):
  - prefill 2,048: 1,378–1,407 against 990.7–993.2 (1.39–1.42), and at
    three sequences 1,302–1,357 against 965–977 (1.33–1.41);
  - decode at one sequence: 36.40–36.52 against 35.53–35.57
    (**1.02–1.03**);
  - decode at three: 95.75–97.23 against 73.32–73.45 (1.30–1.33).

  llama.cpp's prefill gains more from the format than the engine's, which
  stays on the library GEMM over binary16, so the prefill margin is
  narrower than on Q4_K.
- **Accuracy.** `muse_forward` against a llama.cpp capture of the IQ4_XS
  file gives a worst layer cosine of 0.999889 and logits of 0.999989, with
  the same argmax. `muse_serve` and `muse_dflash2` pass on it.

### Images

The IQ4_XS file with the BF16 projector, served on one card with three slots
of 65,536, screenshots of 1920×1080 as PNG (some 1,010 tokens each), one run
each. An encode is 261 ms (`bench_vision`; 189 of 1000×600, 27 of 333×207):

| | First token |
| --- | ---: |
| 4 pictures | 4.9 s |
| 4 new ones in a conversation with 20 | 5.1 s |
| the next turn, none new, 24 in all | 0.39 s |
| 10 pictures | 11.1 s |
| the same 10 again after four other chats | 0.26 s |
| 10 pictures beside a chat that writes, whose longest pause was 464 ms | 35.1 s |

### On HIP: one Radeon RX 9070, `UD-IQ3_M`

**Ahead of llama.cpp on every cell measured.** The HIP forward (`muse_glimmer/hip`),
`bench_muse 512 128 1` with `LLMCUDA_BENCH_CHUNK=512`, wall clock, against
llama.cpp b13574's Vulkan build (its ROCm build lists no device on this
Windows host), `llama-bench -ngl 99 -fa 1 -ub 512`, three interleaved
pairs at 512 and one of each at the others; RX 9070 driving the desktop as
well. The deep cells claim their depth. What was verified and served is in
[TOOLCHAIN.md](TOOLCHAIN.md#muse-glimmer-on-this-card).

| Cell | llmcuda-rs | llama.cpp | ratio |
| --- | ---: | ---: | ---: |
| Prefill, 512 | 1,409–1,413 tok/s | 1,148 tok/s (`pp512`) | **1.23×** |
| Prefill, 2,048 in one piece | 1,401–1,402 tok/s | 1,150 tok/s (`pp2048 -ub 2048`) | **1.22×** |
| Decode at 512 | 22.9–23.0 ms a step (43.5–43.7 tok/s) | 25.3 ms (`tg128`, 39.6 tok/s) | **1.10×** |
| Prefill 512 at 32,768, q8_0 caches | 1,256–1,258 tok/s | 862 tok/s, two repetitions | **1.46×** |
| Decode at 32,768, q8_0 caches | 24.1–24.2 ms | 26.9 ms (37.2 tok/s), two repetitions | **1.11×** |
| A piece of 512 / a step at 131,072, q8_0 caches | 0.52 s (985 tok/s) / 25.2–25.3 ms | not run | |
| The server at 262,144 (`-s 1`, q8_0 caches, chunk 512), a 248,578-token prompt | first token after 266.1 s (934 tok/s), then 37.2–39.4 tok/s; one request | not run | |
| Decode with the DFlash2 drafter, `-c 131072`, `spec_decode.py`'s five prompts, two rounds | 60.5–92.4 tok/s at 2 drafts a step, 60.3–111.6 at 3 (plain 43.6–43.7: 1.39–2.11× and 1.39–2.55×), every text the plain one | not run | |

Which 3-bit file: UD-IQ3_M against a requantization of the repository's
Q8_0 for this card, with `imatrix_unsloth.gguf_file` and llama.cpp
b13574's `llama-quantize --allow-requantize --pure`: `attn_q`, `attn_gate`
and `attn_output` IQ4_XS, `attn_k` and `attn_v` Q8_0, the FFN IQ3_S, head
and embedding Q4_K. KL from Q8_0 by b13574's Vulkan `llama-perplexity`
over 20 chunks of 2,048 of wikitext-2's test set (Q8_0's PPL 5.8096, 22
of its layers on the card), the candidates whole on the card; speed by
`bench_muse 512 32 1`, two interleaved runs each:

| Weights | GiB on the card | KL from Q8_0 | KL 99% | same top token | PPL / Q8_0's | prefill 512 | decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `UD-IQ3_M`, as published | 11.71 | **0.0381** | 0.423 | **92.37%** | 1.028 | **1,323–1,334 tok/s** | 23.5–23.6 ms |
| requantized, IQ3_S FFN | 11.28 | 0.0592 | 0.722 | 90.65% | 1.043 | 1,193–1,199 tok/s | 22.8–23.0 ms |

Unsloth's file is the better of the two (WHY NOT has the requant).

ISTA-DASLab's `GSQ-RCO` files are smaller, a format a tensor out of
fourteen. The same KL measurement; speed by `bench_muse 512 64 1` with
`LLMCUDA_BENCH_VERIFY=2,4,8`, three runs of IQ3_XXS, two of IQ2_S, one of
UD-IQ3_M; a verify pass of four rows is what the drafter's default costs:

| Weights | GiB on the card | KL from Q8_0 | KL 99% | same top token | PPL / Q8_0's | prefill 512 | decode | four rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `UD-IQ3_M` | 11.71 | **0.0381** | 0.423 | **92.37%** | 1.028 | **1,418 tok/s** | 23.2 ms | 27.2 ms |
| `GSQ-RCO-IQ3_XXS` | 9.24 | 0.1227 | 1.629 | 87.24% | 1.093 | 1,366–1,371 tok/s | 20.6–21.0 ms | 26.3–26.5 ms |
| `GSQ-RCO-IQ2_S` | 8.47 | 0.1646 | 2.104 | 85.46% | 1.118 | 1,378–1,381 tok/s | **19.4–19.5 ms** | **25.4–25.5 ms** |

Three to four times the KL on encyclopedia text did not show in tasks.
Served with the DFlash2 drafter at `reasoning_effort` medium, Python
functions graded by running them against a reference on 40 to 250 random
inputs, and summaries checked for a list of the document's facts and for
numbers not in it:

| Weights | 20 functions, greedy | 7 longer programs, greedy and twice at temperature 0.7 | facts kept, six summaries |
| --- | ---: | ---: | ---: |
| `UD-IQ3_M` | 18 | 21 of 21 | 76 of 77 |
| `GSQ-RCO-IQ3_XXS` | 19 | 20 of 21 | 77 of 77 |
| `GSQ-RCO-IQ2_S` | 20 | 20 of 21 | 74 of 77 |

The coding columns do not separate the three. No summary held an invented
number; IQ2_S's got one fact wrong (which ironclads fought first) and ran
past the length asked for in two of six. The tasks are few and short: this
says nothing of long agentic work or other languages. What fits with each
file is in [TOOLCHAIN.md](TOOLCHAIN.md#muse-glimmer-on-this-card).

## Hy4.1-flash (`hy_v4_flash`)

**Ahead of llama.cpp in every cell measured, and by more the longer the
context: prefill 4.3–23×, decode 2.3–3.7×. One slot holds the trained 1,048,576
tokens on two cards; a prompt of 1,046,508 of them is read in 360 s, and each of
ten facts in it is found.** Another model, over two cards, so nothing here is
comparable to the standing table.

`Hy4.1-flash-IQ3_S` (67 GiB of weights and a 33 GiB n-gram table that stays in
host memory), GPUs 1 and 2 of the three, a server in use on GPU 0. llama.cpp
`79513e8` built for sm_75. The model does not fit the cards twice and takes a
quarter of an hour to load from this disk, so **the two sides were not
alternated**: each is one load's rounds, taken within four hours of each other,
and the margins are far outside what that can hide.

llama.cpp splits this model by layer alone (`-sm tensor` is refused); flash
attention on, everything on the cards, sampling greedily on the device. Its best
of `-ub` 512, 1,024, 2,048 and 4,096 and of f16 and q8_0 caches is quoted a cell.
The engine has a tensor split and q8_0 caches, which are as fast as
[binary16 ones](#binary16-caches-or-q8_0):

```sh
bench_hy4 2048@0,16384@0,2048@32768 40   # LLMCUDA_BENCH_SPLIT, LLMCUDA_CACHE_TYPE_K/V=q8_0
```

| Cell | tensor split, q8_0 | layer split, q8_0 | llama.cpp's best | ratio |
| --- | ---: | ---: | ---: | ---: |
| Prefill 2,048, tok/s | 3,506–3,519 | 2,072–2,076 | 800–813 | 4.3 |
| Prefill 16,384 | 3,278–3,282 | 3,431–3,440 | 466–467 | 7.0 |
| Prefill 2,048 at 32,768 | 3,226–3,236 | 1,925–1,928 | 143 | 23 |
| A decoded token after 2,048, ms | 12.95–12.98 | 20.3 | 29.8 | 2.3 |
| after 16,384 | 13.0–13.6 | 20.4 | 38.6–38.7 | 2.8–3.0 |
| after 34,816 | 13.35–13.42 | 20.7 | 49.6–49.7 | 3.7 |

- The ratio is the tensor split's. A layer split reads long prompts faster, its
  cards having a pass each and nothing to exchange within one: through the
  server a prompt of 194,737 tokens of text at 3,636–3,639 tok/s where the
  tensor split does 3,112–3,116. It decodes a token in the time of both cards
  one after the other. `--split-mode tensor` is the setting for one slot that is
  waited for as it writes, `layer` for reading much and writing little.
- llama.cpp's 2,048 tokens at 32,768 are behind a real prefill of those; the
  engine claims the depth. That row of llama.cpp's is `-ub 2048` in f16 alone.
  Deeper cells of llama.cpp's were given up: at its rate
  it reads up to 131,072 in half an hour.
- Its caches cost it nothing in q8_0 (813 and 467 tok/s, 30.0 and 40.5 ms).

**The texts agree as far as one engine agrees with itself.** Over 2,048
positions of this repository's text (`hy4_quality`; prompts read in passes, the
positions compared eight rows at a time), KL a position, median, and the
likeliest token alike:

| | median | alike |
| --- | ---: | ---: |
| llama.cpp at `-ub 2048` from the engine | 0.0052 | 1,904 |
| llama.cpp at `-ub 512` from the engine | 0.0048 | 1,905 |
| llama.cpp at 512 from llama.cpp at 2,048 | 0.0057 | 1,896 |
| the engine in passes of 2,048 from itself in passes of 8 | 0.0025 | 1,933 |

### By depth, rows and split

`bench_hy4`, 8,192 tokens at a claimed depth, tensor split, q8_0, the ranges
over two rounds or more; a step's rows are one sequence's, as when drafts are
checked:

| Depth | prefill, tok/s | a step of 1 row, ms | 2 rows | 4 | 8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3,323–3,334 | 13.0 | 15.4 | 19.7 | 30.6 |
| 32,768 | 3,208–3,212 | 13.4 | 15.9 | 20.3 | 31.7 |
| 131,072 | 3,138–3,145 | 13.5 | 16.1 | 20.7 | 32.1 |
| 262,144 | 3,053–3,058 | 13.9 | 16.3 | 20.8 | 32.2 |
| 524,288 | 2,896–2,902 | 14.0 | 16.4 | 20.9 | 32.3 |
| 1,000,000 | 2,664–2,671 | 14.2 | 16.7 | 21.2 | 32.9 |

The keys at a claimed depth are zeros, and a real prompt costs as much: the
million tokens below took 360 s, which is what these rates add up to.

### Drafting

With DFly2.1 the answers of fourteen texts come at 1.58× plain decoding's rate
in the harmonic mean, from 1.01× for a story in Chinese to 2.59× for tool
calls, and no token changes ([below](#hy_v4_flash-a-draft-is-checked-as-far-as-its-next-row-pays)).

### Binary16 caches or q8_0

As fast, and binary16 is nearer to the reference, so it is the format to use
where it fits. `bench_hy4`, tensor split, 8,192 tokens at a claimed depth, the
ranges of three alternating pairs; and `hy4_quality` over 2,048 positions of
text, from the binary16 caches read in passes of eight rows:

| | binary16 | q8_0 |
| --- | ---: | ---: |
| Prefill at 0, tok/s | 3,285–3,286 | 3,305–3,307 |
| at 131,072 | 3,084–3,097 | 3,111–3,119 |
| at 524,288 | 2,848–2,853 | 2,868–2,873 |
| A step of 1 row at 0, ms | 12.95–13.02 | 12.98–13.09 |
| at 131,072 | 13.53–13.71 | 13.51–13.57 |
| at 524,288 | 13.84–13.89 | 13.87–13.95 |
| Perplexity, passes of 8 | 17.054 (the reference) | 17.341 |
| passes of 2,048, as a server's | 17.059 | 17.458 |
| KL a position there, median | 0.0026 | 0.0034 |
| The likeliest token alike there | 1,927 | 1,936 |

### One long sequence

At its full length, with the drafter and without images:

```sh
llmcuda -m Hy4.1-flash-IQ3_S-00001-of-00002.gguf --split-mode tensor --split-cards 2 \
  -c 1048576 -s 1 -ctk q8_0 -ctv q8_0 --cache-ram 4GiB \
  --engram mmap --engram-preload --engram-lock \
  --spec-type spec-dflash --spec-draft-model Hy4.1-flash-DFly2.1-Q8_0.gguf --spec-draft-n-max 7
```

| Cell | |
| --- | --- |
| Prompt | 1,046,508 tokens of source and documents, nothing reused |
| To the first token | 359.7 s, 2,909 tok/s |
| Facts asked for, a seven-digit code each at 1% to 98.5% of the way in | 10 of 10 |
| That answer, 1,292 tokens with the reasoning, drafted | 140 tok/s, 902 of 1,028 drafts kept |
| Two further questions, 700 tokens each | 114 tok/s both |
| Their first tokens | 0.26 and 0.16 s (2.6 and 2.3 before the server kept what it had tokenized) |

One run each. The answers after the first resume from the prompt's end.

The table's server was handed its weights by a process that already held them
on the cards, a patch for measuring only. The release itself, which loads the
file, was run once with the command above but for the lock (`--engram mmap
--engram-preload`): ten of ten again, and 408.1 s to the first token, 57 s of
which it was suspended, fifteen times, by a guard that spares this machine's
shared disk. No clean time of the release is recorded.

It takes 40 GiB of the host's memory: 33.2 of them the n-gram table, 4 the
checkpoints that a changed prompt resumes from. Left alone `--cache-ram` is all
that one slot of this length can have, a checkpoint every 2,048 tokens or 16.9
GiB; with less they lie further apart, at 4 GiB some 8,700 tokens. **Memory it
does not get costs everything**: with the table in the page cache and less room
than it needs (preloaded and not locked, under a limit of 46 GiB, 16.9 of
them checkpoints), the same prompt was not read in an hour and a half, for the disk.

**614,400 positions, binary16 caches, images and the drafter** is the setting
for one slot ([MODEL.md](MODEL.md#one-long-conversation)). At `5104c1d` the
release, which loaded the model from its file, was asked over HTTP for a Python
module and for a short story after a fresh prompt of each length, 500 greedy
tokens of either:

| Prompt | To the first token | Prompt, tok/s | Code, tok/s | Story, tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1,824 | 0.56 s | 3,235 | 127 | 102 |
| 7,592 | 2.38 s | 3,194 | 116 | 110 |
| 29,758 | 9.39 s | 3,167 | 120 | 111 |
| 117,642 | 37.7 s | 3,121 | 111 | 105 |
| 240,608 | 78.3 s | 3,073 | 112 | 113 |
| 509,491 | 168.7 s | 3,021 | 120 | 140 |
| 598,305, with pictures | 199.5 s | 3,000 | | |

One run each, reasoning included in the 500. What the drafter keeps depends on
the text, and moves the last two columns more than the length does.

The longest prompt had ten codes at 1% to 98.5% of the way in and three
pictures at 5%, 50% and 97%. The answer, 1,651 tokens at 153 tok/s, gave all ten
codes, the total of the pictured invoice, the wettest month of the chart, and
the number in the small print of a picture of 3,000 by 2,000 pixels; the next
question's first token took 0.48 s. The cards had 46,640 and 45,552 MiB in use.

What fits a pair of cards with 47.27 GiB free each, by the plan. The driver
takes some 0.3 GiB a card beside it:

| Split | Caches | Drafter | Images | Positions | A card, GiB |
| --- | --- | --- | --- | ---: | ---: |
| tensor | f16 | yes | yes | 614,400 | 45.93 and 44.85 |
| tensor | f16 | yes | yes | 700,000 | 47.10 and 46.01 |
| tensor | f16 | no | no | 850,000 | 47.10 |
| tensor | f16 | no | no | 1,048,576 | 49.80, refused |
| tensor | q8_0 | yes | yes | 614,400 | 42.23 and 41.14 |
| tensor | q8_0 | yes | yes | 1,048,576 | 45.51 and 44.42 |
| tensor | q8_0 | yes | no | 1,048,576 | 44.38 |
| tensor | q8_0 | no | no | 1,048,576 | 43.35 |
| layer | f16 | yes | yes | 614,400 | 37.21 and 44.56, 22 layers and 20 |
| layer | f16 | no | no | 1,048,576 | 43.00 and 42.32, 24 layers and 18 |
| layer | q8_0 | yes | no | 1,048,576 | 35.85 and 44.38, 22 layers and 20 |

The first and the seventh were loaded and used at that length.

### Several slots

Sequences that decode together share a pass, a row each, up to eight; only one
that decodes alone drafts. So more slots write more in all and less each. The
release at `8dd7083`, tensor split, `-c 1228800` in `q8_0`, the drafter loaded,
and the tower except on the server of eight slots: each sequence's own text was
read first, then all were asked at once for 500 greedy tokens, in code and in
prose; tok/s while all of them write, and what the first of them writes alone,
drafting. One run each.

| Tokens in each | Two: each, in all | Four | Eight | One alone |
| ---: | ---: | ---: | ---: | ---: |
| 1,576 | 66, 132 | 50, 199 | 32, 253 | 109–128 |
| 32,867 | 64, 128 | 48, 193 | 31, 246 | 107–113 |
| 97,776 | | 46, 183–186 | 30, 239–240 | 112–119 |
| 119,698 | 63, 126 | | | 103–107 |
| 221,108 | | 46, 183–184 | | 108–110 |
| 274,654 | 61, 123–124 | | | 107–111 |
| 578,249 | 60, 120–121 | | | 104–112 |

**Two slots of 614,400 fit in `q8_0`**, with the tower and the drafter
(`-c 1228800 -s 2 -ctk q8_0 -ctv q8_0 --cache-ram 8GiB`): 9.45 GiB of caches a
card, planned at 46.95 and 45.87 GiB, 47,706 and 46,586 MiB in use with both
full. The server's memory on the host was then 43.6 GiB, 33.2 of them the
n-gram table and 8 the checkpoints. In binary16 the two would need 16.9 GiB of
caches a card, and do not fit.

**Beside a long prompt the others keep half of their time**
([`--decode-share`](SCHEDULER.md#the-decode-share), 50 here by default). While
106,161 tokens were read beside it, a sequence that had written 114 tok/s wrote
47.5, its longest pause 288 ms, and the prompt was read at 1,032 tok/s. With
`--decode-share 0` it wrote 4.2, a turn a piece of the prompt and none between,
and the prompt was read at 1,977; read with nobody writing, at some 3,100. One
run each, two slots. On four slots, prompts of some 28,000 tokens each, one run each: three writers
have 57 tok/s each and 28 beside one prompt, two have 66 and 33 beside two, and
one has 96 and 47 beside three. The prompts are read at 1,030 to 1,310 tok/s in
all, and the longest pause is 283 ms beside one prompt, 363 beside two and 417
beside three: each has a pass of its own in the step.

## NemoChonk Nano 95B A7B (`nemochonk`)

`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` on a host with one Quadro
RTX 8000, one sequence where nothing else is said. llama.cpp is `0fd7adf8e`.
The larger `Q4_K_M`, over two cards of another host, is
[further down](#q4_k_m-over-two-cards).

### Against llama.cpp

The same text of documentation and source, read from empty, and 64 greedy
steps after it, through each engine's library and not a server; tok/s, the
range of the rounds. llama.cpp with every layer on the card, `-fa 1`, backend
sampling and the best of `-ub 512`, `2048` and `4096` for each cell; this
engine at `b81a4d9`, `--prefill-chunk 2048`. Both caches binary16. The two do
not fit the card together, so they ran hours apart, three rounds each (two
for llama.cpp at 131,072).

| Prompt | llama.cpp prefill | llmcuda-rs prefill | llama.cpp decode | llmcuda-rs decode |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1,658–1,664 | **3,857–3,911** (2.3–2.4×) | 69.4–71.8 | **105.7** (1.5×) |
| 32,768 | 1,505–1,538 | **3,675–3,729** (2.4–2.5×) | 65.0–66.0 | **104.3–105.5** (1.6×) |
| 131,072 | 979–982 | **3,570–3,576** (3.6×) | 56.3–56.4 | **99.6–99.7** (1.8×) |
| 262,144 | not measured | 3,466–3,496 | not measured | 94.5–95.0 |
| 1,040,000 | not measured | 2,996, once | not measured | 73.1, once |

llama.cpp at `-ub 512` is 1,195 and 1,033 at the first two depths, and its
decode does not depend on `-ub`. Its q8_0 cache, at `-ub 4096`, is 1,652 and
1,494, and 68.6 and 57.8 decoding.

**llama.cpp holds the trained context too, in q8_0 at `-ub 512`**: the
1,048,576 positions are made and a pass runs, in 44.4 GiB. At `-ub 1024` and
over it runs out of memory. In binary16 the largest that was tried and ran is
786,432, at `-ub 512`; 1,048,576 did not fit at 512, 2,048 or 4,096. How fast it is there was
not measured.

**The decode columns of this file's tables, here and below, are too low by
now.** They were taken before a pass had its present kernels, and have not been
taken again. `bench_nemo_mtp` in `q8_0`, no server, two loads of three rounds;
prefill is with drafting, for the block reads the prompt too:

| Tokens in | Prefill | Plain decode | Drafting |
| ---: | ---: | ---: | ---: |
| 438 | | 131 | 161–162 |
| 3,000 | 3,640–3,652 | 123–124 | 175–176 |
| 8,192 | 3,777–3,794 | 123 | 161 |

A pass of 1, 2, 3 and 4 rows takes 7.70, 9.23, 10.90 and 13.08 ms there after
434 tokens, and a draft of 1, 2 and 3 tokens 1.09, 2.18 and 3.26.

### `Q4_K_M` over two cards

`NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M` (55 GiB in two files,
[`AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF))
on two of three Quadro RTX 8000 that NVLink joins, in either split. Through the
servers, caches in binary16: a text of documentation and source to each length,
nothing of it reused, and 300 greedy tokens after it; streamed tokens, tok/s.
The two splits in turns, each loaded twice, two rounds a load (at 144,004
tokens one); the ranges. `--split-cards 2 --prefill-chunk 2048 -c 614400`, and
with the publisher's MTP block (`--spec-type draft-mtp`):

| Prompt | Prefill, `tensor` | `layer` | Decode, `tensor` | `layer` | Drafting: prefill, `tensor` | `layer` | decode, `tensor` | `layer` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,825 | **4,712–5,798** | 3,282–3,726 | **174** | 149–150 | **4,337–5,537** | 3,172–3,557 | **213–231** | 169–177 |
| 6,984 | **5,755–5,849** | 5,608–5,646 | **167–168** | 143–144 | **5,641–5,687** | 5,573–5,605 | **212–223** | 174–182 |
| 29,993 | 5,863–5,875 | **6,739–6,795** | **163–164** | 140–141 | 5,789–5,817 | **6,727–6,779** | **179–206** | 154–170 |
| 144,005 | 5,718–5,731 | **6,861–6,899** | **149–152** | 128 | 5,668–5,674 | **6,862–6,872** | **167–168** | 142–146 |

The low end of the first row's prefill is each load's first request. One
answer at 6,984 tokens is left out, tensor and drafting, at 115 tok/s: most
likely its last tokens waited while the server's log was written to a busy
disk, which a thread of its own does by now.

Several sequences, `-c 1048576` in four slots, drafting: texts read when all were asked
at once, then a question to each, all at once, for 300 greedy tokens; in all,
while all of them write. Two loads each, the ranges:

| Sequences | Tokens in each | Prefill, `tensor` | `layer` | Decode, `tensor` | `layer` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 1,906 | **5,239–5,326** | 3,531–3,573 | **264–273** | 208–210 |
| | 7,235 | **5,751–5,763** | 5,694–5,725 | **266–269** | 201–207 |
| | 30,078 | 5,832–5,837 | **6,818–6,825** | **259–265** | 202–205 |
| | 136,481 | 5,683–5,699 | **6,904–6,921** | **229–233** | 182–184 |
| 4 | 1,920 | **5,493–5,549** | 3,740–3,756 | **315–321** | 219–222 |
| | 7,339 | 5,588–5,622 | **5,663–5,740** | **316–319** | 218–221 |
| | 29,937 | 5,686–5,700 | **6,504–6,714** | **306–308** | 217–219 |
| | 132,852 | 5,650–5,661 | **6,804–6,832** | **270–271** | 196–197 |

In use with one slot 35,260 and 38,072 MiB split by tensor, and 32,548 and
35,464 by layer; with the four 39,678 and 42,906, and 34,758 and 38,154.

**Prompts of 30,000 tokens and more are read 16 to 21% faster by layer, and
everything is written faster by tensor**: 16 to 18% for one sequence, 16 to 28%
with drafts and 26 to 45% for several. A prompt of one pass is on one card at a time in
a layer split, and longer ones on both
([below](#a-layer-split-is-a-pipeline-while-the-host-waits-for-none-of-it));
split by tensor both are at every pass, and add up on the way. A token goes
through a layer split one card after the other, the idle one taking a share of
the products, which helps less the more rows a pass has
([below](#nemochonk-two-cards-on-one-token-for-what-a-launch-does-not-cost)).

llama.cpp splits this model by layer alone. `79513e8`, `-sm layer -ts 1,1 -fa
on -bs -b 16384 -ub 4096`, one sequence of the same kind of text, no drafts,
two loads of two rounds, measured the day before: of `-ub 1024`, `2048` and
`4096`, one run each, the last read 30,000 tokens fastest, and only the second
length went better with another (1,531 at `2048`). Its decode does not depend
on it. The ratios are to this engine's slower split and to its faster one:

| Prompt | Prefill | | Decode | |
| ---: | ---: | --- | ---: | --- |
| 1,823 | 1,287–1,370 | 2.4–4.5× | 81.2–81.7 | 1.8–2.1× |
| 6,990 | 1,469–1,475 | 3.8–4.0× | 77.9–78.1 | 1.8–2.2× |
| 30,000 | 1,606–1,615 | 3.6–4.2× | 73.5–74.6 | 1.9–2.2× |
| 143,940 | 1,090–1,094 | 5.2–6.3× | 61.4–61.7 | 2.1–2.5× |

It drafts with the same file too (`--spec-type draft-mtp`), and is slower with
it than without: 32, 55 and 37 tok/s at the first three lengths, one run.

**A slot of 614,400 used to its end**, with the image tower and the block, a
prompt of 589,161 tokens and eight passphrases in it asked for one at a time
(`tools/serving/long_needles.py --tokens 570000 --needles 8`); one run each:

| | `tensor` | `layer` |
| --- | ---: | ---: |
| First token | 110.2 s (5,346 tok/s) | 92.0 s (6,407 tok/s) |
| Passphrases returned | 8 of 8 | 8 of 8 |
| First token of each later question | 1.2–1.7 s | 1.4–1.8 s |
| Decode, drafting | 123–136 | 114–122 |
| In use, MiB | 38,428 and 38,072 | 35,748 and 35,464 |

**Three and four slots of 600,000**, by tensor, `q8_0`, with the image tower and
the block, `-c 1843200 -s 3` and `-c 2400256 -s 4`: every slot's text read, all
asked at once, then a question to each for 300 greedy tokens; tok/s while all
of them write. Three up to 29,900 tokens are two loads; the rest is one run each,
from before three were drafted for and before the cards divided a prompt's rows,
which reads one 4 to 5% faster
([below](#nemochonk-two-cards-on-one-token-for-what-a-launch-does-not-cost)). So
are the tables above.

| Tokens in each | Three: prefill | each, in all | Four: prefill | each, in all |
| ---: | ---: | ---: | ---: | ---: |
| 1,900 | 5,997–6,014 | 100–113, **319–321** | 4,813 | 81, **323** |
| 7,300 | 5,858–5,874 | 84–115, **304–306** | 5,647 | 78, **314** |
| 29,900 | 5,928–5,947 | 78–117, **291–294** | 5,707 | 75, **302** |
| 133,000–136,000 | 5,545 | 83, **248** | 5,553 | 66, **265** |
| 554,000–557,000 | 5,177 | 58, **174** | 5,186 | 45, **181** |

Fewer of the four at 30,000 tokens: 154 for one, 114–125 each for two, 90 for
three. Reading some 555,000 into every slot at once takes 5 min 23 s with three
and 7 min 7 s with four. In use 43,742 and 44,026 MiB with three, 46,938 and
47,834 with four.

Loading takes a minute when the files are in the page cache.

### `MXFP4_MOE` over two cards

`NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE` (49.7 GiB in two files, of
the same repository) on the same two cards, for three conversations of 600,000
tokens: split by tensor, `-c 1843200 -s 3 -ctk q8_0 -ctv q8_0 --prefill-chunk
2048`, with the image tower, and with the publisher's MTP block or without.
Texts and questions as above, 300 greedy tokens. With the block a length has six
texts for one conversation and three sets for several, three loads in all; without
it two rounds of one load; the ranges, and one number where there was one run.
How much a draft gives is the text's more than the length's. The decode of the
last two lengths is of a later build, whose attention finds what it reads faster
there ([below](#nemochonk-a-pick-at-depth-keeps-no-scores-either)), three
questions to each text; at 30,000 tokens that is 1 to 3% of a pass. The prefill
is of a build later still
([below](#nemochonk-two-cards-on-one-token-for-what-a-launch-does-not-cost)),
two texts a length up to 30,000 tokens and one from there on, all of them up to
six tokens apart from what the tables say. It is from before a prompt's
recurrence went in chunks, with which the same two cards read 7% faster without
a server ([below](#nemochonk-a-prompts-recurrence-is-a-chain-of-chunks)); through
one it has not been measured. One conversation, tok/s:

| Prompt | Prefill | drafting | Decode | drafting | llama.cpp: prefill | decode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,824 | 6,267–6,409 | 5,856–6,062 | 147–148 | **188–220** | 1,398–1,407 | 65 |
| 6,983 | 6,822–6,878 | 6,650–6,676 | 141–142 | **191–220** | 1,512–1,513 | 63 |
| 29,992 | 6,947–6,999 | 6,841–6,842 | 140 | **177–218** | 1,622–1,640 | 60 |
| 144,004 | | 6,672 | 130 | **182–196** | 1,097 | 51 |
| 527,649 | | 6,206 | | **169–180** | | |

Several, all texts read at once and then all asked at once, with the block;
decode while all of them write:

| Sequences | Tokens in each | Prefill | Decode, each | in all | llama.cpp: prefill | decode, in all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1,905 | 6,722 | 138–166 | **296–306** | | |
| | 7,234 | 6,706 | 137–154 | **290–302** | | |
| | 30,077 | 6,762 | 135–150 | **282–290** | | |
| 3 | 1,939 | 6,754 | 112–129 | **358–374** | 1,492–1,549 | 144 |
| | 7,357 | 6,764 | 110–136 | **355–376** | 1,647–1,670 | 140 |
| | 29,845 | 6,764 | 106–128 | **349–360** | 1,566–1,569 | 130 |
| | 135,580 | 6,671 | 100–126 | **334–353** | 1,104 | 97 |
| | 520,604 | 6,245 | 98–104 | **299–306** | | |

Three write 315–316, 311–312 and 304–305 without the block at the first three
lengths. llama.cpp is `79513e8` with the settings above (`-sm layer -b 16384 -ub
4096 -fa on -bs`), which were found on the `Q4_K_M` file and not looked for
again on this one, its caches in binary16 and no drafts, with one slot of
200,000 or three of 153,600, measured earlier the same day.

A slot used to its end, 589,161 tokens with eight passphrases in them
(`long_needles.py --tokens 570000 --needles 8`), one run: the first token after
94.5 s (6,237 tok/s), 8 of 8 passphrases, each later question's first token
after 1.2–1.6 s, 163–190 tok/s. In use with three such slots, 44,514 and 44,814
MiB, of which 3.4 GiB on each card are dense weights in binary16.

Against `Q4_K_M`, the same build and setting, the same texts, drafting, two
loads of each, decode in all:

| Writing | Tokens in each | `MXFP4_MOE` | `Q4_K_M` |
| ---: | ---: | ---: | ---: |
| 1 | 1,818 | 201–213 | 212–214 |
| | 6,977 | 191–202 | **212–218** |
| | 29,986 | **206–212** | 182–191 |
| 2 | 1,899 | **296–297** | 273–274 |
| | 7,228 | **290–292** | 267–269 |
| | 30,071 | **287–290** | 256–257 |
| 3 | 1,933 | **365–374** | 319–321 |
| | 7,351 | **355–365** | 304–306 |
| | 29,839 | **357–360** | 291–294 |

Prompts were read alike, within 1%, by the build that this table is of; since
then those of `Q4_K_M` have not been measured. One row alone reads 5.5 GB of this file and
4.0 of the other, for everything outside the experts is in twice the bits, and
is slower: a pass of one to six rows takes 6.83, 8.02, 8.98, 9.75, 10.45 and
11.09 ms (`bench_nemo_mtp`, 3,227 tokens in), and `Q4_K_M` 5.77, 7.65, 9.25,
11.03, 12.97 and 14.41. But Q8_0 is read and not unpacked, so a row more costs
0.6 to 1.2 ms and not 1.4 to 1.9, and in company this file is ahead. Alone it
is the text that says which is.

### One slot of 614,400, with images and drafts

```sh
llmcuda -m NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --spec-type draft-mtp --spec-draft-model mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -c 614400 -s 1 --prefill-chunk 2048 --cache-type-k q8_0 --cache-type-v q8_0
```

is the setting to serve with, and leaves 2.6 GiB of the card. Through that
server, and the same without its two drafting options (4.9 GiB left): a real
text of documentation and source to each length, nothing of it reused, then an
answer in code or in prose, greedy, 500 tokens or to its end; streamed tokens,
tok/s. Three rounds plain and two drafting, the ranges; the first token is the
median's:

| Prompt | First token, drafting | plain | Prefill, drafting | plain | Code, drafting | plain | Prose, drafting | plain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 0.57 s | 0.56 s | 3,574–3,621 | 3,673–3,753 | 138–142 | 105 | 111–112 | 104–105 |
| 8,192 | 2.35 s | 2.24 s | 3,455–3,513 | 3,643–3,651 | 141–142 | 104–105 | 109–114 | 104 |
| 32,768 | 9.6 s | 9.2 s | 3,386–3,407 | 3,540–3,545 | 120–121 | 102–103 | 110–111 | 101–103 |
| 131,072 | 39.8 s | 38.1 s | 3,292–3,295 | 3,415–3,447 | 113–123 | 98 | 105–106 | 98 |
| 262,144 | 82.6 s | 78.8 s | 3,170–3,176 | 3,296–3,334 | 107–111 | 93 | 96 | 93 |
| 524,288 | 175.5 s | 166.6 s | 2,974–3,001 | 3,131–3,155 | 108–109 | 84–85 | 82 | 84–85 |
| 600,000 | 203.3 s | 192.7 s | 2,948–2,956 | 3,099–3,114 | 102–103 | 82–83 | 81–83 | 82–83 |

Drafting costs 2 to 6% of the time to the first token, for the block reads the
prompt too. What it brings is the text's more than the length's. On the
fourteen answers that both servers gave to the same prompts, code came 1.15 to
1.36 times as fast at every length, and the story 1.03 to 1.10 times as fast up
to 262,144 tokens and **0.97 and 0.98 at 524,288 and 600,000**. Every row of a
pass scores every position, so at 600,000 a pass of one to four rows takes
12.03, 17.54, 22.82 and 28.45 ms and a draft of one to three tokens 1.49, 2.96
and 4.44: one draft pays when 58% are kept, and near the start of a text when
44% are. All fourteen answers are the plain text, token for token, at 600,000
tokens too.

`q8_0` against binary16 for that slot, the last 2,048 of 614,000 tokens of the
same text, no server and no drafter, in turns on one load, three rounds:

| | `q8_0` | binary16 | binary16, read 1,024 at a time |
| --- | ---: | ---: | ---: |
| Prefill, tok/s | 3,183–3,188 | 3,241–3,246 | 2,904, once |
| Decode, tok/s | 83.2–83.3 | 83.6–83.8 | |
| Loss of the next token | 0.80732 | 0.80729 | 0.80728 |
| Divergence from binary16's choice, mean, nats | 5.3e-4 | | 3.5e-4 |
| Likeliest token the same | 2,037 | | 2,041 |
| Left of the card, with tower and block | 2.62 GiB | 0.15 GiB | |

What `q8_0` changes is of the size of what another cut of the prompt changes,
and it is what leaves room for both. Binary16 leaves 2.65 GiB with the tower
alone and 1.83 with the block alone.

### Two and four slots

Sequences that decode together share a pass, a row each, up to four; one alone
drafts up to three tokens, two one each, three or four none
([below](#nemochonk-sequences-that-decode-together-read-the-weights-once)). The
release at `91fda9f`, `q8_0`, the drafter loaded, `-c 1228800` in two slots with
the tower on demand and in four without it: each sequence's own text was read
first, then all were asked at once for 500 greedy tokens, in code and in prose;
tok/s while all of them write, and what the first of them writes alone,
drafting. One run each.

| Tokens in each | Two: each, in all | Four: each, in all | One alone |
| ---: | ---: | ---: | ---: |
| 2,327, code | 89–92, **181** | 53, **211** | 126–131 |
| prose | 84, **168** | 53, **212** | 112–114 |
| 34,612, code | 80–87, **167** | 50, **200** | 124–125 |
| prose | 81–82, **163** | 51, **203** | 114–115 |
| 135,438, code | 77–83, **159** | 47, **188** | 112–114 |
| prose | 74–77, **151** | 47, **188** | 110–111 |
| 299,487, code | 73–77, **150** | 41, **165** | 115–119 |
| prose | 68, **136** | 42, **168** | 98–99 |
| 592,355, code | 61–62, **123** | | 98 |
| prose | 56–57, **113** | | 87 |

**Two slots of 614,400 fit**, with the drafter and the tower on demand
(`-c 1228800 -s 2 --mmproj-on-demand`): planned at 47.18 GiB, 48,018 MiB in use
with both read to 592,000 tokens and 385 free. The server's own memory on the
host was then 11.7 GiB. Four of 307,200 fit with the drafter alone: 47.17 GiB,
47,984 MiB and 419, and 8.3 GiB on the host. Four of 262,144 with the tower on
demand as well are planned at 46.03 GiB, and were not loaded.

**Beside a long prompt the others keep half of their time**
([`--decode-share`](SCHEDULER.md#the-decode-share), 50 here by default).
While 246,000 tokens were read beside it, a sequence that wrote 129 tok/s
before wrote 56, its longest pause 310 ms, and the prompt took 200 to 204 s.
With `--decode-share 0` it wrote 5.7 and the prompt took 106 to 109 s, with 33
it wrote 38 and that took 150 to 152. A sequence 250,000 tokens in itself went
from 107 tok/s to 49 beside a prompt of 30,000, and to 7.4 without a share.
Medians of two or three runs, two slots. On four slots three sequences that
wrote 67 tok/s each write 33 beside a prompt of 30,000, 98 in all, and it is
read at 1,320 tok/s; without a share they write 4.1 each and it is read at
2,454. Medians of three.

[`--max-step-ms`](SCHEDULER.md#the-step-limit) cuts a prompt beside others by
the time its pieces take, and another cut changes the last bits of a prompt's
rows, so an answer begun beside others can take another word at a
near tie from one run to the next. With `--max-step-ms 0` every text after
2,300 and 34,600 tokens was the same in three runs, alone and beside another.

**A prompt over a slot's share is served where the card has room for it, and
one that is refused costs nobody anything.** On the two slots, beside a
conversation of 53,680 tokens kept on the card and a sequence that wrote 6,000
tokens, at `24e5348`: a prompt of 699,022 tokens failed after 0.1 s, status
500, `out of memory`; the one that wrote had all its tokens, its longest pause
50 ms, and the kept conversation's next turn had its first token after 0.05 s.
A prompt of 638,855 was answered after 283 s: the kept conversation was given
up for it, its next turn read again in 16.1 s, and the longest pause of the one
that wrote was 327 ms. With nobody writing the prompt of 699,022 is served too,
after 240 s, and three new conversations after it in 0.9 to 1.1 s each. While
one of that length is being read, though, a new conversation finds no room and
fails, however short: its caches are made for a slot's whole share. One run
each.

### One sequence of 1,048,576 on the card

**One slot holds the trained context with 3.94 GiB of the card free, and a
prompt of 1,046,851 tokens returns each of ten codes placed from 0.5% to 99%
of the way in; its first token comes after 363 s and it decodes at 72 tok/s
there.** That is what the model can do; the setting to serve with is the one
above, which leaves room for the image tower and the drafter
([MODEL.md](MODEL.md#one-long-sequence)). The command measured here:

```sh
llmcuda -m <file> -c 1048576 -s 1 --prefill-chunk 2048 --cache-type-k q8_0 --cache-type-v q8_0
```

One request each, greedy, `reasoning_effort` low, the ten codes asked for
together; `q8_0` at `b81a4d9`, binary16 at `a271b21`. The server ran as a
library in the process that held the weights: reading 37 GiB at the rate that
host's other services allow is 20 to 25 minutes.

| | `q8_0` | binary16 |
| --- | ---: | ---: |
| Plan, of the 47.27 GiB the card has free | 43.33 | 47.08 |
| `nvidia-smi` with the sequence on it | 43.2 GiB | 46.8 GiB |
| To the first token, nothing reused | 363.2 s, 2,882 tok/s | 362.6 s, 2,887 tok/s |
| Codes returned | 10 of 10 | 10 of 10 |
| Decode | 72.1 tok/s | 71.9 tok/s |

The loss of the next token on real text, over the 4,096 tokens that end at
each depth, the caches filled by the same passes (`b81a4d9`):

| Depth | `q8_0` | binary16 |
| ---: | ---: | ---: |
| 32,768 | 1.3394 | 1.3387 |
| 131,072 | 1.7242 | 1.7248 |
| 262,144 | 1.2860 | 1.2868 |

So `q8_0` costs nothing that shows in the text or at a million positions, and
2% of prefill and about 1% of decode up to 131,072 (below). Binary16 leaves
0.19 GiB, less than another process on the card takes.

What a conversation of that length does after its first answer, in binary16
at `82ce288`, the release binary loading the file itself, on the eight
passphrases of

```sh
python3 tools/serving/long_needles.py --port <port> --tokens 1006500 --needles 8 --long-tokens 6000
```

| Cell | |
| --- | --- |
| Prompt | 1,039,731 tokens |
| Passphrases returned, asked one at a time | 8 of 8, the answer the passphrase alone |
| The eight together and a story with them | 8 of 8, in order; 2,187 tokens at 72.4 tok/s |
| The next turn of the conversation, three of them | resumed at 1,038,336; 0.65–0.66 s to its first token |
| Another question in the same message | resumed there too; 2.7–3.2 s |
| Host memory after it all | 11.1 GB, where 24 more requests left it: 6.8 of them 225 checkpoints, 1.6 the embedding table |

A next turn finds the long message among the pieces the server has tokenized
and reads the 1,400 tokens or so behind the last checkpoint. A message with
another question at its end is another piece, and its 5 MB are tokenized
again, which by the difference is the other 2.1 to 2.5 s.

### The width of a prefill pass, and the cache's format

A prompt read from empty and 64 greedy steps after it, the settings in turns
on one load, three rounds, the order reversed in the second; the median and
the range, tok/s. No server; `b81a4d9`.

| `--prefill-chunk`, cache | Prefill, 32,768 | Decode | Prefill, 131,072 | Decode | Plan fits 1,048,576 |
| --- | ---: | ---: | ---: | ---: | --- |
| 512, binary16 | 2,611 (2,610–2,721) | 104.4 (104.2–106.3) | | | yes |
| 1,024, binary16 | 3,238 (3,232–3,288) | 104.4 (104.2–106.0) | | | yes |
| 2,048, binary16 | 3,690 (3,675–3,729) | 104.6 (104.3–105.5) | 3,571 (3,570–3,576) | 99.7 (99.6–99.7) | yes, 0.19 GiB free |
| 4,096, binary16 | 3,762 (3,749–3,784) | 104.8 (104.1–105.1) | | | no |
| **2,048, `q8_0`** | **3,630** (3,624–3,667) | **103.4** (103.2–103.6) | **3,503** (3,502–3,510) | **99.0** (98.4–99.4) | yes, 3.94 GiB free |
| 4,096, `q8_0` | 3,705 (3,694–3,724) | 103.8 (103.5–103.9) | 3,588 (3,587–3,591) | 99.0 (99.0–99.1) | yes, 3.41 GiB free |

The wider pass is worth 2% up to 131,072 and nothing at a million, where the
server's first token came after 363.3 s with it (`a271b21`).

### Images

The tower of the BF16 projector, one image from its patches to its rows in
host memory, `bench_vision`, medians of 20 (the first of a size is up to 0.1 s
more, the library's plan being made):

| Patches | Prompt tokens | One card | Two, half of each block on either |
| ---: | ---: | ---: | ---: |
| 384 (24×16) | 104 | 20 ms | 17 ms |
| 3,168 (72×44) | 814 | 186 ms | 124 ms |
| 3,864 (84×46), a picture of 1920×1080 | 989 | 239 ms | 155 ms |

With `--mmproj-on-demand` one card takes 391 ms for the first of these and 541
for the second, one run each.

Resident the tower holds 3.1 GiB, of one card or by halves of two. The Q8_0
projector holds 1,664 MiB, and on demand 66 MiB and 1.62 GiB of page-locked host
memory. Twelve answers of 400 tokens each, code, prose, maths, tool calls,
Chinese and an edit, greedy and drawn from a seed, are the same tokens with the
projector loaded and without.

What half a tower takes of the second card is not there for the dense weights in
binary16. With 1.9 GiB of them on it and not the whole 3.4, `MXFP4_MOE` reads a
prompt of 32,760 tokens at 7,275–7,302 tok/s, not 7,292–7,335 (`bench_nemo_mtp`,
six readings each, two loads in turns); with none on either card at 7,028–7,075.

Served, `MXFP4_MOE` over two cards by tensor, three slots, `q8_0` caches and
the drafter, screenshots of 1920×1080 as PNG, new ones each time; medians of
three, the conversation one run:

| | First token |
| --- | ---: |
| 1 picture | 0.39 s |
| 10 pictures | 3.17 s |
| the next turn, none new | 0.34 s |
| the same after three other chats | 1.42 s |
| 4 new ones in a conversation with 20 | 1.61 s |
| the turn after that, none new, 24 in all | 0.37 s |
| 6 pictures beside a chat that writes, whose longest pause was 251 ms | 3.96 s |

### Drafts

`bench_nemo_mtp`, the publisher's MTP block at most three tokens ahead, 200
greedy tokens after a short prompt (434 tokens in for the edit), q8_0 caches,
plain and drafted in turns on one load, three rounds, the median; tok/s:

| Text | Plain | Drafted | | Tokens a pass | Kept, of those verified |
| --- | ---: | ---: | ---: | ---: | --- |
| maths | 110.2 | 136.4 | **1.24×** | 2.27 | 0.82, 0.70, 0.82 |
| an edit to code | 111.5 | 133.9 | **1.20×** | 1.87 | 0.83, 0.77, 0.86 |
| code | 110.8 | 129.9 | **1.17×** | 1.72 | 0.86, 0.78, 0.86 |
| prose | 110.5 | 128.7 | **1.17×** | 1.77 | 0.76, 0.96, 0.86 |
| tool calls | 109.7 | 126.5 | **1.15×** | 1.77 | 0.81, 0.58, 1.00 |
| Chinese | 110.0 | 113.0 | **1.03×** | 1.39 | 0.66, 0.75, 1.00 |

Together 127.6 for 110.5, 1.155×; the ranges are within 1% of a median. The
last column is by a token's place in its draft. Every drafted text is the
plain one, token for token.

### What a longer prompt costs

A pass of 2,048 rows and a decode step on real text, binary16, `82ce288`, from
before [chunks](#nemochonk-a-prompts-recurrence-is-a-chain-of-chunks) took the
scan's part of the recurrent layers,
device time by kernel (events around every launch, which add to a step what its launches would have
overlapped: without them a step at 32,768 is 9.6 ms):

| Depth | Pass | recurrent | experts | attention | dense MLP | Step |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 559 ms | 187 | 211 | 79 | 81 | 12.5 ms |
| 262,144 | 626 ms | 191 | 218 | 135 | 82 | 13.5 ms |
| 1,040,000 | 813 ms | 194 | 219 | 316 | 84 | 16.7 ms |

The streams' reads and writes are counted with the block they follow. At a
million positions the walk over the indexer's keys is 240 ms of the pass and
4.0 of the step, whose floor is the 2 GB of keys it reads, 3.4 ms.

## Serving concurrent sessions

End-to-end HTTP through `/v1/chat/completions`, streamed: **not comparable to
the standing table.** `bench_server.py` (see Reproducing) reads prompt
lengths from `usage.prompt_tokens` and gives each prompt a unique leading
token to bypass the prefix cache (WHY NOT has why). Prefill rate is prompt
tokens over time to the last first-token; decode per-slot is 1 / median
inter-token latency. Trials agree within 0.5% unless noted.
`--spec-type none -c 405504 -s 3 -tb 4096 -pc 2048`, three slots per card.

### One card, prefill

Aggregate / per-slot:

| depth | 1 session | 2 sessions | 3 sessions |
| :--- | ---: | ---: | ---: |
| 16K | 2,409 agg / 2,409 slot | 2,350 / 1,175 | 2,290 / 763 |
| 32K | 2,191 / 2,191 | 2,196 / 1,098 | 2,154 / 718 |
| 64K | 1,785 / 1,785 | 1,784 / 892 | 1,709 / 570 |
| 128K | 1,310 / 1,310 | — | 1,310 / 437 |

Aggregate is flat across sessions. The 16K three-session dip (−4.9%) is the
kernel's own cost of interleaving three sequences (2,795 → 2,656 tok/s
measured separately), not scheduling.

### One card, decode

| depth | 1 session | 2 sessions | 3 sessions |
| :--- | ---: | ---: | ---: |
| 16K | 63.6 agg / 64.1 slot | 95.8 / 48.6 | 117.0 / 39.7 |
| 32K | 69.8 / 70.5 | 94.9 / 48.4 | 113.4 / 38.7 |
| 64K | 61.9 / 62.7 | 79.3 / 41.5 | 96.1 / 33.3 |
| 128K | 51.6 / 52.4 | — | 71.5 / 26.1 |

Aggregate rises with sessions because they share one weight read per step.

### Three cards, the nine-session target

| depth | 3 sessions | 6 sessions | 9 sessions |
| :--- | ---: | ---: | ---: |
| 16K prefill | 6,803 agg / 2,268 slot | 7,029 / 1,171 | 6,101 / 678 |
| 64K prefill | 5,290 / 1,764 | 5,281 / 880 | 5,071 / 564 |
| 16K decode | 202.3 / 68.4 | 297.4 / 52.2 | 368.6 / 42.5 |
| 64K decode | 193.7 / 66.8 | 244.4 / 44.0 | 304.0 / 35.0 |

Nine-session trials spread 6.1% (16K prefill) and 3.9% (64K decode); read
them as the pair, not the digit. At 64K nine sessions reach **2.97x** one
card's three-session rate on 3x the cards, first tokens grouped by card at
[93.9, 99.3, 108.5 x5, 110.7 x2].

### A session beside busy neighbours

One session decodes 200 tokens while 64K prompts prefill on the other two
cards:

| decoding session | mean | median | p90 | p99 | max | wall spent stalled |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| fleet stepped in lockstep | 146.0 ms | 12.1 | 958 | 1,579 | 2,959 | 92% |
| workers on their own loops | 11.8 ms | 11.6 | 12.1 | 14.2 | 21.1 | 0% |
| the same fleet, idle | 11.7 ms | 11.6 | 11.8 | 12.4 | 19.8 | — |

The median, 12.1 ms in every row, hides the cost: in lockstep 21 of 199
tokens absorbed 26.9 s of the session's 29.0 s. With per-worker loops it
matches an idle fleet, and the neighbouring prefills finished no slower.

### Prefix cache: coverage decides whether it hits at all

Six-turn conversations, three at once on one card; reuse is the server's own
`reused_prefix_tokens`.

| arena | snapshots/worker | coverage per slot | prefix reuse | wall |
| :--- | ---: | ---: | ---: | ---: |
| old fixed default | 24 | 16,384 | **0% every request** | 319.1 s |
| `--cache-ram 12GiB` | 119 | 79,872 | 73% → 86% | 133.2 s |
| current default | 198 | 135,168 (100%) | 73% → 86% | 132.2 s |

- **An undersized arena caches nothing.** Publishing yields rather than
  evicts, so a worker that cannot hold its sessions' retention points
  publishes nothing. The default is derived from the serving configuration.
- **The ~85% plateau is the retention quantum** (43,008 of 49,879 tokens is
  21 × 2048). Against the reusable prefix, reuse is 97.1% → 98.4%; the
  remaining 552–692 tokens per turn (about `R/2`) need token-granular reuse
  (see WHY on llama.cpp's in-place slots).
- **A recurrent state per interval was most of the bill.** Those rows pinned
  one 62.8 MiB state beside every 40 MiB interval. The arena now keeps states
  only where a request resumes (WHY, "The snapshot arena…"), so the default
  row's coverage is 198 intervals and 24 states: 9.21 GiB by the arena's own
  arithmetic against the 19.88 GiB that row pinned. Measured at one budget
  instead of at full coverage, on a 31 GB single-card host (`--cache-ram
  6GiB`, three conversations growing 30,049 → 59,021 tokens over six turns,
  greedy, 48 tokens a turn, one process per arm):

  | arena at 6 GiB | per worker | coverage per slot | prefix reuse | wall |
  | :--- | :--- | ---: | :--- | ---: |
  | a state per interval | 59 snapshots | 38,912 | turns 1–2, then **0 from turn 3** | 303.2 s |
  | states where a request resumes | 115 intervals, 24 states | 77,824 | every turn, 28,672 → 51,200 | 123.8 s |

  Six conversations over three slots sharing a 12K-token opening, which both
  arenas cover, reuse the same 14,336 and 18,432 tokens on turns 1 and 2 in
  either (81.7 and 74.9 s; the difference is which first-turn requests
  happened to arrive after a neighbour had published).
- **Oversizing buys nothing.** `--cache-ram 64GiB` on three cards pinned
  63.86 GiB (106% of the context) and took 60 s to healthy against 34 s at
  19.88 GiB, with identical reuse. `RLIMIT_MEMLOCK` (15.72 GiB) does not bind;
  the NVIDIA driver pins outside it.

### What this cost to get right

Two driver-loop lock faults dominated. Before their fixes, four sessions on
one card got first tokens at 34, 71, 136 and 203 seconds, and three sessions at 64K were bimodal
at 1,734 or 826 tok/s (both in WHY). The scheduler's step sharing across
prefilling sessions is worth +3.0% at 16K and +3.4% at 64K, with worst-case
time to first token 3.5% lower.

## Correctness gates

Every throughput number here was taken with these green. A speedup that flips
a logit ranking or needs a loosened tolerance is a reject regardless of size.

| Gate | What it asserts |
| --- | --- |
| `forward_pass` golden | Reproduces llama.cpp's argmax token 25358 (`' Tokyo'`) and its logit ordering on the captured 19-token prompt |
| `batch_decode` | A sequence decodes **bit-identically** whether batched with others or run alone — `max_abs 0.000e0` on every full 248,320-logit row |
| `batch_prefill` | A 6,138-row flattened N=3 pass is bit-exact against three serial 2,046-row passes |
| `attention_differential` | Nine cases including a 128K window, at `GATE` 1e-5 for scalar paths and `MMA_GATE` (8 × binary16 half-ulp) for tensor-core paths |
| `moe_differential`, `gdn_*_differential`, `lm_head_differential` | Every kernel against its CPU reference, plus exact cross-kernel identity where two compiled kernels must agree |

`0.000e0` batch-vs-single is a **serving contract**, not a tolerance: a
sequence's output must not depend on which others are resident. A ~1e-5
reduction-order residual upstream was measured flipping expert selection
(top-8 routing) and spiking a layer's divergence 26×.

---

# WHY

Why the engine is shaped as it is: each entry is a mechanism that paid,
stated so it transfers to the next kernel.

## K2 integer projections: one contraction order across shapes

Weights are packed at upload; activations become sixteen-bit integer codes
with an fp32 scale per 32 values. Decode uses DP4A, prefill the int8 tensor
cores.

- **GEMV and GEMM agree bit for bit**, including incomplete tiles: integer
  dots are exact in any order, and group terms, windows and the ascending
  window sum are the same fp32 operations (`(t0+t2)+(t1+t3)` per 128-value
  window). This is a new contraction, not bit-equal to the old fp32
  projection; CPU differentials and model oracle gates cover it.
- **Formats.** Q4 stays nibbles; Q6 stays six bits (four low-nibble and two
  high-bit words per 32-value group, each aligned with an activation word).
  Records interleave each word across four rows. K2 has its own residency
  calculation; the Qwen constant would misreport free memory.
- **Decode reuse.** One 16-byte load gives a lane one word of four rows, and
  its activation codes serve all four; Q6 removes its bias of 32 with the
  quad's shared code sum. A lane per row had made L1 activation traffic about
  four times the weight traffic; reuse halved a 2560×4096 Q4 projection at one
  token.
- **Prefill.** One kernel for Q4 and Q6, dense and routed. Activations are
  quantized in fragment order; high and low code planes each take one m8n8k16
  pair, combined exactly as high×256+low in int32. Load offsets are fixed
  outside the window loop; recomputing them had been about a sixth of each
  window's instructions. Replacing the nibble-plane kernels raised cold Q4
  prefill about 40% at 512 tokens.
- **Magic-number int-to-float.** `I2F` issues at a quarter of the FP32 rate on
  sm_75. Accumulators seeded with the bit patterns of 1.5×2^31 and 1.5×2^23
  yield the float of 256h+l after one exact subtraction and one exact add.
  Splitting the conversions between pipes raised Q6 prefill about 2%.
- **Q6 de-phased staging.** Ablation at 2,048 tokens found no binding pipe
  (FP32 epilogue 16%, epilogue plus MMAs no more, window barriers 15%): the
  phases ran serially. Double-buffered activations (58,752 bytes of shared
  memory) let two token warps unpack the next window on opposite sides of
  their products, overlapping integer and tensor/FP32 work. Q4 loses with
  this arrangement (WHY NOT).
- **Shared quantization.** An unchanged input is quantized once per workspace
  generation, graph capture included. FFN-down quantizes `silu(gate)·up`
  inside the quantizer, so SwiGLU is never stored or launched. Routed and
  shared-expert gate/up share one quantization, and one pass adds routed,
  shared and residual with the separate launches' rounding.
- **Grouped q/gate/k.** One prefill grid: 72 row blocks per token tile fill
  the 72 SMs, where 32, 32 and 8 each ended on a partial wave.
- **Routing.** Count, prefix and an order-preserving gather run on device into
  runs padded to 64, in buffers and grids fixed at construction. Sigmoid ties
  go to the lowest expert id; combining follows route order.
- **Attention.** Prefill keeps fp32 query and softmax-weight residuals around
  half operands and stages 32 keys per barrier pair for two 16-query tiles,
  so each K/V element serves 32 queries; one key octet for 16 queries had cost
  about 6% of cold Q4 prefill at 2,048 tokens. Decode uses compensated
  tensor-core attention with 32 fixed splits from 512 visible keys.

`bench_k2` times real tensors with CUDA events; kernel timing does not
establish serving throughput ([Current standing](#current-standing)).

## Rust kernel authoring can keep the existing launcher

The layer ops are moving to Rust a kernel at a time: cuda-oxide PTX behind
the existing cudarc ABI, allocations and graph capture. A port launches once
it is bit-identical to its CUDA C++ original and costs the model nothing
measurable; it does not have to be faster
([DEVELOPMENT.md](DEVELOPMENT.md#rust-cuda-kernels)). Every layer op launches
from Rust, with the small MoE, Gated DeltaNet, K2, sampling, embedding,
vision and decision kernels listed at `RUST_KERNELS_PTX`; the GEMVs, GEMMs,
flash attention and the chunked Gated DeltaNet scan are CUDA C++. No kernel
exists in both languages. Toolchain pin:
[TOOLCHAIN.md](TOOLCHAIN.md), [`device-kernels`](../device-kernels).
The dense model and three-card serving were not measured.

Kernel tables: twelve alternating CUDA-event pairs on GPU 0 (two processes of
six), order reversed on odd pairs, 100 graph-captured launches per interval;
small shapes are cache-hot. Model table: three rounds of prebuilt processes on
GPU 0, only the switch different, order rotated each round, box quiet; cells
are round 0 / 1 / 2. Register counts are offline CUDA 12.8
`ptxas -arch=sm_75`, not the driver's JIT.

Every kernel that launches from Rust (84 entry points) against the all-C++
build, Qwen3.6:

| N=3 | CUDA C++ tok/s | Rust kernels tok/s |
| --- | --- | --- |
| Decode at 2,048 per sequence, 64 steps after 4 warmup | 218.8 / 219.0 / 211.1 | 220.1 / 220.2 / 219.8 |
| Decode at 32,768 per sequence, 64 steps after 4 warmup | 165.5 / 165.7 / 165.7 | 166.5 / 165.7 / 166.1 |
| Prefill, one 2,048-token pass, 5 timed repetitions | 3662.25 / 3651.73 / 3652.16 | 3659.99 / 3662.05 / 3656.85 |

The 211.1 is one stalled step (p50 13.69 ms against a 14.21 ms mean, latency
sd 4.28 ms), not a slower build. Decode at 2K is 0.6% higher from Rust in the
two clean rounds; at 32K it is between level and 0.6% higher. Prefill is
inside its within-process standard deviation (3.09-24.33 tok/s C++,
9.64-20.64 Rust). The moves are for one source language, not for speed. The
dense model, the vision tower, the decision head and K2 are covered at kernel
level only.

**The compiler revision does not move these numbers.** PTX from cuda-oxide
0.2.1 (`26754ae5`) and 0.4.0 (`f35d6ccc`) for the same Rust source differs by
three instructions in the two normalization kernels and four registers in
standalone RoPE (38 → 42); the other seven register counts are identical.
Residual add, new against old artifact, is within ±2.5% at cache-hot sizes
and ±0.3% at a million elements and above; the model-level rounds are in
"Rejected on measurement". The newer compiler's loop unrolling leaves these
grid-stride loops as they were.

Residual add: NVRTC unrolls the grid-stride loop and cuda-oxide does not
(36 against 16 registers, no spills). The port is bit-exact, including signed
zero, subnormals, in-place aliases and graph replay. Only 40 standalone
residuals run per step.

| Elements | NVRTC us/launch, min–max | Rust us/launch, min–max |
| ---: | ---: | ---: |
| 2,048 | 1.258–1.309 | 1.092–1.159 |
| 6,144 | 1.268–1.297 | 1.116–1.216 |
| 1,048,576 | 23.749–23.844 | 23.655–23.716 |
| 8,388,608 | 183.238–184.618 | 179.962–180.203 |

### Activation ports

`swiglu_mul` and `sigmoid_gate_mul` pass the existing CPU oracles: max-abs
**2.861e-6** (SwiGLU, a million elements) and **4.768e-7** (sigmoid, 262,144),
cosine **1.000000000**. The 19-token, 40-block golden selects token **25358**.
22 and 26 registers, no spills; 256-thread grid capped at 1,024 blocks.

| Kernel / shape | Elements | NVRTC us/launch, min–max | Rust us/launch, min–max |
| --- | ---: | ---: | ---: |
| SwiGLU | 12,288 | 1.572–1.597 | 1.380–1.454 |
| SwiGLU | 262,145 | 4.183–4.260 | 3.260–3.295 |
| SwiGLU | 8,388,608 | 181.903–182.047 | 186.121–186.628 |
| Sigmoid, elementwise | 12,288 | 1.586–1.618 | 1.441–1.475 |
| Sigmoid, elementwise | 262,145 | 4.254–4.280 | 3.468–3.502 |
| Sigmoid, elementwise | 8,388,608 | 247.869–254.075 | 250.266–252.558 |
| Sigmoid, per row, width 2,048 | 12,288 | 1.659–1.705 | 1.651–1.733 |
| Sigmoid, per row, width 2,048 | 262,145 | 4.644–4.692 | 4.409–4.444 |
| Sigmoid, per row, width 2,048 | 8,388,608 | 133.221–133.570 | 142.771–144.146 |

SwiGLU is fused in the model, so only the standalone attention sigmoid gates
change. Large standalone SwiGLU (**2.2–2.5%**) and broadcast sigmoid
(**6.6–7.4%**) regress.

### Rust normalization and rotary kernels need separate kernel and model gates

Standalone softplus, SwiGLU and layer-ops RoPE are API ports, not production
hot paths; fused batched-decode rotary/append and multimodal IMRoPE remain
CUDA C++.

RMSNorm, both fused RMSNorm/SwiGLU forms and the four convolution kernels are
transcriptions that matched the CUDA C++ originals bit for bit before those
were deleted: the reduction is `block_reduce_sum` operation for operation,
and the convolution rounds each product before adding it. Twelve alternating
pairs on GPU 0 through the model's launchers, the last measurement with both
arms in the tree; 2,048 rows, 65,536 × 128 and 32,768 × 256 are a
2,048-token chunk, and the convolution is 6,144 channels by 4 taps:

| Kernel | Shape | NVRTC us/launch, min–max | Rust us/launch, min–max | Rust throughput per pair |
| --- | ---: | ---: | ---: | ---: |
| RMSNorm | 3 × 2,048 | 2.683–2.855 | 2.702–2.878 | −1.4% to 0.0% |
| RMSNorm | 96 × 128 | 1.925–1.966 | 1.924–1.945 | −1.0% to +1.8% |
| RMSNorm | 48 × 256 | 2.215–2.262 | 2.238–2.580 | −13.5% to 0.0% |
| RMSNorm | 2,048 × 2,048 | 65.926–66.273 | 66.149–66.516 | −0.5% to −0.3% |
| RMSNorm | 65,536 × 128 | 132.730–134.911 | 135.148–137.834 | −3.4% to −1.7% |
| RMSNorm | 32,768 × 256 | 133.161–136.829 | 136.456–139.244 | −2.7% to −1.4% |
| RMSNorm/SwiGLU | 3 × 2,048 | 2.826–2.939 | 3.076–3.195 | −8.6% to −7.6% |
| RMSNorm/SwiGLU | 96 × 128 | 2.100–2.130 | 2.212–2.232 | −5.5% to −4.0% |
| RMSNorm/SwiGLU | 48 × 256 | 2.273–2.444 | 2.437–2.591 | −6.7% to −5.3% |
| RMSNorm/SwiGLU | 2,048 × 2,048 | 123.617–123.884 | 125.291–125.428 | −1.4% to −1.1% |
| RMSNorm/SwiGLU | 65,536 × 128 | 242.545–242.975 | 243.343–243.643 | −0.3% to −0.2% |
| RMSNorm/SwiGLU | 32,768 × 256 | 242.836–243.547 | 243.582–244.120 | −0.3% to −0.2% |
| RMSNorm/SwiGLU to int8 | 96 × 128 | 2.220–2.277 | 2.253–2.363 | −4.7% to +0.1% |
| RMSNorm/SwiGLU to int8 | 48 × 256 | 2.437–2.471 | 2.437–2.460 | −0.1% to +0.9% |
| RMSNorm/SwiGLU to int8 | 65,536 × 128 | 194.568–217.794 | 197.412–218.908 | −10.4% to +10.0% |
| RMSNorm/SwiGLU to int8 | 32,768 × 256 | 197.796–212.250 | 196.308–221.092 | −8.6% to +0.8% |
| Convolution, one token | 6,144 | 1.845–2.597 | 1.536–2.152 | +18.1% to +24.1% |
| Convolution, three sequences | 3 × 6,144 | 2.694–2.867 | 2.561–2.724 | +4.5% to +5.8% |
| Convolution, prefill | 2,048 × 6,144 | 294.892–302.413 | 296.887–304.777 | −1.9% to −0.4% |
| Cache advance after one token | 6,144 | 1.529–2.092 | 1.497–2.108 | −0.9% to +3.4% |
| Cache advance after prefill | 6,144 | 1.964–2.027 | 1.992–2.077 | −5.3% to −0.5% |

Wide min–max ranges with a narrow per-pair column are level shifts between
the two processes. The int8 prefill rows are noisy in both arms. The ports
are not faster: the fused fp32 form gives up 0.1–0.25 us a launch at decode
sizes and plain RMSNorm 1.4–3.4% at the head-width prefill shapes. The
one-token convolution gains because its cache shift needs no staging array.
The attention query/gate split and row positions are data movers and were not
timed alone.

Production `attn_rope_partial_neox` already reuses frequencies across 16
tokens. Its Rust port keeps that and, in grids of at most 72 blocks (the SM
count), puts idle rotary threads on alternate tokens at 8-token reuse; larger
grids keep 16-token reuse, since duplicated frequency work loses on query
prefill. Angles stay double precision. Timing used frequency base 10,000,000,
positions from 2,048, width 256 with 64 rotated dimensions:

| RoPE API | Tokens × heads | NVRTC us/launch, min–max | Rust us/launch, min–max |
| --- | ---: | ---: | ---: |
| Standalone | 3 × 16 | 7.122–7.161 | 6.615–6.715 |
| Standalone | 3 × 2 | 7.075–7.118 | 6.578–6.615 |
| Standalone | 512 × 16 | 329.605–330.035 | 182.602–183.627 |
| Standalone | 512 × 2 | 44.073–44.524 | 24.699–24.838 |
| Standalone | 1,536 × 16 | 975.708–976.082 | 530.409–531.049 |
| Standalone | 1,536 × 2 | 133.273–134.205 | 69.448–70.594 |
| Production tiled | 3 × 16 | 6.846–6.881 | 6.325–6.356 |
| Production tiled | 3 × 2 | 6.861–6.900 | 6.308–6.350 |
| Production tiled | 512 × 16 | 67.836–68.032 | 68.362–68.457 |
| Production tiled | 512 × 2 | 19.757–19.943 | 13.128–13.165 |
| Production tiled | 1,536 × 16 | 213.198–215.337 | 212.992–215.812 |
| Production tiled | 1,536 × 2 | 27.464–27.937 | 26.765–26.891 |

Production key RoPE at 512 tokens gained **50.3–51.5%** (about **6.7 us** per
call) while query RoPE was **0.6–0.9% slower**; at 1,536 tokens key gained
**2.4–3.9%** and query moved **−0.7% to +0.7%**. The three-token cases gained
**8.0–9.0%**, but batched decode uses the fused rotary/append path.

Softplus keeps libdevice exp/log and the `x > 20` guard; it is not on the
production GDN gate path:

| Softplus elements | NVRTC us/launch, min–max | Rust us/launch, min–max |
| ---: | ---: | ---: |
| 96 | 1.310–1.478 | 1.136–1.167 |
| 49,152 | 1.603–1.653 | 1.396–1.428 |
| 8,388,608 | 128.328–129.497 | 126.150–126.465 |

## Compile-time formats free registers that ptxas then spends

A runtime format argument in a `__forceinline__` MoE prologue emitted every
arm at all nine call sites; that is why three community formats cost 5.05%
(WHY NOT). The format is now a template parameter, `dequant_tile_ct<Q>`, and
removing the branch *raised* register counts, because ptxas spends freed
budget on unrolling and loads in flight:

    moe_expert_ffn        80 -> 96 registers   24 -> 16 warps/SM
    moe_expert_ffn_gemv   44 -> 59             40 -> 32 (both cap at 32)
    moe_shared_ffn_gemv   42 -> 57             40 -> 32 (both cap at 32)
    moe_shared_ffn_gemv_t3  64 -> 66           32 -> 24

**64 registers per thread is sm_75's full-occupancy budget at any block
size**, so only `moe_expert_ffn` and `_t3` lost blocks.
`__launch_bounds__(GEMM_THREADS_CU, N)` at 3 and 4 blocks per SM recovered
both with **zero spill stores and zero spill loads**; module compile went
3.13 s -> 3.82 s. `bench_decode_batch 2048 32`, GPU 0, three interleaved pairs
(middle reversed), against the preceding commit, not llama.cpp:

    N=1   +6.98%  +2.86%  +6.92%   (worst +2.86%)
    N=2   +1.58%  +1.46%  +0.98%   (worst +0.98%)
    N=3   +1.36%  +1.51%  +1.21%   (worst +1.21%)

N=1 spreads widely; read it as +2.9%, the base-first pair, as
first-runner-wins predicts. `__launch_bounds__(T, 1)` is not a
no-op: it relaxes ptxas's heuristic and made `_t4` and `_t8` worse. A
register count means nothing until converted to blocks per SM (granularity 8
on Turing, then the warp ceiling).

## Arithmetic: prefill belongs on the tensor cores

On this card `mma.m16n8k8` fp32-accumulate measured **97.6 TFLOP/s** and
`mma.m8n8k16` s8→s32 **~198 TOP/s**, against fp32 FMA's 16.3 TFLOP/s;
llama.cpp's int8 `mmq` runs a 512-token pass at ~61% of fp32 peak, and a
perfectly tiled fp32 engine lands ~3.9× behind. Quantized weights reach the
tensor cores one of two ways, chosen by VRAM:

- **Repack** into split quant/scale arrays (dense projections, shared
  expert): 27 TOP/s against 2.1 TOP/s assembling operands from GGUF Q8_0's
  34-byte blocks, which never word-align a fragment.
- **Stage through shared memory** (routed experts: 10.7 G weights, no room
  for a second copy).

The integer gate is per tensor. A layer-wide `weights.formats.all_q8_0()`
sent Qwen3.8-27B's whole attention block to fp32 GEMV, because `UD-Q8_K_XL`
stores `attn_q`/`attn_k`/`attn_v` as bf16 (requantizing the file to Q8_0 was
**2.05× and 2.12×** prefill at N=1 and N=3). Per tensor, `attn_output`
qualifies on `qwen35`: **+13.7%** prefill (316.0 → 359.3 tok/s, won 3/3), at
**+0.50 GiB** resident and an *unexplained* **−0.5%** dense N=3 decode
(43.87 → 43.63 tok/s; decode launches are unchanged). On `qwen35moe` the
predicates coincide (prefill 2452.4 → 2446.3, spreads overlap; peak VRAM
byte-identical). `LLMCUDA_ATTN_INT8_ALL_OR_NOTHING=1` restores the old one.

Prefill attention is on them too, and its block is as wide as a KV head's
query heads: one warp a head, all of them reading one staged K/V tile. Eight
heads a KV head (`qwen35moe`, 16 over 2) is a 256-thread block; four at
head_dim 256 (Qwen3.5-9B and Clef, 16 over 4) is the same kernel body in a
128-thread block, each thread staging two key requests and two value columns
a tile. Before that block existed a four-head geometry fell through to the
fp32 FMA kernel, at about 2.4 TFLOP/s on the causal half against the
tensor-core kernel's ~22, and attention was 24% of a 3,350-token Clef pass.
Qwen3.8-27B's six heads a KV head still take the fp32 kernel.

## Arithmetic: on dense projections, fp16 tensor cores beat integer ones

On the dense model's shapes the int8 split path (`mma_q8_0_proj_split`)
reaches **~44 TOP/s**, 22% of its peak; cuBLASLt fp16 sustains **62–83
TFLOP/s**. The per-32 weight and activation scales sit inside the
contraction, so every 8×8 accumulator is rescaled after every two `m8n8k16`,
on the MMAs' issue slots. `hgemm` dequantizes each staged weight tile to fp16
once in shared memory, reuses it across the tile's tokens, and accumulates
the whole K in fp32: 50–58 TFLOP/s at the 27B's 512-token shapes, the rest
being load latency.

Activations keep fp16's 11-bit significand; each Q8_0 weight rounds once
(2^-11 relative, against an int8 code's up to 1/254 of its block max).
Last-token logits on one 512-token prompt against llama.cpp, which rounds
activations to int8:

| file | path | max-abs | 1 − cos | argmax, top-10 |
| :--- | :--- | ---: | ---: | :--- |
| UD-Q8_K_XL | fp16 | 0.2399 | 8.69e-5 | agree |
| UD-Q8_K_XL | int8 | 0.2461 | 7.29e-5 | agree |
| Q8_0 | fp16 | 0.3080 | 1.26e-4 | agree |
| Q8_0 | int8 | 0.2669 | 1.00e-4 | agree |

Neither is uniformly nearer; `tests/hgemm_differential.rs` holds the kernel
to its own rounding contract in f64. bf16 converts exactly after a per-tensor
power-of-two shift (`bf16_half_exponent`), for all but **12 of 2.57e9**
values on `UD-Q8_K_XL`, each under 1e-12 off. `bench_forward` in-process A/B
(`LLMCUDA_BENCH_AB=LLMCUDA_HALF_GEMM`), six alternating pairs, GPU 1:

| file | tokens | int8 path | fp16 path | pairs |
| :--- | ---: | ---: | ---: | :--- |
| UD-Q8_K_XL | 512 | 365.1 | **849.1** | 2.31–2.34× |
| UD-Q8_K_XL | 1,536 | 359.4 | **817.8** | 2.27–2.29× |
| Q8_0 | 512 | 653.2 | **839.9** | 1.28–1.29× |
| Q8_0 | 1,536 | 649.8 | **817.9** | 1.26× |

The shipped file gains most because three projections had no tensor-core
path. `qwen35moe` keeps int8 by default. There, `LLMCUDA_HALF_GEMM=1` is
faster in every pair and no nearer or further from llama.cpp in any uniform
way, so the default has not moved. Same A/B, six alternating pairs a row,
GPU 0, one sequence of real English text, `UD-Q6_K_XL`; the last-token logits
of each path are scored against llama.cpp `ae6a7ad2c` on the same ids:

| tokens | int8 tok/s | fp16 tok/s | pairs | int8 1 − cos | fp16 1 − cos | int8 max-abs | fp16 max-abs |
| ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 512 | 2,556.0 | **2,646.6** | 1.006–1.057× | 1.69e-3 | 1.53e-3 | 1.279 | 0.805 |
| 2,048 | 3,669.5 | **3,830.0** | 1.036–1.051× | 8.90e-4 | 1.70e-3 | 0.615 | 0.987 |

Both paths share 9 of llama.cpp's top 10 tokens in both rows. At 2,048 both
agree with its argmax; at 512 both pick the same other token, which llama.cpp
puts 0.038 logits behind its own. Two prompts are a smoke check, not a gate:
nothing here measures generated-text quality, and N=3 and deeper contexts are
unmeasured on the fp16 path.

**The remaining gap to the library is the weight's form, and closing it is
opt-in.** `hgemm` reads split int8 and rebuilds each staged tile's fp16, which
holds it to 55–62 TFLOP/s on Clef's shapes; cuBLASLt over fp16 weights that
are already resident runs the same contraction at 62–100 (`bench_hgemm`,
fp16 in, fp32 out, an fp32 accumulation). `LLMCUDA_LT_GEMM=1` keeps an fp16
copy of every Q8_0 projection weight, made by the conversion `hgemm` stages
with so both paths contract one set of values, and routes the prefill
projections through cuBLASLt. On Clef-Flash, served, three alternating
server pairs against llama-server, GPU 0:

| set | conc. | default | `LLMCUDA_LT_GEMM=1` | llama-server |
| :--- | ---: | ---: | ---: | ---: |
| short, 16 × 830–1,190 tokens | 1 | 2,809–2,819 | **3,700–3,724** | 2,459–2,463 |
| short | 4 | 2,824–2,833 | **3,739–3,752** | 2,491–2,493 |
| long, 8 × 2,968–3,632 tokens | 1 | 3,083–3,089 | **3,849–3,891** | 2,430 |
| long | 4 | 3,094–3,100 | **3,887–3,893** | 2,446–2,447 |

It is not the default because of what it costs. The card holds **29.4 GiB
against 16.1** after the sets have run, the fp16 copies beside the int8 the
narrow paths still read. The copies are made on a weight's first contraction,
so the first pass allocates, which design rule 6 forbids on a hot path. And
the summation order is cuBLASLt's, chosen per shape: answers moved by at most
**4e-4** against the default path and stayed as far from llama-server as
before, but a row is not promised bit-identical across batch widths. Its
throughput is also uneven in the token count: the 12,288 → 4,096 down
projection runs at 49–54 TFLOP/s for 2,900–3,350 tokens and 89–100 around
them, and capping the tokens of a call (`LLMCUDA_LT_GEMM_CHUNK`) moved that
hole rather than closing it (3,350 tokens: 3,764 tok/s whole, 4,158 capped at
1,200; 2,600 tokens: 4,107 whole, 3,840 capped). Only measured on Clef.

## Memory: find the index the operand does not depend on

About half of every large win was a grid re-reading bytes its operand does
not depend on:

- The GDN projection read its weights once per token, 512× at prefill width.
- `gdn_chunk_inter` re-read the recurrent state per token.
- The MoE router loaded 2.1 GB per layer to cover 6 MB.
- The MoE combine split each token's row over eight blocks and every one recomputed the shared expert's gate: 400 MB a layer of repeat reads at 6,138 tokens. From 288 tokens one block walks the row. Bit-identical, and 1.012–1.025× in every one of eighteen `bench_forward` pairs at 512, 2,048 and 6,138 tokens (`LLMCUDA_BENCH_AB=LLMCUDA_COMBINE_ROW`).
- A GDN layer walked its convolved q/k/v stream three times, as the convolution, the SiLU with the split and the q/k normalization: 201 MB read three times and written four at 6,138 tokens, two of the copies for a trace alone. `gdn_scan_prelude` is one launch that writes only what the scan reads. Bit-identical; 1.013–1.029× in twelve pairs at 2,048 and 6,138 tokens (`LLMCUDA_BENCH_AB=LLMCUDA_GDN_PRELUDE`).
- The GDN output norm wrote `final_output` as floats for the quantizer to read back. Its 128-wide row is four of the quantizer's 32-element blocks, a warp each, so the norm rounds in place and the floats are never stored (`rms_norm_swiglu_q8_rows`). Same quants and scales; 1.003–1.013× in twelve pairs (`LLMCUDA_GDN_TAIL`).
- The decode attention combine took `exp(m - max)` for each of 96 splits in every one of a head's 256 threads, though the factor depends on the head alone. One thread a split takes it and the block reads it from shared memory; each thread still fuses its sums in ascending split order. Bit-identical, and 11.3–11.5 → 5.9–6.2 us a launch in the model, 30 launches a step (nsys on `bench_decode_batch 2048 64` at N=3, three alternating runs a side; throughput not measured unprofiled).
- Prefill attention gridded on 16 query heads re-streamed 2 KV heads' K/V;
  gridding on the KV head cut traffic 4–8×.
- The GDN scan gives a warp four value columns sharing q/k, decay and beta.

A token tile amortizes the weight, a row band the activation; the optimum is
interior, not at the biggest tile.

## Prefill attention: keep softmax values in their owning warp

`Q K^T` scores already have the fragment layout `P V` consumes, so each query
head's warp keeps scores, probabilities, maxima and normalizers in registers
with no shared-memory handoff. Even and odd key subsequences reduce separately
before a quad-leader broadcast, preserving the old addition tree. The score
product rounds explicitly and the normalizer uses explicit FMA, because
relying on contraction changed a model ranking (WHY NOT). 255 registers, 8,320
dynamic shared bytes, one block per SM. Gain: the
[full-model prefill pairs](OPTIMIZATION_CAMPAIGN.md#full-model-prefill-pairs).

## GDN input normalization: consume the row before leaving the block

At decode widths one block per head computes the input norm and feeds the
alpha/beta projection from shared memory; head zero also writes the
normalized row for the other projections. Accumulation order and the gate's
FMA/XOR tree are preserved, so outputs are bit-identical to the separate
kernels. It duplicates statistics per head, so it is selected only for the
2,048-wide, 32-head F32 geometry at N≤3 (57 registers, no spills). The
[model pairs](OPTIMIZATION_CAMPAIGN.md#normalization-full-model-pairs) show a
small decode gain, smaller than the isolated kernel's.

## Residency: one copy per projection, in its reader's form

The arena held the file's layout of every GDN and attention projection, which
nothing read (GDN reads its split int8 repack, attention its own copies). The
load filter `arena_holds_entry` keeps attention projections out in every
format and Q8_0 GDN projections out, repacking those from a transient upload
one tensor at a time (build peak one 83 MiB tensor above steady state). The
golden caught one width (single sequence, 2..63 tokens) still reading the
stored layout. `bench_forward`, 512 tokens, three prompts, driver accounting:

| file | arena | peak VRAM |
| :--- | ---: | ---: |
| `Qwen3.8-27B-UD-Q8_K_XL` | 11.822 → 3.658 GiB | 39.387 → **31.262 GiB** |
| `Qwen3.6-35B-A3B-UD-Q6_K_XL` | 2.291 → 1.025 GiB | 33.479 → **32.229 GiB** |

Kernels read the same bytes, so throughput was not measured.

## Residency: a transient must not share the pool with what stays

cudarc allocates from the device's stream-ordered pool. K2's projection upload
copied each tensor raw, repacked it into a wider record, and freed the copy:
every free left a hole between resident weights that the next, larger record
could not reuse and `cuMemPoolTrimTo` could not return, because each hole
shared a chunk with live data. The pool held 34.81 GiB to serve 32.00 GiB on
Q6_K. Taking the transient from `cuMemAlloc` instead (`with_unpooled_upload`)
returns it to the driver on free. One idle card after load, nvidia-smi:

| file | before | after |
| :--- | ---: | ---: |
| K2 Q6_K | 35,868 MiB | **32,988 MiB** |
| K2 Q4_K_M | 27,292 MiB | **25,244 MiB** |

Read VRAM as the pool's `RESERVED_MEM_CURRENT` against `USED_MEM_CURRENT`
before reading code; nvidia-smi cannot tell fragmentation from allocation.
The Qwen3.8-27B int8 repack and the attention int8 repack upload the same
way and have not been measured.

## Residency: a shape nothing runs is still resident

A pass never straddles a retention boundary, so outside a decision model no
prefill pass is wider than the retention interval (2048). The default
`--prefill-chunk 4096` still built a 4096-token pass at startup that nothing
chose: on K2 Q6_K its activation scratch was 2.20 GiB, by the pool's counters
around `Forward::build`. The runtime now builds its prefill shape at the
narrower of the two, which took 2,276 MiB off an idle card on either K2 quant
and 1,414 MiB on Qwen3.6. K2 also stopped allocating four gated-attention buffers
its mixer never reads, 136 MiB at 2048 tokens.

K2 keeps its input embedding in pinned host memory mapped into the device
(`forward::host_holds`): a step gathers one row per token across PCIe, and
the arena loses 0.49 GiB (Q6_K) or 0.34 GiB (Q4_K_M). A decode step pays one
round trip, about 20 us: within ±0.2% on K2's 14.6 ms Q6_K step over three
pairs, but Qwen3.6 lost 0.2–0.4% at N=1 and 0.3% at N=3 in every pair, so
its table stays on the card (WHY NOT).

One idle card after load at default flags, nvidia-smi, these two changes with
K2's narrower Q4_K records (Layout, below):

| file | before | after |
| :--- | ---: | ---: |
| K2 Q4_K_M | 27,488 MiB | **23,292 MiB** |
| K2 Q6_K | 35,264 MiB | **32,316 MiB** |
| Qwen3.6-35B-A3B Q6_K_XL | 34,670 MiB | **33,256 MiB** |

## The instruction-count bug that looks like a bandwidth bug

Turing issues **4 load/store operations per SM per clock against 64 FMAs**, so
a kernel at one memory instruction per multiply-add runs at a sixteenth of the
arithmetic pipe at any L2 hit rate. Flash attention, the GDN state update and
solve, and the alpha/beta gates all looked bandwidth-bound; attention reached
2 TB/s effective and was still 16× off. A register tile fixed all four and
left them **bit-identical**, because it reassociates nothing.

Two later cases of the same bug, both bit-identical fixes:

- The first fused GDN prelude gave every (head, token) its own block, which
  re-loads the convolution's four-tap window and its weights for every
  output: 25 loads and stores an element, 1.5 ms a layer where the bytes are
  worth 0.7. Eight tokens a block, each thread sliding its channel's window
  through registers, is one new activation a token and the weights once a
  tile: 1.05 ms. Sixteen tokens a block measured slower than eight
  (5.87 against 5.67 ms with the scan).
- The MoE dispatch scatter ranked an expert's tokens with a block-wide prefix
  scan a 256-entry tile: nineteen barriers a tile, 192 tiles at 6,138 tokens,
  in each of 256 blocks, 0.30 ms a layer for a 49K-entry table. A warp ballot
  ranks 32 entries in lane order and a popcount carries the total, so the
  block needs one barrier. The table is the same table (exact against the
  reference at 37 and at 1,543 live tokens), and the pass is 0.997–1.011×,
  mean 1.006×, over twelve pairs.

## Layout: banks and sectors

- **A shared stride that is a multiple of 32 words is an 8-way bank
  conflict.** The MoE tensor-core kernels moved activation staging from
  128-byte to 144-byte rows (36 words, `36 mod 32 = 4`): **+13% of prefill**.
- **Q6_K's 210-byte superblock is padded to 224 on the device**, aligning
  fields for wide loads and superblocks on sectors (212 aligns only the
  loads). It costs 6.7% more sector traffic on two tensors, a trade prefill
  can afford and decode cannot.
- **K2's records are whole words, and Q6_K's are whole lines.** Q4_K records
  dropped the per-group code sums only the 8-bit activation experiment read:
  148 bytes per 256 values and row instead of 160, 1,408 MiB less on an idle
  Q4_K_M card and 2.5–2.7% faster decode at 2K. Q6_K's 224 is not slack: four interleaved rows make 896
  bytes, seven 128-byte lines, and the prefill tile's 384-byte windows land
  on three lines each. At 212 or 216 they straddle a fourth (WHY NOT).
- **Q8_0 puts a row's quants at byte `b * 34 + 2`**: fifteen warp reads in
  sixteen straddle a 32-byte sector, discarding half of every fetch. The split
  repack fixes it; reading in place, two aligned 16-bit loads recover four
  signed bytes.
- **The split repack's scale width is traffic, not precision.** fp32 scales
  cost 1.125 bytes per element against the file's 1.0625, though a Q8_0 scale
  is an fp16; on `qwen35`'s dense FFN that was **1.01 GiB of every decoded
  token**. Keeping the fp16 bits is worth 4.2% of the dense FFN block at one
  token and 1.4 GiB of resident VRAM.

`cuobjdump -sass` counting `LDG.E.128` against scalar `LDG.E` shows whether a
runtime-derived stride or a per-element predicate blocked vectorisation.

## Decode is a GEMV, so a GEMM's machinery is overhead

At one token each weight is read once, so activation staging and barriers are pure cost. The step is launch-latency-bound: added stream work (events, graph nodes) loses at N=1 whatever it overlaps.

- **Skip the all-padding tile pass.** A `bm == 0` early-continue: **+21% at N=3**.
- **Route pairs directly at small widths.** At N=3, 24 token/expert pairs land on 23.26 distinct experts in expectation. A fixed grid over `max_tokens * top_k`, gated by the device-side `valid_tokens` scalar, beats bucketing and skips both dispatch-table launches.
- **Give every prefill-widened tile a one-unit sibling.** `TT` 8 at one token wastes 7/8 of its work, hence `_t1` and `_t3`. Halving the router's expert tile `ET` was worth nothing measurable (WHY NOT).
- **Select the kernel by width, not residency.** Qwen3.8-27B's dense FFN as a GEMM at one token cost 109.0 ms against a GEMV's 63.5 on identical weight traffic.
- **Merge small launches into one grid, not onto side streams** (side streams lost at N=1 or were flat; WHY NOT). A `blockIdx` seam runs each body unchanged and bit-identical in one grid, paying the launch floor once. Each merge below: three interleaved pairs at 2K on GPU 1, middle pair reversed, against the one before it.

`gdn_proj_split_pair_*` puts the GDN `qkv` and `gate` projections (1.78 and 0.89 waves alone) in one grid of 2.67; baseline arm flat:

| width | pair 1 | pair 2 | pair 3 |
| :--- | ---: | ---: | ---: |
| N=3 | 210.3 → 213.4 | 210.1 → 213.7 | 210.6 → 212.9 |
| N=1 | 109.3 → 111.1 | 108.9 → 111.3 | 109.3 → 111.7 |

**+1.1–1.7% at N=3 and +1.6–2.2% at N=1.** The second pointer set cost registers (one-token tile 80 → 96) until `__launch_bounds__(128, 6)` restored 80 without spill. The bounds that would help `t8` and `t16` spill, so those stay unbounded; check every tile of a family.

`moe_fused_{ffn,down}_*` run the shared expert in `blockIdx.y` slots past the routed grid; baseline arm drifting −0.5%:

| width | pair 1 | pair 2 | pair 3 |
| :--- | ---: | ---: | ---: |
| N=3 | 213.6 → 216.8 | 212.7 → 214.9 | 212.6 → 216.0 |
| N=1 | 111.9 → 114.7 | 111.1 → 114.2 | 111.2 → 113.9 |

**+1.0–1.6% at N=3 and +2.4–2.8% at N=1**; 80 fewer launches per step at N=1.

Three folds, each bit-identical with its differential: rope and KV append for every sequence in one launch per layer (`attn_decode_rope_append_batch`), the 256-expert dispatch prefix sum as a shuffle scan (`dispatch_token`), and GDN convolution, SiLU and q/k/v split in one launch (`gdn_conv_silu_split_step_batch`):

| width | pair 1 | pair 2 | pair 3 |
| :--- | ---: | ---: | ---: |
| N=3 | 216.5 → 217.4 | 215.0 → 218.0 | 213.5 → 217.0 |
| N=1 | 114.3 → 115.9 | 114.3 → 115.1 | 114.2 → 115.5 |

**+0.7–1.4% at N=1 and +0.4–1.6% at N=3**; the N=3 margin is inside the baseline arm's −1.4% drift and stands on the pairs. On the dense model the applicable merge and folds took `bench_decode_batch 2048 32` (`UD-Q8_K_XL`) from 17.8 → 18.0 tok/s at N=1 and 46.1 → 47.2 / 47.1 at N=3, two clean pairs. The remaining tail under ten microseconds is norms and gates between dependent projections; folding one into a producer's tail lost (WHY NOT, "The next layer's RMSNorm in the MoE combine kernel's tail").

## Parallelism: fill the wave, split the only axis decode has

Decode attention's `(1, q_heads)` grid was sixteen blocks on a 72-SM card. Flash-decoding (split keys across blocks, merge partial `(m, l, acc)`) was worth **114% at 8K depth**. Logical split count sets the numerics: 36 and 48 fail the deep-window 1e-5 gate at `2.28e-5`, 72 and 96 pass. Block count only schedules: at 96 splits, 48 blocks per call take two splits each and N=3's three calls fill all 288 resident block slots in one even wave. Per-sequence work on disjoint state forks onto side streams: 2–4%.

GDN kernels take `STEP_MAX_BATCH` state-pointer slots with `grid.z` picking the sequence, so one capturable launch advances every sequence bit-identically. The recurrent step went from 291 GB/s across three serial launches to **~583 GB/s (87% of streaming peak)**. One warp per state row, reducing with shuffles, replaced a block per row that ran at 44% of peak.

## Prefill: no GDN chunking, and wider passes

The chunked GDN form does **26% more arithmetic** at this geometry and pays only on tensor cores, which Turing lacks for fp32. Prefill runs an unchunked register-resident scan, as llama.cpp's `gated_delta_net_cuda` does: worth 4.5%.

The scan is a sequential walk with every warp resident, so a token costs what a warp issues for it, and the delta rule itself — four operations on each of a lane's sixteen state elements — was a third of that. The rest was reducing the warp's four columns across all 32 lanes one at a time, forty shuffles and forty adds a token, and an `expf` of the head's decay in every lane of the head's 32 warps. `gdn_scan_prefill_fold` exchanges two columns across each half of the warp and one across each quarter, so a column's total lands in eight lanes after six shuffles; those lanes compute the correction and four shuffles hand it round; the decay is taken once a (token, head). The same operations on the same operands, so outputs and states are **bit-identical**: 8.1 → 5.0 ms a layer with the normalization at three 2,046-token sequences (`bench_gdn_scan`), and in the model 3,325.8 → 3,517.4 tok/s at 2,048 tokens (1.055–1.060×) and 3,597.7 → 3,837.4 at 6,138 (1.058–1.078×), six pairs each (`LLMCUDA_BENCH_AB=LLMCUDA_GDN_SCAN_FOLD`). One sequence gains what three do: the scan is bound by instructions issued, not by resident warps.

Flattening the N=3 prompts into one pass wins only when it makes the pass wider than any one sequence, not at equal total ubatch: 6,138 rows at 2K, the whole 24,576-row prompt at 8K, 12,288 at 32K and above. This is the shape behind llama.cpp preferring `-ub 4096` over `-ub 2048`.

## A decision prompt is one pass, at its own width

A generated prompt runs as the largest prebuilt passes that fit, so pieces end where the prefix cache restores. A decision prompt (`clef`) is never resumed; decomposed that way, an 877-token prompt was eight passes, and the short Clef set ran 1,742 tokens/s against llama-server's 1,857. `Forward::run_prefix` runs a piece as the unpadded prefix of the narrowest prebuilt pass that holds it, bit-identical at and above the tensor-core tile (`tests/prefix_pass.rs`); narrower pieces are still decomposed.

Two decision-model defaults (Clef long set, three alternating pairs each, all the same sign):

- **The per-session slice is the prefill chunk**, since there are no snapshots to align to. A 2,048 slice → the chunk: 2,361 → 2,451 tokens/s at concurrency 1.
- **The step budget holds every slot's whole prompt**, since there are no decodes to protect. A 4,096 budget → whole prompts: 2,362 → 2,445 tokens/s at concurrency 4.

## Precision is a design constraint, not a tuning knob

Activations are fp32 end to end, every kernel gated against a CPU reference.

- **Decode `Q K^T` splits `Q`.** One fp16 rounding of `Q` for `m16n8k8` breaks the 1e-5 gate at `n_keys = 61`. Rows `g` and `g+8` carry `f16(q[g])` and `f16(q[g] - f32(q_hi[g]))`, so `D[g] + D[g+8]` is `Q K^T` at roughly `2^-22`. It costs 2× the tensor-core issue count, a permanent tax against llama.cpp's shape.
- **The router cannot reassociate at decode width, and has one fixed order of its own at prefill width.** A last-bit difference changes the top-8 of 256 experts. The decode and verify kernels reproduce the untiled index order exactly at every width, at a cost of 1.1%; a faster wrong version was caught by the golden test's error-growth guard. That order needs one accumulator per (expert, token, thread), which caps a block at 8 experts by 8 tokens and a byte of L2 traffic per multiply-add: 2.17–2.33 ms a layer at 6,138 tokens. From 1,024 tokens, where the routed experts are already on int8 arithmetic that decode does not share, the router is a tiled GEMM with one accumulator per logit: a single `fma` chain ascending over the hidden index, the same for every token at any width or tile position, and bit-identical to the host's `f32::mul_add` (`moe_differential`). It differs from the decode order by up to 2.1e-5 on logits of a few units. `bench_router`, ms a launch, three rotated rounds:

  | tokens | register-tiled | one warp, 32 experts | eight warps, all experts |
  | ---: | ---: | ---: | ---: |
  | 512 | **0.25** | 0.47 | 0.60 |
  | 1,024 | 0.35 | **0.34–0.36** | 0.46–0.48 |
  | 2,048 | 0.70–0.75 | **0.40–0.43** | 0.48–0.51 |
  | 4,096 | 1.51–1.65 | 0.64–0.71 | **0.54–0.55** |
  | 6,138 | 2.17–2.33 | 1.09–1.21 | **0.92–0.99** |
  | 8,192 | 3.14–3.43 | 1.30–1.40 | **0.99–1.03** |

  In the model (`bench_forward`, `LLMCUDA_BENCH_AB=LLMCUDA_ROUTER_WIDE`, one sequence, six alternating pairs): 3,258.8 → 3,336.7 tok/s at 2,048 tokens (1.017–1.028×) and 3,496.2 → 3,614.1 at 6,138 (1.030–1.037×). The two orders' last-token logits differ by 0.27 and 0.15 max-abs on the synthetic prompt with the argmax agreeing, which is a smoke check; the gate is `forward_pass` with `LLMCUDA_ROUTER_WIDE=force`, which passes on the 19-token golden. Staging the tiles contraction-major, each lane loading its own row sixteen bytes at a time, cost 0.55 ms of a 1.25 ms launch: 32 cache lines an instruction.

`exp2f` in the prefill softmax is an identity (`log2(e)` folded into the score scale), and was still held to the full gate.

## KV cache: q8_0 is capacity, not a default

`-ctk q8_0 -ctv q8_0` stores K2-Horizon's cache in llama.cpp's `block_q8_0` arithmetic, 1,088 bytes per 1,024-element row against 2,048: 192 KiB per token becomes 102, and the Q6_K preflight at `-c 405504` falls from 107.43 to 72.63 GiB. The writers are byte-exact against a port of `quantize_row_q8_0_ref`; the readers turn each code into exactly `f16(q·d)` and meet the 1e-5 gate against CPU attention over the stored values. What remains is the rounding itself. `kv_quality` teacher-forces 2,048 tokens of this repository's docs and compares every position's distribution with the f16 run; the floor is f16 again with 64 decode splits, which only reassociates the softmax:

| K2 | K / V | perplexity | KL vs f16, mean / p99 | top-1 agreement |
| :--- | :--- | ---: | ---: | ---: |
| Q4_K_M | f16 / f16 | 5.7454 | — | — |
| | floor | 5.7376 | 0.0017 / 0.018 | 98.68% |
| | q8_0 / q8_0 | 5.7364 | 0.0072 / 0.054 | 97.02% |
| | q8_0 / f16 | 5.7447 | 0.0063 / 0.050 | 96.88% |
| | f16 / q8_0 | 5.7520 | 0.0051 / 0.046 | 97.22% |
| Q6_K | f16 / f16 | 5.7411 | — | — |
| | floor | 5.7333 | 0.0013 / 0.017 | 98.78% |
| | q8_0 / q8_0 | 5.7364 | 0.0072 / 0.059 | 96.39% |

Perplexity moves less than the floor moves it; the distributions do not. KL is four to six times the floor and one position in thirty picks a different top token instead of one in eighty, with K and V each carrying most of it alone. Expect greedy output to leave f16's path sooner; this measures that it differs, not whether the different text is worse.

Speed is a trade by shape (K2 Q4_K_M, GPU 0, three alternating pairs each, every pair agreeing in sign):

| shape | f16 | q8_0 / q8_0 | pair deltas |
| :--- | ---: | ---: | :--- |
| decode, 2K, N=1 | 81.0 | 81.0 | ±0.1% |
| decode, 2K, N=3 | 141.0 | 149.9 | +5.9 / +6.5 / +6.6% |
| decode, 32K, N=1 | 42.9 | 41.6 | −3.7 / −3.0 / −2.8% |
| decode, 32K, N=3 | 53.2 | 58.4 | +9.6 / +10.0 / +10.2% |
| prefill, 2048 chunk to 2K | 2958.8 | 2922.4 | −2.0 / −1.2 / −0.5% |
| prefill, 2048 chunk to 8K | 2263.1 | 2203.0 | −3.5 / −2.1 / −2.3% |

Three windows' worth of cache traffic is where halving the bytes pays: `bench_k2_attention` puts batched decode over three windows at 0.82× the f16 time at 8K and 32K. One window pays the conversion instead, and so does every prefill tile: nsys puts the 32K N=1 decode kernel at 248.4 µs against 235.9 in the model (the narrow bench had it at 0.96× — it is not a result there), and prefill attention 9% slower in total. The card also held 1,585 MHz against 1,645 at the same ~240 W under q8_0, so part of the conversion's cost is a clock cost. The format stays opt-in and per half: it buys context, and the price is paid in agreement with f16 before it is paid in speed. llama.cpp's own `q8_0` cache on this card is a [measured reject](#rejected-on-measurement) for the baseline and is unaffected by this.

## CUDA graph capture: kept for the host, not for throughput

Measured worth: ~0.4% at prefill shape, bounded above by 5.8% on a decode step. Capture cut idle per decode step from 0.97 ms to 0.405 ms and the wall clock did not move: under replay each of ~1,100 decode kernels ran 0.3–0.5 µs slower. On Turing a graph node costs about the launch gap it replaces; Ampere accelerates graph dispatch, so do not generalize forward.

It stays because it cut a decode step's host cost from 3.1 ms to ~0.05 ms, and because it forces launch shapes to depend on geometry rather than host values (design rule 5), which costs nothing now and would be expensive to reinstate.

## Vision does not touch the text path

Rotary base and cache slot share one position buffer, M-RoPE is bit-exact with the scalar kernel when t == h == w, and the prefix cache hashes a per-slot content lane in place of each `<|image_pad|>` id so different images cannot cross-hit. With vision off, the post-vision binary measured decode N=3 +0.5% (winning 2 of 3 pairs) and prefill at parity once ~0.8% position-in-session drift was controlled for.

## Images go first, and only the new ones

A conversation sends all of its images with every turn. Encoding them before looking for what is already read cost `qwen4exp` 0.2 to 0.3 s for each old picture of 1920×1080, 6.8 s a turn at 24 of them; decoding their PNGs one after the other on the server's connection threads, some 80 ms each on every model. So the search for a kept sequence comes first, only images past the point it resumes at are encoded, and pixels and rows lately made stay in host memory (`--image-cache-ram`) for the conversation whose sequence gave way to another's.

An encode is a tenth to a quarter of a second that no step limit can cut, and ten of them, at up to twice that then, inside an admission were one pause of 2.3 to 4.1 s for whoever else was writing. One image a step, its time owed to the sequences that decode as a prompt's is ([SCHEDULER.md](SCHEDULER.md#images-go-first-one-a-step)), makes that pause one image long. The sender of the images waits longer for it while others write, by their share of the time. Measured: [`qwen4exp`](#images), [`muse-glimmer`](#images-1), [NemoChonk](#images-2).

A tower's activations are not bounded by what ordinary pictures show. The last block of NemoChonk's has `silu(gate) * up` past binary16's 65,504 for one patch in some screenshots with noise, 1 of 11 made-up ones; the infinity became rows that are not numbers, then a prompt without a likeliest token. The product is held in units of 64 between the two matrices, which costs nothing, and such a picture's rows are within 2.6e-4 of `1 - cosine` of the fp32 reference.

## An image encoder's attention writes no scores

An encoder's attention is every patch of a picture over every other, 4,032 of them for 1920×1080, and it was three launches: the scores as a library product written out in full, a softmax over them, and the product with the values. `qwen4exp`'s 16 heads have 520 MB of scores a layer that way, written once and read twice, and they were rounded to binary16 in between. One kernel does all of it on the tensor cores (`vision_attention.cuh`): a block takes 128 or 256 query rows of a head and goes over the head's keys and values once, 32 at a time, the next ones loading while it computes, and scales what it has by the largest score so far. Nothing but the output is written. Of an encode of 1920×1080 by nsys, on one card, ms:

| | Attention, three launches | one | Whole encode, before | after |
| --- | ---: | ---: | ---: | ---: |
| `qwen4exp` | 134 | **31** | 208 | **109** |
| `muse-glimmer` | 121 | **31** | 377 | **297** |
| `nemochonk` | 166 | **67** | 352 | **258** |

The kernel is nearer to the reference, 3e-4 at most where the three steps were off by 2e-3 to 3e-3. An encoder's rows are not, for its other roundings outweigh that: over nine small pictures through `qwen4exp`'s projector 1 − cosine was 6.7e-6 to 1.6e-4 and is 6.8e-6 to 2.3e-4, four nearer and four farther, 0.99 of it in the geometric mean.

**A minus infinity has to be spelled in bits.** NVRTC leaves `-1.0f / 0.0f` a division to be done at run time; as the start of a running maximum it cost this kernel 17%. `__int_as_float(0xff800000)` gives the same rows to the bit.

**Time an encoder's kernel in the encoder.** A card that encodes is at its power limit and runs at some 1,600 MHz; a bench of one kernel, which leaves it cooler, at 1,920.

What was left beside the products was the host's: pixels turned into binary16 one at a time, and position embeddings resized to the picture's grid for each picture of the same size. Turned by the processor's own instructions, and kept for the next picture of the grid, that is 109 → 91 ms for `qwen4exp` and 297 → 259 for `muse-glimmer`. `nemochonk`'s feed-forward made its rows in runs of 1,024, into fp32; all of them in one product into binary16 are 255 → 240 ms.

**Two cards have half of an encoder each.** Where two cards have half of every layer of `nemochonk`, each has half of the heads and of the inner columns of the tower's blocks as well. What the two make of a block's output are parts of a sum. A card makes its part a quarter of the rows at a time and its copy engine sends one quarter while the next is computed, so that of 145 ms a card computes for 143. One thread drives both cards, and loading one of the library's kernels holds it until the card is idle; so neither card is given a wait before the other has been given what ends it.

## The snapshot arena is all-or-nothing, so size it from the configuration

Publishing yields rather than evicts when slots are scarce, so an undersized arena publishes nothing and the cache never hits. Three growing conversations on one card: 0% reuse against 73–86% once the arena covered the context; 319 s of wall clock against 132. The arena holds one attention interval per retention interval, per slot, across the slot's share of `--ctx-size`, capped at a quarter of `MemAvailable` because it is page-locked; `--cache-ram full` lifts the cap.

Recurrent states are held apart from the intervals and are far fewer. A restore reads the attention rows of every snapshot behind the resume point and the recurrent state of that one point, so a state earns its 62.8 MiB only where a request resumes: a sequence's newest boundary, the last one inside its prompt (where the next turn forks), and a boundary two requests have both reached. Every other state is yielded to the next snapshot once the pool, eight per serving sequence, has none free. At one 6 GiB budget that doubled restore coverage and took a six-turn run from 303 s to 124 s; the price is that the second request to fork somewhere new recomputes the shared prefix once ([CACHE.md](CACHE.md#a-state-is-kept-where-a-request-can-resume-and-nowhere-else)). vLLM and SGLang keep recurrent state the same way (`MambaManager.reachable_block_mask`; `unified_cache/components/mamba.py`).

llama.cpp keeps a slot's KV in place between requests; ours restores from host snapshots. A test-only resident-slot prototype cut follow-up TTFT 8.34–18.31% but whole-conversation time only 0.27–0.83% (six paired file-tool conversations); it is not in production routing. [All pairs, transfer bytes and scope](OPTIMIZATION_CAMPAIGN.md#exact-prefix-resident-continuation).

## An output ceiling is not a reservation

Admission reserves real pages for `prompt + max_output_tokens` for the sequence's life (rule 4). That is right for the prompt, but `max_output_tokens` is the caller's ceiling, not an estimate. Against one card's 1,584 blocks, three 100K-prompt sessions fit at `max_tokens` 4,096 but only two at 65,536. llama.cpp checks only the prompt and treats `n_predict` as a stopping condition. The output reservation is capped at one slot's share of the pool (floor one block); a sequence that reaches it stops with `length`. Refusals carry the scheduler's reason.

## Concurrency is a lock property before it is a scheduler property

Nine sessions across three cards failed to run concurrently for four reasons, none in `llmcuda-sched`:

- **The driver loop yields its lock.** Handlers raise an atomic before blocking and the loop stands aside 1 ms, instead of retaking the lock at once and starving them. Three 64K sessions went from bimodal (1,734 or 826 tok/s) to 1,635–1,708, first tokens spread 2.2%.
- **A step is shared.** Each prefilling session gets at most `--prefill-slice` tokens (the retention interval) per step, from a rotating start: +3.0% at 16K and +3.4% at 64K aggregate prefill, worst-case time to first token 3.5% lower.
- **Workers step independently**, one lock and driver thread each: 4.7–12.1% on aggregate decode and 0.6–16.2% on aggregate prefill across the nine-session table.
- **Routing stays atomic.** Without a lock across score-and-admit, concurrent handlers picked the same idle card: nine 64K sessions placed 4/2/3, the fourth waiting 150 s to first token against 113 s. The routing lock is never held over a GPU step.

## Cards that share a model meet on the device

A model split by tensor sums a hidden state over its cards twice a layer, 84 times a token at 42 layers, so what a sum costs is part of every step. One kernel does all of it: it writes its card's part into a mailbox in the other card's memory and waits, on the device, for the other's in its own. Up to 16,384 elements each travels in an eight-byte word with the number of its exchange, which arrive together and so need no fence and no flag (NCCL's low-latency protocol does the same); larger sums go by block, with a count behind a fence. No host thread waits for another. That is what events between the cards' streams cannot give: an event has to be recorded before the other side can wait for it, so the two host threads meet at every sum. For 3,072 floats between two RTX 8000 on NVLink, back to back on the device's clock (`bench_comm`, medians with the fastest and slowest): **5.9 us** (5.9–6.0) by the kernel; **19 us** (18–36) copying to the other card and adding there; **15 and 23 us** in two sittings (9–170) by a kernel that reads the other card's memory. In a chain of 1,000 small kernels, which has the gaps a step has, the kernel's sum adds 2.2–3.4 us. For large sums the link is the bound either way: 37 GB/s, and 35–37 by events, once a thread asks for four words of the other card's at a time and not one (**36.5–36.6 against 33.7–33.8 GB/s**, two alternating pairs).

Cards that cannot reach each other's memory use the same kernels on a mailbox in page-locked host memory: 12 us for the small sum and **3.1 GB/s** for a large one, against 10 GB/s for a pass to the next card. The bus is what decides that. These two cards share one link to the host: either copies up at 13.1 GB/s and down at 12.0 alone, and both at once at 6.6 and 6.1 each. A sum takes both cards' parts up and then both down, which is 3.1.

## A layer split is a pipeline while the host waits for none of it

The cards of a layer split each compute a pass of their own if the next pass is with the first card when it is done with the last. A checkpoint was in the way: the copy to ordinary host memory that a prompt makes at every retention interval waits for all its card was given before, so each pass went through every card before the next began. Saved to page-locked memory, or on the cards, it is only submitted. `bench_hy4`, 16,384 tokens in passes of 2,048 through the first six layers of Hy4.1-flash IQ3_S, four on one RTX 8000 and two and the head on another, what follows a pass taking turns, five rounds in one sitting and eight in another: **2.14–2.16 s** with a checkpoint in ordinary memory, the same as waiting for the cards (2.13–2.19); **1.31–1.35 s** in page-locked memory, **1.32–1.35 s** on the cards, and 1.29–1.35 with none. One pass alone takes 0.26 s in every case. How much there is to gain is how evenly a model's layers divide. All of Hy4.1-flash was not measured; NemoChonk's `Q4_K_M`, 20 layers a card, reads a prompt of one pass at 3,650 tok/s and one of 30,000 tokens at 6,700 to 6,800 ([above](#q4_k_m-over-two-cards)).

Two more things make a host wait, found by timing calls behind a 200 ms kernel: uploads from ordinary memory once 2 to 4 MiB of them are pending, and the 1,022nd launch on a stream. Neither undoes the overlap by itself: the wait ends when that card is free, and what is lost is the time to submit the next pass (1.30–1.34 s before the uploads were page-locked too, 1.29–1.33 after, in separate sittings).

## Sampling: select on the way past, and land the row in pinned memory

Greedy decode picks its token on the device, inside the captured graph. A sampled or grammar-masked token needs its 993 KiB logits row on the host, and every benchmark above is greedy, so what that costs was never in a table. Served at the shipped sampler settings (temperature 1.0, top-p 0.95, top-k 20) it was **+10.7%** on a token at one session and **+19.0%** at three: 0.9 ms per sequence per token.

Over half was choosing twenty logits out of 248,320. The sampler materialized every `(logit, token)` pair, 2 MiB, and partitioned them: 632 µs. One pass against the smallest survivor so far, held at the root of a `top_k`-entry heap, is 109 µs and keeps the same tokens (`the_heap_keeps_the_same_tokens_the_partition_did`). Most of the rest was the copy: into pageable memory the driver stages the row through a buffer of its own, and into a page-locked one, allocated when the runtime is built, it lands directly.

`qwen4exp` chooses a greedy token the same way, with the same kernel, and
it was worth more there than a table of greedy numbers suggests, because
until it did every step copied each sequence's row to pageable memory and
scanned it on the host with the device idle: 0.82 ms of copies and 0.79 ms
of argmax in an 18.0 ms step of three (`Instant` around each, the stream
drained first). `bench_qwen4`, 512 positions, three alternating pairs of
processes, the same tokens generated in every run: **164.5–166.7 →
178.5–179.9 tok/s** at three sequences and **89.7–89.8 → 92.8–93.6** at
one. A step's rows are chosen in two launches however many they are, a
plane of blocks a row (`q4s_argmax_parts`, `q4s_argmax_rows`), where each
took two of its own: 0.2% of a step of three, which is the four launches, in
balanced arms over six rounds (+0.04 to +0.28%), and nothing at one.

One card, `-c 405504 -s 3`, 200 tokens after a ~2K prompt, median inter-token latency in ms; three rounds per arm with greedy and sampled alternating inside each, one server process per column:

| sessions | greedy | sampled, before | heap selection | and a pinned row |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8.75–8.87 | 9.82 (+10.7%) | 9.18 (+4.8%) | **8.98** (+2.7%) |
| 3 | 14.02–14.11 | 16.80 (+19.0%) | 15.25 (+8.7%) | **14.62** (+4.3%) |

Rounds agree within 0.04 ms at one session and 0.13 ms at three. A sampled token is 9.3% and 14.9% faster than it was. What remains is one row copy and one synchronize per sampled sequence per step; `top_k = 0` still takes the full-vocabulary path. The serving tables above were taken at temperature 1.0 before this, so their decode rows carry the old cost.

On `nemochonk` the row is a megabyte, 262,144 logits, and lands in page-locked
memory as well. How it is waited for matters as much: a buffer's event puts the
thread to sleep, and it wakes later than the copy saves. Behind 5.7 ms of other
work, a program of its own, us over that work: into pageable memory 335–400,
page-locked with the event 377–433, page-locked with the stream waited for
**136–141**. A step of one row from its launch to its token, with the copy and
all of `TokenPicker::pick` (`bench_nemo_read`, `MXFP4_MOE` over two cards by
tensor, the ways in turns, medians of 150 steps of each, the ranges over the
loads, ms):

| Tokens in, loads | on the card | top-p 0.95, pageable | page-locked | a tool call's grammar, pageable | page-locked |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,044, five | 6.75–6.76 | 7.64–7.68 | **7.53–7.55** | 7.61–7.65 | **7.47–7.50** |
| 16,384, four | 6.89–6.92 | 7.79–7.82 | **7.69–7.72** | 7.76–7.81 | **7.63–7.68** |

It is faster in each load, by 0.10 to 0.15 ms. What is left over the card's own
choice is mostly the sampler: alone on a card, a row takes 0.13 ms to copy, 0.30
into pageable memory, and 0.64 to sample without a top-k, 0.19 with one of 20.

`muse-glimmer`'s 202,048 logits do the same (`HostRow`; `bench_muse`, IQ4_XS on
one card, 2,000 tokens in, three processes, 120 steps of each way in each, ms):
27.08–27.14 with the token picked on the card; 27.99–28.08 with top-p 0.95 from
pageable memory and **27.83–27.90** page-locked; 27.80–27.87 and **27.65–27.71**
under a grammar. It is faster in each process, by 0.15 to 0.18 ms. The grammar
is synthetic, that of a call in Qwen's XML: this model writes its calls in ATEM,
which no grammar here constrains, so those two are what a mask over its
vocabulary costs and not what its tool calls do.

A sampled or constrained `qwen4exp` sequence lands its row, 248,320 logits,
in page-locked memory the same way (`HostRow`). `bench_qwen4_read`, QUASAR
Q4_K_M at 2,048 positions, one card, the ways in turns there and back, the
ranges over the medians of four stretches of each of three runs, ms a step
from its launch to its last token:

| Sequences | on the card | top-p 0.95, pageable | page-locked | a tool call's grammar, pageable | page-locked |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9.75–9.93 | 10.64–10.79 | **10.53–10.70** | 10.41–10.54 | **10.28–10.42** |
| 3 | 14.16–14.34 | 16.87–17.26 | **16.52–16.84** | 16.17–16.30 | **15.69–15.99** |

Page-locked is ahead in every stretch, by 0.05 to 0.19 ms at one sequence and
0.30 to 0.68 at three.

**Page-locked memory is cached, not write-combined.** The driver's wrapper
makes it write-combined (`cudarc`, `alloc_pinned`), which a processor may read
past its caches, and a sampler goes over a row several times. This host does not
do that: the driver says the memory is write-combined, and real rows are sampled
from it in 638–645 us, from cached memory in 636–643 and from pageable in
639–647 (five rounds in turns, medians of 200). Another host may. Here cached
memory is the faster to copy: 256 MiB to a card at 8.1 GB/s against 7.8, and
from it at 9.1 against 8.7.

## Speculative decode: exact arithmetic before acceptance

Seven drafters (five n-gram policies, MTP, DFlash) feed one batched verify pass, and acceptance requires equality with the target, so verify reproduces decode arithmetic at every width: exact four-row GDN projection slices, FP32 attention projections, and per-query decode attention even past prefill thresholds. Regression tests cover three 49-row windows, mixed acceptance and recurrent rollback.

GPU 1, three interleaved, reversed rounds; N=3 uses fixed scheduler steps and rejects any retired sequence. Synthetic-prompt continuations, not a representative workload. Aggregate tokens/s; changes are the range across pairs ([every observation](OPTIMIZATION_CAMPAIGN.md#speculative-decoding-after-the-kernel-changes)).

| Initial context / width | Policy (draft cap) | Decode mean | Paired change |
| --- | --- | ---: | ---: |
| 256 / N=1 | none | 118.0 | control |
| 256 / N=1 | map-k (48) | 130.3 | +10.37–10.43% |
| 256 / N=1 | MTP (3) | 125.0 | +5.61–6.28% |
| 256 / N=3 | none | 219.6 | control |
| 256 / N=3 | simple (48) | 149.0 | −32.06–32.27% |
| 256 / N=3 | map-k4v (8) | 101.3 | −53.80–53.92% |
| 256 / N=3 | MTP (3) | 168.7 | −23.13–23.25% |
| 32,768 / N=3 | none | 165.8 | control |
| 32,768 / N=3 | simple (48) | 165.3 | −0.24–0.48%; no extra emitted tokens/step |
| 32,768 / N=3 | map-k4v (8) | 117.7 | −28.91–29.07% |
| 32,768 / N=3 | MTP (3) | 127.5 | −22.93–23.25% |
| 122,880 / N=3 | none | 100.6 | control |
| 122,880 / N=3 | map-k4v (8) | 102.0 | +1.29–1.49%; full acceptance |
| 122,880 / N=3 | MTP (3) | 89.3 | −11.14–11.23%; full acceptance |
| 122,880 / N=3 | simple (48) | — | out of memory |

The verify-step cost sets the sign. At 120K map-k4v emits all 27 available tokens per step and wins narrowly, its ~265 ms step costing about 8.9 times a plain 30 ms step; MTP's ~134 ms step outweighs its fourfold output (12 tokens/step). Shallow N=3 lengths diverge over 512 steps (map arm 2,439 / 512 / 3,633 against 512 / 512 / 512). MTP slows 32K prefill to 2,260.1 tokens/s against 2,410.8. GDN snapshot rings grow with the draft cap, so simple's 48-token cap fails allocation at 122,880 tokens. DFlash is not measured (model file absent). The default remains `--spec-type none`.

---

## `inkling2_loop`: the operand order is free, so choose the one that loads wide

Decode reads each weight once, and a tensor-core GEMV that builds its
operands in registers is bound by how many load instructions it issues, not
by the bytes. A contraction does not care in what order `k` runs as long as
both operands agree, and a GEMM's output columns can be permuted freely.

- **Decode GEMM (`DecodeGemm`).** Within a 64-element chunk lane quarter `t`
  owns elements `[16t, 16t + 16)` of weights and activations alike: one
  16-byte load is a lane's whole chunk of a Q8_0 row, where the natural
  order needs eight two-byte loads from sixteen row streams. 87.2 → 43.5 us
  for an 8,608 × 2,304 Q8_0 pack (242 → 485 GB/s); NVFP4 gate/up of eight
  experts 210.5 → 87.8 us. NVFP4 goes further: a stored byte holds elements
  `b` and `b + 8` of its sub-block, so contracting in *byte order* makes one
  table load a ready fp16 pair, and the activations are written in that
  order by the kernel that produces them.
- **Lay the weights out as the lanes read them.** NVFP4 as stored is rows
  of 36-byte blocks, four scale bytes and four 8-byte sub-blocks, so a lane
  took three loads a row from sixteen row streams, none wider than four
  bytes (a sub-block starts four bytes past a multiple of eight). The
  expert stacks are repacked at load, tile-major (`nv4_tile_major`): for
  each 64-element chunk of a sixteen-row tile, a 16-byte record per lane —
  its sub-block of row `g` and of the partner row — then a 2-byte record of
  the two scales. One wide and one narrow load a lane a chunk, and a warp
  reads one contiguous stream. Gate/up of eight experts 65.6 → 44.8 us
  (364 → 533 GB/s), down 35.2 → 25.0 (340 → 477). Same bytes, same sums:
  the prefill GEMM reads the stack through the same map, bit for bit
  (`hgemm_differential`). What the ablations say the old layout cost: the
  separate scale *byte* load alone was 8 us of gate/up's 51 with the
  decode arithmetic removed, and that arithmetic another 8 — neither the
  load count nor the ALU is free here.
- **Prefill attention (`ink_attn_mma`).** One warp a (head, sixteen query
  rows), nothing in shared memory: queries in registers for the whole scan,
  the head dimension contracted with lane quarter `t` owning dims
  `[32t, 32t + 32)`, and the output dims of `P V` permuted so column `n` of
  product `m` is dim `16n + m`. A lane's share of a key row is one 64-byte
  run and of a value row one 32-byte run. 2.89 s → 0.078 s over three
  1,536-row passes against a scalar kernel.
- **Split what you round.** Queries and probabilities enter as hi + lo
  binary16 pairs (the binary16 of the value, then of what that dropped).
  It measured no slower than one binary16 each (911–914 tok/s prefill at
  N=1 against 909, single runs in one session) and lands as close to an f64
  oracle as the fp32 scalar kernel: max-abs ≤ 4.8e-6 both.

## `inkling2_loop`: a block a row is one SM

Decode glue is fused so a layer is a dozen launches, each a block per
sequence doing that row's small steps in turn. That is right for what is
small. A loop controller streams 3.5 MB of fp32 weights and the router 1.2
MB, and one SM reads at about a seventieth of the bus: inside the per-row
blocks they measured 1.2–1.8 ms a launch. On grids of their own — a block a
gate row, a thread a channel, a block per eight experts — the same work is
40 us. Split by what streams weights, not by what belongs to the layer.

What stays a block a row should not pay a barrier a sum. The depth mix
needs, for each of up to eight states, a sum of squares and a product with
each query: taken as passes of the whole block, that is up to forty
reductions with a barrier each over a row a warp could walk alone. A warp
a state, every sum of that state in one walk, reduced by shuffle, is one
barrier: N=3 decode 127.7–128.8 → 132.3–132.7 tok/s (three interleaved
pairs, `bench_inkling 2048 64 1,3`). The earlier one-pass attempt (WHY
NOT) kept the sums in a local array; these are registers.

The same reasoning sizes prefill. The fp32 router read both operands from
global memory for every product, one thread a (row, expert); eight rows a
block from a shared tile, each thread reading its weight row once for the
eight, is the same ascending fused sums bit for bit and 6.5× faster. And
the bias table — every distance for every row, 150 MB a layer at 1,536
rows — cost more than the attention it fed; computing the bias of the
(row, key) pairs actually scored, in the kernel, is bit-identical and took
prefill from 1,455 to 1,775 tok/s.

## `inkling2_loop`: at depth, decode attention is the bus

Eight of the 48 layer applications attend over everything, 4 KiB of keys
and values a position each. After 127K positions a decode step reads 4.2 GB
a sequence, and nothing about the kernel matters but how close to once, and
how close to the card's rate, it reads them.

- **One walk a key-value head, not one a query head.** Three query heads
  share a key-value head. A block a query head read the cache three times
  (the L2 caught part of it: 400 GB/s counted once). `ink_dec_attn_mma`
  holds a group's queries as the rows of the tensor-core A operand, so a
  key and a value are loaded once for all of them, in `ink_attn_mma`'s
  operand orders.
- **hi and lo are rows, not products.** A decode row leaves thirteen of the
  operand's sixteen rows empty, so a query's lo binary16 part rides in row
  `g + 8` of the product its hi part is row `g` of, and a probability's the
  same: the prefill kernel's hi + lo sums for half its MMAs.
- **A warp a span of the keys, sized on the device.** The visible keys of a
  (key-value head, row) are cut into up to 128 contiguous spans of at least
  128 keys (16 of at least 64 on a sliding layer) from the row's own
  position, each a warp writing a partial; the merge reads only the spans
  that hold keys. The grid is fixed and a shallow row's spare warps return
  at once.

One full layer at 126,976 positions, three rows (`bench_inkling_attn`):
3.84–3.90 ms → 2.69, 579–581 GB/s of cache; a sliding layer 46–48 us →
43. In the model, three interleaved pairs (`bench_inkling <ctx> 64 1,3`),
tok/s:

| after | N=1 | N=3 |
| :--- | ---: | ---: |
| 512 | 68.5–69.2 → 71.8–72.1 | 136.8–138.1 → 139.3–139.9 |
| 2K | 67.9–68.0 → 70.6–70.7 | 132.4–133.0 → 134.9–135.4 |
| 8K | 65.0–65.1 → 68.5–68.7 | 124.2–124.4 → 128.4–128.7 |
| 32K | 55.3–55.5 → 61.6–61.8 | 99.2–99.4 → 108.8–109.0 |
| 127K | 35.7–35.7 → 46.0–46.1 | 54.7–54.8 → 69.7–69.7 |

What is left at depth is bytes, not instructions. 672 GB/s is the pin
rate; a coalesced `uint4` read of the same six caches and nothing else
streams **606** (the bench's calibration row), the kernel with its
arithmetic removed 591–593, the kernel 579–581: 95.5% of what the card
reads. Span count (32 to 128) and warps a block (1 to 4) move the full
layer by under 2%.

## `inkling2_loop` DSpark: a block is paid for whether or not it is kept

A step that verifies drafts runs the drafter and one more row of the model
for every drafted token. On the 16 GiB serving shape, one sequence after a
short prompt, a plain step is 14.0–14.1 ms; the drafter is 4.5 ms and 0.6
a token, and a verified row 3.9 (steps of one, three and seven drafts:
23.0–23.3, 31.8–32.1 and 49.8–50.3 ms, the drafter's 5.1–5.2, 6.4–6.5 and
8.9–9.0 inside them; three runs each, a build that always drafts the
configured length). One draft therefore costs about 0.65 of a plain step,
and pays only where the model keeps it two times in three; seven cost 2.6
plain steps.
A server learns those costs from its own steps: a step reads its tokens
back, so a host clock around it is what it cost, and for each step width
it fits the model's time against the rows drafts add and the drafter's
time against the tokens it drafted (weights 0.98 older a step). Until
the steps spread enough to fit, it charges 0.30 of a step for the
drafter and 0.35 a token, a little more for a long block than measured
above.

This drafter has no confidence head (`dflash.has_confidence_head` is
false), so nothing in a block says where to stop. What a sequence has is
its own record: how often the first draft was kept, and each later one
given those before it (a running average, weight 0.2 on the newest block).
The block asked for is the length with the most expected tokens for that
cost, which is none where the first draft is kept about half the time —
then one draft in every eight steps keeps the record current. Two things
the record cannot see are added to it. A position no block has reached is
taken at 0.75. And a block kept whole is followed by one of twice its
length and one more, whatever the record says: text is predictable in
stretches, and an average over the stretches and what lies between them
undersells a long block inside one.

On CUDA the row's ratio holds at depth: after 254,087 positions a plain
step is 25.6 ms and a verified row about 7, the same quarter of a step,
because the eight full-attention applications read the whole cache for
every row. On a Radeon RX 9070 neither ratio held, which is why the costs
are learned: a window's rows share one walk of each cache there, and the
drafter's pass is bounded by `--ctx-size-draft`. Learned there, 0.50 of
a step a pass and 0.34 a token after a short prompt, 0.41 and 0.30 at
67K, 0.33 and 0.25 at 188K; against the constants, 3% more tokens a
second after the short prompt and at 188K, parity at 67K, the same text.

## `qwen4exp` on HIP: a decode step is shapes too small for their kernels

A step at one position spends its time where a kernel's parallel shape
was set for long rows or many rows, not where the bytes are. Taking the
step on the RX 9070 from 24.4 ms to 9.3 (after 512 positions) was a list
of those, each found by repeating one launch ten extra times a step and
differencing the wall time:

- **Rows of one block.** The stream mixers widen through 8,192 rows of
  256 values in Q6_K: one superblock, sixteen lanes of work, given a
  workgroup of eight waves a row by the single-column product. 3.5 ms a
  step; a group of 16 lanes a row, 0.22 — its bytes at the card's
  bandwidth.
- **One thread a row.** The ported indexer normalized and rotated a head
  on one thread and scored all of a query's visible blocks in one
  workgroup (1,024 of them at depth 4,096, blocks of four): 2.4 ms a step.
  A thread an element and a wave a block, 0.6.
- **Serial prefixes.** The expert sort placed 256 experts' pairs on one
  thread, 29 us a layer; two block scans, 3.
- **A register array indexed at run time** in the router went to scratch:
  11 us a layer, 8 with the index a compile-time unroll.
- **One wave for a whole product.** The shared expert's gate is one row of
  2,048 floats, the router 256: a workgroup a row with sixteen-byte loads
  took their 0.75 ms a step to under 0.1.
- **A launch for a few thousand floats.** A step runs 81 stream mixers,
  each a normalization, a product down, an activation, a product up and a
  gate, a combine between a layer's two: at one position a launch costs
  more than its work. The steps around the products run several to a
  launch (`gq_mixer.h`: the combine, the norm and the q8_1 copy the
  product reads in one; the bottleneck's activation and its copy in
  another), the arithmetic the separate kernels' bit for bit; and a
  mixer's bottleneck rows and injection rows, which read the same input,
  are one matrix and one product. The mixers' stage went from 2.5–2.8 ms
  a step to 2.2–2.3 by the first alone.

The prefill counterpart was the product itself: the vector dots read a
weight row once a column, so a pass of 512 read each row 64 times over;
the wave-matrix product over the same blocks took prefill from 137
positions/s to 1,170.

The routed experts were then most of what was left, and most of their
work was decoding weights nobody read: a pass of 512 has 4,096 pairs over
256 experts, sixteen a chunk on average, and a product decoded an
expert's rows once a chunk of sixteen pairs however few were live. A
grant's four passes go through a layer's routed experts as one product
(`ffn.rs`: every pass's first half and routing, then one sort and one
gate-and-up product over all their pairs, the down products four passes
at a time), a chunk holds up to 64 pairs contracted sixteen at a time
against one decoding of the rows, and the sort that groups 16,384 pairs
is three launches over blocks of 256 where one workgroup's shared memory
held 4,096. The same pairs against the same weights in the same order a
pair: every logit as before. The experts' stage went from 5.3 s to 1.6
over 16,384 positions.

A wave-matrix product's activations are rounded to binary16 once an
input, not once a wave of every block of rows that reads them — except
for a matrix of one block of rows, which reads its input once and is
slower behind a pass that converts it. And a decode step's down product
packs two expert rows a wave: a row of 512 values is sixteen lanes of
vector dots, and a wave a row left half of them idle.

## `qwen4exp` on HIP at 200K: what leaves the card, and how it is read back

`UD-IQ2_S`'s trunk is 12.30 GiB on the card; 200,768 positions of binary16
attention cache are 3.83 GiB more, and the desktop holds about 3.2 of the
16. Three things make room, each priced by what reading it back costs:

- **The attention caches in q8_0** (a position's codes, then a binary16
  scale per 32): 2.03 GiB at 200K, the logits within 0.994–0.999 cosine of
  the binary16 cache's.
- **Routed experts of the first N layers in host memory**, 0.27 GiB a
  layer, non-coherent (`hipHostMallocNonCoherent`): written once at load,
  so the device may cache what it reads, and a decode GEMV's waves read a
  row's bytes more than once. A decode step reads them in place over
  PCIe, about 0.35 ms a layer; coherent, it was 0.45, the step 14.6–14.8
  ms at 8K against 12.7–12.9. The bus reads 28 GB/s in place, whole or in
  a step's scattered runs, at any grid size (`hip_host_read`). A pass of
  32 or more positions copies the layer's three stacks into one device
  buffer first: read in place, the wave-matrix product waits on the bus a
  tile at a time (WHY NOT). The runtime makes that copy on the calling
  thread, so device events never see it, and the prefill groups passes
  to make it once a layer for four passes of 512 (`Qwen4Pass::run_group`:
  every pass through a layer before the next layer, the arithmetic and
  the state each layer carries those of the passes one by one, every
  logit the same): 1,076 positions/s at 8K against 1,007 a pass at a
  time and 1,108 with no layer in host memory. Eleven layers fit beside
  the desktop.
- **Release the mapping once the weights are up.** The 14 GB trunk shard,
  read once to upload, stayed in the process's working set; on a 32 GiB
  host what the OS evicted instead were the n-gram rows a pass reads a few
  at a time through the mapping, and every row was a disk read in series.
  It looked like the card's memory paging — passes from 0.6 s to 3–4 s,
  stalls of 25 s, at exactly the depth the previous run had reached, since
  the bench's tokens are fixed. `GgufFile::release_resident` after the
  upload took the working set from 21.4 GiB to 9.6 and the stalls with it.
  Released only at the end, the mapping still crowded the load itself:
  with 11 host layers and `--engram host` the working set reached 25 GiB
  beside 13.7 of private copies, and Windows paged the copies out, so a
  prefill read its own experts back from disk (484 positions/s over 8K,
  810–983 over 32K, never the same twice). Each tensor's pages are now
  released as it is copied (`GgufFile::release_range`), and the n-gram
  table, 10.7 GiB asked for whole and so resident twice while it was
  copied, is read, copied and released 256 MiB at a time (the load's peak
  working set 22–24 GiB before, 13.9 after): 1,007–1,011
  positions/s, run after run. The token embedding is asked back into the
  file cache after the release: released, a decode step's one new row
  was a disk read, 0.4–1.1 ms with the device idle, which a server, waiting
  for each token, paid every step.

At 200K depth the indexer's selection of the 512 kept blocks out of up
to 50,176 is a decode step's second cost. Bisecting a score's 32 bits made
32 passes over each thread's own run of scores, uncoalesced; four rounds
of a byte histogram over the scores read across the threads find the same
threshold. A byte of a float is mostly its exponent, so the scores crowd
two or three bins, and an LDS atomic a score serialized 32 deep on each:
a wave counts its lanes per bin by ballot and adds once. At decode the
pick is one workgroup a layer on an idle card, so it runs on 32 waves.
Together the indexer went from 8.9 ms a step after 200,704 positions to
1.9, the step from 24.8 ms to 16.5. That one workgroup was then the
limit, the rest of the card idle beside it: the blocks are cut in slices
(the square root of blocks over kept, at most 16), a workgroup a slice
keeps its slice's best 512, and the pick runs over the slices'
candidates, the selection the same set. 1.8–1.9 ms a step to 1.1–1.3 at
200,704; nothing under five slices (`INDEX_MIN_LISTS`), where the extra
launch costs what the narrower pick saves.

A prefill scores the other way round: a wave a (query, block) pair read
each block key once a query, and at 64K the score was 6.7 s of the
indexer's 8.3 (the pick 0.35). A tile of 32 queries by 64 blocks a
workgroup reads a key once a tile, through shared memory 32 elements at
a time, each dot summed in element order as the reference sums it (the
selection is the reference's on every row): the indexer 8.3 s → 2.7 at
64K and 69 → 16 over 200,704.

## `qwen4exp` and `muse-glimmer`: a piece nobody samples from stops at the last layer's caches

Only a prompt's last piece has its logits read. What an earlier piece's last
layer leaves behind is its cache rows (and `qwen4exp`'s indexer keys); its
attention read, its feed-forward and the head feed nothing. Both forwards
leave them out (`Qwen4Pass::run_piece`, `MusePass::prefill`), and run the
layer whole where something else reads its output: a live MTP block, or a
drafter's tap, which on `muse-glimmer` is a prompt's last 2,048 positions.

The last layer is an attention layer in both, so what is left out grows with
depth: a full read and, in `qwen4exp`, one of its indexer selections. On the
RX 9070, interleaved pairs against the forward that ran every piece whole, the
last step's logits the same bits in each: `qwen4exp` 2.1–3.5% more prefill at
8,192 (five pairs) and 5.0% at 200,704 (two, 119.0 s against 124.9);
`muse-glimmer` 1.1–1.8% at 8,192 and 1.3–5.3% over 4,096 positions at a
claimed 131,072 in q8_0 (three each), all in pieces of 512. A prompt of one
piece gains nothing.

`muse-glimmer` on CUDA stops there too: an RTX 8000, IQ4_XS in pieces of
2,048, both ways in turns on one loaded model, four rounds, CUDA events.
6,144 tokens 4,632 → **4,574 ms** (1.013×), and 4,096 at a claimed 131,072
4,797 → **4,704** (1.020×), the same logits to the bit. Its DFlash2 drafter
never taps the last layer, but a tap is a closure the pass cannot ask, so a
tapped piece still runs whole.

What is left of the layer is the whole fused projection, queries and gate
with the keys and values. Contracting the 512 rows of keys and values alone
would save some 2.6 ms more of a piece, by its operations, and gave other
bits: the library sums another shape in another order, and after 4,796 tokens
in three pieces 201,726 of the 202,048 logits differed.

`qwen4exp`'s CUDA forward leaves the same out. On an RTX 8000 in passes of
2,048, balanced arms of one process over six rounds, asking every pass for its
logits costs **+1.85 to +2.37%** at 8,192 positions and **+2.63 to +2.92%** at
24,576. The sequence's state is the same bits either way, with a live MTP
block and without (`qwen4_pieces.rs`). Holding it to that took one thing: the
residual the block is given must be made by the launch that makes it for the
head's mixer, which adds with a fused multiply-add where the plain combine
rounds twice.

## `qwen4exp`: a QUASAR quant chooses a format a tensor, so every reader names it

Where `UD-Q4_K_M` is one format a role, the QUASAR files are one a tensor
([the list](#the-quasar-quants)). A format no kernel named went to the
generic path — fp32, a byte a load, untiled — and the first measurement
was 280 and 357 tok/s prefill and 72.6 and 63.8 decode at one sequence,
Q4_K_M and Q4_K_XL (`bench_qwen4`, 2,048 rows). What closed it was naming
each format where it is read, not converting the file:

- **Prefill projections read the K-quants raw on the fp16 tensor cores.**
  `hgemm`'s Q6_K, Q5_K and Q4_K instantiations dequantize a staged tile of
  the file's own superblocks: no repack, no second copy. bf16 takes the
  same path under its power-of-two scale a tensor, so Turing's missing
  bf16 MMA costs nothing. With Q4_K_XL's bf16 mixers fused into two
  launches at decode, as the Q8_0 ones are: 280 → 2,826 and 357 → 2,754
  tok/s at 2,048 rows, 72.6 → 87.1 and 63.8 → 88.0 decoding.
- **An expert's gate and up may be two formats.** Four layers of Q4_K_M
  and three of Q4_K_XL pair IQ4_XS with Q4_K or Q5_K, or Q4_K with Q5_K,
  and `moe_kq` took one format for both, so those layers ran fp32 at every
  width. Templated on the two apart, layer 17: 23.8 → 6.9 ms at 2,048 rows
  (Q4_K_M) and 24.3 → 7.9 (Q4_K_XL), 0.45 → 0.13 and 0.43 → 0.12 at three.
- **Wide, the routed experts want fp16, not int8.** The integer kernels
  paid a scale and a minimum every 32 elements inside the contraction,
  spilled at 64 rows and sustained 13–18 TOP/s. Dequantized to fp16 once a
  staged tile and contracted with `mma.m16n8k8`, as `hgemm` is: a layer at
  2,048 rows 5.7–6.8 → 4.1 ms (Q4_K), 6.3–7.6 → 4.2 (Q4_K gate with Q5_K),
  5.4–5.9 → 4.4 (IQ4_XS), and a 2,048-row pass +11 to +23% over three
  interleaved rounds. `LLMCUDA_KQ_INT8=1` keeps the integer kernels.

## `qwen4exp`: a narrow pass reads a word a lane, and Q6_K four superblocks at a time

With every format named, a QUASAR decode step still read three things
badly that `UD-Q4_K_M` reads differently or not at all:

- **Q6_K, a byte at a time.** A 210-byte superblock defeats the aligned
  loads the Q8_0 bodies are built on, so the head's and the Gated
  DeltaNet projection's Q6_K bodies read codes and scales as single bytes
  and converted each with `I2F`, a quarter-rate instruction on Turing.
  Four superblocks are 840 bytes, a multiple of eight: a row whose
  contraction is a multiple of 1,024 stages in `uint2` loads, the next
  four superblocks in flight in registers, and its codes and scales become
  floats through the mantissa of 2^23, exactly. The head (248,320 rows,
  417 MB): 1.00–1.06 → 0.73–0.76 ms a step (attributed). The projection
  keeps every rounding of the tiled body — a lane's elements in ascending
  order, `(d * sc) * code`, one `warp_reduce_sum` — so it is still
  `gdn_proj_f32`'s bits. 22 layers of an 8,192-row and a 4,096-row launch,
  as Q4_K_M's Q6_K layers are, at one, three and eight tokens: 1.30–1.60
  → 1.23–1.46, 1.96–2.46 → 1.54–1.86 and 3.9–4.9 → 2.6–2.7 ms. One token
  gains least: that order leaves the dequantization a per-element cost.
- **The Q8_0 mixer's wide projection, 32 bytes apart.** A lane owned a
  scale block and read its eight words in turn, so one load instruction
  touched 32 sectors for 128 bytes. With a scale block's words dealt to
  eight lanes, a warp's load is one 128-byte run, and a block of four
  warps owns one output row: 12.4 → 9.0 us a launch at one position and
  21.5 → 15.8 at three, 81 launches a step. Its up projection reads a
  lane's eight weights as one 8-byte load, four warps a block, with one-
  and three-position entry points: 9.75 → 9.07 and 16.5 → 14.9 us.
- **The bf16 mixer's wide projection**, two rows and four warps a block in
  place of four and eight: 12.3–13.0 → 11.1 us at one position, and 15.8–
  16.0 → 16.1–17.0 at three, a little slower. A warp count is the
  summation order, so it is one for every position count; a row count
  need not be. Four warps and one row is 10.1 at one position and 17.3 at
  three; eight warps' best at three, four rows, is 13.0 at one.

In the model (`bench_qwen4`, three interleaved pairs of processes against
the build before, 2,048 and 32,768 positions): Q4_K_M decode **+7.3 to
+8.5%** at one sequence and **+13.2 to +14.9%** at three; Q4_K_XL, whose
mixers are bf16 and whose Q6_K projections are half as many, **+3.2 to
+4.3%** and **+8.7 to +9.4%**. Prefill, which takes none of these paths,
did not move. The Q8_0 mixer and the staged head sum in another order than
the kernels they replace, so the logits are not the earlier build's bits:
64 greedy steps matched the earlier build's at 2,048 positions, one
sequence or three, and parted from them at 32,768.

## `muse-glimmer`: a decode step is one row of a dense model, so contract it as integers and feed it from shared memory

The decode GEMV turned each four-bit code into a float and multiplied it
into fp32 activations, a warp an output row: about seven instructions a
weight, 70–72 ms a step at one sequence and 181 at three — the step of
three 2.5 times the step of one, so it was bound by instructions, not by
the 14.9 GB it reads. It now has `kernels::moe_kq`'s narrow form, which is
llama.cpp's `vec_dot_q4_K_q8_1` at 22 bits where that has 8: activations
rounded a block of 32 to three byte planes, three `dp4a` for four weights,
exact integer sums; 31.0 and 39.5 ms.

Then three things the per-kernel profile showed, each an ablation before
it was a change:

- **The activations were read more than the weights.** Every warp read the
  planes for its own rows from L2: 100 MB a step for the down
  projection's 75 MB of weights at one row. A trip's two superblocks are
  the same for all four warps of a block, so the one-row kernel stages them
  in shared memory, double buffered by hand: the down projection 141 → 130
  us a layer, the step 29.5 → 28.7 ms. Past one row the kernel is bound by
  its instructions again and the barrier costs more than the reads (WHY
  NOT).
- **The decode attention's splits stored from fragment order.** 64 scalar
  stores a lane, each touching 32 lines, were more than half the kernel at
  2,048 positions. A block's four splits now merge in shared memory, in
  split order, and leave with whole-line stores: 17.9 → 9.9 us a layer at
  one sequence, 37.8 → 17.0 at three.
- **A row kernel at one row is one block.** `muse_post` ran its two
  reductions on one SM of 72; 1,024 threads of eight values where 256 held
  32 took it 12.6 → 6.2 us, a hundred and four times a step. For the same
  reason it does not write the GEMV's planes itself (WHY NOT); SwiGLU and
  the attention combine, many blocks a row, do.

A row's arithmetic does not depend on the rows beside it, and every one of
these keeps that: a tile's shape and the staging may change with the width,
the order a row's sums are taken in may not, which is what ruled out
splitting `k` across a block's warps (WHY NOT).

## `muse-glimmer`: past one row a decode step is instructions, and IQ4_XS takes fewer

IQ4_XS is 5.3% fewer bytes than Q4_K, and at one sequence a step gains
about that: 34.7 → 36.4 tok/s. At three it gains 24% (77.7 → 96.6
aggregate), a three-row verify pass at 524,288 is 50.0 → 44.5 ms, and the
DFlash2 drafter runs 1.10–1.42× as fast, keeping as many of its drafts.
Past one row the GEMV is bound by its instructions, not by its bytes
(above), and IQ4_XS's thread needs fewer:

- Its indices are put in sequence order at load, so a thread's sixteen
  adjacent weights are two words. They become int8 table values with three
  `prmt` a word, once, for every row of the tile.
- A row's three activation planes are then one 16-byte load each. A Q4_K
  thread spans two sub-blocks sixteen elements apart, which takes twelve
  4-byte loads.
- A sub-block has one scale and no minimum, so a row costs one
  multiply-add, and the planes' sums go unread.

32 table values of up to 127 against 22-bit activations can pass 2^31, so
the dot is the exact per-plane sums joined in fp32,
`fma(h, 65536, 256 m + l)`. That fixes its rounding, which is what the
verify MMA shares with it bit for bit.

The same file is less accurate than a requantized Q4_K (KL from Q8_0
0.0272 against 0.0232) and more accurate than the published one (0.0511).
The table is in [Quantizations](#quantizations-of-the-weights).

## `muse-glimmer`: how many blocks a processor holds is part of a decode product

A matrix is a grid of blocks, and what a processor holds of them is set by
the registers the compiler took. The one-row IQ4_XS GEMV takes 79: six
blocks a processor, 432 on the card. The fused attention projection is 544,
so 112 of them were a second wave. With its registers bounded to eight blocks
(63) the matrix is on the card at once, 63.3 → 57.1 us, and the format with
fewer bytes is no longer the slower one there (Q4_K takes 58.6). Gate and up,
at 2,496 blocks, lose 3% to the same bound, so a matrix gets the bounded form
only if it fits with it and did not without (`GEMV_ONE_IQ4`).

Past one row a bound (`MUSE_RESIDENT`) hardly moves the registers, and what it
changes is the order the compiler puts the same operations in. That is not a
thing to reason about, and the narrow bench is no judge of it either: it had
three rows of IQ4_XS gain 2.9%, which the model lost (WHY NOT). So each width
has one only where whole steps were faster: IQ4_XS at two, four, seven and
eight rows, Q4_K at two and three. Both kernel sets in one process and taken in
turns, every round of four or five won, the logits the same bits:

| A step, ms | before | with |
| --- | ---: | ---: |
| IQ4_XS, one sequence at 2,048 | 27.36 | **27.10** |
| at 262,144 | 33.61 | **33.35** |
| four sequences at 2,048 | 36.98 | **35.08** |
| eight | 60.57 | **55.88** |
| a verify pass of two rows | 28.59 | **28.44** |
| of four | 36.60 | **34.89** |
| 16 layers in Q4_K, two sequences | 10.59 | **10.16** |
| three | 12.68 | **12.45** |

`nemochonk` contracts its dense matrices of Q4_K and IQ4_XS on the same
entries, so they were held to its steps too. Its IQ3_S file on one card, 1,000
tokens in, six rounds in turns, the same bits: 7.678 → 7.673 ms at one
sequence, 9.334 → **9.245** at two (6 of 6), 11.588 → 11.560 at three and
13.422 → 13.442 at four. That is level but for two sequences.

## `muse-glimmer`: a wide prefill is the library's, once the weight is binary16

A 2,048-row prefill pass was 89% one kernel, `hg_q4k_256`: the Q4_K
tensor-core GEMM ran the four projections at 54–59 TFLOP/s, its ceiling on
the 27B's shapes as well. cuBLASLt runs the same shapes at 86–95 over
binary16 weights, fp16 in and fp32 sums and out, as `hgemm`'s. The weights
are 14.6 GiB of Q4_K, which as binary16 would not fit beside the caches
(Clef's opt-in keeps resident copies; it is 9 B). But a matrix turned into
binary16 just before its contraction costs its bytes once at 490 GB/s, and
the contraction reads them 2,048 times over.

So a piece of 512 rows or more has each weight turned into binary16 in one
254 MiB scratch, the values `hgemm` would stage bit for bit
(`MuseKernels::q4k_half`), and contracted by the library, gate and up as
their two halves. `bench_muse_gemm`, a layer's four projections with the
conversion counted: 0.78× at 256 rows, 1.05× at 512, 1.35× at 1,024, 1.41×
at 2,048. In the model (`bench_muse`, three interleaved pairs): prefill
1.33–1.35× at one sequence and 1.40–1.42× at three from empty, 1.35× at
32K, 1.22× at 128K, where attention is a larger part of the pass.

**A card with memory to spare keeps what comes of it**, as `nemochonk` does
([below](#nemochonk-wide-dense-products-are-the-librarys-narrow-ones-go-together)).
The conversion is 2.5 ms a layer whatever the piece's width, and 46.9 GiB
would hold every layer's. So once a
server has all it loads, it sets aside what its slots are planned for — each
one's caches of a share of the context, its drafter's context, its images'
rows — and 2 GiB more, and what is left goes to matrices in binary16, one
after another (`kept.rs`). Decoding reads the blocks as before. An RTX 8000, IQ4_XS,
27.3 GiB kept (made in 0.12 s), four rounds in turns on one loaded model with
the copies used or not, CUDA events, the same logits to the bit:

| Prefill, ms | made each time | kept |
| --- | ---: | ---: |
| 512 tokens | 501.0 | **435.4** (1.15×) |
| 1,024 | 803.5 | **743.4** (1.08×) |
| 6,144 in pieces of 2,048 | 4,582 | **4,407** (1.04×) |
| 4,096 at 16,384 | 3,278 | **3,157** (1.04×) |

A step after them is level (27.22–27.84 ms, within 0.1% either way). What a
server has to spare is its context's to say. With the DFlash2 drafter loaded,
one slot of 32,768 keeps 27.7 GiB and three of 524,288 keep 8.1, by the
server's own log.

What is planned is not all that can be asked for. The scheduler lets a request
have more of the context than its share, those beside it still get caches of a
whole share each, and one that resumes a longer sequence has all of that one's
while the scheduler counts its own few blocks: in the worst case every slot
holds the whole context, and a reserve for that would leave most servers of
several slots nothing to keep. So the matrices make way instead. Before the
card is asked for a request's caches, its images' rows or a larger workspace,
they are dropped from the last until that much is free with 1 GiB beside it,
they count as free where kept conversations are weighed against a new one, and
what is dropped is turned into binary16 for each product again until the server
next starts. So the card is asked first whether all of them would be enough,
for the images' rows and the caches together and not for one after the other:
a request that it has no room for even then is refused, and costs none. An
encoder on demand gets the card as it was planned, nothing kept, and so does a
server whose pieces are under 512 rows, which never reach the library.

Served so, `-c 32768 -s 1` with the drafter, against the server from before
this and before an unread piece stopped early: three alternating pairs of
processes, six prompts of each length it had not seen, the medians' range to
the first token. 684 tokens 677–683 → **605–607 ms**, 1,288 tokens
1,146–1,157 → **1,085–1,087**, 7,463 tokens 5.98–6.01 → **5.69–5.70 s**.

Every plan is made with the pass, for every width a piece is padded to, a
multiple of 64 rows, so nothing is planned or allocated while it runs. The
library picks its summation order by shape, so a prefill row's bits depend
on its piece's width; on ordinary text the two routes agree at cosine
0.9999999 at every layer, as `hgemm` agrees with itself across a cut
(`a_wide_piece_through_the_library_follows_hgemm`).

## `muse-glimmer`: at depth a prefill pass is its full layers' attention, so skip what a whole tile does not need and fill the last wave

At 131,072 positions a full layer's 2,048-row prefill attention was 87.6
ms at 50–52 TFLOP/s, 1,200 ms of a 2,650 ms pass; at 524,288 it is most
of the pass. Two causes, each measured on the kernel alone
(`bench_muse_attn`):

- **The softmax was the masked one everywhere.** Every score of every
  tile was masked, scaled and exponentiated through `exp2f`'s range
  fix-up, and the 64 output accumulators were rescaled every 32 keys. A
  tile every row of the block sees whole — at depth, all but the last few
  — now skips the mask; the scale rides the exponent's subtraction as one
  `fma`; `ex2.approx.ftz` is the exponent; and the rescale is skipped when
  no row's maximum moved, a multiplication by exactly one. A full layer
  86.7–88.0 → 73.8–74.9 ms at 131,072.
- **The last wave.** 2,048 rows are 512 blocks, one an SM, 7.1 waves of
  72, and at depth every block costs the same: 2,304 rows took 3.4% longer
  than 2,048 for 12.5% more work. A block's keys are now cut into up to
  four runs, each leaving its rows' unnormalized output, maximum and
  normalizer, merged in run order by a second launch; how many is a
  function of the shape and the SM count (`MuseKernels::prefill_runs`),
  whole waves against the merge's traffic: 70.8, 68.3, 67.2 and 66.9 ms
  for one to four. Sliding layers keep one run.

Together a full layer is 87.6 → 67.1 ms at 131,072 (66 TFLOP/s) and 353.9
→ 271.5 at 524,288; in the model (`bench_muse 2048 32 1,3 131072`, three
interleaved pairs) prefill 770–774 → 873–876 tok/s at one sequence and
746–759 → 840 at three.

## `muse-glimmer`: a drafted step is verified in the decode step's own arithmetic

A DFlash2 block is checked by running `[token, drafts]` through the
trunk. Here that pass is a decode step's (`MusePass::verify`): the rows go
through the decode GEMV and the decode attention, which give a row the
same bits whatever rows are beside it, and each row's table segment
points at the one sequence's caches at its own position. A verify row's
logits are the bits a decode step there gives, so the drafter cannot
change a token — the same bits, not the same argmax within a tolerance
(`muse_dflash2.rs`). llama.cpp verifies in a batch that is not its decode
step's arithmetic, and its drafted text differs from its plain text on
four prompts of five.

The cost is the GEMV's, and it sets the draft count. A step's products —
52 layers' four and the head — are 26.3 ms at one row (`bench_muse_mma`,
best of three rounds of ten); at m rows against that, 1.07 at two, 1.20
at three, 1.75 at four, then 2.14, 2.65, 2.98, and 3.30 at eight. The
fourth row costs more than the second and third together, and no other
tile helps there (WHY NOT), so two drafts a step beat three and seven on
every prompt, and gating them on the drafter's confidence gained
nothing. The tensor-core product contracts eight rows at 1.66 of the
GEMV's one row (its own one row costs 1.10), but in another summation
order: a step verified through it would not be the plain step's bits. By
default it is the drafter's product, not the verifier's.

**Deep, the verify pass's rows share their keys in L2.** Each row of a
verify pass is a row of the decode attention, its splits a function of
its own depth; the rows of one pass, consecutive positions of one
sequence, read the same keys split for split. Launched row after row,
each read the sequence's full-layer cache from memory again: at
1,046,528 positions, 13.9 GB a row, so a pass of three rows took
103.3–103.4 ms against a decode step's 52.3, and a drafted request
there decoded at 16.46 tok/s against plain decoding's 19.1. The rows are
the grid's fastest dimension now, a part's blocks for every row launched
side by side, and three rows take 62.8–62.9 ms (1.20× a step, about what
they cost shallow), two 54.9–55.1; at 133,120, three rows 44.8–45.2 →
40.9–41.0. A block's arithmetic is unchanged, and so are the bits
(`bench_muse` with `LLMCUDA_BENCH_VERIFY`, three interleaved pairs, equal
logits checksums); the same request decodes the same 512 tokens at 28.07
tok/s ([one sequence of 1,048,576](#one-sequence-of-1048576-on-the-card)).

**Sequences that decode together do not draft.** Three sequences
verifying two drafts each would be nine rows, past the GEMV's eight, whose
eighth already costs 3.30 times one row's products. Taking turns, as each
sequence's own verify pass did at first, ran three sequences at 0.61–0.71
of plain decoding (WHY NOT). So a sequence drafts only while it is the one
sequence decoding. The others
step as one plain decode pass (`MusePass::decode_tapped`), tapped, and
each row's features go to its own sequence's drafter context
(`MuseDflash2::inject_many`, every matrix one product over all the rows).
The sequence that is left alone drafts on a context with no gap. The taps
and the injection are about fifteen narrow tensor-core products a step,
0.5 ms of 36: three sequences decode at 0.96–0.99 of plain, in the same
tokens.

**Batched, the tensor-core product verifies, and the decode step's bits
are given up for it** (`--spec-draft-batched`). Every sequence drafts:
the blocks are one drafter pass (`MuseDflash2::draft_many`, each block
masking, convolving and reading only its own rows and context), and every
sequence's token and drafts are one trunk pass on the tensor cores
(`MusePass::verify_many`, up to 16 rows, a table segment a row). That
product is the reference's bit for bit at any width, so a request's
tokens do not depend on what is beside it. But they are that product's,
which can break a near tie the other way from the GEMV. Its cost is what
makes it pay: a pass's products at four rows are 1.23 of a GEMV row
against the GEMV's 1.75, and at twelve rows 54–59 ms. Three sequences
with three drafts each decode at 1.24–1.55× plain, and one sequence at
three drafts 1.14–1.26× faster than two on the GEMV
([above](#dflash2-at-three-sequences)). It stays opt-in because it
changes what a request generates against plain decoding.

The tensor-core product (`mma.cuh`) stages every activation row of a
superblock in shared memory for each block's outputs. Past four rows that
staging is what a wide matrix pays for, so a matrix of at least 8,192
outputs takes blocks of eight warps there, staging once for 64 outputs
rather than 32. Over three interleaved pairs a pass's products took
0.86–0.95 of four warps' time at fifteen and sixteen rows and 0.90–1.01 at
twelve, the head 0.87–0.93 from eight rows; in the model, three batched
sequences (twelve-row passes) decoded 1.01–1.10× faster. o and down,
6,656 outputs, keep four (WHY NOT).

The drafter's share is small. nsys over a drafted code request at two
drafts (the 35 of its 112 windows the trace kept): a window — draft, verify, inject — is 40.5 ms of kernels, of which
the verify pass's GEMV is 31.8 and the rest of the pass 2.3; the drafter's
products on the integer tensor cores 4.8; its bf16 projections and the
selector's gate on the fp16 GEMM 0.9; its attention and glue 0.6; its
candidates 0.04. Two of those were the fp16 GEMM first and cost more than
they compute (WHY NOT): the narrow taps, keys and values (2.2 ms a window)
and a top-k of one block a row (0.9). A block is a row's
`[token, drafts]` only: the drafter's context is a sliding window over
2,048 positions of tapped rows, so its cost does not grow with the
sequence; a request that resumes a kept sequence starts it where it
resumes, since a prefix snapshot does not hold it.

Of the host a block asks one upload, its positions and its tokens, and one
wait, for its candidates and the selector's gates in page-locked memory. The
trunk's table is on the card, and the rows' embeddings are gathered there
(`muse_gather`). Dequantizing the committed token's row on the host, a copy a
mask row, and three copies to ordinary memory made a block 0.01 to 0.03 ms
slower: 6.484–6.501 ms against **6.474–6.475** at two drafts and 7.019–7.035
against **6.996–7.006** at three (three pairs of processes in turns, medians,
the same drafts).

## `hy_v4_flash`: choosing what a long context reads

A sparse layer scores every complete pool of a sequence under 16 indexer
heads for every row and reads the best 511. All numbers here are device time
of one layer by the bench's timing events, `bench_hy4_attn` on one RTX 8000
over synthetic keys and queries, not a model's.

**Scoring waited for itself.** 2,048 rows over 8,192 pools ran at 10 T
products/s. Every key in L1 changed nothing, nor did leaving the scores
unwritten; the products alone, operands in registers, ran at 38 T. What lay
between, in the order it was found (nsys, one kernel, 3.38 ms at first):

- one chain of sixteen dependent `mma`s and one load in flight. Two rows a
  warp over two octets of pools are four chains, and the next keys are asked
  for before the current are scored: 2.08 ms;
- a warp turns its queries at the start of each chunk, and a row that might
  not be there made each of those loads a branch, thirty-two waits end to
  end. Loading some row always, and weighting an absent one by zero, sends
  them together: 1.40 ms;
- a load took half of each of sixteen cache lines. Pool keys now lie eight
  pools together, so a warp's load is 512 bytes in a row (`hy_pool_at`):
  1.13 ms, and 1.01 with registers held to three warps a scheduler and
  chunks of 2,048 pools.

**A long sequence's scores are more than its keys.** A 2,048-row pass at a
million positions wrote 2.1 GB of them a layer and read them back to pick.
Past 8,192 pools none is kept: a sample of each row's pools gives it a floor
that at least 511 of all of them reach (`hy4_floor`), the scoring walk lists
only what reaches it (`hy4_scan`, about 1,700 of 262,144), and the pick is
made from the list (`hy4_choose`). Two properties make a guess safe:

- floors and picks are of one total order, the score and then the earlier
  pool, so a row of nothing but equal scores lists no more than another;
- a list that came out too long or too short is made again, from the 511th
  best it holds or from no floor. The picks are exact either way
  (`a_floor_guessed_wrong_costs_nothing_but_time`).

The sample is jittered: at one beat it saw 512 distinct keys of a cache that
repeated every 32,768 pools.

**A long run's picks are looked for in int8 and made in fp32.** The tensor
cores take int8 at twice the rate of binary16 (140 T products/s against 70
with operands in registers), and its keys are half the bytes. So 64 rows or
more of a sequence scan codes of eight bits (`hy4_sift_list`), which say of a
score where it lies to within a bound; only what may reach the floor is
listed, and what of that may reach the row's 511th best is scored as before
(`hy4_settle`). The picks are those of the fp32 scores, to the last one.

- The bound is Cauchy–Schwarz over the heads together: the score is off by at
  most the length of the worst subset's weighted query times that of what the
  key's codes lost, and the same of the query's own codes. That is
  two floats a row and two a pool. On text the worst error seen was a quarter
  of it.
- **Synthetic keys said a list of 4,088 was plenty; text overflowed it.** A
  model's pool keys share a mean longer than their spread. Coded as they
  were, 9,600 to 11,500 of 32,768 pools of a real pass came within the bound,
  by the same arithmetic on the host.
  The codes are of the keys less their mean, each element over the root of
  its deviation, from 512 of the pools a pass (`hy4_sift_frame`): 2,300 to
  3,500 a row, 5,600 at most, over three layers.
- What the 511th best of the first thousand scored does is the level the rest
  has to reach. The worst of the first 511 was used first, and one outlier
  among them put 31% of layer 21's rows back to scanning alone.
- A row's scores in units of its codes are read off an integer accumulator
  by a saturating multiply-add, and the sum over the heads goes round the
  lanes by halves, so that a lane ends with one score of 32 and few to look
  at.
- Four rows a warp and two blocks a multiprocessor, not eight and one: 1.38
  against 2.09 ms at 131,072 positions. Two warps to a scheduler cover little
  of each other's sums and counters, and beside the wide form every other
  kernel of the bench ran a fifth slower too, as at a lower clock.
- One pool of 16 is sampled at any depth, and past 262,144 positions a list
  has room for 16,368: by thinning the text's pools a list grows some 15% for
  twice as many.
- **A row that did not fit was scanned for alone, and a cache of zeros is all
  such rows.** One multiprocessor took all of its pools; with every key the
  same no list has room, and a pass of a model at a claimed depth went from
  2,448 to 1,567 tok/s at a million positions, and is at 2,565–2,575 now. The sample now says which
  lists will not fit, by how many of it are as near under the floor as the
  bound is wide. Those rows are left before they are listed, a warp of such
  rows walks nothing, and all that are left, for whatever reason, go through
  the binary16 sample, floor, scan and choice in one more pass over the card,
  by a list of them made on the device. So the worst case is the old way and
  the sample.
- The scan that takes rows from a list is a kernel of its own. With both in
  one the walk spilled more, and 8,191 pools took 993 us for 813.

The bench takes a captured pass with `real=`: queries, weights and pool keys
of 2,048 rows of text, here from position 131,072 for the first three depths
and from 1,042,432 for the others, which are its first pools. `equal=1` gives
every pool one key. The choice for 1,024 rows, a card's half, ms, three
alternating pairs:

| positions | layer 21, before | now | layer 41, before | now | all keys equal, before | now |
| --- | --- | --- | --- | --- | --- | --- |
| 33,280 | 1.48 | **0.90** | 1.47–1.48 | **0.85–0.86** | | |
| 36,864 | | | | | 2.15–2.16 | 2.28 |
| 65,536 | 2.20–2.43 | **1.18** | 2.42 | **1.09** | | |
| 131,072 | 2.91–3.38 | **1.69** | 2.95–3.46 | **1.32–1.58** | 3.80–4.01 | 4.18 |
| 262,144 | 5.60–5.61 | **2.69** | 5.59 | **2.52** | | |
| 524,288 | 8.96–10.0 | **4.82** | 8.95–9.97 | **4.57** | 9.59–9.78 | 8.80–10.2 |
| 1,044,480 | 16.6–16.8 | **7.67–8.60** | 16.8–17.0 | **7.65–8.51** | 15.4–15.6 | 16.1 |

A server reads 1,046,508 tokens of text in 373.7 and 374.2 s, and 406.0 and
408.5 without. One that made every choice both ways, waiting for the card
before and after each, took 57.9 s a card for the old and 34.0 for the new,
before rows that are left were taken together; 51 rows of a million were.

The codes and lists live in the scratch the scores had (64 MiB a card), so
nothing is held for them between layers.

**Two cards of a tensor split made every pick twice.** They have the same
pools and the same rows, so in a pass of 64 rows or more each picks for half
of them and gathers the other's, 2 MB a layer each way for 2,048 rows. The
picks are the same to the last one (`cards_that_share_a_selection_have_all_of_it`).
`bench_hy4`, 8,192 tokens at a depth, q8_0 caches, tok/s: at 262,144
**2,557 to 2,753**, at 524,288 **2,285 to 2,589**, at 1,000,000 **1,922 to
2,324**.

**A decode step's cards looked through the same pools.** A pass of fewer rows
than 64 is over before its picks could cross, but past 65,536 pools its scan
is not: 67 MB a layer at a million positions, which is the bus. So each card
lists what reaches the floor in its own run of the pools, the cards give each
other the lists, 32 KB a row and card, and both choose from all of them. A
row's list is the same entries in parts, and so are its picks
(`cards_that_share_a_decode_steps_scan_pick_the_same`). A sparse layer of a
step over two RTX 8000, 200 layers back to back, three rounds that agree to
0.5 us but for the first: at 65,536 pools and one row **103 to 92–97 us**, at
131,072 **119 to 97**, at 262,140 **173 to 125**; three rows there **191 to
147** and eight **294 to 229**. Three rows at 65,536 gain nothing (105). A
step of the whole model at a million positions went from **14.68 to 14.15 ms**
over three pairs. The layers are timed with the core clock up: a process that
has just started runs its first 0.2 s of them at 1,395 MHz and not 1,905, and
reads 188 to 140 us at 262,140 pools.

**A selection block was counting its own warps.** A pass of the threshold's
bisection had every thread read sixteen warps' three counts. They go through
as one packed word a warp, and a bisection ends at the first level that
exactly 511 reach: 744 → 475 us for 2,048 rows' picks from 8,192 pools.

## `hy_v4_flash`: a window is few enough keys to score at once

Every head of a position reads the same cache rows, 512 of them in a window
layer, and three layers in four are window layers. The read that takes any
number of keys gives each of nine warps 64 of a row's 576 elements and goes
down the keys 32 at a time, meeting at three barriers a step. In a wide pass
it ran at 9 T products/s with one block a multiprocessor and nothing to
cover a wait.

A wide pass now reads a window as two products with one softmax between
(`hy4_wide`). Each of eight warps has 64 of the 512 keys for 64 heads, the
scores in registers over all 576 elements; then the weights, half of them at
a time through shared memory; then each warp has 64 of the 512 output
elements for the same heads. A warp has 32 products in flight and a block
meets five times. 8.13–8.16 ms a layer became 2.7–2.8 at 2,048 rows (64
heads, `bench_hy4_attn`), and the two product loops run at 29 and 34 T/s.

What is left of it is mostly not products. By ablation, of 2.74 ms: 0.79
stay with both loops empty, of which 0.22 are the output's stores, 0.13 the
exponentials and 0.10 the block's first loads. With every key row in L1 it
is 8% faster.

A block a row has a multiprocessor to itself, so the rows of a launch should
fill whole waves: slices of 576 rows took 0.92 of the time of slices of 512.

## `hy_v4_flash`: many rows of one sequence read their window out of the latent

In the latent a row's product with a key is 576 numbers a head and with its
value 512, and every row pays `k_b` and `v_b` besides. The rows of a prompt
read nearly the same 512 keys: 2,048 of them no more than 2,559. So from 448
rows of one sequence on, a window layer takes those keys and values through
`k_b` and `v_b` once a head (`hy4_unfold`) and reads them at 256 numbers each
(`hy4_band`), which also writes the gated output; nothing is absorbed or
expanded. Whole layers back to back, `bench_hy4_attn whole=1`, one RTX 8000,
2,048 rows, medians of three interleaved pairs, us:

| Heads | Cache | In the latent | Out of it |
| --- | --- | --- | --- |
| 32, a card of two | binary16 | 2,590 | 1,712 |
| 32 | q8_0 | 2,816 | 1,739 |
| 32, output gate too | q8_0 | 2,939 | 1,981 |
| 64 | binary16 | 4,257 | 3,363 |
| 64 | q8_0 | 5,558 | 3,465 |

A run pays for the 512 keys before it, so a short one loses: at 384 rows of
32 heads 529 to 558, at 448 605 to 594 and in q8_0 648 to 584, at 128 rows
175 to 316. It takes 36 KB of scratch a key at 32 heads, 73 MB for 2,048
rows. What made the two kernels, by ablation:

- **One pass over the keys for 128 rows.** A block is 128 rows of a head;
  its warps hold 16 rows' queries and sums each, and 640 keys go by once for
  all of them by way of shared memory, sixteen a trip. Half of the warps run
  half a trip behind, so that a scheduler has one warp's products to cover the
  other's softmax: 975 us to 943.
- **The softmax was more than the products.** A row's weights are relative to
  a reference that follows its largest score only when that is ten powers of
  two ahead, so the sums are seldom rescaled, and the exponential is one
  `ex2.approx`: 1,099 us to 947.
- **Blocks that run together should want the same keys.** A block's trips
  begin at a tile's place modulo 64, not at the block's first.
- **Rows of 1,024 bytes in shared memory share their banks.** `k_b` and `v_b`
  are decoded for a block's 128 keys into a stage whose rows were 256 words
  apart; four words of padding a row took the unfold from 914 us to 735.
- **The card is at its power limit.** Both kernels run at 1.5 to 1.7 GHz, not
  1.9, so what is not done counts for more than what is hidden behind
  something else.

## `hy_v4_flash`: a read down a list was not its products

The read that takes a list of any length goes down it 32 keys a step, each
warp with a share of the contraction, its queries and sums in registers and
three barriers a step. At 2,048 rows of a sparse layer it took 14.6 ms where
the products are about 4. In one rewrite of it, removing every product left
94% of the time and putting every key in L1 97%. What went was found by
removing the rest a piece at a time (`bench_hy4_attn`, 32,768 positions):

- **Eight warps, and the next step's keys.** Nine warps with 64 of a row's
  elements put three on one scheduler of four; eight have 64 latent and 8
  key elements each, and hold the keys of the next step in registers from
  the step before: 10.4 ms, and one decoded row's read 51 → 36 us.
- **Keys turn between lanes, not through memory.** The scores want elements
  [16t, 16t + 16) of one key in a lane, the values elements [8g, 8g + 8) of
  two. Reading the values again, or turning the keys through shared memory,
  cost a quarter of the read; eight shuffles a tile do it, since a lane's
  sixteen elements are two output columns' eight: 8.7 ms.
- **What a position sees, once a block.** Twelve loads a step stood in 680
  instructions of places, bounds and branches. A word a pool in shared
  memory has its place in the cache and which of its members the row sees:
  7.6 ms, 19 T products/s.

Where the rows of a pass have no pool in common the bus is what is left: at
a million positions such a pass reads at 565 GB/s, 8.5 ms a layer. A q8_0
cache, 17/32 of the bytes, reads faster than a binary16 one already at
32,768 positions with most of the pools shared: 5.7 to 5.9 ms against 6.7
to 7.6.

A head's weights are summed by tile, and the sink's added last. Summed by
warp, a head's order depended on where in the block it stood, and a card's
run of the heads was the whole's only as far as rounding hid it.

## `hy_v4_flash`: a decode step is eight hundred short launches, so spread each over the card

A decoded token of Hy4.1-flash goes through 84 blocks, and its largest launch but the head reads 54 MB, 90 us at the card's rate, and most read next to nothing. So what a launch does before and after it streams counts as much as how it streams, and one launch that sits on one processor costs as much as a matrix. All on one RTX 8000, `bench_hy4_trunk`, eight launches back to back on a warmed card; a read that does nothing else is 608 GB/s and 2 us a launch.

- **The products** (`h4_gemv`; 5.77 GB a step at Q8_0). Every matrix that reads the same activations is in one launch, a block's three or four inputs each a wave or less alone. A warp that is through with its rows goes on to further ones, whose first weights are already on their way: rows here are as short as two steps, and a warp that ended with them would mostly be starting. 576 warps, eight rows at a time; more are slower, since what a processor's warps are reading no longer fits L1. And no launch parameter is indexed by a variable: that puts a copy of all 31 in every thread's local memory, **5 us a launch**. Together, three interleaved pairs: **14.9 to 10.8 ms** a step with whole layers and **8.9 to 6.5** with half of each.
- **The turn between two blocks** (norm of the output, write to four streams, the gate's eight products with them, the read, its norm) reads 432 KiB a row, which one processor takes 21 us over. The write and both later norms follow from 32 sums over the streams as they were, so 24 blocks take the sums over 128 channels each. A block leaves its row of them for the others, waits until everybody's carry the launch's number, and writes its channels, which it has in its registers still. **5.6 us**, 84 a step, where a second launch for the writes made it 9.5. Past eight rows a block a row fills the card and stays.
- **Routing**, 16 of 512, by sixteen warps that sort 32 each and merge, in place of sixteen maxima one after another: **12.8 to 3.6 us**, 41 a step.
- **The sum over the cards of a tensor split**, twice a layer, is inside the turn (`comm/joint.cuh`): each block of the turn sends its share of the output, reads the streams and the gate meanwhile, and takes the other card's when the reads are out. As a launch of its own it was some 19 us with its wait. `bench_hy4`, two cards: **15.15 to 14.6–14.9 ms** a step.
- **A step of several rows**, as one that checks drafts is, reads the same weights for all of them, and took 9.0 ms over what one row takes 6.5 for: a warp had four weight rows at a time in place of eight, so half as much on its way, and five rows were two tiles, each of which read everything. A warp now always has eight, and up to six rows are one tile of exactly as many; eight in one tile take what two of four do. The router's product had tiles of one and of eight, and has two and four. A step on two cards, ms by rows:

  | rows | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | products alone, one card, before | | 6.79 | 7.99 | 9.00 | 12.91 | 13.93 | 16.09 |
  | now | | 6.62 | 7.16 | 7.66 | | 9.31 | 11.26 |
  | the step, before | 14.69 | 17.31 | 21.25 | 25.42 | 32.08 | 36.03 | 43.53 |
  | now | 14.62 | 17.12 | 20.10 | 23.55 | 27.57 | 30.84 | 38.03 |
  | attention read in one step, and an expert read once for the rows that share it (`moe_low`, below) | 13.97 | 16.13 | 18.20 | 20.74 | 24.28 | 26.75 | 32.40 |
  | attention in three launches (next section), and a product beside it (below) | 13.41 | 15.73 | | 20.21 | | | 31.55 |
  | three more products beside others (below), and the turn in one launch | **12.99** | **15.43** | **17.40** | **19.76** | **22.95** | **24.91** | **31.02** |
- **What makes a product's input**, a norm or a join of 5 to 7 us that are nearly all a launch's edges, is done by every block of the product for itself while its first weights are on their way (`staged.cuh`). Three interleaved pairs: 14.53, 14.62, 14.67 to **14.39, 14.42, 14.51 ms** a step.
- **The output gate's product runs beside attention**, on a second stream. It is 26.7 MB of a window layer's 70, and needs only the block's input. Three things had to be so before it gained anything. It begins *behind* the queries' products: begun first, it took the bus from them, and the 5 MB that attention waits for went from 15 us to 45. It fits: the read had 229 registers a thread and 256 threads a block, most of a processor, so none of its blocks was placed until the product had ended; the kernels of the next section have half of that. And it was a large part: on kernels in five launches the chain had 47 us, of which two of its own products are now most. Four interleaved rounds in one process: 13.56–14.03 to **13.34–13.49 ms** a step of one row, 1% at two and four rows, nothing at eight.
- **So do three products that wait for little.** The indexer's head weights are 98 KB in one block, 26 us of a sparse layer that the queries' products cover. The router and the choice of experts need the feed-forward block's input alone, as its first products do. The n-gram embedding's keys and value, 25 MB, come from the pass's tokens and not from any layer, so they are made beside the experts of the layer before, which unpack more than they read. Five interleaved rounds in one process, ms a step of one row: 13.26–13.34 without, 13.20–13.29 with the first, 13.16–13.23 with the second, 13.05–13.10 with both and **12.94–13.01** with all three; of four rows 19.70–19.94 to **19.12–19.33**.

## `hy_v4_flash`: a wide pass is matrices again, so give each to the tensor cores whole

A prefill pass of 2,048 rows under the tensor split took 852 ms, by nsys, and three of its parts were not at the card's rate for want of the right kernel. `bench_hy4`, two RTX 8000, 16,384 tokens in passes of 2,048, two rounds a build:

| | s | tok/s |
| :--- | ---: | ---: |
| before | 6.79, 6.83 | 2,405 |
| the router and the indexer's head weights on `hgemm`, whose bf16 weights become binary16 exactly, in place of the GEMV for floats: 52 ms of the pass, for 6 GFLOP a layer | 6.47, 6.50 | 2,526 |
| every dense matrix turned into binary16 whole and contracted by cuBLASLt, as `muse-glimmer` does (above), in place of `hgemm`'s 51 TFLOP/s | 6.01, 6.02 | 2,724 |
| the parts of a block's output summed over the cards in binary16: 25 MB a sum at the link's 37 GB/s becomes half that | 5.83–5.89 | 2,797 |
| the experts' codebook formats at 32 rows of weights a warp (`moe_low`, below) | 5.69, 5.71 | 2,874 |
| the last product of a block in runs of 512 rows, and a run's sum on its way while the next is computed (below); four interleaved pairs in one process, 2,823–2,862 without | 5.52–5.58 | 2,948 |
| the windows read out of the latent, and the output's gate where they are (above); q8_0 caches, 3,012–3,022 without | 5.19–5.21 | **3,146–3,155** |

Each rounds a little more, or in another order, so each was measured by what it leaves in the caches (`hy4_quality`: 2,048 positions of this repository's text, all on the decode path, behind prompts read this way, against the same behind passes of eight rows):

| | passes of | KL median | mean | likeliest token alike |
| :--- | ---: | ---: | ---: | ---: |
| before | 2,048 / 1,000 | 0.0026 / 0.0027 | 0.027 / 0.044 | 1,943 / 1,944 |
| router | | 0.0027 / 0.0027 | 0.037 / 0.033 | 1,948 / 1,939 |
| library | | 0.0023 / 0.0023 | 0.027 / 0.029 | 1,958 / 1,963 |
| sum | | 0.0026 / 0.0023 | 0.040 / 0.024 | 1,941 / 1,945 |
| by runs | | 0.0025 / — | 0.033 / — | 1,953 / — |
| windows out of the latent | | 0.0025 / 0.0025 | 0.028 / 0.032 | 1,933 / 1,944 |

The experts' change is not in the table: it gives the same values. None of the others can be told from a prompt cut elsewhere. The means are a few positions in the same three passages every time, up to 14 nats at one: this model's sparse picks turn on little there, whichever way the prompt was read.

Caches in q8_0 cost no more than that: behind passes of eight rows the median is 0.0035 with 1,948 alike and a perplexity of 17.51 where the reference has 17.39, behind 2,048 rows 0.0033, 1,938 and 17.38. The same run twice is 0.000 at every position.

Of the 710 ms a pass took before the last line, by nsys: the experts 225, the dense products 184 (19 of it turning them into binary16), attention 160, the turns 66, the sums 48. Two cards under one power limit do not run at one clock: the one here is 6% behind the other on every kernel, which then waits.

**A sum over the cards that is to run beside a product cannot be a kernel.** The sums' 48 ms were processors waiting for a link. Given to a second stream, a run of rows behind the product of the next, they came to **0.5%**: a tensor-core product fills the processors, and the exchange and it wait for each other's blocks. So the product writes binary16, which is what the cards exchange; a copy engine takes a run of it to the other card, and a word behind it that says which run it was; and one kernel, once it sees the word, adds the two (`comm/runs.rs`). What is left of a sum on the processors is reading 12.6 MB twice and writing it once in fp32, and the last run's way: **3.8%** of prefill.

## `hy_v4_flash`: both cards of a tensor split had every row's streams

What lies between two blocks, the output's norm, its write to the four streams, the gate's products with them and the read, is of one row at a time and has no heads or channels to divide. So both cards did it for all 2,048 rows, 67 ms of a pass of 669 on each, and exchanged a block's output whole to be able to. Now each has the streams of half the rows (`divided.rs`). Of a block's output it makes the other's rows first and sends them while it makes its own, adds up its own alone, turns those, and sends the other the rows of the next block's input: as many bytes each way as before. A pass is 643 ms by nsys, with 39 and 42 ms of turns: more than half, for a launch of 341 or 683 rows leaves more of the card idle at its end than one of 2,048.

`bench_hy4`, tensor split, q8_0, 8,192 tokens a depth, three alternating pairs of two rounds, tok/s:

| Depth | both all | each half | |
| ---: | ---: | ---: | ---: |
| 0 | 3,170–3,175 | 3,323–3,334 | +4.9% |
| 32,768 | 3,063–3,067 | 3,208–3,212 | +4.7% |
| 131,072 | 3,000–3,006 | 3,138–3,145 | +4.6% |
| 262,144 | 2,917–2,926 | 3,053–3,058 | +4.6% |
| 524,288 | 2,777–2,779 | 2,896–2,902 | +4.3% |
| 1,000,000 | 2,565–2,574 | 2,664–2,671 | +3.8% |

2,048 tokens alone go from 3,298–3,336 to 3,506–3,519 (+5.6%). No bit changes: a turn's row knows nothing of the others, and the products are cut into the same runs (`streams_divided_between_two_cards_change_no_bit`). A server reads 194,737 tokens of text in 62.5 and 62.6 s for 65.3 twice, and 1,046,508 in 359.7 for 373.7 and 374.2.

A card waits less, but still waits: the two run at 1,500 and 1,600 MHz under one power limit, and the faster has 41 ms of a pass in which it waits for the other's part, 45 before. A decode step is not divided: its rows are few, and each of its turns is spread over the card already.

## `hy_v4_flash`: a decoded row is short of launches and round trips, not of products

One row's `k_b` and `v_b` are 16 MB a window layer, 28 to 29 us of the bus at
what one launch gets of it, and its read is a few hundred kilobytes and next
to no products. Yet the layer took 59 us in five launches, and a sparse one
at 32,768 positions 87 (`bench_hy4_attn whole=1`, whole layers back to back
on a warm card). What stood between was not work:

- **A launch is what waits, not what is a step.** One costs 2.5 to 3.3 us
  whatever it does. `k_b`, the cache rows, and what a sparse layer makes of
  its indexer's outputs need nothing of one another, so they are one launch
  (`front.cuh`); the splits of a read are added up by the kernel that reads
  them, as it stages them. Three launches are left.
- **What passes between two launches goes over the bus twice.** A read's
  partials were 1 MB a row in fp32, 2 in a sparse layer, and a megabyte left
  dirty costs 2.9 us. They are sixteen bits now, in steps of a split's
  largest element over 32767: binary16, the same bytes, took a layer's
  typical error from 0.45 to 0.72 half ulps, past the tests' 0.6.
- **A load that waits for a load is 2 to 4 thousand cycles on a busy bus.**
  So a narrow read has one step: a block asks for all 64 keys of its split
  together (`once.cuh`). The kernels hold 128 registers or fewer, two blocks
  a multiprocessor, which also leaves room for another kernel beside them.
- **The choice can be made while the scores are.** Up to 32,768 positions a
  scoring block counts its scores by their top twelve bits on a board; the
  block that chooses waits for the boards, not for the launch, and finds the
  511th among the few scores in one bin (`choice.cuh`). It must be resident
  with those it waits for, so the launch is cooperative. That is allowed only
  where every row is a sequence's own, since such a row scores no pool that
  its pass completes; the pools are then written by the read's launch.
- **A role that does not run still costs.** With the pools' or the choice's
  code in the same kernel, `k_b` and the read ran 2 to 2.6 us slower where
  neither was used, and marking the code `noinline` was worse. So there is a
  kernel for each set of roles.

What is left of a window layer is 28 to 29 us of weights and three launches.
Past 32,768 positions a sparse layer adds the scan of its pool keys, which is
the bus alone: at a million 117 of some 180 us on one card, and 61 of 124
where two share it.

## `hy_v4_flash`: a draft is checked as far as its next row pays

A verify pass is dear here. Each row routes to experts that the others only
partly share, so eight rows cost two passes of one and more. And how much of a
draft the model keeps differs by the text more than any fixed length can
serve. `bench_hy4_dfly` with `LLMCUDA_BENCH_TRACE`, DFly2.1 at Q8_0 against
IQ3_S, greedy, 250 positions a text (the tool calls 88); the chance that each
place is kept, given those before it were:

| Text | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tool calls | 0.98 | 0.99 | 0.96 | 0.95 | 0.97 | 0.96 | 0.99 |
| code, Python | 0.89 | 0.90 | 0.86 | 0.84 | 0.81 | 0.81 | 0.81 |
| SQL, explained | 0.94 | 0.89 | 0.86 | 0.87 | 0.85 | 0.81 | 0.77 |
| reasoning | 0.86 | 0.80 | 0.76 | 0.69 | 0.70 | 0.73 | 0.62 |
| reasoning, another | 0.90 | 0.80 | 0.76 | 0.73 | 0.80 | 0.72 | 0.70 |
| code, Rust | 0.88 | 0.80 | 0.74 | 0.71 | 0.76 | 0.77 | 0.73 |
| JSON | 0.84 | 0.83 | 0.82 | 0.83 | 0.84 | 0.82 | 0.79 |
| a file reviewed, 2,802 tokens in | 0.81 | 0.81 | 0.79 | 0.75 | 0.76 | 0.73 | 0.72 |
| explanation, Chinese | 0.78 | 0.75 | 0.71 | 0.70 | 0.67 | 0.71 | 0.71 |
| explanation, English | 0.71 | 0.63 | 0.48 | 0.47 | 0.56 | 0.57 |  |
| translation into French | 0.66 | 0.60 | 0.60 | 0.68 | 0.70 | 0.75 | 0.67 |
| an email | 0.62 | 0.53 | 0.48 | 0.56 | 0.55 | 0.58 |  |
| a story, English | 0.44 | 0.21 | 0.22 |  |  |  |  |
| a story, Chinese | 0.38 | 0.25 | 0.17 |  |  |  |  |

The drafter says how sure it is of each token, and says too much: over the
first seven texts (4,502 of 6,029 tokens it gave 0.9 or more), 0.98 said was
0.90 kept, 0.85 was 0.58, 0.75 was 0.48 and 0.55 was 0.38. In bf16 it is the
same, so that is not its own quantization. `sigmoid(0.81 logit - 1.0)` puts
it right, and does on a text that was left out of the fit.

And it can be wrong about a whole text. Of eleven drawn from the model, at
temperatures of 0.7 to 1.5, it gave the first token of a list of random words
0.44 on average, of which 0.04 was kept, and of a story at 1.5 0.53 and 0.03.
At 0.7 to 0.9 it is off by little more than greedily: by 0.24 over seven
prompts, against 0.20. With the fixed correction alone those two were served
at 0.82 and 0.80 of plain decoding.
What gives them away costs nothing: a step says what the model chose at the
first token, whether or not that was checked.

A pass of one to eight rows, each one's choice on the host, takes 14.0, 16.6,
18.4, 20.1, 22.8, 25.1, 27.7 and 30.0 ms, and a draft of one to seven tokens
1.94, 2.07, 2.23, 2.55, 2.93, 3.26 and 3.83 (two RTX 8000, a tensor split,
medians). What each way of choosing would have made of the traces at those
prices; tokens a second, the harmonic mean over the fourteen texts above and
the eleven drawn ones, by the most tokens a step may draft, where plain
decoding is 71.4:

| | At most | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| greedy | fixed | 93.6 | 107.0 | 110.5 | 103.3 | 97.5 | 91.4 | 84.5 |
| | by confidence | 93.4 | 108.0 | 114.5 | 114.1 | 113.1 | 112.6 | 110.5 |
| | the rule | 93.4 | 107.6 | 113.7 | 114.5 | 114.7 | 114.9 | 115.1 |
| drawn | fixed | 76.9 | 77.9 | 74.1 | 66.3 | 60.9 | 55.4 | 50.7 |
| | by confidence | 77.4 | 81.2 | 81.1 | 79.8 | 78.6 | 77.3 | 75.0 |
| | the rule | 81.1 | 85.3 | 85.5 | 85.6 | 85.8 | 85.7 | 85.8 |

- **Fixed** drafts and checks that many.
- **By confidence** drafts that many, and checks a row while the chance that
  it is kept, by the corrected confidence, is worth more than its time, at the
  rate the text has run at.
- **The rule** (`drafting::length::Lengths`) drafts one more than was worth checking
  of the last draft, so that a high limit costs nothing and no setting has to
  follow when a pass gets cheaper. It believes the confidence less where the
  first tokens of this text's drafts have done worse than a fifth below it,
  and where drafts have lately cost a tenth of a token a step more than they
  brought, goes twelve steps without one. The worst of the twenty-five is
  0.96 of plain decoding, where it would be 0.77. Both limits have slack for
  the texts that go well: without the fifth, a few misses by chance took code
  from 136 to 130 tokens a second, and with half the tenth a story went from
  77 to 73.

Served, a plain and a drafting server over the same weights on the cards and
asked in turn, the first changing: `llmcuda` with one slot, a tensor split over
two RTX 8000, at most seven drafts, 200 tokens an answer (the tool calls 94)
from the first streamed to the last, three rounds, medians and in brackets the
range where there is one. The other users of the machine were not stopped; one
round of "reasoning, another" met one. Greedy but where a temperature is given:

| Text | plain, tok/s | drafted | ratio |
| --- | ---: | ---: | ---: |
| tool calls | 70.2 (69.4–71.0) | 182.4 (180.0–183.8) | 2.59 (2.56–2.63) |
| code, Python | 72.3 (72.0–72.3) | 152.0 (151.1–152.4) | 2.10 (2.10–2.11) |
| SQL, explained | 71.6 (71.5–71.7) | 154.7 (153.4–154.8) | 2.16 (2.14–2.17) |
| reasoning | 71.8 (71.7–72.6) | 130.8 (130.7–131.9) | 1.82 |
| reasoning, another | 71.5 (71.0–71.8) | 132.9 (92.6–137.9) | 1.86 (1.30–1.92) |
| code, Rust | 72.2 (70.9–72.6) | 128.6 (123.7–133.5) | 1.78 (1.74–1.84) |
| JSON | 71.7 (71.7–72.4) | 119.7 (119.2–120.9) | 1.67 (1.66–1.67) |
| a file reviewed, 2,802 tokens in | 70.9 (70.8–71.1) | 117.4 (115.4–118.0) | 1.66 (1.62–1.67) |
| explanation, Chinese | 72.2 (72.1–72.2) | 113.9 (113.8–114.7) | 1.58 (1.58–1.59) |
| explanation, English | 71.9 (71.5–72.2) | 106.9 (106.7–107.0) | 1.49 (1.48–1.49) |
| translation into French | 70.0 (69.1–72.3) | 100.3 (97.9–105.0) | 1.43 (1.42–1.45) |
| an email | 71.9 (71.0–72.1) | 88.9 (86.3–89.0) | 1.23 (1.21–1.24) |
| a story, English | 72.1 | 78.5 (78.4–78.6) | 1.09 |
| a story, Chinese | 72.1 (70.0–72.5) | 73.0 (68.0–76.4) | 1.01 (0.97–1.05) |
| explanation, English, 26,011 tokens in | 70.3 (70.3–70.5) | 97.5 (97.5–97.7) | 1.39 |
| code, Python, at 0.7 (two rounds) | 68.9 (67.5–70.3) | 143.9 | 2.09 (2.05–2.13) |
| explanation, Chinese, at 0.8 | 69.7 (69.6–70.3) | 109.1 (105.7–109.3) | 1.56 (1.52–1.56) |
| a story, English, at 0.9 | 69.7 (67.9–70.7) | 79.4 (78.9–79.6) | 1.14 (1.12–1.16) |
| random hexadecimal, at 1.0 | 70.3 (69.8–70.4) | 86.7 (86.7–86.8) | 1.23 (1.23–1.24) |
| random words, at 1.2 | 70.0 (69.9–70.3) | 67.4 (67.3–67.6) | 0.96 (0.96–0.97) |
| a story, Chinese, at 1.5 | 70.6 (70.4–71.1) | 67.6 (67.2–67.7) | 0.95 (0.95–0.96) |

Over the fourteen greedy texts with a short prompt the harmonic mean of the
medians is 112.8 tokens a second for 71.6, **1.58×**. All 62 pairs of answers
in the table were the same text.

## `nemochonk`: a pick at depth keeps no scores either

Eight attention layers score every position for every row and read the best
2,048. In a 2,048-row pass at a million positions that was 1.57 s of 2.34:
the scores were written, 16 GB of them, and read back a digit at a time. The
way out is `hy_v4_flash`'s (above): a sample gives each row a floor
(`nemo_deep_floor`), the walk over the keys lists what reaches it
(`nemo_deep_scan`, 2,800 to 4,800 of 262,144 on real text), and the pick is
made from the list. The eight layers' picks on the inputs a real text of
262,144 tokens gave them, taken from the running model: **304 → 79 ms**. Of
16,384 rows' lists 18 differ from those before, each by one position whose
score ties with the one it replaced within the rounding of two orders of
summing.

This indexer has four heads of 128 over a key a position, so its walk is
bound by loads and not by products. A lane that took 64 adjacent bytes of a
key had each load of a warp touch 32 cache lines and use half of each; with
sixteen bytes from each quarter of the key it touches half as many, 11.1 →
8.0 ms a layer at 262,144.

**A pass of a few rows walks a sequence's keys once, and two cards half of them
each.** Such a pass still wrote every score and read them back, and it read the
keys for every row: 256 bytes a position, layer and row, 1.1 GB for one row
520,000 tokens in. A draft's rows read the keys that the row before them just
read. Split by tensor, both cards did all of it. Now it has the wide pass's
method (`few.cuh`): the rows of a sequence are scored together on the tensor
cores, four for the loads of one, and deep in, each card walks half of the
positions and lists what reaches a floor that both have made alike, some 2,000
entries, which go to the other card in the launch that chooses. The picks are
the best of one total order over scores that do not depend on the kernel, so
they are the same on one card and on two, and for a row alone. Us a layer,
made-up keys (`bench_nemo_pick`), `2+2+2` being three sequences with two rows
each:

| Positions, rows | every score | one walk | half on each of two cards |
| --- | ---: | ---: | ---: |
| 8,000, `1` | 37.5 | **26.1** | |
| 32,768, `1` | 55.1 | 51.4 | |
| 32,768, `2+2+2` | 114.8 | 78.8 | **77.0** |
| 520,000, `1` | 286 | 266 | **175** |
| 520,000, `4` | 1,083 | 270 | **178** |
| 520,000, `2+2+2` | 1,609 | 725 | **417** |

In the model, `MXFP4_MOE` over two cards by tensor with `q8_0` caches
(`bench_nemo_mtp`), ms a pass:

| Tokens in | | 1 row | 2 | 3 | 4 | 5 | 6 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,044 | before | 6.58 | 7.75 | 8.59 | 9.57 | 9.65 | 10.07 |
| | after | 6.55 | 7.73 | 8.58 | 9.54 | 9.59 | 10.07 |
| 262,140 | before | 8.05 | 10.43 | 12.30 | 14.15 | 16.34 | 18.20 |
| | after | **7.55** | **8.82** | **9.74** | **10.57** | **12.43** | **13.22** |
| 519,996 | before | 9.09 | 12.57 | 15.43 | 18.46 | 21.57 | 24.43 |
| | after | **8.02** | **9.34** | **10.26** | **11.00** | **13.49** | **14.31** |

Through the server, three slots of 614,400, drafting, three questions to texts
that are read, 300 greedy tokens each, one load of either; tok/s in all while
all of them write:

| Tokens in each | Writing | before | after | |
| ---: | ---: | ---: | ---: | ---: |
| 135,572 | 1 | 167–173 | 182–196 | +12% |
| | 2 | 240–248 | 269–277 | +12% |
| | 3 | 297–305 | 334–353 | +14% |
| 520,596 | 1 | 120–126 | 169–180 | +40% |
| | 2 | 166–169 | 242–246 | +45% |
| | 3 | 192–197 | 299–306 | +55% |

**A lane has two heads of one row, not one head of two.** What the lanes of a
warp have of a score, the products of its four heads, met in three exchanges,
and with the products taken out the walk still took 2.5 of its 4.5 ms. With a
row's heads two to a lane one exchange does. A wide pass's walk also loads its
keys once a block, into shared memory, and has eight warps in one where the
registers held the keys of four. A prompt's 1,024 rows, a card's half of a
pass, ms a layer for the whole pick, made-up keys (`bench_nemo_pick wide=1024`):
1.25 → 1.10 at 32,768 positions, 4.67 → 4.34 at 262,144 and 8.6–9.0 → 7.9–8.0 at
520,000, the same picks. A narrow pass's gain 1% by it. Eight lanes load at a
time, of two places, and wanted the same half of shared memory's 32 banks of
both; with an odd place's fours exchanged in pairs they do not: 1.09 → 0.98,
4.36 → 4.06 and 7.92 → 7.42, three interleaved pairs.

**A threshold is found from the range that the keys have.** A floor and a choice
each settled one two bits at a time, sixteen rounds of a block's 512 threads: a
floor took 23 us. A histogram of 2,048 bins over the range from the least key to the largest
settles eleven bits, so two or three rounds do, and a floor, which may be a
little low, takes one. A floor's range begins at the least of its threads'
largest keys, for most of a sample is far below and much of it equal, which
would all count into one bin. What has room in a list, up to 8,184 positions,
needs no floor at all.

## `nemochonk`: wide dense products are the library's, narrow ones go together

Of a 2,048-row pass 250 ms were dense products on `hgemm`, which unpacks a
low-bit matrix a tile at a time and runs this model's shapes at 20 to 30 T
products/s, where cuBLASLt runs them at 41 to 54 over binary16. As for
`muse-glimmer` (above), a matrix with both sides over 768 is turned into
binary16 just before its product, 0.14 ms for 9,216 × 3,072, in a 57 MB
scratch that the plan counts; `hgemm` keeps passes under 512 rows, the thin
bf16 matrices and the experts. In the model at 32,768 tokens, three
interleaved rounds: 3,001 → 3,542 tok/s.

**A card with memory to spare keeps what comes of that.** The matrices of a pass
are turned into binary16 again for every 2,048 rows of a prompt, 10.7 ms of
some 290 on each of two cards, at 86% of what the bus gives. So once a server
has all it loads, it sets aside what its slots are planned for, each one's
caches of a share of the context and its states, and 2 GiB more, and
what is left goes to the matrices in binary16, one after another
(`kept.rs`); decoding reads the blocks as before. `MXFP4_MOE` over two cards
takes 3.4 GiB on each for all of them. A pass of 2,048 rows, 32,768 tokens in,
two loads of each in mirrored order: 289.3 and 290.5 → **280.2 and 280.5 ms**,
to the bit the same logits.

That is not a reservation for all that can be asked for, no more than
[`muse-glimmer`'s](#muse-glimmer-a-wide-prefill-is-the-librarys-once-the-weight-is-binary16):
a request may be longer than its share, those beside it get a whole share each,
and one that resumes a longer sequence has all of that one's caches. So the
matrices make way. Before the cards are asked for more than was planned, a card
that is short drops its matrices from the last, 1 GiB at a time, until it has
what is asked and 1 GiB beside it. Before the first goes every card is asked
whether it will have its part with all of them gone, and if one will not the
request is refused and none goes from any. Where kept conversations are weighed
against a new one, each card for its own layers' part of them, the matrices
count as free. Every card comes to the end of its work before the first matrix
goes, for two that divide the layers read theirs in passes that wait for each
other. What was dropped is turned into binary16 for each product again, to the
same bits. While every sequence that runs, every one that is kept and the new
one have a share each at most, none of this is asked: their room was set aside,
and the question would wait for the passes under way. One that is longer,
running or kept, has it asked for each that comes after it, of whatever length.
A server whose pieces are under 512 rows keeps none, for they never reach the
library. An encoder on demand changes nothing here, for it works in a pass's
scratch.

A decode step has the opposite trouble. It was 1,078 launches, most of them
a layer's projections: matrices that read the same row, each too small to
fill the card. Up to six are one launch now (`nemo_stack`), a block having
rows of one of them and doing what that matrix's own launch did, to the bit:
91.9 → 100.0 tok/s. Which matrix a block has is picked by comparing constants
and not by indexing the parameters, for `hy4_trunk`'s reason: an index into
them is a copy of them all in every thread's local memory.

Q6_K, which only llama.cpp's own mixes put there, has kernels of its own
without the codebook formats. With all in one the kernel for one row takes
128 registers and not 96, and `Q4_K_M` over two cards decoded 0.6 to 0.8%
slower: the medians of three rounds at three lengths, in both of two
interleaved pairs.

Matrices in Q8_0 and floats alone, which are all that an `MXFP4_MOE` file has
outside its experts, have kernels of their own for one row and for four
(`plain.cuh`). Q8_0 needs no unpacking, so such a launch is reads and what it
waits for between them, and the registers that the other formats' unpacking
takes go into waiting less. One row asks for the weights of a trip a trip
ahead. Four ask for everything a trip reads before they wait for the first of
it. How many blocks a processor holds is as much of it: five with one row and
three with four, which the kernels are compiled for, and more of either is
slower. One RTX 8000, half of a layer's matrices, us a launch
(`bench_nemo_gemv`), and ms a pass of a tensor split (`bench_nemo_mtp` behind
3,227 tokens, two loads of each in the order old, new, new, old, medians of
six):

| | one row | four rows |
| --- | ---: | ---: |
| a recurrent layer's projections, 30 MB | 58.5 → 54.4 | 58.2 → 57.3 |
| an attention layer's, 15 MB | 32.7 → 30.0 | 33.8 → 32.5 |
| a dense block's, 20 MB each, up | as it was | 48.4 → 40.7 |
| and down | as it was | 46.4 → 39.6 |
| **a pass** | **7.05 → 6.91** | **10.26 → 9.99** |

A matrix that is launched by itself asks a trip ahead too where it meets one
row (`nemo_gemv_q8_r1`). In the stack's kernel that had brought nothing for one
matrix, but its own launch does not have to find which matrix a block has. Us a
launch, 3,072 rows of 4,096, 2,048 and 768 columns: 26.3 → 25.1, 14.5 → 13.9 and
7.0 → 6.6. The indexer's queries, 512 rows of 3,072, are fewer blocks than there
are processors and only wait: 9.9 → 5.9. So does the product that has the
streams' step in its launch (`nemo_last`). `bench_nemo_mtp`, `MXFP4_MOE` over two
cards by tensor, a pass of one row, three rounds of a load each in changing
order, the ranges, ms:

| Tokens in | as it was | by itself | with its step too |
| ---: | ---: | ---: | ---: |
| 3,223 | 6.85 | 6.80–6.81 | **6.78–6.79** |
| 262,136 | 7.49–7.50 | 7.45–7.46 | **7.43–7.44** |

## `nemochonk`: a prompt's piece ends where nothing more of it is read

As on HIP ([above](#qwen4exp-and-muse-glimmer-a-piece-nobody-samples-from-stops-at-the-last-layers-caches)),
only a prompt's last piece is sampled from. The last layer here is a recurrent
one, so an earlier piece has to go through its convolution and its scan, whose
history and state the next piece begins with. What it reads out, the gate on
that, the output projection, the dense block of 12,288 behind it and the
streams' last step feed nobody, and `NemoCards::read` leaves them out. An MTP
block reads the trunk's last row at every position, so with one loaded every
piece still runs whole, and this brings nothing.

`MXFP4_MOE` over two cards by tensor, `q8_0`, dense weights kept in binary16,
no block, 16,384 tokens in passes of 2,048 (`bench_nemo_read`, both ways in
turns, three loads, the medians of three): 7,465, 7,439 and 7,436 → **7,540,
7,522 and 7,525 tok/s**, the same logits to the bit. A prompt of one pass gains
nothing.

**Two cards with half of every layer read a token's embedding once.** The table
is in host memory and its rows are turned into fp32 there, and each card's pass
did it for itself, the second after the first. Both take one reading now. Longer
prompts do not show it, for the host is ahead of the cards there; one pass of
2,044 tokens does, three loads of each in turns, medians without a load's first:
7,556, 7,465 and 7,561 → **7,815, 7,650 and 7,680 tok/s**.

## `nemochonk`: a recurrent layer of 24 heads is short of warps, not of lanes

A narrow pass walks its rows one after another with the state in registers
(`nemo_turn`), so 24 heads of 64 columns are 192 warps, fewer than the card has
schedulers, and whatever a warp waits for is time. Wide passes were walked so
too, before [their chunks](#nemochonk-a-prompts-recurrence-is-a-chain-of-chunks),
and what made that 4.70 → 1.75 ms for 2,048 rows is what the narrow walk has
left of it:

- **one sum a token.** A token has three keys, each corrected against the
  state its predecessors left, and then a query: four sums over the lanes,
  each waiting for the last. But what a key sees of the correction before it
  is that correction times the product of the two keys. With those products
  taken once a row all four sums are of the state as the token finds it, and go
  together;
- **a warp reads a key once.** Its four columns had eight lanes each, so every
  key was read four times. Now a lane has the same rows of every column, and a
  column's sums are folded into a team of lanes (as `gdn_scan_prefill_fold`).
  Then eight columns a warp are better than four: one warp a scheduler with
  twice the work, and nobody shares.

A row is one launch and not four: 14.1 → 7.8 us a layer, the same bits. With
the router below, a step at 32,768 tokens went from 99.6 to 103.6 tok/s.

## `nemochonk`: a prompt's recurrence is a chain of chunks

A walk takes as long for half of the heads as for all, 1.2 ms a layer for 2,048
rows, on a card that is nearly idle meanwhile. Beside the experts it stretched
to 2.9 ms and cost them some 0.6, and the twelve recurrent layers without
experts had nothing to put beside it: some 27 of a pass's 277 ms, split by
tensor.

What a row does to the state is linear in it, and so is what sixteen rows do.
All but the state's own part of that is known before the state is: the products
of the rows' keys with each other, what each step's correction does to the ones
after it, the decays. `nemo_chunk` makes these, all of a pass's chunks at once
on the whole card. What is left to go one after another (`nemo_chain`) is four
products a chunk, on the tensor cores. The query's read is no case of its own:
it is a fourth step at the rate 1 toward 0, which the state is never given.

The derivation is that of the chunked Gated DeltaNet
([which was not worth it there](#prefill-no-gdn-chunking-and-wider-passes), on
fp32 cores and with 32 heads of 128 columns). One layer's real inputs, 2,048
rows, one RTX 8000, a program of its own, us:

| | convolution and scan | chunks and chain | |
| --- | ---: | ---: | ---: |
| 12 heads, a card's of a tensor split | 293 + 1,010 | **240 + 266** | 2.6× |
| 24 heads | 580 + 1,086 | **444 + 270** | 2.3× |

What it took, in the order found:

- **No warp tells another anything.** A warp has sixteen columns of the state
  whole. A tensor-core product leaves its sums in the lanes where the next one
  wants its first operand, so the chain needs no sum over lanes and no shared
  memory but for what comes from outside.
- **Little code.** The first form of the chunks' kernel, unrolled, was 13,456
  instructions and took 640 us for twelve heads. With its loads taken out it was
  still at three quarters of that, and without most of its arithmetic too at two
  thirds: it waited for its own code. It is loops now, 3,192 instructions. What
  an idle warp does beside the others counts too: how far a chunk's tokens are
  apart in size, below, was 11 us for twelve heads and 16 for 24 with its loops
  unrolled, and is 2 to 5 as they are.
- **Fewer bytes, not fewer products.** The chunks' kernel could make all that
  the chain adds, 44 KB a head and chunk; the keys, the values and the solved
  triangles are 27, for a sixth more products in the chain. The kernel is bound
  by memory, and is faster now than the convolution alone was, which wrote
  45 KB in fp32.
- **Two halves.** A chunk's 48 steps are a triangular system. Solved as two of
  24 with a product between them it is a third of the work, on the two warps
  that have it.
- **Decays are multiplied, never divided or subtracted.** Tokens with a log
  decay of -50,000 are in real text.
- **Everything times powers of two.** Values and a state that binary16 holds can
  be too far apart for it: 40,000 where the state has -40,000 is a correction of
  40,000 at the rate one half, by way of a difference of 80,000, which was
  infinite and then no number, in its neighbours too. The rule is linear, so what
  is multiplied may be times a power of two, a chunk three: of the state as it is
  read, of the differences, and of the state as it is left. They come from bounds
  that are kept from chunk to chunk: a step adds no more to the square of a
  column's norm than the square of its value times its rate, so sixteen tokens
  add at most seven times the largest value times the root of its rate. Times the
  rate itself is no bound: many small steps along one key pass it, and then
  binary16. That a chunk has its own is what a state that is forgotten asks for.
  One for the whole pass was 20 us less, and a state of ten million left nothing
  of the values behind it.
- **What no power of two mends is walked.** A chunk's tokens share the product
  that solves it, and what is rounded of a large one may be more than all there
  is of a small one: on either side of a great decay, before a value far larger
  than the state, or beside one that next to nothing is taken of. So what the
  chunk works with is held against what the state can be at each of its tokens.
  Where it is over 1,024 times that, the chunk goes a token at a time in fp32:
  17 us and not 2. To ask for its end alone is not enough. What was read of a
  state of 0.37 was 2.6% off when a step to 1e10 came later in the chunk.
- **The bound of a state is no reason to take a chunk at once.** It grows by
  more than the state does, 227 for a step that leaves 1, and then lets the next
  chunk through for a state that is not there. Measured after every chunk it is
  exact, for 12 us of 270; measured only where it would matter, which is nowhere
  in six layers' real inputs, for 16, for the loop then has a branch to wait at.
  So a chunk's steps have to be near enough to each other by themselves. What a
  step is counted as giving the state is its value times its rate and its key's
  square: along a key of zeros one to 2^27 gives nothing, and had vouched for a
  chunk in which another step was lost. The bound can only have one walked that
  need not be. In six layers' real inputs none is, at a limit of 512 neither,
  and in the ten prompts of text below 15 of 9.8 million were: where a chunk's
  first token gives the state next to nothing.
- **A rate's power of two stays out of the triangle.** A rate of 2.8e-8 is
  nothing in binary16, and one of 1e-6 is a few per cent off, the same way in
  every chunk. Real text has them: in the ten prompts one chunk of a head in 750
  has a rate under 2^-14, nearly all of them in layer 1, where one head has one
  in every chunk. To walk those takes that layer's chain from 264 us to 2,146.
  The rate is a factor of a whole column of the triangle, so its power of two
  goes to what the column is multiplied by instead, which the chain has in fp32:
  3 us.
- **A state that grows is not the model's.** What is rounded of a key or a value
  grows with it, and is all that is left when a step takes the state back. The
  loader refuses a file with a factor of a decay above zero; the kernels walk
  such a chunk, which keeps it finite and no more.
- **One loop for the warps that bring and those that work.** They meet at one
  barrier, which all reach. A load that is made only if a lane has something to
  load keeps its registers for as long as the loop runs, for all warps: 44 of
  them, and 23 us, until those lanes loaded what they did not need.

The operands are rounded to binary16 once each and the state is added to in
fp32. Against the reference in fp64, six layers' real inputs, the output is
within 7e-4 of its largest value and the state within 4e-4, one less the cosine
at most 8e-8 and 6e-8. That is the size of what the next product does to the
output, which reads it in binary16. It was not seen to add up: on the random
inputs of `nemochonk_rows_differential` a pass of 4,000 rows is as near as one
of 150. The worst inputs found are of one key at every step, where a chunk's
corrections mostly undo each other. There the state was as far off as 4.4e-3 and
3.6e-6, after 16 rows as after 4,000, and the output no further than elsewhere.
In the whole model, 256 tokens of real text behind each of ten prompts of 8,192
or 32,768, `MXFP4_MOE`, against the scan:

| | Divergence, mean, nats | Loss of the next token | Likeliest token the same |
| --- | ---: | ---: | ---: |
| the scan | | 1.6120 | |
| the scan, prompts in passes of 1,024 and not 2,048 | 8.2e-4 | 1.6121 | 98.5% |
| chunks | 1.0e-3 | 1.6117 | 98.4% |

`bench_nemo_mtp`, `MXFP4_MOE` with `q8_0` caches and the MTP block loaded, three
loads of each in turns, two readings a load and one of the longest, tok/s; the
gain is that of the medians:

| Prompt | Split by | before | after | |
| ---: | --- | ---: | ---: | ---: |
| 16,380 | tensor | 7,219–7,288 | **7,667–7,799** | +6.2% |
| 16,380 | layer | 7,347–7,409 | **7,726–7,830** | +5.3% |
| 32,764 | tensor | 7,241–7,332 | **7,693–7,802** | +6.6% |
| 32,764 | layer | 7,811–7,904 | **8,262–8,362** | +5.8% |
| 262,140 | tensor | 6,912–6,938 | **7,345–7,372** | +6.2% |
| 262,140 | layer | 7,813–7,832 | **8,251–8,272** | +5.6% |

A pass of one to six rows, which has none of it, takes what it did.

## `nemochonk`: a router picks once

Ten experts of 512 were ten tournaments, one after another. The sixteen
warps' best keys bound the tenth from below, and the few dozen experts that
reach it are ranked against each other at once: 15.2 → 5.1 us for one row,
271 → 54 for 2,048, the same picks and weights to the bit.

## `nemochonk`: what a step of one row does between its products

nsys, 32 steps in a row, binary16, the weights borrowed from another process
(which costs decode a few per cent): of a step at 262,144 tokens 4.0% was
time between launches and 16.7% launches under 10 us; at 1,040,000, 3.3% and
12.8%. The host has little of it, 36 us between one step and the next. The
largest group of short neighbours stood in the 28 expert layers, and two
pairs there wait for the same launch: the norm and the quantizing of what it
writes, the router and the quantizing of what the picked experts read. Each
pair is one launch now (`nemo_norm`, `nemo_route_quant`): 661 → 605 launches
a step, 0.9–1.6% more tok/s at 32,768 and 0.8–1.2% at 262,144 in three
interleaved pairs each, the same bits. At 262,144 tokens 4.0% and 16.0% are
left, the largest group 0.32 ms.

## `nemochonk`: a drafted row needs a step's own bits, down to how its sum is split

A pass of one to four rows takes 8.92, 11.70, 14.30 and 16.95 ms, each row's
choice on the host, and a draft of one to three tokens 1.13, 2.24 and 3.36
(434 tokens in, medians of 25, one RTX 8000). So a step with one draft pays
when the model keeps 44% of them, and each further token when the draft is kept
that far as often. Four rows are the widest pass in a step's own arithmetic.

**The rows of a pass were not the rows of its steps.** The experts, the
products and the recurrent layers of a narrow pass give each row the bits it
has alone. Attention did not: a decoded row's 2,048 positions are dealt to up
to 32 blocks, a warp's sums added at the end, and into how many was chosen from
the pass's last position. A row in front of a multiple of 64 positions, with
one behind it, was cut another way than by itself, and its sum came in another
order. The logits differed in the last bits, and four of twelve answers of 400
tokens took another word at a near tie. A row is now dealt as it would be
alone, whatever is beside it, and the short ones leave their share of the
launch idle. A decode step's bits and time are what they were, and over the
seven runs since then of 300 to 400 rows, drafts right and wrong, none
differs.

**What a draft leaves is taken back by keeping, not by copying.** A pass that
verifies writes each recurrent layer's state after every one of its rows,
because the scan has it in registers there, and the state of the last row that
stands becomes the sequence's. Copying 30 MiB before a pass and running the
kept rows again, which is what a state like this usually costs, would be a
second pass wherever a draft misses.

**The model's own head and embedding serve the block.** Its file repeats both
in Q8_0. Of three tokens drafted at each of 197 places of a greedy text, those
that were the text's:

| | code | prose | maths | tool calls | Chinese | an edit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| the file's head | 1.54 | 1.13 | 1.73 | 1.21 | 0.66 | 1.38 |
| the model's, in Q4_K | 1.55 | 1.16 | 1.73 | 1.18 | 0.67 | 1.41 |

**How long a draft is** is the rule that Hy4.1-flash's drafts go by
([above](#hy_v4_flash-a-draft-is-checked-as-far-as-its-next-row-pays)), with
this block's prices and correction, `sigmoid(0.75 logit - 0.51)`: of the tokens
it gives 0.75 the model chose 0.55, and of those it gives 0.95 or more 0.93. The
block drafts a token at a time, so it is also asked after each whether another
would still pay. Replayed over the traces of those six texts at the prices
above, against plain decoding: the rule 1.17, the best fixed way (one token,
verified when it is given 0.4) 1.16, two whatever they are given 1.04.

## `nemochonk`: sequences that decode together read the weights once

A step of one row is mostly weights read for that one row. Four rows of one
text, which drafting made cheap, take 1.9 times one row's time and not four,
and nothing in a product, a norm or a router asks whose a row is. What asks is
the recurrent layers, whose state is a sequence's, and the attention, whose
keys and values are. So a narrow pass takes the next token of each of a few
sequences, four when this was measured and six now: a recurrent layer runs a block a head of each sequence, and a
row of attention scores, picks and reads the cache it names. Two sequences
write 1.22 to 1.45 times as much in all as when they took turns, each with its
own drafts, and four 1.44 to 1.82 times.

What three more rows cost at 2,048 tokens, by nsys: 9.50 ms of kernels in a
pass of one row and 18.54 in one of four sequences. Of the 9.0 between them
3.7 are routed experts, which each row picks for itself (1.6 → 5.3), and 4.7
the products of the projections and the head, which read a matrix once but
unpack it into more sums. Recurrent layers and attention are 0.5. Four rows of
one text are 17.75, for they pick more of the same experts. At depth it is the
indexer: every position of a sequence's own cache is scored for its rows
([above](#nemochonk-a-pick-at-depth-keeps-no-scores-either)).

**A row has the bits it has alone**, for the reason a drafted row has them
(above): its sums are split as its own position says, not the pass's. So a
sequence's tokens are the same whoever joins or leaves.

**An address in a struct costs more than the pointer it stands for.** The
caches' addresses go with the launch, one a row, so nothing is written to the
card for a step. The first form made one sequence alone 1% slower at 2,048
tokens and more at depth, for two reasons that show only in the PTX: an
address that is an integer until it is cast gives generic loads (`ld` for
`ld.global.nc`), and picking a row's entry with an index known at run time
copies the struct to every thread's stack. The addresses are offsets now from a
pointer argument that is null, and the entry is picked by comparing constants.
The loads are what they were, and so is the time.

**Beside one other sequence a draft still pays.** A
pass of one to four sequences takes 9.32, 12.41, 15.18 and 19.3 ms at 2,048
tokens: the third row is the cheapest and the fourth the dearest. Two
sequences leave two rows, and the MTP block drafts for both at once for a
fifth more than for one. Replayed over the traces of four texts, one draft
each, verified when it is given 0.7: 1.083 of the undrafted pass at 2,048
tokens and 1.046 at 600,000. Two servers with it and without, in turns: 1.07
to 1.15 for code from 2,300 to 592,000 tokens, and for a story 1.09 at 2,300,
1.07 at 34,600, 1.03 at 299,000 and 0.99 at 592,000. In the server the likeliest draft has the
first free row, and each has one only while it is expected to bring more than
its time does at the rate that both texts run at.

**Beside two others too, once a pass has six rows.** Three sequences left one
row free of four, and one row does not pay for drafting for three (WHY NOT). Of
six they leave three. What that takes is kernels for five and for six rows; the
states to go back to are three as before, for the last row of a sequence needs
none. `MXFP4_MOE` over two cards by tensor, 3,225 tokens in
(`bench_nemo_mtp`), ms a pass of one to six rows: 6.96, 8.16, 9.14, 10.02, 10.90
and 11.57. A row more costs 0.7 to 1.0 once there are three, and drafting a
token each for three sequences 1.21 for 1.12 for one. Two servers, with it and
without, in the order old, new, new, old, three greedy texts at once, tok/s in
all; the same of `Q4_K_M`, for which a row more costs 1.4 to 1.9 ms:

| | without | with | | `Q4_K_M` without | with | |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| questions about 1,672 tokens each, 1,933 for `Q4_K_M` | 316–318 | 366–385 | +19% | 293–297 | 318–321 | +8% |
| about 6,266 each, 7,351 | 304 | 351–354 | +16% | 289–290 | 304 | +5% |
| about 29,839 each | | | | 281–282 | 292–297 | +5% |
| code, an edit, maths | 315–316 | 387–390 | +23% | 296 | 319–321 | +8% |
| code, prose, maths | 315 | 357–358 | +14% | 297 | 302–305 | +2% |
| prose, Chinese, JSON | 317 | 352–356 | +12% | 300 | 298–300 | level |
| prose, Chinese, prose | 322–324 | 333–335 | +3% | 305–309 | 304–305 | level |

The tokens are what they are without drafts and alone: of either file all twelve
answers of the last four rows, of up to 500 tokens, by their hashes, with drafts
and without, three at once and one at a time. The answers to long prompts are too
when each is asked alone. Asked three at once they vary from run to run, without
drafts as well, for the prompts are cut into other passes then, and a wide pass
of other rows adds up in another order.

A draft is weighed by what all of them write, so a text that is seldom guessed
right pays for the others' rows. Of `MXFP4_MOE` the slowest of the three kept 97%
of its rate at the least up to 30,000 tokens, and most gained. Of `Q4_K_M`, whose rows cost more, one kept 84% where the three together wrote 5%
more.

## `nemochonk`: two cards on one token, for what a launch does not cost

A token that goes through a layer split has one card at work and one idle, and
is written at the pace of one. What the pass waits for is weights, so a second
card can read some of them, if what it makes gets back for less than it saves.
`bench_nemo_mtp`, `Q4_K_M` on two Quadro RTX 8000 that NVLink joins, after
3,231 tokens, medians of three rounds; ms for a pass of so many rows:

| | 1 | 2 | 3 | 4 | a draft of 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| one card after the other, before all this | 9.75 | 13.29 | 16.07 | 19.38 | 4.49 |
| the same now | 8.71 | 11.35 | 14.00 | 16.94 | 4.48 |
| layer split, the other card helping | 6.79 | 9.83 | 12.48 | 16.21 | 2.91 |
| tensor split | **5.85** | **7.72** | **9.32** | **11.09** | 2.91 |

- **An exchange is no launch.** One costs 2.5 to 3.3 us whatever it does, and a
  token split by tensor has 92 sums. So the kernel that makes a value leaves it
  in the other card's memory, each word beside the number of its message, and
  the kernel that reads it there waits for that number (`words.cuh`). A number
  a word needs no fence and no order among the blocks that write, and a block
  reads its words as they come. A row travels in 24 KiB for it, not 12.
- **The sum is added where it is read.** The step between two blocks and the
  norm behind the routed experts take both parts and write one result
  (`nemo_step_narrow`, `nemo_norm_sum`). Before that a step was a sum's launch
  and then its own: 7.21 → 6.88 ms a row, together with the step dealt to
  eight times the blocks.
- **What is there is asked for before what is not.** That step and that norm
  read the streams and the weights of the norms once the words they wait for
  had come. Those reads are on their way meanwhile now. `MXFP4_MOE`, two loads
  of each in turns, medians, all ranges apart at one to three rows:
  6.96 → 6.86, 8.16 → 8.04 and 9.14 → 9.03 ms, and 0.03 to 0.06 less at four to
  six.
- **The step begins before its product has ended.** With an exchange in it the
  step of one row takes 9 to 11 us, and by itself 5.8. Its blocks are the last
  of the product's launch now (`nemo_last`), for a product in Q8_0: they are on
  the card when the last values come, and take each as its word, the routed
  experts' part too, which another stream makes meanwhile. No block of the
  product is held up by them, for all of those have their place first. One row
  gains next to nothing, for the launch is as long as its two were; the more
  rows a pass has, the more of the step is over when the product is. The same
  file and order, two loads of each, ms at one to six rows: 6.86 → 6.83,
  8.05 → 8.02, 9.03 → 8.98, 9.96 → 9.75, 10.86 → 10.45 and 11.54 → 11.09.
- **The routed experts wait for nobody.** They read the streams as the layer
  finds them, as its mixer does, and nothing the mixer makes. They take their
  weights at some 37% of the bus, too. So they begin with the layer on a second
  stream, and the mixer, the step and the MLP go beside them: 6.88 → 6.57 with
  the MLP alone there and, after the two changes below, 6.37 → 5.85 with all
  three. So it is on one card
  ([what that has of all this](#against-llamacpp)) and in a layer split, whose
  other card has the MLP instead, whole, for it is what can be done away from
  the layer with one message each way.
- **The router was read twice as wide as it is.** The file has it in bf16 and
  the loader widened it to fp32 for the wide passes' product. Narrow ones read
  the file's: 6.57 → 6.46. Its rows, and those of the other float matrices, are
  read once for all rows of a pass, a warp to a row of the matrix: at four rows
  14.27 → 12.41.
- **Half a matrix wants shorter tiles.** With eight of its rows to a warp the
  last tiles of a launch run with most of the card idle, and halving the rows
  halves the tiles that hide it. Four to a warp: 8.65 → 8.34, 10.40 → 9.95 and
  12.41 → 11.90 at two to four rows, and the head, the one large matrix,
  1.5% slower.

**What a layer split shares is chosen by the bits.** Rows of a matrix can be
dealt out, since each is a sum of its own; the heads or the inner width of a
layer cannot, for that divides a sum. So the other card takes the last rows
(15 of 32, the way there and back being the difference) of a mixer's
projections, a dense block and the head, and the pass has the bits of one card.
It costs a copy of those rows, 0.5 to 0.8 GiB on either card. More rows gain
less, because the routed experts, which are most of the weights, cannot be
copied: at four rows, whose experts are most of the pass, almost nothing is
left.

**A tensor split divides the experts too, and pays with prompts.** Of a pass of
2,048 rows it took 399 ms where the pipeline has one ready every 317, 32,768
tokens in. Two things were not the split's own (`LLMCUDA_BENCH_DEPTHS`, two
builds in turns, tok/s):

- **Half of a small matrix was too small for its format.** What a recurrent
  layer learns its rates by has 24 and 72 rows, 12 and 36 of them on a card, and
  the narrow products took eight at a time. So those two were widened to fp32,
  and a wide pass had 64 products of fp32 in place of the tensor cores':
  5,163 → 5,390–5,436. Four rows at a time is what the tiles are now.
- **The sums were launches that wait for the link**, 38 ms a pass on one card
  and 55 on the other. A block's last product goes in runs of 512 rows now, one
  on its way while the next is computed, as `hy_v4_flash`'s does
  ([above](#hy_v4_flash-a-wide-pass-is-matrices-again-so-give-each-to-the-tensor-cores-whole)):
  → 5,578. One thread gives both cards their work, so a pass of more runs than
  may be sent ahead, four, still adds up afterwards.

Three more are not the split's either, and two of them help on one card and in
a layer split as well:

- **The recurrence had the card to itself, and needs little of it.** The state
  goes from one chunk of a pass to the next
  ([above](#nemochonk-a-prompts-recurrence-is-a-chain-of-chunks)), a head on a
  processor of its own. The experts need nothing it makes, so in a wide pass
  they are launched beside it, on the second stream. Behind it, a pass of a
  tensor split takes 259.5, 264.7 and 264.7 ms, and beside it 257.6, 260.2 and
  258.2.
- **The MTP block read a prompt to its end, for nothing.** It is one layer. What
  the rows after a row read of it is its keys and values, and its output only
  of the row that is drafted from. So it takes a prompt as far as its caches,
  which saves 16 of its 21 ms a pass of 2,048 rows. Split by tensor the other
  card waited for all of them.
- **Each card routes half of a wide pass's rows** and has the rest from the
  other, what the experts read of a row and which ten they are: 3 MiB each way,
  0.76 → 0.51 ms a layer.

**A wide pass's rows are divided too.** What is of one row at a time has no
heads or inner widths to divide: the streams' step, 30 ms of a pass of 2,048
rows, and the experts' way back from the latent space. Both cards did it
whole. Now each has the streams of half the rows, as `hy_v4_flash`'s cards do
([below](#hy_v4_flash-both-cards-of-a-tensor-split-had-every-rows-streams);
the two share `device/divided.rs`): it adds up the outputs of its own rows
alone and sends the other what the next products read of them, as many bytes
each way as before. `bench_nemo_mtp`, `MXFP4_MOE`, 16,384 tokens in passes of
2,048, one load, tok/s:

| both all | each half | |
| ---: | ---: | ---: |
| 6,017, 6,041, 6,094 | 6,439, 6,519, 6,550 | **+7.4%** |

A layer without experts keeps its bits; one with them does not, for the
library adds a product of 1,024 rows up in another order than one of 2,048:
within 3e-4 of the largest value of a stream, one layer on made-up streams
(`a_pass_whose_rows_are_divided_is_the_same_pass`). Against llama.cpp's
captures the long prompt is where it was, at 2.0040 and 2.0044 nats for its
2.0023.

**Nor does a card wait for rows it has no use for yet.** Two of a layer's
exchanges were waited for where they were sent. The mixer's input was, by a
router that reads a card's own rows alone; and what the routers had picked was,
by a mixer that does not read it. Each is taken now by what reads it first, and
has crossed by then: 181 → 45 us a layer with experts. **And the router is on
the tensor cores.** It was the last product in fp32, through cuBLASLt, so that
nothing would round its weights. They are bf16 in the file, which binary16 holds
exactly at a power of two of its own, and its input is the rounded one that
every other product of a wide pass reads: 290 → 90 us a layer. With these two
and the experts' kernels ([below](#moe_low-a-low-bit-expert-is-its-unpacking-so-unpack-into-the-operand))
a pass of 2,048 rows, 32,768 tokens in, takes 295 ms and not 317.

**What is on its way is kept as it comes, and one room serves twice.** The
attention over what a row picked asked for a window's keys and values while it
worked on the one before, and turned them from q8_0 into binary16 where it
asked, so it stood there until they had come. They are turned where they are
stored now. And a block had room for a window's keys and for its values, 17.7
KB, so that a processor had three blocks, six warps that wait for memory
together. The keys are done with when the values are wanted: one room has them
in turns, either's loads behind the other's product, and five blocks fit. A
card's 1,024 rows of a pass, made-up caches and picks, 32,768 and 500,000
tokens in, ms a layer: 2.98–3.02 and 3.03–3.32 → 2.30–2.36 and 2.35–2.39 →
**2.10–2.15 and 2.14–2.16**, to the bit the same. With every load a hit it is 3%
less, without either product 17%, without the softmax 10%: nothing of it is left
that holds up the rest.

Against llama.cpp's captures the long prompt is at 2.0034 and 2.0042 nats for
its 2.0023. All of this together, with the pick at depth
([above](#nemochonk-a-pick-at-depth-keeps-no-scores-either)) and the matrices
kept in binary16
([above](#nemochonk-wide-dense-products-are-the-librarys-narrow-ones-go-together)),
`bench_nemo_mtp`, `MXFP4_MOE` with `q8_0` caches, two loads of each in the order
old, new, new, old, tok/s:

| Prompt | before | after | |
| ---: | ---: | ---: | ---: |
| 8,188 | 6,321–6,340 | **7,173–7,186** | +13.4% |
| 65,532 | 6,301–6,400 | **7,213–7,262** | +14.0% |
| 519,996 | 5,683–5,747 | **6,573–6,580** | +15.1% |

A pass of one to six rows takes what it did, 7.20–7.22 ms for 7.24–7.27 with one
and 12.02–12.05 for 12.07–12.13 with six, 65,532 tokens in.

The rest is the split's: half of the heads take the recurrence's chain as long
as all.

## `moe_low`: a low-bit expert is its unpacking, so unpack into the operand

`moe_low` runs routed experts in IQ2_XXS to IQ4_XS and Q4_K for shapes with
512 experts, `nemochonk`'s among them, and these are layer times on random
weights and an even routing (`bench_moe_low`, one RTX 8000), medians. "Hy"
is 1,536 × 1,536 × 1,536 with a gate and 16 picks, IQ2_S gate and up and
IQ3_S down; "Nemo" 768 × 4,096 × 768 without one and 10 picks, all IQ3_S.
Its first wide path was `moe_kq`'s: 128 weight rows staged in shared memory
as binary16, contracted by `mma.m16n8k8`. Without its `mma` it was at most
a tenth faster, so it was never the arithmetic. What it was, in the order
found:

- **Weight rows in planes a whole expert long thrash the L2.** The Nemo down
  projection took 23.4 ms at 512 tokens and 6.3 with every block reading one
  expert: a warp's rows were 32 bytes each out of lines far apart, and six
  blocks of an expert fetched the same lines at different times. With 32
  rows side by side in the stack a load is whole lines that no other block
  wants: 23.4 → 3.7 ms, nothing else changed.
- **The codebook belongs in shared memory.** A weight word is a random read
  of a 1–8 KB table. Through L1 those reads were a fifth of what was left:
  3.03 → 2.35 ms for the same kernel.
- **Where a bit is decides what it costs.** The stack keeps the file's bytes
  in number, but its indices lie end to end (one shift, one mask each), a
  sub-block's signs lie so that one shift puts eight where they are used,
  and an implied sign's place holds the scale (`pack.rs`). A test
  moves every bit of a tile and finds each in a place of its own.
- **Decoded weights need not pass through shared memory.** With the above
  the load-store pipe was the bound: 128 rows written, and read by two sets
  of warps. `mma.m16n8k8` wants two adjacent columns of one weight row from a
  thread, so a thread decodes a quarter of its row's superblock into those
  registers, and the activations are written in the column order that makes
  its columns adjacent. The weights are `mma`'s first operand, not its
  second: that one is a register pair, which decoded values can be put in
  and loaded ones have to be moved to. Against the same decoding staged as
  binary16, three interleaved rounds: Hy 6.14 → 4.69 ms at 512 tokens and
  12.04 → 10.54 at 2,048, Nemo 4.94 → 3.75 and 7.22 → 6.79.
- **The activations do.** Eight warps want the same rows, and L1 does not
  keep them for one another: with every pair reading one row a full block's
  gate and up took half as long. A block with more than sixteen pairs loads
  them once into shared memory, a step ahead: Hy 13.82 → 10.54 ms at 2,048,
  Nemo 8.51 → 6.79. Under that the barriers cost what the loads do.
- **32 rows a warp where weights come out of a codebook.** A read of
  activations then serves twice the rows, and eight warps of 32 rows take an
  SM's registers as sixteen of 16 did: as two blocks of four, so that one
  can multiply while the other waits at its barrier. Medians of three
  interleaved pairs: Hy 4.66 → 4.25 ms at 512 tokens and 10.46 → 8.96 at
  2,048, Nemo 3.73 → 3.45 and 6.78 → 5.62; 16 tokens stay within 1%. A
  four-bit weight costs instructions instead, and lost by it: IQ4_XS 4.50 →
  5.05 ms at 512 (one pair), so those formats keep sixteen warps.
- **Half a record at a time where there is no codebook.** Four-bit formats
  keep sixteen warps an SM, so a thread has 128 registers. 32 are its sums,
  and the whole records of its two rows, the ones in use and the next, were 40
  to 56 more: both kernels of MXFP4 spilled. A thread loads a sub-block at a
  time now. With the room it asks for activations two steps at a time, for a
  step was over before what it had asked for came: `nemochonk`'s router spreads
  a pass of 2,048 rows over 435 experts and 611 dispatch blocks, 28 of 64 pairs
  in one. Taking out the unpacking, the weights, the activations or the products
  had saved 4, 17, 21 and 8% of a layer, and no two of them hid one another, so
  it was waiting in turns and not for any one of them. Besides that, MXFP4's
  unpacking is a table look-up now, the table having the scaled weights
  themselves, and a full block's loads have no condition on them, which the
  compiler had not seen. A card's half of "Nemo" on that router's own picks,
  2,048 tokens, two interleaved pairs, ms a layer: MXFP4 3.30–3.41 → 2.95–2.96,
  Q4_K 3.26–3.35 → 3.02–3.05, IQ4_XS 3.37 → 3.10–3.11, Q6_K 4.01–4.03 →
  3.61–3.62. IQ3_S, which goes on as it was, stays at 3.12–3.15.
- **A pass is 2,048 tokens.** 1,024 tokens on 512 experts leave a dispatch
  block of 64 pairs half full at 16 picks, and a weight is decoded once a
  block whatever is in it. A 4,096-token prompt over passes of 1,024 /
  2,048 / 4,096: Hy 26.7 / 21.3 / 19.5 ms and 150 / 297 / 591 MiB of
  buffers, Nemo 19.2 / 14.1 / 12.6 and 114 / 226 / 449 (two rounds, 16 rows
  a warp).

What is left at 512 tokens is the weights themselves: every expert is
reached, and streaming them is 2.1 of Hy's 4.3 ms and 2.3 of Nemo's 3.5.

## `moe_low`: at one token nothing overlaps unless the kernel makes it

The narrow path of the same kernels is three launches: the input quantized,
gate and up, down. One token of Nemo's down projection is 960 warps, three
a scheduler: all of them are resident at once, and what a warp waits for
costs the launch in full. Ablated a cost at a time (Nemo, gate and up /
down, us a launch, streaming the bytes alone 22.3 each): 42.7 / 46.5 as it
stood; 27.2 / 28.6 without its codebook reads; 34.2 / 35.4 with its
activations always cached; 39.1 / 41.6 with its weights always cached;
13.1 / 13.6 with all three. The savings add up, which is what waiting for
one thing after another looks like.

- **The codebook in shared memory**, a copy a block, 42.5 → 33.2 and 46.1 →
  35.0; Hy's IQ2_S gate and up 94.7 → 58.2.
- **A block is as large as its codebook makes it.** At 64 rows a block and
  not 32 a copy is made for twice the weights: Hy's gate and up are 59.8 →
  56.0 and Nemo's 30.0 → 29.4.
- **IQ2's codebooks in four bits a weight.** Their magnitudes are 8, 25 and
  43, so an entry is one word of eight codes, a sign word has a sub-block's
  signs four bits apart, and with one shifted over the codes `prmt` selects
  the signed bytes out of six. Half the bytes from banks that collide, and
  no negation: gate and up in IQ2_S 55.5 → 51.5. A layer over three
  interleaved rounds: Hy 94.1 / 94.3 / 96.5 → 90.0 / 90.1 / 90.9 us, the
  same bits.
- **Two rows a lane**: activations are three byte planes, six loads for 32 of
  them, and a lane that uses them twice loads half as many. With the block
  above, 33.0 → 29.4 and 34.8 → 30.0.
- **Nothing is kept that is not wanted.** The next superblock's loads stood
  under a condition, and what a register holds where the condition fails is
  its old value: a step copied its registers. Declared anew each step they
  need not be. Half of Hy's width, as one of two cards has it, 57.3 → 52.6
  us a layer.
- **The codebook is asked for before the expert is known**, and the first
  weights before the codebook is there: one wait where there were three.
  52.6 → 51.0.
- **A warp of the down projection has whole rows.** Two warps shared a
  row's superblocks, and half of Hy's width has three: 50.7 → 49.1.

The loads for the next superblock are written ahead of this one's work and
do not go out ahead of it: ptxas puts them behind, right before what waits
for them, and at one token that is the better place (WHY NOT). Before the
last three points the launches with everything but their loads taken out
were 25.6 and 27.5 for Nemo, 46.5 and 33.7 for Hy, against 29.1, 30.1, 51.5
and 36.8 whole. The seams are 0.6 us between launches, 1.9 for the
quantizing one.

## `moe_low`: a few tokens read an expert once

The rows of a speculative pass are neighbours in a sequence, and neighbours
pick the same experts: over the last 24 tokens of one prompt and six layers
of Hy4.1-flash, 0.82 of the picks of two rows are distinct, 0.68 of four's
and 0.55 of eight's. Half of Hy's width, IQ2_S gate and up and IQ3_S down,
us a layer, medians of three interleaved pairs, against the kernels before,
which read a (token, expert) pair at a time:

| Rows | Nothing shared | 0.7 distinct | That router's picks |
| --- | --- | --- | --- |
| 2 | 92.9 → 94.5 | 92.6 → 78.8 | 92.9 → 83.0 |
| 3 | 131.6 → 132.6 | 131.9 → 103.7 | 131.4 → 109.5 |
| 4 | 175.1 → 169.9 | 176.0 → 131.5 | 174.9 → 131.6 |
| 6 | 250.1 → 244.0 | 249.6 → 184.5 | 249.8 → 176.2 |
| 8 | 328.0 → 318.2 | 327.8 → 241.8 | 327.9 → 217.4 |

One row is 56.4 → 49.5 us, by the points of the section before. Other
formats gain less, two pairs each, one row and then four at 0.7 distinct:
IQ2_XXS / IQ3_XXS 46.0 → 44.4 and 143.7 → 118.2, IQ3_S / IQ4_XS 67.7 → 64.6
and 205 → 168, IQ4_XS throughout 66.5 → 65.4 and 218 → 186. The whole of
Hy's width is 92.1 → 87.6 and 319 → 236, Nemo 62.4 → 60.6 and 211 → 165.

- **A block finds its own group.** It reads the pass's ids along with its
  own, 256 at the most, takes its expert for up to four pairs if its pair is
  the first of them, and is done if not. There is no launch before it, no
  table, and nothing of the routing in a grid. With the ids read and nothing
  shared the layer took what it took without: 92.0 against 91.5 us at two
  rows, 169.5 against 169.4 at four.
- **A row more costs its activations.** Four rows on the same experts were
  47.4 us of gate and up where one was 27; with one row's activations for
  all four, 30.2. Each warp loaded them for itself. A block now loads a
  row's once, a superblock ahead, into two buffers of shared memory that it
  takes in turns.
- **One loop for however many rows.** A lane's sums are in shared memory
  too, so the rows are a loop of 150 instructions and not a path a count. In
  a kernel that had such paths the blocks of one row were slower as well,
  103.0 against 92.0 us at two rows with nothing shared, though they ran the
  code of the kernel for one.
- **Registers are blocks.** The next weights are loaded into the registers of
  those just unpacked, and a kernel is compiled for how many of its blocks
  have to fit an SM. With paths a count yet, two blocks of gate and up
  becoming three was 226 → 199 us at four rows with nothing shared.
- **The sum over the experts is a launch.** At one token the last block to
  finish takes it; to know that it is the last a block waits for a fence and
  a count with its registers held, and at four rows others want them: down
  83.3 → 75.4, and 2.9 for the launch.

A row's bits are those it has alone, whoever it shares with and wherever it
stands: a sum never crosses rows, both kernels take it in one order, and
every rounding is spelled out, since the compiler may fuse a product and a
sum in one of them and not in the other.

# WHY NOT

Everything below was built or derived far enough to measure, and rejected. It is recorded so it is not re-attempted; several have been proposed twice.

## `muse-glimmer` on HIP: a low-bit product is its decoding, so decode once and in few instructions

The HIP forward began behind llama.cpp on UD-IQ3_M, prefill by far the
most, and neither half was bound by memory (the standing is under "On HIP:
one Radeon RX 9070, `UD-IQ3_M`"). Events around every stage
(`LLMCUDA_BENCH_PROFILE`) put 97% of a prefill in the matrix products, at
11 T multiply-accumulates a second in any format where the card does 80,
and showed a step reading its IQ3_S matrices at 425 GB/s beside Q4_K's 600.

- **Prefill: a block decodes a row once for 512 tokens.** Each wave had
  decoded its rows for its own 128. Eight waves of 64 tokens now share the
  decoding through shared memory, a lane 32 values of one row at a time:
  1.21 s → 0.41 for a piece of 512, the same bits.
- **Decode: the negation was the bound.** Neither rows a wave, waves a
  block nor the codebook in shared memory moved IQ3_S from 430–440 GB/s.
  Its signs did: negating bytes one by one is about a dozen instructions,
  where `Σ ±g·y = dot(g ^ m, y) + dot(ones, y)` is one dot more. 30.4 ms a
  step → 24.8 with that kernel (`native/gq_wide.h`).
- **A launch costs a one-row step 5 to 10 µs**, whatever it does. Kernels
  that write their output's q8_1 themselves, k and v stacked with q, gate
  with up, and the rotary pairs made once a pass took a layer's launches
  from sixteen to eleven and a step to 23.5 ms.
- **An fp32 activation path is a kernel of its own.** As a run-time branch
  in the prefill product it put its conversions in the binary16 loop:
  1,695 instructions to 781 without it, for the same 128 multiplies.
- **A 3-bit weight's sign is applied once, not once a token.** The wide
  product took a negated byte's one as a dot product for every column. No
  grid magnitude is zero, so the ones are an addition to four bytes that
  cannot carry: a verify pass of four rows is 27.0 ms where it was 29.8.
- **Joining a decode row's spans is a cost of its own.** The merge read a
  span at a time, a memory wait each; it now asks for eight together and
  weighs the spans once a head, and 128 spans a row beat 256.
- **Prefill attention at depth: a block decodes a key once for 16 rows.**
  Each row had decoded the whole q8_0 cache for itself, 380 ms of a 758 ms
  piece at 131,072 positions. Sixteen waves, a row each, now share it
  through shared memory; a step that raises no query's running maximum
  also rescales nothing. 168 ms there.
- **One order of summation at every width.** A row's bits in the wide
  product do not depend on the rows beside it, so a drafted or a batched
  text is the plain one, where four of five parted before.

## `muse-glimmer` on HIP: requantizing for the card is not a better 3-bit file

On CUDA, requantizing the published `UD-Q4_K_XL` with the repository's
importance matrix halved its divergence from Q8_0, because that file had
been quantized without one. Unsloth's 3-bit files carry an importance
matrix of their own (`quantize.imatrix.file = imatrix_g15.gguf`), and a
requantization for the RX 9070 did worse than theirs: IQ4_XS attention,
Q8_0 keys and values, IQ3_S for the whole FFN, 0.43 GiB smaller on the
card than `UD-IQ3_M`, diverged from Q8_0 by a mean KL of 0.0592 against
0.0381, kept the top token at 90.65% against 92.37%, and prefilled 10%
slower on the HIP forward (IQ3_S costs more to decode in the wave-matrix
product than the K formats `UD-IQ3_M` gives a third of its FFN), for a
decode step 3% faster. Figures under "On HIP: one Radeon RX 9070,
`UD-IQ3_M`". UD-IQ3_M spends its bits on the FFN (Q4_K on 12 layers' gate
and up, 20 layers' down) and saves on attention (IQ3_XXS and IQ3_S gates
and outputs); the requant did the opposite. A mix of the same size that
follows Unsloth's per-layer choice was not tried.

## `qwen4exp`: a pass pays for an expert once, so make the pass wide

A pass decodes every expert its rows route to — 1.8 MB of K-quant a slot's
gate, up and down — once, however many rows share it. At 2,048 rows that
is all 256 experts a layer with 64 rows each; at 32 rows it is still about
160 of them, with a row or two each. So a prompt cut into exact passes
pays most for its shortest: a 63-row tail run as 32, 16, 8, 4, 2 and 1
reads 370 experts a layer, more than the 2,048-row pass before it did, and
a 1,855-token prompt cut as 512 × 3 + 256 + 32 + 16 + … prefilled at 1,310
tok/s where 2,048 exact rows ran at 1,934.

The blocks already took their row count from their input. A wide pass now
runs any piece from 64 rows to its width, serving holds one such pass
where it held a ladder, and a prompt of 64 tokens or more is cut into
wide pieces alone, the last never under 64: the same prompt at 2,101
tok/s as pieces of at most 512 and **2,927** as one piece of a 2,048-row
pass (`bench_qwen4`, one session each). The one pass is also less memory
than the ladder it replaces at the same width — 1,134 MiB against 1,548
at 512 rows — because a ladder of halvings is its widest pass twice over.

## `qwen4exp`: a format the kernels do not name is a format read a byte at a time

The file's routed experts are Q4_K, Q5_K, IQ4_XS and Q6_K. The engine's
tensor-core feed-forward names Q6_K and Q8_0, so the other three ran the
generic fp32 kernels at every width: a runtime format ladder, an element a
load, scales unpacked every four elements. That was the largest block of a
prefill pass (527 ms of 1,477 at 512 rows) and of a decode step.

Wide, they take the integer tensor cores through one loop: a warp stages
the eight weight rows it contracts as int8 with each row's scale record,
whatever the format, and a K-quant's per-sub-block minimum — a constant
over the sub-block — contracts against the activations' block sums, one
float a token and sub-block: 527 → 130 ms. Narrow, they stay fp32, a warp
an output row with a lane owning a run of index bytes inside one scale
group, indices loaded as words and turned to floats through a 16- or
32-entry table in shared memory: gate and up 134 → 57–64 us a layer,
down 108 → 23.

That narrow kernel was then bound by its loads, not its arithmetic: with
everything but the loads removed it took 64 us of its 74 (`bench_moe_mma`
under nsys). A lane owned 32 index bytes of its own, so one load
instruction touched 8 cache lines of weights, and 32 of activations read
256 bytes apart. With a lane owning four consecutive bytes — a warp's load
of a superblock's indices one 128-byte run — and the slot's activations
staged in shared memory in index-byte order: 74 → 42 us for Q4_K, 82 → 45
for Q5_K, 70 → 35 for IQ4_XS, and a decode step 76.6 → 83.6 tok/s.

The tensor-core form starts at 64 rows, not the 8 the Q6_K path starts
at. This model feeds its experts a stream mixer's output, not an
RMS-normalized residual, and at 19 rows the int8 rounding moved the logits
to cosine 0.9978 of the fp32 pass (WHY NOT).

## `qwen4exp`: the indexer was a different bound in every kernel

Past 2,048 positions every query scores every block key of its sequence
and keeps the best 512. Each kernel of that was bound by something other
than its arithmetic, and each fix chooses the same blocks — the same bits
wherever a score is still taken.

- **One multiprocessor.** The selection was a block a query row, scoring
  and picking. A decode step is one row, so one block on one SM walked the
  whole sequence's keys: 741 us a call at 8,192 positions, ten calls a
  step, growing with the context. Scored on a grid over the keys and
  picked in a second launch, the step stops growing: 49.3 → 73.2 tok/s at
  8,704 positions, the same as at 2,560.
- **Traffic.** At prefill the same scoring gave each of 2,048 rows its own
  walk of the keys, so a layer read them 2,048 times. A thread a key that
  carries eight rows' sums down it loads an element once for the eight:
  8.3 → 4.3 ms a launch over a prefill to 24,576. The sums are still taken
  in index order and uncontracted.
- **One thread.** A key's or query's rotation is 32 double-precision
  powers, sines and cosines, walked by one thread: 5.5 ms a launch for a
  2,048-row pass's queries. Dealt across a block's threads, under 1.
- **One block, again.** A pass's block keys were made by one block
  walking them — the mean of four positions, a norm, a rotation, 512
  times over for a 2,048-row pass: 1.19 ms a launch, ten a pass, on one
  multiprocessor of 72. A block of the grid a key, the first writing the
  open block's carry as well: `bench_qwen4`, 2,048-row passes, one process
  with `LLMCUDA_QWEN4_POOL_SERIAL` alternating over three rounds, **3,105–
  3,124 → 3,154–3,183 tok/s** to 2,048 positions and 2,866–2,893 →
  2,911–2,932 from there to 6,144.
- **Memory, thirty-two times over.** The pick bisected the threshold a bit
  a pass, each of a block's 512 threads reading its chunk of the scores
  from memory every pass, and then one thread walked all 512 for their
  places in the output: 23 us a launch at 3,072 positions and **95 at
  30,720**, ten a decode step — most of what a step lost to depth once the
  read was a block list. A thread now holds its chunk in registers (sixteen
  keys to 32,768 positions, sixty-four to four times that), tests two bits
  a pass, stops when exactly 512 keys are left above the candidate, and
  takes its place from a scan: **17.5 us at 3,072 and 19.9 at 30,720**
  (nsys, one sequence, one session each).
- **A load a dimension.** A decode step's scoring thread walked its key a
  float at a time, each load waited for before the four sums it feeds: 13.5
  us a launch at 3,072 positions, 22.9 at 30,720, and 58.7 for three
  sequences. Sixteen dimensions a trip, four 16-byte loads issued together,
  the sums in the order they had: **7.1 and 11.3 us** for one sequence
  (three not profiled again).
- **The wrong cores.** A 2,048-row pass scores 2,048 rows × four heads
  against every block key: 7.2e9 products a layer at 27,648 positions, and
  in fp32 summed in index order **7.95 ms a launch**, ten a pass, growing
  with the context — at 27,648 positions a tenth of the pass. The same
  products from binary16 operands on the tensor cores are **0.42 ms**, and
  are not the same scores. But a score that is off by at most `e` moves the
  512th best by at most `e`: a block whose rounded score clears the rounded
  threshold by `2e` is kept whatever its fp32 score, one that misses it by
  `2e` is not, and only the blocks between need the fp32 sum
  (`qwen4_step/score.cuh`; `e` is 1.5e-3 of `|q||k|/sqrt(d)` summed over the
  heads, half as much again as two binary16 roundings a product). On random
  keys that is one to three blocks in a hundred (the test's count; not
  counted on text), which the row's block ranks among themselves. The
  selection is the fp32 one, block
  for block (`the_settled_selection_picks_what_the_fp32_scores_pick`), and
  a prefill generates the same tokens after it: `bench_qwen4`, 2,048-row
  passes from 8,192 to 28,672 positions, one process with
  `LLMCUDA_QWEN4_SCORE_FP32` alternating over three rounds, **2,583–2,627 →
  2,690–2,764 tok/s**; 2,743–2,797 → 2,767–2,859 from 1,024 to 8,192.

- **A multiprocessor a row.** Settling a 2,048-row pass's selection was a
  block of sixteen warps a row, one to a multiprocessor: 1.0 ms a launch for
  rows of 1,000 blocks and 1.6 for rows of 7,000, so most of a row's cost
  was its passes' barriers and reductions and not its scores. A row is now
  four warps holding sixty-four scores a thread, four rows to a
  multiprocessor, and nothing of it is written back: a block the rounded
  scores settle becomes the largest float or zero in its thread's
  register, and a band block's fp32 score returns through the list's own
  slot, where the row was rewritten in memory and loaded again. The same
  blocks: `bench_qwen4`, `LLMCUDA_QWEN4_PICK_WIDE` alternating over three
  rounds of one process, **2,789–2,840 → 2,797–2,883 tok/s** from 8,192 to
  28,672 positions, ahead in each round by 0.3 to 1.5%.
- **Every key, every pass.** A thread holding its chunk compares all of it
  each pass of the bisection, and past what registers hold the row was
  read from memory each pass, seventeen times. At 200,000 positions a row
  is 50,000 blocks: **35.5 ms** a launch of a 2,048-row pass's selection,
  ten a pass — a third of the pass — and 282 us a launch of a decode
  step's. But any level that 512 of a row's keys reach is a floor nothing
  under it is selected from, and a level is cheap to guess: the key that
  half as many again as their share of 512 reach among 4,096 keys sampled
  at a fixed stride. One read of the row counts what reaches the guess, so
  that it is known to be a floor and not assumed, a second stages those
  keys with their block numbers in shared memory, and the selection that
  was there runs over at most 5,632 staged keys in place of 50,000
  (`q4s_screen`, `qwen4_step/pick.cuh`). A settled row stages down to the
  floor less the band's half-width, so the band is staged with it. A row
  the guess fails twice, or that has more keys over it than are staged —
  thousands of equal scores, every score zero — is selected from as before.
  The two reads go down the row a warp a stretch, a lane a key: with a
  chunk a thread, a warp's lanes are on thirty-two cache lines a load and
  the same screen was 6.09 ms and 87 us. **2.96 ms and 40.6 us** (nsys,
  three sequences, one session each). The same blocks, and the same tokens
  at every depth: `bench_qwen4`, three sequences, 2,048-row passes, two
  runs of a process a build, **1,984–1,985 → 2,575–2,576 tok/s** from
  131,072 to 200,000 positions and 1,732–1,733 → 2,504–2,505 from there to
  259,000; three sequences decoding at 259,000, 144.2–144.4 → 161.5–161.7.
  A block's number is staged in sixteen bits, so a row past 65,536 blocks
  is not screened.

With these a decode step no longer grows past the budget: one sequence,
`bench_qwen4`, three rounds of one process, **89.8–91.3 tok/s at 8,192
positions and 89.5–90.8 at 28,672**, against 94.6–96.4 at 1,024 where the
read is dense and there is no selection to make; three sequences, 181.7–
184.5 at 8,192 and 180.1–181.3 at 28,672 against 189.7–193.3.

## `qwen4exp`: sparse attention is a mask at prefill and a block list at decode

A query past the budget reads 512 blocks of four positions and its own
open block. Gathering those rows and attending over the run is three
launches a row: 15,360 for the ten attention layers of a 512-row pass,
476 ms of it. One launch of the dense tensor-core kernel over the whole
window, each row's live keys narrowed by a bitmap of its blocks, is 71 ms
— llama.cpp's own shape for this model (`build_qsa_sel` and a dense read
under its mask). It scans every visible key, so it grows with depth as
dense attention does: 14 ms a launch averaged over a prefill to 24,576
positions, and the largest
kernel of a deep prefill once the indexer is fixed.

Scanning every key is not scanning every key tile, though. The kernel
steps eight keys at a time for a tile of sixteen query rows, and at depth
most of those steps are read by none of the sixteen: 73% of key octets are
live for some row of a tile at 2,048 positions, 43% at 24,576 (counted on
the bench's prompt). A union of the tile's rows' bitmaps, a row of words a
tile, lets the loop go from one live octet to the next. A step no row
reads adds zero probabilities and rescales by one, so the result is the
same bits. A 2,048-row pass at 24,576 positions 1,065 → 904 ms, its
attention blocks 419 → 268; prefill from 8,192 to 24,576 positions 2,225
→ 2,471 tok/s (`bench_qwen4`, one pair).

A decode step reads through its block list: one row, 2,052 keys whatever
the depth, each key's cache row found from the list as the split read
walks its slice. Gathering the rows into a run first was two launches a
layer for the same partials; without them, one sequence past the budget
(`bench_qwen4` at 4,096 positions, `LLMCUDA_QWEN4_READ_SERIAL` alternating
over three rounds of one process) **87.1–87.5 → 88.4–89.4 tok/s**, the
same tokens. A narrow pass's rows — an MTP window's — take the same read,
eight rows a launch. A key's cache row is known only once the list is
read, so a warp that asked for a key as it reached it waited two loads
with nothing to do; asked for a key ahead, the read is 47 → 42 us a launch
(nsys, one sequence at 30,720 positions), the same bits.

At prefill a key tile is still more than the rows read of it. A tile is
eight keys, two blocks, and a step reads it whole for one block that one
row of sixteen chose, and at depth the rows of a query tile choose
differently enough that many of the blocks a step stages are read by none
of them. A query tile can walk a list of the blocks its rows chose
(`q4_block_list`, from the union bitmap), two a step whichever key tiles
they lie in, and scan only from its first row's open block on
(`LLMCUDA_QWEN4_SKIP=2`): `bench_qwen4`, three sequences in 2,048-row passes
from 8,192 to 28,672 positions, against stepping key tiles, three rounds of
one process, **2,569–2,573 → 2,653–2,694 tok/s**.

That is still every row of the tile worked for every block any of them
chose, and they do not choose alike: at 26,624 positions a row reads 512
blocks and a tile of sixteen adjacent rows 1,800 to 2,100 between them
(counted on the bench's prompt, layers 3, 19 and 39), so three products in
four are of a row with a key it does not read. No regrouping of a pass's
rows mends that (WHY NOT). What does is giving the tensor cores' eight
columns to the eight query heads of one row in place of eight keys, and
their sixteen rows to sixteen keys in place of sixteen query rows
(`q4_attn_rows`): a warp is then a query row, and a warp whose row reads
none of the staged keys does nothing for them. The block still stages each
key once for its sixteen rows. Two things made that worth having:

- **The tile's list in the order of its readers.** Four blocks are staged
  at a time, and a row works a window if it reads any of the four. With the
  list ascending a row works 54 to 58% of a deep tile's windows; ordered by
  the first and the last row that read each block (`q4_block_list_rows`, a
  counting sort a tile), 35 to 39%, where reading nothing it did not choose
  would be 24 to 28%.
- **The warps that skip a window stage the next.** A warp that worked its
  sums and then loaded its share of the next keys took 2 us at each, one
  after the other, while two warps in three waited at the barrier for it:
  a launch was 3.6 ms with the arithmetic removed, 3.6 with the loads
  removed and 6.9 with both. With two staged windows in shared memory the
  rows that read window `w` work it from one while the rows that do not
  load `w + 1` into the other, at most four keys each: **5.6 ms**, where
  the list walk is 8.4 and stepping key tiles 11.2 (2,048 rows at 26,624
  positions on a layer's own selections,
  `what_each_walk_of_the_masked_read_costs_at_depth`).

In the model, `bench_qwen4`, one sequence in 2,048-row passes, one process
with `LLMCUDA_QWEN4_SKIP=2` alternating over three rounds: **2,692–2,738 →
2,801–2,872 tok/s** from 8,192 to 28,672 positions, and 2,763–2,818 →
2,803–2,897 from 1,024 to 8,192. What is left of the kernel is its
traffic: a launch at that depth stages 2.1 GB of keys and values, at the
card's rate 3.6 ms of the 5.6.

Neither the list walk nor a warp a row is the scan's bits: the keys are the
same, but a step's or a window's are other keys, and a probability is
rounded to binary16 against the running maximum of the group it falls in.
Against the fp32 reference all three are as far (max_abs 9.0e-5, 9.0e-5 and
1.0e-4 on the narrow case of
`the_masked_read_attends_over_each_rows_own_blocks`, 1.8e-4 for each on the
next) and up to 1.5e-4 from each other, and the tokens generated after a
deep prefill differ between them. `LLMCUDA_QWEN4_SKIP=1` is the scan.

At depth the three are as far from fp32 again: 300 rows at 26,624 positions
with a query that leans on a few keys, max_abs 1.40e-4 the scan, 1.40e-4
the list and 1.38e-4 a warp a row, the list 2e-5 from the scan and a warp a
row 1.8e-4, its groups being no part of the scan's; and with a query of
zeros each is the mean of its row's values to 3e-8, where a key missed or
read twice is 4.9e-4 (`the_masked_read_at_depth_reads_each_rows_keys_once`).
In the model, the 2,994-token prompt of `qwen4_long.rs` in passes of 512
against the fp32 reference (`the_device_matches_the_reference_past_the_budget`,
one run a walk): as served, mean cosine of the hidden states **0.99021 the
scan, 0.99028 the list, 0.99025 a warp a row**, the worst position 0.757,
0.807 and 0.764 and the logits 0.99962, 0.99963 and 0.99958; with the
projections in fp32, 0.99680, 0.99680 and 0.99665, the median over the
positions that choose 0.99782, 0.99782 and 0.99748. Against llama.cpp's
hidden states over those positions, 0.98526, 0.98493 and 0.98490 in
serving's cut and 0.98475, 0.98490 and 0.98420 in passes of 512. A walk is
a draw of the same rounding, and a position whose selection turns on it
moves several hundredths either way; the list's draw is nearly the scan's and a warp a
row's is its own.

## `qwen4exp`: what belongs to a sequence is a plane of one launch

A batched step reads the weights once for all its sequences, but what is a
sequence's own — its indexer's block keys and carry, its selection, its
caches — was launched a sequence at a time: a pool, a query rotation, a
scoring, a pick, two gathers, a split read and its merge, for each
sequence at each of ten attention layers. None of them is short of
multiprocessors alone (a pick is one block, a read 192 warps), so three in
a row waited on each other for nothing, and past the budget they were the
part of a step that grew with the batch.

Each is now one launch for the step, a sequence a plane of the grid, its
buffers riding in as pointer slots as the rotation-and-append kernel's
already did (`qwen4_step/batch.cuh`). The arithmetic and its order are the
one-sequence kernels': block keys, selections and attention outputs are
the same bits (`qwen4_cuda_kernels_differential.rs`), and a step generates
the same tokens. `bench_qwen4`, three sequences, one process with
`LLMCUDA_QWEN4_BATCH_SERIAL` alternating over three rounds: **157.4–158.7
→ 180.5–183.4 tok/s** at 4,096 positions, where every sequence chooses its
blocks, **149.6–150.5 → 173.8–176.0** at 28,672 (`--engram host`), and
**182.3–184.4 → 189.8–192.8** at 1,024, where the read is all of it.

This is not the concurrent read that was rejected (WHY NOT): streams of
their own cost a fork, joins and waits a layer; a plane of a grid costs
nothing.

## `qwen4exp`: a mixer is two launches, and its wide projection wants fp16

Each of the 81 stream mixers was seven launches — a norm, two projections
of the 8,192-wide residual each with an elementwise scale behind it, the
gate projection, the gated mean — and a decode step ran them for 4.2 ms
of its 15.6 and 570 of its 1,450 launches. Two after the norm, each with
its epilogue inside: 1.5 ms.

At prefill the same projections are 8,192 inputs into 260 rows, which the
integer tensor-core kernel tiles badly (0.59 ms a launch); on the fp16
tensor cores they are 0.22, and closer to fp32, because an activation is
rounded to eleven bits where the integer path quantizes it to eight. With
the Gated DeltaNet's projections on the same path a 512-row pass went
1,934 → 2,174 tok/s, and against the same pass in fp32 the hidden states
went from mean cosine 0.98630 to 0.99089 (`qwen4_long.rs`, the ignored
`what_a_wide_pass_costs_against_fp32`).

A mixer's norm is also where the block before it lands. Every block's
output is added to the streams and the streams are then normalized for the
next mixer, 81 times a step, so the add waits for that mixer and the two
are one launch (`q4_combine_norm`): each block updates its stream's row and
normalizes what it wrote, the two kernels' arithmetic in their order and
their bits (`qwen4_kernels_differential`). `bench_qwen4`, 512 positions,
three alternating pairs of processes: **181.6–184.1 → 183.1–184.0 tok/s**
at three sequences (−0.1, +0.8 and +1.2% a pair) and **93.7–94.0 →
94.0–94.8** at one.

## `qwen4exp`: a wide pass stores what its next product reads, and nothing else

At 2,048 rows the launches between the matrix products are bound by their
traffic, and much of it was fp32 that only the next launch read, to round it
to binary16. Each of these leaves some of it out. What a prefill costs without
it, `bench_qwen4` on QUASAR Q4_K_M, 8,192 positions in passes of 2,048,
balanced arms of one process, six rounds each, the same tokens:

| Left out | without it |
| --- | ---: |
| The normalized streams in fp32, 64 MiB a mixer: the launch that combines and normalizes writes them in binary16 alone, and the mean that read them in fp32 makes them again from the residual and a factor a row (`qwen4_wide.cuh`) | **+1.87 to +2.43%** |
| The clear of the routed experts' partial rows, 128 MiB a layer: every live pair's row is written whole, and no other is read | **+1.40 to +1.99%** |
| The Gated DeltaNet's gated norm in fp32, as a norm, a gate and a rounding: one launch to the binary16 its output projection contracts | **+0.90 to +1.09%** |
| The sum of a block's input and its output, which this model's residual is not, and a copy of that input where the block has no norm of its own | **+0.35 to +0.83%** |
| Each block's rounding of the mixed streams: the mixer's last launch writes them in both widths | **+0.23 to +0.81%** (+0.30 to +0.55% at 24,576) |

None of it is a change of arithmetic. The binary16 the products contract is the
rounding of the same fp32, bit for bit
(`qwen4_cuda_kernels_differential.rs`), and the logits after 32,768 positions are
the bits they were. That a partial row is never read unwritten is held by
running each pass of `moe_quant_formats_differential.rs` after one of infinities:
a kernel made to skip one pair fails it. It asks of the router that every pair
names an expert there is, whatever its logits are: a row with a NaN or a `+inf`
in it, or of nothing but `-inf`, has no softmax, and takes the first experts at
equal weights.

Two more are of the arithmetic's shape. The experts' tensor-core blocks carry
up to 64 tokens and an expert's last is part full; no more than half full, it
gives its idle warps half the live ones' output rows, and its tiles of padding
are not run (+0.41 to +0.82% without it at 8,192, +0.60 to +0.80% at 24,576).
And the masked read's softmax exponentiates with the one instruction `ex2` is,
without the scaling `exp2f` wraps around it for results below the smallest
normal: **0.16 to 0.39%** faster at 8,192 and **0.37 to 0.61%** at 24,576, two
cards, six rounds each, the read itself 6 to 7% by nsys. It is not the
approximation `__expf` was (WHY NOT): over every float from zero down the two
differ only where the result is below the smallest normal, which this flushes.

## `qwen4exp`: a batched block issues its loads before its arithmetic

A thread waits on a load where it first uses the value, so a kernel that
reads a word and contracts it, position after position, has one position's
activations in flight at a time. The mixer's wide projection is 65 blocks
that each read every position's 8,192 activations: at three positions that
is three times the bytes of its weights, and it was the kernel a batched
step scaled worst on (2.8 times a step of one, with the weights read once).
Ablated on synthetic weights, 81 distinct sets in turn as a step reads
them: 24.5 us a launch at three positions, 13.0 with every thread reading
the same 32 activations, 15.5 with the weights constant.

With a scale block's eight weight words and every position's activations
loaded before any of them is contracted — 32 and 96 registers at three
positions — the same launch is 15.5 us, and 14.2 against 20.4 at two; a
block compiled for three positions in place of four is 1.6 us of that. The
sums are taken in the same order and the outputs are the same bits. In the
model (`bench_qwen4`, 512 positions, three alternating pairs of fresh
processes): **143.9–146.8 → 149.2–150.5 tok/s** at three sequences, +2.5 to
+3.8% a pair. A step of one keeps the interleaved form, which is faster
there (10.1 us against 11.3), and is unchanged at 85.4 and 85.2.

The block has since changed shape — a lane a word, a block a row
([WHY](#qwen4exp-a-narrow-pass-reads-a-word-a-lane-and-q6_k-four-superblocks-at-a-time)) —
and what carries over is the order: a step's positions' activations are
all loaded before its word is contracted against them.

## `qwen4exp`: a narrow pass's experts are bound by instructions, so count in integers

A step of three sequences reads 24 experts a layer where a step of one
reads 8, and nothing is shared, so the routed experts are the largest part
of what a batched step adds. Their fp32 kernels (`kq_row_dot`) spent about
seven instructions a weight — an index to a float through a table, a
trip's scales unpacked — and ran at 45% of the card's streaming rate
whatever was done to their loads (WHY NOT): 6.5 ms of a 20 ms step of
three, where llama.cpp's `mul_mat_vec_q_moe` spends 2.8 of its 13.3
(`nsys`, both engines at three sequences, llama.cpp's graphs off).

llama.cpp contracts the integers as integers, four an instruction, against
activations quantized to int8 (`ggml/src/ggml-cuda/vecdotq.cuh`), and no
shared memory or barrier is involved (`mmvq.cu`). That shape is taken
whole; its int8 is not. In the narrow kernels' own shape int8 activations
were 4% of a step and logits at cosine 0.996 of fp32 (WHY NOT), and at
sixteen bits the kernels failed the fp32 gate's relative bound on an
output near zero. At 22 bits — a signed byte of six bits over two unsigned
ones, three `dp4a` a word — a thread's sum of eight weights still fits an
int for every format, and the kernels' error against the scalar reference
is the fp32 kernels' own (at most 2.1e-6 where theirs is 1.6e-6,
`moe_quant_formats_differential`).

Q4_K, Q5_K and IQ4_XS, gate, up and down. A layer's experts
(`bench_moe_mma`, Q4_K gate and up with a Q5_K down): **0.186 → 0.120 ms**
at three sequences, 0.076 → 0.057 at one. In the model (`bench_qwen4`, 512
positions, one binary with `LLMCUDA_KQ_FP32` alternating over fresh
processes): **149.3–150.6 → 164.8–166.3 tok/s** at three sequences over
three pairs, **85.1–85.5 → 89.0–89.4** at one over two. `qwen4_forward` on
the 19-token captures: logits at cosine 1.00000000 of the fp32 reference
either way, max_abs 1.17e-3 and 8.2e-4 against 1.14e-3 and 8.6e-4.

Three thousand positions on, that rounding is a different draw, not a
worse one. The first two positions of the 2,994-token capture computed
five ways — a two-row pass or two of one row, the experts as integers or
in fp32 — agree to 4e-5 there and leave the last row's logits at cosine
0.9786, 0.9895, 0.9895, 0.9918 and 0.9941 of llama.cpp's, its top two
0.17 to 0.92 apart and once exchanged (`qwen4_long.rs`, the ignored
`what_the_first_two_positions_decide`); the integer two-row pass is the
0.9786. The same passes from one state agree row for row but where an
expert tips, and the fp32 reference gate is unmoved. That cut's last row
is held to 0.97 and to llama.cpp's top two for this reason; the serving
cut, which opens with a wide pass, stays at 0.98 and the argmax.

They walk a dispatch block's slots one after another, each reading its
expert whole, so a table sorted into an expert's blocks buys them little.
Their quantizer lays it in pair order instead — pair `p` of the top-k is
block `p`'s — and the count and the scatter that sort it are two
launches a layer not made. The same arithmetic and the same tokens;
`bench_qwen4`, 512 positions, `LLMCUDA_KQ_BUCKETED` alternating over six
pairs of processes, three in each order: **177.9–180.7 → 180.0–180.8
tok/s** at three sequences, the flat table ahead in five and by 1.0–1.5%
in those, and 139.4 → 142.0 at two, one pair.

What is left of a Q4_K or Q5_K thread's instructions is mostly not the
dot products. A superblock's eight scales and minimums are six bits each,
packed into twelve bytes, and a thread wants two sub-blocks' of each a
row: taken a sub-block at a time that was some forty instructions beside
twelve `dp4a`. The two sub-blocks' bytes are adjacent in each scale word,
so one shift a word and the masks on sixteen bits give both
(`vec_dot_q4_K_q8_1` again). The same values; **183.6–185.5 → 185.6–186.2
tok/s** at three sequences and **94.6–94.9 → 94.8–95.4** at one, ahead in
each of three interleaved rounds.

What sorting did buy is a shared expert. Of the pairs three sequences route
8.7% name an expert an earlier one does, and of four 13.8% (counted over their
decoding); in blocks of their own those read its weights from memory twice. So
the table in pair order puts a later token's pair in the block of the first
that names its expert and leaves its own block empty. The same bits. Balanced
arms of one process, 512 positions, six rounds, what a step costs without it:
**+0.65 to +0.81%** at two sequences, **+0.39 to +0.63%** at three, **+0.76 to
+1.00%** at four, and nothing at one, where nothing is shared. The first layout
of it walked the ids in device memory and was 1.6 to 2.3% slower than none at
three: the walk is quadratic in the pairs, and wants them in shared memory.

Three more things the instruction count was hiding, a layer of IQ4_XS gate and
up with a Q4_K down (`bench_moe_mma`, real weights, ms at one, three and four
tokens):

| | 1 | 3 | 4 |
| --- | ---: | ---: | ---: |
| eight weights a thread | 0.052 | 0.115 | 0.145 |
| IQ4_XS sixteen a thread | 0.049 | 0.106 | 0.132 |
| the down projection keeps its activations | 0.046 | 0.096 | 0.121 |
| a block quantizes its own slots | 0.046 | 0.0945 | 0.118 |
| the table in pair order at one token too | 0.044 | 0.094 | 0.118 |

- **IQ4_XS has no minimum**, so a thread can take two words of one 32-weight
  sub-block in one 8-byte load where Q4_K spends the instructions on its
  header. Sixteen products
  pass an int in the value, not in the planes: the high plane's sum and the lower
  two's are each exact, and are combined in fp32.
- **A down projection's input is 512 wide**, one trip of the loop, and was read
  again for every group of output rows. A warp keeps it in registers over two
  groups, in a body compiled for the one trip; with a test at run time for
  whether to read again, half of that was lost (0.101).
- **The slots were quantized a block for each half of one**, 1,536 launched at
  three tokens of which 48 had a row. They are quantized a dispatch block at a
  time.

## Rejected on measurement

Each row gives the decisive measurement and why it lost.

| Attempt | Result |
| --- | --- |
| Image encoders' attention (WHY) with the running maximum begun at a row's scores with its own neighbourhood, where a patch looks most, so that it seldom moves after | 1920×1080, two rounds in turns, one card each: `qwen4exp` 102.2 and 102.1 ms without, 102.5 and 103.4 with; `nemochonk` 242.5 and 244.6 without, 242.1 and 243.3 with. |
| Image encoders' products with an algorithm chosen from all the library offers for the shape, not the one it puts first | Each shape of the three encoders alone, one card: the first is within 3% of the best, but for `nemochonk`'s two products back to its width, where the best would save 4.5 ms of an encode's 240. Not worth timing them at every start. |
| `nemochonk` image tower warmed up at the start of the server, with a blank picture | The first picture of 640×480 after a start: **145 ms** to encode without, 152 with, one run each, for 388 ms more of start. With the matrix library dropped from memory, on a slow disk, the first picture had its first token after 401 ms and the next of its size after 260: loading the server has read what the tower needs of it. |
| A step limit under 300 ms for `hy_v4_flash` and `nemochonk`, so that a session beside a long prompt writes more evenly ([the decode share](SCHEDULER.md#the-decode-share) at 50 in all of these) | A prompt of some 30,000 tokens beside one writer, three rounds in turns, at 300, 200, 150 and 100 ms: `hy_v4_flash` writes 45.6, 45.1, 45.1 and 44.6 tok/s and reads **1,040**, 837, 835 and 836; `nemochonk` 56.4, 55.3, 56.0 and 56.3, and reads **1,310**, 925, 896 and 899. The pauses do get shorter, 167 and 151 ms at the least. But a piece of prompt costs some 75 to 90 ms however short it is, for a wide pass reads nearly every expert once, so a piece of 256 tokens, which is the least there is, takes twice the time a token of one of 2,048 does. |
| `nemochonk` scan, which wide passes had before their chain of chunks (WHY), with the records touched 2, 4, 8 or 16 tokens ahead, a word a cache sector, so that they are in L1 when they are wanted | 2,048 rows, made-up inputs, one RTX 8000: **2.53 ms** a layer without, 2.60 / 2.25–2.57 / 2.57–2.59 / 2.40–2.57 with. One token ahead already hid the wait; what was left was how much the loads moved. |
| `nemochonk` indexer keys laid eight positions together, so that a warp's load is 512 bytes in a row (what `hy_pool_at` does) | One layer's picks at 262,144 positions, a real text's keys, three runs: **9.70–9.76 ms** as they are, 9.5–10.2 laid together, the same picks. With every key in L1 the walk is no faster either (6.8–7.8 of 8.1–8.6 ms): a load of sixteen lines is as good as one of four. |
| The same scan with 2, 4 or 16 columns a warp in place of 8, and 2 warps a block | Medians of three runs: 8 columns **1.73–1.98 ms** a layer; 2 columns 2.32–2.72; 4 columns 1.89–2.14; 16 columns 3.31–3.46, whose state spills; 8 columns with two warps a block 2.21, and with four, for the room they leave, 1.72–1.81. All give the same bits. |
| `nemochonk` indexer walk at depth with three or four row sets a warp in place of two | The walk alone, one layer at 262,144 positions, one run each: **8.05 ms** with two, 8.01 and 8.10 with three, 7.65 with four, whose picks as a whole took longer (10.2–10.7 against 9.6–9.9). |
| `nemochonk` drafts verified from a fixed confidence on, 0.6 and at most two, in place of the rule | Three alternating rounds of 200 tokens, six greedy texts: **1.137** of plain decoding against the rule's 1.155 at three and 1.148 at two; behind on five of the six and level on maths | a fixed bound verifies rows that the text's rate does not pay for, and drafts one token more than it uses |
| `nemochonk` tensor split (WHY), a card's part of a sum left for the other by the product that makes it, not by the step that reads its own | Ms a pass of one to four rows: **6.85**, and **+0.13 to +0.37** at two to four, against 6.88 and the rest. The step waits for the last block of the product either way, and the product's blocks, which are few and long, now wait for the link too. |
| `nemochonk` split by tensor or by layer, prompts in passes of 3,072 or 4,096 rows in place of 2,048 | One run each, a prompt of 32,768 with drafts: by tensor **5,895** tok/s at 2,048, 5,610 at 3,072 and 5,589 at 4,096; by layer **6,662** and, at 4,096, 5,815. |
| `nemochonk` split by layer while it reads a prompt and by tensor while it writes | **An estimate, not built**: every layer would have to be whole on one card and halved on both. That is some 13 GiB more a card, or some 1 GiB if the experts stay halved and are summed over the link in the pipeline too, which then reads slower. To gain is at most what the layer split reads faster now, 16 to 21% from 30,000 tokens on, and only while nobody writes. |
| `nemochonk` narrow passes with the experts' router launched before the mixer's products, which it otherwise waits behind for some 40 us (WHY) | Ms a pass of one to four rows, medians of three, tensor split: **5.84, 7.73, 9.31, 11.08** as it is; the router first and on the mixer's stream 6.06, 7.79, 9.45, 11.50; the experts on the first stream and the mixer on the second 5.94, 7.70, 9.17, 11.16. By layer both lose more (6.79 → 7.24 and 7.02 at one row, 12.5 → 14.2 and 13.6 at three). What the router gains the mixer waits. |
| The same scan of half the heads with four columns a warp and twice the warps, so that more of the card works on it | Prompts of 32,768, one run each: 5,862–5,875 tok/s against 5,874–**5,915** with eight. The experts beside it lose the room that it takes. |
| `nemochonk` chunks (WHY) that make all the chain adds, the 48 steps of one solved whole | One layer, 12 heads, 2,048 rows, us: 505 and 262 for the chain, against **226 and 241**. By its phases a quarter of a block's time was the inverse, on two of its eight warps, and it writes 44 KB a chunk and not 27. |
| `nemochonk` chain (WHY) with the state read in two planes of binary16 in place of one | **In numpy, not built**, six layers' real inputs: the output 2.5e-4 to 1.1e-3 from the reference's and not 3.8e-4 to 9.7e-4, one less the cosine down by 8 to 43%. What is left is the rounding of the corrections, and the output is rounded behind it as much. |
| `nemochonk` chain (WHY) with one power of two for a whole pass, from its largest value and the state it begins with | One layer, 12 heads, 2,048 rows, us of the chain: 247 against **268**. It holds no state that is forgotten: from 1e7, and values of 1 behind a decay to nothing, a step of 0.37 came out as 0, for the values' own share of that power is no longer a binary16. |
| `nemochonk` chunks (WHY) that take the largest value of each of four tokens over sixteen lanes in sixteen shuffles, and not in four of the exponents, four to a word | The same, us of the chunks: 251 against **236**; without any 230. |
| `nemochonk` chain (WHY) that asks for the next chunk's values behind the products that add to the state, where both of its ways meet, and not before them | The same, us of the chain: 300 against **268**. |
| `nemochonk` chunks (WHY) with the table of decays 17, 18, 20 or 24 words a row and not 16, so that a column is not all in two banks | The same, us of the chunks: 231 to 233 for each and **231 to 232** as it is; with 24 heads 430 to 431 for all. |
| `nemochonk` single narrow products of two to four rows with four matrix rows a warp, as the stacks have (WHY) | Ms a pass, tensor split: 8.34, 9.95 and 11.90 → **8.24, 9.97 and 11.87**: noise. They are done in one length of tile all the same, for one kernel in place of two. |
| `nemochonk` stacks of narrow products (WHY) with kernels of their own for a file whose matrices are all Q8_0 (`MXFP4_MOE`), without the other formats, so that a thread has 64 to 80 registers in place of 128 to 168 and a processor twice the blocks at once | `MXFP4_MOE`, ms a pass of one to four rows, tensor split, two loads of each in the order old, new, new, old and three rounds a load, medians: **7.05, 8.13, 9.13, 10.29** as it is, 7.13, 8.25, 9.27, 10.76 with them; the same bits. nsys, a recurrent layer's projections 58.6 → 63.6 us at one row and 63.5 → 79.4 at four, the head 662 → 674 and 678 → 734. The head was at 94 to 96% of the bus already. More blocks at once put no more on it, and most likely crowd each other's activations out of L1, as `h4_gemv`'s do. Kernels that take more registers for fewer blocks are what gains (WHY). |
| `nemochonk` kernels for Q8_0 alone (WHY) with two and with three rows too | The launches by themselves gain: a recurrent layer's projections 56.8 → 55.0 us at two rows, a dense block's up projection 43.1 → 38.2 at three. The pass does not, two loads of each, medians of six: **8.12 and 9.12 ms** without, 8.14 and 9.15 with them. Of three rows the stack of many matrices is slower even alone, 55.7 → 57.0. |
| `nemochonk` narrow Q8_0 products as `hy_v4_flash` has them (`h4_gemv`): warps that take the next rows when they are through with theirs, from activations in fp32 | All products of a pass of half of every layer, `bench_nemo_gemv`, one RTX 8000, ms at one, two and four rows: **4.31, 4.35, 4.77** as they were, 4.87, 5.32, 6.69. `h4_gemv` itself on four of these shapes at one row: 55.8, 38.7, 38.5 and 18.7 us for 56.9, 37.5, 37.4 and 15.1. What it saves there is blocks that begin and end around large matrices, and these are small. |
| `nemochonk` kernels for Q8_0 alone (WHY) with the weights a trip ahead at more than one row, with the activations of several rows staged in shared memory, or with the blocks that do not fit on the card at first given to the ones that do | The largest stack at two and four rows 59–65 and 69–76 us with the weights ahead, for 56.6 and 59.4: the activations push them out of L1 again. Staged, a pass's products take 4.47, 4.77 and 5.08 ms at two to four rows for 4.35, 4.44 and 4.78. The last blocks given to others: nothing for the largest stack, and an attention layer's 30.1 → 33.0 us. |
| `nemochonk` dense block's activation in the launch of the product that makes its input, as the streams' step is in its product's (WHY) | `MXFP4_MOE` over two cards by tensor, the two in turns on one load, four rounds, the same bits, ms at one to six rows: 6.88, 8.07, 9.06, 9.96, 10.88 and 11.57 without, 6.90, 8.05, 9.08, 9.92, 10.86 and 11.60 with it; with the step's merge as well, 6.86, 8.03, 8.98, 9.76, 10.36 and 11.04, and 6.90, 8.01, 8.99, 9.68, 10.32 and 11.09. The routed experts read their weights beside it: a gap between two launches of the first stream is none on the bus. |
| `nemochonk` lists of a pick at depth (WHY) with the places a row's eight lanes take in a step asked for at once, a ballot and one `atomicAdd` in place of one an entry | `bench_nemo_pick`, three interleaved pairs, the same picks. A prompt's 1,024 rows, ms a layer at 32,768, 262,144 and 1,048,000 positions: 0.98, **4.04–4.06** and **15.17–15.19** as it is, 0.95, 4.17–4.20 and 15.60–15.64 with it. One row on one card at 262,144: **156** us, 161 with it. On real text 1 to 2% of 262,144 positions reach a floor (WHY), so few steps have two of a row to put together, and every step pays for the ballots. |
| `nemochonk` attention (WHY) that leaves a head's sums as they are in a window where no head of the warp has a new maximum, for the factor is one there: a vote of the warp in place of 64 products | `bench_nemo_mtp`, `MXFP4_MOE` over two cards by tensor, `q8_0`, three rounds of a load each in changing order, the same registers to a block. A prompt of 262,136 tokens at **6,961–6,986** tok/s as it is, 6,953–6,987 with it. A pass of five and six rows, 3,223 tokens in, 10.13–10.14 and 10.83–10.85 ms, and 10.19–10.21 and 10.88–10.90 with it. The products stand between those of the tensor cores, which are what a window takes, and most likely go where those leave the pipe free. The vote does not. |
| `nemochonk` embeddings of a narrow pass by way of page-locked memory, as a wide pass's go | One row, the two in turns on one load, three loads at 2,044 and 16,384 tokens, 300 steps of each: **6.773–6.798** and **6.938–6.968** ms from ordinary memory, 6.786–6.822 and 6.944–6.989 with it, slower in each. The driver takes up to 64 KiB with the call itself, and the buffer costs an event waited for and one recorded. Of six rows, 72 KiB, it would save 5 to 8 us of 11 ms. |
| `nemochonk` dense matrices kept in binary16 (WHY) in the order of their formats, those of Q4_K, IQ4_XS and the codebooks before Q8_0, for a card without room for all | To save is what turning them takes a pass. A GiB of 4,608 × 3,072 kept, ms, either of two cards: Q8_0 **3.14**, Q6_K 2.93, Q4_K 2.76, IQ4_XS and IQ3_S 2.63. The kernel is bound by the bus, and Q8_0 has the most bytes to read, so that order is the wrong way round. The right one has little to do: `MXFP4_MOE` has Q8_0 alone, and of `Q4_K_M` a GiB of Q6_K in place of Q4_K is 0.17 ms of a pass of some 290. |
| `nemochonk` words between kernels and between cards written with plain stores in place of volatile ones, which are strong ones to the system in the SASS | One load of each, two rounds: 6.86, 7.97, 8.94, 9.62, 10.28 and 11.06 ms with strong stores, 6.86, 7.97, 8.95, 9.65, 10.28 and 11.05 with weak ones. |
| `nemochonk`'s MTP block with the head in its own file, Q8_0, in place of the model's Q4_K | The table in WHY: kept as often, within 0.03 of a token of three either way | 0.8 GiB for nothing |
| `hy_v4_flash` narrow Q8_0 products (WHY) with a kernel compiled for each width of matrix, with the scales of eight rows side by side so that one load has them all, or with warps side by side over a row that walk down the columns | `bench_hy4_trunk`, the products of a step at half of each layer or whole: **12.20 ms** against 12.22 with widths known at run time; **12.11** against 12.20, for a seventeenth more memory; **14.5** against 14.0. The scale loads and the loop's arithmetic are not what a warp waits for. |
| `hy_v4_flash` turn between two blocks in a wide pass (WHY) with two or three positions a block sharing one read of the gate, 393 KB a position from the second cache; with every load of a position asked for before any is waited on; with the gate in binary16 | `bench_hy4_trunk`, 2,048 positions, one RTX 8000: **650 us** as it is. Two and three positions a block of 256 threads **887** and **1,096**, and spilled at 512; all loads first **635–641**, which is not worth a second kernel; that with the gate in binary16 **709**, for the conversions. The same traffic with no arithmetic in it is 433–460. |
| `hy_v4_flash` divided pass (WHY) with uneven shares, more rows for the card whose clock is higher | `bench_hy4`, 16,384 tokens, tok/s: halves 3,282–3,287, the slower card with 42% 3,316, 39% 3,305–3,309, 37% 3,291–3,316, 35% 3,305, 25% 3,240–3,250 | 0.8% at best, and flat from 35 to 42%: the turn is the one step that can be shifted, and a block waits at both ends of it. The share would have to follow the cards' clocks, which follow their temperature |
| `hy_v4_flash` divided pass (WHY) that turns the next block's first matrix into binary16 while the last rows of its input cross; its turns cut into whole waves of 72 rows, one a processor | Ahead: two pairs, **+0.13%** and **+0.05%**. Waves of 72: 3,305–3,316 tok/s against 3,316 cut anywhere | What crosses last is 60 us of a block's 7 ms |
| `hy_v4_flash` narrow products (WHY) with sixteen rows of weights a warp in place of eight, so that a read of the activations serves twice the weights | `bench_hy4_trunk`, half of each layer, one RTX 8000, ms a step with 576 warps of eight, 288 of sixteen, 576 of sixteen: at one row **6.50**, 8.32, 8.23; at four **7.71**, 9.83, 10.15; at six **9.28**, 16.59, 16.31. |
| `hy_v4_flash` shared expert's first product on a second stream beside the routed experts, which unpack more than they read | `bench_hy4`, four interleaved rounds in one process, ms a step of one row: 14.40–14.55 without, 14.27–14.43 with it in one build, 13.78–14.23 against 13.67–13.82 with attention's beside it in the next, which attention's alone explains. At four rows and more nothing. The product is 8 us and an event costs one or two. Behind the router on that stream, which is there anyway: 13.02–13.09 against 13.05–13.10. |
| `hy_v4_flash` prefill in passes of 4,096 or 8,192 rows in place of 2,048 | `bench_hy4`, 16,384 tokens, tensor split: 2,795 tok/s at 2,048, **2,904** at 4,096, 2,767–2,967 at 8,192. Twice the scratch for 3.8%, and a server's passes end at every retention boundary, 2,048 by default. 2,520 at 1,024. |
| `hy_v4_flash` sparse read in a wide pass in the shape of the window's (WHY): chunks of 512 keys, scores in registers over the whole contraction, two barriers a chunk, the values read again from L2 | `bench_hy4_attn`, 2,048 rows, a layer's read, with 0.8 of the query common to the pass: **8.25 ms** at 32,768 positions against the step read's 7.58. With nothing in common, at a million: **27.5** against 8.5. Seventy-two rows' chunks are 42 MB, so unless neighbours read alike the values come from memory twice. Chunks of 256 keys took 8.89 and 28.7 ms, of 128 10.87 and 30.6: fewer keys a chunk load the queries more often. |
| `hy_v4_flash` wide sparse read over a q8_0 cache that multiplies the codes as they are: an offset code as the binary16 operand, a block's scale taken into the score after its products and into the weight before a value's, three steps of the keys in flight together; with the cache's record laid out so that lanes side by side load side by side | `bench_hy4_attn`, one RTX 8000, 2,048 rows and 16 heads of a captured pass at a million positions, a layer's read: **3.72–3.77 ms** against 4.24–4.39, so some 7 ms of a pass that takes 700 to 840. Not wrong but with no room: typical error **0.590** half ulps where 0.6 is the limit, for a weight that is rounded once by itself and once with a block's scale; with the values' offset taken off at the end, 3.51–3.62 ms and 0.864. | It is bound by what it issues, and neither by its loads nor by its products: with every load from L1 3.55 ms, with no product 3.40, with both 3.29. Scaling a code to binary16 is what the old read issues, and unpacking, shuffling and summing codes apart from their scales is nearly as much. The record is every reader's: the old read over the new one took 4.87 ms, and a narrow window layer of 8 rows 70.7 us for 68.7, a sparse one 124.6 for 127.1. |
| `hy_v4_flash` `k_b` and `v_b` of a wide pass with the operands changed about — rows the tensor cores' sixteen, weights their eight — so that outputs leave in 16-byte stores, and each stretch's weights and inputs asked for a stretch ahead | No faster: **0.86–0.88 and 1.12–1.22 ms** a window layer at 2,048 rows against 0.79 and 1.18 for `hy4_heads`. Blocks of four warps or eight, of 32 rows or 64, one to three a multiprocessor, and the input pulled into L1 at the start are all within 3% or worse. By ablation the products are 0.05 ms of either; the output's stores are 0.26 and 0.31, the input 0.11 and 0.25. Every block of a wave reads its input together, multiplies with the bus idle and writes together: cycle stamps give `k_b` 14,500 cycles for 48 KB of input, 16,500 for a loop that needs 12,300, and up to 7,400 for the output. |
| `hy_v4_flash` long-row selection (WHY) with a row's floor made by one block that scores the row's sample itself, in place of the scoring grid writing the sample and a block ranking it | nsys, a million positions: **3.18 ms** a layer at 2,048 rows, 8,192 pools sampled, against 1.20 for the sample's scores and 0.76 for the rank; **60 us** for one row at 4,096 against 11 and 25 at 8,192. One SM waits for each load of its row's sample where the grid has them all in flight, and it takes one row a warp. |
| `hy_v4_flash`'s drafter with its layers computed on both cards of a tensor split alike, in place of a card half of the heads and channels each: no exchange between the cards but for each token | `hy4_dfly`'s timing, the published weights over a random target, 1 to 7 tokens drafted, two rounds that agree to 2%: **2.77 2.94 3.26 3.85 5.19 5.86 6.45 ms** against 2.10 2.28 2.49 2.88 3.65 4.13 4.54 shared. One card without the other's half of the head takes 3.44 to 7.84. Ten sums of at most 86 KB cost less than half of the 780 MB of weights. |
| `moe_low` narrow, shapes around the one shipped (one run each, medians of some 3,000 launches, us) | The weights written ahead and not the activations, a row a lane: Nemo **33.0 → 33.7 / 34.8 → 36.0**, Hy 58.6 → 60.1 / 42.5 → 44.5. Twice the warps on half the superblocks each: down 30.1 → 31.8. Four rows a lane: nothing for IQ3_S, and Hy IQ4_XS a layer **117 → 169**, its records being 64 bytes and the registers gone. |
| `moe_low` narrow, blocks that stay and take the launch's work in turn, so that a codebook is copied once a block and not once a 64 rows | Three to six blocks an SM, one run each: Hy's gate and up **56.0 → 56.5–61.3 us** and down 36.9 → 35.3–36.9; with the best of each a layer is 95.4 → 97.2 at one token and 252 → 266 at three. The copies were already overlapped by the blocks beside them. |
| `moe_low` narrow, gate and up's activations staged once a block in shared memory (one run each) | **51.5 → 52.8 us** a launch, Hy. Its rows share them eight at a time already, and the copy waits at a barrier. For several rows it is what works (WHY). |
| `moe_low` narrow, one token, the next superblock's loads held a step ahead by a warp barrier behind them (half of Hy's width, us a layer, one run each) | **50.7 → 53.9** in 144 registers, activations half a step ahead, and 58.1 in 202, where two blocks fit an SM and not three. Every load then has 300 to 800 instructions to arrive in, and it is slower all the same; why was not found. With several rows, whose activations are staged, the same barrier gains: 178.8 → 176.8 and 140.0 → 137.8 at four. |
| `moe_low` narrow, several rows by a path a count (1, 2 and 4) in one kernel (same shape, nothing shared / 0.7 distinct, us) | At four rows **169 → 226 / 181**, and 190 / 158 with registers bounded and every wait overlapped that could be, where one loop over staged activations was 179 / 140 at once. Compiled together the paths take 228 registers, alone 158, 166 and 178. |
| `moe_low` narrow, 96 and 128 rows a block of gate and up for several rows, so that activations are loaded for more warps (same shape, one run each, us) | Two rows, nothing shared and 0.7 distinct, then four: **95.3 / 79.3 / 170.5 / 131.7** at 64, 95.6 / 81.4 / 171.5 / 134.9 at 96, 102.6 / 77.2 / 172.5 / 133.4 at 128. An SM holds as many warps either way, in fewer blocks that wait for more. |
| `moe_low` narrow, 32 rows a block again, now that IQ2_S's codebook is 4 KB (one run each) | **51.5 → 54.1 us** for Hy's gate and up: twice the copies, and nothing was waiting for a block. |
| `moe_low` narrow, the input quantized inside gate and up's blocks | Not built: the launch is 1.9 us and its seam 0.5, of 62 (Nemo) to 97 (Hy) a layer, and every block of a token would quantize the whole row again. |
| `hy_v4_flash` output gate of one row without its launch: `sigmoid` where the gate's product ends, and the output's product multiplying the two rows as it reads them | `bench_hy4`, three interleaved pairs, ms a step: 12.79, 12.83, 12.79 → 12.79, 12.76, 12.76. The launch is 1.9 us and its seam 0.6, 42 a step, so 0.1 ms was to be had; the product reads twice the activations for it. |
| `hy_v4_flash` narrow layer as one cooperative launch: `k_b`, read, `v_b` and gate as blocks that wait for each other's counts | `bench_hy4_attn whole=1`, one row, the best of five shapes: **46.5 us** a window layer and **52.4** a sparse one at 2,048 positions, against 44.8–44.9 and 36.9–38.0 for three launches (WHY). Two launches fewer should be 5 to 6 us. All roles' code is in one kernel, which costs `k_b` and the read 2 to 2.6 (WHY); where the rest goes was not separated. |
| `hy_v4_flash` narrow `v_b` asked for ahead: into L2 by the read's launch, or two and four stretches ahead in its own | From the read's launch, us a window layer: **49.15 → 49.47** at one row, **67.5 → 73.0** at four; the read waits for its keys on the same bus. In its own launch one stretch ahead is as good as two or four. |
| `hy_v4_flash` narrow read's partials in binary16 | As fast as fixed point, and a layer's typical error is **0.72** half ulps against the tests' bound of 0.6; in steps of the split's maximum over 32767 it is 0.45, as in fp32. |
| `hy_v4_flash` decode choice with `k_b`'s blocks held back until every scoring block has asked for its keys, and also with its last candidates kept in registers in place of shared memory | A sparse layer at 32,768 positions, three rounds: one row **48.4–48.5** and **48.8–49.7 us** against 48.5–48.6 with neither; four rows 94.2–94.7 and 94.3–95.5 against 93.2–93.3. The bus carries the same bytes in either order. |
| `hy_v4_flash` decode scan over int8 codes of the pool keys, kept from pass to pass instead of the binary16 keys | **An estimate, nothing was built.** One row at 262,140 pools over two cards spends 61 us of a 124 us sparse layer in its scan (nsys): 33.5 MB a card, at 550 GB/s. A key's codes and its bound are some 136 bytes for 256, so about 33 us, and some 26 us a layer less once the few pools the bound leaves are scored again: 0.3 ms of a step of 14.2 at a million positions, half that at half the depth. | Some 36 MB a sparse layer and sequence at that depth, 0.4 GiB a card, and more state to keep: a frame fixed for the sequence, codes written as its pools complete, all of them made again after a prefix is restored. `hy4_settle` could not serve it either: it takes a multiprocessor some 80 us a row, so every scanning block would have to score its own candidates. |
| `hy_v4_flash` decode choice from the listed scores by two histograms, one of the keys for the bin that holds the 511th and one of the picks' pools to put them in order, in place of the threshold's bisection and the sort | The same picks. A sparse layer at 262,140 pools over two cards, four pairs: one row **122.3–123.0 against 124.0–124.5 us**, eight 217.9–218.4 against 221.8–223.2. | `hy4_choose` itself goes from 12.8 to 11.2 us at one row and from 15.8 to 10.6 at eight (nsys); what is left at one row was not taken apart. 0.02 ms of a step is not worth a second way to choose, as the first has to stay for a list that is not whole and for scores that share a bin. Nor were shorter lists for the exchange built: it takes 5.6 us at one row, so one that cost nothing would not save more than that. |
| `moe_low` codebooks as binary16 in shared memory, eight bytes for four weights, so that a lookup needs no widening | 18% fewer instructions and slower in both designs, three interleaved rounds, IQ3_S at 512 / 2,048 tokens: **3.75 → 4.61 / 6.79 → 7.56 ms** decoding into registers, 4.94 → 5.77 / 7.22 → 8.07 staging. 32 random reads of a word already collide in shared memory's 32 banks; of two words they have sixteen places to go. The lookups are bound by banks, not by what follows them. |
| `moe_low` wide, a dispatch block of 96 or 128 pairs or of 32 in place of 64; three or four blocks an SM; the products of two or four eights of pairs in turns | A card's half of "Nemo", MXFP4, a router's own picks, 2,048 tokens, one run each, ms a layer against **3.02–3.08**: 3.20 and 3.66; 3.16; three blocks 5.71, and with 32 pairs 3.34 and, four, 5.56; 3.02 and 3.04. A larger block has no room for its sums in 128 registers, nor a third one for anything. That an expert's later blocks unpack it again costs less than it looks: they run beside its first, and the L2 has the lines. |
| `moe_low` wide, 256 rows of weights a block over the same activations, so that they are loaded half as often | The same, two runs of each: **2.90–2.96** against 2.93–2.98 with activations four steps ahead, 2.93 with two, 3.30 with one | sixteen warps that wait for one another instead of two times eight; the barrier takes what the loads give |
| `moe_low` barriers to hold a block's eight warps to one step, so that L1 would serve seven of them what the first one loaded | Nothing at any interval: Hy at 2,048 tokens **12.88 ms** without, 12.76 / 12.82 / 12.79 / 12.86 with one every 8 / 4 / 2 / 1 steps (one run each, medians of five). The warps were not apart; L1 did not hold the lines. Loading them once into shared memory is what worked (WHY). |
| `qwen4exp` screened selection (WHY) with its floor taken from the whole row: each thread keeping the best eight keys of its chunk in registers, the block's 512th best of those the floor, in place of a level guessed from a sample and checked by a count | Slower than the guess at every depth, the same tokens. nsys at 200,000 positions, three sequences, one session each: `q4s_index_pick_settled` **8.26 ms** a launch against 6.09 with the sampled level (35.5 unscreened), `q4s_index_pick_seqs` **142 us** against 87 (282). `bench_qwen4`, 2,048-row passes: 2,445 tok/s against 2,502 from 131,072 to 200,000 positions and 2,332 against 2,405 from there to 259,000; three sequences decoding at 200,000, 157.4 against 162.4. A row's block is one multiprocessor and what it costs is its operations a key: holding the best eight is eight compare-exchanges for each of 50,000 keys before anything is counted, and the sample is 4,096 keys whatever the row's length. The exact floor stages fewer keys, and the selection over 5,632 staged keys was never the cost. |
| `qwen4exp` masked prefill read with a pass's query rows regrouped into tiles of sixteen that chose alike, in place of sixteen adjacent rows | Counted on the selections of a prefill at 26,624 positions (2,048 rows, 7,168 blocks, layers 3, 19 and 39), blocks read by a tile's rows between them: **2,118, 1,799 and 1,901** adjacent; 3,589, 3,493 and 3,857 in random tiles; 2,619, 2,139 and 2,566 sorted by four min-hashes of a row's blocks; 2,729, 2,509 and 2,758 sorted along the selections' first principal component; **1,799, 1,559 and 1,740** built greedily, each tile taking in turn the row that adds the fewest blocks. Adjacent rows already share most of what any sixteen rows share, and the greedy 13% is a sequential pass over 2,048 rows a layer. The rows' blocks are a property of each row; a warp a row reads only its own (WHY). |
| `qwen4exp` `q4_attn_rows` with the staged keys and values laid out a lane's operands consecutive, one 16-byte load for four steps of `Q K^T` and one for an output tile of `P V` | Kernel alone, 2,048 rows at 26,624 positions: **7.18 ms** a launch against 6.86 with a word a load. The loads were not what a window waited for; the eight words in flight were registers the accumulators had. The same of four steps' loads issued ahead of their `mma`s: 5.59–5.61 against 5.58. |
| `qwen4exp` `q4_attn_rows` with a head's dot products in four accumulators summed at the end, in place of one chain of 32 `mma`s | Same harness: 6.90 ms against 6.86 before the stage was double, **5.93 against 5.58** after. Twelve more registers at the ceiling. |
| `qwen4exp` `q4_attn_rows` with a staging warp's four keys loaded together before any is stored | Same harness: **5.99 ms** against 5.58 storing each as it lands: 156 bytes of spills. A warp's share of two keys or of eight: 5.62 and 5.77. |
| `qwen4exp` decode experts with activations quantized to int8, a scale a block of 32, contracted with `__dp4a` — llama.cpp's Q8_1 form (`ggml/src/ggml-cuda/vecdotq.cuh`) in the narrow kernels' load pattern, all four formats, gate, up and down | Faster by less than the gap and off the fp32 contract. `bench_moe_mma` under nsys, three sequences: Q4_K gate and up **105.4 → 89.4 us**, Q5_K 113.4 → 97.4, Q5_K down 75.1 → 57.0, Q6_K down 72.4 → 54.8; a layer's experts 0.167–0.192 → 0.152–0.160 ms, two interleaved pairs agreeing to 0.001. In the model (`bench_qwen4`, 512 positions): **139.0–140.1 → 144.2–146.1 tok/s** at three sequences over two pairs, 79.4 → 81.3 at one, one pair. `qwen4_forward` on the 19-token captures: logits at cosine **0.9962 and 0.9973** of the fp32 reference (max_abs 1.35 and 1.19) against 1.00000000, the last layer's hidden state 0.9931 and 0.9967, and further from llama.cpp than fp32 is (0.99170 against 0.99254, 0.99686 against 0.99831). The kernel is bound by its loads (WHY), so four multiplies an instruction buy 15–25% of it, and 4% of a step. |
| Gated DeltaNet split-layout projections (`gdn_proj_split_*`, the `qkv` and gate pair and the output projection) at one to four tokens contracted as integers: the activation at 22 bits a block of 32 in three byte planes, three `dp4a` a weight word, as the `qwen4exp` narrow experts are (WHY) | `bench_qwen4`, 512 positions, `LLMCUDA_GDN_INT_PROJ` alternating over two pairs of processes: **180.8 and 179.2 tok/s** in fp32 against **180.8 and 179.9** at three sequences, **93.2 and 93.4** against **92.8 and 92.9** at one. The pair is 50 us a launch at one token and 60 at three (nsys): 25 MB of weights at 75% of the card's streaming rate, and the tokens' arithmetic is not what it waits for. Not measured on `qwen35moe`. |
| `qwen4exp` integer narrow expert kernels reading a thread's activations as one record: `kq_quant16` writing each row as the sixteen words a Q4_K or Q5_K thread reads a trip (eight for IQ4_XS) — its bytes of the three planes, its blocks' scales and sums — so that a trip's sixteen scalar loads of the planes are four 16-byte loads | `bench_qwen4`, 512 positions, three sequences, three alternating pairs of processes: **180.4, 179.1, 178.7 tok/s** with the planes against **179.4, 179.4, 178.1** with the records, the same tokens; `moe_quant_formats_differential` passed. The activations are a few kilobytes a token that every block reads from the cache; how many instructions fetch them is not what the kernel waits for. |
| `qwen4exp` mixer's up projection (`q4s_mix_up`) with a channel's normalized streams loaded at the kernel's start, a register a stream and position, in place of where each is used after its gate's reduction | `bench_qwen4`, 512 positions, three interleaved rounds of processes: **183.1, 183.0, 183.2 tok/s** against 185.5, 183.6, 183.8 at three sequences, and **93.6, 93.8, 93.9** against 94.9, 94.6, 94.7 at one. The same bits. Sixteen more registers held across the weight loop cost more than the loads' waits, as the earlier hoist of its bottleneck loads did. |
| `qwen4exp` combine folded into the next mixer's norm (`q4_combine_norm`, WHY) only for passes under 64 rows, the two launches kept for a wide pass | `bench_qwen4`, 2,048-row passes to 4,096 positions, three alternating pairs of processes: **2,972, 2,940, 2,946 tok/s** against **2,907, 3,019, 3,018** fused at every width. What suggested it was an nsys table in which the fused kernel averaged 119 us a launch and the two it replaces 38 and 37: those averages were over a run's narrow launches as well as its wide ones. |
| `qwen4exp` decode step replayed as captured graphs: the twelve stretches of a step between the n-gram embedding and each attention layer's indexer and read, whose arguments carry a position, each captured the second time a step sees the same sequences | `bench_qwen4`, 512 positions, three sequences, `LLMCUDA_QWEN4_GRAPHS` alternating over three pairs of processes: **166.6, 166.4, 165.5 tok/s** direct against **165.9, 165.2, 165.4** replayed, the same tokens. The host's part of a step fell from 4.6 ms to 1.7 and the device's wait rose by the same 3 ms: the step is bound by its kernels, and on Turing a graph node costs the launch gap it replaces (WHY, "CUDA graph capture"). What the step was losing was the host's argmax (WHY, "Sampling"). |
| `qwen4exp` batched step with each sequence's attention read on a stream of its own, forked and joined by events as the `qwen35moe` batch step's is, each with its own gathered-rows scratch | `bench_qwen4`, 512 positions, three sequences, one binary with `LLMCUDA_SERIAL_BATCH_ATTENTION` alternating over three pairs of processes: **150.8, 148.8, 150.1 tok/s** serial against **143.4, 141.0, 141.8** concurrent. The reads are 28 us a sequence, three a layer over ten layers; a fork, two joins and the waits cost more than overlapping them returns. Not measured at a depth where the read is sparse. |
| `qwen4exp` integer narrow expert kernels with activations at sixteen bits, two `dp4a` a word | Faster and outside the gate. `bench_moe_mma`, Q4_K gate and up with a Q5_K down: **0.110–0.112 ms** a layer at three sequences against 0.120 at 22 bits and 0.186 in fp32. Against the scalar reference (`moe_quant_formats_differential`): max_abs up to **8.2e-5** where the fp32 kernels' is 1.6e-6, and IQ4_XS failed the relative bound on an output near zero (-0.053797 against -0.053801, max_rel 1.16 at a limit of 1). At 24 bits a thread's sum passes an int and each term takes two int-to-float conversions: 0.124. |
| `qwen4exp` IQ4_XS expert gate and up with the weights laid out in the order a warp reads them, as `muse-glimmer`'s are (WHY), in place of the file's | `bench_moe_mma`, a real layer, at one, three and four tokens: **0.049, 0.105 and 0.133 ms** against 0.049, 0.106 and 0.132 in the file's order with the same sixteen weights a thread. Sixteen weights a thread already make a warp's load close to one run, and the stacks in another order would have been a second copy of them beside the one a wide pass reads. |
| `qwen4exp` quantizer of the gate and up output fused into the launch that makes it (`kq16_ffn_*`), to save a launch a layer and the fp32 rows between | Same harness: **0.047, 0.108 and 0.137 ms** at eight warps of four rows against 0.049, 0.106 and 0.132 apart; 0.050, 0.119 and 0.151 at sixteen of two; 0.065, 0.135 and 0.180 at four of eight. The scale is a block of 32 outputs', so one block must make all 32: 124 registers where 93 did, and a quarter of the blocks to fill the card with. The launch saved pays for that at one token and not at three. |
| `qwen4exp` expert gate and up with the whole activation row held in registers across a warp's output rows, as the down projection's is (WHY) | Same harness, two rounds, ms at one, three and four tokens against **0.046, 0.096–0.097 and 0.120–0.121** reading it again for every two rows: four rows one at a time on one reading, **0.045–0.046, 0.095–0.096 and 0.120**, no change; twice two rows, 0.046–0.047, 0.098–0.099 and 0.125, at the ceiling of 128 registers; four times two, 0.051, 0.104–0.105 and 0.137–0.138. A row is 2,048 wide, eight trips, where the down projection's 512 are one; the activations are a few kilobytes a token that every block reads from the cache. |
| `qwen4exp` bf16 mixer's up projection (`q4s_mix_up_bf16`) with the stream mean at its end made by one lane of each warp, where all 32 make it and one stores it | 81 synthetic matrices in turn, the same bits: **11.87 → 11.75 us** a launch at one position, 17.0 or some 20 from run to run either way at three, **18.0–18.2 → 18.6–19.0** at four. Lanes masked off still sit through the instructions, so the sigmoid and the sums cost what they did, and a load every lane makes of one address is one access. What is left is the branch. |
| The same kernels for a Q6_K down projection, its offset of 32 taken off once a thread | `bench_moe_mma` under nsys, three sequences: **82 us** a layer against 72 for `kq_down_gemv_q6k`. A thread has eight weights for four loads — index word, bit pairs, the sixteen scales, `d` — where the K-quants with a minimum have sixteen for three. It stays fp32. |
| The same kernels with a trip's weight words loaded a trip ahead | 0.110 against 0.113 ms a layer at four warps, 0.124 against 0.116 at eight (sixteen-bit form). Nor did the block's shape move it: 0.112–0.123 from two to eight warps of two to eight rows, 0.133 at one warp. |
| `qwen4exp` narrow expert kernel (`kq_row_dot`, Q4_K and Q5_K) with each trip's index words, fifth bits and sixteen header bytes loaded a trip ahead of their use, as the mixer's batched block loads ahead (WHY) | `bench_moe_mma`, layer 10 (Q4_K gate and up, Q5_K down), three alternating pairs of processes: **0.085–0.086 ms** a layer at one sequence against 0.077, **0.212–0.213** at three against 0.186. Loading only the header ahead of the trip's sums: 0.076–0.077 and 0.185–0.186, no change. The kernel is not waiting on its weight loads; a trip's worth of words held across the loop is registers the nibble arithmetic had. |
| `qwen4exp` narrow expert kernel with one table load a byte: 256 pairs of floats indexed by the whole index byte, in place of two loads from a 16-entry table and the nibble arithmetic | `bench_moe_mma` under nsys, one sequence, Q4_K gate and up: **64.6 us** a layer against 43.0. Sixteen entries have a bank each; 256 share the 32, and a warp's 32 lookups queue. |
| The same kernel with eight or sixteen index bytes a lane, to unpack a row's scales four or two times instead of eight | **42.3** and **55.3 us** against 42.7 at four. Unpacking is 11 us of the kernel (32.3 without it) but fewer unpackings buy nothing: past four bytes a lane a warp's load is no longer one run. Two or four rows a warp on one staging of the activations: 43.4 and 45.5 against 43.0. Staging the down projection's 512 activations: 31.4 against 30.0. |
| `qwen4exp` mixer's up projection with each word's positions loaded ahead of their arithmetic, as its down projection is (WHY), a lane's two weight words read one at a time, eight warps a block | Micro-benchmark, 81 weight sets in turn, warm: **9.8, 12.6, 16.0 and 18.6 us** a launch at one to four positions against 8.1, 10.6, 13.3 and 16.4. Its activations are a position's 256-float bottleneck, which every block reads from the cache whichever order they are issued in; the hoist only lengthens the registers' lives. With the two words one 8-byte load and four warps a block it is the faster form (WHY). |
| The same hoist in the down projection's block of one position | **11.3 us** against 10.1: one position's activations are a third of the bytes and were not what it waited on. It keeps the interleaved loop. |
| `qwen4exp` mixer's wide projection with 1, 2, 8 or 16 output rows a block in place of 4, a lane owning a whole scale block | nsys, decode at 512 positions: **14.5, 12.4, 12.6 and 30.6 us** a launch for one sequence against 10.3, and 39.6, 26.4, 36.4 and 63.3 for three against 25.8. Fewer rows a block is more blocks each reading the 8,192 activations again; more is more registers than a thread has. A scale block dealt to eight lanes, a word each, makes one row a block the faster (WHY): the rows were not what it was waiting on. |
| `qwen4exp` routed experts on the integer tensor cores from 8 rows, where the Q6_K path starts | `qwen4_forward`, the 19-token capture as one pass: logits at cosine **0.9978** of the fp32 reference against 1.00000000 with the experts in fp32. This model's experts read a stream mixer's output, not a normalized residual, and its int8 rounding costs more than Qwen3.6's does at that width. The tensor-core form starts at 64 rows; narrower passes are fp32. |
| `qwen4exp` mixer gate projection a thread an output channel, each walking its four 256-wide rows alone, the bottleneck staged in shared memory | nsys, 816 decode steps: **41.5 us** a launch, 3.3 ms a step, against 8.4 + 2.5 us for the projection and the gated mean it replaced. A thread's 32 words a row are 32 loads no other thread shares. A warp a channel, a lane eight inputs of each of the four rows: **9.0 us**. |
| `qwen4exp` attention block's four projections on the fp16 tensor cores at prefill, as the Gated DeltaNet's and the mixers' are | `bench_qwen4`, 2,048 rows in 512-row passes, one session each: **2,193 tok/s** against 2,174 on the integer path, attention blocks 52.5 ms against 54.4. Inside what one session resolves; the integer path stays. |
| `qwen4exp` Gated DeltaNet and mixer projections on the integer tensor cores at prefill (`LLMCUDA_HALF_GEMM=0`) | Slower and further from fp32: **1,934 tok/s** against 2,174 on the fp16 path, and hidden states at mean cosine **0.98630** of the fp32 pass (worst position 0.848) against 0.99089 (0.946), over 512 positions. It agrees with llama.cpp slightly better (0.98761 against 0.98612), because llama.cpp rounds the same way. |
| `qwen4exp` prompt tail run as exact passes at every power of two | 1,855 tokens as 512 × 3 + 256 and six narrow passes: **1,310 tok/s** against 2,101 with the tail folded into wide pieces. The six passes for 63 rows read 370 experts a layer between them (WHY). |
| `inkling2_loop` decode GEMM: eight warps a 16-row tile, operands still loaded a pair at a time | `bench_inkling_dg`, GPU 0: 82.0 us for the 8,608 × 2,304 Q8_0 pack against 87.2 with one warp a tile, NVFP4 gate/up **184.6** against 210.5. The bound is load instructions, which more warps do not remove; the permuted wide-load order is 43.5 and 87.8 (WHY). |
| `inkling2_loop` decode GEMM: wide loads staged through a per-warp shared tile to keep the natural `k` order | **85.8 us** Q8_0, **221.5 / 117.4 us** NVFP4 gate/up and down, against 82.0 / 184.6 / 84.6 unstaged: the store, the barrier and the reload cost more than the loads saved. Permuting `k` gets the wide loads with no staging. |
| `inkling2_loop` NVFP4 decode loads shared across a lane group by warp shuffle: lanes `t` 0 and 2 load 16 bytes for two sub-blocks, lane 1 the four scales, three shuffles hand them round | `bench_inkling_dg`, three interleaved pairs, on a split data/scale layout: gate/up **65.6–65.7 us** and down 34.1, against 65.5–65.7 and 35.1–35.2 as stored — three loads a row-chunk in place of twelve bought nothing, where the same split layout with one 8-byte and one 1-byte load a lane read 59.3 and 31.1. A shuffle costs what the load it replaces does. The tile-major records (WHY) are 44.8 and 25.0. |
| `inkling2_loop` decode attention leaving values unread where the probabilities are zero: a probability under 2^-25 of the span's running maximum is zero in both binary16 parts, so eight keys that are that for all three heads contribute nothing and their value rows (half the bytes) need not be loaded — exact | Decode after 126,976 positions at N=3, attention stage by CUDA events: **23.5 ms** a step with the skip against 23.1 without, and 23.5 again with the running maximum started at the sink's logit so that keys far under the sink qualify too. It never fires: on these caches (the bench's pseudo-random prompt) no eight consecutive keys sit 17 logits under their span's maximum for every head. Not measured on real text. |
| `inkling2_loop` decode attention with a step's key and value loads issued a step ahead (none of them depends on the step before), so the bus works under the MMAs — bit-identical | `bench_inkling_attn 126976`, a full layer: **2.70–2.72 ms** at three rows against 2.69, 960 us at one row against 978. The kernel already reads at 95.5% of a bare coalesced read (606 GB/s) and at 98% of itself with the arithmetic removed; there is no stall for the earlier loads to hide. The one-row gain is 0.15 ms of a 21.7 ms step, under what a model run resolves. Not shipped. |
| `inkling2_loop` on HIP: the byte-permute int8 to binary16 conversion (`wm_scale_i8`: sign bit flipped, `0x64` permuted above each byte, 1152 subtracted, the scale multiplied — the same bits) in the prefill GEMM's Q8_0 weight loads (`hg_weights`) | `bench_inkling 49152 32 1`, Radeon RX 9070, chunk 1024, q8_0 caches, three interleaved pairs: the q, gate, k and v projection stage **4.40–4.41 s** against 3.86–3.90 with the compiler's conversion an element, while the same change took prefill attention from 8.0 s to 7.0. Fewer instructions in `hg_q8_256` (16 permutes, 16 adds and 8 xors for 16 sign extensions, 32 converts and 16 moves), but four dependent steps between the load and the product where the per-element ones are independent (`s_wait_alu` 808 → 1,070). The attention scans, the decode GEMM and the low-bit weights keep it; this load keeps `wm_scale_i8_cvt`. |
| `inkling2_loop` attention on HIP with the scan's exponentials as CUDA's `__expf` has them, `2^(x log2 e)` on `v_exp_f32`, in place of `expf`'s correctly rounded expansion (a dozen instructions and a branch, nine a 16-key step) | `bench_inkling 49152 64 1`, Radeon RX 9070, chunk 1024, q8_0 caches, three interleaved pairs: prefill attention **6.09–6.11 s** against 6.16–6.21, decode attention 0.197–0.198 s over 64 steps against 0.206–0.207, whole prefill **1578–1587 tok/s** against 1572–1586 and decode 66.7–67.6 against 66.6–67.0. Error against the f64 oracle unchanged. Under 1% end to end for a change of numerics; the scan's exponentials are not what bounds it once its state is not spilled. Not shipped. |
| `inkling2_loop` prefill attention on HIP over q8_0 caches with a key-value head's three query heads in one block, each 16-key step's keys and values converted once into a double-buffered LDS stage (rows padded against bank conflicts, one barrier a step) and read from there by the three — bit-identical | `bench_inkling 49152 16 1`, Radeon RX 9070, chunk 1024, q8_0 caches, attention stage against **6.10–6.20 s** a head a wave: the three waves staging together **7.67 s**; with the next step's codes prefetched into registers **9.14 s** (55 VGPRs spilled at the 256 ceiling); with a fourth wave doing all the staging a step ahead **7.13 s**. Removing the conversion outright measures 4.43 s, so it is 29% of the kernel, but a barrier a step and the operand reads back from LDS cost more than two thirds of it. Not shipped. |
| `qwen4exp` on HIP with a host-memory layer's routed experts read in place by the prefill's wave-matrix product, as a decode step reads them | `bench_qwen4`, 2,048 positions in passes of 512, four layers in host memory: **155 positions/s** against 1,180 with every layer on the card — about 720 ms a host layer a pass. The product reads a weight tile, decodes it and waits for the next, and over PCIe each wait is the bus's latency. Copying the layer's three stacks into one device buffer for any pass of 32 or more positions (`hipMemcpyAsync`, 0.27 GiB) gave **1,142–1,150**. Decode keeps reading in place: one position touches only its eight experts' rows. |
| `qwen4exp` on HIP: the indexer's block selection at decode made from a histogram the scoring waves fill — each wave adds its score's upper 16 bits to a 32,768-bin count in device memory (one atomic a block, zeros left uncounted), and one workgroup walks the bins to the threshold's, reads the scores once into two masks a thread and settles the lower 16 bits among the scores in that bin — the same blocks | `bench_qwen4`, Radeon RX 9070, 65,536 positions (16,384 blocks), 11 host expert layers, q8_0 caches, three interleaved pairs: the indexer **0.82 → 2.86–2.89 ms** a decode step, the step 12.8–13.2 → 14.5–15.0 ms. At 16,384 positions with the atomics added and the old selection kept: **0.28 → 0.91 ms**, against 0.97 with the new one. The atomics are the cost, not the selection: one a block on device memory from every workgroup of the grid is slower than the six passes over the scores it replaces, and grows with the blocks as they do. Slices shortlisted by workgroups that share nothing ship instead. |
| `qwen4exp` on HIP: a host-memory layer's routed stacks copied to the device on a stream of their own, the host waiting only for the staging buffer's last readers (an event after the previous host layer's down product), with a group's passes run through each layer's first half (mixers, Gated DeltaNet or attention) before any pass's feed-forward so that those halves are queued to run under the copy — bit-identical | `bench_qwen4`, Radeon RX 9070, 8,192 positions in passes of 512 run four at a time, 11 host expert layers, q8_0 caches, three interleaved pairs, wall clock: **1,122 / 1,121 / 1,110 positions/s** against 1,163 / 1,149 / 1,147 with the copy on the pass's stream; the routed experts' stage 3.35–3.39 s of device time against 2.68–2.72. The copy does run beside the kernels, and the expert products it runs beside lose more than the copy took: which of the bus, the host thread blocked in the event wait, or the reordered halves costs it was not separated. |
| `qwen4exp` on HIP: a group's routed down products one pass at a time, where the gate-and-up product runs over the group's four passes together — a quarter of the down output held (`DOWN_PASSES` 1 against 4), bit-identical | `bench_qwen4`, Radeon RX 9070, 16,384 positions in passes of 512 run four at a time, 8 host expert layers, q8_0 caches: **1,593 positions/s** against 1,653–1,655, for passes and their scratch at 0.39 GiB against 0.42. A pass's pairs alone leave the down product's chunks of 64 a quarter full, and it decodes an expert's rows once a chunk. |
| `qwen4exp` on HIP: the stream mixers' down projection reading a binary16 copy of its input made ahead of it, as the other wave-matrix products do — by `gq_to_half`, or fused into the kernel that normalizes the input (`gq_mix_in`) — bit-identical | Same bench, three interleaved pairs each: the mixers' stage **1.30 s** (a pass of its own) and **1.39–1.41 s** (fused) against 1.18–1.19 with the fp32 input rounded as it is read. The projection is one block of weight rows, so no wave converts a value twice; the copy is 8 MiB written and read for nothing, and fused it is a scattered two-byte store an element in a kernel that had none. It keeps the fp32 read (`Activations::F32`). |
| `inkling2_loop` DSpark with every block the configured seven tokens | One run each, 200 tokens: a 30-token history-book opening **4.92 s** against **3.3** plain — 91 steps, 108 of 619 drafted tokens kept, every one of them a verified row — and a `quicksort` signature **2.35 s** against **3.15**. Prose is kept too rarely to carry a block; code is not. |
| The same asking for `2 kept + 1` tokens after each block | Three interleaved server pairs, 400 tokens streamed: the history prompt **62.0–62.2 tok/s** against **70.6–71.1** plain, 2K of wikitext **64.9–65.0** against **69.0–69.5**, the `quicksort` prompt **108.1–108.5** against 70.6–70.8, 1.3K of Rust **101.2–101.6** against 64.6–69.3. Still a loss wherever the first draft is kept about half the time: one draft is two thirds of a step. |
| The same with a rest after rejected blocks (none after the first, then 1, 3, 7, 15 plain steps) | **65.0** on the history prompt, **64.7** on wikitext, code unchanged (one run each). A rest only follows a block rejected whole, and the loss is in the blocks after a kept draft: half-kept, they still verify every row. |
| The record alone choosing the block, without the longer block after one kept whole | Prose **68.0–68.5** (the best measured) but the `quicksort` prompt **97.1–97.5** where blocks of seven reach 108–114: its drafts were 83% kept, the record settled near blocks of four, and never tried the positions past them. Starting the record at 0.9 instead of 0.75 did not move it (**97.5–99.1**): the positions were reached and the average still undersold them. |
| `inkling2_loop` depth mix in one pass, forty running sums in a local array | The mix-and-norm stage **28 → 40 us** a launch (CUDA events, N=1 decode). The array lives in local memory, and a pass a sum over 2,304 elements was never the cost: a row's block is one SM, and that is the bound. |
| A contiguous span of the row per thread in the `inkling2_loop` per-row kernels | Controller stage **42 → 60 us**. Every `blockDim`-th element is already coalesced across a warp; a contiguous span per thread makes each warp load touch 32 lines. |
| Scaling the routed down projection once per 32-element block | `moe_expert_down_mma` converts and scales its int32 pair after every `m8n8k16`, though a Q8_0 scale and an activation scale both span two; accumulating both steps first halves the `I2F`s, as `mma_q8_0_proj_split` and llama.cpp's `mmq` do. `bench_moe_mma` at 8,192 tokens: 22.7 and 21.3 ms against 22.3, inside the bench's own spread. Model, six pairs (GPU 0, one sequence): **1.001–1.004×** at 2,048 tokens, **1.004–1.008×** at 6,138, with last-token logits moving 1.52 and 0.24 max-abs on the synthetic prompt (argmax unchanged), and `int8_forward`'s cosine against the fp32 path 0.999733 against 0.999809 with per-step scaling. Scored against llama.cpp's last-token logits on real text it is `1 − cos` 8.90e-4 against 8.14e-4 at 2,048 tokens and 1.69e-3 against 1.82e-3 at 512: nearer once, farther once. Under 1% for a rounding change nothing shows to be the more accurate one; the kernel is not bound by this loop. Not shipped. |
| A wider routed-expert tile to cut weight traffic at 6,138 tokens | Ablation on `bench_moe_mma`, 8,192 tokens: every dispatch block made to read expert 0's weights (all weight traffic a cache hit) is 19.5 ms against 21.3–22.7; every slot made to read the first 64 activation rows is 19.5; both, 18.5. Removing *all* weight DRAM traffic is worth at most 10–14% of the two GEMMs, and 128 slots a block would remove about 40% of it, at one block an SM (38 KB of shared against 27). Under 2% of a pass before the occupancy loss. Not built. |
| Dense K2 cuBLAS with materialized half operands | Half-rounded dense weights and inputs fail three-sequence batch prefill at **0.31854** logit max-abs (limit **0.02**); high/low half operands with sixteen-bit inputs still fail the 42-token full-width/chunked comparison at **0.30180**. Rejected on correctness before any throughput claim. |
| Exact twelve-bit K2 dots on half tensor cores | Exact in fp32 and bitwise-tested, but the 128-row/64-token prototype reports **276–324 bytes** of spill stores. Split over 512 threads, 512-token query/value still take **1.332/1.428 ms** (Q4) and **1.401/1.793 ms** (Q6), above compact integer calibration. Rejected on timing. |
| Direct register staging for dense Q4 and Q6 | GPU 0, 512 tokens: Q4 query **0.748 ms** vs shared-staged **0.681 ms**; Q6 query/value **1.008/1.412–1.433 ms** vs roughly **0.945/1.05 ms**. Q4 routed values improve, so direct staging is kept for that path only. Rejected for dense and Q6. |
| Smaller Q4 register tiles in both dimensions | GPU 0 routed values at 512 tokens: 128 × 16 **0.683–0.715 ms**, 64 × 32 **0.728–0.774 ms**, 64 × 16 **0.835–0.922 ms**, vs **0.590–0.594 ms** for 128 × 32; also slower at 2K. Fewer live accumulators do not repay repeated weight traffic. Rejected at calibration. |
| Smaller Q6 expert tiles based only on the value benchmark | 32 columns × 64 rows: 512-token routed values **0.919–0.974 ms**, but 2K costs **3.264–3.610 ms**; full-model Q6 at 512 tokens **1,096.91 ± 2.48 tok/s** vs **1,144.49 ± 0.43** for 64 columns. The value-only gain does not survive real routing. Rejected; keep 64 columns. |
| Reusing both Q4 nibble halves inside routed decode | Helps N=1 values (**22.9–23.0 us**) but costs **72.2–72.4 us** at N=3, vs the original ordering's **47–54 us**. Rejected before numerical and model gates. |
| Explicit block-residency bounds on K2 decode | GPU 0, N=3, eight-block bound: Q4 query/value **42.8–43.0/60.8–60.9 us**, Q6 **49.9–50.1/75.2–75.5 us**, vs unrestricted **43/47–54** and **47/62 us**. Four- and sixteen-block bounds also fail to improve the routed path. Rejected. |
| Four lanes per K2 decode scale group | GPU 0, N=3: Q4 query/value **55.4/79.8 us**, Q6 **68.9/106.8 us**, vs control **43/47** and **51/62 us**. Shared dots need extra intra-group reductions before the fixed fp32 tree; the Q4 N=1 query gain (**27.4 us**) does not offset this. Rejected. |
| Precomputed Q4 scale products and byte-expanded Q6 records | 192-byte Q4 and 276-byte Q6 records move unpacking to upload. GPU 0, N=3 query/value: Q4 **43.7/54.9 us**, Q6 **53.0/71.0 us**. Q4 routed prefill improves in calibration, but decode does not repay the extra residency. Rejected before full-model gates. |
| 128-token dense K2 nibble tiles | The 128-column Q4 tile uses **48 KiB shared memory**; at 512 tokens it takes **0.9602/0.9599/0.9618 ms** vs **0.681 ms** for 64 columns. More reuse does not offset the resource cost. Rejected. |
| Unrolling fixed-width K2 decode loops | GPU 0, N=3, unroll factors 2/5/10: Q4 query **44.9/46.0/282.4 us** vs **43.0 us** at factor one; Q6 **51.6/56.3/65.0 us** vs **47.1 us**. Statically specialized routed Q6 also loses (N=1 **41.8 us** vs near **33 us**). Rejected; routed widths stay dynamic. |
| Staging the whole dense K2 activation once | One shared-memory copy per block on the 2,560-wide dense path. GPU 0, N=3 query: Q4 **63.5–63.7 us**, Q6 **50.0 us**, vs unstaged **43/47 us**. Staging and residency cost exceed the savings. Rejected. |
| K2 Q6 low-nibble and high-two-bit planes | Three alternating GPU 0 pairs, N=3: query **54.17 / 54.27 / 54.10 us** vs packed six-bit **50.87 / 50.90 / 51.10 us**; routed values **66.37 / 66.57 / 67.67 us** vs **62.47 / 62.70 / 62.53 us**. Separate planes need two distant word loads per group. Rejected; see WHY. |
| K2 Q4 records in consecutive eight-nibble words | Three alternating GPU 0 pairs, N=3: query **49.37 / 49.50 / 49.40 us** vs **45.77 / 45.80 / 45.80 us**; routed values **58.13 / 52.67 / 52.90 us** vs **48.67 / 48.70 / 50.70 us**. Tensor-core staging gets simpler, but decode loses group-contiguous loads. Rejected; the native layout stays. |
| Double-buffered K2 tensor-core staging | Two 31 KiB Q4 stages (62 KiB shared). GPU 0: `attn_q` **412.6/412.2 us** at 512 tokens and **1526.8/1513.9 us** at 2,048 vs single-stage **362.2** and **1342.3/1342.0 us**; routed `ffn_gate` **437.0/439.0 us** vs **405.6/403.2 us**. Q6's 39 KiB stage cannot be doubled within 64 KiB. Rejected. |
| Sixteen row warps per K2 router block | Sixteen warps per block instead of four; bit-identical. nsys at 2,048 tokens, whole pass: **20.60 ms** (Q4) and **20.25 ms** (Q6) vs **20.86** and **19.69 ms**. The F32 router projection is not bound by re-reading activations. Reverted. |
| 32-token K2 router blocks | Four (or two) token warps per block, cutting the L2 weight stream fourfold; bit-identical. nsys, Q6 2,048-token pass, GPU 1: **12.35 ms** (four) and **12.14 ms** (two) vs **12.16 ms** (one). Weight re-reads do not bind either; L1 load throughput per FMA was not measured. Reverted. |
| FP32-pipe conversion for every K2 Q6 term | Removes `I2F` from the Q6 epilogue; exact. Full model, GPU 0: Q6 **1911.72/1895.33 tok/s** at 512 tokens and **2175.50/2161.89** at 2,048, vs **1980.31/1948.40** and **2255.26/2224.55** with one conversion per pipe. Two adds per conversion overload the FP32 pipe. Rejected; the split stays. |
| No subtile skip in dense K2 tensor-core tiles | Every 8-token subtile computed, padded tail included, to drop per-subtile branches. Same rounds: Q6 **1947.31/1938.97** and **2220.03/2212.80 tok/s** vs the shipped kernel's numbers in the row above; Q4 flat (**2500.02/2501.65** and **2769.18/2767.32** vs **2508.76/2487.25** and **2766.21/2751.43**). Rejected. |
| 64-row K2 tensor-core tiles, two blocks per SM | Full model, GPU 0: Q6 **1658.29/1657.12 tok/s** at 512 tokens and **1893.67/1888.49** at 2,048, vs **1994.39/1986.69** and **2276.96/2269.38** for 128 rows; Q4 **2098.68/2092.06** and **2318.56/2316.96** vs **2557.57/2563.93** and **2834.84/2829.07**. Half the rows doubles activation staging per MMA; the second block does not hide it. Rejected. |
| Magic conversion in only some K2 Q6 scale groups | Two (or one) of four scale groups convert via the FP32 pipe, the rest via `I2F`. Full model, GPU 0: two groups **2003.09/1997.90 tok/s** at 512 and **2301.05/2297.58** at 2,048; one group **1980.11/1979.35** and **2279.68/2278.83**; all four (shipped) **2000.75/1981.36** and **2282.43/2266.92**. Two groups is within spread; one loses. The uniform loop stays. |
| De-phased staging in K2 Q4 tensor-core tiles | Q6's de-phased, double-buffered arrangement applied to Q4 (50,000 bytes shared). Full model, GPU 0: **2590.61/2572.80 tok/s** at 512 tokens and **2872.95/2867.13** at 2,048, vs **2661.70/2656.46** and **2942.16/2945.18** single-buffered. Q4's nibble staging is too light to repay it. Rejected. |
| Q4 sixteen-bit dots using exact half digits | 64 × 64 HMMA prototype on raw Q4 codes and high/low activation bytes as half. GPU 0, 512 tokens: query **1.109–1.208 ms**, routed values **1.955–2.014 ms**, vs integer **0.620–0.647 / 0.898–0.913 ms**. More shared-memory traffic and lower-throughput tensor instructions. Rejected on timing. |
| Interleaved high/low activation words in K2 GEMV | GPU 0, Q4, N=3: `ld.global.v2.u32` loads take **63.3–63.4 us** (query) and **72.3–72.7 us** (routed values) vs separate byte planes **42.9–43.8 / 53.9–54.5 us**. Fewer load instructions, but double the stride between neighbouring scale groups, plus packing work. Rejected. |
| K2 Q6 prefill row tile 128 | GPU 0, 512 tokens: query **0.997–1.083 ms**, routed values **1.458–1.545 ms**, vs 64-row **0.860–0.935 / 1.096–1.130 ms**. **39,168 shared bytes and 177 registers** allow one block per SM; relaxing the launch bound does not recover the loss. Rejected. |
| Fully scaled f16 operands for K2 projections | HMMA on dequantized weights and half activations. N=1 Q4/Q6 query **81.5 / 75.3 us** vs integer **29.1–29.4 / 33.8–33.9 us**; best routed N=3 **166.6 / 218.4 us** vs **49.3–50.0 / 62.4–62.7 us**. At 512 tokens dense query improves (**0.547 / 0.618 ms**); routed values **1.031 / 1.128 ms** vs **0.898–0.925 / 1.135–1.141 ms**. Every decode tile loses. Rejected on timing. |
| Reusing K2 decode rows across matching routes in one CTA | Q4 at three tokens with identical expert ids: **77.9 / 77.8 / 77.8 us** vs the direct path's distinct-route **53.1–53.6 us** (different inputs, not an end-to-end A/B). One larger per-thread accumulator loses more parallelism than it saves in unpacking. Rejected. |
| Asymmetric eight-bit K2 activation projections | Q4_K_M with attention/value and routed FFN at eight bits fails the six-token final-norm gate (**cosine 0.999169**, required **0.9995**). Q6_K all-eight passes, but calibration gives **20.83 / 37.90 ms** (N=1/3, context 512) and **887.15 ± 1.57 tok/s** at 512-token prefill. Sixteen bits stay. |
| Zero-centered Q8_1 arithmetic for K2 projections | Passes six-token captures, fails the 26-token science capture: Q4 logit **max-abs 0.9601** (gate **0.75**), Q6 block 28 **max-abs/RMS 0.4033** (gate **0.3**). Matching MMQ's sum tree still fails (Q4 **0.9264**; Q6 final-norm **cosine 0.9992134**, gate **0.9995**). Half Q4 coefficients fail even six tokens (**0.4350**). Rejected as production precision. |
| K2 routed token tile 128 instead of 64 | GPU 1, three pairs, 64-row/128-token vs 128-row/64-token: Q4 routed values at 512 tokens **2.6729 / 2.6539 / 2.6241 ms** vs **1.0065 / 1.0413 / 1.0066 ms**; at 2K **4.7136 / 4.8219 / 4.7916** vs **2.5676 / 2.6749 / 2.6096 ms**. One resident CTA, and sparse expert runs pad more. Rejected. |
| Predicate Q4 nibble staging on live rows and load coefficients separately | Three alternating GPU 0 pairs, 512 tokens, ordinary → candidate: query **0.6678 / 0.6999 / 0.6978 → 0.6929 / 0.7170 / 0.7253 ms**; routed values **0.9289 / 0.9687 / 0.9732 → 1.0271 / 1.0497 / 1.0670 ms**. Fewer redundant metadata loads lose every pair. Rejected before the full-model gate. |
| Qwen3.6's input embedding in mapped host memory | 0.50 GiB of VRAM. Three alternating GPU 0 pairs, `bench_worker_decode` at 2K: N=1 **−0.5 / −0.2 / −0.1%**, and with each row first staged through shared memory so a gather is one PCIe round trip, N=1 **−0.4 / −0.2 / −0.2%** and N=3 **−0.3%** in all three. The cost is the round trip on the step's critical path, not the gather's loads; it vanishes in K2's longer step, so only K2 does it. |
| K2 Q6_K records at 212 or 216 bytes (from 224) | 1.56 GiB less idle on Q6_K at 212 (1.05 GiB at 216 by the record arithmetic). Three rotated rounds, GPU 0: decode at 2K **+0.9–1.0%** (N=1) and **+1.3–1.9%** (N=3) at 212, but prefill to 8K **−0.5 to −0.9%** at both, and the standing cell's shapes at 212 **−0.0 to −1.4%** (512) and **−0.5 to −1.5%** (2,048) — the thin Q6_K 2K cell. Alignment to 32-byte sectors (216) did not help, 128-byte lines did: the prefill tile stages 384-byte windows of a four-row record group. Kept at 224. |
| Expanding K2 Q6 weights to byte codes | 304-byte records hold **44.57 GiB** at 512-token prefill on a 47.27 GiB card, vs **36.51 GiB** for the 240-byte packed format, leaving little cache capacity. Do not trade the context pool for an unpacking shortcut without an end-to-end measurement. |
| Tiny tensor-core K2 dense decode | GPU 2, Q4 query: eight-token/32-row MMA tiles take **161 / 172 us** at one/three tokens vs vector **31 / 47 us**. Most columns are padding; tensor-core setup cannot be amortized. Rejected. |
| DP2A for K2 sixteen-bit activation digits | Q4 query **33.3 / 65.5 us** at one/three tokens vs DP4A **31.1 / 46.6 us**; correctness gates pass. The wider packed operand does not repay its unpacking and instruction cost. |
| Smaller K2 Q4 prefill row tiles | Q4 query at 512 tokens: 64-row tiles **806.7–832.7 us** vs 128-row **689.5–699.4 us**. A 32-token/64-row routed-value tile (**1004.9–1015.0 us**) does not justify the dense loss. Keep the wider dense tile. |
| Sixteen-bit K2 digits rounded to half coefficient products | 26-token heat-transfer prompt: Q4 logit error **0.8241**, cosine **0.9994492**, vs six-token gates **0.75 / 0.9995**; the sixteen-bit control also misses (**0.8021 / 0.9994252**). Imitating one publisher rounding detail does not establish agreement; six-token captures do not certify longer prompts. |
| Eight-token dense projection tiles at K2 decode width | Three tokens, GPU 0, layer-3 query weights, three rounds: Q4_K four-token tiles **50.2 / 50.1 / 50.1 us** vs eight-token **58.8 / 58.9 / 58.7 us**; Q6_K **36.5 / 36.4 / 36.4** vs **40.8 / 40.8 / 40.8 us**. Keep four-token tiles below eight physical tokens. Rejected. |
| Grouping K2 value experts at decode width | Layer-3 value stacks, top-4 routes, dispatch included, GPU 0. Three-token scalar/grouped: Q4_K **115.7/126.1, 114.6/123.2, 112.0/122.9 us**; Q6_K **98.1/120.2, 98.0/120.3, 98.3/120.5 us**; one token also loses. Padded dispatch and a second launch outweigh row reuse. Grouping starts at eight physical tokens. |
| Cooperative loading before an exact-order GDN gate contraction | Bit-exact at N=1/3/7; registers 64 → 45, but N=3 latency rises **3.857/3.869/3.868 → 4.237/4.245/4.245 us**. Rotating 30 weight pairs: **5.241/5.273/5.272 → 5.008/5.033/5.041 us**, still slower than one head per block. Gates total only 0.181 ms/step. Rejected. [All pairs](OPTIMIZATION_CAMPAIGN.md#exact-order-gdn-gate-experiments). |
| One persistent block per GDN value head for normalization and recurrent update | Exact; **62 registers**. The N=3 grid collapses from 3,072 blocks to 96 (32 on 72 SMs at N=1). Three pairs: N=1 loses **30.6–35.2%** (one state bank) and **21.6–21.7%** (30); N=3 loses **1.20–1.66%** with one bank, gains **2.01–2.35%** rotating 30 (cache-dependent). Rejected. [All pairs](OPTIMIZATION_CAMPAIGN.md#block-persistent-gdn-fragment). |
| Query/key head RMSNorm in one disjoint grid | Exact; isolated N=3 fragment **72.9–73.8%** faster. Three GPU 1 model pairs: 2K favors it by **0.09/0.28/0.14%**, but 32K changes sign (**166.7/166.2/166.6 → 166.5/166.6/166.2 tok/s**, −0.12/+0.24/−0.24%), inside the 0.30% baseline spread. Reverted; no prefill claim. [All pairs](OPTIMIZATION_CAMPAIGN.md#head-normalization-full-model-pairs). |
| One head per block for small target-model F32 GDN gates | 96 one-warp blocks instead of 24 four-warp blocks at N=3; the isolated sign depends on weight reuse. Three GPU 1 model pairs at 2K: N=3 **216.8/216.1/215.7 → 216.6/215.8/215.5 tok/s** (−0.09/−0.14/−0.09%); N=1 gains 0.18–0.26%, below 0.4–0.5% drift. Reverted. [All model pairs](OPTIMIZATION_CAMPAIGN.md#gate-grid-full-model-pairs). |
| Relying on implicit FMA contraction after moving prefill softmax state into registers | Passed all ten attention differentials, then failed the 19-token forward golden at **rank 4** (separation **0.153701**, top-logit error **0.088937**). NVRTC moved a normalizer addition across MMA control flow, splitting an FMA; explicit `__fmaf_rn` restores bit identity. Preserve the compiled arithmetic; isolated tolerance gates cannot replace the model golden. |
| Alternating shared K/V buffers in prefill attention | Removes one barrier per 8-key tile; shared memory 13,952 → 22,272 B; all gates passed. Three GPU 1 N=3 pairs: 2K **−0.13 / +0.23 / −0.14%**, 8K **+0.04 / +0.02 / +0.05%**, inside 8K's 9.80–23.47 tok/s within-process SD. Fewer barriers bought no full-prefill throughput. Reverted; above 8K not measured. |
| Applying two token groups to every Rust tiled RoPE grid | Six alternating GPU 1 pairs: splitting alternate tokens over idle rotary threads gains **51.2–51.6%** at 512 tokens × 2 heads but loses **5.0–5.2%** at 512 × 16, duplicating double-precision frequency work. Use two groups only at most 72 blocks (72 SMs); keep 16-token frequency reuse above that. |
| Keeping the literal production tiled RoPE port's unused rotary threads | Six alternating GPU 1 pairs, 512-token chunk, 2 key heads: NVRTC **19.437–19.511 us**, Rust **20.400–20.426 us** (**4.5–4.7% lower throughput**). 64 blocks on 72 SMs, and half the rotary threads exit. Using that half is a separately gated layout change, not a benefit of translation. |
| A parallel second shuffle reduction in Rust RMSNorm | Faster than NVRTC at narrow rows (fused 96 × 128 gained **4.8–11.9%**), but it adds the warp partials in a different order from `block_reduce_sum`, and the fused Gated DeltaNet kernels are compared to these norms with no tolerance. With it active five tests failed by one ulp: the normalized-gate consumer, the chunked-prefill decay check, both `gdn_tail_differential` quantization comparisons and wide repacked verify/rollback. Replaced by a port that reduces in the original's order. A faster reduction has to change every kernel that shares the order at once. |
| Transcribing the convolution's register staging array and per-tap index into Rust | Bit-identical, but six alternating GPU 0 pairs on a 2,048-token chunk: **282.69 us NVRTC vs 407.78 us Rust (28.1–30.7% lower throughput)**, and the three-sequence step lost **13.7–14.7%**. cuda-oxide keeps the `[f32; 8]` array in local memory and emits a 64-bit multiply per tap where NVRTC does neither. Walking pointers and shifting the cache oldest slot first, with no staging, reads the same values: **296.9–304.8 vs 294.9–302.4 us**. `ld.global.nc` loads through inline PTX were tried first and moved it by about two points. |
| Letting cuda-oxide fuse multiply-adds in the Rust kernels | Its default passes `-fp-contract=fast` to llc, which turned the convolution's `acc + x * w` into `fma.rn.f32`; the CUDA C++ kernel denies that with `__fadd_rn(acc, __fmul_rn(...))` to stay bit-identical to the scalar reference. Built with `CUDA_OXIDE_NO_FMA=1`; a port writes `mul_add` where NVRTC fuses the original. |
| Transcribing a strided contraction or a long strided scan into Rust as the plain loop | cuda-oxide issues a load where the source reads it, and a GPU thread executes in order, so a load interleaved with a dependent fused chain waits on it. `gdn_proj_f32` at one token, six alternating pairs of 100 launches: **5.9 us as the plain loop vs 4.3 us NVRTC**; unrolling by four, non-coherent loads (`ld.global.nc`) and NVRTC's exact interleaved pattern as inline PTX each stayed at 5.9; reading eight elements into locals before the chain gave 4.8 and sixteen **4.4**. Same order of fused additions, so still bit-identical. The same change took `dec_final_scores` from 5.6–6.2 to 3.6–4.1 us (NVRTC 3.5–3.9), `argmax_prob` over 248,320 entries from 114–132 to **88 us (NVRTC 100)**, and the gate prelude from 8.8 to 6.4 us (NVRTC 6.6). Write the grouped form. |
| Moving `k2_dispatch` to Rust | Bit-identical. At one token and 128 experts **11.4 us Rust vs 5.4 us NVRTC**, with or without grouped scans; at 256 tokens the grouped form is faster (76 vs 98 us). The decode size is the one that matters, so it stays CUDA C++. |
| Moving `q4_block_mask` (the masked read's per-row bitmap) to Rust | Bit-identical on six shapes. Alternating GPU 0 runs of 500 launches, host clock around a synchronize, with `q4_block_union` held in CUDA C++: **10.46–10.47 us Rust vs 9.91–9.92 us NVRTC** at 2,048 rows × 64 blocks (5.5% slower, four pairs), level at 4,096 × 256. Its bits go in through `atom.relaxed.gpu.global.or`; the cause was not isolated. `q4_block_union` did move: 9.88 us against 9.91. |
| Scalar loads for the Gated DeltaNet state in the Rust recurrent step | Bit-identical, **14.5 us vs 6.8 us NVRTC** at one sequence and 36.3 vs 19.6 at three: the kernel is bandwidth-bound and NVRTC reads each lane's four columns as one 16-byte vector. With `ld.global.v4.f32` and `st.global.v4.f32` through `ptx_asm!` it is 6.86 vs 6.79 us, and 62.7 vs 64.1 at eight sequences. |
| Updating cuda-oxide (0.2.1 `26754ae5` → 0.4.0 `f35d6ccc`) to speed up the Rust ports | Same source, both artifacts built with `rust-kernels`, three rotated rounds on GPU 0: N=3 decode **219.9 / 219.6 / 219.7 old vs 219.1 / 219.7 / 219.8 new** at 2K and **166.3 / 166.4 / 166.5 vs 166.2 / 160.8 (one stalled step) / 166.9** at 32K; 2,048-token prefill **3664.95 / 3653.32 / 3671.36 vs 3664.85 / 3673.64 / 3670.55**. The PTX differs by three instructions and four registers in total: the new unroller does not touch grid-stride loops. The update is kept for the supported toolchain (stable Rust 1.99.1, the `NVIDIA/cuda-rust` home), not for speed. `cutile-rs` in the same repository still excludes sm_75 and was not run. |
| Promoting the optimized eight-port Rust bundle to the default backend | Three alternating Qwen3.6 GPU 1 N=3/2K pairs: **−0.05% to +0.05% decode**, **−0.35% to +0.09% prefill**, despite narrow wins for the fused GDN norm and key RoPE. Query RoPE and generic fused hidden-width normalization still lose narrow gates. `rust-kernels` stays opt-in. |
| Removing a Rust RMSNorm barrier by repeating the serial warp-partial sum in every warp | Six alternating GPU 1 pairs vs NVRTC: hidden-width RMSNorm loses **11.4–12.7%** at 3 × 2,048 and **9.7–11.2%** at 1,536 × 2,048. Up to 32 repeated dependent additions per warp cost more than the barrier. The barrier stays, with thread 0 adding the warp totals as `block_reduce_sum` does. |
| Literal `usize` column loops and a rolled warp sum in the Rust normalization port | Six alternating GPU 1 pairs: 24,576 × 256 **100.606–102.575 us NVRTC** vs **104.244–105.007 us Rust** (2.3–3.5% lower throughput); 49,152 × 128 **100.073–100.855** vs **101.102–101.683 us** (0.8–1.1%). Causes: 64-bit column counters where NVRTC uses 32-bit, and an un-unrolled warp-partial loop. Keep 32-bit counters; lower register counts did not predict throughput. |
| Promoting the literal five-kernel Rust bundle to the default backend | Three alternating Qwen3.6 GPU 1 N=3/2K pairs lose **0.05–0.28% decode** and **0.05–0.38% prefill**; fused width-128 decode normalization loses **3.8–4.4%** kernel throughput. Matching arithmetic and geometry does not make a migration compiler-neutral. The bundle stays behind the disabled-by-default `rust-kernels` switch. |
| The plain grid-stride loop for the Rust activation ports | Six alternating pairs at 8,388,608 elements: SwiGLU **182.2 us NVRTC vs 186.6 us Rust** (2.4% lower throughput); per-row sigmoid at width 2,048 **133.1 vs 142.4 us** (6.5%). SwiGLU reading four elements ahead of the exponentials is 184.2 (1.2%) and faster than NVRTC up to a million elements (4.98 vs 5.82 us at 262,145); groups of eight were worse (34 vs 25 us at a million). The sigmoid's loss was two 64-bit divides per element: carrying the row and column along the walk gives **130.3 vs 132.8 us**. Both launch from Rust in that form. |
| `k2_route` in Rust | Bit-identical, slower in three forms, six alternating pairs at 256 experts top-8: bounds-checked shared arrays **7.6 us vs 5.6 us NVRTC**; raw shared pointers 6.5; each thread's four selection scores in registers with only the winner in shared memory 6.6–6.9. About 0.1 us per selection round that none of load grouping, register state or dropping the bounds checks touched; the remaining difference is two barriers and a five-step shuffle a round, the same on both sides, so the mechanism is not identified. Stays CUDA C++. |
| A Rust kernel that calls `erff` (`dec_splitk_reduce`'s GELU, and with it the decision GEMM epilogue) | Not bit-identical, and not fixable in the port: the libdevice the Rust toolchain links (CUDA 13) has a different `erff` from NVRTC 12.8's, which this engine compiles with — the small-argument threshold is `0x3F807B28` against `0x3F8060FE` and the polynomial differs. `exp`, `ln`, `tanh`, `sin`, `cos` and `pow` agree between the two and their ports are exact. Stays CUDA C++ until both compile against one libdevice. |
| Four-float Rust residual loads/stores with the existing launch grid | Bit-exact. Six GPU 1 pairs vs scalar Rust: 16,384 elements scalar **1.577–1.640 us**, vector **1.798–1.835 us** (8.9–13.9% lower throughput); 8,388,608 elements **180.408–180.593** vs **179.876–180.062 us** (0.20–0.35% higher). The unchanged grid leaves three quarters of its blocks empty at 16K. Rejected. |
| GDN split projection at row tiles 1 and 2 (`uint4` form, N=3) | 78.4 and 46.4 us per qkv/gate call vs RT=4's 33.9. RT=1 has the most warps and in-flight bytes and is worst: memory-level parallelism does not bind; instruction count per byte does, and it falls with RT. |
| The output projection at row tile 2 (2,048 rows, 512 warps at RT = 4 — under half a wave) | Bit-identical; **flat at N=1** (23.0 us), **+25% at N=3** (28.2 → 35.2 us). The grid was 0.44 waves deep, yet doubling warps bought nothing: at three tokens the cost is activation instructions per weight byte, which halving RT doubles. Wave fill does not bind a decode-width GEMV here. |
| The next layer's RMSNorm in the MoE combine kernel's tail (fixed-order last-block reduction, the mixer skips its norm launch; 41 launches a step) | Three pairs, middle reversed, **flat to −0.6%**: N=1 116.3 → 115.8, 115.2 → 114.7, 115.2 → 115.3; N=3 218.4 → 217.5, 218.0 → 216.7, 217.8 → 217.1. Within 2 ulps. Each of eight blocks per row gains a block reduce, fence and atomic, plus a serialized last-block pass, cancelling the ~2.8 us floor removed. Removing norm launches needs the consumer to normalize on the fly. |
| GDN split projection, char4 partition + row tile + prefetch | 40.0/36.7 us vs the shipped `uint4` form's 33.9/29.3, despite coalesced activation loads and ~2.7x fewer L1 wavefronts per byte on paper. The wavefront model predicted the wrong winner. |
| `q8_0` KV cache (llama.cpp side) | −2.5% at depth 0, **−15.5%** at 32K, **−35.8%** at 128K. Turing's in-kernel dequant costs more than the halved traffic saves; the KV path already ran at ~80% of peak. Keep `-ctk f16 -ctv f16`. |
| Requantize experts Q6_K → Q8_0 | 4–8% for **+30% VRAM**. The dequantization format is not what limits that kernel. |
| Marlin-style register prefetch on the MoE MMA kernels | 20% slower at 512 tokens. A register pipeline competes with the deliberate register-for-occupancy trade in `__launch_bounds__`, so ptxas spills instead of exceeding the occupancy target. |
| Widening the prefill softmax-rescale tile (`MMA_KEY_TRIPS` 2/4) | A wash, then **1.96× slower**. The kernel sits at 252 of 255 registers with zero spill; the wider prefetch arrays spill immediately. |
| `MMA_KOCT=4` (32-key prefill staging tile) | **−30%**. The cross-tile prefetch arrays grow with the tile and spill; one octet is the largest tile whose prefetch fits beside `o` and `qa` at head_dim 256. |
| Staging `Q` to shared in the decode MMA kernel | 73 registers freed, zero spill, **37–40% slower** at every depth. Shared grew past the 3-blocks/SM line, and 64 shared loads per warp per trip replaced free registers. llama.cpp's Turing config also keeps `Q` in registers. |
| Per-warp online softmax in decode without the cross-warp round trip | 255 registers and 104–120 B of spill at both occupancy widths; the shared-memory mitigation collapses to 1 block/SM by arithmetic. Not built past `ptxas`. |
| fp16 `P V` accumulation | 54 registers freed, but **209× over `MMA_GATE`** on the constant-`V` test, growing with depth: with coherent `V` the accumulator grows additively until increments round away (an IID-random-`V` simulation tested the wrong regime). fp16- and fp32-accumulate `m16n8k8` measured within 0.4%, so it buys nothing. |
| `__expf` in the prefill softmax | 1.075× on attention, and a **real rank-4 ranking error** against llama.cpp's separation. Greedy decoding would not notice; sampling would. |
| `half2` on the decode `P V` accumulator | Fewer registers and instructions, **11.3% slower**: `pack_h2`'s broadcast of the scalar softmax weight added 40 `PRMT` and 16 `F2F`. Instruction counting is retired as a predictor for this kernel. |
| `dp4a` / Q8_1 activation quantization (llama.cpp's `mmvq`) | Passed every isolated per-kernel gate, then failed `batch_decode` at **5.1e-1** (asymmetric) and **7.1e-1** (symmetric) against a 5e-3 bound: round-to-nearest amplifies upstream residuals into expert-selection flips. Re-attempted with bit-identical paths, it still failed the exact cross-width gate at `4.4e-5`. |
| `ldmatrix.sync.aligned.m8n8.x4` | Both fragment layouts verified on hardware, **0.8% slower**. The kernel is not bound by shared-load instruction count. |
| `mma.m8n8k4` (Turing's "native" shape) | **49.1 TFLOP/s** against `m16n8k8`'s 97.6: half the throughput. Ruled out without writing the kernel. |
| Swapping the flash grid's axes for L2 reuse | **−1.7%**. Sibling blocks drift apart faster than 6 MB of L2 spans; only a staging barrier inside one block makes them share. |
| `ATTN_QT` 16, `GQA_KT` 16, `__maxnreg__(84)` | −10%, −14%, −6%. Each trades the second resident block per SM for something worth less. |
| Copying llama.cpp's 4-query/64-key outer prefill tile | **~8× slower**, `ptxas` clean at 255 registers, zero spill. Four queries launch four times the blocks and the 64-key softmax serialized through four lanes; the tile dimensions are not competitive without llama.cpp's fragment-resident softmax and combine. |
| Prefetching the GDN alpha/beta gate contraction | 21.2 us a call became 28.5 (four blocks staged), 30.8 (two), or 46.3 (one block ahead, the `gdn_proj_split_rows` double-buffer idiom). ptxas already scheduled the tight loop better than the source could. The gates stay as written, and their 1.0 ms stays on the table. |
| Staging the weights instead of the activations at every GEMV width | 0.549 -> 0.585 ms a layer at three tokens and 0.570 -> 0.695 at four. Weight staging is what lets `TT` pass four, but at `TT <= 4` the row tile is 8 and sixty-four live weights cost more than the `TT * 8` activations they replace. Both stagings ship, chosen by `TT`. |
| Hoisting the GDN Gram kernel out of the chunk loop | Bit-identical, 240 launches → 30, and **0.5% slower**, losing every interleaved pair. In the loop the Gram output hits L2 immediately; hoisted, all eight chunks' squares must coexist in a 6 MiB L2. |
| `shared_expert_mma` on the dense FFN at decode width (Qwen3.8-27B) | 109.0 ms per step against the fp32 path's 63.5 (9.17 against 15.74 tok/s). At one token a GEMM discards 63/64 of its 64-token tile; same weight bytes, wrong shape. Replaced by a copy of `GdnBlock`'s split-layout GEMV: 17.26 tok/s, and more accurate (fp32 multiply, no activation quantization). |
| Tiling `gdn_chunk_gram` over target tokens | Nothing. Its keys are 32 KiB per head and sit in L2; arithmetic that says a kernel re-reads its input does not say the re-read costs anything. |
| Shared-memory staging on the GDN decode GEMV and the routed-expert GEMV | −3.6% and −0.8%. The removed re-reads were L1 hits; staging replaced a hit with a copy and a barrier, and cost a resident block. |
| Shared-staged flat decode GEMVs (`int4` staging, as the LM head uses) | Bit-identical, **1.3–2.4% slower**. These kernels are bound by the **integer pipe**, not load issue: Q6_K unpack costs ~9 integer ops per element against a ~10-op budget at the streaming roofline. |
| Shared-memory activation staging in the dense split GEMV | 0.528 ms against 0.512 at one token and 0.862 against 0.684 at four, losing every pair. It halved sector requests as predicted, but the two barriers a 512-element step needs cost more than the sectors save. Third shared-staging loss to registers on a decode-width GEMV. |
| `ld.global.cs` (evict-first) on the dense split GEMV's weight loads | Won every isolated-bench cell (0.508 against 0.512 at one token, 0.601 against 0.690 at four, three interleaved pairs) and **lost in the model**: `dense_proj_split_t1_r4` 166.6 -> 167.6 us, GDN out projection 67.8 -> 71.9, step 52.28 -> 52.65 ms. A narrow bench that wins is a candidate, not a result. |
| `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 0` on the dense split GEMV | Nothing, at any width. The kernel already requests zero shared memory, so the driver already gave it the large-L1 split. |
| Splitting the GDN gate contraction across eight warps | 20.9 -> 5.4 us on the kernel, 52.28 -> 51.57 ms on the step (**+1.3%**), but `1 - cosine` against llama.cpp's logits grew 2.64e-4 -> 2.94e-4 and `forward_pass` failed. The kernel is a real 1.9% of the decode step; a replacement must be bit-identical to collect it. |
| Unrolling the GDN gate loop for memory-level parallelism | Nothing: 20.9 us before and after. `ptxas` already issued the loads ahead; the kernel is short of *warps*, not of in-flight loads per warp. |
| I2F-free unpack (exact-mantissa trick) | Bit-exact, every gate green, **flat**. With the load-issue and XU-pipe hypotheses dead, the flat decode GEMVs at 473–519 GB/s read as at their practical equilibrium for this quantization on this card. |
| Even/odd MMA accumulator chains | −2% prefill, noise at decode. The schedule was not accumulator-stalled, and eight more registers on kernels at ~230 cost more than the chain relief. |
| Skipping the online-softmax rescale when the running max did not move | Bit-identical, **2.8% slower** at 128K prefill. The skipped multiplies hid under staged-load latency anyway; the vote-and-branch costs more than the work it skips. |
| Speculation during sustained shallow N=3 generation | 256-token prompts, 512 fixed steps, three interleaved reversed pairs: simple at cap 48 lost **32.06–32.27%**, map-k4v at cap 8 **53.80–53.92%**, MTP at cap 3 **23.13–23.25%**. At 32K, map and MTP still lost **28.91–29.07%** and **22.93–23.25%**. Higher emission cannot repay verification. |
| MTP at the N=3 deep-context target, cap 3 | At 122,880 tokens/sequence, **89.3 / 89.3 / 89.4 tok/s** against plain **100.5 / 100.6 / 100.7** (**−11.14–11.23%**, three reversed pairs) despite full acceptance. The ~134 ms draft/verify step cannot repay four times the output of a 30 ms plain step. Map-k4v at cap 8 won **1.29–1.49%** in the same measurement. |
| Widening the trained drafters to the trained maximum (`--spec-draft-n-max 15`) | Lost **55.4%** (MTP) and **65.8%** (DFlash) at N=1, **67.3%** / **54.8%** at N=3. MTP acceptance rose 2.86 → 3.90 tokens/step, but a 3 → 15 block added **57.2 ms/step** (MTP) and **52.6 ms** (DFlash): a trained draft pass scales with the block. Rates are from that configuration, not the current policy table. |
| `ngram-mod` at llama.cpp's default `n_max` 64, N=3 | `CUDA_ERROR_OUT_OF_MEMORY` before the first step. Verify holds one GDN snapshot ring set per decode slot, scaling with `(drafts + 2)`: 4.05 GiB per slot at 64 drafts, 12.15 GiB for three, beside a 29.6 GiB model on 48 GiB. 48 drafts (9.2 GiB) fit shallow and still lost. The draft cap is a VRAM knob. |
| Tensor cores for routed MoE at N=3 (`MMA_MIN_TOKENS` 8 → 3) | 135.2 vs 147.7 tok/s. Padding a three-row dispatch into MMA fragments and quantizing its activations costs more than the arithmetic recovers. |
| The general fp32 expert tiles at N=3 (`MOE_NARROW_DECODE_MAX` 4 → 2) | 129.6 vs 147.7 tok/s. With the row above, both kernel paths neighbouring the current N=3 choice are slower. |
| The scalar warp decode kernel at depth | 133.0 vs 148–151 tok/s at 32K N=3. The depth-aware dispatch onto the tensor-core kernel stands. |
| `WPO=4` decode occupancy width | ~4.5% slower than `WPO=2` at 32K N=3, before and after the register-spill fix; never won at any depth measured. |
| Decode blocks 48 or 60 at 72 logical splits | 150.5 and 139.5 against 36 blocks' 152–153. 48 divides 72 unevenly and the long blocks set the makespan; 60 spills into a second wave. |
| Three independent N=1 decode graphs on one card | 129.9 vs 147.7 tok/s at 2K. Separate streams repeat weight traffic and contend more than their overlap recovers. |
| Shared-expert side-stream overlap | Flat at N=3 (no SM or DRAM slack), **−2.5–3%** at N=1 (launch-latency-bound; two events per MoE layer is pure overhead). The shared expert's blocks now ride the routed expert's grid instead; see WHY, "The same seam carries a whole small kernel". |
| Independent GDN streams at prefill | Within thermal drift, reversing across warmed pairs. Removed rather than kept on a cold-card gain. |
| Cross-sequence prefill flattening at *equal* total ubatch | 0.99×. At fixed physical width, batching does not reduce full-model passes; it wins only when the pass gets wider (see WHY). |
| The two-kernel `bm == 1` split, first attempt | −5.2% before `bucket_live` existed: both kernels walked `sorted_token_ids` and crossed two barriers per bucket to compute `bm`. It landed as a win once `bm` became a table read. |
| GEMV unroll pragmas on the direct-1 helpers | 20% slower on ffn. A register cliff: the unroll depth was tuned for the standalone GEMV's register budget, which the narrow kernel (carrying the tiled fallback in the same function) does not have. |
| A `KU` unroll hint on the GDN tiled projection | Byte-identical SASS at the width N=3 uses; −9% at N=2. `ptxas` already reached that schedule; closing the kernel's 28%-of-roofline ceiling must change what ptxas schedules, not hint at it. |
| Selecting prefill arithmetic for wide speculative verification | Three 49-row windows crossed the GDN projection threshold at 64 total rows and requested a Q8_0 representation production no longer keeps; with residency fixed it accepted **10** tokens where a regression required **24**. Verification now keeps exact split projections and per-query decode attention at any width. |
| Removing the routed-partial clear | Below run-to-run spread, and reversing. Not worth deleting a defensive correctness aid for. |
| Grant alignment as a prefill lever (`ADMISSION_RESERVE_FRACTION` 4 → 2) | Predicted **+27%**, measured **+1.5%**. The width curve is real (2,048-wide passes 2,760 tok/s against 256-wide 1,510; 1,896 vs 1,050 at 64K) and the grant decomposition was verified, but the penalty does not appear end to end. Kept at 2 (never worse); **do not rank work by that width arithmetic**. |
| Snapshot retention as the cause of the concurrent-session penalty | Nothing. At 64K × 3 sessions, `--cache-ram 0` (no snapshots) and `16GiB` (159 per worker) both landed within noise of the 2.41 GiB default's 24. An earlier test at 16K, where the arena cannot bind, proved nothing. Test a capacity hypothesis where capacity is actually exceeded. |
| Community-quant formats in the runtime `dequant_tile` ladder, and `__noinline__` to contain them | The `__forceinline__` runtime-`quant` ladder emits every arm at every call site, so every format pays for each added arm: three formats cost `moe_shared_ffn_gemv` 42 → 62 registers and **−5.05%** on Ornith N=3 2K (195.5 against 205.9). **`__noinline__` is worse** (`moe_expert_ffn` 80 → 124, spilling across the ABI). Reverted; `dequant_tile_ct<Q>` has since landed (see WHY, "Compile-time formats free registers that ptxas then spends"). |
| Forking the Gated DeltaNet input projections onto a side stream | **−1.2%** at N=1 2K, losing both interleaved pairs: the step is launch-latency-bound, and two events per layer is sixty graph nodes with no wave to fill. **Reverted.** The +0.79% at N=3 is not a current claim: it was measured against a stale pinned binary, with the fork leaked into `run_batch_prefill` too. |
| Narrowing the router's expert tile at decode width (`ET` 8 → 4) | **Nothing.** Three interleaved reversed pairs at 2K against a baseline built from the pinned commit read +0.24 / −0.19 / −0.05% at N=3; the sign flipped inside every set at N=3, N=2 and N=1. The earlier +1.31% came from a stale pinned binary; the motivating sequential sweep crossed host drift (**−0.8% at N=3 over ten minutes**) larger than any effect it reported. |
| Reading the Ornith fork's 32K result at all | Three interleaved pairs gave −0.31%, +2.62% and +1.39% while the baseline arm ranged 1.85% across its own runs, so the predicted +0.55–0.6% can be neither confirmed nor refuted. No 32K figure is quoted; the +1.2% mean is not one. |
| Inferring scheduler behaviour from client-side timings | Wrong three times: lock starvation read as a scheduler refusing to share, an admission-pacing artefact as a race, and a 2x throughput collapse as a kernel concurrency limit (the kernel charges 5%, not 50%). Each resolved once a step logged its own grants. Instrument the component first. |
| Single-buffered fp16 weight-only GEMM for dense projections | **0.46–1.07×** the int8 split path on 27B and Clef shapes (27B FFN gate/up at 2,048 tokens **22.6 TFLOP/s** against int8 **43.4 TOP/s**). One Q8_0 tile per k-step behind two barriers, no register stage: every global load stalls its MMAs. The double-buffered rewrite (**1.02–1.33×**, same hour) became `hgemm`. |
| Explicit `prefetch.global.L2` ahead of the `hgemm` stage | Prefetching 128/256/512 bytes ahead was slower than the `L2::128B` control on **6/7, 7/7 and 7/7** 27B/Clef shapes (GDN qkv 10,240×5,120: **52.9 → 50.0 / 48.6 / 45.9 TFLOP/s**); prefetches compete for the issue slots of the loads they hide. Control was the preceding sweep, not interleaved pairs; rejected on the sign's consistency. |
| A second register stage in `hgemm` | **255 registers, 24 bytes of spill stores**, and 50.7 → 50.2 / 41.7 → 40.0 TFLOP/s on the FFN gate and down shapes at 512 tokens. The kernel cannot keep the extra stage resident. |
| Tile-contiguous activation layout for `hgemm` | `[M/128][K/32][128][32]` fp16 was equal or slower on **13 of 14** shape/tile cells against the preceding control. Activations are 1/2 to 1/8 of a stage's bytes and L2-resident; loads wait on the weight stream. Rejected for no gain, not a measured loss. |
| Split-K wherever wave arithmetic said it pays | Splitting any ragged-last-wave grid lost in the harness: 10,240×5,120 split 2/3/4 **1.02 / 1.11 / 1.15 ms** against **0.98** unsplit; 12,288×5,120 split 3 **1.26** against **1.11**. Splitting only under 1.25 waves at an 8% price won all six interleaved pairs on GPU 1: 512 tokens **834.0 → 845.0 tok/s**, 1,536 tokens **774.3 → 821.8**. |
| TensorRT 11.4 as the prefill trunk on sm_75 | Probed with `trt_probe` on GPU 0. `IAttention` refuses to build below compute capability 8.0, decomposable or not, so TensorRT has no attention to offer these cards. Blockwise INT4 dequantize is rejected ("requires int8 or fp8e4m3 or fp4e2m1"). INT8 block-32 and INT4 per-channel dequantize build and are correct, but each runs as its own kernel ahead of an fp16 GEMM, so the fp16 weight is rebuilt every pass. That leaves TensorRT GEMMs between plugins over the engine's own kernels; the next row measures them. |
| TensorRT-native fp16 projections (`bench_trt_gemm`) | Fast, but outside the fp16 GEMM contract. Summed over the 130 Q8_0 mixer projections of a pass (GPU 0, five rotated rounds, medians): **84.5 / 233.2 ms** at 2,048 / 6,144 tokens with exact-shape profiles and **79.3 / 234.2** with one dynamic profile, against the int8 split path's **143.0 / 414.2** and `hgemm`'s **107.8 / 297.3**. A strongly typed MatMul writes fp16, so `attn_k`/`attn_v` miss the contract on every TensorRT arm (**3.09e-2** against **2.52e-2**), and with fp16 weights so do `attn_gate` (**4.64e-2** against **2.54e-2**) and `attn_qkv` (**2.81e-2** exact, **6.61e-2** dynamic, against **2.52e-2**). Which fp16-weight arms miss moved between two runs of the bench, since the builder picks its tactics by timing; `attn_k`/`attn_v` missed in both. Exact profiles also change a row's result with batch width on all four shapes. Dequantized weights are slower than fp16 ones (INT8 block **88.1**, INT4 per-channel **89.0 ms** at 2,048), and INT4 costs cosine **0.9975**. The projections are **26%** of kernel time in an N=3 2K pass and **20%** across a 32K prefill, so even the fastest arm could have returned only about 12% of a 2K pass and 10% at 32K. The engine's own `hgemm` already returns 3.6–5.5% end to end, with no second runtime (WHY, "on dense projections, fp16 tensor cores beat integer ones"). |
| `muse-glimmer` decode GEMV with `k` split across a block's warps (two or four warps sharing a group of output rows, their sums added in warp order); the split must be a function of the matrix, not of the width, for a row's bits to stay the same in any batch | nsys, a layer, four warps: at one row the down projection **141 → 130 us** but the qkvg projection 60 → 62; at three rows every narrow shape slower — down **169 → 188**, qkvg **77 → 93**. Whole steps at 16 positions: 28.8 against 29.1–29.3 ms at one row, **38.6 against 35.7–36.6** at three; two warps, no gain at one row and slower at three. Three rows are bound by instructions and L1, not by memory parallelism. The one-row gain is had by staging the activations instead (WHY). |
| `muse-glimmer` decode GEMV with its activations staged in shared memory (WHY) at two and three rows | nsys, a layer: at two rows the down projection **144.7 → 180.7 us**, gate and up 268 → 295; at three, down 169.0 → 186.5, gate and up 310 → 345, the head 1,476 → 1,650 — every shape slower. Past one row the kernel is bound by its instructions; a barrier a trip leaves a block's warps nothing to hide each other's latency with. The same bits either way, so the form is chosen by width. |
| `muse-glimmer` decode GEMV tiles other than four output rows a warp at one row and eight past it | nsys, a layer, one row (gate and up / down / qkvg / head): **one** 480 / 248 / 108 / 2,410 us, **two** 294 / 155 / 69 / 1,463, **four** 261 / 142 / 60 / 1,283, **eight** 285 / 157 / 64 / 1,368; three rows: **two** 741 / 385 / 169 / 3,715, **four** 442 / 231 / 105 / 2,195, **eight** 311 / 170 / 77 / 1,482. At four to eight rows, a verify pass's (`bench_muse_mma`, CUDA events, gate and up / down / QKV and gate / head): **four** a warp 635 / 250 / 150 / 2,863 us at four rows against eight's 476 / 237 / 115 / 2,124, and 1,030 / 509 / 283 / 5,195 at eight against 790 / 411 / 219 / 4,030; **sixteen** 483 / 240 / 128 / 2,335 at four and 3,256 / 1,740 / 791 / 16,893 at eight. A tile changes no row's bits, so each width takes its best. |
| `muse-glimmer` norms writing the decode GEMV's planes themselves, as SwiGLU and the attention combine do (WHY) | nsys, one row: `muse_post` **11.6 us** with the planes against 6.2 without — at one row it is one block, and the quantization `muse_quant22` spreads over the card is then one SM's. Three interleaved rounds: **30.54–30.56 ms** a step with every producer fused against 30.33–30.38 with none, and 30.14–30.16 with only the many-block producers. |
| `muse-glimmer` decode attention with shorter or longer splits than 64 keys | nsys, a layer at 2,048 positions, one sequence: before the merge (WHY), splits of 16 keys **30.4 us** and of 32 **18.7** against 17.9 at 64 (at three sequences 86.7 and 50.0 against 37.8); after it, 128 keys **17.2** and 256 **23.8** against 13.7. A split's fixed cost dominates one way and a split's length the other. |
| `muse-glimmer` prefill pieces under 512 rows through the library (WHY) | `bench_muse_gemm`, a layer's four projections, binary16 conversion counted: **6.02 ms against 4.67** through `hgemm` at 256 rows (gate and up 3.39 against 2.38, down 1.62 against 1.27), 8.73 against 9.15 at 512. The conversion is a fixed 2.5 ms a layer, the matrices' bytes at 490 GB/s, which a narrow piece's contraction does not pay back. |
| `muse-glimmer` DFlash2's narrow products on the fp16 GEMM | nsys over a drafted request at two drafts: a verify pass's five taps and an injection's keys and values (three rows) through `hgemm`, the Q4_K matrix converted to binary16 every call, **144 us a call, 2.16 ms of a 43.3 ms window**; on `MuseKernels::mma` over the same rows, 0.06 ms of fp16 GEMM left (prefill pieces) and 0.6 ms more of the tensor-core product. The conversion is the matrix's bytes at full width, which three rows do not pay back. |
| `muse-glimmer` DFlash2 candidates by `df2_top_k`, one block a row | nsys: **883 us a call**, a block of two or three rows on as many SMs walking 202,048 logits; `MuseKernels::top_k`'s parts of 2,048 over (parts, rows) and a merge, 26 + 18 us, the same candidates in the same order (`muse_kernels_differential`). |
| `muse-glimmer` DFlash2 at more than two drafts a step, or ended early by the selector's confidence (`--spec-draft-p-min`) | `spec_decode.py`, single runs, speedup over one plain run on code / arithmetic / summary / list / prose: **two drafts 1.52–1.56 / 1.64–1.69 / 1.81–1.87 / 1.61–1.66 / 1.30–1.34** (three runs, summed 7.88–8.12); three 1.46 / 1.60 / 1.71 / 1.42 / 1.16 (7.35); two at p-min 0.5 1.58 / 1.65 / 1.80 / 1.61 / 1.27 (7.91); three at 0.7 1.58 / 1.64 / 1.72 / 1.54 / 1.24 (7.72); seven at 0.9 1.39 / 1.59 / 1.69 / 1.42 / 1.01 (7.10). Seven ungated, on a build whose drafter still ran its narrow products on the fp16 GEMM: 0.94 / 1.16 / 1.46 / 0.95 / 0.70, against two's 1.47 / 1.60 / 1.76 / 1.57 / 1.26 on that build. A verify pass's fourth row costs 0.55 of a one-row step's products and the fifth to eighth 1.55 more (WHY); a draft past the second is kept too seldom to pay for its row. The gate won code by 0.02 over two drafts' best run, inside two's own spread, and lost or tied elsewhere: nothing to turn on by default. |
| `muse-glimmer` DFlash2 with each drafted sequence verifying alone, in turn, three at once | `spec_decode.py --parallel 3`, three alternating rounds, five groups: **53.5–54.0 tok/s** aggregate against plain decoding's 81.4–81.5, **0.61–0.71** by group; one sequence's rates unchanged. Each sequence's window is a three-row GEMV pass, about what the plain step of all three costs (1.20 of one row's products), for about 2.3 tokens: three windows in turn are three such passes for seven tokens, where the plain step is one for three. Replaced by drafting only while one sequence decodes (WHY): 0.96–0.99. |
| `muse-glimmer` batched DFlash2 at four drafts a sequence at N=3 (`--spec-draft-n-max 6`, which three sequences' even share of sixteen rows caps at four) | Same session, three alternating rounds: **97.6–98.2 tok/s** aggregate against three drafts' **104.8–105.6**, every group slower (84.2–116.8 against 93.1–121.9); one sequence at six drafts 1.24–2.29× plain against three's 1.46–2.16, ahead on summary, level on arithmetic, behind on code, list and prose. A fifteen-row pass's products are 74.6 ms against twelve's 63.1 (`bench_muse_mma`, before the wide block); the fourth draft is kept too seldom for that. One round each of fewer: two drafts 78.8–106.3, one 96.8–112.9 (a mean of 103.4 against three's 105.5 in its round, and at one sequence 41.0–49.7 against 51.4–74.9). |
| `muse-glimmer` tensor-core product in blocks of eight warps for o and down (6,656 outputs), and at four rows or fewer | `bench_muse_mma`, one run each form: o and down **1.02–1.05×** four warps' time at nine to twelve rows and 0.96 at sixteen; at one row o **1.13×**, gate and up 1.05×; at four, 0.94–1.06×. Few outputs in big blocks leave the card short of blocks, and a narrow stage costs little. Those keep four warps (WHY). |
| `muse-glimmer` prefill contracting only the keys and values of the last layer in a piece nobody samples from, 512 rows of its fused 8,704 | By its operations some 2.6 ms more of a piece of 2,048 than stopping after the whole projection (WHY, "a piece nobody samples from"), and other bits: the library picks its summation order by shape, and after 4,796 tokens in three pieces **201,726 of 202,048** logits differed. A prompt's bits would depend on which of its pieces is sampled from, which prefix reuse relies on not being so. Not timed. |
| `muse-glimmer` decode GEMV at one row asking for a trip's weights a trip ahead (`nemochonk`'s `npl_one`), the same bits | CUDA events, both forms in one process, IQ4_XS: the products of a step **25.17 → 26.25 ms**, and with eight blocks a processor asked for 24.00 against 23.93 (without the head); o and down 1.15–1.17× the time, qkvg 0.94, gate and up and the head level. Whole steps, 0 of 4 rounds won: 27.54 → **28.50** at 2,048 and 29.19 → 30.22 at 65,536, bounded 27.73 and 29.42. Q4_K: products 26.06 → 27.56, a step of 16 layers 9.72 → 10.24. Q8_0 needs no unpacking and has registers to hold a trip; here they are what puts blocks on a processor, and 6,656 outputs are 416 blocks, which then take a second wave. What qkvg gained was that wave, and is had without the prefetch (WHY, "how many blocks a processor holds"). |
| `muse-glimmer` IQ4_XS GEMV bounded to four blocks a processor at three rows, as at two and four (WHY) | The narrow bench had it win every shape, a step's products **27.52 → 26.73 ms**; in the model it lost, two sessions: three sequences at 2,048 **30.50 → 30.57 ms** (0 of 5 rounds), a verify pass of three rows **30.44 → 30.59** (0 of 5), and won 0.25% at 65,536. The registers are 127 either way: the bound changes how the same operations are scheduled, and what is in the caches decides which order is better. |
| The same bound, of three blocks, on the Q4_K GEMV at four rows | `muse-glimmer` gained 0.6% by it, 16 layers requantized and four sequences: 17.16 → 17.06 ms (5 of 5 rounds). `nemochonk` contracts on the same entry, and each of the eight Q4_K shapes in its IQ3_S file was slower alone, by 1.5% (the head) to 10% (9,216 by 3,072); none won more than 1 of 6 rounds. |
| `muse-glimmer` activations without the scaled sums of their blocks, which IQ4_XS, having no minimum, does not read | The most it could be worth, every sum out of every producer and out of the IQ4_XS products' stages, six rounds: one sequence at 2,048 **27.12 → 27.26 ms** (0 of 6; out of the producers alone 27.12 → 27.15, 0 of 6), three 30.72 → 30.69, a verify pass of three rows 30.46 → 30.42; the tensor-core products of a step 34.39 → 34.20 ms at four rows, and level at twelve. A sum is five exchanges in launches of a few microseconds. The Q4_K head of the same file and the drafter's matrices do read them, so leaving them out would take a flag a producer and a check a product, to guard against sums of the pass before. |
| `muse-glimmer` prefill attention's softmax in the decode attention: no mask where a tile is seen whole, no rescale where no maximum moved, `ex2.approx.ftz` and one `fma` for `exp2f` and the scale | Alone, a full layer at one row: 14.1 us at 2,048 and 487.6 at 262,144 in every form, but for the skipped rescale, **14.6** at 2,048. Whole steps, four rounds: level within 0.1% at 65,536, 262,144 and 524,288 (39.24 ms against 39.24–39.26). At 262,144 the kernel reads its keys and values at 550 GB/s, 91% of what the card streams, so there is nothing for fewer instructions to save; prefill's tiles are on the tensor cores and had them to save (WHY). Of a verify pass's three rows, which share their keys in L2, the exponent and the `fma` are worth 38.05 → 37.98 ms at 262,144, and would change every decoded bit. |

## Rejected on arithmetic, before building

| Idea | Number | Why not |
| --- | --- | --- |
| Widening Qwen3.8-27B's bf16 tensors to fp32 on the host | `output.weight` 2.54 GiB → 5.1 GiB | doubles the head's per-token read; requantizing to Q8_0 changes the model. The LM-head GEMV reads bf16 instead |
| Dense FFN held in both Q8_0 and split int8 | 16.9 GiB twice, beside 11.8 GiB of arena | first attempt hit `CUDA_ERROR_OUT_OF_MEMORY`; see "What the FFN residency is worth" |
| vLLM's Marlin MoE | — | int4/int8 weights only, not Q6_K; port its indexing onto llama.cpp's primitives |
| Overlapping the two halves of a large sum through host memory, one block of it going up while the last comes down | 3.1 → at most **5.3 GB/s** on this box, whose cards share a link that carries 10.6 GB/s each way at once | 1.7× on a path that only cards without peer access take, for a count and a slot more a block; four loads a thread on the way at a time in place of one, worth 8% over NVLink, left it at 3.0–3.1 |
| Shared-memory double-buffering in the MoE MMA kernels | `3 × 21,760 = 65,280` of 65,536 B | any double buffer admits one block per SM, the register prefetch's lost trade 3× worse |
| Split-K in the LM head | 248,320 warps vs 2,304 resident (107×) | adds a launch, a `vocab × K` buffer and a split-dependent sum order for no occupancy gain; a unit test asserts it |
| `hy_v4_flash` unfolded window (WHY) read otherwise: 64 rows a block in place of 128; blocks that stay and walk along the head, asking for the next rows' queries ahead, begun together or staggered | `hy4_band`, 32 heads, 2,048 rows: **947**, **1,040 to 1,051** and 947 us against 943. A block of 64 rows loads 576 keys for them where 128 rows load 640; one that stays saves the first loads and has the barriers of a pipeline instead. |
| `hy_v4_flash` unfold (WHY) with `k_b` and `v_b` decoded once by a launch of their own; with a word pair's two rows side by side in the stage, so that the operand needs no moves; with the next loads written ahead | `hy4_unfold`, 32 heads, 2,048 rows: **735 + 64**, **899** and 728 us against 726 to 735. Decoding is hidden behind the products already. The moves went, 124 of them for 128 products, and the loads collided. |
| `nemochonk` drafts in the one row that three sequences leave free (WHY has two sequences) | Replayed over the traces of four texts at the measured prices, the likeliest of three drafts verified when it is given 0.7, the best of the fixed bounds: **0.950** of the undrafted pass at 2,048 tokens and **0.975** at 600,000 | the fourth row of a pass is its dearest, 4.1 ms, and drafting for three is paid for by one token. On `MXFP4_MOE`, where it is not, one row brings 1.06 in such a replay and three 1.18: passes have six rows now (WHY) |
| `nemochonk` drafts of up to four and five tokens for one sequence, in passes of five and six rows | `MXFP4_MOE` over two cards by tensor, eight greedy texts of 300 tokens, two alternating rounds, of plain decoding: **1.226** with three at most, 1.228 with four, 1.234 with five, and no text apart by more than the rounds are | the rule asks for a fourth token in one text of eight, and two more states to go back to are 60 MiB a card that has the whole model |
| `nemochonk` two tokens drafted for each of two sequences that share a pass of six rows, in place of one | **Replayed, not built**: over the traces of eight texts, every pair of them, at the prices of `MXFP4_MOE`: 1.009 of one token each, from 0.94 to 1.13 | the second token takes a second pass of the block, and its row is worth having only where the first was all but certain |
| `nemochonk` keys read once for neighbouring rows of a pass | **An estimate, nothing was built**: about 2% of a pass | too little for another kernel to keep. Its neighbour in this row, the router on the tensor cores, was put at 1.5% and too little too; it is 1.9%, and took a kernel less (WHY) |
| `nemochonk` a wide pass's next matrix turned into binary16 on a second stream, beside the product before it | The four products of a recurrent layer alone, a program of their own: 1,531 → 1,457 us. In the model, 32,768 tokens in, two loads of each in mirrored order: 289.7 and 290.6 → **302.7 and 303.6 ms** a pass | not taken apart: what the program had not is the experts and the other card. Kept matrices (WHY) save all of the turning, where there is room |
| `nemochonk` a wide pass's thin matrices, some 16 blocks of a card's 72 processors each, on a second stream beside the library's products | The same: **289.5 against 289.3 and 290.5**, and 279.5 against 280.2 and 280.5 with matrices kept | a block of either wants most of a processor, and is not placed beside one of the other |
| `nemochonk` another of the algorithms that cuBLASLt offers for a product than the one it puts first | All of the four to seven it offers for each of eleven shapes of a wide pass, six in a row, medians of nine: the first is the best or within 1% but for two, an attention's output (103 → 92 us) and a dense block's up (981 → 898). With the best of every shape a pass takes **1.25 ms** less of 290, by these numbers | what they add up in another order would have to be found again for every library version |
| `mma.m16n8k16` | — | NVRTC emits PTX at `compute_75`, `ptxas` rejects it (sm_80+); hand-decompose to `m16n8k8` / `m8n8k16` |
| `muse-glimmer`'s FFN gate and up at 3.44 bits (Q3_K or IQ3_S) to cut a decode step's bytes | 12% fewer bytes a step; measured in llama.cpp only ([Quantizations](#quantizations-of-the-weights)): decode **30.45** (Q3_K) and **26.31** (IQ3_S) against 33.77 for all Q4_K, KL from Q8_0 0.062 and 0.045 against a requantized Q4_K's 0.023 | on Turing these formats are bound by their unpacking, not their bytes: llama.cpp's kernels, which contract 8-bit activations in one `dp4a` per four weights, are slower than Q4_K's with 12% less to read. The engine's GEMV spends three `dp4a` per four weights on its 22-bit activations, so it has less room, not more. IQ4_XS (5% fewer bytes, KL 0.027) is the format that reads faster here, and in the engine fewer instructions too (WHY, "past one row a decode step is instructions") |

## Diagnoses that were right about the fact and wrong about the cost

- **"The step barrier costs a neighbouring session almost nothing."** The
  median said **1.3x**, the mean **12.1x**: the barrier freezes tokens (21 of
  199) rather than slowing them. Report mean and tail for costs that arrive in
  stalls.
- **"The MoE dispatch kernel is single-block."** True; **0.12%** of runtime.
- **"The LM head computes logits for all positions."** False; it runs one row
  (`get_rows(cur, inp_out_ids)`).
- **"Per-element dequant re-reads the superblock header."** True; hoisting it gave
  **byte-identical SASS**; `ptxas` already did it.
- **"Decode attention is bandwidth-bound."** A calibration ladder with the
  identical grid and loads reaches **90% of streaming roofline**; the cost is
  the softmax.
- **"Sector amplification is costing 4×."** Real in SASS; recovery was
  **1.08×** because L1 absorbed it.
- **Ablations that perturb numerics move expert routing.** Halving an inner
  loop (12% faster) and stripping scale multiplies (10% slower) measured
  nothing; the valid ablation runs the staging loop twice, bit-identical.
- **A result taken during an unrelated regression is not a measurement.** A
  57% "regression" under a live decode bug is a small improvement against a
  clean baseline.
- **Two agents agreeing is one guess twice.** The reasoned `__noinline__` fix
  for a −5% dispatch-ladder regression made it worse: `moe_expert_ffn` 80 → 124
  registers.
- **"The sweep is non-monotonic, so there is nothing there."** Right answer,
  wrong reasoning: non-monotonic single runs mean the method cannot resolve
  the effect. A later +1.31% (three of three pairs) read ±0.2% against a
  baseline built from the pinned commit. One run per point resolves nothing
  below about 1.5%; the box drifts 0.8% in ten minutes.
- **A green test target is not a test that ran.** `forward_pass` reports
  `ok, 8 passed` in 0.36 s without the golden, and **every run from a
  `git worktree` skips it silently** unless `LLMCUDA_GOLDEN` is set.
  `cargo test | grep` reports grep's exit status. Checks: `docs/TESTING.md`.
- **`ptxas` allocates beyond the edit.** One added branch moved an unrelated
  `__global__` function 80 → 126 registers; diff `cuobjdump -sass` for every
  kernel.
- **"It was verified" — at the widths it was benched at.** The narrow expert
  tile, checked at N=1 and N=3, mis-sized its launch at `max_tokens == 2`, a
  width only speculative decode produces; a `replace_all` also put a
  decode-only fork into the prefill path. Gate by entry points and scheduler
  shapes, not by what the change is. Re-measured cleanly, the tile had no win.

---

# Ceilings that are closed by design

Deliberate, verified trades; reopening one means un-making it.

- **Deep decode, against llama.cpp's own kernel.** At head_dim 256, GQA 8 on
  Turing, llama.cpp decodes through its tensor-core prefill kernel. Its edge is
  three things this engine forbids:
  1. **A single fp16 rounding of `Q`** (2× key rate): broke the 1e-5 gate at
     `n_keys = 61`, hence the `q_hi`/`q_lo` split.
  2. **fp16 `VKQ` accumulation**: within 0.4% on throughput, but `half2`
     packing is what fits its barrier-free per-warp design in Turing's
     registers; with fp32 accumulators, measured shut from four directions.
  3. **`mmvq`/dp4a activation quantization**: rejected on the serving
     contract.
- **Aggregate concurrency.** 131.7 MB/token of GDN recurrent and conv state
  **never amortizes at any batch width**; llama.cpp pays it too and holds flat
  at ~41% of the concurrency-aware roofline from one sequence to three. Only
  routed experts batch, and N=3 touches `D(3) = 23.26` distinct experts
  against one sequence's 8.00.

Workstreams that would reopen (1) and (3): [OPTIMIZATION.md](OPTIMIZATION.md).

---

## Reproducing

```sh
# llmcuda-rs, N=3 decode and prefill
CUDA_VISIBLE_DEVICES=1 LLMCUDA_BATCH_N=3 \
  ./target/release/bench_decode_batch 32768 16
CUDA_VISIBLE_DEVICES=2 LLMCUDA_PREFILL_SEQUENCES=3 LLMCUDA_BENCH_CHUNK=6138 \
  LLMCUDA_BENCH_N=2046 cargo run --release -p llmcuda-engine --bin bench_forward

# llama.cpp, same card, alternating with the above
CUDA_VISIBLE_DEVICES=1 llama-batched-bench \
  -m Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf \
  -ngl 99 -sm none -fa on -b 4096 -ub 4096 -ctk f16 -ctv f16 \
  -c 131072 -npp 32768 -ntg 32 -npl 3
```

Dense (`qwen35`) rows, model set by environment variable:

```sh
M=Qwen3.8-27B-UD-Q8_K_XL.gguf
LLMCUDA_MODEL="$M" CUDA_VISIBLE_DEVICES=1 ./target/release/bench_forward
LLMCUDA_MODEL="$M" CUDA_VISIBLE_DEVICES=1 ./target/release/bench_decode

# N=3. bench_decode_batch prints aggregate and per-seq columns itself, and
# carries its own single_stream baseline in the same process.
LLMCUDA_MODEL="$M" LLMCUDA_PREFILL_SEQUENCES=3 LLMCUDA_BENCH_CHUNK=1536 \
  LLMCUDA_BENCH_N=512 CUDA_VISIBLE_DEVICES=1 ./target/release/bench_forward
LLMCUDA_MODEL="$M" LLMCUDA_BATCH_N=1,3 CUDA_VISIBLE_DEVICES=1 \
  ./target/release/bench_decode_batch 512 64

CUDA_VISIBLE_DEVICES=1 llama-batched-bench -m "$M" \
  -ngl 99 -sm none -fa on -b 2048 -ub 2048 -ctk f16 -ctv f16 \
  -npl 1 -npp 512 -ntg 64        # -npl 3 for the N=3 rows

# The dense FFN alone, at decode widths, with the card's measured streaming
# ceiling printed above the table. ~10 s per A/B against `bench_decode`'s
# ~90 s, which is what makes an inner-loop change measurable at all.
LLMCUDA_MODEL="$M" CUDA_VISIBLE_DEVICES=1 ./target/release/bench_dense_ffn
LLMCUDA_DENSE_SPLIT_ROWS=8 ...                  # override the RT table
LLMCUDA_FFN_N=4,6,8,12,16,32 ...                # the GEMV/GEMM width sweep

# A second qwen35moe checkpoint. Requant to the shipped mix first — a
# uniformly-Q6_K file stops at the first projection. Recipe in MODEL.md.
LLMCUDA_MODEL=Ornith-1.5-35B-A3B-UD-Q6_K_XL.gguf CUDA_VISIBLE_DEVICES=2 \
  LLMCUDA_PREFILL_SEQUENCES=3 LLMCUDA_BENCH_CHUNK=6138 LLMCUDA_BENCH_N=130944 \
  ./target/release/bench_forward     # depths are multiples of 6138/3 = 2046

# The speculative table. `LLMCUDA_SPEC` takes any of the seven drafter names.
LLMCUDA_MODEL="$M" LLMCUDA_SPEC=draft-mtp CUDA_VISIBLE_DEVICES=1 \
  ./target/release/bench_worker_spec           # context 256, 512 tok/seq
# Fixed N=3 deep window; use the same reservation for every comparison arm.
LLMCUDA_MODEL="$M" LLMCUDA_SPEC=ngram-map-k4v LLMCUDA_SPEC_DRAFTS=8 \
  LLMCUDA_BATCH_N=3 LLMCUDA_TIMED_STEPS=32 LLMCUDA_MAX_OUTPUT=4096 \
  CUDA_VISIBLE_DEVICES=1 ./target/release/bench_worker_spec 122880 512

# Per-kernel attribution of a decode step. `--cuda-graph-trace=node` is not
# optional: decode replays a captured graph and without it nsys attributes one
# pass and drops the rest.
LLMCUDA_PROFILE_TIMED=1 LLMCUDA_SKIP_SINGLE_STREAM=1 LLMCUDA_BATCH_N=3 \
  CUDA_VISIBLE_DEVICES=1 nsys profile -t cuda --cuda-graph-trace=node \
  -c cudaProfilerApi --capture-range-end=repeat -s none -o d \
  ./target/release/bench_decode_batch 32768 32
nsys export --type sqlite -o d.sqlite d.nsys-rep
```

`LLMCUDA_PROFILE_TIMED` captures only the timed region; `bench_forward` writes
each timed prefill chunk as a numbered report, so export and sum each. Capture
start/stop takes seconds, so profiled rates are not throughput results;
bounded captures also avoid an event-order import failure on long context
setup. Attribution: [OPTIMIZATION_CAMPAIGN.md](OPTIMIZATION_CAMPAIGN.md).

Requantized files (generated, not shipped; the engine cannot read the last
two, see [MODEL.md](MODEL.md#which-formats-the-engine-actually-reads)):

```sh
llama-quantize --allow-requantize "$M" Qwen3.8-27B-req-q8_0.gguf  q8_0   12
llama-quantize --allow-requantize "$M" Qwen3.8-27B-req-q6_k.gguf  q6_k   12
llama-quantize --allow-requantize "$M" Qwen3.8-27B-req-q4_k_m.gguf q4_k_m 12
```

Interleave the files within each repetition; the card drifts. For the
greedy-agreement table use `llama-completion ... -no-cnv < /dev/null`; build
10456's `llama-cli` ignores `-no-cnv` and applies the chat template.

Serving tables come from a running server:

```sh
CUDA_VISIBLE_DEVICES=0 ./target/release/llmcuda \
  --spec-type none -c 405504 -s 3 --token-budget 4096 --prefill-chunk 2048 &
python3 tools/serving/bench_server.py http://127.0.0.1:8000 out.json \
  '{"depths":[2800,5500,11000,22000],"sessions":[1,2,3],"trials":3,"max_tokens":48}'
```

`depths` are words; results are reported against `usage.prompt_tokens`. For
the three-card fleet drop `CUDA_VISIBLE_DEVICES` and set `sessions` to 9.
`--prefill-slice 0` restores whole-step prefill (the sharing A/B).

Narrow harnesses: `bench_attention` (`LLMCUDA_ATTN_CHUNK=1` for decode shape),
`bench_moe`, `bench_moe_mma`, `bench_mma`, `bench_decode`,
`bench_worker_decode`, `profile_forward`, `audit_batch_divergence` (per-layer
batch-vs-single-stream).

## Not measured

- Any hardware counter: efficiency figures are necessary-work ÷ measured-time,
  so they understate distance from peak.
- Multi-GPU under real routed traffic; three-card figures are one session per
  card.
- Long-run output quality under the precision trades; only gates and short
  samples.
- Images on Qwen3.6-35B-A3B, `inkling2_loop` and Hy4.1-flash since they are
  encoded [one a step](#images-go-first-and-only-the-new-ones) and their
  encoders' attention is [one kernel](#an-image-encoders-attention-writes-no-scores), and on any
  model on HIP: encode latency and time to the first token. Of the first, the
  tower's VRAM was measured (1152 MiB at load, ~1320 MiB after first use, per
  worker; [DEVELOPMENT.md](DEVELOPMENT.md)).
- Sustained thermals; all runs are short.
- The dense model beyond its section: N=1 and N=3 at one depth only.
- **Any accuracy check on the requantized files.** The `all-Q8_0`, Q6_K and
  Q4_K_M files were measured for speed alone. **Do not ship a requant on the
  strength of the throughput table.**
- **Narrowing the activations** (dense GEMV, GDN gates). fp32 activations
  against int8 weights are the remaining cost: the dense split GEMV block
  costs 0.51 ms at one token and 0.68 at four for identical weight bytes.
  **Fixing the GDN-gate Q8_0 alignment is not worth building**: costed at 2x,
  it is 17% of that kernel's sector budget and ~0.3% of the step. fp16 activations would
  cost decode its exactness over llama.cpp (Q8_1 activations); not built.
- **Fusing the dense FFN's SwiGLU and residual add into its GEMVs.** 128
  launches of a 51.8 ms step, about 0.5%; not taken because it moves the
  `valid_tokens` gate (AGENTS.md rule 5) that `forward_pass` checks.
  Recoverable by threading the scalar into the GEMV epilogue.
- **k-quants outside the dense FFN loader.** Q6_K halves the decode budget
  (llama.cpp: 22.13 tok/s), but llama.cpp's Q6_K row streams 463 GB/s against
  Q8_0's 538; a Q6_K GEMV here is unmeasured.
