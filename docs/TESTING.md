# Testing and numerics

## The risk this exists for

Numerics drift is the highest-likelihood risk in this project. A subtly wrong
kernel does not crash and does not produce garbage — the model stays fluent
and gets quietly worse. No throughput benchmark catches it, and reading
generated text and judging it plausible catches it least of all.

So: **a kernel without a passing differential test is not done, regardless of
how fast it runs.**

## The structure

Every kernel has a scalar fp32 CPU reference in
[`llmcuda-kernels`](../crates/llmcuda-kernels), written for obvious correctness
rather than speed. These are the oracle. A clever reference that is subtly
wrong is worse than no reference at all, so they are deliberately naive.

`llmcuda-kernels` depends on no CUDA and no device. That is a design property,
not an accident: the correctness work must be runnable and debuggable on a
laptop, and must never be blocked on GPU access.

| Module | Reference |
| --- | --- |
| `gdn::recurrent` | Gated DeltaNet, recurrent (decode) form |
| `gdn::chunked` | Gated DeltaNet, chunked parallel (prefill) form |
| `gdn::tri` | Lower-triangular inverse by forward substitution |
| `moe::router` | Softmax + top-k over 256 experts, deterministic ties |
| `moe::dispatch` | `moe_align_block_size` equivalent |
| `moe::gemm` | Grouped MoE GEMM with SwiGLU and top-k reduction |
| `moe::low` | Routed experts from ids and weights, clamped SwiGLU or squared ReLU, summed in fp64 |
| `attention` | GQA 16:2, head dim 256, plus online-softmax form |
| `rope` | Partial rotary — 64 of 256 dims |
| `norm` | RMSNorm, SwiGLU, residual |
| `quant` | Q6_K and Q8_0 dequantization |
| `compare` | The differential harness |
| `rng` | Seeded xorshift, for reproducible inputs |

## Metrics: report all of them

`compare()` returns a `ComparisonResult` carrying:

| Metric | Catches | Misses |
| --- | --- | --- |
| `max_abs_error` (+ index) | Magnitude errors | Direction errors on small values |
| `max_rel_error` (+ index) | Proportional errors on small values | Errors on near-zero references |
| `cosine_similarity` | Direction errors | **Uniform scaling** |
| `non_finite_count` | NaN/Inf | Everything else |

**Cosine alone is not sufficient.** A kernel returning exactly half the correct
output has cosine similarity 1.0. `compare.rs` carries a test named
`cosine_alone_hides_a_magnitude_error_but_max_abs_catches_it` that pins this,
and every equivalence assertion in the crate gates on the full tolerance via
`assert_matches`, not on cosine.

Results report **which element** was worst and at what index.
`worst_abs_pair()` returns the offending `(candidate, reference)` values.
"Cosine 0.994" is not actionable; "worst element at index 3117, expected 0.42,
got 0.31" is.

## Tolerances

| Preset | Bounds | For |
| --- | --- | --- |
| `exact()` | 0, 0, cosine 1.0 | Bit-identical paths |
| `tight_fp32()` | 1e-3 abs/rel, cosine 1−1e-5 | Two fp32 implementations of the same formula differing only in operation order |
| `gdn_chunk_vs_recurrent()` | 5e-2 abs/rel, cosine 1−1e-3 | The milestone-01 gate |
| `reduced_precision_gpu()` | looser | fp16/tf32 device kernels vs fp32 reference |

fp32 summation is not associative, so exact equality is the wrong bar for a
reformulation. These are tight enough to catch a real formulation bug while
absorbing reassociation noise. Each carries its rationale in a doc comment.

Inputs come from a seeded xorshift generator (`rng::Xorshift64Star`) so a
failure reproduces exactly. No `rand` dependency.

## Controls: a known-good case in every differential

A differential test says "the device agrees with the reference." It does not
say "the device agrees with the reference *about the thing the test is named
after*." Those come apart, and when they do the test still passes.

So a differential over several cases should include at least one whose answer
is already known independently, and **a failing control is more informative
than a failing case**. It means the harness is measuring something other than
what its name claims, and every green result beside it is suspect.

The example that earned this section no longer exists, which is the reason to
write the lesson down rather than leave it in the test. A
`moe_quant_formats_differential.rs` covered the community-quant expert
prologues (Q4_K, Q5_K, Q4_0) and included Q6_K and Q8_0 as a control, because
those two are already covered on real weights by `moe_differential.rs`. On
first run the three new formats passed at cosine 1.000000 and **the control
failed** at cosine 0.999989, max_abs 5.5e-4. The feature was later reverted
for an unrelated performance defect (`40f7fc6`, and see `docs/MODEL.md`), and
the test went with it.

Neither number was wrong. Q6_K and Q8_0 have int8 tensor-core bodies and took
that path; the three new formats have none and took the fp32 one. The int8
path quantizes the *activations* as well, so it sits further from an fp32
reference — a property of that path, not of Q6_K's unpacking. The harness was
comparing two different kernels against one reference and reporting the gap as
a fact about a format. Fixed by calling `disable_tensor_cores()` so every case
goes down the path actually under test.

Without the control, three passing tests would have shipped, measuring a
narrower claim than their names made, and nothing would have said so.

The surviving instance of the same pattern is
`lm_head_formats_differential.rs`, which checks each added head format against
the file's own `output.weight` requantized to it, with Q8_0 — the format the
file actually stores — as the case whose answer is known in advance.

## The GDN equivalence test

This is the most valuable check in the crate: it validates the recurrent
and chunked formulations independently of captured model activations.

The chunked parallel form (prefill) and the recurrent form (decode) compute the
same function by very different routes — the chunked form requires inverting a
lower-triangular matrix per chunk. **They must agree on identical input.**

That equivalence is what will later reveal whether a GPU chunked kernel is
wrong, because it is checkable without any reference activations from
`transformers`.

Current status: passes at the **real Qwen3.6 shape** — head dim 128, chunk
length 64, taken from `ModelConfig` rather than hardcoded — over a 197-token
sequence spanning three full chunks and a partial one, gated on the full
tolerance, comparing both the per-token outputs and the final recurrent state.
Also covered: `chunk_len = 1`, `chunk_len = seq_len`, nonzero initial state,
and chunk-boundary independence.

## Provenance: ported versus derived

Formulations are cited in doc comments, distinguishing what was ported from
upstream from what was inferred. That distinction is the honest measure of how
much a reference should be trusted.

**Ported and cross-checked.** The GDN *recurrent* form was derived from two
independent upstream implementations that were compared line by line and found
to agree exactly:

- llama.cpp, `ggml_compute_forward_gated_delta_net_one_chunk`
  (`ggml/src/ggml-cpu/ops.cpp`)
- vLLM, `fused_recurrent_gated_delta_rule_fwd_kernel`, which is what
  `Qwen3NextGatedDeltaNetAttention` — the module this model family actually
  instantiates — calls on CPU

Both confirm L2-normalized q/k with eps 1e-6, a **scalar per-head** decay
(confirmed from `A_log`/`dt_bias` having shape `[num_v_heads]`, not the
per-channel variant llama.cpp also supports but Qwen does not use),
decay-then-correction-then-output ordering, and an output scale of
`1/sqrt(head_dim)`.

Two independently written implementations converging exactly is strong
evidence. It is **not** verification against a captured Qwen3.6 activation, and
it does not rule out Qwen3.6 having changed the gating relative to the
Qwen3-Next/3.5 code path they share.

**Derived, not ported.** No scalar chunked reference exists upstream — vLLM's
is Triton-JIT and llama.cpp has none — so the chunked form was derived from the
verified recurrence via the WY representation. The derivation yields
`(I + A)^{-1}`; `(I − A)^{-1}` is valid under the opposite sign convention,
and the equivalence test is
what actually validates it.

Other provenance: `moe::dispatch` follows vLLM's `moe_align_block_size` output
contract, verified against the CUDA source for padding and sentinel semantics.
Q6_K/Q8_0 *dequantization* is transcribed from `ggml-quants.c`; the
*quantizer* is a simple encoder written for round-trip testing only and is
explicitly **not** llama.cpp's least-squares quantizer. RoPE's NEOX pairing was
confirmed from `ggml_compute_forward_rope_flt`.

**Vision tower: ported and validated against upstream execution.** The
`vision` reference (patch conv, position-grid interpolation, 27 SigLIP
blocks, `qwen3vl_merger` projector) is ported from
`tools/mtmd/models/qwen3vl.cpp` and `tools/mtmd/clip.cpp`, and — unusually
for this crate — validated not just by construction but against llama.cpp
*running the same mmproj file*: `tests/vision_golden.rs` replays
`llama-mtmd-debug`'s synthetic images through the reference and compares the
final embeddings value-for-value against that tool's tensor dumps. Captured
logs are never committed; the test reads them from
`LLMCUDA_MTMD_GOLDEN_DIR` and skips without it. Generate with, for `IMG` in
`gray`/`red`/`cb` and `N` in `64`/`96`:

```sh
llama-mtmd-debug -m <model.gguf> --mmproj <mmproj-F16.gguf> \
  -p encode --image $IMG -n $N --no-mmproj-offload -ngl 0 --no-warmup \
  > $LLMCUDA_MTMD_GOLDEN_DIR/golden-$IMG-$N.log 2>&1
```

Agreement at last check: ≤ 3.2e-4 on output mass, ≤ 5e-3 per printed value —
the budget covers llama.cpp's f16 GELU table (`GGML_GELU_FP16`) against the
reference's exact tanh form. A Q8_0 mmproj has no golden of its own; the
loader is checked against the F16 export of the same checkpoint instead
(`llmcuda-engine/tests/vision_differential.rs`, `q8_0_mmproj_tracks_its_f16_export`,
behind `LLMCUDA_MMPROJ_Q8_0` and `LLMCUDA_MMPROJ_F16`): every dequantized
matrix within 0.6 Q8_0 steps of its F16 twin, then the two device towers on
one image. Text-side M-RoPE (`mrope`) is ported from
`ggml_mrope_cache_init`'s `IMROPE` branch and carries a bit-exactness test
that scalar positions collapse to `rope::apply_rope` — the same reduction
`llmcuda-engine`'s text path depends on.

The attention of every image encoder is one kernel, tested there by itself
(`the_attention_matches_the_reference`): heads of 64, 72, 96 and 128, and of 16,
for which there is no such kernel and the three launches it replaces run; all
rows together and in runs of 1 to 520. Within 4e-3 of
`llmcuda_kernels::inkling_vision::attention` and 2e-6 of `1 - cosine`; the kernel
is at 3e-4, the three launches at 2e-3 to 3e-3.

**Inkling 2 Mini vision tower (`inkling2v`): validated tensor by tensor.**
The `inkling_vision` reference (pad-and-normalize preprocessing, class
token, bilinear position grid, 23 blocks with 2D RoPE and LayerScale, 2×2
merge, bias-free erf-GELU projector) is ported from
`tools/mtmd/models/inkling2v.cpp` and `tools/mtmd/mtmd-graph.cpp`.
`tests/inkling_vision_golden.rs` holds it to llama.cpp running the same
mmproj on the CPU: the token count of 38 image sizes, the preprocessed
image bit for bit (including the antialiased-bicubic shrink an oversize
image takes), up to 328 named graph tensors per image, and the final
embeddings. The captures are binary, written by
`tools/oracle/capture_inkling2v.cpp` through libmtmd's public API; they are
never committed, and the tests read `LLMCUDA_INKLING2V_GOLDEN_DIR` (and the
mmproj from `LLMCUDA_INKLING_MMPROJ`) and skip without them: The device tower (`llmcuda-engine/tests/inkling_vision.rs`) is held to that reference on three image sizes: max-abs under 0.02 and cosine over 0.99995 on its output rows (binary16 activations against fp32).

```sh
cd tools/oracle
LD_LIBRARY_PATH=$HOME/cuda-12.8/lib make capture_inkling2v
CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH=$HOME/cuda-12.8/lib ./capture_inkling2v \
  <Inkling-2-Mini-*.gguf> <mmproj-F16.gguf> $LLMCUDA_INKLING2V_GOLDEN_DIR 8
```

Agreement at last check, max-abs: every captured tensor within 4.3e-5 and
the final embeddings (which span about ±2 to ±5.7) within 3.3e-6, cosine 1
to fp32 resolution. That is with the reference rounding the normalized
pixels to F16, as llama.cpp's graph does on the way into the patch
convolution (`ggml_conv_2d` builds an F16 `im2col`); without that one
rounding the final embeddings differ by up to 2.2e-3. The measured figures
per image and the bounds chosen from them are in the test's module docs.

The second preprocessing path, `preprocess_hf` (the Hugging Face
processor's, which `/v1/systemone` uses), is checked against
the code it ports, not against llama.cpp: `tests/hf_image_golden.rs`
replays transformers' own `smart_resize` over 4,980 size and bound
combinations (248 of them refused for aspect ratio) and PyTorch's CPU uint8
antialiased bicubic over 84 resizes and 34M values, and requires every size
and every byte to match. Corrupting the port's tie rounding or its weight
precision fails the matching gate. Generate with
`python tools/oracle/hf_image.py $LLMCUDA_HF_IMAGE_GOLDEN_DIR` (torch,
numpy, transformers); the test SKIPS without the variable.

## The dense architecture (`qwen35`)

Qwen3.8-27B shares every kernel with Qwen3.6-35B-A3B except the feed-forward
block and the prefill projections, and the shared ones are gated by the tests
above at Qwen3.6's widths. What is new is gated by these:

| Test | What it asserts | Needs |
| --- | --- | --- |
| `llmcuda-model/tests/real_dense_model_weights.rs` | `WeightSchema` resolves against all 866 tensors of the real file with none left unclaimed; every derived hyperparameter (the GDN head split above all) agrees with the file's own metadata; the file carries no routed tensor; and the *routed* schema refuses it by architecture rather than by a wall of shapes | the file |
| `llmcuda-engine/tests/dense_ffn_differential.rs` | The whole dense block against `expert_mlp` + `rms_norm` on real Q8_0 weights, at all four of its kernel paths | the file, a device |
| `llmcuda-engine/tests/hgemm_differential.rs` | The fp16 weight-only GEMM every dense prefill projection runs on, against an f64 oracle that rounds exactly where the kernel says it rounds (activations to fp16 once, each weight to the fp16 of its stored value, nothing else but the fp32 sum): Q8_0 and bf16 weights, both tiles, unsplit and split-K two to four ways, tails on both axes, a wide output stride, accumulation into a residual | a device |
| `llmcuda-engine/tests/prefix_pass.rs` | A prompt piece run as the prefix of a wider pass is the pass of its own width **to the bit** — final hidden states and last-row logits — cold and continued through a carried state, at and above the tensor-core tile; below it, the documented cross-kernel difference only | a dense file, a device |

The differential is the interesting one, because the dense block runs on the
MoE crate's shared-expert kernels and so what is genuinely new is the *block*:
that the post-mixer RMSNorm feeds the MLP, that the MLP has no gate of its
own, and that the residual added back is the block's input rather than its
normalized form. Each of those three has a wrong version that still generates
fluent text.

It also gates all four kernel paths against one reference, in one process
(`DenseFfnBlock::with_prefill_path` picks the prefill one), which is what says
they are the same computation rather than four:

| Path | `max_tokens` | `max_abs` | cosine |
| --- | ---: | ---: | ---: |
| Q8_0, fp32 `moe_shared_ffn` | 16 | 3.20e-4 | 1.000000 |
| split int8, fp16 `HgemmKernels` — prefill, the default | 128 | 4.62e-3 | 1.000000 |
| split int8, `shared_expert_mma` — prefill, `LLMCUDA_HALF_GEMM=0` | 128 | 6.45e-2 | 0.999997 |
| split int8, `dense_proj_split_t3` — decode | 3 | 4.18e-3 | 1.000000 |

On a tensor whose own max magnitude is 82.3. The int8 GEMM is 14x looser than
the rest because it is the only path that quantizes *activations* to int8,
against a 32-value absmax; the fp16 GEMM and the decode GEMV both round them
to fp16 instead, and land within 10% of each other.

`max_rel_error` is excluded from both gates for the floor reason the routed
MoE differential records, and the test asserts the element driving it really
is small against the tensor's own scale — so the exclusion fails loudly if it
stops being justified.

### End to end, against llama.cpp

The `forward_pass` golden is a Qwen3.6 capture and there is no dense
equivalent, so the end-to-end check is greedy agreement with
`llama-completion` at `--temp 0 --top-k 1` on the same file: three prompts,
160 tokens each, both files. Three of the six runs match character for
character. Each of the other three diverges at a token where llama.cpp's own
top two logits are 0.0004–0.387 apart, against 0.13–0.43 max-abs between the
engines' logits on the same ids. These are near-ties flipped, not trajectories
drifting, and one of them llama.cpp breaks both ways itself. The prompts,
positions and logits are in [BENCHMARKS.md](BENCHMARKS.md) ("Greedy agreement
with llama.cpp").

A divergence is not, by itself, evidence about accuracy. Where they split,
our int8 prefill path tends to land on llama.cpp's token, because both round
activations to int8 the same way. The fp16 path is the one with 14× less error
against the CPU reference.

## The decision model (`clef`)

Clef-Flash is a `qwen35` trunk under a decision head, so the trunk is gated by
everything above. The head, and the path that feeds it, are gated by these:

| Test | What it asserts | Needs |
| --- | --- | --- |
| `llmcuda-model/tests/gguf_config.rs` (`clef_*`) | The `clef` architecture reads as a dense trunk plus its decision-head geometry; a file missing any of the head's five keys, or naming a decision type other than the one the head implements, is refused | nothing |
| `llmcuda-kernels` `decision` unit tests | The reference's GELU is the exact erf form, not the tanh approximation, and its `erf` matches known values | nothing |
| `llmcuda-engine/tests/decision_differential.rs` | The device head against the f64 scalar oracle (`llmcuda_kernels::decision::joint_schema_head`): a synthetic head written into an in-memory GGUF in mixed storage formats, scored on several prompt shapes and through every LM-head format the lexical gather reads, gated at 8x the worst observed error; requests outside the limits refused before anything is launched; and, behind `LLMCUDA_CLEF_MODEL`, the real head on random normed hidden states | a device; the file for the real-head case, which SKIPS without the variable |
| `llmcuda-engine/tests/prefix_pass.rs` | The row above in the dense section. Its default model is Clef, because a decision prompt is the only thing the runtime runs as a prefix of a wider pass | a dense file, a device |
| `llmcuda-server` `http::systemone` tests | `images` must be `data:` URLs; `videos`, and `media_kwargs` beside images, are refused. Behind `LLMCUDA_CLEF_MODEL`, on the real vocabulary: the media span is `encode_record`'s (one marker per image, each pad expanded, then a newline), it sits between the prefix and the state, every question and option span moves by its length, and a short limit truncates the state but never the images | nothing; the file for the layout case, which SKIPS without the variable |

### End to end, against the reference and llama.cpp

There is no captured golden for Clef. The end-to-end check is the served
answers against Cloudflare's PyTorch reference (`joint_schema_model.py`) on
the same requests, with llama-server beside it as the other GGUF
implementation. Over the 24 requests of the benchmark sets (99 questions):

- the prompt token count matches the reference tokenizer's on every request
  (the prompt is the GGUF's `systemone` template, tokenized piece by piece,
  as llama.cpp's server builds it);
- both servers pick the reference's option on every question;
- our option probabilities are nearer the reference's than llama-server's on
  median, p99 and max |Δp|, against both its fp16 and its bf16 runs.

The figures are in [BENCHMARKS.md](BENCHMARKS.md#clef-flash-clef). The
servers report probabilities to four decimals, so differences under 5e-5
are rounding, not a measurement.

### Images, against the reference

Same method, with images: Cloudflare's `systemone` in fp16 on one RTX 8000,
its processor built from `Qwen3VLProcessor` and the slow PIL
`Qwen2VLImageProcessor` (`AutoProcessor` demands torchvision for the video
processor). One request, four questions and eleven reported probabilities,
over rendered invoice images whose printed status is PAID or OVERDUE, served
from `Clef-Flash-Q8_0.gguf` with the Q8_0 mmproj. Token counts match on
every request at a sufficient `--image-max-tokens`. Max |Δp| against the
reference:

| Images | max \|Δp\| | Same choices |
| --- | --- | --- |
| none (the backbone's own gap) | 0.012 | yes |
| one, 512×384: no resize on either side | 0.001, 0.005 | yes |
| two, 512×384, in both orders and repeated | 0.014, 0.035, 0.002 | yes |
| one, 500×300: stretched to 512×288 | 0.002, 0.004 | yes |
| 512×384, then 500×300 with the other status | 0.022 | yes |
| one, 240×180: grown to the 64-token floor (70 tokens) | 0.002 | yes |
| one, 1600×1200 (1,875 tokens) at `--image-max-tokens 2048` | 0.006 | yes |

Without an image the model is near even on the printed status; with one it
puts 0.99 on the right one, as the reference does. At the default
`--image-max-tokens 1024` the 1600×1200 image is shrunk to fit — 1,382
prompt tokens against the reference's 2,310 — and still reads 0.004 here,
but that is this image, not a bound. Before `/v1/systemone` used the
processor's resize, the fifth row read 0.23 with the choice flipped: a
prompt whose images contradict each other sits where the resize moves the
answer most. The reference's processor here is transformers' PIL backend,
because torchvision is absent; its default torchvision backend calls the
PyTorch kernel ported here (torchvision itself was not available to confirm
it takes the uint8 path). PIL and that kernel differ by at most 2 levels on
0.35% of values over random images, 1.3% at worst on noise.

## The looped architecture (`inkling2_loop`)

Inkling 2 Mini has its own forward, so it has its own gates. Nothing above
applies to it except the kernels it shares (`hgemm`).

| Test | What it asserts | Needs |
| --- | --- | --- |
| `llmcuda-kernels` `quant` unit tests (`nvfp4_*`) | NVFP4 dequantization: the E2M1 table, the unsigned-E4M3 scale, the byte-to-element layout | nothing |
| `llmcuda-engine/tests/inkling_reference.rs` | The CPU reference (`llmcuda_kernels::inkling`) against a llama.cpp capture at all 48 layer applications, the final norm and the logits; prints how many tokens llama.cpp routes to a different expert set at each | the model and its capture; SKIPS without them |
| `llmcuda-engine/tests/hgemm_differential.rs` (`nvfp4`, `grouped`, `decode_gemm_*`) | The prefill GEMM's NVFP4 format and grouped launch, and the decode GEMM in all three formats and three shapes, against the rounding contract | a device |
| `llmcuda-engine/tests/inkling_attention.rs` | Prefill attention — scalar, tensor-core with a bias table, tensor-core computing the bias — against an f64 oracle over full and sliding windows, ragged tiles and a mid-cache start, the last two bit-identical to each other; the tiled fp32 projection bit-identical to the plain one; the prefill clip with the logarithmic position scale at positions either side of its floor | a device |
| `llmcuda-engine/tests/inkling_forward.rs` | The device forward against the capture at every layer application; every cut of the prompt into passes, token by token included, and a two-sequence batch, bit-identical to one pass; the decode path against the prefill path position by position with the experts both route to; a prefill handing over to decode; three sequences decoded together bit-identical to one | a device, the model and its capture |
| `llmcuda-engine/tests/inkling_decode_kernels.rs` | Each fused decode kernel against a host oracle at shapes the capture never reaches: attention — the scalar kernel and the tensor-core one — past the sliding window, over caches longer than one 256-key scan chunk and 40,000 positions deep, with the position scale on and a bias table shorter than the reach, a window that starts off a multiple of eight keys, rows at different depths in one launch; keys and values fed a row at a time through the carried convolution with static and input-dependent taps; attention inputs in all five layer shapes (no, one or three mixing queries, with and without loop controllers); the feed-forward glue over three steps — residual with and without a new block, mix, controller, norm in both layouts, routing (ids exact), and the layer tail | a device |
| `llmcuda-engine/tests/inkling_serve.rs` | Requests placed through `Engine::place_tokens` on this architecture's runtime: the first token comes with the last prompt row and is llama.cpp's argmax for the capture prompt; two copies of a prompt served with a stranger of another length generate the same tokens, and the same again served alone; every request stops at its output cap and frees its place; a sampling seed is one sequence of tokens and another seed another. **Prefix resume**: five prompts run cold on an engine with no snapshot arena, then on one that retains — a prompt sharing 2,100 tokens with an earlier one resumes at 2,048, a 2,048-token prompt resumes whole (nothing prefilled, first token from the snapshot), and a prompt extended by its own first eight generated tokens resumes from the snapshot its decode left; every token equals the cold run's. **Speculation**: a periodic prompt and a structureless one served together with each of the five n-gram drafters and without — the same 48 tokens a request, and for each drafter steps that emit more than one token. **Images**: a prompt ending in an image span served with two pictures — the same picture gives the same tokens, the other gives others, and a text request beside it is undisturbed (needs the projector) | a device, the model and its capture |
| `llmcuda-server` `tokenizer` tests (`inkling_*`) | The `inkling2` pre-tokenizer yields llama.cpp's ids on the capture prompt | the model; SKIPS without it |
| `llmcuda-kernels` `quant` unit tests (`low_bit_tests`) | IQ2_S and Q2_0 dequantization against hand-built blocks: codebook index and sign layout, the sub-block step, the binary16 rounding `half_row_iq2_s` applies | nothing |
| `llmcuda-engine/tests/low_bit_gemm_differential.rs` | The tensor-core GEMMs over IQ2_S and Q2_0 expert stacks — the grouped prefill launch under both tile pairings and block widths with per-expert scales and unowned tiles, the decode gate/up and down launches — against an f64 oracle multiplying the operands the kernels round to; random bytes, so every codebook index, sign pattern and scale nibble occurs | a device |
| `llmcuda-engine/tests/inkling_decode_kernels.rs` (`q8_*`) | A q8_0 cache holds llama.cpp's `quantize_row_q8_0_ref` bytes for the rows written, and decode attention over it is bit-identical to attention over a binary16 cache holding those values | a device |
| `llmcuda-engine/tests/dspark_kernels_differential.rs` | The DSpark drafter's own kernels against `llmcuda_kernels::dspark`: the tap mix over any row range (refused past the planes), the recurrent head's input assembly (exact), its gate step, and the biased soft-capped pick — a real vocabulary's width, winners at both ends, ties and cap-saturated sums to the lowest id | a device |
| `llmcuda-engine/tests/inkling_dspark.rs` | **Taps**: the four hidden states a pass keeps for the drafter are llama.cpp's capture of cache slots 4, 28 and 46 and `result_norm` (cosine ≥ 0.995), and are not the slot either side of each (0.83–0.94); a decode step keeps the same of its row. **Context caches**: over 17,900 random tokens, a drafter whose sliding buffers have moved drafts exactly what one whose buffers never move drafts, at six positions either side of every buffer filling and of 16,384 keys, and so does one whose full-attention layer is bounded past the sequence; bounded below it, the drafts before the bound is reached are unchanged | a device, the model, its capture and the drafter (`LLMCUDA_DSPARK`); SKIPS without them |
| `llmcuda-engine/tests/inkling_serve.rs` (`a_trained_drafter_*`) | Two requests served together with the DSpark drafter — its full-attention layer keeping every position, and bounded to fewer positions than the prompts hold — generate the tokens plain decoding generates, in steps that emit more than one | a device, the model, its capture and the drafter; SKIPS without them |
| `llmcuda-engine` `inkling::serve` unit tests | The draft-length policy: a new sequence drafts; an all-kept record asks for the whole block and an all-rejected one for nothing but one probe in eight steps; a block is cut where the record falls off; drafts never verified are not recorded | nothing |
| `llmcuda-model` `dspark` unit tests | The drafter's cache sizing: a sliding layer's buffer whatever the sequence, the full layer whole or bounded, and the bytes of both at 262,144 positions | nothing |

`LLMCUDA_INKLING_MODEL` and `LLMCUDA_INKLING_GOLDEN` select the file and its
capture (defaults: `models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf`
and `.golden/inkling2-mini-q4-golden.bin`). A capture is made with
`tools/oracle/capture` and the filters `l_out-.*,result_norm,ffn_moe_topk-.*`,
from that exact file. Both files have been run; `LLMCUDA_INK_REFERENCE=1`
runs the forward test on the plain reference kernels.

**The end-to-end floors are loose on purpose, and the tight gates are the
kernel tests.** The router's sigmoid top-8 has near-ties: any two
implementations — llama.cpp and the CPU reference, the reference and the
device, the device's prefill and decode paths — send a few of a prompt's
(token, layer application) pairs to a different eighth expert, and a layer
output then reads 0.998–0.9999 where it would read 1 − 1e-7. A wrong
operator reads 0.3–0.8. The decode-path check therefore asserts tight
agreement up to the first position whose routing differs and a floor after
it, and prints the applications that differ.

**Not gated:** the prefill glue kernels other than `ink_clip` (`ink_mix`,
`ink_conv`, `ink_ctrl_*`, `ink_rel_table`, the dispatch and SiTU kernels)
have no kernel-level differential test of their own; they are exercised
through `inkling_forward` against the capture, twelve positions deep. The
HTTP path has no automated test for this model: block routing, the
template and the refusals were checked by hand against a running server.

**Against `llama-server`, by hand, once.** Six greedy chat prompts through
both servers on `UD-Q4_K_XL` (`temperature` 0, 400 tokens): the prompt
token counts are equal on all six, so tokenizer and template agree. One
reply is identical through thinking and answer; the other five agree for
their first 200–420 characters and then continue differently — equally
sensible text, three of them reaching the same answer. That is the routing
near-tie again, compounding over a few dozen greedy steps; neither server
is the reference for where the other one turns.

**The requantized file, the same way.** `Inkling-2-Mini-LV-IQ2_S.gguf`
(MODEL.md, "Fitting 256K positions in 16 GiB") has its own capture; through
`inkling_forward` the logits read cosine 0.99978 and max-abs 0.37 against
llama.cpp with a binary16 cache and 0.99983 / 0.39 with a q8_0 cache and
the embedding table on the host, the same argmax, every chunking
bit-identical. The decode path differs from llama.cpp no more than the
prefill path does. With a q8_0 cache the decode-path floors are 0.998 and
1.5 rather than 0.999 and 1.0: on the intermediate file one more router
near-tie flips. Agreement with llama.cpp on one file says nothing about
what that file costs against a larger one; the `inkling_quality` binary
measures that, and MODEL.md has its table.

**DSpark against llama.cpp, by hand, once.** There is no capture of a
drafter: llama.cpp drives it from `common/speculative.cpp`, outside what
`tools/oracle/capture` hooks. What was compared is behaviour, against
llama.cpp PR 32218 (`9f57b4453`) serving the same target and drafter files
(`--spec-type draft-dspark --spec-draft-n-max 7`), greedy, 200 tokens, with
this engine at a fixed block of seven:

| Prompt | llama.cpp kept / drafted | llmcuda-rs kept / drafted |
| --- | ---: | ---: |
| a history-book opening (prose) | 102 / 678 | 108 / 619 |
| a `quicksort` signature (code) | 161 / 259 | 159 / 275 |

The first block after the prose prompt, where both drafters hold the same
context and the same committed token, begins with the same three tokens
(` was`, ` founded`, ` in`; this engine asked for three there, llama.cpp
for seven). After that the two generate different text within a few dozen
tokens (the routing near-ties above), so the counts are not expected to be
equal; a drafter read wrongly keeps almost nothing. That is the evidence that the
checkpoint is read as llama.cpp reads it — the tap test above pins the
part of it a capture can — and it is not a tensor-level comparison of the
drafter.

**Run once at length, by hand:** a 254,087-token prompt and 256 generated
tokens through the server in the 16 GiB configuration, with the drafter.
It was this run that found the generic decode attention's tensor-core
kernel not returning at the drafter's head layout past 16,384 keys: with
three query heads a KV head, half a warp entered its softmax's full-mask
shuffles without the other half. `attention_differential` now runs that
kernel at three and five heads a KV head, forced and at the default
dispatch past the depth switch, and `inkling_dspark` crosses that depth.

## The stream architecture (`qwen4exp`)

Qwen4 shares Qwen3.6's three blocks and has its own residual, n-gram
embedding and sparse attention, so those have their own gates.

| Test | What it asserts | Needs |
| --- | --- | --- |
| `llmcuda-kernels` `quant` unit tests (`iq4_*`) | IQ4_NL and IQ4_XS dequantization against hand-built blocks | nothing |
| `llmcuda-model/tests/real_qwen4_weights.rs` | Every tensor of the file resolves against the schema | the model |
| `llmcuda-engine/tests/qwen4_reference.rs` | The CPU reference (`llmcuda_kernels::qwen4`) against a llama.cpp capture: the n-gram rows bit for bit, every layer teacher-forced, the logits running free | the model and its capture |
| `llmcuda-engine/tests/qwen4_kernels_differential.rs` | The stream mixer and combine, the sigmoid-gated tail, the n-gram gather (exact), gate and convolution across uneven pieces; the indexer's block keys (exact), its selection across uneven pieces and under ties, and the cache gather. Also compiled by `llmcuda-hip`, against its own backend | a device |
| `llmcuda-engine/tests/qwen4_cuda_kernels_differential.rs` | The CUDA forward's own `qwen4exp` kernels. The masked tensor-core read against the sum written out on the host, each row over its own subset of blocks — scanning every key tile, stepping over the unread ones (bit for bit the scan), walking each query tile's list of blocks, and a warp a query row over the tile's list in the order of its readers (the same tolerance, not the same bits). That list against the order it documents, at depths where it is thousands of blocks. All three walks again at 26,624 positions, over rows that choose alike, rows that share nothing and a pass that crosses the budget: with a query of zeros against the mean of each row's keys' values, where a key missed or read twice is 5e-4 and the sums agree to 3e-8, and with a query that leans on a few keys against the fp32 sum. A wide pass's selection from tensor-core scores settled in fp32 near the threshold against the selection over fp32 scores, block for block, over repeated keys, keys a few parts in 100,000 apart, keys in binary16's subnormals, zero queries and rows past 8,192 blocks — where a row is screened before it is settled — to 65,536: tiny keys again at that depth, zero queries, which the screen gives back to the walk it stands in for, and a stretch of one key that every query lies along, 3,000 blocks tied for the best (more than a row lists, fewer than it stages) and 8,500 (more than it stages). The narrow pass's kernels: the two-launch mixer against the reference over six positions, and its indexer kernels and the two-launch selection against the kernels they stand in for, bit for bit — the selection over rows of up to 70,003 blocks, either side of 8,192, where a row starts to be screened, and of 65,536, where it stops, with every score zero and with thousands of equal best scores, a tie the screen stages whole and one it cannot hold. A wide pass's block keys made a block of the grid each against the one-block kernel, keys and carry bit for bit over passes that start and end inside a block. A batched step's kernels, a sequence a plane of each launch — the indexer's pool, query rotation, scoring and pick, and the attention read through each sequence's block list with its merge — against the one-sequence kernels run a sequence at a time (for the read, a gather and the split decode read of the run), bit for bit, for sequences that read sparsely and densely. A wide pass's mixer: the residual its first launch leaves against the combine's, the binary16 rows and the factors against that residual to the bit, and its mean made from those three against the mean over the fp32 rows, bit for bit in both widths; the Gated DeltaNet's gated norm in binary16, the fp32 one's rounding bit for bit. The greedy choice of every row in two launches against the host's own pick of the row (`TokenPicker`), over ties in neighbours and blocks apart, NaN among numbers, before all of them and alone, and infinities; sizes whose product wraps are refused. An image pass's indexer keys and queries rotated to their `(t, h, w)` against `apply_imrope`, a text row bit for bit against the query kernel's own rotation; the MTP block's input against `mtp_input` | a device |
| `llmcuda-engine/tests/moe_quant_formats_differential.rs` | IQ4_XS expert stacks, and every community format at two to four tokens through the entry the forward uses — which for Q4_K, Q5_K and IQ4_XS is the narrow pass's own fp32 kernels (`kernels::moe_kq`), with the `*_community` kernels they replaced there kept under a forced run; those at one trip of their loop, at half of one and at one and a half. The same formats' tensor-core kernels, eleven gate/down pairs at five shapes, to the tolerance the tuned Q6_K/Q8_0 path passes through the same harness. Every compared pass runs after one of infinities, which leaves no finite number in the scratch, so that a pair's row left unwritten, or a dead one read, is not a plausible number. So do tokens whose router logits have no softmax — a NaN, a `+inf`, nothing but `-inf` — at every width, routed as the reference routes them; and the table a narrow pass lays from ids no router leaves, repeated or out of range, stays in its blocks | a device |
| `llmcuda-engine/tests/qwen4_forward.rs` | The device forward against the reference at every named intermediate of every layer, and against llama.cpp at the logits; the prompt one position at a time and in two pieces; then all of it again with the indexer narrowed to two blocks, so a 19-token prompt reads sparsely | a device, the model and its capture |
| `llmcuda-engine/tests/qwen4_long.rs` | A 2,994-token prompt, 943 of whose positions choose their blocks, against llama.cpp's logits and per-position hidden states, in two cuts: serving's (wide pieces through one 2,048-row pass) and exact passes of 512 rows and narrower. A piece through two wide passes of different widths, bit for bit, and against the pass built for its own length — not the same to the bit, and held to being as close to llama.cpp. Ignored, for the two hours of CPU its reference takes the first time (kept beside the capture after): the device with int8 projections off against the CPU reference at every position — tight before the first near-tie in expert routing, as close over the sparse positions as over the dense ones, and at the logits. Three more ignored tests are diagnostics: two cuts of a prefix tap by tap, where the device first leaves the reference with the router's margin there, and where a piece through a wider pass first leaves the pass of its own width | a device, the model and a long capture |
| `llmcuda-engine/tests/qwen4_serve.rs` | Requests through `Engine`: prefill, first token, decode steps that advance their sequences together as rows of one pass, completion, and the same tokens alone as in company; `LLMCUDA_QWEN4_ENGRAM=host` runs it with the table in host memory. Through `Worker`, with a scheduler that slices prefill at the retention interval: a prompt that begins as an ended sequence did resumes from a checkpoint, from a snapshot in the shared arena, and from a checkpoint on the card, — mid-prompt, and one taken while decoding — and generates the tokens a cold prefill of it does; with `draft-mtp` two requests emit the tokens plain decoding emits, in fewer steps; and with the projector (`LLMCUDA_QWEN4_MMPROJ`, or `mmproj-F16.gguf` a directory above the model) two different images at the end of a prompt each change what is generated, from each other and from the text alone | a device, the model and its capture; the MTP block for the drafting case, the projector for the image case |
| `llmcuda-engine/tests/qwen4_share.rs` | Two workers on one card, which share nothing on it: a conversation whose card is full goes on on the other from a snapshot with the tokens a cold prefill generates and a sooner first one, with and without the MTP block drafting, and then resumes there in place; four conversations over three turns each return to the worker that has them. Not what two cards would show of speed | a device with room for two copies of the model |
| `llmcuda-engine/tests/qwen4_pieces.rs` | A prompt read in nine pieces, in two and in one, asking for the logits of the last alone against asking every piece for them: the same logits and the same bits in the steps after, and with the MTP block live the same drafts. And what a pass says it has to read after a piece, a window, a batched step and a run that failed: the last run's logits or none | a device and the model; its MTP block for the drafts |
| `llmcuda-engine` `a_head_projection_with_no_fp16_form_leaves_the_block_the_same_residual` | The same of a file whose head mixer projects from a format with no fp16 form (its down projection made Q4_0 in the test): every float the sequence carries and the MTP block's caches, bit for bit, after pieces that ran the head and pieces that did not | a device and the model with its MTP block |
| `llmcuda-engine/tests/qwen4_mtp.rs` | The MTP block's plumbing on the CUDA forward: a window of four is the pass of four with every row's logits, its rows the steps' to the rounding the two differ by; the block drafts the same after a window and catch-up as after steps; a draft chain leaves the sequence as it found it | a device and the model with its MTP block |
| `llmcuda-server` `qwen4_tokenizer_matches_llama_cpp` | The `qwen4` pre-tokenizer against `llama-tokenize` ids | the model |

`LLMCUDA_QWEN4_MODEL` is the first shard. `LLMCUDA_QWEN4_GOLDEN` (default
`.golden/qwen4-q4km-golden.bin`) and `LLMCUDA_QWEN4_LONG_GOLDEN` (default
`.golden/qwen4-q4km-long-golden.bin`) are captures made with
`tools/oracle/capture` built against a llama.cpp that knows the architecture
(`59b716523` or later); the long one needs only `result_norm`, whose every
position the tool keeps as `h_nextn`, and a prompt of more than 2,051 tokens.
`LLMCUDA_CAPTURE_NGL=0` captures on the CPU backend.

What these gates do not say: llama.cpp quantizes activations to int8 in its
quantized matmuls, so agreement with it is a cosine near 0.998 on a short
prompt and 0.99 on a long one, never tight. The tight comparison is device
against reference, and at depth that is tight only until an expert is chosen
on a near-tie — on the long capture, after 34 positions — and near 0.998
from there, the same over sparse positions as dense. The reference against
llama.cpp at that depth is 0.990 at the logits, so most of the device's
distance from llama.cpp there is llama.cpp's.

## The sliding-window architecture (`muse-glimmer`)

Muse Glimmer has kernels of its own (`llmcuda_cuda::kernels::muse`), a CPU
reference for each (`llmcuda_kernels::muse`), and a forward checked against
llama.cpp layer by layer.

| Test | What it asserts | Needs |
| --- | --- | --- |
| `llmcuda-kernels` `muse` unit tests, and `quant`'s `the_staged_q4_k_fma_rounds_once` | The reference's NORM rotation (adjacent pairs, norms kept, scores that depend on distance alone), its window, and the logit cap; the 22-bit planes (each activation within its block's step), and their product (the tensor-core product's reference) against the dequantized product, to rounding; the binary16 fused multiply-add the Q4_K staging reference rounds with, once, against the nearest binary16 over 200,000 operand sets of every binade | nothing |
| `llmcuda-model/tests/real_muse_config.rs` | The file's geometry, sliding pattern, epsilons, logit scale and cap, and every tensor at the shape the configuration predicts | the model |
| `llmcuda-engine/tests/muse_kernels_differential.rs` | Every kernel against its reference: the embedding gather and norm, and the gather as the table has it, bit for bit; the norms and the sandwich residual; head norms with the rotation and the cache append — on a linear cache, a ring that wraps, and at position 600,123, where fp32 angles would have lost the phase; SwiGLU, the logit cap and the argmax; the decode GEMV at one to eight rows (max-abs within 2e-5 of the output's scale, row 0's bits the same at every width), including a block of zeros and one outlier block, and in IQ4_XS a matrix of 544 blocks, which one row takes in a launch of its own; that SwiGLU and the attention combine leave exactly the planes `quantize` makes of their fp32 output; a Q4_K matrix in binary16 for the library GEMM, every weight's bits the reference's (`quant::half_row_q4_k`), whole and in halves, over quantizer output and raw bytes whose scales and minima take every value; prefill attention on linear and ring caches, with and without a window; decode attention from 1 to 547 splits a row, against the reference and bit for bit alone against in a batch; a drafter's candidates, a row's largest values picked in parts and merged, against `dflash2::top_k` in order, ties across parts and -inf included; the integer tensor-core product against `muse::q4k_planes_product` bit for bit at widths 1 to 16, on matrices whose rows end inside a block of four warps and on one of 8,200 rows that ends inside the block of eight a wide matrix takes past four rows | a device |
| `llmcuda-engine/tests/muse_forward.rs` | The device forward against a llama.cpp capture at every layer's output (cosine at least 0.9995) and the logits (0.9999, the same argmax); a prompt in three pieces and its last four tokens as decode steps against one pass; three sequences at different depths decoding together against each alone, bit for bit; a 700-row piece through the library GEMM against the same piece through `hgemm` at five layers and the logits (0.99999, the same argmax); matrices kept in binary16 in no room, a little and a lot, the logits after 2,800 tokens and a step the same bits; a row of logits in page-locked memory the pass's bits, and one it did not leave refused | a device, the model and its capture |
| `llmcuda-engine/tests/muse_dflash2.rs` | The verify pass a drafted step is checked by: rows of 1, 2, 5 and 8 tokens against decode steps at those positions past the rings' wrap, every row's logits the same bits, and the steps after a window of eight whose last five were taken back the steps after the three kept; a prompt in eight cuts whose unread pieces stop at the last layer's caches against the same with every piece whole, tapped for the drafter and not: the last piece's logits, three steps' after it and the block drafted, bit for bit; served through `Engine`, greedy, with the DFlash2 drafter and without: the capture prompt's 64 tokens, and 256 after a 4,000-token prompt in 64-row passes — whose drafter context starts at the prompt's last window, slides along its buffers and stops at the retention boundary at 4,096 — the same tokens in under three quarters of the steps; three requests at once with the drafter and without, the same tokens in fewer steps (they step together undrafted until one is left); the tensor-core verify pass, runs of 5, 3 and 8 rows of three sequences in one pass row for row the bits of one-row passes, and so the next rows after one run is taken back; batched drafting's tokens for three requests together the same as each alone | a device, the model; the drafter and the capture for the served tests |
| `llmcuda-engine/tests/muse_serve.rs` | Requests through `Engine`: two copies of the capture prompt and a stranger served together — the first token llama.cpp's argmax, the copies alike, each the same alone as in company; a prompt that shares 2,100 tokens with a longer one resumes at the checkpoint that one left at 2,048 and generates a cold prefill's tokens bit for bit, with the checkpoints in host memory, on the card and in both; a conversation's next turn resumes in place and goes on as the first sequence did. On a card as full as a server leaves it, a prompt of most of the context that there is no room for, with all gone that is kept in binary16, is refused and costs nothing of that; one of 900,000 tokens and two beside it are served, and then one that resumes it. A picture in such a prompt, on a card where its rows alone would be had of what is kept, is refused and costs none of it either, and then the picture in a short prompt is served in that room | a device, the model; its capture for the first |
| `llmcuda-server` `muse_template_renders_tools_a_call_and_its_named_result`, `an_atem_call_is_typed_by_its_schema` | The file's template through the server's Jinja with tools, an assistant tool call and its result; an ATEM call parsed into arguments typed by the tool's schema | the model (the first), nothing (the second) |

`LLMCUDA_MUSE_MODEL` overrides the model path; the capture is
`.golden/muse-golden.bin`, made with `tools/oracle/capture` against a
llama.cpp that knows the architecture (`79513e8` or later) — the command is
at the top of `muse_forward.rs`.

What these gates do not say: llama.cpp quantizes activations to int8 in its
quantized matmuls and the engine's prefill rounds them to fp16, so the
layer outputs agree at a cosine near 0.99999, not to the bit. The decode
step is not compared with llama.cpp directly; it is compared with the
engine's own prefill, which is. The capture is 19 tokens, so the
llama.cpp comparison runs `hgemm` only; the library route is held to
`hgemm`, not to llama.cpp. The chat format through a live HTTP server
was tried by hand, not checked by a test: reasoning comes back apart from
the answer, and a tool call came back as `tool_calls` with its arguments
typed, then its result fed back was answered from — one weather tool,
greedy.

## The latent-attention architecture (`hy_v4_flash`)

Hy4.1-flash's attention kernels, ahead of its forward. The references are
`llmcuda_kernels::hy4`; the differential tests live beside the kernels, in
`llmcuda-cuda/tests/hy4_differential.rs`.

| Test | What it asserts | Needs |
| --- | --- | --- |
| `llmcuda-kernels` `hy4` unit tests | The reference against what defines it: which rotary pair takes which position component; the absorbed query's scores equal to the decompressed keys'; a sink takes weight and gives nothing; a pool of equal gates is its values' mean; ties to the earlier pool; which positions each layer kind reads, by changing one and seeing whether the output moves | nothing |
| `hy4_differential` (`a_window_layer_*`, `a_sparse_layer_*`) | A whole layer, from its projections' outputs to its output gate's input, at 1 to 512 rows, 16, 32 and 64 heads, lengths either side of 512, 2,048 and 2,052, every start modulo 4, two turns of a ring, and an image in the sequence. Two gates: over the cache rows and queries as the device rounds them, worst 8 and typical 0.6 half ulps of binary16; and against fp32 throughout, 48 and 3. Unwritten cache bytes are NaN | a device |
| `hy4_differential` (`runs::*`) | A window layer's runs of 448 rows or more, whose keys and values are taken out of the latent: against the reference that does the same (`attend_unfolded`) typical 0.6, and worst 8 where the error of an element larger than the rms is divided by how many times larger it is, since a row of one key is that key's rounded value; against fp32 as every layer. 16, 32 and 64 heads, both cache formats, rows with fewer keys than a window, blocks cut anywhere, a ring gone round. A pass of thirteen sequences, nine of them long: each long run has the bits it has alone, but for the ninth, which is read as a short one | a device |
| `hy4_differential` (`the_output_gate_*`) | A layer given its output gate against the same pass without, in fp32, binary16 and both, in one row, three, 40 and 450 | a device |
| `hy4_differential` (`selection::*`) | The picks are exactly the best 511 of the device's own scores, ascending, ties to the earlier, at 512 to 262,143 pools, whole and in slices; against the reference's scores a pool is exchanged only for one within two half ulps; thousands of equal scores, and three hundred over an ocean of equals; a long row whose sample misleads its floor both ways; a long run's rows, looked for in int8, where the heads all point one way, one element dwarfs the rest, thousands of pools lie closer together than int8 can tell, or all have one key; a decode step, which chooses in the launch its layer begins with, picks the same at 513 to 262,140 pools in one row to eight | a device |
| `llmcuda-cuda` `kernels::hy4` (`a_decode_steps_blocks_*`) | The kernels of a pass of up to eight rows hold no more than half a multiprocessor's registers a block and 24 KiB of its shared memory, so that another kernel's blocks fit beside them | a device |
| `hy4_differential` (`cache_rows_*`, `pool_keys_*`) | A cache row in either format is the reference's to half a step; a pool's key has the same bits however its members were cut into passes | a device |
| `hy4_differential` (`a_narrow_row_*`, `a_sequence_that_went_back_*`, `a_run_of_the_heads_*`) | Equality: a row alone and beside other sequences' rows; a sequence that drafted sixteen wrong rows and went back, and one that never did; each card's run of the heads and that run of the whole | a device |
| `hy4_differential` (`the_gate_catches_*`) | The control: keys one position late, one key of 512 lost, and no sink each fail the looser gate | a device |
| `hy4_differential` (`real::*`) | Layers 0 and 2 of the real file, over embedding rows through the layer's own norm and projections, in both cache formats | a device and the model; SKIPS without them |

`LLMCUDA_HY4_MODEL` names the file's first shard (default:
`models/Hy4.1-flash-GGUF/Hy4.1-flash-IQ3_S-00001-of-00002.gguf`).

## Hy4.1-flash's trunk and forward

| Test | What it asserts | Needs |
| --- | --- | --- |
| `llmcuda-engine` `hy4_trunk_differential` | What is between attention and the experts against `llmcuda_kernels::hy4`, at the model's widths: several Q8_0 matrices of one input in a launch, whole or cut for a card, a row's bits the same in any batch up to eight; a launch that makes its own input, bit for bit the input made before it; binary16 products each rounded once; the router; a turn between two blocks, its sum over the cards inside it included; the n-gram embedding; the experts picked, in the reference's order; the likeliest token, first of equals | a device, two for the sums |
| `llmcuda-cuda` `comm` | The exchanges between cards, over their link and through the host, two to four ranks: sums of every width in fp32 and binary16, alone, inside another kernel, and by runs that copy engines carry, those of three ranks at most where all are on one card | two devices |
| `llmcuda-engine` `hy4_forward` | The whole forward, below | two devices, the model and the captures; SKIPS without them |
| `llmcuda-model` `real_hy4_config` | The configuration read from the file | the model's first shard |

`hy4_forward` runs under a layer split, or a tensor split with
`LLMCUDA_HY4_SPLIT=tensor`; run both. Against llama.cpp's captures
([ORACLE.md](ORACLE.md#hy41-flash)) every layer's streams, norms, attention
and n-gram output are compared, over a prompt of 19 tokens and one of 3,371,
past the sparse layers' budget: cosine 0.9998 over the first five layers and
0.99 at any depth and of the logits. The second is loose because the number
is: in one build the short prompt's logits come to 0.9947 to 0.9983 by how the
prompt is cut into passes, an expert changing on a near tie somewhere. The
winner of the last 259 positions is llama.cpp's, unless the two are nearly
tied: what one row puts between the two tokens and what the other does add up
to less than 1.0. In the builds so far 246 to 250 were alike, and the others
at most 0.62 apart. The rest is equality of bits: a decoded row alone, beside
another sequence, from a checkpoint, and with drafts behind it, right or
wrong; passes given out before the last are done; both cards' streams under a
tensor split.

A look at the output is part of the test: a missing capture prints `SKIPPED`
and the test then passes.

None of this says what a faster kernel costs in quality, since the bounds
allow what rounding does. The `hy4_quality` binary measures that: 16,384
tokens of a text, of which the last 256 of every 2,048 are read eight at a
time and compared as distributions with a reference run. A run of the same
build is 0.000 from its reference at every position.

## Video

| Test | What it asserts | Needs |
| --- | --- | --- |
| `llmcuda-server` `http::media` tests | What may be fetched: every special-purpose range refused, in IPv4 and IPv6 and however an address is spelled, with nothing asked of a server on loopback; redirects checked like the first URL. `/v1/files` through the router: listed, named, deleted, refused where no request could use it. What is staged goes with its last holder, and a killed server's directory with the next start | nothing |
| `llmcuda-server` `http::video` tests | The sampled frames are those of a plain decode, byte for byte; a playlist and a `concat` script are no clips | `ffmpeg` and `ffprobe` on `PATH`; two of them SKIP without |
| `llmcuda-server` `a_clip_becomes_what_llama_cpp_makes_of_it` | Whole clips on the Qwen tower: the prompt token for token, each pair's grid and what it moves the text after it by, and the pixels to the bit | the captures ([ORACLE.md](ORACLE.md#video-on-the-qwen-tower)) in `LLMCUDA_QWEN_VIDEO_GOLDEN_DIR`, `LLMCUDA_QWEN4_MODEL`, and the tools; SKIPS without them |
| `llmcuda-kernels` `vision::video` unit tests | Sampling, sizes and stamps by hand | nothing |
| `llmcuda-kernels` `vision_golden` (`*_a_pair_of_frames_*`) | The reference's rows of a pair against llama.cpp's | the captures and `LLMCUDA_MMPROJ`; SKIPS without them |
| `llmcuda-engine` `vision_differential` (`a_pair_of_frames_*`) | The device's rows of a pair: against the reference at a small geometry, an image before and after it included, and against llama.cpp's on the published projector | a device; for the second the captures and `LLMCUDA_MMPROJ` |

`muse-glimmer`'s pairs of frames are in its own encoder's tests,
`muse_vision_golden` and `muse_vision`.

## Hy4.1-flash's images

| Test | What it asserts | Needs |
| --- | --- | --- |
| `llmcuda-model` `hy4_vision` unit tests | The projector's metadata and all of its tensors, an image's tokens by its size, bounds that no size gets past | nothing, and the projector for the published file's |
| `llmcuda-kernels` `hy4_vision` unit tests | Sizes, the position grid, the activation, the newline rows | nothing |
| `llmcuda-kernels` `hy4_vision_golden` | The reference against llama.cpp on the same images: the grid of a sweep of sizes, exactly; the resized and normalized patches, bit for bit; with llama.cpp's activation, the embedding, every block and the projector on llama.cpp's own input to each | `LLMCUDA_HY4_VISION_GOLDEN_DIR` and `LLMCUDA_HY4_MMPROJ`; SKIPS without them |
| `llmcuda-engine` `hy4_trunk_differential` (`an_image_s_rows_*`, `a_tower_s_rows_*`) | Rows put over the embeddings they stand for and nothing beside them; the projector's norm | a device |
| `llmcuda-engine` `hy4_vision` | The tower on a device against the reference, on images of three shapes | a device and the projector; SKIPS without them |
| `llmcuda-engine` `hy_v4_flash::images` unit tests | The publisher's positions worked out by hand; what a pass that cuts an image reads of it | nothing |
| `llmcuda-server` `a_hy4_image_has_a_column_of_newlines` | The prompt has as many placeholders as the image has rows | nothing |
| `llmcuda-engine` `hy4_serve` | With the texts [below](#hy41-flashs-drafter-dfly21), prompts with images: drafted as plain; another picture under the same tokens is not resumed; a second turn with a second picture resumes the first; on from a checkpoint inside a picture | as below, and the projector |

llama.cpp's capture is made by `tools/oracle/capture_hy4_vision.cpp`, from the
projector with its matrices widened to F32 (`tools/oracle/widen_gguf.cpp`).
llama.cpp rounds the input of a Q8_0 product to eight bits, and that alone is
1e-4 of cosine a block; on the widened file the blocks agree to 2.3e-6 of the
largest value and the projector, whose convolution llama.cpp does in binary16,
to 4.1e-3. The commands are in the test's module documentation.

**No reference that runs here has the publisher's activation, window and
n-grams with images**, so the whole model on an image is compared with nothing:
its parts are, and its answers were read.

## Hy4.1-flash's drafter (DFly2.1)

| Test | What it asserts | Needs |
| --- | --- | --- |
| `llmcuda-model` `dfly` unit tests | The released drafter's metadata is read; one value away from it, each of eleven others is refused | nothing |
| `llmcuda-kernels` `hy4::dfly` unit tests | A shorter block is the beginning of a longer one, bits included; the target's state is added to three rows, each by its own gate; a token depends on the one before it | nothing |
| `llmcuda-kernels` `dfly_golden` | The reference, on the converted GGUF, against `tools/oracle/dfly.py`: the publisher's safetensors in fp64, written from vLLM's code, over a synthetic target. In bf16 every stage to 4e-6 of its peak and every token; in Q8_0 to 5e-2 | `LLMCUDA_DFLY_GOLDEN_DIR` and `LLMCUDA_HY4_DRAFTER`; SKIPS without them |
| `llmcuda-cuda` `hy4_dfly_differential` | The drafter's own kernels over random weights: a block's attention at ten cuts of the target's history, 32 and 16 heads, both cache formats, NaN in what a draft must not see; the rows between products; seven tokens chosen one after another, over the whole vocabulary and over two halves | a device |
| `llmcuda-engine` `hy4_dfly` | A whole draft with the published weights over a random target of the model's sizes: every token the reference's, shorter blocks the beginning of the longest to the bit; on one card, on two alike, and shared by two. `--ignored` times it | a device, two for the shared halves, and `LLMCUDA_HY4_DRAFTER` in Q8_0; SKIPS without them |

| `llmcuda-engine` `hy4_serve` | A drafted text is the plain one, greedy and drawn, with images and without, after a resume, after going back, and over the position of a checkpoint, in fewer steps. One engine has both: a request drafts when it is served alone, and does not beside another. Both go on from a sequence that a request before them left, so that they read the prompt in the same passes; wide ones round otherwise than narrow ones | two devices, the model, the drafter and the projector; SKIPS without them |

The drafter's GGUF is made by `tools/convert/hy4_dfly.py`. How often a draft
is kept is not a test's to say: `bench_hy4_dfly` measures it.

## The low-bit routed experts (`moe_low`)

The kernels are in `llmcuda-cuda` and so are their tests, which take the
references and the GGUF reader as dev-dependencies.

| Test | Holds |
| --- | --- |
| `llmcuda-cuda/tests/moe_low_host.rs` | the codebooks to the ported tables, a packed tile to the file's bits, each in a place of its own, a share of the width to a file of its weights alone; no device |
| `llmcuda-cuda/tests/moe_low_differential.rs` | every format under both activations at 1 to 2,048 rows, the shipped mixes, both models' widths, shares summed to the whole, and a row's bits to its bits in any batch, whoever shares none, some or all of its experts and wherever it stands, over random bytes |
| `llmcuda-cuda/tests/moe_low_real.rs` | one layer of each mix Hy4.1-flash IQ3_S has, on forty experts' own weights (`LLMCUDA_HY41_MODEL`, and `LLMCUDA_HY41_LAYER` for one layer; skips without the file) |

Bounds are parts of the output's peak: 3e-6 to 16 rows, 2e-3 past them,
where weights, input and activations are binary16. The first is what fp32
summation costs: over six inputs at the model's widths the kernels were
5.5e-6 from the fp64 sums where the scalar fp32 loop was 9.5e-6. The
controls: IQ4_XS and Q4_K through `moe`'s kernels as well, and a reference
with one scale nibble, one sign byte or one expert id wrong, which the
gates must refuse.

## The latent-expert hybrid (`nemochonk`)

| Test | What it asserts | Needs |
| --- | --- | --- |
| `llmcuda-model` `nemochonk_config` | The configuration, read from metadata and from the file: the layer lists, the widths, what is refused | the model, for the second |
| `llmcuda-cuda` `comm`, `a_link_carries_each_message_whole_and_in_order` | What a card leaves for the next: six messages, each written over behind its send, to a receiver that is behind on a queue of its own, from card to card and by way of the host | a device; two for a path between cards |
| `llmcuda-kernels` `quant` unit tests, `llmcuda-cuda` `moe_low_host`, `moe_low_differential` | MXFP4, the MTP block's experts, and Q6_K, some of a `Q4_K_M` file's, as every other format of `moe_low`: each of the sixteen codes by hand, the packed records unpacked again, narrow and wide passes against the reference | a device, for the last |
| `llmcuda-kernels` `nemochonk` unit tests | The reference's parts: the mix of the streams, the activation's bound, the layer norm, a router whose bias picks and does not weigh, one step of the delta rule by hand and three of them, the indexer's score and pick | nothing |
| `llmcuda-engine` `nemochonk_reference` | The CPU reference on the file's weights against llama.cpp's capture, each layer from llama.cpp's own input, and running free. CPU alone, and minutes: it reads the whole file | the model and the short capture |
| `llmcuda-engine` `nemochonk_products_differential`, `low_bit_gemm_differential` | The products over the codebook formats, Q6_K, Q4_K, IQ4_XS, Q8_0, bf16 and fp32, narrow and wide, against exact ones, at an odd count of superblocks too; a matrix in binary16 for the library is its values rounded once; a stack of matrices in one launch has each one's own bits, and on either kernel for Q8_0 and floats a row's among one to six are those it has alone; a matrix of fewer rows than a tile is not mixed with what lies behind it | a device |
| `llmcuda-cuda` `comm`, `one_thread_drives_both_ends_of_a_pair`, `a_pair_that_lost_an_end_starts_over`, `messages_have_numbers_of_their_own_each_way` | Two cards that one thread drives: sums and gathers of either end are the host's to the bit, an end whose other half never comes is let go and the pair goes on, and messages are numbered apart each way | a device; two for a path between cards |
| `llmcuda-engine` `nemochonk_between_differential` | What two cards do of one narrow pass, to the bits of one card's: a stack of matrices in two parts, of Q4_K and Q6_K or all of Q8_0, a step of the streams whose input is a message or a sum of two parts, and the norm of such a sum; from card to card and by way of the host, 1 to 6 rows. A product and the step that takes it in one launch, to the bits of the two one after the other, with the routed experts' part made meanwhile, there before or not at all. What a row picks when each card looks through half of the positions is what one card picks from all of them, and what the row picks alone: scores that are spread, all zero or mostly equal, and samples that mislead the floor either way. The tests take turns at the cards, for a kernel of one that waits for the other card keeps every other test off both (`llmcuda_cuda::comm`) | a device; two for a path between cards |
| `llmcuda-engine` `nemochonk_rows_differential` | What is between the products; a narrow recurrent pass of 65 rows cut into 1, 4, 1, 3, 2, 30 and 24 is the same bits; a wide one of 1 to 4,000 rows, whole and cut across its chunks, within 1.5e-3 of the reference's largest value and 5e-7 of its direction, and so with a state that is forgotten at once or never, rates of one, next to nothing and nothing, no key at some steps or at any, values and a state of 1e-30 to 1e30, a difference between them that binary16 does not hold, a state and values of up to 1e30 that are forgotten at any place in a chunk, wholly or not, and what is behind them held to its own size; a value of up to 3e38 at the rate of nothing, or of next to nothing, beside a small step, what is read before a step to 1e30, many small steps along one key, steps at rates from 2e-9 on at every one of 2,048 tokens, by themselves and beside ordinary ones, and chunks of which each would take the bound of the state further from it, each against what it is on paper too; a pass of 2,048 tokens that takes the bound to 40,000 times the state; a step to a large value along no key or next to none, which hides none beside it; values over sixteen powers of ten beside each other, with rates and decays as far apart, and keys from 1 to 1e-6 and none at all, where what each token reads is within 1e-3 of what the state can be at it; a state that doubles with every token, of which no step takes anything back, for more is not promised; with one key at every step its state is within 6e-3 and 5e-6; its norm is that of the output it had; wide and narrow passes resume each other; a pass that does not fit, wide or narrow, or keeps rows where no `float4` can begin, is refused before its history moves; the router's picks among ties, side by side and on a slope, 1 to 32 of them; what a narrow pass keeps of its state after each row, of one sequence and of several at once, to the bits of a pass that ends there; rows of two to six sequences in one narrow pass against the reference, and to the bits each sequence has without the others; a draft's inputs and its certainty | a device |
| `llmcuda-engine` `nemochonk_attention_differential` | The indexer's norm; the positions it picks, on scores that are spread, close together, few and all zero, in tiles and in one; a q8_0 cache's bytes; attention over a binary16 and a q8_0 cache, within 6e-4, and each row of a narrow pass to the bits it has alone. Rows of two to six sequences, within the budget and past it, over both caches: what each writes to its own and nothing beside it, its picks and its output against the reference, and to the bits it has alone | a device |
| `llmcuda-engine` `nemochonk_forward` | Below | a device, the model and both captures |
| `llmcuda-engine` `nemochonk_split` | The model's first ten layers and its head on one card, and divided over two before layer 3 and before layer 7: the logits of a prompt past the budget, of rows verified and taken back, after a restored checkpoint, of two sequences together and of three with drafts right and wrong are the same bits, and so is what the MTP block drafts, for three at once too, with narrow passes shared by the cards and not. With half of each of the whole model's layers on each card, the same rows are a layer split's by their direction, and the same bits when a pass is run again and whoever makes the head's last rows. A pass of 301 to 2,048 rows that those cards divide does with them what one whose streams both have does: each of ten layers over the same streams, to the bit where it has no experts and within 1e-3 of the largest value where it has, and the logits of a prompt and of the rows after it. Passes as wide as there is room for, of 1,023 rows, 1,087 and 1,086, are what two shorter ones over their rows make, each of the ten layers within the same 1e-3. Matrices kept in binary16 that make way behind two passes nobody has waited for, some of one card's, some of the other's and then all, leave a prompt's logits the same bits in either split, and the cards have that memory again. They go for a sequence that either card will have room for then, 16 MiB to spare, and which can be made; where it will be 16 MiB short all of them stay, on both. What a sequence takes of each card is what the server's plan has for it, and on one card what the two have together. None is kept for passes under 512 rows | two devices, the model; the MTP block for the drafts |
| `llmcuda-engine` `nemochonk_mtp` | The MTP block against the CPU reference on the capture's tokens. Drafts right and wrong verified, kept and taken back from 40, 1,000 and 2,000 tokens on: every row has the bits it has without them. Five sequences from 40 to 2,100 tokens that join, pause and end, up to four to a pass, in both cache formats: every row has the logits it has alone, to the bit, and what is drafted after the last is the same. Two sequences drafted for and verified in one pass, drafts right and wrong: the drafts and the logits each has alone, to the bit. A checkpoint drafts what the sequence it was taken of does. After a prompt that the block reads for its caches alone it drafts what it does after one it is taken through, as sure to the bit. Of three tokens drafted at each place of a text, how many are the text's | a device, the model and its MTP block; the long capture |
| `llmcuda-engine` `nemochonk_serve` | Through `Engine`: two requests together say what each says alone, and so do five that come and go, greedy and drawn, one that reaches the budget and a retention boundary as it decodes, one past them, one of two pictures, a fifth beside a full pass, and one that drafts before the others are there and after they have gone; a prompt that shares 2,100 tokens with a longer one resumes at 2,048 and says what a cold one does; a next turn resumes in place. With pictures of one colour each and a question for the colours: cold, resumed past the first picture, with the second or the first exchanged, and beside a text, the tokens are the same, and an exchanged picture is never resumed past. With the MTP block it is all done again with drafts, and what is said greedily and drawn from a seed, alone and in company, of texts and of pictures, is what was said without, in fewer steps, and so it is of two and of three texts that draft in one pass. The five again with q8_0 caches. On cards left as full as a server leaves them, over two in either split: a prompt of most of the context, with next to nothing free on one of the cards or the other, is refused and costs none of the weights kept in binary16 on either; a request with 2.5 GiB of caches more than its share and two beside it are served, and then one that is seen to resume it at a checkpoint, beside another longer than its share; requests of a share each take nothing of the weights kept in binary16, until something else on the cards has taken a slot's room; and a picture is encoded on demand with 256 MiB free | a device, the model; the projector for the pictures, the MTP block for the drafts |
| `llmcuda-model` `pixtral_vision` unit tests | The projector's configuration and its tensors, from the published file | the projector |
| `llmcuda-kernels` `pixtral_vision` unit tests, `pixtral_vision_golden` | The CPU reference of the image tower against llama.cpp's capture: the tokens of 104 image sizes, the preprocessed pixels to the bit, every node of a block fed llama.cpp's own input, and the tower whole. CPU alone, and minutes | the projector and its captures |
| `llmcuda-engine` `nemochonk_vision` | The tower on the device: Q8_0 to binary16 exactly, the rotary, the residual after 0 to 30 blocks and the output rows against the reference (`1 - cosine` 1e-4 and 1e-3; the build that added it had 8.2e-6 and 2.5e-4 at worst), against llama.cpp's captures (5e-4; it had 8.5e-5 at worst), and on demand to the resident tower's bits; by halves on two cards against the reference and against one card's rows | a device, the projector; for the halves two devices; for one, the captures |

`nemochonk_forward` runs each of layers 1 to 39 from llama.cpp's own input
(cosine at least 0.999; the build that added it had 0.99994 or better) and the
short prompt whole, a token at a time and three at a time: the same argmax,
logits at 0.99995, and the last two the same bits. On the 2,600-token prompt
three attention layers list 99.997% of llama.cpp's positions, and over every
position the mean cost of the next token is held to 0.02 of llama.cpp's
(1.85653 against 1.85936; 1.85688 with a q8_0 cache) and the likeliest token
to 95% (2,542 and 2,550 of 2,600). llama.cpp rounds activations to eight bits
for the quantized products and the engine does not, so a near tie can go the
other way.

On the `Q4_K_M` file over two cards, against llama.cpp over the same two: each
layer from llama.cpp's input at 0.99995 or better, the short prompt's logits at
0.99967 with the same argmax, on the 3,231-token prompt a mean cost of 2.03252
against 2.03265 (2.03353 with a q8_0 cache) and the same likeliest token at
3,143 (3,134) of 3,231. There `nemochonk_mtp` cannot run, for it loads the
model on one card: `nemochonk_split`, which loads ten layers of it, and
`nemochonk_serve` are what tests the drafts.

Split by tensor over the same two: each layer at 0.99995 or better, a mean cost
of 2.03375 (2.03199 with a q8_0 cache) and the same likeliest token at 3,136
(3,132) of 3,231.

On the `MXFP4_MOE` file, split by tensor, against llama.cpp over the same two
cards: each layer at 0.99995 or better, the short prompt's logits at 0.99988
with the same argmax, on the same 3,231 tokens a mean cost of 2.00268 against
2.00234 (2.00219 with a q8_0 cache) and the same likeliest token at 3,146
(3,150). By layer: 2.00358 (2.00384) and 3,144 (3,132). `nemochonk_split` and
`nemochonk_serve` pass on it, with pictures and drafts.

`nemochonk_forward` and `nemochonk_serve` run a model that one card does not
hold over as many as do, split by layer; `LLMCUDA_NEMOCHONK_CARDS` sets how
many, and `LLMCUDA_NEMOCHONK_SPLIT=tensor` has two of them take half of every
layer instead. `LLMCUDA_NEMOCHONK_MODEL`, `LLMCUDA_NEMOCHONK_GOLDEN` and
`LLMCUDA_NEMOCHONK_LONG_GOLDEN` name the files, by absolute paths
([ORACLE.md](ORACLE.md#nemochonk-nano)), `LLMCUDA_NEMOCHONK_MTP` the MTP
block, and `LLMCUDA_NEMOCHONK_MMPROJ` and `LLMCUDA_PIXTRAL_GOLDEN_DIR` the
projector and its captures ([ORACLE.md](ORACLE.md#its-image-tower)). The
tokenizer's test compares ids with llama.cpp's over the documents of
`LLMCUDA_NEMOCHONK_CORPUS`.

## Hy4.1-flash's text

| Test | What it asserts | Needs |
| --- | --- | --- |
| `llmcuda-server` `tokenizer::hy_v4_tests` | The `hy_v4` pre-tokenizer cuts 86 texts where llama.cpp does, and 50,000 generated ones where the publisher's three splits do; 123 texts, 37 with special tokens in them, get llama.cpp's ids and decode to themselves; any corpus of texts beside llama.cpp's ids for it | nothing (the first two), the model (the third), and `LLMCUDA_HY4_TEXTS` with it (the last) |
| `llmcuda-server` `the_models_template_renders_as_in_llama_cpp` | 30 requests render to llama.cpp's prompts, byte for byte: turns, both efforts, reasoning kept and dropped, tools, calls with arguments of every type, results in and out of order, images | the model |
| `llmcuda-server` `http::jinja::arg_tags_tests`, `http::tests` | A stand-in template with the same constructs: the call syntax read off it, the efforts, verbatim text, ids; replies through each dialect's handler to its wire format, whole and streamed, 15 of them against what llama.cpp parses them to | nothing |
| `llmcuda-grammar` `machine::arg_tags_tests` | The tagged grammar against llama.cpp's own verdict on 41 texts, six of which it is meant to differ on | nothing |

`LLMCUDA_HY4_MODEL` is the first shard, of which only the metadata is read.
`LLMCUDA_HY4_TEXTS` names files of JSON strings, one a line, with
`X.llama.jsonl` beside `X.jsonl` holding `{"ids": [..]}` for each.

## Serving acceptance status

Stated plainly, because a gap you know about is manageable and one you assume
away is not.

What has passed on the three local RTX 8000s: `worker_smoke`, `engine_smoke`
and `cross_worker_restore`. The engine run serves nine sequences, balances
three onto each worker, and exercises a mixed two-decode/one-prefill step on
every card; the cross-worker restore emits exactly the same token ids as the
cold path. Nine simultaneous HTTP `/v1/completions` requests are served by one
server bound to all three cards, every response producing the same
continuation.

The HTTP surface itself is checked by hand against a live server, because the
engine below it needs a GPU and a 30 GiB model and so cannot be stood up in a
`cargo test`. What that check has covered, on one RTX 8000:

- All four generation endpoints, streaming and not, plus `/v1/models` and
  `/v1/messages/count_tokens`.
- API-key authentication: accepted via both header spellings, refused with
  each dialect's own `401` envelope, and open when no key is set.
- Every refusal in [API.md](API.md): `n > 1`, a forcing `tool_choice`, a
  late system message, an image content part, `previous_response_id`,
  malformed JSON.
- Sampling: `temperature: 0` still greedy and exact; equal seeds replaying
  byte-identical completions on chat and raw completions; different seeds
  diverging; out-of-range `temperature` refused.
- Tool calling in all three chat dialects, streaming and not: calls parsed
  with schema-typed arguments, `tool_calls` / `tool_use` / `function_call`
  wire shapes, and tool-result round-trips answered from the result.
- Three concurrent streams on one worker, each returning its own correct
  answer.
- Disconnect cancellation: a prompt that runs 42 s to `max_tokens` leaves the
  card idle within 3 s of the client vanishing.
- A 4000-token generation, which crosses a GDN retention boundary — the case
  that used to fail the whole scheduler step.
- **Prefix reuse through generated tokens, against a cold control.** A
  14-token prompt generated 2,600 tokens; a second request whose prompt was
  that prompt plus that output reused 2,048 tokens, none of which the first
  request's prompt could have named. The resumed continuation was compared
  against the identical request on a freshly started server that had never
  seen the text — byte-identical, which is the check that matters, because a
  chain naming the wrong prefix produces fluent output rather than an error.
  Four interleaved pairs on unique prompts put the saving at 2.1× on time to
  first token for a 2,621-token prompt, and every pair's resumed answer
  matched its cold arm.

Everything below the wire format is covered by the unit tests in
`crates/llmcuda-server/src/http/`: the ChatML rendering is pinned string by
string, and stop-sequence hold-back, header parsing, and constant-time key
comparison have their own tests.

What none of that covers: overload behaviour, and any of it under sustained
load rather than by hand.

The scheduler-driven path measures within 0.7% of the isolated kernel path, so
runtime plumbing is not where throughput goes. Serving numbers belong in
`BENCHMARKS.md`, not here.

## Running

```sh
cargo test --workspace --release -- --test-threads=1 # serialize GPU allocations
cargo test --release -p llmcuda-kernels                 # references and harness
cargo test --release -p llmcuda-kernels gdn             # the critical path
cargo run -p llmcuda-cuda --bin probe    # device gate and milestone-00 spike
cargo test --release -p llmcuda-hip                     # the HIP backend's conformance and kernel dialect
```

`cargo test --workspace` builds the default features, which are both
backends. The engine's own tests with one alone are run by name:

```sh
cargo test --release -p llmcuda-engine --no-default-features --features cuda
cargo test --release -p llmcuda-engine --no-default-features --features hip
```

The HIP tests skip, and say so, on a host with no HIP runtime, exactly as the
CUDA ones do with no CUDA driver. On a host with one vendor's card the other
vendor's device tests have checked nothing.

### Live llama.cpp parity

Use the same GGUF in both servers. The golden checks one short cold prompt;
`tools/serving/check_correctness.py` adds live known-answer checks, identical
raw prompts, Unicode, a long-context lookup, cache reuse in mixed concurrent
batches, and tool calls plus result replay in all three chat dialects. It also
checks each dialect's streaming tool response. Results go outside the repository:

```sh
python tools/serving/check_correctness.py \
  --candidate http://127.0.0.1:18080 --reference http://127.0.0.1:18081 \
  --output /tmp/llmcuda-quality.json
```

Start the candidate fresh for the first long prompt to be a cold control. The
harness asserts known answers and cache identity, and reports free-form greedy
text agreement separately. Different reduction/activation arithmetic can flip
near ties; equal seeds also do not imply identical sampled text because the RNGs
differ. This is an acceptance check, not a performance benchmark or proof of
equivalence on arbitrary prompts, models, or context lengths. It does not test
vision or execute real tools.

For another checkpoint such as Ornith 1.5, set `LLMCUDA_MODEL` for the live
template test and capture a separate numerical golden from that exact GGUF
using [the oracle procedure](ORACLE.md). Never pair Ornith weights with the
Qwen3.6 golden. Matching architecture and vocabulary do not establish equal
templates or numerical behavior; the Qwen3.6 thresholds must not be widened
just to clear another checkpoint. To localize an attention-layer failure,
extend the capture filter's `(3|39)` group with that layer. `attention_block`
keeps blocks 3 and 39 mandatory and checks every additional captured attention
block with the same gates, reporting numerical failures together so a
reference discrepancy does not hide a device-versus-CPU discrepancy.

Prefill partitioning is another source of numerical variation: a scheduler
grant can end inside a GDN chunk, so concurrent admission or a different token
budget can change a later greedy choice. This also occurs in the original
engine, independently of the prompt renderer and host sampler. Exact batched
decode agreement from an identical initial state does not establish identical
states after different prefill partitions. Keep the prompt and partitioning
fixed for an exact comparison; investigate changed continuations with numerical
oracles rather than assuming either corruption or harmlessness from the prose.

The prompt/tokenization oracle catches shared mistakes that comparing our two
renderers cannot. Start llama-server with `--jinja --no-prefill-assistant` and
the same model, then run (requires `curl`):

```sh
LLMCUDA_LLAMA_URL=http://127.0.0.1:18081 \
  cargo test --release -p llmcuda-server \
  the_model_template_matches_llama_cpp_when_requested -- --nocapture
```

It compares rendered bytes and token IDs for both thinking modes, tool loops,
parallel calls, omitted tool fields, and typed/Unicode arguments. Minijinja's
HTML-oriented JSON filter and scalar string spelling differ from minja's;
prompt filters must match the latter, including JSON separator spaces and
Python `True`/`None` in replayed arguments. `--no-prefill-assistant` aligns the
reference with this server's next-turn behavior: llama.cpp otherwise continues
a final assistant message automatically, while this server appends a new turn.

### A green run is not the same as a run

Three ways this suite reports success without having tested anything, all of
them found the hard way. They compound: a run can hit all three at once and
look identical to a clean one.

**A skipped test passes.** Tests that need a device, a model or a capture
print `SKIPPED: ...` and return `ok` — which is the right behaviour, since a
checkout without 30 GB of weights should not fail — but cargo captures stdout
for passing tests, so the message is invisible unless you pass `--nocapture`.
`forward_pass` reports **8 passed in 0.36 s** when it cannot find the golden,
and 0.36 s is the only visible sign that the workspace's most important gate
did not execute. **From a `git worktree` it never finds it**: `.golden/` is
in `.gitignore`, so the capture does not come along. Point it at the one in
the main checkout:

```sh
LLMCUDA_GOLDEN=/home/nixabe/llmcuda-rs/.golden/qwen36-golden.bin \
  cargo test --release -p llmcuda-engine --test forward_pass -- --nocapture
```

The real thing takes ~21 s and prints its cosine against llama.cpp's captured
logits. If it finished instantly, it did not run.

**A piped exit status is the pipe's.** `cargo test ... | grep ...` reports
grep's status, not cargo's, so a run killed by a signal or the OOM killer —
three workers and a 30 GB model make that ordinary here — exits zero as long
as the filter matched something earlier. Write the raw output to a file, take
cargo's own status as the verdict, and keep the filter as the summary you
read rather than the thing you believe.

**A truncated run looks like a short one.** Count what reported against what
exists: `cargo test --workspace --release --no-run` prints one `Executable`
line per test binary — 62 of them at the time of writing, against 36
`tests/*.rs` files, the rest being lib, bin and doc targets, and a full
`--workspace --release` run reports 70 `test result:` lines once the eight
doc-test targets are counted. Every one of those numbers grows when a test
file lands, so **count them rather than quoting these**; the previous pair had
drifted by two before anyone checked, and the sentence you are reading was
written saying 69 and corrected by the very run that verified it. A sweep that stops halfway is otherwise
indistinguishable from one that passed, because every target it did reach was
green.

### The widths a bench produces are not the widths that exist

Anything that picks a kernel, a tile or a launch config from the token count
has to be gated on `serving_speculative_identity` before anything else. The
benchmarks produce N=1, N=3 and prefill chunk widths; the scheduler produces
those **and a two-token verify step**, and width 2 is the only shape in this
workspace that no benchmark reaches.

The router's expert tile was swept at N=3, confirmed under interleaved pairs
at N=3, and checked for bit-identity at N=1 and N=3. It sized a launch for one
kernel's dynamic shared memory and dispatched a different kernel at exactly
`max_tokens == 2`, and it shipped. Nothing had asked which widths *exist*:

```sh
CUDA_VISIBLE_DEVICES=1 \
  cargo test --release -p llmcuda-engine --test serving_speculative_identity
```

About 180 s. It failed with `CUDA_ERROR_ILLEGAL_ADDRESS`, and no bench, no
differential and no bit-pattern diff did — because every one of them was
scoped by what the change *was* rather than by which entry points it landed in
and which shapes the scheduler puts through them.

**Choose a differential's widths from the launch's structure, not from the
widths that seem interesting.** The same afternoon, from the other direction:
the fused GDN gate kernel's differential covered tokens 1 and 8, which are one
block on the untiled path and exactly one full tile on the tiled one. Neither
covered a multi-block launch and neither covered a partial tail, so the two
cases that looked like the extremes were both interior. Widened to
`[1, 2, 7, 8, 9, 17]` — one, two and seven blocks untiled; one tile, a tile
plus a one-row tail, and two tiles plus a tail — and 2 and 9 were the ones
missing. The kernel was correct; the coverage was thin in a way its case list
concealed. The general form: enumerate one, several, exactly-a-tile,
tile-plus-tail, and several-tiles-plus-tail, because those are the shapes a
grid computation can get wrong.

Serving acceptance uses the scheduler-driven runtime rather than the isolated
forward benchmarks:

```sh
# One visible card, N=1 or N=3 through Worker::step_device.
CUDA_VISIBLE_DEVICES=0 LLMCUDA_BATCH_N=3 \
  cargo run --release -p llmcuda-engine --bin worker_smoke

# Three visible cards, nine requests, including a 2-decode + 1-prefill step
# on every worker.
CUDA_VISIBLE_DEVICES=0,1,2 \
  cargo run --release -p llmcuda-engine --bin engine_smoke

# Two separate CUDA contexts: cold 2K prefill versus pinned-host KV/GDN
# restore, compared by exact emitted token ids.
CUDA_VISIBLE_DEVICES=0,1 \
  cargo run --release -p llmcuda-engine --bin cross_worker_restore
```

These commands are acceptance checks, not benchmarks. Run the interleaved
benchmark commands from `BENCHMARKS.md` before making a throughput claim, and
follow its measurement discipline — a single pair on this host proves nothing.

Tests needing the 32 GB model file or a GPU **skip and say so**. A skipped test
is not a passing test — do not read a green run on a GPU-less machine as
validation of device work. See
[CONTRIBUTING.md](../CONTRIBUTING.md#reporting-results).

The corollary bites on a machine where the cards *are* free: `cargo test
--workspace --release` runs each integration binary concurrently, and the
device ones each load the whole model, so `batch_decode` and `batch_prefill`
together exhaust a 48 GiB card and fail with `CUDA_ERROR_OUT_OF_MEMORY`. That
is contention, not a regression — the same tests pass serialized:

```sh
CUDA_VISIBLE_DEVICES=0 cargo test --release -p llmcuda-engine --test batch_decode  -- --test-threads=1
CUDA_VISIBLE_DEVICES=0 cargo test --release -p llmcuda-engine --test batch_prefill -- --test-threads=1
cargo test --workspace --release --lib --bins
```

Read an OOM in a whole-workspace run as "run them one at a time", and check
before concluding a device kernel broke.

## K2 projection and routing gates

`k2_differential` checks grouped norms, sigmoid routing, selected values and
softplus gates against `llmcuda-kernels::k2`. Q8_0 controls accompany Q4_K
and Q6_K projection cases. Dense four- and eight-token tiles and expert-grouped
value projections must also match the scalar GPU contraction **bit for bit**,
including ragged token tiles, inactive experts and padded runs. Router cases
include ties, 512 experts, saturated sigmoid scores and the normalization floor.

The K2 integer projection gate separately compares eight-, twelve- and
sixteen-bit activation references, including Q4 affine correction. It requires
identical bits across one/three-token GEMV and eight/eleven/32/65-token GEMM,
normal and flat routed inputs, dense matrices, inactive experts and a 135-row
tail that crosses both row-tile sizes. A separate 2,560-wide dense case checks
both Q4 and Q6 specialized address paths against the CPU and exact GEMV/GEMM results. The
routed cases cross both 32-token subtiles of each fixed 64-slot dispatch run.
Explicit activation reuse must preserve
those results, and stale generations must be rejected. Rotary reuse is checked
against the CPU and direct GPU kernel, including tails, independent sequence
positions up to 524,280, coefficient refresh and f16 cache writes. Production
uses sixteen bits. K2 attention has CPU gates for compensated prefill and
decode; batched scalar and compensated tensor-core attention must match
serial calls exactly over independent windows up to 32K, at both tensor-core
warp counts and with one, three and eight independent cache slots.

The mixed Q4_K/Q6_K FFN cases in `moe_quant_formats_differential` check both
format orders against the scalar reference. Dispatch pads the end of each run;
the community kernels may skip an empty tail tile, but must retain every live
row and its original contribution order.

For both real K2 quants, `k2_model` with `LLMCUDA_K2_MODEL` and
`LLMCUDA_K2_GOLDEN` checks all 48 block boundaries, final grouped normalization,
logits and argmax against the publisher's capture. It also checks chunking,
batched prefill and decode, and graph replay, including a repeated prefix
beyond the tiny-context attention path and a full-width versus chunked
prefill comparison that exercises the tensor-core query tiles. A 512-token
prefix checks the production tensor-core decode selection and batched graph
replay against serial decode. The predicted
packed-weight residency must equal the runtime weight report. See
[MODEL.md](MODEL.md#k2-horizon) for capture and invocation instructions. These publisher thresholds were
calibrated on that six-token prompt; they are not a broader quality evaluation.
The six-token oracle's N=3 prefill exercises the tiled and grouped kernels at
eighteen physical rows.

The `q8_0` KV cache is checked in three layers. `kv_q8_differential` holds both
writers (`attn_kv_append_kv8` and the batched-decode `k2_rotary_append`) to
`llmcuda_kernels::quant::quantize_q8_0`, the port of llama.cpp's
`quantize_row_q8_0_ref`, **byte for byte** — including all-zero blocks,
round-half-away ties and subnormal scales — and to each other. It holds every
reader (staged prefill, warp and tensor-core decode, both batched forms) to
the CPU attention run on exactly the values the cache stores, `f16(q * d)`,
at the binary16 K2 gate, for each half quantized alone and both together;
the batched decodes stay bit-identical to serial. `k2_model` runs its whole
battery on a `q8_0` cache when `LLMCUDA_CACHE_TYPE_K` / `LLMCUDA_CACHE_TYPE_V`
are set (the oracle thresholds were calibrated on binary16). None of that says
what quantizing costs the model; the `kv_quality` binary measures that,
teacher-forcing real text one token at a time and reporting perplexity, KL
divergence and top-1 agreement against a binary16 cache, with
`LLMCUDA_KV_QUALITY_FLOOR_SPLITS` adding a binary16 run that only reorders the
decode sums — the floor any attention perturbation reaches on a model whose
routes are top-k.

`bench_k2` measures actual GGUF query and value-expert tensors using CUDA events,
including device dispatch in the grouped timing. Run it with `LLMCUDA_MODEL`
and optional `LLMCUDA_K2_N=1,3,128,512`. `LLMCUDA_K2_INTEGER_ONLY=1` skips
the scalar controls; use the same setting in both alternating binaries.
`LLMCUDA_K2_TENSORS` selects comma-separated tensor names; expert measurements
use deterministic top-4 routes. Its repeated reads have a different cache
state from a full pass; accept changes only after alternating
`bench_forward` and `bench_decode_batch` runs confirm them in the model.

`bench_k2_attention` compares scalar batch, serial tensor-core and batched
tensor-core decode at 512, 2K, 8K and 32K, using independent caches and
CUDA events. Each case alternates the paths for three rounds.
`LLMCUDA_DEC_MMA_SPLITS` overrides the fixed tensor-core split count.
