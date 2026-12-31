# Scheduler

Implemented in [`llmcuda-sched`](../crates/llmcuda-sched). The design is ported from
vLLM's `Scheduler.schedule()` (`vllm/v1/core/sched/scheduler.py`) — the
algorithm, not the code. It is well-tested upstream and, more usefully, its
failure modes are documented.

## Chunked prefill with decode priority

Each step, in order:

1. **Batch every decode-ready running request.** Decode is memory-bound and
   latency-sensitive; it goes first, unconditionally.
2. **Continue any request already mid-chunk**, spending remaining budget.
3. **Admit from the waiting queue**, gated by the free-block watermark,
   chunking the last request that does not fit.

This deliberately mixes compute-bound prefill with memory-bound decode in a
single batch — the right pairing for an MoE model whose decode is
bandwidth-starved and whose prefill is not.

`step()` returns a `BatchDescription` listing which requests decode and which
prefill for how many tokens. It is deterministic and touches no device, so
scheduling policy is testable without a GPU.

### The token budget

The central knob. Smaller improves inter-token latency, because fewer prefills
interrupt decodes; larger improves time-to-first-token. The llama.cpp
baseline's `-ub 4096` is a reasonable starting equivalent.

It bounds a step in tokens, which is a bound on memory and on the shapes a
pass needs. What a session that is decoding waits for is time, and the same
tokens take a different time on every model, card and depth. That bound is the
next section's.

### The step limit

`--max-step-ms` (300 by default) is how long a step should take that carries
prompt beside a session that is decoding. With nobody decoding there is no
limit, and a prompt takes whole slices.

[`pace`](../crates/llmcuda-sched/src/pace.rs) turns the limit into tokens. It
keeps two estimates, each a running average over the last few steps:

- what a step costs that only decodes, by how many sessions decode;
- what one token of prompt adds to a step beside them.

The next step may then carry `(limit − decode) / token` tokens of prompt,
rounded down to a multiple of 64, across every session that is loading one.
Nothing about the model is configured, and a prompt that gets dearer with depth
is followed as it deepens. Before anything is measured, a step carries one
block.

- **It never goes below one block**, however long the decodes take. A limit
  that could reach zero would be rule 3's starvation by another road.
- **The steps it learns from are waited for.** A prompt piece that yields no
  token is only enqueued when a runtime returns, so the worker asks the device
  to finish such a step before it reads the clock. No other step is waited for.
- **A grant ends where a slice does** (`to_slice_end`). Pieces cut to a time
  leave a prompt between two retention boundaries, and a whole slice from there
  is two short passes, as is every one after it. Ending the grant at the
  boundary puts the prompt back on whole passes as soon as nobody decodes.

- **A piece cut to the limit is one pass where the runtime can do that.** Its
  length is seldom a width there is a pass for, and split over several it pays
  a pass's fixed cost for each. Passes that take any length up to their own
  run it whole; so do `qwen35moe` and `qwen35` (`Forward::run_prefix`), but
  not `k2-horizon`, nor a sequence with a draft head or image rows in the
  piece.

- **It costs repeatability.** The width of a pass decides how it rounds, and
  a prompt cut to a time is not cut the same way twice. A greedy answer whose
  prompt was loaded beside a session that was generating may so part, at a
  near tie, from the one the same prompt got before. Loaded with nobody
  generating it does not, and `--max-step-ms 0` cuts every prompt into whole
  slices again.

The limit is a target, not a guarantee: a step is not cut short once it runs,
and one that carries a prompt deeper or a decode wider than the last few goes
over by what they did not show.

A short step is a short pause and not yet a speed: a session has one turn a
step, so beside a long prompt it writes three or four times a second however
fast it is alone. What gives it a speed is the next section.

What the default buys and costs, on one RTX 8000: one session generates while
another loads a prompt of 24,000–29,000 tokens, median of three, with no
decode share (the next section), which halves what the prompt has left.

| Model | Pause between tokens, no limit | at 300 ms | Prompt loads, no limit | at 300 ms |
| --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B Q6_K_XL | 0.67 s, 0.92 at most | 0.28 s, 0.31 at most | 2,640 tok/s | 1,510 tok/s |
| Swift-Qwen4 QUASAR Q4_K_M | 0.63 s, 0.71 at most | 0.29 s, 0.30 at most | 3,150 tok/s | 1,970 tok/s |
| Muse Glimmer IQ4_XS | 1.8 s | 0.38 s, 0.43 at most | 1,150 tok/s | 650 tok/s |
| Inkling 2 Mini Q4_K_XL | 1.4 s, 1.6 at most | 0.41 s, 0.77 at most | 1,360 tok/s | 620 tok/s |

Muse and Inkling run at the floor: one block takes them longer than the
limit. With nobody generating a prompt loads as fast with the limit as
without.

### The decode share

`--decode-share` is the part of the time, in percent, that sessions which are
generating keep while there is prompt to compute beside them.

A step that carries prompt beside decodes is paid for: what its prompt took is
timed, and the steps after it only decode until they have taken
`share / (100 − share)` of that. Then the next piece goes. At 50 a session so
writes at about half the speed it has without the prompt, in runs between the
pauses, and the prompt loads at about half of what the step limit leaves it.

- **It is paid afterwards.** A prompt that fits one step is loaded at once,
  whoever is generating, and only a second piece waits.
- **A prompt is never held for good.** What is owed is a multiple of the time
  prompts took and every step pays some of it, so at a share of `s` a prompt
  takes at most `100 / (100 − s)` times as long, and 90 is the most that can be
  asked for. When the last session that was decoding ends, so does the wait.
- **Nothing is saved up.** Decoding with no prompt about earns nothing against
  one that comes later.
- **New requests wait as running prompts do**, for one share at most: a
  request's first piece is prompt like any other.
- **The router counts it.** A worker whose sessions keep a share is expected to
  answer later than one whose do not ([`outlook`](../crates/llmcuda-sched/src/outlook.rs)).

It is 50 for every model. At 0 a session has its turns in the steps that carry
the prompt and none between them, and the prompt loads as fast as it can beside
one.

One session writes a story while another's prompt is read beside it, medians of
three rounds in turns, two slots each. The prompt has about 30,000 tokens, for
`muse-glimmer` and `qwen35` 15,000; `hy_v4_flash`, `nemochonk` and
`muse-glimmer` have their drafters loaded:

| | Share | Writer alone | beside the prompt | Longest pause | Prompt loads |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hy_v4_flash`, two cards | 0 | 118 tok/s | 4.4 tok/s | 0.29 s | 1,984 tok/s |
| | 33 | 114 | 31 | 0.28 s | 1,394 |
| | **50** | 121 | **46** | 0.30 s | **1,040** |
| `nemochonk` | 0 | 129 | 6.3 | 0.29 s | 2,504 |
| | 33 | 129 | 37 | 0.28 s | 1,723 |
| | **50** | 130 | **56** | 0.29 s | **1,310** |
| `qwen4exp`, QUASAR Q4_K_M | 0 | 100 | 4.2 | 0.30 s | 1,982 |
| | **50** | 99 | **49** | 0.30 s | **1,026** |
| `qwen35moe`, Q6_K_XL | 0 | 118 | 4.0 | 0.31 s | 1,438 |
| | **50** | 119 | **58** | 0.31 s | **743** |
| `muse-glimmer`, IQ4_XS | 0 | 69 | 6.1 | 0.48 s | 714 |
| | **50** | 69 | **23** | 0.43 s | **390** |
| `qwen35`, Q8_K_XL | 0 | 18 | 1.5 | 1.05 s | 389 |
| | **50** | 18 | **9.1** | 0.98 s | **206** |

The share never changed the session's text on the last four. `k2-horizon` and
`inkling2_loop` were not measured, nor any model on HIP. The prompt pays for
it: at these rates 30,000 tokens beside a session that writes take `qwen35moe`
40 s in place of 21. With nobody writing nothing is held back.

What a share buys is an answer that keeps coming, and an earlier end only for
one that ends while the prompt is still being read. One that goes on after it
ends when it would have: on `muse-glimmer` 1,800 tokens beside a prompt of
8,391 took 47 s at 0 and at 50, and the prompt 12 s and 21.

A story gets harder to draft as it goes on, and "alone" is its beginning. The
same stretch of it that `hy_v4_flash`, `nemochonk` and `muse-glimmer` wrote
beside a prompt at 45, 56 and 25 tok/s they write at 89, 113 and 50 without
one: half, on all three. Sessions that share a pass keep half as well: three on
`hy_v4_flash` had 57 tok/s each and 28 beside a prompt, three on `nemochonk` 67
and 33. A short prompt waits little: on `hy_v4_flash`, beside a session that
writes, the first token came after 0.19 s for 300 tokens of prompt, as with no
share, 0.72 s in place of 0.50 for 1,070, and 1.75 in place of 0.97 for 2,100.

### Images go first, one a step

A request's images are encoded before its prompt is read, and an encode is work
no step limit can cut: 0.37 s for a picture of 1,000 tokens on `nemochonk`. A
request that brings ten, or whose whole conversation of pictures has to be read
again, would hold up everybody on the card for as long as all of them take.

So a request with images takes its slot, and then waits in it. In each step
where it would be granted prompt, the worker has one image encoded and takes the
grant back (`Scheduler::take_back`); the request is granted the same tokens
again in the next step, and begins when no image is left. The time an encode
took is owed to the sessions that decode as a prompt's is (`Pace::observe_apart`),
so they keep their share between two images, and it is no measure of what a
token of prompt costs. One image a step is encoded however many requests have
some. With nobody decoding there is no wait between them.

Only images the request will read are encoded: not one that ends before the
position it resumes at, which is asked again before each, and not one whose rows
are still in host memory (`--image-cache-ram`, [CLI.md](CLI.md)). A tower that is
on the card only while a request is admitted (`--mmproj-on-demand`, but for
`nemochonk`) encodes all of them there, in one go.

The log has a line for each request with images: how many were encoded and for
how long, how many were remembered or resumed past, and how long after it came
the request began.

## Rule 3: the budget-versus-block trap

**Never set the per-step token budget equal to the block size.**

At budget = N, once any request is decoding it consumes at least one token of
the per-step budget, so no new request can begin prefill and execution
serializes to one request at a time. LMCache's Qwen3.6 recipe benchmarked this
on Qwen3.6-27B: roughly **7× slower, with the GPU batch stuck at 1**. Setting
the budget to 2N−1 restored full batching.

The failure is silent. Throughput is bad, nothing errors, and the GPU looks
busy.

So `SchedulerConfig::new` **rejects** a configuration where

```
token_budget <= block_size + max_concurrent_decodes
```

as a typed error at construction. Not a `debug_assert`, not a log line — a hard
constructor failure, because the whole point is that this must be impossible to
misconfigure into production.

Regression tests:

- `budget_equal_to_bare_block_size_would_serialize_to_batch_one_regression`
- `budget_at_block_size_plus_concurrency_boundary_would_serialize_to_batch_one_regression`

## Rule 4: admission checks the full sequence

**Chunked prefill splits compute, not memory.**

A 32K request reserves 32K of KV for its entire life regardless of how the
prefill is chunked. Admitting on the basis of the first chunk fitting
over-admits, and the pool thrashes: requests are admitted, evicted, preempted,
and readmitted.

`admit()` therefore checks `prompt_tokens + max_output_tokens` against
capacity, not the chunk size.

Regression test:
`admission_rejects_full_sequence_exceeding_capacity_even_when_first_chunk_fits_regression`
— a request whose first chunk fits comfortably but whose full lifetime does not
is rejected.

## Free-block watermark

A fraction of blocks (`DEFAULT_WATERMARK_FRACTION`, 1%) is held in reserve when
admitting from the waiting queue.

Without it, the scheduler admits right up to the last free block, then
immediately needs to evict, which preempts a request that is likely to be
readmitted and preempted again. The watermark buys hysteresis.

## Bounded waiting queue

Admission is also bounded independently of device capacity. By default each
worker holds at most four times `max_concurrent_decodes` requests in its
waiting queue; with the shipped three-wide worker that is 12 queued requests,
or 36 across the three-card engine. Running requests do not count against this
limit because their full-lifetime KV reservation is already accounted for.

Once the limit is reached, `can_admit()` reports the worker as saturated and
`admit()` returns `WaitingQueueFull`. The HTTP layer exposes the engine's
result as 503, allowing an upstream load balancer to retry instead of letting
prompts and response channels grow without bound in host memory. Internal
preemption may still put a running request back at the front: dropping already
admitted work to enforce an external-admission limit would be a different and
more destructive policy.

## Preemption by recompute

When capacity runs short, requests are preempted and requeued at the **front**
of the waiting queue, and their work is recomputed rather than swapped to host
memory.

Recompute has lower overhead than swapping, and the shared prefix cache
([CACHE.md](CACHE.md)) already provides the useful half of swap: a preempted
request's prefix is in the host radix tree, so readmission does not start from
zero.

## Speculative decoding

A draft source produces 2–3 draft tokens per step. Every draft token consumes
token budget and KV blocks that may be discarded on rejection.

Which source, and whether any, is `--spec-type` (see [CLI.md](CLI.md#speculative-decoding)).
It ships as `none`. The only source wired into serving is n-gram suffix
lookup; the trained MTP head has a driver but was measured and not adopted
(milestone 09).

`tokens_per_decode_step()` charges `1 + draft_tokens_per_step` against the
budget, so the budget is **sized for the drafted case, not the accepted case**.
Sizing for the accepted case makes admission oscillate: the scheduler admits
based on optimistic capacity, drafts overshoot it, and requests preempt.

`DEFAULT_DRAFT_TOKENS_PER_STEP` is 3, matching the vLLM and SGLang recipes for
this model's trained MTP head. It is the default draft count for whichever
source `--spec-type` selects, not a claim that MTP is the one running.

## Async scheduling

Overlapping CPU-side scheduling and input preparation with GPU compute keeps
the device from idling between steps.

On a 12-vCPU host running three workers this is **not free** — the baseline
already partitions cores four ways per replica. Measure the overlap against the
contention before committing to it. Not implemented.

## Known limitations

Stated explicitly rather than discovered later:

- **KV is reserved for the full worst-case lifetime at admission**
  (`prompt + max_output_tokens`), not grown incrementally as generation
  proceeds. This satisfies rule 4 literally and is the simplest correct model,
  but it under-utilizes the pool for requests that stop early. A production
  engine grows allocation lazily while still gating admission on the full
  length.
- **Draft-token rejection is modeled at the budget level only.** There is no
  simulation of discarding individual speculative KV blocks when a draft is
  rejected.
- **The scheduler does not hold a live `BlockPool`.** It tracks free and total
  attention block counts as integers that a caller keeps in sync with the real
  pool. This keeps `step()` device-free and deterministic; wiring the two
  together belongs to `llmcuda-engine`.
- No device memory is touched. The scheduler tests are host-side logic.
