#!/usr/bin/env python3
"""One sequence's decode rate over a fixed set of chat prompts, for
speculative decoding: the same prompts against a server with a drafter and
one without, or against two engines.

    python3 tools/serving/spec_decode.py --port 8080 [--max-tokens 256] \
        [--rounds 1] [--out run.json]
    python3 tools/serving/spec_decode.py --compare a.json b.json
    python3 tools/serving/spec_decode.py --port 8080 --context docs/BENCHMARKS.md \
        --context-chars 120000
    python3 tools/serving/spec_decode.py --port 8080 --parallel 3

`--context` puts a document before every prompt, so that each is decoded
deep into a sequence (the first `--context-chars` characters of the file;
the server's `usage` says how many tokens they were). The prompts do not
ask about it, so what is drafted is what it would be without it; the
document is the same every time, so a server that reuses prefixes prefills
it once.

Each prompt is one streamed `/v1/chat/completions` request, greedy
(`temperature` 0), `reasoning_effort` low, sent after the last has ended:
a server serving one sequence. A drafter's acceptance depends on what is
written, so the prompts span code, arithmetic, a summary that copies its
source, a list, and free prose, and every rate is reported per prompt.

Per prompt: completion tokens (from `usage`), the decode rate from the
first streamed token to the last, and the text. The rate is tokens after
the first over that span, so a step that emits several tokens at once
counts each. `--compare` prints the two runs' rates side by side and
whether each prompt's text is the same in both — a drafter verified in
the trunk's own decode arithmetic must not change a token.

`--parallel N` sends N prompts at once instead: groups of N consecutive
prompts (the fifth wrapping to the first), each group's requests together.
A group's rate is the aggregate: every request's tokens after its first,
over the span from the group's first streamed token to its last. Its
requests end apart, so the span includes the tail where fewer are left.
Each request's text is kept by prompt, and `--compare` checks them all.
"""

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request

SOURCE = (
    "The lighthouse at Point Arden was built in 1871 from granite quarried "
    "on the island itself. For ninety years its lamp was kept by a single "
    "family, the Calloways, who rowed supplies across the strait each "
    "month and recorded every passing ship in a leather ledger. In 1962 "
    "the light was automated, the family moved to the mainland, and the "
    "ledgers were given to the county archive, where historians have used "
    "them to reconstruct the coastal trade of the late nineteenth century, "
    "including the decline of the schooner fleet after the railway reached "
    "the harbor town in 1889."
)

PROMPTS = [
    (
        "code",
        "Write a Python function `parse_duration(s)` that turns strings like "
        "'1h30m', '45s' or '2h5m10s' into a number of seconds, raising "
        "ValueError on malformed input. Then write five pytest tests for it.",
    ),
    (
        "arithmetic",
        "Compute 37 * 48, then 1234 + 5678, then 9999 - 1234, showing each "
        "step of the long multiplication and the carries.",
    ),
    (
        "summary",
        "Summarize this paragraph in three sentences, keeping the dates and "
        "names exactly as written:\n\n" + SOURCE,
    ),
    (
        "list",
        "List the planets of the solar system in order from the Sun, with "
        "one line each giving its diameter in kilometres and number of known "
        "moons.",
    ),
    (
        "prose",
        "Write a short story, about two hundred words, about a clockmaker "
        "who discovers that one of her clocks runs backwards.",
    ),
]


def stream(base: str, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    first = last = None
    text, usage = [], None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    text.append(piece)
    tokens = usage["completion_tokens"] if usage else None
    rate = (tokens - 1) / (last - first) if tokens and last and last > first else None
    prompt_tokens = usage["prompt_tokens"] if usage else None
    return {
        "tokens": tokens,
        "prompt_tokens": prompt_tokens,
        "rate": rate,
        "text": "".join(text),
        "first": first,
        "last": last,
    }


def together(base: str, prompts: list, max_tokens: int) -> dict:
    """`prompts` (name, text) sent at once: the aggregate rate and each
    request's text by name."""
    runs = [None] * len(prompts)

    def one(i: int, prompt: str) -> None:
        runs[i] = stream(base, prompt, max_tokens)

    threads = [
        threading.Thread(target=one, args=(i, prompt)) for i, (_, prompt) in enumerate(prompts)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    first = min(r["first"] for r in runs)
    last = max(r["last"] for r in runs)
    tokens = sum(r["tokens"] - 1 for r in runs)
    return {
        "tokens": [r["tokens"] for r in runs],
        "prompt_tokens": sum(r["prompt_tokens"] for r in runs),
        "rate": tokens / (last - first),
        "texts": {name: r["text"] for (name, _), r in zip(prompts, runs)},
    }


def run_parallel(args) -> None:
    base = f"http://127.0.0.1:{args.port}"
    n = args.parallel
    groups = [
        [PROMPTS[(i + j) % len(PROMPTS)] for j in range(n)] for i in range(len(PROMPTS))
    ]
    results = {"+".join(name for name, _ in g): [] for g in groups}
    for _ in range(args.rounds):
        for g in groups:
            results["+".join(name for name, _ in g)].append(together(base, g, args.max_tokens))
    out = {
        name: {
            "tokens": runs[0]["tokens"],
            "prompt_tokens": runs[0]["prompt_tokens"],
            "rates": [r["rate"] for r in runs],
            "texts": runs[0]["texts"],
            "same_each_round": all(r["texts"] == runs[0]["texts"] for r in runs),
        }
        for name, runs in results.items()
    }
    doc = json.dumps(out, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            f.write(doc)
    for name, r in out.items():
        rates = ", ".join(f"{x:.2f}" for x in r["rates"])
        print(f"{name:32s} {r['tokens']} tokens  {rates} tok/s together", file=sys.stderr)


def run(args) -> None:
    base = f"http://127.0.0.1:{args.port}"
    results = {name: [] for name, _ in PROMPTS}
    context = ""
    if args.context:
        with open(args.context) as f:
            context = f.read()[: args.context_chars] + "\n\n---\n\n"
    for _ in range(args.rounds):
        for name, prompt in PROMPTS:
            results[name].append(stream(base, context + prompt, args.max_tokens))
    out = {
        name: {
            "tokens": runs[0]["tokens"],
            "prompt_tokens": runs[0]["prompt_tokens"],
            "rates": [r["rate"] for r in runs],
            "text": runs[0]["text"],
            "same_each_round": all(r["text"] == runs[0]["text"] for r in runs),
        }
        for name, runs in results.items()
    }
    doc = json.dumps(out, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            f.write(doc)
    for name, r in out.items():
        rates = ", ".join(f"{x:.2f}" for x in r["rates"] if x)
        print(
            f"{name:11s} {r['prompt_tokens']:7d} + {r['tokens']:5d} tokens  {rates} tok/s",
            file=sys.stderr,
        )


def compare(a_path: str, b_path: str) -> None:
    a, b = (json.load(open(p)) for p in (a_path, b_path))
    print(f"{'prompt':11s} {'tokens':>6s} {'A tok/s':>9s} {'B tok/s':>9s} {'B/A':>6s}  text")
    for name in a:
        ra = statistics.median(x for x in a[name]["rates"] if x)
        rb = statistics.median(x for x in b[name]["rates"] if x)
        if "texts" in a[name]:
            differ = [k for k in a[name]["texts"] if a[name]["texts"][k] != b[name]["texts"][k]]
            same = "same" if not differ else "DIFFERS: " + ", ".join(differ)
            tokens = sum(a[name]["tokens"])
        else:
            same = "same" if a[name]["text"] == b[name]["text"] else "DIFFERS"
            tokens = a[name]["tokens"]
        print(f"{name:11s} {tokens:6d} {ra:9.2f} {rb:9.2f} {rb / ra:6.2f}  {same}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--out")
    p.add_argument("--context", help="a file whose text goes before every prompt")
    p.add_argument("--context-chars", type=int, default=120_000)
    p.add_argument("--compare", nargs=2, metavar=("A", "B"))
    p.add_argument("--parallel", type=int, default=1, help="prompts sent at once")
    args = p.parse_args()
    if args.compare:
        compare(*args.compare)
    elif args.parallel > 1:
        run_parallel(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
