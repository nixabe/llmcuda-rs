#!/usr/bin/env python3
"""Concurrent long-context needle requests against a running llmcuda server.

    python3 tools/serving/long_needles.py --port 8080 --tokens 515000 \
        [--sessions 3] [--tokens-per-word 1.40]

Each session sends one `/v1/chat/completions` request, streamed, greedy,
`reasoning_effort` low: a haystack of deterministic random words with one
sentence naming a passphrase at 5% depth, and a question asking for it at
the end. All sessions start together, so their prefills share the card and
the first token of each is the end of all of them.

`--tokens` is the prompt length aimed at; the words are `--tokens /
--tokens-per-word`, and the server's `usage` reports what it was. The
haystack's words tokenize at about 1.40 tokens a word with Muse Glimmer's
tokenizer; measure it for another model with one small request first.

Prints one JSON object: per session the prompt tokens (from `usage`), time
to the first streamed token, the decode rate from the first streamed token
to the last, the answer, and whether it holds the passphrase.

The server must have slots of at least `--tokens` positions each, and the
card the memory for all of them: for three of half a million,
`llmcuda -m <file> -c 1572864 -s 3` (docs/MODEL.md, "Three sequences of
half a million on one card").
"""

import argparse
import json
import random
import threading
import time
import urllib.request

WORDS = (
    "river stone garden window paper candle market silver orange winter "
    "harbor lantern pencil meadow thunder basket violin castle forest bridge "
    "copper feather island jacket kettle ladder mirror needle ocean pillow "
    "quarry rocket saddle tunnel umbrella valley wagon yellow zipper anchor "
    "blanket cactus dolphin engine falcon glacier hammer igloo jungle koala "
    "lemon magnet nectar orchard parrot quilt raven shovel tiger unicorn "
    "velvet walnut xylophone yogurt zebra almond breeze cherry desert ember"
).split()


def needle(i: int) -> str:
    """The passphrase of session `i`: a colour and four digits."""
    colours = ["AMBER", "COBALT", "SAFFRON", "VIOLET", "OCHRE", "TEAL"]
    return f"{colours[i % len(colours)]}-{random.Random(i).randint(1000, 9999)}"


def haystack(seed: int, words: int, phrase: str, vault: int) -> str:
    rng = random.Random(seed)
    out = []
    at = words // 20
    sentence = []
    for i in range(words):
        if i == at:
            out.append(f"The secret passphrase for vault {vault} is {phrase}. ")
        sentence.append(rng.choice(WORDS))
        if len(sentence) >= rng.randint(6, 14):
            out.append(" ".join(sentence).capitalize() + ". ")
            sentence = []
    return "".join(out)


def session(args: argparse.Namespace, i: int, results: list) -> None:
    phrase = needle(i)
    text = haystack(1000 + i, int(args.tokens / args.tokens_per_word), phrase, i + 1)
    prompt = (
        "Read the following document carefully.\n\n"
        + text
        + f"\n\nWhat is the secret passphrase for vault {i + 1}? "
        "Answer with the passphrase only."
    )
    body = {
        "model": "llmcuda",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    first = last = None
    content, reasoning, usage = "", "", None
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if piece:
                        last = time.time()
                        first = first or last
                    content += delta.get("content") or ""
                    reasoning += delta.get("reasoning_content") or ""
    except Exception as e:  # noqa: BLE001 - reported, not raised
        results[i] = {"error": repr(e), "after_s": time.time() - t0}
        return
    generated = usage and usage.get("completion_tokens")
    results[i] = {
        "prompt_tokens": usage and usage.get("prompt_tokens"),
        "completion_tokens": generated,
        "ttft_s": first and first - t0,
        "total_s": time.time() - t0,
        "decode_tok_s": (generated - 1) / (last - first)
        if generated and first and last and last > first
        else None,
        "reasoning_tail": reasoning[-300:],
        "content": content,
        "needle": phrase,
        "needle_found": phrase in content,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--tokens", type=int, required=True, help="prompt tokens aimed at")
    p.add_argument("--sessions", type=int, default=3)
    p.add_argument("--tokens-per-word", type=float, default=1.40)
    p.add_argument("--timeout", type=float, default=14400.0, help="seconds a request may take")
    args = p.parse_args()
    results = [None] * args.sessions
    threads = [
        threading.Thread(target=session, args=(args, i, results)) for i in range(args.sessions)
    ]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(json.dumps({"wall_s": time.time() - t0, "results": results}, indent=1))


if __name__ == "__main__":
    main()
