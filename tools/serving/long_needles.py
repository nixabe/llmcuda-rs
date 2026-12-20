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

`--needles K` (K > 1) is one session instead, with K passphrases in one
haystack, alike but for their vault numbers and digits, at evenly spaced
depths from 2% to 98%: a question a vault, asked one after another, then
one asking for every vault's passphrase in order and a story that uses
them (`--long-tokens`, the decode rate to read). The questions differ only
in their last few tokens, so every one after the first resumes from the
server's cached prefix; the first one's time is the prefill. Prints the
depth of each passphrase, what each answer held, and that last answer's
rate.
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
    return haystack_of(seed, words, {words // 20: (vault, phrase)})


def haystack_of(seed: int, words: int, needles: dict) -> str:
    """Random sentences of `words` words, with vault `v`'s passphrase `p`
    before word `i` for each `i: (v, p)` of `needles`."""
    rng = random.Random(seed)
    out = []
    sentence = []
    for i in range(words):
        if i in needles:
            vault, phrase = needles[i]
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
    result = ask(args, prompt, 256)
    if "error" not in result:
        result["needle"] = phrase
        result["needle_found"] = phrase in result["content"]
    results[i] = result


def needles_session(args: argparse.Namespace) -> dict:
    """One haystack, `args.needles` passphrases in it, a question each."""
    k = args.needles
    words = int(args.tokens / args.tokens_per_word)
    depths = [0.02 + 0.96 * j / (k - 1) for j in range(k)]
    needles = {int(d * words): (j + 1, needle(j)) for j, d in enumerate(depths)}
    text = haystack_of(1000, words, needles)
    lead = "Read the following document carefully.\n\n" + text + "\n\n"
    answers = []
    for j in range(k):
        result = ask(
            args,
            lead + f"What is the secret passphrase for vault {j + 1}? "
            "Answer with the passphrase only.",
            256,
        )
        result["depth"] = round(depths[j], 3)
        result["needle"] = needle(j)
        result["needle_found"] = needle(j) in result.get("content", "")
        answers.append(result)
    every = ask(
        args,
        lead + "List the secret passphrase of every vault in the document, in "
        "order of vault number, one per line as `vault N: PASSPHRASE`. Then "
        "write a short story of about 300 words that mentions each of them.",
        args.long_tokens,
    )
    every["needles_found"] = sum(needle(j) in every.get("content", "") for j in range(k))
    return {"answers": answers, "every_vault": every}


def ask(args: argparse.Namespace, prompt: str, max_tokens: int) -> dict:
    """One streamed request: what it returned and how fast."""
    body = {
        "model": "llmcuda",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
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
        return {"error": repr(e), "after_s": time.time() - t0}
    generated = usage and usage.get("completion_tokens")
    return {
        "prompt_tokens": usage and usage.get("prompt_tokens"),
        "completion_tokens": generated,
        "ttft_s": first and first - t0,
        "total_s": time.time() - t0,
        "decode_tok_s": (generated - 1) / (last - first)
        if generated and first and last and last > first
        else None,
        "reasoning_tail": reasoning[-300:],
        "content": content,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--tokens", type=int, required=True, help="prompt tokens aimed at")
    p.add_argument("--sessions", type=int, default=3)
    p.add_argument("--tokens-per-word", type=float, default=1.40)
    p.add_argument("--timeout", type=float, default=14400.0, help="seconds a request may take")
    p.add_argument("--needles", type=int, default=1, help="passphrases in one session's haystack")
    p.add_argument("--long-tokens", type=int, default=512, help="max_tokens of the last question")
    args = p.parse_args()
    if args.needles > 1:
        t0 = time.time()
        out = needles_session(args)
        print(json.dumps({"wall_s": time.time() - t0, **out}, indent=1))
        return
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
