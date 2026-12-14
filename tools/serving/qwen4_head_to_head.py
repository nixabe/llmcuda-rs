#!/usr/bin/env python3
"""Qwen4 head-to-head: llmcuda against llama-server, in interleaved sessions.

    python3 tools/serving/qwen4_head_to_head.py [engine ...]

Each session loads one server on one card, warms it, and times the same
requests by wall clock from the client. With no arguments it runs three
sessions of each engine, alternating, as AGENTS.md asks of any A/B on this
host. The two cannot be resident together (35 GB of weights each), so a pair
is a reload, and the model's first load is cold on a slow disk: ignore
`load_s`.

A decode rate is the difference of two requests with one prompt, one asking
for 1 token and one for 1 + N, so the prefill cancels. Three sequences at
depth are streamed instead and timed while all three decode: their prefills
are thirty seconds that a difference of two would not cancel to a decode's
resolution. Neither server may reuse a prefix between them: llama-server
runs with prompt caching off (`--no-cache-prompt`), and llmcuda with no
checkpoints (`--cache-ram 0`) — with them a repeated prompt resumes at its
last retention boundary, and a prefill cell would time the tail. After the
cells a session takes N=1, N=3 and one sequence at depth again as streams
(`streamed`): at depth a difference is 1.5 s between two requests of 10 and
reads low, and the stream is the figure to compare across depths.

llama-server is run at its best settings, not its defaults (`-fa on`,
`-ub 4096`, backend sampling): docs/BENCHMARKS.md, "The baseline was
llama.cpp's default, not its best". For this model that includes
`--load-mode none --lazy-mode off`: llama.cpp keeps the n-gram table on the
CPU, and by default (`--lazy-mode auto`) reads the rows of a tensor over
4 GiB from the mapped file on demand, whatever the load mode. From a slow
disk those are page faults — measured, a first 1,855-token prefill of
15-27 s against 0.7-1.0 s repeated, and decode anywhere from 28 to 84 tok/s
with how much of the table the page cache happened to hold. Every prefill cell is run twice and both times are kept.

`llmcuda-host` is the engine with the n-gram table in host memory
(`--engram host`), which is where llama.cpp keeps it. A session also records
the card's memory in use once the server answers and again after the last
cell, by `nvidia-smi`; the card must be otherwise idle for that to mean
anything.

Results go to bench-results/ (ignored): one JSON line a session, and each
server's log.
"""
import glob
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "bench-results")
MODEL = os.environ["LLMCUDA_QWEN4_MODEL"]
LLAMA = os.environ.get("LLAMA_BIN", "/home/nixabe/llama.cpp-qwen4/build/bin")
CUDA_LIB = os.environ.get("CUDA_LIB", "/home/nixabe/cuda-12.8/lib")
GPU = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
CTX, SLOTS = 98304, 3
ENGINES = {
    "llmcuda": dict(
        port=8765,
        env={"LD_LIBRARY_PATH": CUDA_LIB},
        cmd=[f"{REPO}/target/release/llmcuda", "-m", MODEL, "--host", "127.0.0.1",
             "--port", "8765", "-c", str(CTX), "-s", str(SLOTS), "--engram", "device",
             "--cache-ram", "0"],
    ),
    # The n-gram table in host memory, as llama.cpp keeps it.
    "llmcuda-host": dict(
        port=8765,
        env={"LD_LIBRARY_PATH": CUDA_LIB},
        cmd=[f"{REPO}/target/release/llmcuda", "-m", MODEL, "--host", "127.0.0.1",
             "--port", "8765", "-c", str(CTX), "-s", str(SLOTS), "--engram", "host",
             "--cache-ram", "0"],
    ),
    "llama.cpp": dict(
        port=8766,
        env={"LD_LIBRARY_PATH": f"{LLAMA}:{CUDA_LIB}"},
        cmd=[f"{LLAMA}/llama-server", "-m", MODEL, "--host", "127.0.0.1", "--port", "8766",
             "-ngl", "99", "-sm", "none", "-fa", "on", "-b", "4096", "-ub", "4096",
             "-ctk", "f16", "-ctv", "f16", "-np", str(SLOTS), "-c", str(CTX), "-bs",
             "--no-cache-prompt", "--load-mode", "none", "--lazy-mode", "off"],
    ),
}
# The repository's own documents as the prompt: prose, tables and code.
TEXT = "".join(open(f).read() for f in sorted(glob.glob(f"{REPO}/docs/*.md"))).replace("<|", "< |")
P2K = TEXT[:7000]
PDEEP = TEXT[: int(os.environ.get("DEEP_CHARS", "84000"))]
SHORT = [
    f"The following is a very long and detailed essay about the history of {x}.\n\n"
    for x in ("the steam engine", "written language", "ocean navigation")
]
N_DECODE, N_DEEP, N_DEEP_3 = 256, 128, 384


def post(port, prompt, max_tokens):
    body = json.dumps({"model": "x", "prompt": prompt, "max_tokens": max_tokens,
                       "temperature": 0, "cache_prompt": False}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", body,
                                     {"content-type": "application/json"})
    start = time.perf_counter()
    reply = json.load(urllib.request.urlopen(request, timeout=3600))
    return time.perf_counter() - start, reply["usage"]


def stream(port, prompt, max_tokens, stamps):
    """A streamed completion: when each chunk that carries text arrived."""
    body = json.dumps({"model": "x", "prompt": prompt, "max_tokens": max_tokens,
                       "temperature": 0, "cache_prompt": False, "stream": True}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", body,
                                     {"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as reply:
        for line in reply:
            if not line.startswith(b"data: {"):
                continue
            choices = json.loads(line[6:]).get("choices") or [{}]
            if choices[0].get("text"):
                stamps.append(time.perf_counter())


def steady(port, prompts, max_tokens):
    """Tokens a second while every one of `prompts` is decoding.

    From the last sequence's first token to the first sequence's last, so
    neither the prefills nor a tail decoded by fewer sequences is in it. A
    chunk is counted as a token: both servers send one a token, short of a
    character split across two.
    """
    stamps = [[] for _ in prompts]
    threads = [threading.Thread(target=stream, args=(port, prompt, max_tokens, stamps[i]))
               for i, prompt in enumerate(prompts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    start, end = max(s[0] for s in stamps), min(s[-1] for s in stamps)
    inside = sum(1 for s in stamps for t in s if start < t <= end)
    return {"chunks": [len(s) for s in stamps], "window_s": round(end - start, 3),
            "tok_s": round(inside / (end - start), 2)}


def vram_mib():
    """The card's memory in use, MiB: the one server on it, and nothing else."""
    out = subprocess.run(["nvidia-smi", "-i", GPU, "--query-gpu=memory.used",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(out.stdout.split()[0])


def together(port, prompts, max_tokens):
    out = [None] * len(prompts)

    def go(i):
        out[i] = post(port, prompts[i], max_tokens)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(prompts))]
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.perf_counter() - start, [o[1] for o in out]


def session(name, log):
    engine = ENGINES[name]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU, **engine["env"])
    port = engine["port"]
    started = time.time()
    server = subprocess.Popen(engine["cmd"], env=env, stderr=subprocess.STDOUT,
                              stdout=open(os.path.join(OUT, f"qwen4-{name}.log"), "a"))
    try:
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"{name} exited with {server.returncode}")
            try:
                post(port, "Hello", 1)
                break
            except Exception:
                time.sleep(5)
        rec = {"engine": name, "load_s": round(time.time() - started),
               "vram_mib_loaded": vram_mib()}
        post(port, SHORT[0], 16)  # every decode path warm

        a, usage = post(port, P2K, 1)
        b, _ = post(port, P2K, 1)
        rec["prefill_2k"] = {"tokens": usage["prompt_tokens"], "s": [round(a, 3), round(b, 3)],
                             "tok_s": round(usage["prompt_tokens"] / min(a, b), 1)}

        a, _ = post(port, SHORT[0], 1)
        b, usage = post(port, SHORT[0], 1 + N_DECODE)
        rec["decode_n1"] = {"completion": usage["completion_tokens"],
                            "tok_s": round((usage["completion_tokens"] - 1) / (b - a), 2)}

        a, _ = together(port, SHORT, 1)
        b, usages = together(port, SHORT, 1 + N_DECODE)
        done = sum(u["completion_tokens"] for u in usages)
        rec["decode_n3"] = {"completion": done,
                            "tok_s": round((done - len(SHORT)) / (b - a), 2)}

        first, _ = post(port, PDEEP, 1)
        a, usage = post(port, PDEEP, 1)
        rec["prefill_deep"] = {"tokens": usage["prompt_tokens"],
                               "s": [round(first, 2), round(a, 2)],
                               "tok_s": round(usage["prompt_tokens"] / min(first, a), 1)}
        b, usage = post(port, PDEEP, 1 + N_DEEP)
        rec["decode_deep_n1"] = {"completion": usage["completion_tokens"],
                                 "tok_s": round((usage["completion_tokens"] - 1) / (b - a), 2)}

        # Three sequences at depth: their own first lines, so that no two
        # share a prefix in either server.
        try:
            rec["decode_deep_n3"] = steady(
                port, [f"{x}\n\n{PDEEP}" for x in ("Alpha.", "Beta.", "Gamma.")], N_DEEP_3)
        except Exception as error:  # the cells before it are still a session
            rec["decode_deep_n3"] = {"error": repr(error)}

        rec["vram_mib_end"] = vram_mib()

        # The decode cells again as streams, each a rate between tokens: what
        # a difference of two requests cannot give at depth, where it is 1.5 s
        # between two prefills of 10.
        try:
            rec["streamed"] = {
                "n1": steady(port, SHORT[:1], N_DECODE),
                "n3": steady(port, SHORT, N_DECODE),
                "deep_n1": steady(port, [PDEEP], N_DEEP_3),
            }
        except Exception as error:
            rec["streamed"] = {"error": repr(error)}
        line = json.dumps(rec)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
    finally:
        server.send_signal(signal.SIGINT)
        try:
            server.wait(60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        time.sleep(5)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    order = sys.argv[1:] or ["llmcuda", "llama.cpp"] * 3
    with open(os.path.join(OUT, "qwen4-head-to-head.jsonl"), "a") as log:
        for name in order:
            session(name, log)
