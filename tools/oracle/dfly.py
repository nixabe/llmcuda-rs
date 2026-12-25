#!/usr/bin/env python3
"""A draft pass of Hy4.1-flash's DFly2.1 in fp64, for
`llmcuda_kernels::hy4::dfly` to be held to.

Written from vLLM at 59e27f2 (`vllm/models/hy_v4/nvidia/dfly.py`,
`vllm/models/hy_v4/nvidia/attention.py`) and not from this repository's
reference: it reads the publisher's safetensors and not our GGUF, projects a
key and a value a head from every cache row where the reference projects the
query once, and masks a list of positions where the reference builds one.

The target is synthetic. Its cache rows are the drafter's own projection of
random hidden states, which has the magnitudes the drafter was trained on (its
attention began as a copy of the target layer's); its picks are random pools;
its head and embedding are random over the first `--vocab` tokens, which the
real correction's rows are cut to.

Writes a file a case into `--out`: tensors of fp32, each `name length, name,
dimensions, extents, values`, little-endian. Fixtures are never committed.

    uv run --with numpy python -I tools/oracle/dfly.py --weights \\
        model-00132-of-00132.safetensors --out $LLMCUDA_DFLY_GOLDEN_DIR
"""

import argparse
import json
import mmap
import struct
from pathlib import Path

import numpy as np

HEADS, FRONT, ROPE, VALUE, LATENT = 32, 192, 64, 256, 512
POOL, PICKS, BASE, EPS = 4, 511, 1e7, 1e-5
LAYERS, ROWS = 5, 7
# The last token the target has consumed: a few, every position short of the
# budget, and the four places in a pool past it.
CASES = {"short": 9, "budget": 2047, "deep0": 2399, "deep1": 2400, "deep2": 2401, "deep3": 2402}


class Weights:
    def __init__(self, path):
        file = open(path, "rb")
        self.map = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        (n,) = struct.unpack_from("<Q", self.map, 0)
        self.header, self.data = json.loads(self.map[8 : 8 + n]), 8 + n

    def __call__(self, name):
        info = self.header["model.dfly_layers." + name]
        at, end = info["data_offsets"]
        raw = np.frombuffer(self.map, "<u2", (end - at) // 2, self.data + at)
        return (raw.astype(np.uint32) << 16).view(np.float32).reshape(info["shape"]).astype(np.float64)


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def silu(x):
    return x / (1 + np.exp(-x))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def rotate(x, positions):
    """`x[position, ..., 64]`, its neighbours turned as complex numbers."""
    angle = positions[:, None] * BASE ** (-np.arange(0, ROPE, 2) / ROPE)
    turn = np.exp(1j * angle).reshape(len(positions), *([1] * (x.ndim - 2)), ROPE // 2)
    z = (x[..., 0::2] + 1j * x[..., 1::2]) * turn
    out = np.empty_like(x)
    out[..., 0::2], out[..., 1::2] = z.real, z.imag
    return out


class Layer:
    def __init__(self, w, i):
        self.w = {k: w(f"{i}.{k}") for k in (
            "input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate_proj.weight",
            "mlp.up_proj.weight", "mlp.down_proj.weight", "self_attn.q_a_proj.weight",
            "self_attn.q_a_layernorm.weight", "self_attn.q_b_proj.weight",
            "self_attn.kv_a_proj_with_mqa.weight", "self_attn.kv_a_layernorm.weight",
            "self_attn.kv_b_proj.weight", "self_attn.learnable_sink_param",
            "self_attn.linear_gate.weight", "self_attn.o_proj.weight",
            "self_attn.post_proj_norm.weight")}

    def cache_rows(self, normed, positions):
        w = self.w
        kv = normed @ w["self_attn.kv_a_proj_with_mqa.weight"].T
        latent = rms(kv[:, :LATENT], w["self_attn.kv_a_layernorm.weight"])
        return np.concatenate([latent, rotate(kv[:, LATENT:], positions)], -1)

    def __call__(self, x, cache, allowed, positions):
        """`cache` holds the target's rows by position and `allowed` which of them are read."""
        w = self.w
        normed = rms(x, w["input_layernorm.weight"])
        rows = np.concatenate([cache, self.cache_rows(normed, positions)])
        # Which row of the block sees which of the cache and of the block.
        see = np.concatenate([np.tile(allowed, (len(x), 1)), np.tri(len(x), dtype=bool)], -1)
        kv = np.einsum("hol,pl->pho",
                       w["self_attn.kv_b_proj.weight"].reshape(HEADS, FRONT + VALUE, LATENT),
                       rows[:, :LATENT], optimize=True)
        front, value = kv[..., :FRONT], kv[..., FRONT:]
        q = rms(normed @ w["self_attn.q_a_proj.weight"].T, w["self_attn.q_a_layernorm.weight"])
        q = (q @ w["self_attn.q_b_proj.weight"].T).reshape(len(x), HEADS, FRONT + ROPE)
        turned = rotate(q[..., FRONT:], positions)
        score = np.einsum("qhc,phc->qhp", q[..., :FRONT], front, optimize=True)
        score += np.einsum("qhc,pc->qhp", turned, rows[:, LATENT:], optimize=True)
        score = np.where(see[:, None], score / np.sqrt(FRONT + ROPE), -np.inf)
        sink = np.tile(w["self_attn.learnable_sink_param"][None, :, None], (len(x), 1, 1))
        score = np.concatenate([score, sink], -1)
        weight = np.exp(score - score.max(-1, keepdims=True))
        weight /= weight.sum(-1, keepdims=True)
        read = np.einsum("qhp,phc->qhc", weight[..., :-1], value, optimize=True).reshape(len(x), -1)
        read *= sigmoid(normed @ w["self_attn.linear_gate.weight"].T)
        x = x + rms(read @ w["self_attn.o_proj.weight"].T, w["self_attn.post_proj_norm.weight"])
        y = rms(x, w["post_attention_layernorm.weight"])
        y = silu(y @ w["mlp.gate_proj.weight"].T) * (y @ w["mlp.up_proj.weight"].T)
        return x + y @ w["mlp.down_proj.weight"].T, weight[..., -1].mean()


def write(path, tensors):
    with open(path, "wb") as out:
        for name, x in tensors.items():
            x = np.asarray(x)
            out.write(struct.pack(f"<I{len(name)}sI{x.ndim}I", len(name), name.encode(), x.ndim, *x.shape))
            out.write(x.astype("<f4").tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--vocab", type=int, default=1024)
    args = ap.parse_args()
    w = Weights(args.weights)
    layers = [Layer(w, i) for i in range(LAYERS)]
    n, vocab = 3072, args.vocab
    for number, (case, source) in enumerate(CASES.items()):
        rng = np.random.default_rng(1000 + number)
        # What the reference is given is fp32, so this is computed from the same.
        normal = lambda *shape: rng.normal(size=shape).astype(np.float32).astype(np.float64)
        length = source + 1
        embedding, mask, head = normal(vocab, n) * 0.05, normal(n) * 0.05, normal(vocab, n) * 0.02
        hidden, last = normal(n), int(rng.integers(vocab))
        own = source // POOL
        picks = np.arange(own) if own <= PICKS else np.sort(rng.choice(own, PICKS, replace=False))
        allowed = np.isin(np.arange(length) // POOL, picks) | (np.arange(length) // POOL == own)

        fused = np.concatenate([rms(embedding[last], w("mtp_fusion.enorm.weight")),
                                rms(hidden, w("mtp_fusion.hnorm.weight"))])
        fused = w("mtp_fusion.eh_proj.weight") @ fused
        x = np.stack([embedding[last]] + [mask] * (ROWS - 1))
        for row, gate in enumerate(("gate", "gate1", "gate2")):
            x[row] += w(f"mtp_fusion.{gate}") * fused
        out = {"source": [source], "last": [last], "picks": picks, "embedding": embedding,
               "mask": mask, "head": head, "hidden": hidden, "fused": x}
        positions, caches, after, sunk = np.arange(length, length + ROWS), [], [], []
        for layer in layers:
            states = rms(normal(length, n), layer.w["input_layernorm.weight"])
            cache = layer.cache_rows(states, np.arange(length)).astype(np.float32)
            x, sink = layer(x, cache.astype(np.float64), allowed, positions)
            caches.append(cache)
            after.append(x)
            sunk.append(float(sink))
        out["caches"], out["layers"] = np.stack(caches), np.stack(after)
        x = rms(x, w("final_norm.weight"))
        out["output"] = x

        before, tokens, lows, logits, sure = last, [], [], [], []
        for slot in range(ROWS):
            joined = np.concatenate([rms(x[slot], w("logit_correction.hidden_norm.weight")),
                                     rms(embedding[before], w("logit_correction.embed_norm.weight"))])
            low = silu(w("logit_correction.gate_proj.weight") @ joined)
            low = w("logit_correction.down_proj.weight") @ (low * (w("logit_correction.up_proj.weight") @ joined))
            low = low * w("logit_correction.slot_scale")[slot]
            row = head @ x[slot] + w("logit_correction.out_proj.weight")[:vocab] @ low
            before = int(row.argmax())
            tokens.append(before)
            lows.append(low)
            logits.append(row)
            sure.append(sigmoid(w("confidence_head.proj.weight")[0] @ np.concatenate([x[slot], low])
                                + w("confidence_head.proj.bias")[0]))
        out |= {"tokens": tokens, "lows": lows, "logits": logits, "confidence": sure}
        write(args.out / f"dfly-{case}.bin", out)
        shares = ", ".join(f"{s:.2f}" for s in sunk)
        print(f"{case}: source {source}, tokens {tokens}, sinks' share by layer {shares}, "
              f"confidence {np.round(sure, 3).tolist()}")


if __name__ == "__main__":
    main()
