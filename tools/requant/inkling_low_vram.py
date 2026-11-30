#!/usr/bin/env python3
"""Assemble a low-VRAM Inkling 2 Mini GGUF: IQ2_S gate/up experts, and Q2_0
down experts on the layers that tolerate it.

llama-quantize makes the IQ2_S half (see docs/MODEL.md for the command): a
"stage" file whose gate/up experts are IQ2_S and whose down experts are all
NVFP4. A down expert's rows are 1,152 long, which no 256-element format
divides, so below NVFP4 the only ggml type left for it is Q2_0 - and
llama.cpp's Q2_0 quantizer takes a block's scale from its largest magnitude,
which leaves the codes of a bell-shaped block almost all zero. This script
quantizes the chosen layers' down experts to Q2_0 itself, a block at a time:

    minimize  sum_i w_i (x_i - d c_i)^2,  c_i in {-1, 0, 1, 2},  d a binary16

over both signs of d (the code set is lopsided, so the sign is a choice) and
a grid of magnitudes, each refined to the least-squares d for its codes. w is
the importance matrix's column weight for the expert, the weighting
llama.cpp's own imatrix quantizers minimize under.

The source of each requantized tensor is the best copy at hand: the NVFP4 the
model ships with (layers 0-19), or the bf16 of `--source` (the UD-Q8_K_XL
file) where the shipped tensor is not NVFP4. Every other tensor, and all the
metadata, is copied from the stage file byte for byte.

Needs numpy:  uv run --with numpy tools/requant/inkling_low_vram.py ...
"""

import argparse
import mmap
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ALIGN = 32
F32, BF16, NVFP4, Q2_0 = 0, 30, 40, 42
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

# E2M1 values, doubled, by nibble (sign in bit 3): kvalues_fp4 in ggml-common.h.
FP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)


class Gguf:
    """The directory of a GGUF file over a read-only map of it."""

    def __init__(self, path):
        self.path = path
        self.file = open(path, "rb")
        self.map = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        at = 0

        def take(fmt):
            nonlocal at
            values = struct.unpack_from("<" + fmt, self.map, at)
            at += struct.calcsize("<" + fmt)
            return values

        def string():
            nonlocal at
            (n,) = take("Q")
            s = self.map[at : at + n]
            at += n
            return s

        def value(kind):
            nonlocal at
            if kind in SCALARS:
                return take(SCALARS[kind])[0]
            if kind == 8:
                return string()
            item, count = take("IQ")
            if item in SCALARS:
                size = struct.calcsize(SCALARS[item])
                at += size * count
                return None
            return [value(item) for _ in range(count)] and None

        magic, version, tensors, keys = take("4sIQQ")
        if magic != b"GGUF" or version != 3:
            raise SystemExit(f"{path}: not a GGUF v3 file")
        self.alignment = ALIGN
        for _ in range(keys):
            key = string()
            (kind,) = take("I")
            v = value(kind)
            if key == b"general.alignment":
                self.alignment = v
        self.kv_end = at
        self.counts = (tensors, keys)
        self.tensors = []
        for _ in range(tensors):
            name = string().decode()
            (nd,) = take("I")
            dims = take(f"{nd}Q")
            kind, offset = take("IQ")
            self.tensors.append([name, dims, kind, offset])
        self.data = (at + self.alignment - 1) // self.alignment * self.alignment
        ends = sorted(t[3] for t in self.tensors) + [len(self.map) - self.data]
        for t in self.tensors:
            t.append(ends[ends.index(t[3]) + 1] - t[3])
        self.by_name = {t[0]: t for t in self.tensors}

    def bytes_of(self, name):
        _, _, _, offset, span = self.by_name[name]
        return np.frombuffer(self.map, dtype=np.uint8, count=span, offset=self.data + offset)


def ue4m3(b):
    """ggml_ue4m3_to_fp32, halved: the scale the doubled E2M1 values take."""
    b = b.astype(np.int32)
    exp, man = (b >> 3) & 15, (b & 7).astype(np.float32)
    raw = np.where(exp == 0, man * 2.0**-9, (1 + man / 8) * np.exp2((exp - 7).astype(np.float32)))
    return np.where((b == 0) | (b == 0x7F), 0, raw * 0.5).astype(np.float32)


def dequantize(raw, kind, rows, k):
    """`rows x k` values of a tensor's bytes, fp32."""
    if kind == BF16:
        bits = raw.view("<u2").astype(np.uint32) << 16
        return bits.view(np.float32).reshape(rows, k)
    if kind != NVFP4:
        raise SystemExit(f"no reader for ggml type {kind}")
    blocks = raw.reshape(rows, k // 64, 36)
    scales = ue4m3(blocks[:, :, :4])
    data = blocks[:, :, 4:].reshape(rows, k // 64, 4, 8)
    out = np.empty((rows, k // 64, 4, 16), dtype=np.float32)
    out[..., :8] = FP4[data & 15]
    out[..., 8:] = FP4[data >> 4]
    return (out * scales[..., None]).reshape(rows, k)


def q2_0(x, w):
    """Blocks `x` [n, 64] under weights `w` [n, 64] -> (binary16 d [n], codes [n, 64])."""
    amax = np.abs(x).max(axis=1)
    best_err = np.full(len(x), np.inf, dtype=np.float32)
    best_d = np.zeros(len(x), dtype=np.float32)
    live = amax > 0
    safe = np.where(live, amax, 1)

    def codes_for(d):
        with np.errstate(divide="ignore", invalid="ignore"):
            c = np.rint(x / d[:, None])
        return np.clip(np.nan_to_num(c), -1, 2)

    def error(d, c):
        r = x - d[:, None] * c
        return (w * r * r).sum(axis=1)

    for sign in (1.0, -1.0):
        for t in np.geomspace(0.12, 1.0, 22, dtype=np.float32):
            d = (sign * t * safe).astype(np.float32)
            for _ in range(2):
                c = codes_for(d)
                den = (w * c * c).sum(axis=1)
                num = (w * x * c).sum(axis=1)
                d = np.where(den > 0, num / np.where(den > 0, den, 1), d).astype(np.float32)
            d = d.astype(np.float16).astype(np.float32)
            err = error(d, codes_for(d))
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_d = np.where(better, d, best_d)
    best_d = np.where(live, best_d, 0).astype(np.float32)
    return best_d.astype(np.float16), codes_for(best_d).astype(np.int8), best_err


def pack_q2_0(d, codes):
    """ggml's block_q2_0: the scale, then element j in bits 2 (j % 4) of byte j / 4."""
    q = (codes + 1).astype(np.uint8).reshape(len(d), 16, 4)
    body = q[:, :, 0] | q[:, :, 1] << 2 | q[:, :, 2] << 4 | q[:, :, 3] << 6
    out = np.empty((len(d), 18), dtype=np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(len(d), 2)
    out[:, 2:] = body
    return out


_open = {}


def _file(path):
    if path not in _open:
        _open[path] = Gguf(path)
    return _open[path]


def expert(job):
    """One expert of one tensor -> (Q2_0 bytes, weighted error, naive weighted error, energy)."""
    path, name, kind, rows, k, e, importance = job
    raw = _file(path).bytes_of(name)
    per = len(raw) // 128
    x = dequantize(raw[e * per : (e + 1) * per], kind, rows, k).reshape(-1, 64)
    w = np.tile(importance.reshape(1, k // 64, 64), (rows, 1, 1)).reshape(-1, 64)
    d, codes, err = q2_0(x, w)
    # llama.cpp's quantize_row_q2_0_ref, for the report: d = max |x|.
    amax = np.abs(x).max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        naive_codes = np.clip(np.nan_to_num(np.rint(x / amax[:, None])), -1, 2)
    naive = (w * (x - amax[:, None] * naive_codes) ** 2).sum()
    return pack_q2_0(d, codes).tobytes(), float(err.sum()), float(naive), float((w * x * x).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, help="llama-quantize output: IQ2_S gate/up, NVFP4 down")
    ap.add_argument("--source", required=True, help="UD-Q8_K_XL: the bf16 down experts of layers 20-23")
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--q2-layers", required=True, help="comma-separated layers whose down experts become Q2_0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    stage, source, imatrix = Gguf(args.stage), Gguf(args.source), Gguf(args.imatrix)
    layers = sorted({int(s) for s in args.q2_layers.split(",") if s})
    replaced = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for layer in layers:
            name = f"blk.{layer}.ffn_down_exps.weight"
            _, dims, _, _, _ = stage.by_name[name]
            k, rows, experts = dims
            if experts != 128 or k % 64:
                raise SystemExit(f"{name}: unexpected shape {dims}")
            # The shipped precision: NVFP4 where the model has it, else bf16.
            held = source.by_name[name]
            path, kind = (args.source, held[2]) if held[2] in (BF16, NVFP4) else (args.stage, NVFP4)
            sums = imatrix.bytes_of(name + ".in_sum2").view("<f4").reshape(experts, k)
            counts = imatrix.bytes_of(name + ".counts").view("<f4").reshape(experts)
            jobs = []
            for e in range(experts):
                w = sums[e] / max(counts[e], 1.0)
                # An expert the calibration never routed to has no weights;
                # and no column is left wholly unweighted.
                w = w if w.sum() > 0 else np.ones(k, dtype=np.float32)
                w = (w + 0.01 * w.mean()).astype(np.float32)
                jobs.append((path, name, kind, rows, k, e, w))
            parts = list(pool.map(expert, jobs))
            replaced[name] = b"".join(p[0] for p in parts)
            err, naive, energy = (sum(p[i] for p in parts) for i in (1, 2, 3))
            print(
                f"{name}: {'bf16' if kind == BF16 else 'nvfp4'} -> q2_0, weighted relative error "
                f"{(err / energy) ** 0.5:.4f} (max-abs scale {(naive / energy) ** 0.5:.4f})",
                flush=True,
            )

    # The stage file again, with those tensors' types, sizes and offsets.
    infos, offset, plan = bytearray(), 0, []
    for name, dims, kind, _, span in stage.tensors:
        if name in replaced:
            kind, span = Q2_0, len(replaced[name])
        infos += struct.pack("<Q", len(name)) + name.encode()
        infos += struct.pack(f"<I{len(dims)}Q", len(dims), *dims)
        infos += struct.pack("<IQ", kind, offset)
        plan.append((name, offset, span))
        offset += (span + stage.alignment - 1) // stage.alignment * stage.alignment
    with open(args.out, "wb") as out:
        out.write(stage.map[: stage.kv_end])
        out.write(infos)
        out.write(b"\0" * (-out.tell() % stage.alignment))
        base = out.tell()
        for name, at, span in plan:
            out.write(b"\0" * (base + at - out.tell()))
            if name in replaced:
                out.write(replaced[name])
            else:
                _, _, _, src, _ = stage.by_name[name]
                out.write(stage.map[stage.data + src : stage.data + src + span])
        out.write(b"\0" * (-out.tell() % stage.alignment))
        print(f"{args.out}: {out.tell() / 2**30:.2f} GiB, {len(replaced)} tensors requantized")


if __name__ == "__main__":
    sys.exit(main())
