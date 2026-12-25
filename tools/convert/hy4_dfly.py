#!/usr/bin/env python3
"""Hy4.1-flash's drafter, DFly2.1, as a GGUF of its own.

The publisher ships it in the last shard of the bf16 checkpoint
(`tencent/Hy4.1-flash`, `model-00132-of-00132.safetensors`, 91 tensors named
`model.dfly_layers.*`) and describes it by the `dfly_*` keys of that
repository's `config.json`; no GGUF of the model carries it. This reads those
two files and writes what `llmcuda_model::DflyConfig` reads:

- matrices in Q8_0 (as `quantize_row_q8_0_ref` rounds) or as the bf16 they
  are; everything of one dimension in fp32;
- `kv_b_proj` taken apart into `attn_k_b`, a matrix a head from the 192
  unrotated query channels to the 512 of the latent, and `attn_v_b`, one a
  head from the latent to 256 value channels: the layout the target's own
  GGUF has (its rows are 192 key rows and 256 value rows of a head, then the
  next head's);
- the three gates of `mtp_fusion` as one tensor, a row a slot.

A drafter with a part this engine does not run is refused, by its config.

    uv run --with numpy python -I tools/convert/hy4_dfly.py \\
        --weights model-00132-of-00132.safetensors --config config.json \\
        --out Hy4.1-flash-DFly2.1-Q8_0.gguf
"""

import argparse
import json
import mmap
import struct
import sys

import numpy as np

ALIGN = 32
F32, Q8_0, BF16 = 0, 8, 30
PREFIX = "model.dfly_layers."
HEADS, QUERY, ROPE, VALUE = "num_attention_heads", "qk_head_dim", "qk_rope_head_dim", "v_head_dim"

# A layer's tensors but for `kv_b_proj`.
LAYER = {
    "input_layernorm.weight": "attn_norm.weight",
    "self_attn.q_a_proj.weight": "attn_q_a.weight",
    "self_attn.q_a_layernorm.weight": "attn_q_a_norm.weight",
    "self_attn.q_b_proj.weight": "attn_q_b.weight",
    "self_attn.kv_a_proj_with_mqa.weight": "attn_kv_a_mqa.weight",
    "self_attn.kv_a_layernorm.weight": "attn_kv_a_norm.weight",
    "self_attn.learnable_sink_param": "attn_sinks.weight",
    "self_attn.linear_gate.weight": "attn_gate.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.post_proj_norm.weight": "post_attention_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}
REST = {
    "final_norm.weight": "output_norm.weight",
    "mtp_fusion.enorm.weight": "fusion.enorm.weight",
    "mtp_fusion.hnorm.weight": "fusion.hnorm.weight",
    "mtp_fusion.eh_proj.weight": "fusion.eh_proj.weight",
    "logit_correction.hidden_norm.weight": "corr.hidden_norm.weight",
    "logit_correction.embed_norm.weight": "corr.embed_norm.weight",
    "logit_correction.gate_proj.weight": "corr.ffn_gate.weight",
    "logit_correction.up_proj.weight": "corr.ffn_up.weight",
    "logit_correction.down_proj.weight": "corr.ffn_down.weight",
    "logit_correction.out_proj.weight": "corr.output.weight",
    "logit_correction.slot_scale": "corr.slot_scale.weight",
    "confidence_head.proj.weight": "confidence.weight",
    "confidence_head.proj.bias": "confidence.bias",
}


class Safetensors:
    """The directory of a safetensors file over a read-only map of it."""

    def __init__(self, path):
        self.file = open(path, "rb")
        self.map = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        (n,) = struct.unpack_from("<Q", self.map, 0)
        self.header = json.loads(self.map[8 : 8 + n])
        self.header.pop("__metadata__", None)
        self.data = 8 + n

    def read(self, name):
        """A bf16 tensor, as fp32."""
        info = self.header[name]
        if info["dtype"] != "BF16":
            raise SystemExit(f"{name}: {info['dtype']}, expected BF16")
        at, end = info["data_offsets"]
        raw = np.frombuffer(self.map, dtype="<u2", count=(end - at) // 2, offset=self.data + at)
        return (raw.astype(np.uint32) << 16).view(np.float32).reshape(info["shape"])


def q8_0(x):
    """ggml's `quantize_row_q8_0_ref` over the last axis."""
    if x.shape[-1] % 32:
        raise SystemExit(f"a row of {x.shape[-1]} is not whole Q8_0 blocks")
    blocks = x.reshape(-1, 32)
    d = np.abs(blocks).max(axis=1) / np.float32(127)
    inverse = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d != 0)
    scaled = (blocks * inverse[:, None]).astype(np.float64)
    out = np.empty((len(blocks), 34), dtype=np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    # roundf: halves away from zero.
    codes = np.copysign(np.floor(np.abs(scaled) + 0.5), scaled)
    out[:, 2:] = codes.astype(np.int8).view(np.uint8)
    return out.tobytes()


def bf16(x):
    return (x.view(np.uint32) >> 16).astype("<u2").tobytes()


def named(weights, config):
    """Every tensor of the drafter under its GGUF name, one at a time."""
    seen = set()

    def take(name):
        seen.add(PREFIX + name)
        return weights.read(PREFIX + name)

    text = config["text_config"]
    heads, value = text[HEADS], text[VALUE]
    front = text[QUERY] - text[ROPE]
    for i in range(config["dfly_num_hidden_layers"]):
        for name, to in LAYER.items():
            yield f"blk.{i}.{to}", take(f"{i}.{name}")
        both = take(f"{i}.self_attn.kv_b_proj.weight")
        both = both.reshape(heads, front + value, text["kv_lora_rank"])
        yield f"blk.{i}.attn_k_b.weight", np.ascontiguousarray(both[:, :front].transpose(0, 2, 1))
        yield f"blk.{i}.attn_v_b.weight", np.ascontiguousarray(both[:, front:])
    gates = [take(f"mtp_fusion.{name}") for name in ("gate", "gate1", "gate2")]
    yield "fusion.gates.weight", np.stack(gates)
    for name, to in REST.items():
        yield to, take(name).squeeze() if name == "confidence_head.proj.weight" else take(name)
    left = weights.header.keys() - seen
    if left:
        raise SystemExit(f"tensors this has no place for: {sorted(left)}")


def check(config):
    """Refuse what the engine has no path for."""
    expected = {
        "dfly_attn_causal": True,
        "dfly_attn_post_proj_norm": True,
        "dfly_context_local_window": None,
        "dfly_enable_confidence_head": True,
        "dfly_confidence_head_with_lc": True,
        "dfly_enable_hidden_correction": False,
        "dfly_enable_ihc": False,
        "dfly_enable_logit_correction": True,
        "dfly_has_own_lm_head": False,
        "dfly_mlp_type": "dense",
        "dfly_mtp_fusion": "fuse012",
        "dfly_sample_from_anchor": True,
        "dfly_target_index_layer": config["dfly_target_kv_layers"],
    }
    for key, value in expected.items():
        if config[key] != value:
            raise SystemExit(f"{key} is {config[key]!r}, and only {value!r} is supported")
    text = config["text_config"]
    if not (text["gated_mla"] and text["gating_type"] == "elementwise" and text["learnable_sink"]):
        raise SystemExit("only latent attention with a sink and an elementwise gate is supported")


def metadata(config):
    """`(key, GGUF type, value)`. The layers are the target's from zero on."""
    text = config["text_config"]
    rope = text["rope_parameters"]["deepseek_sparse_attention"]
    a = "dfly."
    return [
        ("general.architecture", "str", "dfly"),
        ("general.name", "str", "Hy4.1-flash DFly2.1"),
        ("general.alignment", "u32", ALIGN),
        (a + "target_architecture", "str", text["model_type"]),
        (a + "block_count", "u32", config["dfly_num_hidden_layers"]),
        (a + "embedding_length", "u32", text["hidden_size"]),
        (a + "feed_forward_length", "u32", config["dfly_intermediate_size"]),
        (a + "vocab_size", "u32", text["vocab_size"]),
        (a + "attention.head_count", "u32", text[HEADS]),
        (a + "attention.key_length_mla", "u32", text[QUERY]),
        (a + "attention.value_length_mla", "u32", text[VALUE]),
        (a + "attention.q_lora_rank", "u32", text["q_lora_rank"]),
        (a + "attention.kv_lora_rank", "u32", text["kv_lora_rank"]),
        (a + "attention.layer_norm_rms_epsilon", "f32", config["dfly_rms_norm_eps"]),
        (a + "rope.dimension_count", "u32", text[ROPE]),
        (a + "rope.freq_base", "f32", rope["rope_theta"]),
        (a + "block_size", "u32", config["dfly_block_size"]),
        (a + "target_layers", "i32s", config["dfly_target_kv_layers"]),
        (a + "target_top_k", "u32", config["dfly_target_index_topk"]),
        (a + "fusion", "str", config["dfly_mtp_fusion"]),
        (a + "sample_from_anchor", "bool", config["dfly_sample_from_anchor"]),
        (a + "logit_correction.rank", "u32", config["dfly_logit_correction_rank"]),
        (a + "logit_correction.feed_forward_length", "u32",
         config["dfly_logit_correction_intermediate_size"]),
        (a + "logit_correction.slots", "u32", config["dfly_logit_correction_num_slots"]),
        ("tokenizer.ggml.mask_token_id", "u32", config["dfly_mask_token_id"]),
    ]


def string(s):
    return struct.pack("<Q", len(s.encode())) + s.encode()


def field(key, kind, value):
    head = string(key)
    if kind == "str":
        return head + struct.pack("<I", 8) + string(value)
    if kind == "i32s":
        return head + struct.pack(f"<IIQ{len(value)}i", 9, 5, len(value), *value)
    code, fmt = {"u32": (4, "I"), "f32": (6, "f"), "bool": (7, "?")}[kind]
    return head + struct.pack("<I" + fmt, code, value)


def padded(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="the checkpoint's shard with the drafter")
    ap.add_argument("--config", required=True, help="the checkpoint's config.json")
    ap.add_argument("--type", choices=("q8_0", "bf16"), default="q8_0", help="of the matrices")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.config) as f:
        config = json.load(f)
    check(config)
    weights = Safetensors(args.weights)

    # The directory comes before the data, so shapes are gone through once
    # first; the map makes that cheap.
    plan, offset = [], 0
    for name, x in named(weights, config):
        kind = F32 if x.ndim == 1 or name.startswith("fusion.gates") else (
            Q8_0 if args.type == "q8_0" else BF16)
        size = {F32: 4 * x.size, Q8_0: x.size // 32 * 34, BF16: 2 * x.size}[kind]
        plan.append((name, x.shape, kind, offset, size))
        offset += padded(size)

    kv = metadata(config)
    with open(args.out, "xb") as out:
        out.write(struct.pack("<4sIQQ", b"GGUF", 3, len(plan), len(kv)))
        for entry in kv:
            out.write(field(*entry))
        for name, shape, kind, at, _ in plan:
            out.write(string(name))
            out.write(struct.pack(f"<I{len(shape)}Q", len(shape), *reversed(shape)))
            out.write(struct.pack("<IQ", kind, at))
        out.write(b"\0" * (padded(out.tell()) - out.tell()))
        base = out.tell()
        for (name, x), (planned, _, kind, at, size) in zip(named(weights, config), plan):
            assert name == planned and out.tell() == base + at
            data = {F32: lambda v: v.astype("<f4").tobytes(), Q8_0: q8_0, BF16: bf16}[kind](x)
            assert len(data) == size, name
            out.write(data)
            out.write(b"\0" * (padded(size) - size))
        print(f"{args.out}: {len(plan)} tensors, {out.tell() / 1e9:.3f} GB")


if __name__ == "__main__":
    sys.exit(main())
