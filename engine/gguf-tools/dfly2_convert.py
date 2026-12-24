#!/usr/bin/env python3
"""Build the DFly2 drafter GGUF from the HY4-Flash checkpoint.

DFly2 is HY4-Flash's speculative drafter: five MLA layers that attend over the
target's own KV cache and indexer picks of the sparse target layers (25, 29,
33, 37 and 41), an MTP fusion of the token embedding with the target hidden
state, a hidden-correction MLP, a confidence head and a final norm. It drafts
a block of seven positions: the bonus token plus six mask tokens. It has no
embedding and no output head of its own; it uses the target's.

The weights ship as `model.dfly_layers.*` in tencent/Hy4-flash shard
model-00148-of-00148.safetensors, under the Tencent Hy License.

Usage:
  dfly2_convert.py CONFIG.json SHARD.safetensors OUT.gguf [--bf16] [--overwrite] [--name NAME]

  Matrices are stored as Q8_0; --bf16 keeps untransformed matrices in their
  published BF16 representation. The split attn_k_b and attn_v_b and the
  folded mtp_fusion.eh_proj are Q8_0 in either mode.

Layout follows the ds4 conventions: a matrix [out, in] is stored with GGUF
dims [in, out] and its rows unchanged; vectors and confidence-head tensors
are F32. kv_b_proj is split per head into attn_k_b [192, 512, heads] (each
head's key rows transposed) and attn_v_b [512, 256, heads], as the HY4 target
GGUF stores them. The MTP fusion gate is folded into eh_proj: row r becomes
gate[r] * eh_proj[r, :], computed in float32.

The ways it can be wrong, each checked before the tool reports success:

  1. The config is not the drafter the engine runs: five layers, slot0
     fusion, hidden correction on, no local context window, sparse target
     layers inside the target, index top-k 2048.
  2. A source tensor has the wrong shape, dtype or payload span: every
     drafter tensor is checked against the config, including the folded gate.
     Overlapping consumed spans and unexpected or missing drafter tensors
     are refused.
  3. A tensor's bytes change in conversion: BF16 pass-through is compared
     with the source bytes; F32 vectors must equal the BF16 values exactly;
     Q8_0 matrices must be finite and every dequantized value must be within
     half a quant step of the float32 values quantized (the folded and split
     tensors against their computed float32 values).
  4. The header does not describe the data: the output is parsed again, its
     tensor names, shapes, types and metadata are compared with the plan, and
     every data offset must sit on the alignment.
  5. A half-written file is left where a loader would find it: the output is
     written as OUT.partial and renamed only after the checks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm53_quantize import (  # noqa: E402
    GGUF_ALIGNMENT,
    QTYPE_BF16,
    QTYPE_F32,
    QTYPE_NAMES,
    QTYPE_Q8_0,
    align,
    kv_bool,
    kv_f32,
    kv_string,
    kv_u32,
    kv_u32_array,
    pack_string,
)
from gguf_bf16_to_q8_0 import f32_to_q8_0, parse  # noqa: E402

ARCH = "dfly2"
SRC = "model.dfly_layers."
LAYERS = 5
FFN = 9216
BLOCK = 7
TOPK = 2048


def fail(message):
    sys.exit(f"dfly2_convert: {message}")


def read_exact(f, size, name):
    raw = f.read(size)
    if len(raw) != size:
        fail(f"{name}: short read ({len(raw)} of {size} bytes)")
    return raw


def read_safetensors(f, expect):
    n = struct.unpack("<Q", read_exact(f, 8, f"{f.name}: header length"))[0]
    base = 8 + n
    size = os.fstat(f.fileno()).st_size
    if n > 1 << 28:
        fail(f"{f.name}: unreasonable header length {n}")
    if base > size:
        fail(f"{f.name}: header extends beyond the file")
    header = json.loads(read_exact(f, n, f"{f.name}: header"))
    if not isinstance(header, dict):
        fail(f"{f.name}: expected a safetensors header object")
    extra = sorted(name for name in header if name.startswith(SRC) and name not in expect)
    if extra:
        fail(f"unexpected source tensor {extra[0]} ({len(extra)} in all)")
    tensors = {}
    spans = []
    for name, (shape, _) in expect.items():
        info = header.get(name)
        if not isinstance(info, dict):
            fail(f"missing or invalid source tensor {name}")
        actual_shape = info.get("shape")
        if actual_shape != shape or any(type(dim) is not int for dim in actual_shape):
            fail(f"{name}: shape {actual_shape}, config implies {shape}")
        if info.get("dtype") != "BF16":
            fail(f"{name}: dtype {info.get('dtype')}, expected BF16")
        offsets = info.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(pos) is not int for pos in offsets):
            fail(f"{name}: invalid data_offsets {offsets}")
        start, end = offsets
        if not 0 <= start <= end <= size - base:
            fail(f"{name}: data span [{start}, {end}) is outside the shard payload")
        nbytes = 2 * math.prod(shape)
        if end - start != nbytes:
            fail(f"{name}: BF16 shape {shape} needs {nbytes} bytes, got {end - start}")
        tensors[name] = {"offset": base + start, "nbytes": nbytes}
        if nbytes:
            spans.append((start, end, name))
    spans.sort()
    for (_, end, name), (next_start, _, next_name) in zip(spans, spans[1:]):
        if next_start < end:
            fail(f"{next_name}: data span overlaps {name}")
    return tensors


def read_tensor(f, info, name):
    f.seek(info["offset"])
    return read_exact(f, info["nbytes"], name)


def field(cfg, key):
    if key in cfg:
        return cfg[key]
    text = cfg.get("text_config") or {}
    if key in text:
        return text[key]
    fail(f"config has no {key}")


def check_config(cfg):
    c = {k: field(cfg, k) for k in (
        "hidden_size", "num_attention_heads", "q_lora_rank", "kv_lora_rank",
        "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "vocab_size",
        "rms_norm_eps", "num_hidden_layers", "dfly_num_hidden_layers",
        "dfly_mtp_fusion", "dfly_enable_hidden_correction", "dfly_mask_token_id",
        "dfly_target_index_layer", "dfly_target_kv_layers", "dfly_target_index_topk")}
    c["dfly_context_local_window"] = cfg.get(
        "dfly_context_local_window", (cfg.get("text_config") or {}).get("dfly_context_local_window"))
    if c["dfly_num_hidden_layers"] != LAYERS:
        fail(f"dfly_num_hidden_layers {c['dfly_num_hidden_layers']}: the engine runs {LAYERS}")
    if c["dfly_mtp_fusion"] != "slot0":
        fail(f"dfly_mtp_fusion {c['dfly_mtp_fusion']!r}: the engine runs slot0")
    if c["dfly_enable_hidden_correction"] is not True:
        fail("hidden correction off: the engine runs it on")
    if c["dfly_context_local_window"] is not None:
        fail(f"dfly_context_local_window {c['dfly_context_local_window']}: the engine runs none")
    if c["dfly_target_index_topk"] != TOPK:
        fail(f"dfly_target_index_topk {c['dfly_target_index_topk']}: the engine reads the target's top {TOPK}")
    for key in ("dfly_target_index_layer", "dfly_target_kv_layers"):
        ids = c[key]
        if len(ids) != LAYERS or any(not 0 <= i < c["num_hidden_layers"] for i in ids):
            fail(f"{key} {ids}: not {LAYERS} target layers below {c['num_hidden_layers']}")
        types = field(cfg, "layer_types")
        if any(types[i] != "deepseek_sparse_attention" for i in ids):
            fail(f"{key} {ids}: not all sparse-attention target layers")
    return c


def expected_tensors(c):
    h = c["hidden_size"]
    nh = c["num_attention_heads"]
    ql = c["q_lora_rank"]
    kl = c["kv_lora_rank"]
    nope = c["qk_nope_head_dim"]
    rope = c["qk_rope_head_dim"]
    vd = c["v_head_dim"]
    qd = nope + rope
    out = {}
    for i in range(LAYERS):
        s = f"{SRC}{i}."
        d = f"blk.{i}."
        out.update({
            s + "input_layernorm.weight": ([h], [(d + "attn_norm.weight", "vector")]),
            s + "self_attn.q_a_proj.weight": ([ql, h], [(d + "attn_q_a.weight", "matrix")]),
            s + "self_attn.q_a_layernorm.weight": ([ql], [(d + "attn_q_a_norm.weight", "vector")]),
            s + "self_attn.q_b_proj.weight": ([nh * qd, ql], [(d + "attn_q_b.weight", "matrix")]),
            s + "self_attn.kv_a_proj_with_mqa.weight":
                ([kl + rope, h], [(d + "attn_kv_a_mqa.weight", "matrix")]),
            s + "self_attn.kv_a_layernorm.weight": ([kl], [(d + "attn_kv_a_norm.weight", "vector")]),
            s + "self_attn.kv_b_proj.weight":
                ([nh * (nope + vd), kl], [(d + "attn_k_b.weight", "k_b"), (d + "attn_v_b.weight", "v_b")]),
            s + "self_attn.learnable_sink_param": ([nh], [(d + "attn_sinks.weight", "vector")]),
            s + "self_attn.linear_gate.weight": ([nh * vd, h], [(d + "attn_gate.weight", "matrix")]),
            s + "self_attn.o_proj.weight": ([h, nh * vd], [(d + "attn_output.weight", "matrix")]),
            s + "self_attn.post_proj_norm.weight": ([h], [(d + "post_attention_norm.weight", "vector")]),
            s + "post_attention_layernorm.weight": ([h], [(d + "ffn_norm.weight", "vector")]),
            s + "mlp.gate_proj.weight": ([FFN, h], [(d + "ffn_gate.weight", "matrix")]),
            s + "mlp.up_proj.weight": ([FFN, h], [(d + "ffn_up.weight", "matrix")]),
            s + "mlp.down_proj.weight": ([h, FFN], [(d + "ffn_down.weight", "matrix")]),
        })
    out.update({
        SRC + "final_norm.weight": ([h], [("output_norm.weight", "vector")]),
        SRC + "mtp_fusion.enorm.weight": ([h], [("mtp_fusion.enorm.weight", "vector")]),
        SRC + "mtp_fusion.hnorm.weight": ([h], [("mtp_fusion.hnorm.weight", "vector")]),
        SRC + "mtp_fusion.eh_proj.weight": ([h, 2 * h], [("mtp_fusion.eh_proj.weight", "eh_proj")]),
        SRC + "mtp_fusion.gate": ([h], []),
        SRC + "hidden_correction.hidden_norm.weight":
            ([h], [("hidden_correction.hidden_norm.weight", "vector")]),
        SRC + "hidden_correction.embed_norm.weight":
            ([h], [("hidden_correction.embed_norm.weight", "vector")]),
        SRC + "hidden_correction.gate_proj.weight": ([h, 2 * h], [("hidden_correction.gate.weight", "matrix")]),
        SRC + "hidden_correction.up_proj.weight": ([h, 2 * h], [("hidden_correction.up.weight", "matrix")]),
        SRC + "hidden_correction.down_proj.weight": ([h, h], [("hidden_correction.down.weight", "matrix")]),
        SRC + "confidence_head.proj.weight": ([1, h], [("confidence_head.weight", "vector")]),
        SRC + "confidence_head.proj.bias": ([1], [("confidence_head.bias", "vector")]),
    })
    return out


def metadata(c, name):
    return [
        kv_string("general.architecture", ARCH),
        kv_string("general.name", name),
        kv_u32("general.alignment", GGUF_ALIGNMENT),
        kv_u32(f"{ARCH}.block_count", LAYERS),
        kv_u32(f"{ARCH}.embedding_length", c["hidden_size"]),
        kv_u32(f"{ARCH}.feed_forward_length", FFN),
        kv_u32(f"{ARCH}.attention.head_count", c["num_attention_heads"]),
        kv_u32(f"{ARCH}.attention.q_lora_rank", c["q_lora_rank"]),
        kv_u32(f"{ARCH}.attention.kv_lora_rank", c["kv_lora_rank"]),
        kv_u32(f"{ARCH}.attention.key_length", c["qk_nope_head_dim"] + c["qk_rope_head_dim"]),
        kv_u32(f"{ARCH}.attention.key_length_mla", c["qk_nope_head_dim"]),
        kv_u32(f"{ARCH}.attention.value_length", c["v_head_dim"]),
        kv_u32(f"{ARCH}.rope.dimension_count", c["qk_rope_head_dim"]),
        kv_f32(f"{ARCH}.attention.layer_norm_rms_epsilon", float(c["rms_norm_eps"])),
        kv_u32(f"{ARCH}.vocab_size", c["vocab_size"]),
        kv_u32(f"{ARCH}.block_size", BLOCK),
        kv_u32(f"{ARCH}.mask_token_id", c["dfly_mask_token_id"]),
        kv_u32(f"{ARCH}.target_layer_count", c["num_hidden_layers"]),
        kv_u32_array(f"{ARCH}.target_index_layers", list(c["dfly_target_index_layer"])),
        kv_u32_array(f"{ARCH}.target_kv_layers", list(c["dfly_target_kv_layers"])),
        kv_u32(f"{ARCH}.target_index_topk", c["dfly_target_index_topk"]),
        kv_bool(f"{ARCH}.attention.causal", True),
        kv_bool(f"{ARCH}.hidden_correction", c["dfly_enable_hidden_correction"]),
        kv_string(f"{ARCH}.mtp_fusion", c["dfly_mtp_fusion"]),
    ]


def bf16_to_f32(raw):
    return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def plan_tensors(expect, c, bf16):
    nh = c["num_attention_heads"]
    kl = c["kv_lora_rank"]
    plan = []
    offset = 0
    for name, (shape, outs) in expect.items():
        for gguf_name, kind in outs:
            if kind == "vector":
                qtype = QTYPE_F32
                dims = list(reversed(shape))
            elif kind == "k_b":
                qtype = QTYPE_Q8_0
                dims = [c["qk_nope_head_dim"], kl, nh]
            elif kind == "v_b":
                qtype = QTYPE_Q8_0
                dims = [kl, c["v_head_dim"], nh]
            elif kind == "eh_proj":
                qtype = QTYPE_Q8_0
                dims = list(reversed(shape))
            else:
                qtype = QTYPE_BF16 if bf16 else QTYPE_Q8_0
                dims = list(reversed(shape))
            if qtype == QTYPE_Q8_0 and dims[0] % 32:
                fail(f"{gguf_name}: width {dims[0]} cannot be Q8_0")
            n = math.prod(dims)
            nbytes = {QTYPE_F32: 4 * n, QTYPE_BF16: 2 * n, QTYPE_Q8_0: n // 32 * 34}[qtype]
            plan.append({
                "src": name, "name": gguf_name, "kind": kind, "qtype": qtype,
                "dims": dims, "offset": offset, "nbytes": nbytes,
            })
            offset += align(nbytes)
    return plan


def source_values(item, raw, c, gate):
    if item["qtype"] == QTYPE_BF16:
        return None
    values = bf16_to_f32(raw)
    nh = c["num_attention_heads"]
    nope = c["qk_nope_head_dim"]
    kl = c["kv_lora_rank"]
    if item["kind"] == "k_b":
        heads = values.reshape(nh, -1, kl)
        return np.ascontiguousarray(heads[:, :nope, :].transpose(0, 2, 1)).reshape(-1)
    if item["kind"] == "v_b":
        heads = values.reshape(nh, -1, kl)
        return np.ascontiguousarray(heads[:, nope:, :]).reshape(-1)
    if item["kind"] == "eh_proj":
        rows = values.reshape(item["dims"][1], item["dims"][0])
        return (rows * gate[:, None]).astype(np.float32).reshape(-1)
    return values


def encode(item, raw, values):
    if item["qtype"] == QTYPE_BF16:
        return raw
    if item["qtype"] == QTYPE_F32:
        return values.astype("<f4").tobytes()
    return f32_to_q8_0(values.reshape(-1, item["dims"][0]))


def verify_q8(original, data):
    blocks = original.reshape(-1, 32)
    q = np.frombuffer(data, dtype=np.uint8).reshape(-1, 34)
    d = q[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(-1)
    qs = q[:, 2:].copy().view(np.int8).astype(np.float32)
    deq = qs * d[:, None]
    exact_d = np.abs(blocks).max(axis=1) / np.float32(127.0)
    tol = 0.5 * exact_d + 128.0 * np.abs(d - exact_d) + 1e-12
    err = np.abs(deq - blocks).max(axis=1)
    good = np.isfinite(exact_d)
    good &= np.isfinite(d)
    good &= np.isfinite(err)
    good &= np.isfinite(tol)
    good &= err <= tol
    return None if good.all() else int(good.argmin())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("shard")
    ap.add_argument("out")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--name", default="Hy4-flash-DFly2")
    args = ap.parse_args()

    c = check_config(json.load(open(args.config)))
    with open(args.shard, "rb") as sf:
        convert(args, c, sf)


def convert(args, c, sf):
    expect = expected_tensors(c)
    src = read_safetensors(sf, expect)
    plan = plan_tensors(expect, c, args.bf16)
    kvs = metadata(c, args.name)

    header = b"".join(kvs)
    infos = b"".join(
        pack_string(t["name"]) + struct.pack("<I", len(t["dims"]))
        + struct.pack(f"<{len(t['dims'])}Q", *t["dims"])
        + struct.pack("<IQ", t["qtype"], t["offset"])
        for t in plan)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(plan), len(kvs)) + header + infos
    data_start = align(len(head))

    if os.path.exists(args.out) and not args.overwrite:
        fail(f"{args.out} exists; pass --overwrite")
    gate_name = SRC + "mtp_fusion.gate"
    gate = bf16_to_f32(read_tensor(sf, src[gate_name], gate_name))
    partial = args.out + ".partial"
    with open(partial, "wb") as f:
        f.write(head)
        f.write(bytes(data_start - len(head)))
        for t in plan:
            if f.tell() != data_start + t["offset"]:
                fail(f"{t['name']}: write position does not match its planned offset")
            raw = read_tensor(sf, src[t["src"]], t["src"])
            values = source_values(t, raw, c, gate)
            data = encode(t, raw, values)
            if len(data) != t["nbytes"]:
                fail(f"{t['name']}: encoded {len(data)} bytes, planned {t['nbytes']}")
            if t["qtype"] == QTYPE_F32:
                if not np.array_equal(np.frombuffer(data, dtype="<f4"), bf16_to_f32(raw)):
                    fail(f"{t['name']}: F32 values differ from the BF16 source")
            elif t["qtype"] == QTYPE_Q8_0:
                bad = verify_q8(values, data)
                if bad is not None:
                    fail(f"{t['name']}: Q8_0 block {bad} is nonfinite or outside half a quant step")
            f.write(data)
            f.write(bytes(align(t["nbytes"]) - t["nbytes"]))
            print(f"{t['name']:<40} {QTYPE_NAMES[t['qtype']]:<5} {t['nbytes'] / (1 << 20):9.1f} MiB",
                  file=sys.stderr)
        f.flush()
        os.fsync(f.fileno())

    parsed = parse(partial)
    got = {t["name"]: t for t in parsed["tensors"]}
    if len(got) != len(plan):
        fail(f"output has {len(got)} tensors, planned {len(plan)}")
    for t in plan:
        g = got.get(t["name"])
        if g is None or g["dims"] != t["dims"] or g["type"] != t["qtype"] or \
                g["offset"] != t["offset"] or g["bytes"] != t["nbytes"]:
            fail(f"{t['name']}: parsed header does not match the plan")
        if (parsed["data_start"] + g["offset"]) % GGUF_ALIGNMENT:
            fail(f"{t['name']}: data offset is not aligned")
    if parsed["data_start"] != data_start:
        fail("parsed data start does not match the written one")
    with open(partial, "rb") as f:
        if f.read(len(head)) != head:
            fail("written header does not match the planned metadata and tensor table")
        for t in plan:
            if t["qtype"] != QTYPE_BF16:
                continue
            info = src[t["src"]]
            for frac in (0.0, 0.5, 1.0):
                at = min(int(info["nbytes"] * frac), info["nbytes"] - 4096) & ~1
                at = max(at, 0)
                size = min(4096, info["nbytes"] - at)
                sf.seek(info["offset"] + at)
                f.seek(data_start + t["offset"] + at)
                if read_exact(sf, size, t["src"]) != read_exact(f, size, t["name"]):
                    fail(f"{t['name']}: BF16 bytes differ from the source at {at}")
    os.replace(partial, args.out)
    total = os.path.getsize(args.out)
    print(f"wrote {args.out}: {len(plan)} tensors, {total / (1 << 30):.2f} GiB, "
          f"target layers {c['dfly_target_index_layer']} of {c['num_hidden_layers']}, block {BLOCK}")


if __name__ == "__main__":
    main()
