#!/usr/bin/env python3
"""Build a DFlash 2 support GGUF from the published draft checkpoint.

DFlash 2 is a block-diffusion drafter: five Qwen3-style layers that read the
target's own hidden states (several target layers, concatenated and projected
by `fc`), propose a whole block of tokens in one pass, and pick one path
through the top candidates at each position with a low-rank selector. It has
no embedding and no output head of its own; it uses the target's.

The checkpoint is one model.safetensors plus config.json, e.g.
incoai/GLM-5.3-Flash-DFlash2, published under Apache 2.0.

Usage:
  dflash2_convert.py SRC_DIR OUT.gguf [--q8] [--overwrite]

  SRC_DIR holds config.json and model.safetensors.
  --q8 stores the large matrices as Q8_0 (half the bytes a draft pass reads);
  without it they stay BF16, byte for byte the published weights.

Layout follows the ds4 conventions: a matrix [out, in] is stored with GGUF
dims [in, out] and its rows unchanged; every 1-D vector and the convolution
base kernels are F32; the selector codebooks stay BF16 rows (the engine reads
sixteen of them per drafted position).

The ways it can be wrong, each checked before the tool reports success:

  1. The checkpoint is not DFlash 2 (DFlash 1 has no convolutions or
     selector, DSpark is another file entirely): the architecture name, the
     conv and selector settings, and every expected tensor must be present.
  2. A tensor has the wrong shape for the config: every source tensor's shape
     is derived from config.json and compared; an unexpected extra tensor is
     refused, so nothing the engine would not read is silently dropped.
  3. The target width is not what fc implies: fc's input width must be
     len(target_layer_ids) times a whole hidden size.
  4. A tensor's bytes change in conversion: BF16 pass-through is compared
     with the source bytes; F32 vectors must equal the BF16 values exactly;
     Q8_0 matrices are dequantized and every value must be within half a
     quant step of the original plus the fp16 rounding of that step.
  5. The header does not describe the data: the output is parsed again, its
     tensor names, shapes, types and metadata are compared with the plan, and
     every data offset must sit on the alignment.
  6. A half-written file is left where a loader would find it: the output is
     written as OUT.partial and renamed only after the checks.
"""

from __future__ import annotations

import argparse
import json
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

ARCH = "dflash2"


def fail(message):
    sys.exit(f"dflash2_convert: {message}")


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 1 << 28:
            fail(f"{path}: unreasonable header length {n}")
        header = json.loads(f.read(n))
    base = 8 + n
    header.pop("__metadata__", None)
    tensors = {}
    for name, info in header.items():
        start, end = info["data_offsets"]
        tensors[name] = {
            "dtype": info["dtype"],
            "shape": list(info["shape"]),
            "offset": base + start,
            "nbytes": end - start,
        }
    return tensors


def expected_tensors(cfg, dcfg):
    h = cfg["hidden_size"]
    ff = cfg["intermediate_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    vocab = cfg["vocab_size"]
    k = dcfg["conv_kernel_size"]
    gs = dcfg["conv_group_size"]
    rank = dcfg["selector_rank"]
    n_target = len(dcfg["target_layer_ids"])
    if h % gs:
        fail(f"hidden size {h} is not a multiple of the conv group size {gs}")
    groups = h // gs
    out = {
        "fc.weight": ([h, n_target * h], "dflash.fc.weight", "matrix"),
        "hidden_norm.weight": ([h], "dflash.hidden_norm.weight", "vector"),
        "norm.weight": ([h], "dflash.output_norm.weight", "vector"),
        "candidate_selector.hidden_projection.weight":
            ([rank, h], "dflash.selector.hidden_proj.weight", "matrix"),
        "candidate_selector.predecessor_codebook":
            ([vocab, rank], "dflash.selector.pred_codebook", "codebook"),
        "candidate_selector.successor_codebook":
            ([vocab, rank], "dflash.selector.succ_codebook", "codebook"),
    }
    for i in range(cfg["num_hidden_layers"]):
        s = f"layers.{i}."
        d = f"blk.{i}."
        out.update({
            s + "input_layernorm.weight": ([h], d + "attn_norm.weight", "vector"),
            s + "post_attention_layernorm.weight": ([h], d + "ffn_norm.weight", "vector"),
            s + "self_attn.q_proj.weight": ([nh * hd, h], d + "attn_q.weight", "matrix"),
            s + "self_attn.k_proj.weight": ([nkv * hd, h], d + "attn_k.weight", "matrix"),
            s + "self_attn.v_proj.weight": ([nkv * hd, h], d + "attn_v.weight", "matrix"),
            s + "self_attn.o_proj.weight": ([h, nh * hd], d + "attn_output.weight", "matrix"),
            s + "self_attn.q_norm.weight": ([hd], d + "attn_q_norm.weight", "vector"),
            s + "self_attn.k_norm.weight": ([hd], d + "attn_k_norm.weight", "vector"),
            s + "mlp.gate_proj.weight": ([ff, h], d + "ffn_gate.weight", "matrix"),
            s + "mlp.up_proj.weight": ([ff, h], d + "ffn_up.weight", "matrix"),
            s + "mlp.down_proj.weight": ([h, ff], d + "ffn_down.weight", "matrix"),
            s + "attention_conv.base_kernel": ([2, k, h], d + "attn_conv.base", "conv_base"),
            s + "attention_conv.kernel_projection.weight":
                ([2 * k * groups, h], d + "attn_conv.proj.weight", "matrix"),
            s + "mlp_conv.base_kernel": ([2, k, h], d + "ffn_conv.base", "conv_base"),
            s + "mlp_conv.kernel_projection.weight":
                ([2 * k * groups, h], d + "ffn_conv.proj.weight", "matrix"),
        })
    return out


def check_config(cfg):
    if "DFlash2DraftModel" not in (cfg.get("architectures") or []):
        fail(f"config architectures {cfg.get('architectures')} is not DFlash2DraftModel")
    dcfg = cfg.get("dflash_config") or {}
    for key in ("block_size", "mask_token_id", "target_layer_ids", "conv_kernel_size",
                "conv_group_size", "selector_rank", "selector_top_k"):
        if key not in dcfg:
            fail(f"dflash_config has no {key}: not a DFlash 2 checkpoint")
    if dcfg["conv_kernel_size"] != 2:
        fail(f"conv_kernel_size {dcfg['conv_kernel_size']}: the engine runs the two-tap convolution only")
    if cfg.get("is_causal") not in (False, None):
        fail("a causal block is not what DFlash 2 drafts with")
    types = set(cfg.get("layer_types") or [])
    if types - {"sliding_attention", "full_attention"}:
        fail(f"unsupported layer types {sorted(types)}")
    if len(types) > 1:
        fail("mixed sliding and full draft layers are not supported")
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    if rope.get("rope_type", "default") != "default":
        fail(f"rope type {rope.get('rope_type')} is not supported")
    if dcfg.get("attention_mode", "gqa") != "gqa":
        fail(f"attention mode {dcfg.get('attention_mode')} is not the grouped-query attention the engine runs")
    if float(dcfg.get("input_embedding_scale", 1.0)) != 1.0:
        fail("an embedding scale other than 1 is not supported")
    multiplier, softcap = head_transform(cfg, dcfg)
    if not (multiplier > 0.0 and np.isfinite(multiplier)) or not (softcap >= 0.0 and np.isfinite(softcap)):
        fail(f"output multiplier {multiplier} and logit softcap {softcap} are not a head transform")
    return dcfg


def head_transform(cfg, dcfg):
    multiplier = float(dcfg.get("output_multiplier", 1.0))
    softcap = dcfg.get("final_logit_softcapping", cfg.get("final_logit_softcapping"))
    return multiplier, float(softcap) if softcap else 0.0


def metadata(cfg, dcfg, target_hidden, source_name):
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    theta = float(cfg.get("rope_theta", rope.get("rope_theta", 10000.0)))
    sliding = "sliding_attention" in (cfg.get("layer_types") or [])
    window = int(cfg["sliding_window"]) if sliding else 0
    multiplier, softcap = head_transform(cfg, dcfg)
    return [
        kv_string("general.architecture", ARCH),
        kv_string("general.name", source_name),
        kv_u32("general.alignment", GGUF_ALIGNMENT),
        kv_u32(f"{ARCH}.block_count", cfg["num_hidden_layers"]),
        kv_u32(f"{ARCH}.embedding_length", cfg["hidden_size"]),
        kv_u32(f"{ARCH}.feed_forward_length", cfg["intermediate_size"]),
        kv_u32(f"{ARCH}.attention.head_count", cfg["num_attention_heads"]),
        kv_u32(f"{ARCH}.attention.head_count_kv", cfg["num_key_value_heads"]),
        kv_u32(f"{ARCH}.attention.key_length", cfg["head_dim"]),
        kv_f32(f"{ARCH}.attention.layer_norm_rms_epsilon", float(cfg["rms_norm_eps"])),
        kv_u32(f"{ARCH}.attention.sliding_window", window),
        kv_f32(f"{ARCH}.rope.freq_base", theta),
        kv_u32(f"{ARCH}.vocab_size", cfg["vocab_size"]),
        kv_u32(f"{ARCH}.block_size", dcfg["block_size"]),
        kv_u32(f"{ARCH}.mask_token_id", dcfg["mask_token_id"]),
        kv_u32_array(f"{ARCH}.target_layer_ids", list(dcfg["target_layer_ids"])),
        kv_u32(f"{ARCH}.target_layer_count", cfg["num_target_layers"]),
        kv_u32(f"{ARCH}.target_embedding_length", target_hidden),
        kv_u32(f"{ARCH}.selector.rank", dcfg["selector_rank"]),
        kv_u32(f"{ARCH}.selector.top_k", dcfg["selector_top_k"]),
        kv_u32(f"{ARCH}.conv.kernel_size", dcfg["conv_kernel_size"]),
        kv_u32(f"{ARCH}.conv.group_size", dcfg["conv_group_size"]),
        kv_bool(f"{ARCH}.attention.causal", False),
        kv_f32(f"{ARCH}.output_multiplier", multiplier),
        kv_f32(f"{ARCH}.final_logit_softcapping", softcap),
    ]


def bf16_to_f32(raw):
    return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def plan_tensors(src, cfg, dcfg, q8):
    expect = expected_tensors(cfg, dcfg)
    extra = sorted(set(src) - set(expect))
    if extra:
        fail(f"unexpected source tensor {extra[0]} ({len(extra)} in all)")
    plan = []
    offset = 0
    for name, (shape, gguf_name, kind) in expect.items():
        info = src.get(name)
        if info is None:
            fail(f"missing source tensor {name}")
        if info["shape"] != shape:
            fail(f"{name}: shape {info['shape']}, config implies {shape}")
        if info["dtype"] != "BF16":
            fail(f"{name}: dtype {info['dtype']}, expected BF16")
        if kind == "matrix":
            qtype = QTYPE_Q8_0 if q8 else QTYPE_BF16
            if qtype == QTYPE_Q8_0 and shape[-1] % 32:
                fail(f"{name}: width {shape[-1]} cannot be Q8_0")
        elif kind == "codebook":
            qtype = QTYPE_BF16
        else:
            qtype = QTYPE_F32
        n = int(np.prod(shape))
        nbytes = {QTYPE_F32: 4 * n, QTYPE_BF16: 2 * n, QTYPE_Q8_0: n // 32 * 34}[qtype]
        plan.append({
            "src": name, "name": gguf_name, "kind": kind, "qtype": qtype,
            "dims": list(reversed(shape)), "offset": offset, "nbytes": nbytes,
        })
        offset += align(nbytes)
    return plan


def encode(item, raw):
    if item["qtype"] == QTYPE_BF16:
        return raw
    values = bf16_to_f32(raw)
    if item["qtype"] == QTYPE_F32:
        return values.astype("<f4").tobytes()
    cols = item["dims"][0]
    return f32_to_q8_0(values.reshape(-1, cols))


def verify_q8(original, data):
    blocks = original.reshape(-1, 32)
    q = np.frombuffer(data, dtype=np.uint8).reshape(-1, 34)
    d = q[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(-1)
    qs = q[:, 2:].copy().view(np.int8).astype(np.float32)
    deq = qs * d[:, None]
    exact_d = np.abs(blocks).max(axis=1) / np.float32(127.0)
    tol = 0.5 * exact_d + 128.0 * np.abs(d - exact_d) + 1e-12
    err = np.abs(deq - blocks).max(axis=1)
    bad = np.nonzero(err > tol)[0]
    return None if bad.size == 0 else int(bad[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--q8", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.src, "config.json")))
    dcfg = check_config(cfg)
    st_path = os.path.join(args.src, "model.safetensors")
    src = read_safetensors(st_path)
    fc_in = src.get("fc.weight", {}).get("shape", [0, 0])[1]
    n_target = len(dcfg["target_layer_ids"])
    if fc_in % n_target:
        fail(f"fc input width {fc_in} is not {n_target} whole target rows")
    target_hidden = fc_in // n_target
    if max(dcfg["target_layer_ids"]) >= cfg["num_target_layers"]:
        fail("a target layer id is past the target's layer count")
    plan = plan_tensors(src, cfg, dcfg, args.q8)
    name = args.name or os.path.basename(os.path.normpath(args.src)).removesuffix("-src")
    kvs = metadata(cfg, dcfg, target_hidden, name)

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
    partial = args.out + ".partial"
    with open(st_path, "rb") as sf, open(partial, "wb") as f:
        f.write(head)
        f.write(bytes(data_start - len(head)))
        for t in plan:
            if f.tell() != data_start + t["offset"]:
                fail(f"{t['name']}: write position does not match its planned offset")
            info = src[t["src"]]
            sf.seek(info["offset"])
            raw = sf.read(info["nbytes"])
            data = encode(t, raw)
            if len(data) != t["nbytes"]:
                fail(f"{t['name']}: encoded {len(data)} bytes, planned {t['nbytes']}")
            if t["qtype"] == QTYPE_F32:
                if not np.array_equal(np.frombuffer(data, dtype="<f4"), bf16_to_f32(raw)):
                    fail(f"{t['name']}: F32 values differ from the BF16 source")
            elif t["qtype"] == QTYPE_Q8_0:
                bad = verify_q8(bf16_to_f32(raw), data)
                if bad is not None:
                    fail(f"{t['name']}: Q8_0 block {bad} is outside half a quant step")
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
        for t in plan:
            if t["qtype"] != QTYPE_BF16:
                continue
            info = src[t["src"]]
            with open(st_path, "rb") as sf:
                for frac in (0.0, 0.5, 1.0):
                    at = min(int(info["nbytes"] * frac), info["nbytes"] - 4096) & ~1
                    at = max(at, 0)
                    sf.seek(info["offset"] + at)
                    f.seek(data_start + t["offset"] + at)
                    if sf.read(4096) != f.read(4096):
                        fail(f"{t['name']}: BF16 bytes differ from the source at {at}")
    os.replace(partial, args.out)
    total = os.path.getsize(args.out)
    print(f"wrote {args.out}: {len(plan)} tensors, {total / (1 << 30):.2f} GiB, "
          f"target layers {dcfg['target_layer_ids']} of {cfg['num_target_layers']}, "
          f"target width {target_hidden}, block {dcfg['block_size']}")


if __name__ == "__main__":
    main()
