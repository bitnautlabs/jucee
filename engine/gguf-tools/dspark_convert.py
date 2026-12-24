#!/usr/bin/env python3
"""Build a dense DSpark support GGUF from a published draft checkpoint.

Usage:
  dspark_convert.py SRC_DIR OUT.gguf [--q8] [--overwrite] [--name NAME]

  SRC_DIR holds config.json and model.safetensors (e.g. Amazon-FMR/Ergo-dspark).
  --q8 stores the backbone matrices as Q8_0 while keeping markov_w1/markov_w2
  in BF16 and norms plus confidence projection in F32.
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

ARCH = "dspark"


def fail(message):
    sys.exit(f"dspark_convert: {message}")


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


def cfg_pick(cfg, dcfg, key, default=None):
    if key in dcfg and dcfg[key] is not None:
        return dcfg[key]
    if key in cfg and cfg[key] is not None:
        return cfg[key]
    return default


def check_config(cfg):
    arches = set(cfg.get("architectures") or [])
    if not (arches & {"DSparkDraftModel", "Qwen3DSparkModel"}):
        fail(f"config architectures {cfg.get('architectures')} is not a dense DSpark draft checkpoint")
    dcfg = cfg.get("dflash_config") or {}
    block_size = cfg_pick(cfg, dcfg, "block_size")
    mask_token = cfg_pick(cfg, dcfg, "mask_token_id")
    target_layers = cfg_pick(cfg, dcfg, "target_layer_ids")
    markov_rank = cfg_pick(cfg, dcfg, "markov_rank")
    if block_size is None or mask_token is None or not target_layers or not markov_rank:
        fail("config is missing block_size, mask_token_id, target_layer_ids, or markov_rank")
    if int(block_size) < 2 or int(block_size) > 15:
        fail(f"block_size {block_size} is outside 2..15")
    if int(markov_rank) <= 0 or int(markov_rank) % 4 != 0 or int(markov_rank) > 512:
        fail(f"markov_rank {markov_rank} must be a multiple of 4 in 4..512")
    markov_type = str(cfg_pick(cfg, dcfg, "markov_head_type", "vanilla")).lower()
    if markov_type != "vanilla":
        fail(f"markov_head_type {markov_type!r} is not supported (expected 'vanilla')")
    if not bool(cfg_pick(cfg, dcfg, "enable_confidence_head", True)):
        fail("enable_confidence_head is false; confidence_head.proj.weight is required")
    if not bool(cfg_pick(cfg, dcfg, "confidence_head_with_markov", True)):
        fail("confidence_head_with_markov is false; Markov confidence input is required")
    types = set(cfg.get("layer_types") or [])
    if types - {"sliding_attention", "full_attention"}:
        fail(f"unsupported layer types {sorted(types)}")
    if len(types) > 1:
        fail("mixed sliding and full draft layers are not supported")
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    if rope.get("rope_type", "default") != "default":
        fail(f"rope type {rope.get('rope_type')} is not supported")
    if cfg_pick(cfg, dcfg, "attention_mode", "gqa") != "gqa":
        fail(f"attention_mode {cfg_pick(cfg, dcfg, 'attention_mode')} is not supported")
    if float(cfg_pick(cfg, dcfg, "input_embedding_scale", 1.0)) != 1.0:
        fail("an embedding scale other than 1 is not supported")
    multiplier, softcap = head_transform(cfg, dcfg)
    if not (multiplier > 0.0 and np.isfinite(multiplier)) or not (softcap >= 0.0 and np.isfinite(softcap)):
        fail(f"output multiplier {multiplier} and logit softcap {softcap} are invalid")
    return {
        "block_size": int(block_size),
        "mask_token_id": int(mask_token),
        "target_layer_ids": [int(x) for x in target_layers],
        "markov_rank": int(markov_rank),
        "confidence_head_with_markov": True,
        "sample_from_anchor": bool(cfg_pick(cfg, dcfg, "sample_from_anchor", True)),
        "output_multiplier": multiplier,
        "final_logit_softcapping": softcap,
    }


def head_transform(cfg, dcfg):
    multiplier = float(cfg_pick(cfg, dcfg, "output_multiplier", 1.0))
    softcap = cfg_pick(cfg, dcfg, "final_logit_softcapping")
    return multiplier, float(softcap) if softcap else 0.0


def expected_tensors(cfg, dcfg, target_hidden, has_conf_bias):
    h = int(cfg["hidden_size"])
    ff = int(cfg["intermediate_size"])
    nh = int(cfg["num_attention_heads"])
    nkv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    vocab = int(cfg["vocab_size"])
    rank = int(dcfg["markov_rank"])
    n_target = len(dcfg["target_layer_ids"])
    out = {
        "fc.weight": ([h, n_target * target_hidden], [n_target * target_hidden, h], "dflash.fc.weight", "matrix"),
        "hidden_norm.weight": ([h], [h], "dflash.hidden_norm.weight", "vector"),
        "norm.weight": ([h], [h], "dflash.output_norm.weight", "vector"),
        "markov_head.markov_w1.weight": ([vocab, rank], [rank, vocab], "dspark.markov.w1.weight", "markov"),
        "markov_head.markov_w2.weight": ([vocab, rank], [rank, vocab], "dspark.markov.w2.weight", "markov"),
        "confidence_head.proj.weight": ([1, h + rank], [h + rank], "dspark.confidence.proj.weight", "vector"),
    }
    if has_conf_bias:
        out["confidence_head.proj.bias"] = ([1], [1], "dspark.confidence.proj.bias", "vector")
    for i in range(int(cfg["num_hidden_layers"])):
        s = f"layers.{i}."
        d = f"blk.{i}."
        out.update({
            s + "input_layernorm.weight": ([h], [h], d + "attn_norm.weight", "vector"),
            s + "post_attention_layernorm.weight": ([h], [h], d + "ffn_norm.weight", "vector"),
            s + "self_attn.q_proj.weight": ([nh * hd, h], [h, nh * hd], d + "attn_q.weight", "matrix"),
            s + "self_attn.k_proj.weight": ([nkv * hd, h], [h, nkv * hd], d + "attn_k.weight", "matrix"),
            s + "self_attn.v_proj.weight": ([nkv * hd, h], [h, nkv * hd], d + "attn_v.weight", "matrix"),
            s + "self_attn.o_proj.weight": ([h, nh * hd], [nh * hd, h], d + "attn_output.weight", "matrix"),
            s + "self_attn.q_norm.weight": ([hd], [hd], d + "attn_q_norm.weight", "vector"),
            s + "self_attn.k_norm.weight": ([hd], [hd], d + "attn_k_norm.weight", "vector"),
            s + "mlp.gate_proj.weight": ([ff, h], [h, ff], d + "ffn_gate.weight", "matrix"),
            s + "mlp.up_proj.weight": ([ff, h], [h, ff], d + "ffn_up.weight", "matrix"),
            s + "mlp.down_proj.weight": ([h, ff], [ff, h], d + "ffn_down.weight", "matrix"),
        })
    return out


def metadata(cfg, dcfg, target_hidden, source_name):
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    theta = float(cfg.get("rope_theta", rope.get("rope_theta", 10000.0)))
    sliding = "sliding_attention" in (cfg.get("layer_types") or [])
    window = int(cfg["sliding_window"]) if sliding else 0
    causal = bool(cfg["is_causal"]) if cfg.get("is_causal") is not None else sliding
    return [
        kv_string("general.architecture", ARCH),
        kv_string("general.name", source_name),
        kv_u32("general.alignment", GGUF_ALIGNMENT),
        kv_u32(f"{ARCH}.block_count", int(cfg["num_hidden_layers"])),
        kv_u32(f"{ARCH}.embedding_length", int(cfg["hidden_size"])),
        kv_u32(f"{ARCH}.feed_forward_length", int(cfg["intermediate_size"])),
        kv_u32(f"{ARCH}.attention.head_count", int(cfg["num_attention_heads"])),
        kv_u32(f"{ARCH}.attention.head_count_kv", int(cfg["num_key_value_heads"])),
        kv_u32(f"{ARCH}.attention.key_length", int(cfg["head_dim"])),
        kv_f32(f"{ARCH}.attention.layer_norm_rms_epsilon", float(cfg["rms_norm_eps"])),
        kv_u32(f"{ARCH}.attention.sliding_window", window),
        kv_bool(f"{ARCH}.attention.causal", causal),
        kv_f32(f"{ARCH}.rope.freq_base", theta),
        kv_u32(f"{ARCH}.vocab_size", int(cfg["vocab_size"])),
        kv_u32(f"{ARCH}.block_size", dcfg["block_size"]),
        kv_u32(f"{ARCH}.mask_token_id", dcfg["mask_token_id"]),
        kv_u32_array(f"{ARCH}.target_layer_ids", dcfg["target_layer_ids"]),
        kv_u32(f"{ARCH}.target_layer_count", int(cfg["num_target_layers"])),
        kv_u32(f"{ARCH}.target_embedding_length", int(target_hidden)),
        kv_u32(f"{ARCH}.markov.rank", dcfg["markov_rank"]),
        kv_bool(f"{ARCH}.confidence.with_markov", dcfg["confidence_head_with_markov"]),
        kv_bool(f"{ARCH}.sample_from_anchor", dcfg["sample_from_anchor"]),
        kv_f32(f"{ARCH}.output_multiplier", dcfg["output_multiplier"]),
        kv_f32(f"{ARCH}.final_logit_softcapping", dcfg["final_logit_softcapping"]),
    ]


def to_f32(raw, dtype):
    if dtype == "BF16":
        return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4")
    fail(f"unsupported tensor dtype {dtype}")


def plan_tensors(src, cfg, dcfg, target_hidden, q8):
    has_conf_bias = "confidence_head.proj.bias" in src
    expect = expected_tensors(cfg, dcfg, target_hidden, has_conf_bias)
    extra = sorted(set(src) - set(expect))
    if extra:
        fail(f"unexpected source tensor {extra[0]} ({len(extra)} in all)")
    plan = []
    offset = 0
    for name, (shape, gguf_dims, gguf_name, kind) in expect.items():
        info = src.get(name)
        if info is None:
            fail(f"missing source tensor {name}")
        if info["shape"] != shape:
            fail(f"{name}: shape {info['shape']}, config implies {shape}")
        if info["dtype"] not in ("BF16", "F32"):
            fail(f"{name}: dtype {info['dtype']}, expected BF16 or F32")
        if kind == "matrix":
            qtype = QTYPE_Q8_0 if q8 else QTYPE_BF16
            if qtype == QTYPE_Q8_0 and shape[-1] % 32:
                fail(f"{name}: width {shape[-1]} cannot be Q8_0")
        elif kind == "markov":
            if info["dtype"] != "BF16":
                fail(f"{name}: Markov weights must be BF16, got {info['dtype']}")
            qtype = QTYPE_BF16
        else:
            qtype = QTYPE_F32
        n = int(np.prod(shape))
        nbytes = {QTYPE_F32: 4 * n, QTYPE_BF16: 2 * n, QTYPE_Q8_0: n // 32 * 34}[qtype]
        plan.append({
            "src": name, "name": gguf_name, "kind": kind, "qtype": qtype,
            "src_dtype": info["dtype"], "dims": gguf_dims, "offset": offset, "nbytes": nbytes,
        })
        offset += align(nbytes)
    return plan


def encode(item, raw):
    if item["qtype"] == QTYPE_BF16:
        if item["src_dtype"] == "BF16":
            return raw
        values = to_f32(raw, item["src_dtype"])
        u32 = values.view(np.uint32)
        bf16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
        return bf16.tobytes()
    values = to_f32(raw, item["src_dtype"])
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
    if fc_in <= 0 or fc_in % n_target:
        fail(f"fc input width {fc_in} is not {n_target} whole target rows")
    target_hidden = fc_in // n_target
    if max(dcfg["target_layer_ids"]) >= int(cfg["num_target_layers"]):
        fail("a target layer id is past the target's layer count")
    plan = plan_tensors(src, cfg, dcfg, target_hidden, args.q8)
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
                if not np.array_equal(np.frombuffer(data, dtype="<f4"), to_f32(raw, t["src_dtype"])):
                    fail(f"{t['name']}: F32 values differ from the source")
            elif t["qtype"] == QTYPE_Q8_0:
                bad = verify_q8(to_f32(raw, t["src_dtype"]), data)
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
            if t["qtype"] != QTYPE_BF16 or t["src_dtype"] != "BF16":
                continue
            info = src[t["src"]]
            with open(st_path, "rb") as sf:
                for frac in (0.0, 0.5, 1.0):
                    ncheck = min(4096, info["nbytes"])
                    at = min(int(info["nbytes"] * frac), info["nbytes"] - ncheck) & ~1
                    at = max(at, 0)
                    sf.seek(info["offset"] + at)
                    f.seek(data_start + t["offset"] + at)
                    if sf.read(ncheck) != f.read(ncheck):
                        fail(f"{t['name']}: BF16 bytes differ from the source at {at}")
    os.replace(partial, args.out)
    total = os.path.getsize(args.out)
    print(f"wrote {args.out}: {len(plan)} tensors, {total / (1 << 30):.2f} GiB, "
          f"target layers {dcfg['target_layer_ids']} of {cfg['num_target_layers']}, "
          f"target width {target_hidden}, block {dcfg['block_size']}, markov rank {dcfg['markov_rank']}")


if __name__ == "__main__":
    main()
