#!/usr/bin/env python3
"""Build the DeepSeek-V4.1-Flash DFly2 drafter GGUF from AngelSlim/DS-V4.1-Flash-DFly2-B6.

DeepSeek-V4.1-Flash DFly2 is a 3-layer sparse MoE speculative drafter with
mHC-4 residual streams, latent MQA attention reusing the target's sliding window
and sparse top-512 compressed KV cache of layers 28, 32 and 36, slot-0 MTP
fusion, and slot-by-slot SwiGLU + gated attentive hidden correction.

Usage:
  dsv41_dfly2_convert.py SRC_DIR OUT.gguf [--overwrite] [--name NAME]

Layout follows ds4 conventions: a matrix [out, in] is stored with GGUF dims
[in, out] and its rows unchanged. Routed experts (FP4 E2M1 + UE8M0) are repacked
losslessly from interleaved nibbles to GGUF MXFP4 split-half nibbles with
byte-exact round-trip verification. Dense matrices are stored as Q8_0 (verified
within half a quant step), mHC projection matrices as F16 (overflow-checked),
and routers, norms, sinks and biases as F32. The MTP fusion gate is folded into
mtp_fusion.eh_proj in float32 before Q8_0 quantization.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm53_quantize import (  # noqa: E402
    GGUF_ALIGNMENT,
    QTYPE_F16,
    QTYPE_F32,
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
TARGET_ARCH = "deepseek41"
QTYPE_MXFP4 = 39
QTYPE_LABELS = {
    QTYPE_F32: "F32",
    QTYPE_F16: "F16",
    QTYPE_Q8_0: "Q8_0",
    QTYPE_MXFP4: "MXFP4",
}

LAYERS = 3
HIDDEN = 5120
HEADS = 64
HEAD_DIM = 512
ROPE_DIM = 64
Q_LORA_RANK = 1280
O_LORA_RANK = 1024
O_GROUPS = 8
HC_MULT = 4
EXPERTS = 128
EXPERTS_USED = 3
MOE_INTER = 2304
SHARED_EXPERTS = 1
ROUTED_SCALE = 1.5
SWIGLU_LIMIT = 10.0
BLOCK_SIZE = 6
MAX_BLOCK_SLOTS = 16
TOPK = 512
TARGET_LAYERS = 40
TARGET_KV_LAYERS = [28, 32, 36]
ROPE_THETA = 160000.0
RMS_EPS = 1e-20


def fail(message: str) -> None:
    sys.exit(f"dsv41_dfly2_convert: {message}")


def read_exact(f, size: int, name: str) -> bytes:
    raw = f.read(size)
    if len(raw) != size:
        fail(f"{name}: short read ({len(raw)} of {size} bytes)")
    return raw


def check_config(cfg: dict) -> dict:
    tc = cfg.get("text_config") or {}
    dc = cfg.get("dfly_config") or {}
    hc_cfg = dc.get("hidden_correction") or {}
    ac_cfg = dc.get("attentive_correction") or {}
    rope_cfg = dc.get("rope") or {}
    if tc.get("num_nextn_predict_layers") != LAYERS:
        fail(f"text_config.num_nextn_predict_layers {tc.get('num_nextn_predict_layers')}: expected {LAYERS}")
    if tc.get("hidden_size") != HIDDEN:
        fail(f"hidden_size {tc.get('hidden_size')}: expected {HIDDEN}")
    if tc.get("num_attention_heads") != HEADS:
        fail(f"num_attention_heads {tc.get('num_attention_heads')}: expected {HEADS}")
    if tc.get("head_dim") != HEAD_DIM:
        fail(f"head_dim {tc.get('head_dim')}: expected {HEAD_DIM}")
    if tc.get("q_lora_rank") != Q_LORA_RANK:
        fail(f"q_lora_rank {tc.get('q_lora_rank')}: expected {Q_LORA_RANK}")
    if tc.get("o_lora_rank") != O_LORA_RANK or tc.get("o_groups") != O_GROUPS:
        fail(f"o_lora_rank/o_groups mismatch: {tc.get('o_lora_rank')}/{tc.get('o_groups')}")
    if tc.get("hc_mult") != HC_MULT:
        fail(f"hc_mult {tc.get('hc_mult')}: expected {HC_MULT}")
    if tc.get("num_hidden_layers") != TARGET_LAYERS:
        fail(f"num_hidden_layers {tc.get('num_hidden_layers')}: expected {TARGET_LAYERS}")
    if dc.get("block_size") != BLOCK_SIZE:
        fail(f"dfly_config.block_size {dc.get('block_size')}: expected {BLOCK_SIZE}")
    if dc.get("causal_block") is not False:
        fail(f"dfly_config.causal_block {dc.get('causal_block')}: expected False")
    if dc.get("target_kv_layers") != TARGET_KV_LAYERS:
        fail(f"dfly_config.target_kv_layers {dc.get('target_kv_layers')}: expected {TARGET_KV_LAYERS}")
    if dc.get("target_index_layers") != TARGET_KV_LAYERS:
        fail(f"dfly_config.target_index_layers {dc.get('target_index_layers')}: expected {TARGET_KV_LAYERS}")
    if dc.get("index_topk") != TOPK:
        fail(f"dfly_config.index_topk {dc.get('index_topk')}: expected {TOPK}")
    if dc.get("mtp_fusion") != "slot0":
        fail(f"dfly_config.mtp_fusion {dc.get('mtp_fusion')!r}: expected 'slot0'")
    if hc_cfg.get("intermediate_size") != HIDDEN:
        fail(f"dfly_config.hidden_correction.intermediate_size {hc_cfg.get('intermediate_size')}: expected {HIDDEN}")
    if ac_cfg.get("block_keys") is not True:
        fail("dfly_config.attentive_correction.block_keys must be True")
    if ac_cfg.get("block_mode") != "gated":
        fail(f"attentive_correction.block_mode {ac_cfg.get('block_mode')!r}: expected 'gated'")
    if ac_cfg.get("block_kv_in") != "hidden_embed":
        fail(f"attentive_correction.block_kv_in {ac_cfg.get('block_kv_in')!r}: expected 'hidden_embed'")
    if ac_cfg.get("source_layer") not in (-1, LAYERS - 1):
        fail(f"attentive_correction.source_layer {ac_cfg.get('source_layer')}: expected -1 or {LAYERS - 1}")
    if ac_cfg.get("max_block_slots") != MAX_BLOCK_SLOTS:
        fail(f"attentive_correction.max_block_slots {ac_cfg.get('max_block_slots')}: expected {MAX_BLOCK_SLOTS}")
    mask_token_id = dc.get("mask_token_id")
    vocab_size = tc.get("vocab_size")
    if not isinstance(mask_token_id, int) or not isinstance(vocab_size, int) or not 0 <= mask_token_id < vocab_size:
        fail(f"invalid mask_token_id {mask_token_id} for vocab_size {vocab_size}")
    if float(rope_cfg.get("theta", 0.0)) != ROPE_THETA:
        fail(f"dfly_config.rope.theta {rope_cfg.get('theta')}: expected {ROPE_THETA}")
    return {
        "vocab_size": vocab_size,
        "mask_token_id": mask_token_id,
        "rms_norm_eps": float(tc.get("rms_norm_eps", RMS_EPS)),
    }


def dtype_elem_bytes(dtype: str) -> int:
    table = {"F32": 4, "BF16": 2, "F16": 2, "I8": 1, "F8_E8M0": 1}
    if dtype not in table:
        fail(f"unsupported safetensors dtype {dtype}")
    return table[dtype]


def load_shard_index(src_dir: Path) -> tuple[dict[str, dict], dict[str, Path]]:
    idx_path = src_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        fail(f"missing {idx_path}")
    weight_map = json.loads(idx_path.read_text()).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        fail("invalid weight_map in model.safetensors.index.json")
    shard_names = sorted(set(weight_map.values()))
    shard_paths = {name: src_dir / name for name in shard_names}
    tensors: dict[str, dict] = {}
    for shard_name, path in shard_paths.items():
        if not path.is_file():
            fail(f"missing shard {path}")
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", read_exact(f, 8, f"{shard_name}: header length"))[0]
            base = 8 + hlen
            size = os.fstat(f.fileno()).st_size
            if hlen > 1 << 28 or base > size:
                fail(f"{shard_name}: invalid header length {hlen}")
            header = json.loads(read_exact(f, hlen, f"{shard_name}: header"))
        spans = []
        for tname, info in header.items():
            if tname == "__metadata__":
                continue
            if weight_map.get(tname) != shard_name:
                fail(f"{shard_name}: tensor {tname} does not match index weight_map")
            if tname in tensors:
                fail(f"duplicate tensor {tname}")
            shape = info.get("shape")
            dtype = info.get("dtype")
            offsets = info.get("data_offsets")
            if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
                fail(f"{tname}: invalid shape {shape}")
            if not isinstance(offsets, list) or len(offsets) != 2 or any(type(o) is not int for o in offsets):
                fail(f"{tname}: invalid offsets {offsets}")
            start, end = offsets
            nbytes = dtype_elem_bytes(dtype) * math.prod(shape)
            if not 0 <= start <= end <= size - base or end - start != nbytes:
                fail(f"{tname}: invalid byte span [{start}, {end}) for {dtype} {shape}")
            tensors[tname] = {
                "shard": shard_name,
                "offset": base + start,
                "nbytes": nbytes,
                "dtype": dtype,
                "shape": shape,
            }
            if nbytes:
                spans.append((start, end, tname))
        spans.sort()
        for (_, end, name), (next_start, _, next_name) in zip(spans, spans[1:]):
            if next_start < end:
                fail(f"{shard_name}: {next_name} overlaps {name}")
    missing_from_shards = sorted(set(weight_map) - set(tensors))
    if missing_from_shards:
        fail(f"index references missing tensor {missing_from_shards[0]}")
    return tensors, shard_paths


def build_plan(tensors: dict[str, dict]) -> list[dict]:
    consumed: set[str] = set()
    plan: list[dict] = []

    def claim(name: str, shape: list[int], dtypes: tuple[str, ...]) -> dict:
        info = tensors.get(name)
        if info is None:
            fail(f"missing source tensor {name}")
        if info["shape"] != shape:
            fail(f"{name}: shape {info['shape']}, expected {shape}")
        if info["dtype"] not in dtypes:
            fail(f"{name}: dtype {info['dtype']}, expected one of {dtypes}")
        consumed.add(name)
        return info

    def add(gguf_name: str, qtype: int, dims: list[int], kind: str, src: str | list[str]) -> None:
        if qtype == QTYPE_Q8_0 and dims[0] % 32:
            fail(f"{gguf_name}: width {dims[0]} not divisible by 32 for Q8_0")
        if qtype == QTYPE_MXFP4 and dims[0] % 32:
            fail(f"{gguf_name}: width {dims[0]} not divisible by 32 for MXFP4")
        n = math.prod(dims)
        nbytes = {
            QTYPE_F32: 4 * n,
            QTYPE_F16: 2 * n,
            QTYPE_Q8_0: (n // 32) * 34,
            QTYPE_MXFP4: (n // 32) * 17,
        }[qtype]
        plan.append({
            "name": gguf_name,
            "qtype": qtype,
            "dims": dims,
            "kind": kind,
            "src": src,
            "nbytes": nbytes,
        })

    for i in range(LAYERS):
        s = f"model.layers.{i}."
        d = f"blk.{i}."
        for site in ("attn", "ffn"):
            claim(f"{s}hc_{site}_fn", [HC_MULT * (HC_MULT + 2), HC_MULT * HIDDEN], ("BF16", "F32"))
            add(f"{d}hc_{site}_fn.weight", QTYPE_F16, [HC_MULT * HIDDEN, HC_MULT * (HC_MULT + 2)],
                "f16", f"{s}hc_{site}_fn")
            claim(f"{s}hc_{site}_base", [HC_MULT * (HC_MULT + 2)], ("BF16", "F32"))
            add(f"{d}hc_{site}_base.weight", QTYPE_F32, [HC_MULT * (HC_MULT + 2)],
                "f32", f"{s}hc_{site}_base")
            claim(f"{s}hc_{site}_scale", [3], ("BF16", "F32"))
            add(f"{d}hc_{site}_scale.weight", QTYPE_F32, [3], "f32", f"{s}hc_{site}_scale")
            claim(f"{s}{site}_norm.weight", [HIDDEN], ("BF16", "F32"))
            add(f"{d}{site}_norm.weight", QTYPE_F32, [HIDDEN], "f32", f"{s}{site}_norm.weight")
        for dst_suffix, src_suffix, shape, qtype, kind in (
            ("attn_sinks.weight", "attn.attn_sink", [HEADS], QTYPE_F32, "f32"),
            ("attn_q_a.weight", "attn.wq_a.weight", [Q_LORA_RANK, HIDDEN], QTYPE_Q8_0, "q8"),
            ("attn_q_a_norm.weight", "attn.q_norm.weight", [Q_LORA_RANK], QTYPE_F32, "f32"),
            ("attn_q_b.weight", "attn.wq_b.weight", [HEADS * HEAD_DIM, Q_LORA_RANK], QTYPE_Q8_0, "q8"),
            ("attn_kv.weight", "attn.wkv.weight", [HEAD_DIM, HIDDEN], QTYPE_Q8_0, "q8"),
            ("attn_kv_a_norm.weight", "attn.kv_norm.weight", [HEAD_DIM], QTYPE_F32, "f32"),
            ("attn_output_a.weight", "attn.wo_a.weight",
             [O_GROUPS * O_LORA_RANK, HEADS * HEAD_DIM // O_GROUPS], QTYPE_Q8_0, "q8"),
            ("attn_output_b.weight", "attn.wo_b.weight", [HIDDEN, O_GROUPS * O_LORA_RANK], QTYPE_Q8_0, "q8"),
        ):
            claim(s + src_suffix, shape, ("BF16", "F32"))
            add(d + dst_suffix, qtype, list(reversed(shape)), kind, s + src_suffix)

        claim(f"{s}ffn.gate.weight", [EXPERTS, HIDDEN], ("BF16", "F32"))
        add(f"{d}ffn_gate_inp.weight", QTYPE_F32, [HIDDEN, EXPERTS], "f32", f"{s}ffn.gate.weight")
        claim(f"{s}ffn.gate.bias", [EXPERTS], ("BF16", "F32"))
        add(f"{d}exp_probs_b.bias", QTYPE_F32, [EXPERTS], "f32", f"{s}ffn.gate.bias")
        claim(f"{s}ffn.gate.bias_vl", [EXPERTS], ("BF16", "F32"))

        for part, wname, shape in (
            ("gate", "w1", [MOE_INTER, HIDDEN]),
            ("up", "w3", [MOE_INTER, HIDDEN]),
            ("down", "w2", [HIDDEN, MOE_INTER]),
        ):
            src_sh = f"{s}ffn.shared_experts.{wname}.weight"
            claim(src_sh, shape, ("BF16", "F32"))
            add(f"{d}ffn_{part}_shexp.weight", QTYPE_Q8_0, list(reversed(shape)), "q8", src_sh)

            exp_srcs = []
            for e in range(EXPERTS):
                wn = f"{s}ffn.experts.{e}.{wname}.weight"
                sn = f"{s}ffn.experts.{e}.{wname}.scale"
                claim(wn, [shape[0], shape[1] // 2], ("I8",))
                claim(sn, [shape[0], shape[1] // 32], ("F8_E8M0",))
                exp_srcs.append(wn)
            add(f"{d}ffn_{part}_exps.weight", QTYPE_MXFP4, [shape[1], shape[0], EXPERTS],
                "mxfp4_exps", exp_srcs)

    for dst_name, src_name, shape, qtype, kind in (
        ("output_norm.weight", "model.final_norm.weight", [HIDDEN], QTYPE_F32, "f32"),
        ("mtp_fusion.enorm.weight", "model.mtp_fusion.enorm.weight", [HIDDEN], QTYPE_F32, "f32"),
        ("mtp_fusion.hnorm.weight", "model.mtp_fusion.hnorm.weight", [HIDDEN], QTYPE_F32, "f32"),
        ("mtp_fusion.eh_proj.weight", "model.mtp_fusion.eh_proj.weight", [HIDDEN, 2 * HIDDEN], QTYPE_Q8_0, "eh_proj"),
        ("hidden_correction.hidden_norm.weight", "model.hidden_correction.hidden_norm.weight", [HIDDEN], QTYPE_F32, "f32"),
        ("hidden_correction.embed_norm.weight", "model.hidden_correction.embed_norm.weight", [HIDDEN], QTYPE_F32, "f32"),
        ("hidden_correction.gate.weight", "model.hidden_correction.gate_proj.weight", [HIDDEN, 2 * HIDDEN], QTYPE_Q8_0, "q8"),
        ("hidden_correction.up.weight", "model.hidden_correction.up_proj.weight", [HIDDEN, 2 * HIDDEN], QTYPE_Q8_0, "q8"),
        ("hidden_correction.down.weight", "model.hidden_correction.down_proj.weight", [HIDDEN, HIDDEN], QTYPE_Q8_0, "q8"),
        ("hidden_correction.attn.q_in.weight", "model.hidden_correction.attention.q_in.weight",
         [Q_LORA_RANK, 2 * HIDDEN], QTYPE_Q8_0, "q8"),
        ("hidden_correction.attn.q_norm.weight", "model.hidden_correction.attention.q_norm.weight",
         [Q_LORA_RANK], QTYPE_F32, "f32"),
        ("hidden_correction.attn.q_b.weight", "model.hidden_correction.attention.wq_b.weight",
         [HEADS * HEAD_DIM, Q_LORA_RANK], QTYPE_Q8_0, "q8"),
        ("hidden_correction.attn.sinks.weight", "model.hidden_correction.attention.attn_sink",
         [HEADS], QTYPE_F32, "f32"),
        ("hidden_correction.attn.output_a.weight", "model.hidden_correction.attention.wo_a.weight",
         [O_GROUPS * O_LORA_RANK, HEADS * HEAD_DIM // O_GROUPS], QTYPE_Q8_0, "q8"),
        ("hidden_correction.attn.output_b.weight", "model.hidden_correction.attention.wo_b.weight",
         [HIDDEN, O_GROUPS * O_LORA_RANK], QTYPE_Q8_0, "q8"),
        ("hidden_correction.attn.kv_in.weight", "model.hidden_correction.attention.kv_in.weight",
         [HEAD_DIM, 2 * HIDDEN], QTYPE_Q8_0, "q8"),
        ("hidden_correction.attn.kv_norm.weight", "model.hidden_correction.attention.kv_norm.weight",
         [HEAD_DIM], QTYPE_F32, "f32"),
        ("hidden_correction.attn.block_sink.weight", "model.hidden_correction.attention.block_sink",
         [HEADS], QTYPE_F32, "f32"),
        ("hidden_correction.attn.block_rel_bias.weight", "model.hidden_correction.attention.block_rel_bias",
         [HEADS, MAX_BLOCK_SLOTS], QTYPE_F32, "f32"),
        ("hidden_correction.attn.block_gate.weight", "model.hidden_correction.attention.block_gate.weight",
         [HEADS, 2 * HIDDEN], QTYPE_Q8_0, "q8"),
        ("hidden_correction.attn.block_gate_bias.weight", "model.hidden_correction.attention.block_gate_bias",
         [HEADS, MAX_BLOCK_SLOTS], QTYPE_F32, "f32"),
    ):
        claim(src_name, shape, ("BF16", "F32"))
        add(dst_name, qtype, list(reversed(shape)), kind, src_name)

    claim("model.mtp_fusion.gate", [HIDDEN], ("BF16", "F32"))

    unclaimed = sorted(set(tensors) - consumed)
    if unclaimed:
        fail(f"unexpected source tensor {unclaimed[0]} ({len(unclaimed)} unclaimed)")

    offset = 0
    for item in plan:
        item["offset"] = offset
        offset += align(item["nbytes"], GGUF_ALIGNMENT)
    return plan


def metadata(c: dict, name: str) -> list[bytes]:
    return [
        kv_string("general.architecture", ARCH),
        kv_string("general.name", name),
        kv_u32("general.alignment", GGUF_ALIGNMENT),
        kv_string(f"{ARCH}.target_architecture", TARGET_ARCH),
        kv_u32(f"{ARCH}.block_count", LAYERS),
        kv_u32(f"{ARCH}.embedding_length", HIDDEN),
        kv_u32(f"{ARCH}.attention.head_count", HEADS),
        kv_u32(f"{ARCH}.attention.head_dim", HEAD_DIM),
        kv_u32(f"{ARCH}.attention.key_length", HEAD_DIM),
        kv_u32(f"{ARCH}.attention.value_length", HEAD_DIM),
        kv_u32(f"{ARCH}.attention.q_lora_rank", Q_LORA_RANK),
        kv_u32(f"{ARCH}.attention.o_lora_rank", O_LORA_RANK),
        kv_u32(f"{ARCH}.attention.o_groups", O_GROUPS),
        kv_u32(f"{ARCH}.rope.dimension_count", ROPE_DIM),
        kv_f32(f"{ARCH}.rope.freq_base", ROPE_THETA),
        kv_f32(f"{ARCH}.attention.layer_norm_rms_epsilon", c["rms_norm_eps"]),
        kv_u32(f"{ARCH}.expert_count", EXPERTS),
        kv_u32(f"{ARCH}.expert_used_count", EXPERTS_USED),
        kv_u32(f"{ARCH}.expert_feed_forward_length", MOE_INTER),
        kv_u32(f"{ARCH}.expert_shared_count", SHARED_EXPERTS),
        kv_f32(f"{ARCH}.expert_weights_scale", ROUTED_SCALE),
        kv_f32(f"{ARCH}.swiglu_limit", SWIGLU_LIMIT),
        kv_u32(f"{ARCH}.hc_mult", HC_MULT),
        kv_u32(f"{ARCH}.vocab_size", c["vocab_size"]),
        kv_u32(f"{ARCH}.block_size", BLOCK_SIZE),
        kv_u32(f"{ARCH}.mask_token_id", c["mask_token_id"]),
        kv_u32(f"{ARCH}.target_layer_count", TARGET_LAYERS),
        kv_u32_array(f"{ARCH}.target_index_layers", TARGET_KV_LAYERS),
        kv_u32_array(f"{ARCH}.target_kv_layers", TARGET_KV_LAYERS),
        kv_u32(f"{ARCH}.target_index_topk", TOPK),
        kv_bool(f"{ARCH}.attention.causal", False),
        kv_bool(f"{ARCH}.hidden_correction", True),
        kv_bool(f"{ARCH}.attentive_correction", True),
        kv_bool(f"{ARCH}.attentive_correction.block_keys", True),
        kv_string(f"{ARCH}.attentive_correction.block_mode", "gated"),
        kv_string(f"{ARCH}.mtp_fusion", "slot0"),
    ]


def read_f32(files: dict, tensors: dict[str, dict], name: str) -> np.ndarray:
    info = tensors[name]
    f = files[info["shard"]]
    f.seek(info["offset"])
    raw = read_exact(f, info["nbytes"], name)
    if info["dtype"] == "F32":
        arr = np.frombuffer(raw, dtype="<f4").copy()
    elif info["dtype"] == "BF16":
        arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    else:
        fail(f"{name}: cannot read {info['dtype']} as float32")
    if not np.all(np.isfinite(arr)):
        fail(f"{name}: contains non-finite values")
    return arr.reshape(info["shape"])


def read_raw(files: dict, tensors: dict[str, dict], name: str) -> bytes:
    info = tensors[name]
    f = files[info["shard"]]
    f.seek(info["offset"])
    return read_exact(f, info["nbytes"], name)


def verify_q8(original: np.ndarray, data: bytes) -> int | None:
    blocks = original.reshape(-1, 32)
    q = np.frombuffer(data, dtype=np.uint8).reshape(-1, 34)
    d = q[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(-1)
    qs = q[:, 2:].copy().view(np.int8).astype(np.float32)
    deq = qs * d[:, None]
    exact_d = np.abs(blocks).max(axis=1) / np.float32(127.0)
    tol = 0.5 * exact_d + 128.0 * np.abs(d - exact_d) + 1e-12
    err = np.abs(deq - blocks).max(axis=1)
    good = np.isfinite(exact_d) & np.isfinite(d) & np.isfinite(err) & np.isfinite(tol) & (err <= tol)
    return None if good.all() else int(good.argmin())


def repack_mxfp4_expert(w_bytes: bytes, s_bytes: bytes, out_dim: int, in_dim: int, name: str) -> bytes:
    n_blocks = out_dim * (in_dim // 32)
    src = np.frombuffer(w_bytes, dtype=np.uint8).reshape(n_blocks, 16)
    scales = np.frombuffer(s_bytes, dtype=np.uint8).reshape(n_blocks)
    if np.any(scales == 255):
        fail(f"{name}: non-finite E8M0 scale 255")
    lo_bytes = src[:, 0:8]
    hi_bytes = src[:, 8:16]
    lo_nibbles = np.empty((n_blocks, 16), dtype=np.uint8)
    lo_nibbles[:, 0::2] = lo_bytes & 0x0F
    lo_nibbles[:, 1::2] = lo_bytes >> 4
    hi_nibbles = np.empty((n_blocks, 16), dtype=np.uint8)
    hi_nibbles[:, 0::2] = hi_bytes & 0x0F
    hi_nibbles[:, 1::2] = hi_bytes >> 4
    out = np.empty((n_blocks, 17), dtype=np.uint8)
    out[:, 0] = scales
    out[:, 1:] = lo_nibbles | (hi_nibbles << 4)
    rt_lo = out[:, 1:] & 0x0F
    rt_hi = out[:, 1:] >> 4
    rt = np.empty((n_blocks, 16), dtype=np.uint8)
    rt[:, 0:8] = rt_lo[:, 0::2] | (rt_lo[:, 1::2] << 4)
    rt[:, 8:16] = rt_hi[:, 0::2] | (rt_hi[:, 1::2] << 4)
    if not np.array_equal(out[:, 0], scales) or not np.array_equal(rt, src):
        fail(f"{name}: MXFP4 nibble repack round-trip mismatch")
    return out.tobytes()


def convert(src_dir: Path, out_path: Path, overwrite: bool, name: str) -> None:
    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        fail(f"missing {cfg_path}")
    c = check_config(json.loads(cfg_path.read_text()))
    tensors, shard_paths = load_shard_index(src_dir)
    plan = build_plan(tensors)
    kvs = metadata(c, name)

    header = b"".join(kvs)
    infos = b"".join(
        pack_string(t["name"]) + struct.pack("<I", len(t["dims"]))
        + struct.pack(f"<{len(t['dims'])}Q", *t["dims"])
        + struct.pack("<IQ", t["qtype"], t["offset"])
        for t in plan
    )
    head = b"GGUF" + struct.pack("<IQQ", 3, len(plan), len(kvs)) + header + infos
    data_start = align(len(head), GGUF_ALIGNMENT)

    if out_path.exists() and not overwrite:
        fail(f"{out_path} exists; pass --overwrite")

    files = {sname: open(path, "rb") for sname, path in shard_paths.items()}
    partial = Path(str(out_path) + ".partial")
    try:
        for i in range(LAYERS):
            bvl = read_f32(files, tensors, f"model.layers.{i}.ffn.gate.bias_vl")
            if np.any(bvl != 0.0):
                fail(f"model.layers.{i}.ffn.gate.bias_vl is non-zero")
        gate = read_f32(files, tensors, "model.mtp_fusion.gate")

        with open(partial, "wb") as out_f:
            out_f.write(head)
            out_f.write(bytes(data_start - len(head)))
            for item in plan:
                if out_f.tell() != data_start + item["offset"]:
                    fail(f"{item['name']}: write position mismatch")
                kind = item["kind"]
                if kind == "mxfp4_exps":
                    in_dim, out_dim, n_exp = item["dims"]
                    written = 0
                    for wn in item["src"]:
                        sn = wn.removesuffix(".weight") + ".scale"
                        packed = repack_mxfp4_expert(
                            read_raw(files, tensors, wn),
                            read_raw(files, tensors, sn),
                            out_dim, in_dim, wn,
                        )
                        out_f.write(packed)
                        written += len(packed)
                    if written != item["nbytes"]:
                        fail(f"{item['name']}: encoded {written} bytes, planned {item['nbytes']}")
                elif kind == "f32":
                    vals = read_f32(files, tensors, item["src"])
                    data = vals.astype("<f4").tobytes()
                    if len(data) != item["nbytes"]:
                        fail(f"{item['name']}: encoded {len(data)} bytes, planned {item['nbytes']}")
                    if not np.array_equal(np.frombuffer(data, dtype="<f4"), vals.reshape(-1)):
                        fail(f"{item['name']}: F32 round-trip mismatch")
                    out_f.write(data)
                elif kind == "f16":
                    vals = read_f32(files, tensors, item["src"])
                    if np.any(np.abs(vals) > 65504.0):
                        fail(f"{item['name']}: F16 overflow")
                    f16 = vals.astype("<f2")
                    if not np.all(np.isfinite(f16)):
                        fail(f"{item['name']}: non-finite F16 values")
                    data = f16.tobytes()
                    if len(data) != item["nbytes"]:
                        fail(f"{item['name']}: encoded {len(data)} bytes, planned {item['nbytes']}")
                    out_f.write(data)
                elif kind in ("q8", "eh_proj"):
                    vals = read_f32(files, tensors, item["src"])
                    if kind == "eh_proj":
                        vals = (vals * gate[:, None]).astype(np.float32)
                    data = f32_to_q8_0(vals.reshape(-1, item["dims"][0]))
                    if len(data) != item["nbytes"]:
                        fail(f"{item['name']}: encoded {len(data)} bytes, planned {item['nbytes']}")
                    bad = verify_q8(vals, data)
                    if bad is not None:
                        fail(f"{item['name']}: Q8_0 block {bad} failed half-step check")
                    out_f.write(data)
                else:
                    fail(f"unknown plan kind {kind}")
                pad = align(item["nbytes"], GGUF_ALIGNMENT) - item["nbytes"]
                if pad:
                    out_f.write(bytes(pad))
                print(f"{item['name']:<48} {QTYPE_LABELS[item['qtype']]:<5} "
                      f"{item['nbytes'] / (1 << 20):9.1f} MiB", file=sys.stderr)
            out_f.flush()
            os.fsync(out_f.fileno())
    finally:
        for f in files.values():
            f.close()

    parsed = parse(str(partial))
    got = {t["name"]: t for t in parsed["tensors"]}
    if len(got) != len(plan):
        fail(f"output has {len(got)} tensors, planned {len(plan)}")
    if parsed["data_start"] != data_start:
        fail("parsed data_start mismatch")
    for item in plan:
        g = got.get(item["name"])
        if g is None or g["dims"] != item["dims"] or g["type"] != item["qtype"] or \
                g["offset"] != item["offset"] or g["bytes"] != item["nbytes"]:
            fail(f"{item['name']}: parsed header mismatch")
        if (parsed["data_start"] + g["offset"]) % GGUF_ALIGNMENT:
            fail(f"{item['name']}: unaligned offset")
    with open(partial, "rb") as f:
        if f.read(len(head)) != head:
            fail("written header mismatch")
    os.replace(partial, out_path)
    total = out_path.stat().st_size
    print(f"wrote {out_path}: {len(plan)} tensors, {total / (1 << 30):.2f} GiB, "
          f"target layers {TARGET_KV_LAYERS} of {TARGET_LAYERS}, block {BLOCK_SIZE}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--name", default="DeepSeek-V4.1-Flash-DFly2")
    args = ap.parse_args()
    convert(args.src_dir, args.out, args.overwrite, args.name)


if __name__ == "__main__":
    main()
