#!/usr/bin/env python3
"""Build the GLM-5.3-Flash DFly2 drafter GGUF from AngelSlim/GLM-5.3-Flash-DFly2-B6.

Usage:
  glm53_dfly2_convert.py SRC_DIR OUT.gguf [--q8] [--bf16] [--overwrite] [--name NAME] [--quants-library LIB]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm53_quantize import (
    GGUF_ALIGNMENT,
    QTYPE_BF16,
    QTYPE_F32,
    QTYPE_NAMES,
    QTYPE_Q4_K,
    QTYPE_Q8_0,
    align,
    kv_bool,
    kv_f32,
    kv_string,
    kv_u32,
    kv_u32_array,
    pack_string,
)
from gguf_bf16_to_q8_0 import f32_to_q8_0, parse

ARCH = "dfly2"
TARGET_ARCH = "glm5-next"
LAYERS = 3
BLOCK = 6
TOPK = 2048
MAX_BLOCK_SLOTS = 16


def fail(message):
    sys.exit(f"glm53_dfly2_convert: {message}")


def load_quants_lib(path):
    if not path:
        suffix = "dylib" if sys.platform == "darwin" else "so"
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"libds4quants.{suffix}")
    if not os.path.exists(path):
        fail(f"missing {path}; run 'make -C engine/gguf-tools quants-shared'")
    lib = ctypes.CDLL(path)
    lib.ds4q_quantize_init.argtypes = [ctypes.c_int]
    lib.ds4q_quantize_chunk.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ds4q_quantize_chunk.restype = ctypes.c_size_t
    lib.ds4q_dequantize_row.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int64,
    ]
    lib.ds4q_dequantize_row.restype = ctypes.c_bool
    lib.ds4q_f32_to_bf16_row.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int64,
    ]
    lib.ds4q_quantize_init(QTYPE_Q4_K)
    return lib


def f32_to_bf16_bytes(lib, arr):
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    out = np.empty(flat.size, dtype=np.uint16)
    lib.ds4q_f32_to_bf16_row(
        flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        flat.size,
    )
    return out.tobytes()


def f32_to_q4_k_bytes(lib, arr):
    mat = np.ascontiguousarray(arr, dtype=np.float32)
    nrows, ncols = mat.shape
    if ncols % 256:
        fail(f"Q4_K requires ncols divisible by 256, got {ncols}")
    nbytes = nrows * (ncols // 256) * 144
    buf = ctypes.create_string_buffer(nbytes)
    written = lib.ds4q_quantize_chunk(
        QTYPE_Q4_K,
        mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        buf,
        0,
        nrows,
        ncols,
        None,
    )
    if written != nbytes:
        fail(f"Q4_K wrote {written} bytes, expected {nbytes}")
    return buf.raw


def verify_q4_k_sample(lib, original_2d, data, name):
    nrows, ncols = original_2d.shape
    row_bytes = (ncols // 256) * 144
    deq = np.empty(ncols, dtype=np.float32)
    sample_rows = sorted({0, nrows // 2, nrows - 1})
    for r in sample_rows:
        row_raw = data[r * row_bytes : (r + 1) * row_bytes]
        ok = lib.ds4q_dequantize_row(
            QTYPE_Q4_K,
            ctypes.c_char_p(row_raw),
            deq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ncols,
        )
        if not ok or not np.isfinite(deq).all():
            fail(f"{name}: Q4_K row {r} failed dequantization or produced non-finite values")
        ref = original_2d[r]
        ref_norm = float(np.linalg.norm(ref))
        if ref_norm > 1e-6:
            rel = float(np.linalg.norm(deq - ref)) / ref_norm
            if rel > 0.12:
                fail(f"{name}: Q4_K row {r} relative L2 error {rel:.4f} exceeds 0.12")


def verify_q8(original, data):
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


def bf16_to_f32(raw):
    return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def read_exact(f, size, name):
    raw = f.read(size)
    if len(raw) != size:
        fail(f"{name}: short read ({len(raw)} of {size} bytes)")
    return raw


def check_config(cfg):
    if cfg.get("model_type") != "glm5_next_text":
        fail(f"model_type {cfg.get('model_type')!r}: expected 'glm5_next_text'")
    archs = cfg.get("architectures") or []
    if "DFlyGlm53DraftModel" not in archs:
        fail(f"architectures {archs!r}: expected DFlyGlm53DraftModel")
    dc = cfg.get("dflash_config") or {}
    hc = dc.get("hidden_correction") or {}
    att = hc.get("attentive") or {}
    if cfg.get("num_hidden_layers") != LAYERS:
        fail(f"num_hidden_layers {cfg.get('num_hidden_layers')}: expected {LAYERS}")
    if cfg.get("hidden_size") != 4096:
        fail(f"hidden_size {cfg.get('hidden_size')}: expected 4096")
    if cfg.get("num_attention_heads") != 64:
        fail(f"num_attention_heads {cfg.get('num_attention_heads')}: expected 64")
    if cfg.get("q_lora_rank") != 1536 or cfg.get("kv_lora_rank") != 512:
        fail("unexpected MLA LoRA ranks")
    if cfg.get("qk_nope_head_dim") != 256 or cfg.get("qk_rope_head_dim") != 0 or cfg.get("v_head_dim") != 256:
        fail("unexpected MLA head dimensions (expected NoPE 256/0/256)")
    if not cfg.get("mhc") or cfg.get("hc_mult") != 4 or cfg.get("hc_sinkhorn_iters") != 20:
        fail("unexpected mHC configuration")
    if cfg.get("n_routed_experts") != 128 or cfg.get("num_experts_per_tok") != 3 or cfg.get("n_shared_experts") != 1:
        fail("unexpected MoE expert counts")
    if cfg.get("moe_intermediate_size") != 2048:
        fail("unexpected moe_intermediate_size")
    if cfg.get("scoring_func") != "sigmoid" or not cfg.get("norm_topk_prob"):
        fail("unexpected router scoring/norm config")
    if dc.get("block_size") != BLOCK or not dc.get("causal"):
        fail(f"unexpected dflash_config block_size/causal: {dc}")
    if dc.get("mtp_fusion") != "slot0":
        fail(f"mtp_fusion {dc.get('mtp_fusion')!r}: expected 'slot0'")
    kv_layers = list(dc.get("target_kv_layers") or [])
    if len(kv_layers) != LAYERS or dc.get("target_index_topk") != TOPK:
        fail(f"unexpected target_kv_layers={kv_layers} or target_index_topk={dc.get('target_index_topk')}")
    src_layer = int(att.get("source_layer", -1))
    if src_layer < 0:
        src_layer += LAYERS
    if not (0 <= src_layer < LAYERS):
        fail(f"invalid attentive.source_layer {att.get('source_layer')}")
    if att.get("block_mode") != "gated" or att.get("block_kv_in") != "hidden_embed":
        fail(f"unexpected attentive config: {att}")
    if int(hc.get("intermediate_size", 0)) != 4096:
        fail(f"unexpected hidden_correction intermediate_size: {hc}")
    return {
        "hidden_size": int(cfg["hidden_size"]),
        "intermediate_size": int(cfg.get("intermediate_size", 12288)),
        "num_attention_heads": int(cfg["num_attention_heads"]),
        "q_lora_rank": int(cfg["q_lora_rank"]),
        "kv_lora_rank": int(cfg["kv_lora_rank"]),
        "qk_nope_head_dim": int(cfg["qk_nope_head_dim"]),
        "qk_rope_head_dim": int(cfg["qk_rope_head_dim"]),
        "v_head_dim": int(cfg["v_head_dim"]),
        "rms_norm_eps": float(cfg["rms_norm_eps"]),
        "vocab_size": int(cfg["vocab_size"]),
        "n_routed_experts": int(cfg["n_routed_experts"]),
        "num_experts_per_tok": int(cfg["num_experts_per_tok"]),
        "n_shared_experts": int(cfg["n_shared_experts"]),
        "moe_intermediate_size": int(cfg["moe_intermediate_size"]),
        "routed_scaling_factor": float(cfg["routed_scaling_factor"]),
        "swiglu_limit": float(cfg.get("swiglu_limit", 10.0)),
        "shared_expert_swiglu_clamp": bool(cfg.get("shared_expert_swiglu_clamp", True)),
        "hc_mult": int(cfg["hc_mult"]),
        "hc_sinkhorn_iters": int(cfg["hc_sinkhorn_iters"]),
        "hc_eps": float(cfg["hc_eps"]),
        "target_layer_count": len(cfg.get("indexer_types") or []) or 45,
        "block_size": int(dc["block_size"]),
        "mask_token_id": int(dc["mask_token_id"]),
        "target_kv_layers": kv_layers,
        "target_index_topk": int(dc["target_index_topk"]),
        "mtp_fusion": str(dc["mtp_fusion"]),
        "hc_intermediate": int(hc["intermediate_size"]),
        "att_source_layer": src_layer,
        "att_block_mode": str(att["block_mode"]),
        "att_block_kv_in": str(att["block_kv_in"]),
    }


class ShardedSafetensors:
    def __init__(self, src_dir):
        self.src_dir = src_dir
        idx_path = os.path.join(src_dir, "model.safetensors.index.json")
        if not os.path.exists(idx_path):
            fail(f"missing {idx_path}")
        self.weight_map = json.load(open(idx_path))["weight_map"]
        self.files = {}
        self.headers = {}
        self.bases = {}
        for shard in sorted(set(self.weight_map.values())):
            path = os.path.join(src_dir, shard)
            if not os.path.exists(path):
                fail(f"missing shard {path}")
            f = open(path, "rb")
            hlen = struct.unpack("<Q", read_exact(f, 8, shard))[0]
            hdr = json.loads(read_exact(f, hlen, shard))
            self.files[shard] = f
            self.headers[shard] = hdr
            self.bases[shard] = 8 + hlen

    def close(self):
        for f in self.files.values():
            f.close()

    def info(self, key):
        shard = self.weight_map.get(key)
        if not shard:
            fail(f"missing source tensor {key}")
        entry = self.headers[shard].get(key)
        if not isinstance(entry, dict):
            fail(f"tensor {key} missing from shard {shard}")
        return shard, entry

    def check_tensor(self, key, expect_shape, expect_dtype):
        shard, entry = self.info(key)
        if entry["shape"] != expect_shape:
            fail(f"{key}: shape {entry['shape']}, expected {expect_shape}")
        if entry["dtype"] != expect_dtype:
            fail(f"{key}: dtype {entry['dtype']}, expected {expect_dtype}")
        start, end = entry["data_offsets"]
        elem_bytes = {"BF16": 2, "F32": 4}[expect_dtype]
        need = elem_bytes * math.prod(expect_shape)
        if end - start != need:
            fail(f"{key}: byte span {end - start}, expected {need}")
        return shard, self.bases[shard] + start, need, expect_dtype

    def read_f32(self, key, expect_shape, expect_dtype):
        shard, offset, nbytes, dtype = self.check_tensor(key, expect_shape, expect_dtype)
        f = self.files[shard]
        f.seek(offset)
        raw = read_exact(f, nbytes, key)
        if dtype == "F32":
            arr = np.frombuffer(raw, dtype="<f4").copy()
        else:
            arr = bf16_to_f32(raw)
        if not np.isfinite(arr).all():
            fail(f"{key}: contains non-finite values")
        return arr.reshape(expect_shape), raw


def build_plan(c, expert_qtype, dense_qtype):
    h = c["hidden_size"]
    nh = c["num_attention_heads"]
    ql = c["q_lora_rank"]
    kl = c["kv_lora_rank"]
    nope = c["qk_nope_head_dim"]
    vd = c["v_head_dim"]
    ne = c["n_routed_experts"]
    ff_exp = c["moe_intermediate_size"]
    hc_m = c["hc_mult"]
    hc_mix = hc_m * (hc_m + 2)
    hc_dim = hc_m * h
    hc_ff = c["hc_intermediate"]

    specs = []
    consumed = set()

    def add(name, kind, qtype, dims, src_keys, src_shape, src_dtype):
        for k in src_keys:
            consumed.add(k)
        n = math.prod(dims)
        if qtype == QTYPE_Q8_0 and dims[0] % 32:
            fail(f"{name}: width {dims[0]} incompatible with Q8_0")
        if qtype == QTYPE_Q4_K and dims[0] % 256:
            fail(f"{name}: width {dims[0]} incompatible with Q4_K")
        nbytes = {
            QTYPE_F32: 4 * n,
            QTYPE_BF16: 2 * n,
            QTYPE_Q8_0: n // 32 * 34,
            QTYPE_Q4_K: n // 256 * 144,
        }[qtype]
        specs.append({
            "name": name,
            "kind": kind,
            "qtype": qtype,
            "dims": dims,
            "src_keys": src_keys,
            "src_shape": src_shape,
            "src_dtype": src_dtype,
            "nbytes": nbytes,
        })

    for i in range(LAYERS):
        s = f"model.layers.{i}."
        d = f"blk.{i}."
        add(d + "hc_attn_fn.weight", "bf16_from_f32", QTYPE_BF16, [hc_dim, hc_mix], [s + "hc_attn_fn"], [hc_mix, hc_dim], "F32")
        add(d + "hc_attn_scale.weight", "f32", QTYPE_F32, [3], [s + "hc_attn_scale"], [3], "F32")
        add(d + "hc_attn_base.weight", "f32", QTYPE_F32, [hc_mix], [s + "hc_attn_base"], [hc_mix], "F32")
        add(d + "hc_ffn_fn.weight", "bf16_from_f32", QTYPE_BF16, [hc_dim, hc_mix], [s + "hc_ffn_fn"], [hc_mix, hc_dim], "F32")
        add(d + "hc_ffn_scale.weight", "f32", QTYPE_F32, [3], [s + "hc_ffn_scale"], [3], "F32")
        add(d + "hc_ffn_base.weight", "f32", QTYPE_F32, [hc_mix], [s + "hc_ffn_base"], [hc_mix], "F32")
        add(d + "attn_norm.weight", "f32", QTYPE_F32, [h], [s + "input_layernorm.weight"], [h], "BF16")
        add(d + "attn_q_a.weight", "matrix", dense_qtype, [h, ql], [s + "self_attn.q_a_proj.weight"], [ql, h], "BF16")
        add(d + "attn_q_a_norm.weight", "f32", QTYPE_F32, [ql], [s + "self_attn.q_a_layernorm.weight"], [ql], "BF16")
        add(d + "attn_q_b.weight", "matrix", dense_qtype, [ql, nh * nope], [s + "self_attn.q_b_proj.weight"], [nh * nope, ql], "BF16")
        add(d + "attn_kv_a_mqa.weight", "matrix", dense_qtype, [h, kl], [s + "self_attn.kv_a_proj_with_mqa.weight"], [kl, h], "BF16")
        add(d + "attn_kv_a_norm.weight", "f32", QTYPE_F32, [kl], [s + "self_attn.kv_a_layernorm.weight"], [kl], "BF16")
        add(d + "attn_k_b.weight", "k_b", QTYPE_Q8_0, [nope, kl, nh], [s + "self_attn.kv_b_proj.weight"], [nh * (nope + vd), kl], "BF16")
        add(d + "attn_v_b.weight", "v_b", QTYPE_Q8_0, [kl, vd, nh], [s + "self_attn.kv_b_proj.weight"], [nh * (nope + vd), kl], "BF16")
        add(d + "attn_output.weight", "matrix", dense_qtype, [nh * vd, h], [s + "self_attn.o_proj.weight"], [h, nh * vd], "BF16")
        add(d + "ffn_norm.weight", "f32", QTYPE_F32, [h], [s + "post_attention_layernorm.weight"], [h], "BF16")
        add(d + "ffn_gate_inp.weight", "f32", QTYPE_F32, [h, ne], [s + "mlp.gate.weight"], [ne, h], "BF16")
        add(d + "exp_probs_b.bias", "f32", QTYPE_F32, [ne], [s + "mlp.gate.e_score_correction_bias"], [ne], "F32")
        add(
            d + "ffn_gate_exps.weight",
            "experts",
            expert_qtype,
            [h, ff_exp, ne],
            [f"{s}mlp.experts.{e}.gate_proj.weight" for e in range(ne)],
            [ff_exp, h],
            "BF16",
        )
        add(
            d + "ffn_up_exps.weight",
            "experts",
            expert_qtype,
            [h, ff_exp, ne],
            [f"{s}mlp.experts.{e}.up_proj.weight" for e in range(ne)],
            [ff_exp, h],
            "BF16",
        )
        add(
            d + "ffn_down_exps.weight",
            "experts",
            expert_qtype,
            [ff_exp, h, ne],
            [f"{s}mlp.experts.{e}.down_proj.weight" for e in range(ne)],
            [h, ff_exp],
            "BF16",
        )
        add(d + "ffn_gate_shexp.weight", "matrix", dense_qtype, [h, ff_exp], [s + "mlp.shared_experts.gate_proj.weight"], [ff_exp, h], "BF16")
        add(d + "ffn_up_shexp.weight", "matrix", dense_qtype, [h, ff_exp], [s + "mlp.shared_experts.up_proj.weight"], [ff_exp, h], "BF16")
        add(d + "ffn_down_shexp.weight", "matrix", dense_qtype, [ff_exp, h], [s + "mlp.shared_experts.down_proj.weight"], [h, ff_exp], "BF16")

    add("output_norm.weight", "f32", QTYPE_F32, [h], ["model.final_norm.weight"], [h], "BF16")
    add("mtp_fusion.enorm.weight", "f32", QTYPE_F32, [h], ["model.mtp_fusion.enorm.weight"], [h], "BF16")
    add("mtp_fusion.hnorm.weight", "f32", QTYPE_F32, [h], ["model.mtp_fusion.hnorm.weight"], [h], "BF16")
    add("mtp_fusion.eh_proj.weight", "eh_proj", QTYPE_Q8_0, [2 * h, h], ["model.mtp_fusion.eh_proj.weight"], [h, 2 * h], "BF16")
    consumed.add("model.mtp_fusion.gate")

    add("hidden_correction.hidden_norm.weight", "f32", QTYPE_F32, [h], ["model.hidden_correction.hidden_norm.weight"], [h], "BF16")
    add("hidden_correction.embed_norm.weight", "f32", QTYPE_F32, [h], ["model.hidden_correction.embed_norm.weight"], [h], "BF16")
    add("hidden_correction.gate.weight", "matrix", dense_qtype, [2 * h, hc_ff], ["model.hidden_correction.gate_proj.weight"], [hc_ff, 2 * h], "BF16")
    add("hidden_correction.up.weight", "matrix", dense_qtype, [2 * h, hc_ff], ["model.hidden_correction.up_proj.weight"], [hc_ff, 2 * h], "BF16")
    add("hidden_correction.down.weight", "matrix", dense_qtype, [hc_ff, h], ["model.hidden_correction.down_proj.weight"], [h, hc_ff], "BF16")

    ap = "model.hidden_correction.attention."
    add("hidden_correction.attn_q_in.weight", "matrix", dense_qtype, [2 * h, ql], [ap + "q_in.weight"], [ql, 2 * h], "BF16")
    add("hidden_correction.attn_q_a_norm.weight", "f32", QTYPE_F32, [ql], [ap + "q_a_layernorm.weight"], [ql], "BF16")
    add("hidden_correction.attn_q_b.weight", "matrix", dense_qtype, [ql, nh * nope], [ap + "q_b_proj.weight"], [nh * nope, ql], "BF16")
    add("hidden_correction.attn_kv_in.weight", "matrix", dense_qtype, [2 * h, kl], [ap + "kv_in.weight"], [kl, 2 * h], "BF16")
    add("hidden_correction.attn_kv_a_norm.weight", "f32", QTYPE_F32, [kl], [ap + "kv_a_layernorm.weight"], [kl], "BF16")
    add("hidden_correction.attn_k_b.weight", "k_b", QTYPE_Q8_0, [nope, kl, nh], [ap + "kv_b_proj.weight"], [nh * (nope + vd), kl], "BF16")
    add("hidden_correction.attn_v_b.weight", "v_b", QTYPE_Q8_0, [kl, vd, nh], [ap + "kv_b_proj.weight"], [nh * (nope + vd), kl], "BF16")
    add("hidden_correction.attn_output.weight", "matrix", dense_qtype, [nh * vd, h], [ap + "o_proj.weight"], [h, nh * vd], "BF16")
    add("hidden_correction.block_gate.weight", "matrix", dense_qtype, [2 * h, nh], [ap + "block_gate.weight"], [nh, 2 * h], "BF16")
    add("hidden_correction.block_gate_bias.weight", "f32", QTYPE_F32, [MAX_BLOCK_SLOTS, nh], [ap + "block_gate_bias"], [nh, MAX_BLOCK_SLOTS], "BF16")
    add("hidden_correction.block_rel_bias.weight", "f32", QTYPE_F32, [MAX_BLOCK_SLOTS, nh], [ap + "block_rel_bias"], [nh, MAX_BLOCK_SLOTS], "BF16")
    add("hidden_correction.block_sink.weight", "f32", QTYPE_F32, [nh], [ap + "block_sink"], [nh], "BF16")

    offset = 0
    for item in specs:
        item["offset"] = offset
        offset += align(item["nbytes"])
    return specs, consumed


def build_metadata(c, name):
    return [
        kv_string("general.architecture", ARCH),
        kv_string("general.name", name),
        kv_u32("general.alignment", GGUF_ALIGNMENT),
        kv_string(f"{ARCH}.target_architecture", TARGET_ARCH),
        kv_u32(f"{ARCH}.block_count", LAYERS),
        kv_u32(f"{ARCH}.embedding_length", c["hidden_size"]),
        kv_u32(f"{ARCH}.feed_forward_length", c["intermediate_size"]),
        kv_u32(f"{ARCH}.expert_count", c["n_routed_experts"]),
        kv_u32(f"{ARCH}.expert_used_count", c["num_experts_per_tok"]),
        kv_u32(f"{ARCH}.expert_shared_count", c["n_shared_experts"]),
        kv_u32(f"{ARCH}.expert_feed_forward_length", c["moe_intermediate_size"]),
        kv_f32(f"{ARCH}.expert_weights_scale", c["routed_scaling_factor"]),
        kv_bool(f"{ARCH}.expert_weights_norm", True),
        kv_f32(f"{ARCH}.swiglu_limit", c["swiglu_limit"]),
        kv_bool(f"{ARCH}.shared_expert_swiglu_clamp", c["shared_expert_swiglu_clamp"]),
        kv_u32(f"{ARCH}.hyper_connection.count", c["hc_mult"]),
        kv_u32(f"{ARCH}.hyper_connection.sinkhorn_iterations", c["hc_sinkhorn_iters"]),
        kv_f32(f"{ARCH}.hyper_connection.epsilon", c["hc_eps"]),
        kv_u32(f"{ARCH}.attention.head_count", c["num_attention_heads"]),
        kv_u32(f"{ARCH}.attention.q_lora_rank", c["q_lora_rank"]),
        kv_u32(f"{ARCH}.attention.kv_lora_rank", c["kv_lora_rank"]),
        kv_u32(f"{ARCH}.attention.key_length", c["qk_nope_head_dim"] + c["qk_rope_head_dim"]),
        kv_u32(f"{ARCH}.attention.key_length_mla", c["qk_nope_head_dim"]),
        kv_u32(f"{ARCH}.attention.value_length", c["v_head_dim"]),
        kv_u32(f"{ARCH}.rope.dimension_count", c["qk_rope_head_dim"]),
        kv_f32(f"{ARCH}.attention.layer_norm_rms_epsilon", c["rms_norm_eps"]),
        kv_u32(f"{ARCH}.vocab_size", c["vocab_size"]),
        kv_u32(f"{ARCH}.block_size", c["block_size"]),
        kv_u32(f"{ARCH}.mask_token_id", c["mask_token_id"]),
        kv_u32(f"{ARCH}.target_layer_count", c["target_layer_count"]),
        kv_u32_array(f"{ARCH}.target_index_layers", list(c["target_kv_layers"])),
        kv_u32_array(f"{ARCH}.target_kv_layers", list(c["target_kv_layers"])),
        kv_u32(f"{ARCH}.target_index_topk", c["target_index_topk"]),
        kv_bool(f"{ARCH}.attention.causal", True),
        kv_bool(f"{ARCH}.hidden_correction", True),
        kv_u32(f"{ARCH}.hidden_correction.intermediate_size", c["hc_intermediate"]),
        kv_bool(f"{ARCH}.hidden_correction.attentive", True),
        kv_u32(f"{ARCH}.hidden_correction.attentive.source_layer", c["att_source_layer"]),
        kv_string(f"{ARCH}.hidden_correction.attentive.block_mode", c["att_block_mode"]),
        kv_string(f"{ARCH}.hidden_correction.attentive.block_kv_in", c["att_block_kv_in"]),
        kv_string(f"{ARCH}.mtp_fusion", c["mtp_fusion"]),
    ]


def encode_item(item, store, lib, c, gate):
    kind = item["kind"]
    qtype = item["qtype"]
    if kind == "experts":
        chunks = []
        for e, key in enumerate(item["src_keys"]):
            arr, raw = store.read_f32(key, item["src_shape"], item["src_dtype"])
            if qtype == QTYPE_BF16:
                chunks.append(raw)
            elif qtype == QTYPE_Q8_0:
                q = f32_to_q8_0(arr)
                if e in (0, len(item["src_keys"]) - 1):
                    bad = verify_q8(arr.reshape(-1), q)
                    if bad is not None:
                        fail(f"{item['name']}[{e}]: Q8_0 block {bad} failed check")
                chunks.append(q)
            elif qtype == QTYPE_Q4_K:
                q = f32_to_q4_k_bytes(lib, arr)
                if e in (0, len(item["src_keys"]) // 2, len(item["src_keys"]) - 1):
                    verify_q4_k_sample(lib, arr, q, f"{item['name']}[{e}]")
                chunks.append(q)
            else:
                fail(f"unsupported expert qtype {qtype}")
        return b"".join(chunks)

    arr, raw = store.read_f32(item["src_keys"][0], item["src_shape"], item["src_dtype"])
    nh = c["num_attention_heads"]
    nope = c["qk_nope_head_dim"]
    kl = c["kv_lora_rank"]

    if kind == "f32":
        data = arr.astype("<f4").tobytes()
        if not np.array_equal(np.frombuffer(data, dtype="<f4"), arr.reshape(-1)):
            fail(f"{item['name']}: F32 mismatch")
        return data
    if kind == "bf16_from_f32":
        return f32_to_bf16_bytes(lib, arr)
    if kind == "k_b":
        heads = arr.reshape(nh, -1, kl)
        vals = np.ascontiguousarray(heads[:, :nope, :].transpose(0, 2, 1))
        data = f32_to_q8_0(vals.reshape(-1, nope))
        bad = verify_q8(vals.reshape(-1), data)
        if bad is not None:
            fail(f"{item['name']}: Q8_0 block {bad} failed check")
        return data
    if kind == "v_b":
        heads = arr.reshape(nh, -1, kl)
        vals = np.ascontiguousarray(heads[:, nope:, :])
        data = f32_to_q8_0(vals.reshape(-1, kl))
        bad = verify_q8(vals.reshape(-1), data)
        if bad is not None:
            fail(f"{item['name']}: Q8_0 block {bad} failed check")
        return data
    if kind == "eh_proj":
        vals = (arr * gate[:, None]).astype(np.float32)
        data = f32_to_q8_0(vals)
        bad = verify_q8(vals.reshape(-1), data)
        if bad is not None:
            fail(f"{item['name']}: Q8_0 block {bad} failed check")
        return data
    if kind == "matrix":
        if qtype == QTYPE_BF16:
            return raw
        if qtype == QTYPE_Q4_K:
            data = f32_to_q4_k_bytes(lib, arr)
            verify_q4_k_sample(lib, arr, data, item["name"])
            return data
        data = f32_to_q8_0(arr)
        bad = verify_q8(arr.reshape(-1), data)
        if bad is not None:
            fail(f"{item['name']}: Q8_0 block {bad} failed check")
        return data
    fail(f"unknown item kind {kind}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src_dir")
    ap.add_argument("out")
    ap.add_argument("--q8", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--attn-q8", action="store_true")
    ap.add_argument("--dense-q4", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--name", default="GLM-5.3-Flash-DFly2-Q4_K")
    ap.add_argument("--quants-library", default=None)
    args = ap.parse_args()

    if args.q8 and args.bf16:
        fail("pass at most one of --q8 or --bf16")
    if args.attn_q8 and (args.q8 or args.bf16 or args.dense_q4):
        fail("--attn-q8 cannot be combined with --q8, --bf16 or --dense-q4")
    if args.dense_q4 and (args.q8 or args.bf16):
        fail("--dense-q4 cannot be combined with --q8 or --bf16")
    if os.path.exists(args.out) and not args.overwrite:
        fail(f"{args.out} exists; pass --overwrite")

    cfg_path = os.path.join(args.src_dir, "config.json")
    c = check_config(json.load(open(cfg_path)))
    lib = load_quants_lib(args.quants_library)
    store = ShardedSafetensors(args.src_dir)
    try:
        expert_qtype = QTYPE_BF16 if args.bf16 else (QTYPE_Q8_0 if args.q8 else QTYPE_Q4_K)
        dense_qtype = QTYPE_BF16 if args.bf16 else (QTYPE_Q8_0 if (args.q8 or args.attn_q8) else QTYPE_Q4_K)
        plan, consumed = build_plan(c, expert_qtype, dense_qtype)

        extra = sorted(set(store.weight_map.keys()) - consumed)
        if extra:
            fail(f"unexpected source tensor {extra[0]} ({len(extra)} unconsumed)")
        missing = sorted(consumed - set(store.weight_map.keys()))
        if missing:
            fail(f"missing source tensor {missing[0]} ({len(missing)} missing)")

        for item in plan:
            for key in item["src_keys"]:
                store.check_tensor(key, item["src_shape"], item["src_dtype"])
        gate, _ = store.read_f32("model.mtp_fusion.gate", [c["hidden_size"]], "BF16")

        kvs = build_metadata(c, args.name)
        header = b"".join(kvs)
        infos = b"".join(
            pack_string(t["name"])
            + struct.pack("<I", len(t["dims"]))
            + struct.pack(f"<{len(t['dims'])}Q", *t["dims"])
            + struct.pack("<IQ", t["qtype"], t["offset"])
            for t in plan
        )
        head = b"GGUF" + struct.pack("<IQQ", 3, len(plan), len(kvs)) + header + infos
        data_start = align(len(head))

        partial = args.out + ".partial"
        with open(partial, "wb") as f:
            f.write(head)
            f.write(bytes(data_start - len(head)))
            for t in plan:
                if f.tell() != data_start + t["offset"]:
                    fail(f"{t['name']}: write offset mismatch")
                data = encode_item(t, store, lib, c, gate)
                if len(data) != t["nbytes"]:
                    fail(f"{t['name']}: encoded {len(data)} bytes, planned {t['nbytes']}")
                f.write(data)
                f.write(bytes(align(t["nbytes"]) - t["nbytes"]))
                print(
                    f"{t['name']:<48} {QTYPE_NAMES[t['qtype']]:<5} {t['nbytes'] / (1 << 20):9.1f} MiB",
                    file=sys.stderr,
                )
            f.flush()
            os.fsync(f.fileno())

        parsed = parse(partial)
        got = {t["name"]: t for t in parsed["tensors"]}
        if len(got) != len(plan):
            fail(f"output has {len(got)} tensors, planned {len(plan)}")
        if parsed["data_start"] != data_start:
            fail("parsed data_start mismatch")
        for t in plan:
            g = got.get(t["name"])
            if (
                g is None
                or g["dims"] != t["dims"]
                or g["type"] != t["qtype"]
                or g["offset"] != t["offset"]
                or g["bytes"] != t["nbytes"]
            ):
                fail(f"{t['name']}: parsed header mismatch")
            if (parsed["data_start"] + g["offset"]) % GGUF_ALIGNMENT:
                fail(f"{t['name']}: unaligned offset")
        with open(partial, "rb") as f:
            if f.read(len(head)) != head:
                fail("written header mismatch")

        os.replace(partial, args.out)
        total = os.path.getsize(args.out)
        print(
            f"wrote {args.out}: {len(plan)} tensors, {total / (1 << 30):.2f} GiB, "
            f"target layers {c['target_kv_layers']} of {c['target_layer_count']}, block {c['block_size']}"
        )
    finally:
        store.close()


if __name__ == "__main__":
    main()
