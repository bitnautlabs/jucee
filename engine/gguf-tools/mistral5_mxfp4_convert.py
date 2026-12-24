
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import struct
import sys
import time
import urllib.request

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
import gguf_header

ALIGNMENT = 16384
DEFAULT_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
DEFAULT_NAME = "Mistral-5-Nano-95B-MXFP4"
DEFAULT_REVISION = "main"

QTYPE_F32 = 0
QTYPE_Q8_0 = 8
QTYPE_MXFP4 = 39

GGUF_UINT32 = 4
GGUF_INT32 = 5
GGUF_FLOAT32 = 6
GGUF_BOOL = 7
GGUF_STRING = 8
GGUF_ARRAY = 9

MXFP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def align_up(x: int, a: int = ALIGNMENT) -> int:
    return (x + a - 1) // a * a


def gguf_str(s) -> bytes:
    b = s if isinstance(s, (bytes, bytearray)) else s.encode("utf-8")
    return struct.pack("<Q", len(b)) + bytes(b)


def kv_u32(k: str, v: int) -> bytes:
    return gguf_str(k) + struct.pack("<II", GGUF_UINT32, int(v))


def kv_f32(k: str, v: float) -> bytes:
    return gguf_str(k) + struct.pack("<If", GGUF_FLOAT32, float(v))


def kv_bool(k: str, v: bool) -> bytes:
    return gguf_str(k) + struct.pack("<I?", GGUF_BOOL, bool(v))


def kv_string(k: str, v: str) -> bytes:
    return gguf_str(k) + struct.pack("<I", GGUF_STRING) + gguf_str(v)


def kv_array(k: str, elem_type: int, values: list) -> bytes:
    out = [gguf_str(k), struct.pack("<IIQ", GGUF_ARRAY, elem_type, len(values))]
    if elem_type == GGUF_STRING:
        out.extend(gguf_str(v) for v in values)
    elif elem_type == GGUF_INT32:
        out.append(struct.pack(f"<{len(values)}i", *values))
    elif elem_type == GGUF_UINT32:
        out.append(struct.pack(f"<{len(values)}I", *values))
    else:
        raise ValueError(f"unsupported array elem_type {elem_type}")
    return b"".join(out)


def tensor_nbytes(qtype: int, shape: tuple[int, ...]) -> int:
    elems = 1
    for d in shape:
        elems *= int(d)
    if qtype == QTYPE_F32:
        return elems * 4
    if qtype == QTYPE_Q8_0:
        if elems % 32:
            raise ValueError(f"Q8_0 element count {elems} is not divisible by 32")
        return elems // 32 * 34
    if qtype == QTYPE_MXFP4:
        if elems % 32:
            raise ValueError(f"MXFP4 element count {elems} is not divisible by 32")
        return elems // 32 * 17
    raise ValueError(f"unsupported qtype {qtype}")


def tensor_header_bytes(name: str, shape: tuple[int, ...], qtype: int, offset: int) -> bytes:
    return (
        gguf_str(name)
        + struct.pack("<I", len(shape))
        + b"".join(struct.pack("<Q", d) for d in shape)
        + struct.pack("<IQ", qtype, offset)
    )


def build_gguf_header(records: list[bytes], tensors: list[dict]) -> bytes:
    return (
        struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(records))
        + b"".join(records)
        + b"".join(tensor_header_bytes(t["name"], t["shape"], t["qtype"], t["offset"]) for t in tensors)
    )


def load_safetensors_header(path: Path) -> dict:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        raw = json.loads(f.read(hdr_len))
    data_off = 8 + hdr_len
    infos = {}
    for k, v in raw.items():
        if k == "__metadata__":
            continue
        start, end = v["data_offsets"]
        infos[k] = {
            "dtype": v["dtype"],
            "shape": tuple(v["shape"]),
            "offset": data_off + start,
            "nbytes": end - start,
        }
    return infos


def fetch_safetensors_header(url: str) -> dict:
    def rng(a: int, b: int) -> bytes:
        req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()

    n = struct.unpack("<Q", rng(0, 7))[0]
    raw = json.loads(rng(8, 8 + n - 1))
    out = {}
    for k, v in raw.items():
        if k == "__metadata__":
            continue
        out[k] = {"dtype": v["dtype"], "shape": tuple(v["shape"])}
    return out




def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def quantize_q8_0_rows(arr_f32: np.ndarray) -> np.ndarray:
    if arr_f32.ndim != 2 or arr_f32.shape[1] % 32 != 0:
        raise ValueError(f"bad Q8_0 input shape {arr_f32.shape}")
    nrows, ncols = arr_f32.shape
    nb = ncols // 32
    blocks = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(nrows, nb, 32)
    amax = np.max(np.abs(blocks), axis=2)
    d = amax / np.float32(127.0)
    safe_d = np.where(d != 0.0, d, np.float32(1.0))
    inv_d = np.where(d != 0.0, np.float32(1.0) / safe_d, np.float32(0.0))
    scaled = blocks * inv_d[:, :, None]
    qs = np.clip(np.trunc(scaled + np.copysign(np.float32(0.5), scaled)), -127, 127).astype(np.int8)
    hd = d.astype(np.float16).view(np.uint16)
    out = np.empty((nrows, nb, 34), dtype=np.uint8)
    out[:, :, 0] = (hd & np.uint16(0xFF)).astype(np.uint8)
    out[:, :, 1] = (hd >> np.uint16(8)).astype(np.uint8)
    out[:, :, 2:] = qs.view(np.uint8)
    return out


def repack_mxfp4_matrix(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    if np.any(scales == 255):
        raise ValueError("nonfinite E8M0 scale (255)")
    rows, half_w = codes.shape
    nb = scales.shape[1]
    if half_w != nb * 16:
        raise ValueError(f"shape mismatch: codes={codes.shape}, scales={scales.shape}")
    c = codes.reshape(rows, nb, 16)
    u = np.empty((rows, nb, 32), dtype=np.uint8)
    u[:, :, 0::2] = c & np.uint8(0x0F)
    u[:, :, 1::2] = c >> np.uint8(4)
    out = np.empty((rows, nb, 17), dtype=np.uint8)
    out[:, :, 0] = scales
    out[:, :, 1:] = u[:, :, :16] | (u[:, :, 16:] << np.uint8(4))
    return out


def unpack_safetensors_mxfp4_ref(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    vals = np.empty((codes.shape[0], codes.shape[1] * 2), dtype=np.float32)
    vals[:, 0::2] = MXFP4_LUT[codes & 15]
    vals[:, 1::2] = MXFP4_LUT[codes >> 4]
    blocks = vals.reshape(*scales.shape, 32)
    np.ldexp(blocks, scales.astype(np.int16)[:, :, None] - 127, out=blocks)
    return vals


def unpack_gguf_mxfp4_ref(packed: np.ndarray) -> np.ndarray:
    rows, nb, _ = packed.shape
    e = packed[:, :, 0]
    qs = packed[:, :, 1:]
    bits = np.where(e == 0, np.uint32(0x00400000), e.astype(np.uint32) << np.uint32(23))
    d = bits.view(np.float32)
    out = np.empty((rows, nb, 32), dtype=np.float32)
    out[:, :, :16] = d[:, :, None] * MXFP4_LUT[qs & 0x0F]
    out[:, :, 16:] = d[:, :, None] * MXFP4_LUT[qs >> 4]
    return out.reshape(rows, nb * 32)




def parse_blocks(pattern: str) -> list[dict]:
    blocks: list[dict] = []
    for idx, ch in enumerate(pattern):
        if ch in "M*":
            blocks.append({"mixer": "gdp" if ch == "M" else "mqa", "ffn": "none",
                           "sublayer": idx, "has_indexer": ch == "*"})
        elif ch in "-E":
            if not blocks or blocks[-1]["ffn"] != "none":
                raise ValueError(f"stray {ch!r} at pattern index {idx}")
            blocks[-1]["ffn"] = "dense" if ch == "-" else "moe"
        else:
            raise ValueError(f"unknown hybrid pattern char {ch!r}")
    if len(blocks) != pattern.count("M") + pattern.count("*"):
        raise ValueError("bad hybrid_layer_pattern")
    return blocks


def build_layout(params: dict) -> tuple[list[dict], list[dict]]:
    dim = int(params["dim"])
    n_heads = int(params["n_heads"])
    n_kv_heads = int(params["n_kv_heads"])
    head_dim = int(params["head_dim"])
    n_hidden = int(params["hidden_dim"])
    vocab = int(params["vocab_size"])
    moe = params["moe"]
    n_experts = int(moe["num_experts"])
    n_used = int(moe["num_experts_per_tok"])
    n_shared = int(moe["num_shared_experts"])
    exp_hidden = int(moe["expert_hidden_dim"])
    latent = int(moe["expert_latent_dim"])
    shared_hidden = exp_hidden * n_shared
    dsa = params["dsa"]
    idx_heads = int(dsa["n_heads"])
    idx_hd = int(dsa["head_dim"])
    idx_topk = int(dsa["topk"])
    gdp = params["gdp"]
    n_qk = int(gdp["n_qk_heads"])
    n_v = int(gdp["n_v_heads"])
    qk_hd = int(gdp["qk_head_dim"])
    v_hd = int(gdp["v_head_dim"])
    conv = int(gdp["conv_kernel_size"])
    house = int(gdp["num_householder"])
    block_count = len(parse_blocks(params["hybrid_layer_pattern"]))
    mtp = params.get("mtp") or {}
    mtp_layers = int(mtp.get("n_layers") or 0)

    tensors: list[dict] = []
    tasks: list[dict] = []

    def add_tensor(name, shape, qtype):
        t = {
            "name": name, "shape": tuple(int(x) for x in shape), "qtype": qtype,
            "nbytes": tensor_nbytes(qtype, shape), "offset": 0,
        }
        tensors.append(t)
        return t

    def dense(src, name, src_shape, qtype=QTYPE_Q8_0, transpose=False):
        if transpose:
            raise ValueError("transpose layout is not used by mistral5")
        gguf_shape = tuple(reversed(src_shape)) if len(src_shape) > 1 else tuple(src_shape)
        t = add_tensor(name, gguf_shape, qtype)
        kind = "f32" if qtype == QTYPE_F32 else "q8"
        tasks.append({"tensor": t, "dst": 0, "kind": kind, "src": src,
                      "src_shape": tuple(src_shape), "nbytes": t["nbytes"]})
        return t

    def f32(src, name, shape):
        return dense(src, name, shape, QTYPE_F32)

    def experts(src_base, part, name, n_layers_shape):
        ne, out_dim, in_dim = n_layers_shape
        t = add_tensor(name, (in_dim, out_dim, ne), QTYPE_MXFP4)
        per = tensor_nbytes(QTYPE_MXFP4, (in_dim, out_dim))
        for e in range(ne):
            tasks.append({
                "tensor": t, "dst": e * per, "kind": "mxfp4",
                "src": f"{src_base}.{e}.{part}.weight",
                "scale_src": f"{src_base}.{e}.{part}.weight_scale",
                "src_shape": (out_dim, in_dim // 2), "scale_shape": (out_dim, in_dim // 32),
            })
        return t


    dense("tok_embeddings.weight", "token_embd.weight", (vocab, dim))
    dense("output.weight", "output.weight", (vocab, dim))
    f32("norm.weight", "output_norm.weight", (dim,))
    f32("wide_residual_readout.read_logit", "output_wide.read_logit", (3,))

    blocks = parse_blocks(params["hybrid_layer_pattern"])
    for b, blk in enumerate(blocks):
        sl = blk["sublayer"]
        pre = f"layers.{sl}."
        bp = f"blk.{b}."
        f32(pre + "attention_norm.weight", bp + "attn_norm.weight", (dim,))
        f32(pre + "attention_connection.reader.read_logit", bp + "attn_wide.read_logit", (3,))
        f32(pre + "attention_connection.writer.write_logit", bp + "attn_wide.write_logit", (3,))
        f32(pre + "attention_connection.writer.discount.retention_logit",
            bp + "attn_wide.retention_logit", (3,))


        fpre = f"layers.{sl + 1}." if blk["ffn"] == "dense" else pre
        if blk["ffn"] != "none":
            f32(fpre + "ffn_norm.weight", bp + "ffn_norm.weight", (dim,))
            f32(fpre + "ffn_connection.reader.read_logit", bp + "ffn_wide.read_logit", (3,))
            f32(fpre + "ffn_connection.writer.write_logit", bp + "ffn_wide.write_logit", (3,))
            f32(fpre + "ffn_connection.writer.discount.retention_logit",
                bp + "ffn_wide.retention_logit", (3,))
        if blk["mixer"] == "gdp":
            q_dim = n_qk * qk_hd
            k_dim = n_qk * house * qk_hd
            v_dim = n_v * house * v_hd
            o_dim = n_v * v_hd
            dense(pre + "attention.wq.weight", bp + "gdp_wq.weight", (q_dim, dim))
            dense(pre + "attention.wk.weight", bp + "gdp_wk.weight", (k_dim, dim))
            dense(pre + "attention.wv.weight", bp + "gdp_wv.weight", (v_dim, dim))
            dense(pre + "attention.w_beta.weight", bp + "gdp_w_beta.weight", (n_v * house, dim))
            dense(pre + "attention.w_decay.weight", bp + "gdp_w_decay.weight", (n_v, dim))
            dense(pre + "attention.wo_gate.weight", bp + "gdp_wo_gate.weight", (o_dim, dim))
            dense(pre + "attention.wo.weight", bp + "gdp_wo.weight", (dim, o_dim))
            f32(pre + "attention.q_conv1d.weight", bp + "gdp_q_conv.weight", (q_dim, conv))
            f32(pre + "attention.k_conv1d.weight", bp + "gdp_k_conv.weight", (k_dim, conv))
            f32(pre + "attention.v_conv1d.weight", bp + "gdp_v_conv.weight", (v_dim, conv))
            f32(pre + "attention.decay.A_log", bp + "gdp_a_log", (n_v,))
            f32(pre + "attention.decay.dt_bias", bp + "gdp_dt_bias", (n_v,))
            f32(pre + "attention.o_norm.weight", bp + "gdp_o_norm.weight", (o_dim,))
        else:
            q_dim = n_heads * head_dim
            kv_dim = n_kv_heads * head_dim
            dense(pre + "attention.wq.weight", bp + "attn_wq.weight", (q_dim, dim))
            dense(pre + "attention.wk.weight", bp + "attn_wk.weight", (kv_dim, dim))
            dense(pre + "attention.wv.weight", bp + "attn_wv.weight", (kv_dim, dim))
            dense(pre + "attention.wo.weight", bp + "attn_wo.weight", (dim, q_dim))
            dense(pre + "attention.indexer.wq_b.weight", bp + "indexer.wq_b.weight",
                  (idx_heads * idx_hd, dim))
            dense(pre + "attention.indexer.wk.weight", bp + "indexer.wk.weight", (idx_hd, dim))
            dense(pre + "attention.indexer.weights_proj.weight",
                  bp + "indexer.weights_proj.weight", (idx_heads, dim))
            f32(pre + "attention.indexer.q_input_norm.weight",
                bp + "indexer.q_input_norm.weight", (dim,))
            f32(pre + "attention.indexer.q_input_norm.bias",
                bp + "indexer.q_input_norm.bias", (dim,))
            f32(pre + "attention.indexer.k_norm.weight", bp + "indexer.k_norm.weight", (idx_hd,))
            f32(pre + "attention.indexer.k_norm.bias", bp + "indexer.k_norm.bias", (idx_hd,))
        if blk["ffn"] == "dense":
            dense(fpre + "ffn.ffn.w1.weight", bp + "ffn_w1.weight", (n_hidden, dim))
            dense(fpre + "ffn.ffn.w2.weight", bp + "ffn_w2.weight", (dim, n_hidden))
        elif blk["ffn"] == "moe":
            f32(pre + "gate.weight", bp + "moe_gate.weight", (n_experts, dim))
            f32(pre + "router_biases", bp + "moe_router_biases", (n_experts,))
            dense(pre + "routed_expert_down_proj.weight", bp + "moe_routed_down.weight",
                  (latent, dim))
            dense(pre + "routed_expert_up_proj.weight", bp + "moe_routed_up.weight",
                  (dim, latent))
            f32(pre + "routed_expert_norm.weight", bp + "moe_routed_norm.weight", (latent,))
            f32(pre + "shortcut_moe_pre_norm.weight", bp + "moe_shortcut_norm.weight", (dim,))
            f32(pre + "shortcut_moe_reader.read_logit", bp + "moe_shortcut_read_logit", (3,))
            dense(pre + "shared_experts.w1.weight", bp + "moe_shared_w1.weight",
                  (shared_hidden, dim))
            dense(pre + "shared_experts.w2.weight", bp + "moe_shared_w2.weight",
                  (dim, shared_hidden))
            experts(pre + "experts", "w1", bp + "moe_experts.w1.weight",
                    (n_experts, exp_hidden, latent))
            experts(pre + "experts", "w2", bp + "moe_experts.w2.weight",
                    (n_experts, latent, exp_hidden))



    for m in range(mtp_layers):
        b = block_count + m
        pre = f"mtp_layers.{m}."
        bp = f"blk.{b}."
        f32(pre + "attention_norm.weight", bp + "attn_norm.weight", (dim,))
        f32(pre + "ffn_norm.weight", bp + "ffn_norm.weight", (dim,))
        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim
        dense(pre + "attention.wq.weight", bp + "attn_wq.weight", (q_dim, dim))
        dense(pre + "attention.wk.weight", bp + "attn_wk.weight", (kv_dim, dim))
        dense(pre + "attention.wv.weight", bp + "attn_wv.weight", (kv_dim, dim))
        dense(pre + "attention.wo.weight", bp + "attn_wo.weight", (dim, q_dim))
        dense(pre + "attention.indexer.wq_b.weight", bp + "indexer.wq_b.weight",
              (idx_heads * idx_hd, dim))
        dense(pre + "attention.indexer.wk.weight", bp + "indexer.wk.weight", (idx_hd, dim))
        dense(pre + "attention.indexer.weights_proj.weight",
              bp + "indexer.weights_proj.weight", (idx_heads, dim))
        f32(pre + "attention.indexer.q_input_norm.weight", bp + "indexer.q_input_norm.weight", (dim,))
        f32(pre + "attention.indexer.q_input_norm.bias", bp + "indexer.q_input_norm.bias", (dim,))
        f32(pre + "attention.indexer.k_norm.weight", bp + "indexer.k_norm.weight", (idx_hd,))
        f32(pre + "attention.indexer.k_norm.bias", bp + "indexer.k_norm.bias", (idx_hd,))
        f32(pre + "gate.weight", bp + "moe_gate.weight", (n_experts, dim))
        f32(pre + "router_biases", bp + "moe_router_biases", (n_experts,))
        dense(pre + "routed_expert_down_proj.weight", bp + "moe_routed_down.weight", (latent, dim))
        dense(pre + "routed_expert_up_proj.weight", bp + "moe_routed_up.weight", (dim, latent))
        f32(pre + "routed_expert_norm.weight", bp + "moe_routed_norm.weight", (latent,))
        f32(pre + "shortcut_moe_pre_norm.weight", bp + "moe_shortcut_norm.weight", (dim,))
        dense(pre + "shared_experts.w1.weight", bp + "moe_shared_w1.weight", (shared_hidden, dim))
        dense(pre + "shared_experts.w2.weight", bp + "moe_shared_w2.weight", (dim, shared_hidden))
        experts(pre + "experts", "w1", bp + "moe_experts.w1.weight",
                (n_experts, exp_hidden, latent))
        experts(pre + "experts", "w2", bp + "moe_experts.w2.weight",
                (n_experts, latent, exp_hidden))
    if mtp_layers:
        dense("mtp_linear.weight", "mtp.eh_proj.weight", (dim, 2 * dim))
        f32("mtp_norm_e.weight", "mtp.enorm.weight", (dim,))
        f32("mtp_norm_h.weight", "mtp.hnorm.weight", (dim,))
        f32("mtp_norm.weight", "mtp.norm.weight", (dim,))

    off = 0
    for t in tensors:
        t["offset"] = off
        off += align_up(t["nbytes"], ALIGNMENT)
    return tensors, tasks


def expected_sources(params: dict, tensors: list[dict], tasks: list[dict]) -> set[str]:
    keys = set()
    for t in tasks:
        keys.add(t["src"])
        if t["kind"] == "mxfp4":
            keys.add(t["scale_src"])
    return keys


def build_metadata(params: dict, tekken: dict, chat_template: str, *,
                   name: str, source_url: str) -> list[bytes]:
    tokens, token_types = build_tokenizer_tokens(tekken, int(params["vocab_size"]))
    moe = params["moe"]
    dsa = params["dsa"]
    gdp = params["gdp"]
    wide = params.get("residual", {}).get("wide_residual") or {}
    mtp = params.get("mtp") or {}
    block_count = len(parse_blocks(params["hybrid_layer_pattern"]))

    records = [
        kv_string("general.architecture", "mistral5"),
        kv_string("general.name", name),
        kv_u32("general.alignment", ALIGNMENT),
        kv_u32("general.quantization_version", 2),
        kv_string("general.source.url", source_url),
        kv_string("general.file_type", "mostly Q8_0"),
    ]
    records += [
        kv_u32("mistral5.block_count", block_count),
        kv_u32("mistral5.context_length", int(params["max_position_embeddings"])),
        kv_u32("mistral5.embedding_length", int(params["dim"])),
        kv_u32("mistral5.feed_forward_length", int(params["hidden_dim"])),
        kv_u32("mistral5.expert_count", int(moe["num_experts"])),
        kv_u32("mistral5.expert_used_count", int(moe["num_experts_per_tok"])),
        kv_u32("mistral5.expert_feed_forward_length", int(moe["expert_hidden_dim"])),
        kv_u32("mistral5.expert_shared_feed_forward_length",
               int(moe["expert_hidden_dim"]) * int(moe["num_shared_experts"])),
        kv_u32("mistral5.expert_latent_dim", int(moe["expert_latent_dim"])),
        kv_f32("mistral5.expert_weights_scale", float(moe["routed_scale"])),
        kv_string("mistral5.expert_router_bias_space", str(moe["router_bias_space"])),
        kv_bool("mistral5.expert_shortcut_moe_pos1", bool(moe.get("shortcut_moe_pos1", False))),
        kv_f32("mistral5.activation_tanh_clamp_scale",
               float(params.get("squared_relu_tanh_clamp_scale", 16.0))),
        kv_u32("mistral5.attention.head_count", int(params["n_heads"])),
        kv_u32("mistral5.attention.head_count_kv", int(params["n_kv_heads"])),
        kv_u32("mistral5.attention.key_length", int(params["head_dim"])),
        kv_u32("mistral5.attention.value_length", int(params["head_dim"])),
        kv_f32("mistral5.attention.layer_norm_rms_epsilon", float(params["norm_eps"])),
        kv_u32("mistral5.attention.indexer.head_count", int(dsa["n_heads"])),
        kv_u32("mistral5.attention.indexer.key_length", int(dsa["head_dim"])),
        kv_u32("mistral5.attention.indexer.top_k", int(dsa["topk"])),
        kv_f32("mistral5.attention.indexer.norm_eps", float(dsa["norm_eps"])),
        kv_string("mistral5.attention.indexer.sharing", str(dsa.get("sharing", ""))),
        kv_bool("mistral5.attention.indexer.fp8", bool(dsa.get("fp8_indexer", False))),
        kv_u32("mistral5.gdp.n_qk_heads", int(gdp["n_qk_heads"])),
        kv_u32("mistral5.gdp.n_v_heads", int(gdp["n_v_heads"])),
        kv_u32("mistral5.gdp.qk_head_dim", int(gdp["qk_head_dim"])),
        kv_u32("mistral5.gdp.v_head_dim", int(gdp["v_head_dim"])),
        kv_u32("mistral5.gdp.conv_kernel", int(gdp["conv_kernel_size"])),
        kv_u32("mistral5.gdp.num_householder", int(gdp["num_householder"])),
        kv_u32("mistral5.residual.count", int(wide.get("num_residuals", 3))),
        kv_f32("mistral5.residual.max_forget",
               float((wide.get("retention") or {}).get("max_forget", 0.1))),
        kv_bool("mistral5.residual.wide_embedding", bool(wide.get("wide_embedding", False))),
        kv_string("mistral5.layer_pattern", str(params["hybrid_layer_pattern"])),
        kv_bool("mistral5.unembed_logits_fp32", bool(params.get("unemb_logits_in_fp32", True))),
        kv_u32("mistral5.mtp.layers", int(mtp.get("n_layers", 0))),
        kv_u32("mistral5.mtp.depth", int(mtp.get("depth", 0))),
        kv_bool("mistral5.mtp.shortcut_moe", bool(mtp.get("shortcut_moe", False))),
        kv_string("mistral5.mtp.norm_strategy", str(mtp.get("norm_strategy", "megatron"))),
        kv_u32("mistral5.vision.image_token_id", int(params["vision_encoder"]["image_token_id"])),
        kv_u32("mistral5.vision.image_break_token_id",
               int(params["vision_encoder"]["image_break_token_id"])),
        kv_u32("mistral5.vision.image_end_token_id",
               int(params["vision_encoder"]["image_end_token_id"])),
    ]
    lower = (gdp.get("decay") or {}).get("lower_bound")
    if lower is not None:
        records.append(kv_f32("mistral5.gdp.decay_lower_bound", float(lower)))
    records += [
        kv_string("tokenizer.ggml.model", "tekken"),
        kv_string("tokenizer.ggml.pre", "mistral5-n4v6"),
        kv_array("tokenizer.ggml.tokens", GGUF_STRING, tokens),
        kv_array("tokenizer.ggml.merges", GGUF_STRING, []),
        kv_array("tokenizer.ggml.token_type", GGUF_INT32, token_types),
        kv_u32("tokenizer.ggml.bos_token_id", 1),
        kv_u32("tokenizer.ggml.eos_token_id", 2),
        kv_u32("tokenizer.ggml.eot_token_id", 2),
        kv_u32("tokenizer.ggml.unknown_token_id", 0),
        kv_u32("tokenizer.ggml.padding_token_id", 11),
        kv_bool("tokenizer.ggml.add_bos_token", True),
        kv_string("tokenizer.chat_template", chat_template),
        kv_string("mistral5.tokenizer.regex", str(tekken["config"]["pattern"])),
    ]
    return records


def build_tokenizer_tokens(tekken: dict, vocab_size: int) -> tuple[list[bytes], list[int]]:
    specials = tekken["special_tokens"]
    vocab = tekken["vocab"]
    n_special = len(specials)
    if n_special + len(vocab) != vocab_size:
        raise ValueError(f"special {n_special} + vocab {len(vocab)} != vocab_size {vocab_size}")
    tokens: list[bytes] = []
    types: list[int] = []
    for item in sorted(specials, key=lambda x: x["rank"]):
        tokens.append(item["token_str"].encode("utf-8"))
        types.append(3)
    for rc in sorted(vocab, key=lambda x: x["rank"]):
        rank = int(rc["rank"])
        if len(tokens) != n_special + rank:
            raise ValueError(f"tekken vocab rank {rank} out of order at id {len(tokens)}")
        raw = rc.get("token_bytes")
        tokens.append(base64.b64decode(raw) if raw is not None else rc["token_str"].encode("utf-8"))
        types.append(1)
    if len(tokens) != vocab_size:
        raise ValueError("token table size mismatch")
    return tokens, types




def _open_memmap(path: Path, info: dict, dtype):
    if info["dtype"] not in ("BF16", "F32", "F16"):
        raise ValueError(f"unexpected float dtype {info['dtype']}")
    return np.memmap(path, mode="r", offset=info["offset"], shape=info["shape"], dtype=dtype)


def write_f32(fp, st_path: Path, info: dict, task: dict) -> int:
    if info["dtype"] == "F32":
        mm = np.memmap(st_path, mode="r", offset=info["offset"], shape=info["shape"], dtype="<f4")
        n = mm.size
        step = max(1, (8 << 20) // 4)
        flat = mm.reshape(-1)
        for i in range(0, n, step):
            fp.write(np.ascontiguousarray(flat[i:i + step], dtype=np.float32).tobytes())
        return n * 4
    dtype = "<u2" if info["dtype"] == "BF16" else "<f2"
    mm = _open_memmap(st_path, info, dtype)
    flat = mm.reshape(-1)
    n = flat.size
    step = max(1, (8 << 20) // 4)
    for i in range(0, n, step):
        sl = flat[i:i + step]
        out = bf16_u16_to_f32(sl) if info["dtype"] == "BF16" else sl.astype(np.float32)
        fp.write(np.ascontiguousarray(out, dtype=np.float32).tobytes())
    return n * 4


def write_q8(fp, st_path: Path, info: dict, task: dict, chunk_rows: int = 128) -> int:
    rows, cols = info["shape"]
    dtype = {"BF16": "<u2", "F32": "<f4", "F16": "<f2"}[info["dtype"]]
    mm = np.memmap(st_path, mode="r", offset=info["offset"], shape=(rows, cols), dtype=dtype)
    written = 0
    for r in range(0, rows, chunk_rows):
        sl = mm[r:r + chunk_rows]
        if info["dtype"] == "BF16":
            f32 = bf16_u16_to_f32(sl)
        elif info["dtype"] == "F16":
            f32 = sl.astype(np.float32)
        else:
            f32 = np.asarray(sl, dtype=np.float32)
        q = quantize_q8_0_rows(f32)
        fp.write(q.data)
        written += q.nbytes
    return written


def write_mxfp4(fp, st_path: Path, infos: dict, task: dict) -> int:
    c_info = infos[task["src"]]
    s_info = infos[task["scale_src"]]
    rows, half_w = c_info["shape"]
    nb = s_info["shape"][1]
    if c_info["dtype"] != "U8" or s_info["dtype"] != "U8":
        raise ValueError(f"{task['src']}: MXFP4 codes/scales are not U8")
    if tuple(c_info["shape"]) != task["src_shape"] or tuple(s_info["shape"]) != task["scale_shape"]:
        raise ValueError(f"{task['src']}: unexpected MXFP4 shape {c_info['shape']} / {s_info['shape']}")
    codes = np.memmap(st_path, mode="r", offset=c_info["offset"], shape=c_info["shape"], dtype=np.uint8)
    scales = np.memmap(st_path, mode="r", offset=s_info["offset"], shape=s_info["shape"], dtype=np.uint8)
    packed = repack_mxfp4_matrix(codes, scales)
    fp.write(np.ascontiguousarray(packed).tobytes())
    return packed.nbytes




def verify_source_shapes(params: dict, tensors: list[dict], tasks: list[dict], infos: dict) -> None:
    for task in tasks:
        src = task["src"]
        if src not in infos:
            raise ValueError(f"source tensor missing: {src}")
        info = infos[src]
        if task["kind"] == "mxfp4":
            sc = task["scale_src"]
            if sc not in infos:
                raise ValueError(f"source tensor missing: {sc}")
            if tuple(info["shape"]) != task["src_shape"] or info["dtype"] != "U8":
                raise ValueError(f"{src}: expected {task['src_shape']} U8, got {info['dtype']} {info['shape']}")
            if tuple(infos[sc]["shape"]) != task["scale_shape"] or infos[sc]["dtype"] != "U8":
                raise ValueError(f"{sc}: unexpected scale tensor {infos[sc]['dtype']} {infos[sc]['shape']}")
        else:
            if tuple(info["shape"]) != task["src_shape"]:
                raise ValueError(f"{src}: expected shape {task['src_shape']}, got {info['shape']}")
            if task["kind"] == "q8" and info["dtype"] not in ("BF16", "F32", "F16"):
                raise ValueError(f"{src}: cannot Q8_0-quantize {info['dtype']}")
            if task["kind"] == "f32" and info["dtype"] not in ("BF16", "F32", "F16"):
                raise ValueError(f"{src}: cannot widen {info['dtype']} to F32")



def hf_fetch(repo: str, revision: str, name: str, dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    part = dest.with_name(dest.name + ".part")
    pos = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "jucee-mistral5-convert"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if pos:
        headers["Range"] = f"bytes={pos}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=300) as r:
        if pos and r.status != 206:
            pos = 0
        with open(part, "ab" if pos else "wb") as f:
            total = int(r.headers.get("Content-Length") or 0) + pos
            got = pos
            while True:
                chunk = r.read(8 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if total % (1 << 30) < len(chunk) or got == total:
                    print(f"  {name}: {got / 1024 ** 3:.2f} GiB", flush=True)
    if pos and total and part.stat().st_size != total:
        raise RuntimeError(f"{name}: downloaded {part.stat().st_size} of {total} bytes")
    os.replace(part, dest)
    return dest


def run_convert(args) -> None:
    repo = args.source_repo
    revision = args.revision
    workdir = Path(args.workdir).expanduser()
    workdir.mkdir(parents=True, exist_ok=True)
    cache_dir = workdir / "hf-cache"
    cache_dir.mkdir(exist_ok=True)
    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = workdir / (out_path.name + ".progress.json")

    meta_dir = workdir / "meta"
    params_path = hf_fetch(repo, revision, "params.json", meta_dir / "params.json")
    index_path = hf_fetch(repo, revision, "consolidated.safetensors.index.json",
                          meta_dir / "consolidated.safetensors.index.json")
    tekken_path = hf_fetch(repo, revision, "tekken.json", meta_dir / "tekken.json")
    params = json.loads(params_path.read_bytes())
    weight_map = json.loads(index_path.read_bytes())["weight_map"]
    tekken = json.loads(tekken_path.read_bytes())
    chat_template_path = TOOLS_DIR / "mistral5_chat_template.jinja"
    chat_template = chat_template_path.read_text() if chat_template_path.exists() else ""
    if not chat_template:
        raise ValueError(f"missing chat template {chat_template_path}")

    tensors, tasks = build_layout(params)
    expected = expected_sources(params, tensors, tasks)

    def ignored(key: str) -> bool:
        if key.endswith(".qscale_weight"):
            return True
        return key.startswith(("vision_encoder.", "vision_language_adapter.", "patch_merger.",
                               "pre_mm_projector_norm."))

    present = {k for k in weight_map if not ignored(k)}
    missing = expected - present
    extra = present - expected
    if missing or extra:
        raise ValueError(f"source mapping mismatch: missing={len(missing)} {sorted(missing)[:5]} "
                         f"extra={len(extra)} {sorted(extra)[:5]}")

    metadata = build_metadata(params, tekken, chat_template, name=args.name,
                              source_url=f"https://huggingface.co/{repo}/tree/{revision}")
    header = build_gguf_header(metadata, tensors)
    data_start = align_up(len(header), ALIGNMENT)
    total = data_start + (tensors[-1]["offset"] + tensors[-1]["nbytes"] if tensors else 0)
    total = align_up(total, ALIGNMENT)

    print(f"Plan: {len(tensors)} tensors, {len(tasks)} writes, "
          f"{total / 1024 ** 3:.2f} GiB -> {out_path}", flush=True)
    if args.plan:
        return


    tasks_by_shard: dict[str, list[dict]] = {}
    for task in tasks:
        shard = weight_map[task["src"]]
        tasks_by_shard.setdefault(shard, []).append(task)


    state = {"done_shards": [], "total": total}
    if progress_path.exists():
        state = json.loads(progress_path.read_text())
        if state.get("total") != total:
            raise ValueError(f"{progress_path}: output size changed; remove the partial file")
    if out_path.exists():
        if out_path.stat().st_size != total:
            raise ValueError(f"{out_path}: size {out_path.stat().st_size} != {total}")
    else:
        with open(out_path, "wb") as fp:
            fp.write(header)
            fp.truncate(total)
            fp.flush()
            os.fsync(fp.fileno())
    done = set(state.get("done_shards", []))


    shard_infos: dict[str, dict] = {}
    header_cache = workdir / "source-headers.json"
    cached = json.loads(header_cache.read_text()) if header_cache.exists() else {}
    for shard in sorted(tasks_by_shard):
        if shard in cached:
            shard_infos[shard] = cached[shard]
        else:
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{shard}"
            try:
                shard_infos[shard] = fetch_safetensors_header(url)
            except Exception as e:
                print(f"warning: could not range-read header of {shard}: {e}", flush=True)
                continue
            cached[shard] = shard_infos[shard]
            header_cache.write_text(json.dumps(cached))
    for shard, infos in shard_infos.items():
        verify_source_shapes(params, tensors, tasks_by_shard[shard], infos)

    t_start = time.time()
    for si, shard in enumerate(sorted(tasks_by_shard), 1):
        if shard in done:
            continue
        t0 = time.time()
        local_st = hf_fetch(repo, revision, shard, cache_dir / Path(shard).name)
        infos = load_safetensors_header(local_st)
        verify_source_shapes(params, tensors, tasks_by_shard[shard], infos)
        with open(out_path, "r+b") as fp:
            for task in tasks_by_shard[shard]:
                tensor = task["tensor"]
                fp.seek(data_start + tensor["offset"] + task["dst"])
                if task["kind"] == "mxfp4":
                    n = write_mxfp4(fp, local_st, infos, task)
                elif task["kind"] == "q8":
                    n = write_q8(fp, local_st, infos[task["src"]], task)
                else:
                    n = write_f32(fp, local_st, infos[task["src"]], task)
                want = task["nbytes"] if "nbytes" in task else tensor["nbytes"]
                if task["kind"] == "mxfp4":
                    per = tensor_nbytes(QTYPE_MXFP4, (tensor["shape"][0], tensor["shape"][1]))
                    if n != per:
                        raise ValueError(f"{tensor['name']}: wrote {n} != {per} for one expert")
                elif n != want:
                    raise ValueError(f"{tensor['name']}: wrote {n} != {want}")
            fp.flush()
            os.fsync(fp.fileno())
        if local_st.is_symlink():
            target = local_st.resolve()
            local_st.unlink()
            if target.exists():
                target.unlink()
        elif local_st.exists():
            local_st.unlink()
        done.add(shard)
        state = {"done_shards": sorted(done), "total": total}
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1) + "\n")
        os.replace(tmp, progress_path)
        print(f"[{si}/{len(tasks_by_shard)}] packed {shard} in {time.time() - t0:.1f}s "
              f"(elapsed {(time.time() - t_start) / 60:.1f}m)", flush=True)

    if len(done) != len(tasks_by_shard):
        raise RuntimeError("some shards were not packed")

    parsed = gguf_header.parse(str(out_path))
    if len(parsed["tensors"]) != len(tensors):
        raise ValueError("written GGUF tensor count mismatch")
    if out_path.stat().st_size != total:
        raise ValueError("written GGUF size mismatch")
    print(f"ALL DONE: {out_path} ({total / 1024 ** 3:.2f} GiB) in "
          f"{(time.time() - t_start) / 60:.1f} min", flush=True)


def run_selftest() -> None:
    rng = np.random.default_rng(42)
    codes = rng.integers(0, 256, size=(64, 128), dtype=np.uint8)
    scales = rng.integers(1, 250, size=(64, 8), dtype=np.uint8)
    packed = repack_mxfp4_matrix(codes, scales)
    ref = unpack_safetensors_mxfp4_ref(codes, scales)
    got = unpack_gguf_mxfp4_ref(packed)
    assert np.array_equal(ref, got), "MXFP4 repack is not lossless"
    scales0 = np.zeros((4, 8), dtype=np.uint8)
    packed0 = repack_mxfp4_matrix(codes[:4], scales0)
    assert np.array_equal(unpack_safetensors_mxfp4_ref(codes[:4], scales0),
                          unpack_gguf_mxfp4_ref(packed0))


    x = rng.standard_normal((7, 96)).astype(np.float32)
    q = quantize_q8_0_rows(x)
    blocks = q.reshape(7, 3, 34)
    d = blocks[:, :, :2].copy().view(np.float16).astype(np.float32).reshape(7, 3)
    qs = blocks[:, :, 2:].view(np.int8).astype(np.float32)
    deq = (qs * d[:, :, None]).reshape(7, 96)
    err = np.max(np.abs(deq - x))
    assert err < 0.06, err


    nano = Path(os.path.expanduser("~/jucee-work/sessions/mistral5-m1/data"))
    if (nano / "nano-params.json").exists():
        p = json.loads((nano / "nano-params.json").read_bytes())
        tk = json.loads((nano / "nano-tekken.json").read_bytes())
        tensors, tasks = build_layout(p)
        total = sum(align_up(t["nbytes"], ALIGNMENT) for t in tensors)
        assert len(tensors) > 0
        toks, types = build_tokenizer_tokens(tk, int(p["vocab_size"]))
        assert len(toks) == 262144 and types[0] == 3 and types[1000] == 1
        print(f"layout: {len(tensors)} tensors, {len(tasks)} writes, "
              f"{total / 1024 ** 3:.2f} GiB aligned")
        hdr = build_gguf_header(build_metadata(p, tk, "", name="selftest", source_url="x"), tensors)
        assert hdr[:4] == b"GGUF"
    print("SELFTEST PASS: bit-exact MXFP4 repack, Q8_0 quantizer, and Nano layout")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--workdir", default="./mistral5-mxfp4-build")
    ap.add_argument("--out", default=os.path.expanduser(
        "~/Models/custom-quants/Mistral-5-Nano-95B-MXFP4.gguf"))
    ap.add_argument("--source-repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--name", default=DEFAULT_NAME)
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        run_convert(args)


if __name__ == "__main__":
    main()
