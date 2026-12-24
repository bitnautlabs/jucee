#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
import gguf_header

ALIGNMENT = 16384
SOURCE_REPO = "intel-ai/Muse-Spark-Open-816B-A42B-MXFP4"
TOKENIZER_REPO = "jucee/Muse-Spark-Open-GGUF"
TOKENIZER_FILE = "UD-IQ2_XXS/Muse-Spark-Open-816B-A42B-UD-IQ2_XXS-00001-of-00006.gguf"
SHARD_PREFIX = "Muse-Spark-Open-816B-A42B-MXFP4"

QTYPE_F32 = 0
QTYPE_Q8_0 = 8
QTYPE_MXFP4 = 39

GGUF_UINT32 = 4
GGUF_INT32 = 5
GGUF_FLOAT32 = 6
GGUF_BOOL = 7
GGUF_STRING = 8
GGUF_ARRAY = 9

RESID_ALPHA_MIN_SQ = 1e-3

MXFP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def align_up(x: int, a: int = ALIGNMENT) -> int:
    return (x + a - 1) // a * a


def gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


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
    elif elem_type == GGUF_BOOL:
        out.append(bytes(1 if v else 0 for v in values))
    else:
        raise ValueError(f"unsupported array elem_type {elem_type}")
    return b"".join(out)


def tensor_nbytes(qtype: int, shape: tuple[int, ...]) -> int:
    elems = 1
    for d in shape:
        elems *= d
    if qtype == QTYPE_F32:
        return elems * 4
    if qtype == QTYPE_Q8_0:
        if elems % 32 != 0:
            raise ValueError(f"Q8_0 element count {elems} not divisible by 32")
        return (elems // 32) * 34
    if qtype == QTYPE_MXFP4:
        if elems % 32 != 0:
            raise ValueError(f"MXFP4 element count {elems} not divisible by 32")
        return (elems // 32) * 17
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


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def read_f32_array(st_path: Path, info: dict) -> np.ndarray:
    dtype = info["dtype"]
    shape = info["shape"]
    if dtype == "F32":
        mm = np.memmap(st_path, mode="r", offset=info["offset"], shape=shape, dtype="<f4")
        return np.array(mm, dtype=np.float32, copy=True)
    if dtype == "BF16":
        mm = np.memmap(st_path, mode="r", offset=info["offset"], shape=shape, dtype="<u2")
        return bf16_u16_to_f32(mm)
    if dtype == "F16":
        mm = np.memmap(st_path, mode="r", offset=info["offset"], shape=shape, dtype="<f2")
        return mm.astype(np.float32)
    raise ValueError(f"unsupported float dtype {dtype}")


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


def resolve_residual_gate(gate_f32: np.ndarray, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(gate_f32, dtype=np.float64) / float(temperature)
    beta = np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))
    alpha = np.sqrt(np.maximum(1.0 - beta * beta, RESID_ALPHA_MIN_SQ))
    return alpha.astype(np.float32), beta.astype(np.float32)


def extract_tokenizer_kv_records(gguf_path: Path, expected_vocab: int) -> list[bytes]:
    records: list[bytes] = []
    seen: dict[str, object] = {}
    with open(gguf_path, "rb") as f:
        r = gguf_header.Reader(f)
        if f.read(4) != b"GGUF":
            raise ValueError(f"{gguf_path}: not a GGUF file")
        r.u("I")
        r.u("Q")
        n_kv = r.u("Q")
        for _ in range(n_kv):
            pos0 = f.tell()
            key = r.string()
            vtype = r.u("I")
            if key.startswith("tokenizer."):
                if key in ("tokenizer.ggml.model", "tokenizer.ggml.pre"):
                    seen[key] = r.full_value(vtype)
                elif key == "tokenizer.ggml.tokens":
                    et = r.u("I")
                    n = r.u("Q")
                    seen[key] = n
                    for _ in range(n):
                        r.skip_value(et)
                else:
                    r.skip_value(vtype)
                pos1 = f.tell()
                f.seek(pos0)
                records.append(f.read(pos1 - pos0))
            else:
                r.skip_value(vtype)
    if seen.get("tokenizer.ggml.model") != "gpt2" or seen.get("tokenizer.ggml.pre") != "gpt-4o":
        raise ValueError(
            f"{gguf_path}: unexpected tokenizer {seen.get('tokenizer.ggml.model')}/{seen.get('tokenizer.ggml.pre')}"
        )
    if seen.get("tokenizer.ggml.tokens") != expected_vocab:
        raise ValueError(
            f"{gguf_path}: token count {seen.get('tokenizer.ggml.tokens')} != vocab_size {expected_vocab}"
        )
    return records


def detect_expert_layer_types(tc: dict, weight_map: dict[str, str]) -> dict[int, int]:
    n_layers = int(tc["num_hidden_layers"])
    n_exp = int(tc["num_local_experts"])
    out: dict[int, int] = {}
    for il in range(n_layers):
        k_packed = f"model.language_model.layers.{il}.mlp.experts.0.gate_proj.weight_packed"
        k_bf16 = f"model.language_model.layers.{il}.mlp.experts.0.gate_proj.weight"
        if k_packed in weight_map:
            for e in range(n_exp):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    kp = f"model.language_model.layers.{il}.mlp.experts.{e}.{proj}.weight_packed"
                    ks = f"model.language_model.layers.{il}.mlp.experts.{e}.{proj}.weight_scale"
                    if kp not in weight_map or ks not in weight_map:
                        raise ValueError(f"missing MXFP4 expert tensor {kp} or {ks}")
                    if weight_map[kp] != weight_map[ks]:
                        raise ValueError(f"cross-shard packed/scale pair: {kp} vs {ks}")
            out[il] = QTYPE_MXFP4
        elif k_bf16 in weight_map:
            for e in range(n_exp):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    kw = f"model.language_model.layers.{il}.mlp.experts.{e}.{proj}.weight"
                    if kw not in weight_map:
                        raise ValueError(f"missing BF16 expert tensor {kw}")
            out[il] = QTYPE_Q8_0
        else:
            raise ValueError(f"layer {il}: neither MXFP4 nor BF16 expert weights found in index")
    return out


def build_layout(tc: dict, layer_expert_qtype: dict[int, int], single_file: bool = False) -> list[list[dict]]:
    L = int(tc["num_hidden_layers"])
    E = int(tc["hidden_size"])
    H = int(tc["num_attention_heads"])
    HK = int(tc["num_key_value_heads"])
    D = int(tc["head_dim"])
    QD = H * D
    KD = HK * D
    N = int(tc["num_local_experts"])
    LAT = int(tc["moe_hidden_size"])
    FF = int(tc["moe_intermediate_size"])
    V = int(tc["vocab_size"])

    dense_tensors: list[dict] = []

    def add_tensor(
        target: list[dict],
        name: str,
        gguf_shape: tuple[int, ...],
        qtype: int,
        kind: str,
        source: str | None = None,
        layer: int | None = None,
    ):
        target.append({
            "name": name,
            "shape": gguf_shape,
            "qtype": qtype,
            "nbytes": tensor_nbytes(qtype, gguf_shape),
            "kind": kind,
            "source": source,
            "layer": layer,
        })

    add_tensor(dense_tensors, "token_embd.weight", (E, V), QTYPE_Q8_0, "q8_2d", "model.language_model.embed_tokens.weight")
    add_tensor(dense_tensors, "output_norm.weight", (E,), QTYPE_F32, "f32_copy", "model.language_model.norm.weight")
    add_tensor(dense_tensors, "output.weight", (E, V), QTYPE_Q8_0, "q8_2d", "lm_head.weight")

    expert_by_layer: dict[int, list[dict]] = {}
    for il in range(L):
        sp = f"model.language_model.layers.{il}."
        dp = f"blk.{il}."
        add_tensor(dense_tensors, dp + "attn_norm.weight", (E,), QTYPE_F32, "norm_plus1", sp + "input_layernorm.weight", il)
        add_tensor(dense_tensors, dp + "attn_q.weight", (E, QD), QTYPE_Q8_0, "q8_2d_rope", sp + "self_attn.q_proj.weight", il)
        add_tensor(dense_tensors, dp + "attn_k.weight", (E, KD), QTYPE_Q8_0, "q8_2d_rope", sp + "self_attn.k_proj.weight", il)
        add_tensor(dense_tensors, dp + "attn_v.weight", (E, KD), QTYPE_Q8_0, "q8_2d", sp + "self_attn.v_proj.weight", il)
        add_tensor(dense_tensors, dp + "attn_gate.weight", (E, QD), QTYPE_Q8_0, "q8_2d", sp + "self_attn.gate_proj.weight", il)
        add_tensor(dense_tensors, dp + "attn_output.weight", (QD, E), QTYPE_Q8_0, "q8_2d", sp + "self_attn.o_proj.weight", il)
        add_tensor(dense_tensors, dp + "attn_q_norm.weight", (D,), QTYPE_F32, "synth_q_norm", None, il)
        add_tensor(dense_tensors, dp + "attn_k_norm.weight", (D,), QTYPE_F32, "synth_k_norm", None, il)
        add_tensor(dense_tensors, dp + "attn_resid_alpha.weight", (E,), QTYPE_F32, "resid_alpha", sp + "post_attention_residual_gate.gate", il)
        add_tensor(dense_tensors, dp + "attn_resid_beta.weight", (E,), QTYPE_F32, "resid_beta", sp + "post_attention_residual_gate.gate", il)
        add_tensor(dense_tensors, dp + "ffn_norm.weight", (E,), QTYPE_F32, "norm_plus1", sp + "pre_feedforward_layernorm.weight", il)
        add_tensor(dense_tensors, dp + "ffn_gate_inp.weight", (E, N), QTYPE_F32, "router_scaled", sp + "mlp.gate.weight", il)
        add_tensor(dense_tensors, dp + "exp_probs_b.bias", (N,), QTYPE_F32, "f32_copy", sp + "mlp.gate.e_score_correction_bias", il)
        add_tensor(dense_tensors, dp + "ffn_latent_down.weight", (E, LAT), QTYPE_Q8_0, "q8_2d", sp + "mlp.pre_expert_proj.weight", il)
        add_tensor(dense_tensors, dp + "ffn_pre_exp_norm.weight", (LAT,), QTYPE_F32, "norm_plus1", sp + "mlp.pre_expert_norm.weight", il)
        add_tensor(dense_tensors, dp + "ffn_post_exp_norm.weight", (LAT,), QTYPE_F32, "norm_plus1", sp + "mlp.experts.post_expert_norm.weight", il)
        add_tensor(dense_tensors, dp + "ffn_latent_up.weight", (LAT, E), QTYPE_Q8_0, "q8_2d", sp + "mlp.post_expert_proj.weight", il)
        add_tensor(dense_tensors, dp + "post_ffw_norm.weight", (E,), QTYPE_F32, "norm_plus1", sp + "post_feedforward_layernorm.weight", il)
        add_tensor(dense_tensors, dp + "ffn_resid_alpha.weight", (E,), QTYPE_F32, "resid_alpha", sp + "post_feedforward_residual_gate.gate", il)
        add_tensor(dense_tensors, dp + "ffn_resid_beta.weight", (E,), QTYPE_F32, "resid_beta", sp + "post_feedforward_residual_gate.gate", il)

        eqt = layer_expert_qtype[il]
        ekind = "expert_mxfp4" if eqt == QTYPE_MXFP4 else "expert_q8"
        layer_exps: list[dict] = []
        for dst_part, src_part, shape in (
            ("gate", "gate_proj", (LAT, FF, N)),
            ("up", "up_proj", (LAT, FF, N)),
            ("down", "down_proj", (FF, LAT, N)),
        ):
            add_tensor(
                layer_exps,
                f"{dp}ffn_{dst_part}_exps.weight",
                shape,
                eqt,
                ekind,
                f"{sp}mlp.experts.{{e}}.{src_part}",
                il,
            )
        expert_by_layer[il] = layer_exps

    if single_file:
        all_tensors = list(dense_tensors)
        for il in range(L):
            all_tensors.extend(expert_by_layer[il])
        shards = [all_tensors]
    else:
        shards = [list(dense_tensors) + list(expert_by_layer[0])]
        cur: list[dict] = []
        cur_bytes = 0
        shard_limit = 46 * (1024 ** 3)
        for il in range(1, L):
            layer_list = expert_by_layer[il]
            layer_bytes = sum(t["nbytes"] for t in layer_list)
            if cur and cur_bytes + layer_bytes > shard_limit:
                shards.append(cur)
                cur = []
                cur_bytes = 0
            cur.extend(layer_list)
            cur_bytes += layer_bytes
        if cur:
            shards.append(cur)

    for shard_tensors in shards:
        off = 0
        for t in shard_tensors:
            t["offset"] = off
            off += align_up(t["nbytes"], ALIGNMENT)
    return shards


def build_base_metadata(tc: dict, tokenizer_records: list[bytes], source_url: str) -> list[bytes]:
    layer_types = tc["layer_types"]
    swa_pattern = [lt == "sliding_attention" for lt in layer_types]
    rope_theta = float(tc["rope_parameters"]["rope_theta"])
    records = [
        kv_string("general.architecture", "muse-spark"),
        kv_string("general.type", "model"),
        kv_string("general.name", "Muse-Spark-Open-816B-A42B-MXFP4"),
        kv_string("general.size_label", "256x24B"),
        kv_u32("general.alignment", ALIGNMENT),
        kv_u32("general.quantization_version", 2),
        kv_string("general.source.url", source_url),
        kv_u32("general.sampling.top_k", 64),
        kv_f32("general.sampling.top_p", 1.0),
        kv_f32("general.sampling.temp", 1.0),
        kv_u32("muse-spark.block_count", tc["num_hidden_layers"]),
        kv_u32("muse-spark.context_length", tc["max_position_embeddings"]),
        kv_u32("muse-spark.embedding_length", tc["hidden_size"]),
        kv_u32("muse-spark.feed_forward_length", tc["intermediate_size"]),
        kv_u32("muse-spark.attention.head_count", tc["num_attention_heads"]),
        kv_u32("muse-spark.attention.head_count_kv", tc["num_key_value_heads"]),
        kv_u32("muse-spark.attention.key_length", tc["head_dim"]),
        kv_u32("muse-spark.attention.value_length", tc["head_dim"]),
        kv_f32("muse-spark.rope.freq_base", rope_theta),
        kv_f32("muse-spark.rope.freq_base_swa", rope_theta),
        kv_f32("muse-spark.attention.layer_norm_rms_epsilon", tc["rms_norm_eps"]),
        kv_f32("muse-spark.post_norm_epsilon", tc["post_norm_eps"]),
        kv_u32("muse-spark.attention.sliding_window", tc["sliding_window"]),
        kv_array("muse-spark.attention.sliding_window_pattern", GGUF_BOOL, swa_pattern),
        kv_u32("muse-spark.expert_count", tc["num_local_experts"]),
        kv_u32("muse-spark.expert_used_count", tc["num_experts_per_tok"]),
        kv_u32("muse-spark.moe_latent_size", tc["moe_hidden_size"]),
        kv_u32("muse-spark.expert_feed_forward_length", tc["moe_intermediate_size"]),
        kv_u32("muse-spark.expert_gating_func", 2),
        kv_bool("muse-spark.expert_weights_norm", True),
        kv_f32("muse-spark.expert_weights_scale", tc["routed_scaling_factor"]),
        kv_f32("muse-spark.logit_scale", tc["output_multiplier"]),
        kv_f32("muse-spark.final_logit_softcapping", tc["final_logit_softcapping"]),
    ]
    records.extend(tokenizer_records)
    return records


def shard_records(base_records: list[bytes], split_no: int, split_count: int, total_tensors: int) -> list[bytes]:
    if split_count == 1:
        return list(base_records)
    if split_no == 0:
        return [
            *base_records,
            kv_u32("split.no", 0),
            kv_u32("split.count", split_count),
            kv_u32("split.tensors.count", total_tensors),
        ]
    return [
        kv_u32("general.alignment", ALIGNMENT),
        kv_u32("split.no", split_no),
        kv_u32("split.count", split_count),
    ]


def shard_filename(prefix: str, split_no: int, split_count: int) -> str:
    if split_count == 1:
        return f"{prefix}.gguf"
    return f"{prefix}-{split_no + 1:05d}-of-{split_count:05d}.gguf"


def open_or_init_shard(path: Path, header: bytes, data_bytes: int) -> int:
    data_start = align_up(len(header), ALIGNMENT)
    total = data_start + data_bytes
    if not path.exists():
        with open(path, "wb") as fp:
            fp.write(header)
            fp.truncate(total)
            fp.flush()
            os.fsync(fp.fileno())
    else:
        if path.stat().st_size != total:
            raise ValueError(f"{path}: size {path.stat().st_size} != expected {total}")
    return data_start


def write_q8_2d_streaming(fp, st_path: Path, info: dict, expected_rows: int, expected_cols: int, chunk_rows: int = 256) -> int:
    if info["shape"] != (expected_rows, expected_cols):
        raise ValueError(f"shape mismatch: expected {(expected_rows, expected_cols)}, got {info['shape']}")
    dtype = info["dtype"]
    if dtype == "BF16":
        mm = np.memmap(st_path, mode="r", offset=info["offset"], shape=(expected_rows, expected_cols), dtype="<u2")
    elif dtype == "F32":
        mm = np.memmap(st_path, mode="r", offset=info["offset"], shape=(expected_rows, expected_cols), dtype="<f4")
    elif dtype == "F16":
        mm = np.memmap(st_path, mode="r", offset=info["offset"], shape=(expected_rows, expected_cols), dtype="<f2")
    else:
        raise ValueError(f"unsupported dtype {dtype} for Q8_0 quantization")
    written = 0
    for start in range(0, expected_rows, chunk_rows):
        sl = mm[start : start + chunk_rows]
        if dtype == "BF16":
            f32 = bf16_u16_to_f32(sl)
        elif dtype == "F16":
            f32 = sl.astype(np.float32)
        else:
            f32 = np.asarray(sl, dtype=np.float32)
        q = quantize_q8_0_rows(f32)
        fp.write(q.data)
        written += q.nbytes
    return written


def write_synth_tensors(shard_meta: list[dict], output_dir: Path, tc: dict):
    qk_scale = float(tc["qk_scale_factor"])
    for sm in shard_meta:
        synths = [t for t in sm["tensors"] if t["kind"] in ("synth_q_norm", "synth_k_norm")]
        if not synths:
            continue
        out_p = output_dir / sm["name"]
        ds = open_or_init_shard(out_p, sm["header"], sm["data_bytes"])
        with open(out_p, "r+b") as fp:
            for t in synths:
                n = t["shape"][0]
                val = qk_scale if t["kind"] == "synth_q_norm" else 1.0
                arr = np.full(n, val, dtype=np.float32)
                fp.seek(ds + t["offset"])
                fp.write(arr.tobytes())
            fp.flush()
            os.fsync(fp.fileno())


def build_st_task_map(shard_meta: list[dict], weight_map: dict[str, str], n_experts: int) -> dict[str, list[dict]]:
    st_tasks: dict[str, list[dict]] = {}
    for sm in shard_meta:
        sidx = sm["index"]
        for t in sm["tensors"]:
            kind = t["kind"]
            if kind in ("synth_q_norm", "synth_k_norm"):
                continue
            if kind in ("expert_mxfp4", "expert_q8"):
                width, rows, n = t["shape"]
                assert n == n_experts
                expert_bytes = t["nbytes"] // n
                tpl = t["source"]
                for e in range(n):
                    base = tpl.format(e=e)
                    if kind == "expert_mxfp4":
                        kp = base + ".weight_packed"
                        ks = base + ".weight_scale"
                        st_name = weight_map[kp]
                        if weight_map[ks] != st_name:
                            raise ValueError(f"cross-shard pair {kp} / {ks}")
                        st_tasks.setdefault(st_name, []).append({
                            "shard_idx": sidx,
                            "offset": t["offset"] + e * expert_bytes,
                            "nbytes": expert_bytes,
                            "kind": kind,
                            "packed_key": kp,
                            "scale_key": ks,
                            "rows": rows,
                            "cols": width,
                            "name": f"{t['name']}[{e}]",
                        })
                    else:
                        kw = base + ".weight"
                        st_name = weight_map[kw]
                        st_tasks.setdefault(st_name, []).append({
                            "shard_idx": sidx,
                            "offset": t["offset"] + e * expert_bytes,
                            "nbytes": expert_bytes,
                            "kind": kind,
                            "key": kw,
                            "rows": rows,
                            "cols": width,
                            "name": f"{t['name']}[{e}]",
                        })
            else:
                key = t["source"]
                st_name = weight_map[key]
                st_tasks.setdefault(st_name, []).append({
                    "shard_idx": sidx,
                    "offset": t["offset"],
                    "nbytes": t["nbytes"],
                    "kind": kind,
                    "key": key,
                    "shape": t["shape"],
                    "name": t["name"],
                })
    return st_tasks


def execute_st_shard(
    st_path: Path,
    tasks: list[dict],
    shard_meta: list[dict],
    output_dir: Path,
    tc: dict,
):
    infos = load_safetensors_header(st_path)
    resid_temp = float(tc["residual_gate_temperature"])
    router_scale = float(tc["output_multiplier"])

    by_shard: dict[int, list[dict]] = {}
    for task in tasks:
        by_shard.setdefault(task["shard_idx"], []).append(task)

    for sidx, shard_tasks in sorted(by_shard.items()):
        sm = shard_meta[sidx]
        out_p = output_dir / sm["name"]
        ds = open_or_init_shard(out_p, sm["header"], sm["data_bytes"])
        shard_tasks.sort(key=lambda x: x["offset"])
        with open(out_p, "r+b") as fp:
            for task in shard_tasks:
                fp.seek(ds + task["offset"])
                kind = task["kind"]
                if kind == "expert_mxfp4":
                    ci = infos[task["packed_key"]]
                    si = infos[task["scale_key"]]
                    rows, cols = task["rows"], task["cols"]
                    if ci["shape"] != (rows, cols // 2) or ci["dtype"] != "U8":
                        raise ValueError(f"{task['packed_key']}: unexpected {ci}")
                    if si["shape"] != (rows, cols // 32) or si["dtype"] != "U8":
                        raise ValueError(f"{task['scale_key']}: unexpected {si}")
                    c_mm = np.memmap(st_path, mode="r", offset=ci["offset"], shape=ci["shape"], dtype=np.uint8)
                    s_mm = np.memmap(st_path, mode="r", offset=si["offset"], shape=si["shape"], dtype=np.uint8)
                    packed = repack_mxfp4_matrix(c_mm, s_mm)
                    if packed.nbytes != task["nbytes"]:
                        raise ValueError(f"{task['name']}: wrote {packed.nbytes} != {task['nbytes']}")
                    fp.write(packed.data)
                elif kind == "expert_q8":
                    info = infos[task["key"]]
                    written = write_q8_2d_streaming(fp, st_path, info, task["rows"], task["cols"])
                    if written != task["nbytes"]:
                        raise ValueError(f"{task['name']}: wrote {written} != {task['nbytes']}")
                elif kind == "q8_2d":
                    cols, rows = task["shape"]
                    info = infos[task["key"]]
                    written = write_q8_2d_streaming(fp, st_path, info, rows, cols)
                    if written != task["nbytes"]:
                        raise ValueError(f"{task['name']}: wrote {written} != {task['nbytes']}")
                elif kind == "q8_2d_rope":
                    cols, rows = task["shape"]
                    head_dim = int(tc["head_dim"])
                    if head_dim <= 0 or (head_dim % 2) != 0 or (rows % head_dim) != 0:
                        raise ValueError(f"{task['name']}: rows={rows} not divisible by even head_dim={head_dim}")
                    arr = read_f32_array(st_path, infos[task["key"]])
                    if arr.shape != (rows, cols):
                        raise ValueError(f"{task['key']}: expected {(rows, cols)}, got {arr.shape}")
                    n_heads = rows // head_dim
                    arr = np.ascontiguousarray(
                        arr.reshape(n_heads, 2, head_dim // 2, cols).transpose(0, 2, 1, 3).reshape(rows, cols)
                    )
                    q = quantize_q8_0_rows(arr)
                    if q.nbytes != task["nbytes"]:
                        raise ValueError(f"{task['name']}: wrote {q.nbytes} != {task['nbytes']}")
                    fp.write(q.data)
                elif kind == "f32_copy":
                    arr = read_f32_array(st_path, infos[task["key"]])
                    if arr.nbytes != task["nbytes"]:
                        raise ValueError(f"{task['name']}: nbytes {arr.nbytes} != {task['nbytes']}")
                    fp.write(arr.tobytes())
                elif kind == "norm_plus1":
                    arr = read_f32_array(st_path, infos[task["key"]]) + np.float32(1.0)
                    if arr.nbytes != task["nbytes"]:
                        raise ValueError(f"{task['name']}: nbytes {arr.nbytes} != {task['nbytes']}")
                    fp.write(arr.tobytes())
                elif kind in ("resid_alpha", "resid_beta"):
                    gate = read_f32_array(st_path, infos[task["key"]])
                    alpha, beta = resolve_residual_gate(gate, resid_temp)
                    arr = alpha if kind == "resid_alpha" else beta
                    if arr.nbytes != task["nbytes"]:
                        raise ValueError(f"{task['name']}: nbytes {arr.nbytes} != {task['nbytes']}")
                    fp.write(arr.tobytes())
                elif kind == "router_scaled":
                    arr = read_f32_array(st_path, infos[task["key"]])
                    cols, rows = task["shape"]
                    if arr.shape != (rows, cols):
                        raise ValueError(f"{task['key']}: expected {(rows, cols)}, got {arr.shape}")
                    arr = (arr * np.float32(router_scale)).astype(np.float32)
                    if arr.nbytes != task["nbytes"]:
                        raise ValueError(f"{task['name']}: nbytes {arr.nbytes} != {task['nbytes']}")
                    fp.write(arr.tobytes())
                else:
                    raise ValueError(f"unknown task kind {kind}")
            fp.flush()
            os.fsync(fp.fileno())


def resolve_tokenizer_gguf(path_arg: str | None, workdir: Path) -> Path:
    if path_arg:
        p = Path(path_arg).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"tokenizer GGUF not found: {p}")
        return p
    from huggingface_hub import hf_hub_download

    cache_dir = workdir / ".tok-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(TOKENIZER_REPO, TOKENIZER_FILE, local_dir=str(cache_dir)))


def run_convert(args):
    source_dir = Path(args.source_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.json"

    cfg = json.loads((source_dir / "config.json").read_bytes())
    tc = cfg["text_config"]
    idx_path = Path(args.index_json).expanduser() if getattr(args, "index_json", None) else (source_dir / "model.safetensors.index.json")
    weight_map = json.loads(idx_path.read_bytes())["weight_map"]

    layer_expert_qtype = detect_expert_layer_types(tc, weight_map)
    shard_plans = build_layout(tc, layer_expert_qtype, single_file=args.single_file)
    split_count = len(shard_plans)
    total_tensors = sum(len(s) for s in shard_plans)

    tok_path = resolve_tokenizer_gguf(args.tokenizer_gguf, output_dir)
    tok_records = extract_tokenizer_kv_records(tok_path, int(tc["vocab_size"]))
    base_records = build_base_metadata(tc, tok_records, f"https://huggingface.co/{SOURCE_REPO}")

    shard_meta = []
    total_data = 0
    for i, ts in enumerate(shard_plans):
        recs = shard_records(base_records, i, split_count, total_tensors)
        hdr = build_gguf_header(recs, ts)
        ds = align_up(len(hdr), ALIGNMENT)
        data_bytes = align_up(ts[-1]["offset"] + ts[-1]["nbytes"], ALIGNMENT)
        total_data += data_bytes
        shard_meta.append({
            "index": i,
            "name": shard_filename(args.prefix, i, split_count),
            "header": hdr,
            "data_start": ds,
            "data_bytes": data_bytes,
            "size": ds + data_bytes,
            "tensors": ts,
        })

    st_tasks = build_st_task_map(shard_meta, weight_map, int(tc["num_local_experts"]))
    st_files = sorted(st_tasks)

    q8_layers = sorted(il for il, qt in layer_expert_qtype.items() if qt == QTYPE_Q8_0)
    mx_layers = sorted(il for il, qt in layer_expert_qtype.items() if qt == QTYPE_MXFP4)
    print(
        f"Plan: {split_count} GGUF shard(s), {total_tensors} tensors, "
        f"{len(mx_layers)} MXFP4 expert layers, {len(q8_layers)} Q8_0 expert layers {q8_layers}, "
        f"total data {total_data / 1024**3:.2f} GiB across {len(st_files)} LM safetensors files",
        flush=True,
    )
    for sm in shard_meta:
        print(f"  {sm['name']:46s} {sm['size'] / 1024**3:6.2f} GiB  ({len(sm['tensors']):4d} tensors)", flush=True)
    if args.plan:
        return

    state = json.loads(progress_path.read_text()) if progress_path.exists() else {"done_st": [], "synth_done": False}
    done_st = set(state["done_st"])

    def save_state():
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"done_st": sorted(done_st), "synth_done": bool(state["synth_done"])}, indent=2) + "\n")
        os.replace(tmp, progress_path)

    if not state.get("synth_done"):
        write_synth_tensors(shard_meta, output_dir, tc)
        state["synth_done"] = True
        save_state()

    t_start = time.time()
    wait_mode = getattr(args, "wait", False)
    pending = [s for s in st_files if s not in done_st]
    while pending:
        progressed = False
        for st_name in list(pending):
            st_path = source_dir / st_name
            if not st_path.exists():
                if wait_mode:
                    continue
                raise FileNotFoundError(f"missing source shard {st_path} (wait for download to complete)")
            t0 = time.time()
            execute_st_shard(st_path, st_tasks[st_name], shard_meta, output_dir, tc)
            done_st.add(st_name)
            pending.remove(st_name)
            save_state()
            progressed = True
            print(
                f"[{len(done_st):2d}/{len(st_files)}] converted {st_name} "
                f"({len(st_tasks[st_name])} items, {time.time() - t0:.1f}s, elapsed {(time.time() - t_start)/60:.1f}m)",
                flush=True,
            )
        if pending and not progressed:
            print(f"waiting for {len(pending)} remaining safetensors shard(s)...", flush=True)
            time.sleep(30)

    for sm in shard_meta:
        out_p = output_dir / sm["name"]
        parsed = gguf_header.parse(str(out_p))
        assert out_p.stat().st_size == sm["size"], f"{out_p}: size mismatch"
        assert len(parsed["tensors"]) == len(sm["tensors"]), f"{out_p}: tensor count mismatch"

    print(f"ALL DONE: {split_count} shard(s) verified in {(time.time() - t_start)/60:.1f} min", flush=True)


def run_selftest():
    rng = np.random.default_rng(7)
    codes = rng.integers(0, 256, size=(64, 128), dtype=np.uint8)
    scales = rng.integers(1, 250, size=(64, 8), dtype=np.uint8)
    packed = repack_mxfp4_matrix(codes, scales)
    ref = unpack_safetensors_mxfp4_ref(codes, scales)
    got = unpack_gguf_mxfp4_ref(packed)
    assert np.array_equal(ref, got), f"MXFP4 mismatch: max diff {np.max(np.abs(ref - got))}"
    scales0 = np.zeros((4, 8), dtype=np.uint8)
    assert np.array_equal(
        unpack_safetensors_mxfp4_ref(codes[:4], scales0),
        unpack_gguf_mxfp4_ref(repack_mxfp4_matrix(codes[:4], scales0)),
    )

    x = rng.normal(0.0, 0.25, size=(16, 256)).astype(np.float32)
    q8 = quantize_q8_0_rows(x)
    assert q8.shape == (16, 8, 34)
    d = q8[:, :, :2].copy().view(np.float16).astype(np.float32)
    qs = q8[:, :, 2:].view(np.int8).astype(np.float32)
    deq = (d * qs).reshape(16, 256)
    max_err = float(np.max(np.abs(deq - x)))
    assert max_err < 0.01, f"Q8_0 error too large: {max_err}"

    g = np.array([-0.917969, 2.296875, 0.296875, -0.847656], dtype=np.float32)
    a, b = resolve_residual_gate(g, 0.3)
    assert np.allclose(a, [0.998996, 0.031623, 0.684508, 0.998433], atol=1e-5)
    assert np.allclose(b, [0.044792, 0.999527, 0.729006, 0.055961], atol=1e-5)
    print("SELFTEST PASS: MXFP4 repack, Q8_0 quant, and residual gate resolution verified", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Convert Intel MXFP4 Muse Spark safetensors to sharded Jucee GGUFs")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--source-dir", default=".")
    ap.add_argument("--index-json", default=None)
    ap.add_argument("--output-dir", default="./muse-spark-mxfp4-build")
    ap.add_argument("--tokenizer-gguf", default=None)
    ap.add_argument("--prefix", default=SHARD_PREFIX)
    ap.add_argument("--single-file", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
        return
    run_convert(args)


if __name__ == "__main__":
    main()
