#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
import gguf_header
import gguf_join_split

ALIGNMENT = 16384
REVISION = "5700ec7df58ec686f71aff5705e640c03aa530f9"
SOURCE_REPO = "Amazon-FMR/Ergo"
DEST_REPO = "jucee/Amazon-Ergo-GGUF"
SHARD_PREFIX = "Ergo-MXFP4"

QTYPE_F32 = 0
QTYPE_BF16 = 30
QTYPE_MXFP4 = 39

GGUF_UINT32 = 4
GGUF_INT32 = 5
GGUF_FLOAT32 = 6
GGUF_BOOL = 7
GGUF_STRING = 8
GGUF_ARRAY = 9

DENSE_SPLIT_LAYER = 20
EXPERTS_PER_SHARD = 5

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
    else:
        raise ValueError(f"unsupported array elem_type {elem_type}")
    return b"".join(out)


def tensor_nbytes(qtype: int, shape: tuple[int, ...]) -> int:
    elems = 1
    for d in shape:
        elems *= d
    if qtype == QTYPE_F32:
        return elems * 4
    if qtype == QTYPE_BF16:
        return elems * 2
    if qtype == QTYPE_MXFP4:
        assert elems % 32 == 0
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


def repack_mxfp4_expert(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    if np.any(scales == 255):
        raise ValueError("nonfinite E8M0 scale (255)")
    rows, half_w = codes.shape
    nb = scales.shape[1]
    if half_w != nb * 16:
        raise ValueError(f"shape mismatch: codes={codes.shape}, scales={scales.shape}")
    c = codes.reshape(rows, nb, 16)
    u = np.empty((rows, nb, 32), dtype=np.uint8)
    u[:, :, 0::2] = c & 0x0F
    u[:, :, 1::2] = c >> 4
    out = np.empty((rows, nb, 17), dtype=np.uint8)
    out[:, :, 0] = scales
    out[:, :, 1:] = u[:, :, :16] | (u[:, :, 16:] << 4)
    return out


def unpack_ergo_safetensors_ref(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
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


def build_layout(c: dict) -> list[list[dict]]:
    if (
        c["model_type"] != "ergo"
        or c["quantization_config"]["quant_method"] != "mxfp4"
        or c["moe_latent_size"]
        or not c["moe_expert_output_rms_norm"]
        or c["moe_routing_method"] != "sigmoid_topk"
        or c["global_attention_scale"] is not None
    ):
        raise ValueError("unsupported Ergo architecture or expert format")

    dim, head, vocab = c["hidden_size"], c["head_dim"], c["vocab_size"]
    nq, nkv = c["num_attention_heads"], c["num_key_value_heads"]
    dense, shared = c["first_dense_intermediate_size"], c["shared_intermediate_size"]
    exp, mid = c["num_experts"], c["moe_intermediate_size"]
    n_layers = c["num_hidden_layers"]
    n_dense = c["num_dense_blocks"]

    dense_s0: list[dict] = []
    dense_s1: list[dict] = []

    def add_dense(target: list[dict], src: str, dst: str, shape: tuple[int, ...], qtype: int, transpose: bool = False):
        gguf_shape = tuple(reversed(shape))
        target.append({
            "name": dst,
            "shape": gguf_shape,
            "qtype": qtype,
            "nbytes": tensor_nbytes(qtype, gguf_shape),
            "source": src,
            "transpose": transpose,
            "is_expert": False,
        })

    add_dense(dense_s0, "tok_embeddings.weight", "token_embd.weight", (vocab, dim), QTYPE_F32)
    add_dense(dense_s0, "norm.weight", "output_norm.weight", (dim,), QTYPE_F32)
    add_dense(dense_s0, "output.weight", "output.weight", (vocab, dim), QTYPE_BF16)

    expert_by_layer: dict[int, list[dict]] = {}
    for i in range(n_layers):
        bucket = dense_s0 if i <= DENSE_SPLIT_LAYER else dense_s1

        def layer(src: str, dst: str, shape: tuple[int, ...], qtype: int, transpose: bool = False):
            add_dense(bucket, f"layers.{i}.{src}", f"blk.{i}.{dst}.weight", shape, qtype, transpose)

        for src, dst in (
            ("attention_norm.weight", "attn_norm"),
            ("post_attention_norm.weight", "post_attn_norm"),
            ("post_attention_residual.scale", "attn_residual"),
            ("ffn_norm.weight", "ffn_norm"),
            ("post_ffn_norm.weight", "post_ffn_norm"),
            ("post_ffn_residual.scale", "ffn_residual"),
        ):
            layer(src, dst, (dim,), QTYPE_F32)
        layer("attention.wqkv.weight", "attn_qkv", ((nq + 2 * nkv) * head, dim), QTYPE_BF16)
        layer("attention.wo.weight", "attn_output", (dim, nq * head), QTYPE_BF16)
        for part in ("q", "k"):
            layer(f"attention.{part}_norm.weight", f"attn_{part}_norm", (head,), QTYPE_F32)
        if i < n_dense:
            layer("feed_forward.up.weight", "ffn_up", (dense, dim), QTYPE_BF16)
            layer("feed_forward.down.weight", "ffn_down", (dim, dense), QTYPE_BF16)
            continue
        layer("feed_forward.gate_kernel", "ffn_gate_inp", (exp, dim), QTYPE_BF16, True)
        layer("feed_forward.router_bias", "exp_probs_b", (exp,), QTYPE_F32)
        layer("feed_forward.expert_output_norm.scale", "ffn_exp_norm", (exp, dim), QTYPE_F32)
        layer("feed_forward.shared_expert_output_norm.scale", "ffn_shexp_norm", (dim,), QTYPE_F32)
        layer_exps = []
        for part, gguf_shape, common in (
            ("up", (dim, mid, exp), (shared, dim)),
            ("down", (mid, dim, exp), (dim, shared)),
        ):
            layer(f"feed_forward.shared_{part}_proj", f"ffn_{part}_shexp", common, QTYPE_BF16, True)
            layer_exps.append({
                "name": f"blk.{i}.ffn_{part}_exps.weight",
                "shape": gguf_shape,
                "qtype": QTYPE_MXFP4,
                "nbytes": tensor_nbytes(QTYPE_MXFP4, gguf_shape),
                "source": f"layers.{i}.feed_forward.{part}_proj",
                "transpose": False,
                "is_expert": True,
                "layer": i,
            })
        expert_by_layer[i] = layer_exps

    shards: list[list[dict]] = [dense_s0, dense_s1]
    moe_layers = sorted(expert_by_layer)
    for start in range(0, len(moe_layers), EXPERTS_PER_SHARD):
        group: list[dict] = []
        for il in moe_layers[start : start + EXPERTS_PER_SHARD]:
            group.extend(expert_by_layer[il])
        shards.append(group)

    for shard_tensors in shards:
        off = 0
        for t in shard_tensors:
            t["offset"] = off
            off += align_up(t["nbytes"], ALIGNMENT)
    return shards


def build_base_metadata(c: dict, tokenizer_json: dict, chat_template: str) -> list[bytes]:
    vocab = tokenizer_json["model"]["vocab"]
    tokens = sorted(vocab, key=vocab.get)
    if len(tokens) != c["vocab_size"] or any(vocab[s] != i for i, s in enumerate(tokens)):
        raise ValueError("token IDs must cover the entire vocabulary")
    merges = [" ".join(pair) for pair in tokenizer_json["model"]["merges"]]
    records = [
        kv_string("general.architecture", "ergo"),
        kv_string("general.name", "Amazon Ergo"),
        kv_u32("general.alignment", ALIGNMENT),
        kv_u32("general.quantization_version", 2),
        kv_string("general.source.url", f"https://huggingface.co/{SOURCE_REPO}/tree/{REVISION}"),
    ]
    for key, src in (
        ("block_count", "num_hidden_layers"),
        ("context_length", "max_position_embeddings"),
        ("embedding_length", "hidden_size"),
        ("feed_forward_length", "first_dense_intermediate_size"),
        ("leading_dense_block_count", "num_dense_blocks"),
        ("expert_count", "num_experts"),
        ("expert_used_count", "num_experts_per_tok"),
        ("expert_feed_forward_length", "moe_intermediate_size"),
        ("expert_shared_feed_forward_length", "shared_intermediate_size"),
        ("attention.head_count", "num_attention_heads"),
        ("attention.head_count_kv", "num_key_value_heads"),
        ("attention.key_length", "head_dim"),
        ("attention.sliding_window", "local_attention_window"),
        ("attention.global_period", "global_attention_every_n_layers"),
    ):
        records.append(kv_u32("ergo." + key, c[src]))
    records += [
        kv_f32("ergo.rope.freq_base", c["rope_theta"]),
        kv_f32("ergo.attention.layer_norm_rms_epsilon", c["rms_norm_eps"]),
        kv_f32("ergo.expert_weights_scale", c["moe_routed_scaling_factor"]),
        kv_string("tokenizer.ggml.model", "bpe"),
        kv_string("tokenizer.ggml.pre", "ergo"),
        kv_array("tokenizer.ggml.tokens", GGUF_STRING, tokens),
        kv_array("tokenizer.ggml.merges", GGUF_STRING, merges),
        kv_u32("tokenizer.ggml.bos_token_id", vocab["<bos>"]),
        kv_u32("tokenizer.ggml.eos_token_id", vocab["<ctrl100>"]),
        kv_u32("tokenizer.ggml.eot_token_id", vocab["<ctrl100>"]),
        kv_u32("tokenizer.ggml.padding_token_id", vocab["<pad>"]),
        kv_u32("tokenizer.ggml.unknown_token_id", vocab["<unk>"]),
        kv_bool("tokenizer.ggml.add_bos_token", False),
        kv_string("tokenizer.chat_template", chat_template),
    ]
    token_types = [1] * len(tokens)
    for s, i in vocab.items():
        if len(s) == 6 and s.startswith("<0x") and s[-1] == ">":
            token_types[i] = 6
    for item in tokenizer_json["added_tokens"]:
        if vocab[item["content"]] != item["id"]:
            raise ValueError("added token ID mismatch")
        token_types[item["id"]] = 3 if item["special"] else 4
    records.append(kv_array("tokenizer.ggml.token_type", GGUF_INT32, token_types))
    return records


def shard_records(base_records: list[bytes], split_no: int, split_count: int, total_tensors: int) -> list[bytes]:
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


def shard_filename(split_no: int, split_count: int) -> str:
    return f"{SHARD_PREFIX}-{split_no + 1:05d}-of-{split_count:05d}.gguf"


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


def write_tensor_to_shard(fp, data_start: int, t: dict, st_path: Path, infos: dict):
    fp.seek(data_start + t["offset"])
    if not t["is_expert"]:
        shape = t["shape"] if t["transpose"] else tuple(reversed(t["shape"]))
        want_dtype = "F32" if t["qtype"] == QTYPE_F32 else "BF16"
        info = infos[t["source"]]
        if info["shape"] != shape or info["dtype"] != want_dtype:
            raise ValueError(f"{t['source']}: expected {shape} {want_dtype}, got {info}")
        arr = np.memmap(
            st_path,
            mode="r",
            offset=info["offset"],
            shape=shape,
            dtype={"F32": "<f4", "BF16": "<u2"}[want_dtype],
        )
        if t["transpose"]:
            arr = arr.T
        written = 0
        for start in range(0, len(arr), 128):
            chunk = np.ascontiguousarray(arr[start : start + 128])
            fp.write(chunk.data)
            written += chunk.nbytes
        if written != t["nbytes"]:
            raise ValueError(f"{t['name']}: wrote {written} != {t['nbytes']}")
        return

    width, rows, n = t["shape"]
    c_info = infos[t["source"]]
    s_info = infos[t["source"] + "_scale"]
    if c_info["shape"] != (n, rows, width // 2) or c_info["dtype"] != "U8":
        raise ValueError(f"{t['source']}: unexpected codes info {c_info}")
    if s_info["shape"] != (n, rows, width // 32) or s_info["dtype"] != "U8":
        raise ValueError(f"{t['source']}_scale: unexpected scales info {s_info}")
    codes_mm = np.memmap(st_path, mode="r", offset=c_info["offset"], shape=c_info["shape"], dtype=np.uint8)
    scales_mm = np.memmap(st_path, mode="r", offset=s_info["offset"], shape=s_info["shape"], dtype=np.uint8)
    written = 0
    for i in range(n):
        packed = repack_mxfp4_expert(codes_mm[i], scales_mm[i])
        fp.write(packed.data)
        written += packed.nbytes
    if written != t["nbytes"]:
        raise ValueError(f"{t['name']}: wrote {written} != {t['nbytes']}")


def read_jucee_write_token() -> str:
    st = Path("~/.cache/huggingface/stored_tokens").expanduser()
    for line in st.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k.strip() == "hf_token":
                return v.strip()
    raise RuntimeError("jucee write token (hf_token) not found in ~/.cache/huggingface/stored_tokens")


def upload_shard(api, local_path: Path, remote_name: str, expected_size: int):
    got = gguf_header.parse(str(local_path))
    assert local_path.stat().st_size == expected_size, f"{local_path}: size mismatch"
    assert len(got["tensors"]) > 0, f"{local_path}: empty tensors"
    for attempt in range(1, 5):
        try:
            res = api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=remote_name,
                repo_id=DEST_REPO,
                repo_type="model",
                commit_message=f"Upload {remote_name} ({expected_size / 1024**3:.2f} GiB)",
            )
            info = api.model_info(DEST_REPO, files_metadata=True)
            remote = next((s for s in info.siblings if s.rfilename == remote_name), None)
            if remote is None or remote.size != expected_size:
                raise RuntimeError(f"remote verification failed for {remote_name}: got {remote}")
            print(f"VERIFIED UPLOAD {remote_name} ({expected_size} bytes): {res}", flush=True)
            return
        except Exception as e:
            print(f"upload attempt {attempt} failed for {remote_name}: {e}", flush=True)
            if attempt == 4:
                raise
            time.sleep(10 * attempt)


def run_selftest():
    rng = np.random.default_rng(42)
    codes = rng.integers(0, 256, size=(64, 128), dtype=np.uint8)
    scales = rng.integers(1, 250, size=(64, 8), dtype=np.uint8)
    packed = repack_mxfp4_expert(codes, scales)
    ref = unpack_ergo_safetensors_ref(codes, scales)
    got = unpack_gguf_mxfp4_ref(packed)
    assert np.array_equal(ref, got), f"MXFP4 mismatch: max diff {np.max(np.abs(ref - got))}"
    scales0 = np.zeros((4, 8), dtype=np.uint8)
    packed0 = repack_mxfp4_expert(codes[:4], scales0)
    assert np.array_equal(unpack_ergo_safetensors_ref(codes[:4], scales0), unpack_gguf_mxfp4_ref(packed0))

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        base_recs = [kv_string("general.architecture", "ergo"), kv_u32("general.alignment", ALIGNMENT)]
        t_list = [
            [{"name": "t0", "shape": (64, 4), "qtype": QTYPE_F32, "nbytes": 1024, "offset": 0}],
            [{"name": "t1", "shape": (256, 4, 2), "qtype": QTYPE_MXFP4, "nbytes": 2 * 4 * 8 * 17, "offset": 0}],
            [{"name": "t2", "shape": (256, 4, 2), "qtype": QTYPE_MXFP4, "nbytes": 2 * 4 * 8 * 17, "offset": 0}],
        ]
        paths = []
        payloads = []
        for idx, ts in enumerate(t_list):
            recs = shard_records(base_recs, idx, 3, 3)
            hdr = build_gguf_header(recs, ts)
            db = align_up(ts[-1]["offset"] + ts[-1]["nbytes"], ALIGNMENT)
            p = td_p / f"Mini-{idx + 1:05d}-of-00003.gguf"
            ds = open_or_init_shard(p, hdr, db)
            data = rng.integers(0, 250, size=ts[0]["nbytes"], dtype=np.uint8).tobytes()
            with open(p, "r+b") as fp:
                fp.seek(ds)
                fp.write(data)
            paths.append(str(p))
            payloads.append(data)
        out_p = td_p / "Mini.gguf"
        plan = gguf_join_split.make_plan(paths)
        with open(out_p, "w+b") as out_f:
            out_f.write(plan["header"])
            gguf_header.pad_to(out_f, plan["alignment"])
            for bi in range(len(plan["blocks"])):
                gguf_join_split.copy_block(plan, bi, out_f)
                gguf_join_split.check_block(plan, bi, out_f)
        gguf_join_split.verify_output(str(out_p), plan)
        parsed = gguf_header.parse(str(out_p))
        with open(out_p, "rb") as f:
            for t, want in zip(parsed["tensors"], payloads):
                f.seek(parsed["data_start"] + t["offset"])
                assert f.read(t["bytes"]) == want, f"joined payload mismatch on {t['name']}"
    print("SELFTEST PASS: bit-exact MXFP4 repack + 3-shard gguf_join_split round-trip verified", flush=True)


def run_convert(args):
    from huggingface_hub import HfApi, hf_hub_download

    workdir = Path(args.workdir).expanduser()
    workdir.mkdir(parents=True, exist_ok=True)
    cache_dir = workdir / "hf-cache"
    cache_dir.mkdir(exist_ok=True)
    progress_path = workdir / "progress.json"

    cfg_p = Path(hf_hub_download(SOURCE_REPO, "config.json", revision=REVISION))
    idx_p = Path(hf_hub_download(SOURCE_REPO, "model.safetensors.index.json", revision=REVISION))
    tok_p = Path(hf_hub_download(SOURCE_REPO, "tokenizer.json", revision=REVISION))
    tmpl_p = Path(hf_hub_download(SOURCE_REPO, "chat_template.jinja", revision=REVISION))

    cfg = json.loads(cfg_p.read_bytes())
    weight_map = json.loads(idx_p.read_bytes())["weight_map"]
    tok_json = json.loads(tok_p.read_bytes())
    chat_tmpl = tmpl_p.read_text()

    shard_plans = build_layout(cfg)
    split_count = len(shard_plans)
    total_tensors = sum(len(s) for s in shard_plans)

    expected_keys = set()
    for s in shard_plans:
        for t in s:
            expected_keys.add(t["source"])
            if t["is_expert"]:
                expected_keys.add(t["source"] + "_scale")
    if expected_keys != set(weight_map):
        missing = expected_keys - set(weight_map)
        extra = set(weight_map) - expected_keys
        raise ValueError(f"weight_map mismatch: missing={len(missing)} extra={len(extra)}")

    base_records = build_base_metadata(cfg, tok_json, chat_tmpl)
    shard_meta = []
    total_joined_data = 0
    for i, ts in enumerate(shard_plans):
        recs = shard_records(base_records, i, split_count, total_tensors)
        hdr = build_gguf_header(recs, ts)
        ds = align_up(len(hdr), ALIGNMENT)
        data_bytes = align_up(ts[-1]["offset"] + ts[-1]["nbytes"], ALIGNMENT)
        total_joined_data += data_bytes
        shard_meta.append({
            "index": i,
            "name": shard_filename(i, split_count),
            "header": hdr,
            "data_start": ds,
            "data_bytes": data_bytes,
            "size": ds + data_bytes,
            "tensors": ts,
            "st_shards": sorted({weight_map[t["source"]] for t in ts}),
        })

    print(f"Plan: {split_count} GGUF shards, {total_tensors} tensors, joined data {total_joined_data / 1024**3:.2f} GiB", flush=True)
    for sm in shard_meta:
        print(f"  {sm['name']:36} {sm['size'] / 1024**3:6.2f} GiB  ({len(sm['tensors']):3d} tensors, {len(sm['st_shards']):2d} st files)", flush=True)
    if args.plan:
        return

    api = HfApi(token=read_jucee_write_token()) if args.upload else None
    state = json.loads(progress_path.read_text()) if progress_path.exists() else {"done_st": [], "uploaded": []}
    done_st = set(state["done_st"])
    uploaded = set(state["uploaded"])

    def save_state():
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"done_st": sorted(done_st), "uploaded": sorted(uploaded)}, indent=2) + "\n")
        os.replace(tmp, progress_path)

    st_to_tasks: dict[str, list[tuple[int, dict]]] = {}
    for sm in shard_meta:
        for t in sm["tensors"]:
            st_to_tasks.setdefault(weight_map[t["source"]], []).append((sm["index"], t))

    st_files = sorted(st_to_tasks)
    t_start = time.time()
    for si, st_name in enumerate(st_files, 1):
        if st_name in done_st:
            continue
        needed_gguf_idxs = sorted({idx for idx, _ in st_to_tasks[st_name] if shard_meta[idx]["name"] not in uploaded})
        if not needed_gguf_idxs:
            done_st.add(st_name)
            save_state()
            continue

        t0 = time.time()
        local_st = Path(
            hf_hub_download(
                SOURCE_REPO,
                st_name,
                revision=REVISION,
                local_dir=str(cache_dir),
            )
        )
        t_dl = time.time() - t0
        infos = load_safetensors_header(local_st)

        by_shard: dict[int, list[dict]] = {}
        for idx, t in st_to_tasks[st_name]:
            if shard_meta[idx]["name"] not in uploaded:
                by_shard.setdefault(idx, []).append(t)

        for idx, tasks in by_shard.items():
            sm = shard_meta[idx]
            out_p = workdir / sm["name"]
            ds = open_or_init_shard(out_p, sm["header"], sm["data_bytes"])
            with open(out_p, "r+b") as fp:
                for t in tasks:
                    write_tensor_to_shard(fp, ds, t, local_st, infos)
                fp.flush()
                os.fsync(fp.fileno())

        if local_st.is_symlink():
            target = local_st.resolve()
            local_st.unlink()
            if target.exists():
                target.unlink()
        elif local_st.exists():
            local_st.unlink()
        done_st.add(st_name)
        save_state()
        print(f"[{si:2d}/{len(st_files)}] packed {st_name} (dl {t_dl:.1f}s, total {time.time() - t0:.1f}s, elapsed {(time.time() - t_start)/60:.1f}m)", flush=True)

        for idx in sorted(by_shard):
            sm = shard_meta[idx]
            if sm["name"] in uploaded:
                continue
            if all(req in done_st for req in sm["st_shards"]):
                out_p = workdir / sm["name"]
                print(f"SHARD COMPLETE: {sm['name']} ({sm['size'] / 1024**3:.2f} GiB)", flush=True)
                if args.upload:
                    upload_shard(api, out_p, sm["name"], sm["size"])
                    uploaded.add(sm["name"])
                    save_state()
                    if args.delete_after_upload and out_p.exists():
                        out_p.unlink()
                        print(f"REMOVED LOCAL {sm['name']} after verified upload", flush=True)

    for sm in shard_meta:
        if sm["name"] in uploaded:
            continue
        if all(req in done_st for req in sm["st_shards"]):
            out_p = workdir / sm["name"]
            if args.upload and out_p.exists():
                upload_shard(api, out_p, sm["name"], sm["size"])
                uploaded.add(sm["name"])
                save_state()
                if args.delete_after_upload and out_p.exists():
                    out_p.unlink()

    done_verb = "uploaded" if args.upload else "built"
    done_count = len(uploaded) if args.upload else split_count
    print(f"ALL DONE: {done_count}/{split_count} shards {done_verb} in {(time.time() - t_start)/60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--workdir", default="./ergo-mxfp4-build")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--delete-after-upload", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
        return
    run_convert(args)


if __name__ == "__main__":
    main()
