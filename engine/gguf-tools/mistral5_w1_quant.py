#!/usr/bin/env python3
"""Quantize only the Mistral 5 routed w1 experts (w2 stays native MXFP4) to IQ2_XXS or Q2_K."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
from pathlib import Path
import struct
import sys
import time

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import gguf_join_split
from deepseek41_quantize import QUANTIZATION
from glm53_quantize import (
    Imatrix,
    QTYPE_IQ2_XXS,
    QTYPE_MXFP4,
    QTYPE_Q2_K,
    QTYPE_NAMES,
    Quantizer,
    align,
    kv_string,
    qtype_nbytes,
)

GGUF_ALIGNMENT = 16384
COPY_CHUNK = 64 << 20
FP4_LUT_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def decode_mxfp4_expert(raw: bytes | memoryview, out_dim: int, in_dim: int, np):
    if in_dim % 32 != 0:
        raise ValueError(f"MXFP4 inner dim {in_dim} is not divisible by 32")
    n_blocks = out_dim * (in_dim // 32)
    expected = n_blocks * 17
    if len(raw) != expected:
        raise ValueError(f"MXFP4 expert byte length {len(raw)} != expected {expected}")
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 17)
    scales_u8 = blocks[:, 0]
    if np.any(scales_u8 == 255):
        raise ValueError("nonfinite MXFP4 E8M0 scale 255")
    scales = np.ldexp(np.ones(n_blocks, dtype=np.float32), scales_u8.astype(np.int32) - 127)
    qs = blocks[:, 1:17]
    lut = np.array(FP4_LUT_VALUES, dtype=np.float32)
    vals = np.empty((n_blocks, 32), dtype=np.float32)
    vals[:, 0:16] = lut[qs & 15]
    vals[:, 16:32] = lut[qs >> 4]
    vals *= scales[:, None]
    return np.ascontiguousarray(vals.reshape(out_dim, in_dim), dtype=np.float32)


def target_qtype_for(tensor: dict, w1_qtype: int) -> int:
    name = tensor["name"]
    if tensor["type"] == QTYPE_MXFP4 and name.endswith(".moe_experts.w1.weight"):
        return w1_qtype
    return tensor["type"]


def quantization_label(w1_qtype: int) -> str:
    return f"{QTYPE_NAMES[w1_qtype]} w1; MXFP4 w2; Q8_0 dense"


def build_records(src_kvs: list[tuple[str, int, object, bytes]], imatrix_path: str | None,
                  w1_qtype: int) -> list[bytes]:
    drop = {"mistral5.quantization", "mistral5.calibration", "quantize.imatrix.file"}
    records = [kv[3] for kv in src_kvs if kv[0] not in drop]
    records.append(kv_string("mistral5.quantization", quantization_label(w1_qtype)))
    records.append(kv_string("mistral5.calibration", "imatrix" if imatrix_path else "weight-energy bootstrap"))
    if imatrix_path:
        records.append(kv_string("quantize.imatrix.file", os.path.basename(imatrix_path)))
    return records


def pack_tensor_header(name: str, dims: list[int], qtype: int, offset: int) -> bytes:
    nb = name.encode("utf-8")
    out = struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
    for d in dims:
        out += struct.pack("<Q", d)
    return out + struct.pack("<IQ", qtype, offset)


def convert_w1_quant(
    src_path: str,
    dst_path: str,
    imatrix_path: str | None,
    quants_library: str,
    threads: int,
    w1_qtype: int,
) -> None:
    if os.path.exists(dst_path):
        raise ValueError(f"refusing to overwrite existing output {dst_path}")
    src = gguf_join_split.read_shard(src_path)
    alignment = src["alignment"]
    if alignment != GGUF_ALIGNMENT:
        raise ValueError(f"expected alignment {GGUF_ALIGNMENT}, got {alignment}")

    quantizer = Quantizer(quants_library)
    np = quantizer.np
    imatrix = Imatrix(imatrix_path, np)

    records = build_records(src["kvs"], imatrix_path, w1_qtype)
    plan: list[dict] = []
    offset = 0
    for t in src["tensors"]:
        qt = target_qtype_for(t, w1_qtype)
        dims = list(t["dims"])
        nbytes = qtype_nbytes(qt, tuple(dims))
        is_re = qt != t["type"]
        if is_re and imatrix_path and t["name"] not in imatrix.entries:
            raise ValueError(f"missing imatrix tensor {t['name']}")
        plan.append({
            "name": t["name"],
            "dims": dims,
            "src_type": t["type"],
            "dst_type": qt,
            "src_offset": t["offset"],
            "src_bytes": t["bytes"],
            "dst_offset": offset,
            "dst_bytes": nbytes,
            "requant": is_re,
        })
        offset += align(nbytes, alignment)

    if imatrix_path and any(np.any(v < 0) for v in imatrix.entries.values()):
        raise ValueError("negative importance values")

    header = b"GGUF" + struct.pack("<IQQ", src["version"], len(plan), len(records))
    header += b"".join(records)
    header += b"".join(pack_tensor_header(p["name"], p["dims"], p["dst_type"], p["dst_offset"]) for p in plan)
    data_start = align(len(header), alignment)
    header += bytes(data_start - len(header))
    total_size = data_start + offset
    print(f"mxfp4->m5-iq2 plan: {len(plan)} tensors, data_start={data_start}, total_bytes={total_size} ({total_size / (1 << 30):.2f} GiB)", flush=True)

    partial = dst_path + ".partial"
    if os.path.exists(partial):
        os.unlink(partial)

    try:
        with open(src_path, "rb") as fin, open(partial, "wb") as fout, \
                concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
            fout.write(header)
            for idx, item in enumerate(plan):
                t0 = time.monotonic()
                if fout.tell() != data_start + item["dst_offset"]:
                    raise ValueError(f"output offset mismatch for {item['name']}")
                fin.seek(src["data_start"] + item["src_offset"])
                if not item["requant"]:
                    rem = item["src_bytes"]
                    if rem != item["dst_bytes"]:
                        raise ValueError(f"verbatim size mismatch for {item['name']}")
                    while rem > 0:
                        chunk = fin.read(min(COPY_CHUNK, rem))
                        if not chunk:
                            raise ValueError(f"unexpected EOF reading {item['name']}")
                        fout.write(chunk)
                        rem -= len(chunk)
                    missing = 0
                else:
                    in_dim, out_dim, n_exp = item["dims"]
                    src_exp_bytes = item["src_bytes"] // n_exp
                    dst_exp_bytes = item["dst_bytes"] // n_exp
                    raw_all = fin.read(item["src_bytes"])
                    if len(raw_all) != item["src_bytes"]:
                        raise ValueError(f"short read for {item['name']}")
                    view = memoryview(raw_all)
                    qtype = item["dst_type"]
                    tname = item["name"]

                    def convert_expert(e: int) -> tuple[bytes, bool]:
                        exp_raw = view[e * src_exp_bytes : (e + 1) * src_exp_bytes]
                        vals = decode_mxfp4_expert(exp_raw, out_dim, in_dim, np)
                        imp = imatrix.expert(tname, e, in_dim, n_exp)
                        if imp is not None and qtype == QTYPE_Q2_K:
                            floor = np.float32(max(float(imp.mean()) * 1e-4, 1e-30))
                            imp = np.maximum(imp, floor).astype(np.float32)
                        data = quantizer.encode(vals, qtype, imp)
                        if len(data) != dst_exp_bytes:
                            raise ValueError(f"wrong encoded expert size for {tname}[{e}]")
                        return data, imp is None

                    missing = 0
                    for start_e in range(0, n_exp, threads):
                        futs = [pool.submit(convert_expert, e) for e in range(start_e, min(start_e + threads, n_exp))]
                        for fut in futs:
                            data, fb = fut.result()
                            fout.write(data)
                            missing += int(fb)

                pad = align(item["dst_bytes"], alignment) - item["dst_bytes"]
                if pad:
                    fout.write(bytes(pad))
                if item["requant"] or item["dst_bytes"] >= (1 << 30):
                    print(
                        f"[{idx + 1}/{len(plan)}] {item['name']}: {item['dst_bytes'] / (1 << 30):.3f} GiB, "
                        f"{time.monotonic() - t0:.1f}s, uncalibrated_experts={missing}",
                        flush=True,
                    )
            fout.flush()
            gguf_join_split.full_sync(fout.fileno())

        actual_size = os.path.getsize(partial)
        if actual_size != total_size:
            raise ValueError(f"final file size {actual_size} != expected {total_size}")
        parsed = gguf_join_split.read_shard(partial)
        if len(parsed["tensors"]) != len(plan):
            raise ValueError("output tensor count mismatch")
        os.replace(partial, dst_path)
        gguf_join_split.sync_folder_of(dst_path)
        print(f"PASS: wrote {dst_path} ({actual_size} bytes)", flush=True)
    except BaseException:
        if os.path.exists(partial):
            try:
                os.unlink(partial)
            except OSError:
                pass
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="Input native Mistral 5 MXFP4 GGUF")
    ap.add_argument("--dst", required=True, help="Output calibrated Q2 GGUF")
    ap.add_argument("--imatrix", default=None, help="Calibration imatrix .dat file")
    ap.add_argument("--w1-quant", choices=("iq2_xxs", "q2_k"), default="iq2_xxs",
                    help="Quant type for routed w1 (w2 stays native MXFP4)")
    ap.add_argument("--threads", type=int, default=32, help="Worker threads")
    suffix = "dylib" if sys.platform == "darwin" else "so"
    ap.add_argument("--quants-library", default=str(TOOLS_DIR / f"libds4quants.{suffix}"))
    args = ap.parse_args(argv)
    if not 1 <= args.threads <= 64:
        ap.error("--threads must be between 1 and 64")
    w1_qtype = QTYPE_IQ2_XXS if args.w1_quant == "iq2_xxs" else QTYPE_Q2_K
    convert_w1_quant(args.src, args.dst, args.imatrix, args.quants_library, args.threads, w1_qtype)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as err:
        sys.exit(f"mistral5-iq2: {err}")
