#!/usr/bin/env python3
"""Report GGUF tensor storage by quant type and normalized tensor role.

Only the GGUF header and tensor directory are read.  Tensor payloads are never
mapped or loaded, so this is safe to use on very large checkpoints while a
model server is running.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import os
import re
import struct
from pathlib import Path


GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ARRAY = 9
GGUF_STRING = 8

TYPE_LAYOUTS = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
}

SCALAR_SIZES = {
    0: 1,
    1: 1,
    2: 2,
    3: 2,
    4: 4,
    5: 4,
    6: 4,
    7: 1,
    10: 8,
    11: 8,
    12: 8,
}

LAYER_RE = re.compile(r"^blk\.\d+\.")


def fail(message: str) -> None:
    raise ValueError(message)


def read_exact(fp, length: int, label: str) -> bytes:
    data = fp.read(length)
    if len(data) != length:
        fail(f"short read for {label}")
    return data


def read_u32(fp, label: str) -> int:
    return struct.unpack("<I", read_exact(fp, 4, label))[0]


def read_u64(fp, label: str) -> int:
    return struct.unpack("<Q", read_exact(fp, 8, label))[0]


def read_string(fp, label: str) -> str:
    length = read_u64(fp, f"{label} length")
    if length > 1 << 30:
        fail(f"unreasonable {label} length {length}")
    return read_exact(fp, length, label).decode("utf-8")


def skip_value(fp, value_type: int, label: str) -> None:
    if value_type == GGUF_STRING:
        fp.seek(read_u64(fp, f"{label} length"), os.SEEK_CUR)
        return
    if value_type == GGUF_ARRAY:
        element_type = read_u32(fp, f"{label} array element type")
        count = read_u64(fp, f"{label} array count")
        if count > 1 << 32:
            fail(f"unreasonable {label} array count {count}")
        if element_type == GGUF_STRING:
            for index in range(count):
                fp.seek(
                    read_u64(fp, f"{label} string {index} length"),
                    os.SEEK_CUR,
                )
            return
        size = SCALAR_SIZES.get(element_type)
        if size is None:
            fail(f"unsupported {label} array element type {element_type}")
        fp.seek(count * size, os.SEEK_CUR)
        return
    size = SCALAR_SIZES.get(value_type)
    if size is None:
        fail(f"unsupported {label} type {value_type}")
    fp.seek(size, os.SEEK_CUR)


def read_selected_value(fp, value_type: int, label: str):
    if value_type == GGUF_STRING:
        return read_string(fp, label)
    formats = {4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    fmt = formats.get(value_type)
    if fmt is None:
        skip_value(fp, value_type, label)
        return None
    return struct.unpack(fmt, read_exact(fp, struct.calcsize(fmt), label))[0]


def align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def product(values: tuple[int, ...]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def tensor_nbytes(qtype: int, shape: tuple[int, ...], name: str) -> int:
    layout = TYPE_LAYOUTS.get(qtype)
    if layout is None:
        fail(f"{name}: unsupported GGML tensor type {qtype}")
    _, block_elems, block_bytes = layout
    if not shape or shape[0] % block_elems:
        fail(
            f"{name}: dimension 0 ({shape[0] if shape else 'missing'}) is not "
            f"divisible by the {block_elems}-element type block"
        )
    return shape[0] // block_elems * block_bytes * product(shape[1:])


def normalized_name(name: str) -> str:
    return LAYER_RE.sub("blk.*.", name)


def tensor_role(name: str) -> str:
    if name == "per_layer_token_embd.weight":
        return "disk-only n-grams"
    if name in ("token_embd.weight", "output.weight"):
        return "embedding/output"
    if ".nextn." in name:
        return "mtp"
    if "_exps.weight" in name:
        return "routed experts"
    if "_shexp.weight" in name:
        return "shared experts"
    if any(part in name for part in (".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight")):
        return "dense FFN"
    if ".ffn_gate_inp." in name or ".exp_probs_b." in name:
        return "router"
    if ".hc_" in name or "output_hc_" in name:
        return "hyperconnection"
    if ".attn_" in name or ".indexer." in name or ".kda_" in name:
        return "attention"
    if ".lin_" in name or ".ssm_" in name:
        return "linear attention"
    if "norm" in name:
        return "norm"
    if name.startswith("ple.") or ".ple_" in name:
        return "PLE"
    return "other"


def glm_dense_q4_group(name: str) -> str | None:
    if name == "token_embd.weight":
        return "embedding"
    if name == "output.weight":
        return "output"
    if "_shexp.weight" in name:
        return "shared-expert"
    if any(part in name for part in (".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight")):
        return "dense-ffn"
    if ".kda_" in name:
        return "linear-attention"
    if ".attn_" in name or ".indexer." in name:
        return "full-attention"
    return None


@dataclasses.dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    qtype: int
    offset: int
    nbytes: int


@dataclasses.dataclass(frozen=True)
class Inventory:
    path: Path
    architecture: str
    model_name: str
    alignment: int
    data_offset: int
    file_size: int
    tensors: tuple[Tensor, ...]


def parse(path: Path) -> Inventory:
    file_size = path.stat().st_size
    selected = {}
    wanted = {"general.architecture", "general.name", "general.alignment"}
    with path.open("rb") as fp:
        if read_exact(fp, 4, "GGUF magic") != GGUF_MAGIC:
            fail(f"{path}: not a GGUF file")
        version = read_u32(fp, "GGUF version")
        if version != GGUF_VERSION:
            fail(f"{path}: expected GGUF v{GGUF_VERSION}, got v{version}")
        tensor_count = read_u64(fp, "GGUF tensor count")
        metadata_count = read_u64(fp, "GGUF metadata count")
        if tensor_count > 1 << 24 or metadata_count > 1 << 24:
            fail(f"{path}: unreasonable GGUF directory counts")
        for index in range(metadata_count):
            key = read_string(fp, f"metadata key {index}")
            value_type = read_u32(fp, f"metadata type for {key}")
            if key in wanted:
                selected[key] = read_selected_value(fp, value_type, key)
            else:
                skip_value(fp, value_type, key)

        directory = []
        names = set()
        for index in range(tensor_count):
            name = read_string(fp, f"tensor {index} name")
            if name in names:
                fail(f"{path}: duplicate tensor {name}")
            names.add(name)
            dimensions = read_u32(fp, f"tensor {name} rank")
            if dimensions == 0 or dimensions > 4:
                fail(f"{path}: invalid rank {dimensions} for {name}")
            shape = tuple(
                read_u64(fp, f"tensor {name} dimension {dim}")
                for dim in range(dimensions)
            )
            if any(value == 0 for value in shape):
                fail(f"{path}: zero dimension in {name}")
            qtype = read_u32(fp, f"tensor {name} type")
            offset = read_u64(fp, f"tensor {name} offset")
            nbytes = tensor_nbytes(qtype, shape, name)
            directory.append(Tensor(name, shape, qtype, offset, nbytes))

        alignment = selected.get("general.alignment", 32)
        if not isinstance(alignment, int) or alignment <= 0:
            fail(f"{path}: invalid general.alignment {alignment!r}")
        data_offset = align(fp.tell(), alignment)

    for tensor in directory:
        absolute = data_offset + tensor.offset
        if tensor.offset % alignment:
            fail(f"{path}: unaligned tensor offset for {tensor.name}")
        if absolute < data_offset or absolute + tensor.nbytes > file_size:
            fail(f"{path}: tensor {tensor.name} is outside the file")

    return Inventory(
        path=path,
        architecture=str(selected.get("general.architecture", "unknown")),
        model_name=str(selected.get("general.name", "unknown")),
        alignment=alignment,
        data_offset=data_offset,
        file_size=file_size,
        tensors=tuple(directory),
    )


def human_bytes(value: int) -> str:
    amount = float(value)
    for suffix in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(amount) < 1024.0 or suffix == "TiB":
            return f"{amount:.2f} {suffix}"
        amount /= 1024.0
    raise AssertionError("unreachable")


def print_totals(title: str, rows, total: int) -> None:
    print(title)
    for label, count, nbytes in rows:
        fraction = 100.0 * nbytes / total if total else 0.0
        print(f"  {label:<48} {count:>5}  {human_bytes(nbytes):>11}  {fraction:6.2f}%")


def report(inventory: Inventory, top: int) -> None:
    tensors = inventory.tensors
    payload_bytes = sum(tensor.nbytes for tensor in tensors)
    print(inventory.path)
    print(
        f"  model={inventory.model_name!r} architecture={inventory.architecture!r} "
        f"tensors={len(tensors)} file={human_bytes(inventory.file_size)} "
        f"payload={human_bytes(payload_bytes)} data_offset={inventory.data_offset}"
    )

    type_totals = collections.defaultdict(lambda: [0, 0])
    role_totals = collections.defaultdict(lambda: [0, 0])
    pattern_totals = collections.defaultdict(lambda: [0, 0])
    q4_candidates = collections.defaultdict(lambda: [0, 0, 0])
    glm_q4_groups = collections.defaultdict(lambda: [0, 0, 0])
    for tensor in tensors:
        type_name = TYPE_LAYOUTS[tensor.qtype][0]
        role = tensor_role(tensor.name)
        pattern = normalized_name(tensor.name)
        type_totals[type_name][0] += 1
        type_totals[type_name][1] += tensor.nbytes
        role_totals[role][0] += 1
        role_totals[role][1] += tensor.nbytes
        pattern_totals[(pattern, type_name)][0] += 1
        pattern_totals[(pattern, type_name)][1] += tensor.nbytes
        if tensor.qtype == 8 and tensor.shape[0] % 256 == 0:
            q4_bytes = tensor_nbytes(12, tensor.shape, tensor.name)
            q4_candidates[role][0] += 1
            q4_candidates[role][1] += tensor.nbytes
            q4_candidates[role][2] += tensor.nbytes - q4_bytes
            group = glm_dense_q4_group(tensor.name)
            if inventory.architecture == "glm5-next" and group is not None:
                glm_q4_groups[group][0] += 1
                glm_q4_groups[group][1] += tensor.nbytes
                glm_q4_groups[group][2] += tensor.nbytes - q4_bytes

    print_totals(
        "  by type:",
        ((key, value[0], value[1]) for key, value in sorted(
            type_totals.items(), key=lambda row: row[1][1], reverse=True
        )),
        payload_bytes,
    )
    print_totals(
        "  by role:",
        ((key, value[0], value[1]) for key, value in sorted(
            role_totals.items(), key=lambda row: row[1][1], reverse=True
        )),
        payload_bytes,
    )
    print_totals(
        f"  top {top} normalized tensor patterns:",
        ((f"{key[0]} [{key[1]}]", value[0], value[1]) for key, value in sorted(
            pattern_totals.items(), key=lambda row: row[1][1], reverse=True
        )[:top]),
        payload_bytes,
    )
    if q4_candidates:
        print("  Q8_0 -> Q4_K eligible storage (quality not evaluated):")
        total_source = 0
        total_saved = 0
        for role, (count, source_bytes, saved_bytes) in sorted(
            q4_candidates.items(), key=lambda row: row[1][2], reverse=True
        ):
            total_source += source_bytes
            total_saved += saved_bytes
            print(
                f"  {role:<48} {count:>5}  source {human_bytes(source_bytes):>11}  "
                f"save {human_bytes(saved_bytes):>11}"
            )
        print(
            f"  {'TOTAL':<48} {'':>5}  source {human_bytes(total_source):>11}  "
            f"save {human_bytes(total_saved):>11}"
        )
    if glm_q4_groups:
        print("  glm53_quantize --dense-q4 groups:")
        for group, (count, source_bytes, saved_bytes) in sorted(
            glm_q4_groups.items(), key=lambda row: row[1][2], reverse=True
        ):
            print(
                f"  {group:<48} {count:>5}  source {human_bytes(source_bytes):>11}  "
                f"save {human_bytes(saved_bytes):>11}"
            )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="+", type=Path)
    parser.add_argument("--top", type=int, default=20,
                        help="number of normalized tensor patterns to show")
    args = parser.parse_args()
    if args.top <= 0:
        parser.error("--top must be positive")
    for path in args.gguf:
        report(parse(path), args.top)


if __name__ == "__main__":
    main()
