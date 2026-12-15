#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import gguf_header
import gguf_join_split

GGUF_UINT16 = 2
GGUF_UINT32 = 4
GGUF_UINT64 = 10
DEFAULT_BLOCK_BYTES = 1 << 30
DEFAULT_MAX_SHARD_GIB = 48.0
STREAM_CHUNK = 64 << 20


def fail(msg: str) -> None:
    raise SystemExit("gguf_split_file: " + msg)


def kv_raw(key: str, vtype: int, fmt: str, val: int) -> tuple[str, int, int, bytes]:
    kb = key.encode("utf-8")
    raw = struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vtype) + struct.pack(fmt, val)
    return (key, vtype, val, raw)


def shard_filename(prefix: str, shard_no_1based: int, shard_count: int) -> str:
    return f"{prefix}-{shard_no_1based:05d}-of-{shard_count:05d}.gguf"


def shard_kvs_for(
    base_kvs: list[tuple[str, int, object, bytes]],
    alignment: int,
    split_no: int,
    split_count: int,
    total_tensors: int,
) -> list[tuple[str, int, object, bytes]]:
    split_entries = [
        kv_raw("split.no", GGUF_UINT16, "<H", split_no),
        kv_raw("split.count", GGUF_UINT16, "<H", split_count),
        kv_raw("split.tensors.count", GGUF_UINT64, "<Q", total_tensors),
    ]
    if split_no == 0:
        kept = [kv for kv in base_kvs if kv[0] not in gguf_join_split.SPLIT_KEYS]
        return kept + split_entries
    out: list[tuple[str, int, object, bytes]] = []
    if alignment != 32:
        align_kv = next((kv for kv in base_kvs if kv[0] == "general.alignment"), None)
        if align_kv is not None:
            out.append(align_kv)
        else:
            out.append(kv_raw("general.alignment", GGUF_UINT32, "<I", alignment))
    return out + split_entries


def tensor_entry_size(tensor: dict) -> int:
    name_len = len(tensor["name"].encode("utf-8"))
    return 8 + name_len + 4 + 8 * len(tensor["dims"]) + 4 + 8


def header_size_for(
    kvs: list[tuple[str, int, object, bytes]],
    tensors: list[dict],
    alignment: int,
) -> int:
    raw_len = 4 + 4 + 8 + 8 + sum(len(kv[3]) for kv in kvs) + sum(tensor_entry_size(t) for t in tensors)
    return gguf_join_split.align_up(raw_len, alignment)


def validate_input_shard(src: dict) -> list[int]:
    tensors = src["tensors"]
    alignment = src["alignment"]
    block_bytes = src["block_bytes"]
    if not tensors:
        fail(f"{src['path']}: input GGUF has no tensors")
    if src["size"] != gguf_join_split.align_up(src["size"], alignment):
        fail(f"{src['path']}: file size {src['size']} is not aligned to {alignment}")
    prev_end = 0
    for idx, t in enumerate(tensors):
        off = t["offset"]
        if off % alignment != 0:
            fail(f"{src['path']}: tensor {t['name']} offset {off} is not aligned to {alignment}")
        if idx == 0 and off != 0:
            fail(f"{src['path']}: first tensor {t['name']} starts at offset {off}, expected 0")
        if off < prev_end:
            fail(f"{src['path']}: tensor {t['name']} offset {off} overlaps previous end {prev_end}")
        end = off + t["bytes"]
        if end > block_bytes:
            fail(f"{src['path']}: tensor {t['name']} runs past EOF")
        prev_end = end
    spans: list[int] = []
    for idx, t in enumerate(tensors):
        nxt = tensors[idx + 1]["offset"] if idx + 1 < len(tensors) else block_bytes
        spans.append(nxt - t["offset"])
    return spans


def can_partition_with_cap(
    spans: list[int],
    entry_sizes: list[int],
    kv_len_first: int,
    kv_len_rest: int,
    alignment: int,
    shard_count: int,
    cap: int,
    allow_oversized_single: bool = False,
) -> list[tuple[int, int]] | None:
    total_t = len(spans)
    ranges: list[tuple[int, int]] = []
    pos = 0
    for s_idx in range(shard_count):
        if pos >= total_t:
            return None
        remaining_shards = shard_count - s_idx - 1
        max_end = total_t - remaining_shards
        kv_len = kv_len_first if s_idx == 0 else kv_len_rest
        cur_data = 0
        cur_entries = 0
        end = pos
        while end < max_end:
            cand_data = cur_data + spans[end]
            cand_entries = cur_entries + entry_sizes[end]
            cand_hdr = gguf_join_split.align_up(24 + kv_len + cand_entries, alignment)
            if cand_hdr + cand_data > cap:
                break
            cur_data = cand_data
            cur_entries = cand_entries
            end += 1
        if end == pos:
            if not allow_oversized_single:
                return None
            end = pos + 1
        ranges.append((pos, end))
        pos = end
    if pos != total_t:
        return None
    return ranges


def partition_tensors(
    src: dict,
    spans: list[int],
    shard_count: int,
    allow_oversized_single: bool = False,
    max_shard_bytes: int | None = None,
) -> list[tuple[int, int]]:
    tensors = src["tensors"]
    total_t = len(tensors)
    if shard_count < 2:
        fail("shard count must be at least 2")
    if shard_count > total_t:
        fail(f"cannot split {total_t} tensors into {shard_count} shards")
    alignment = src["alignment"]
    entry_sizes = [tensor_entry_size(t) for t in tensors]
    kvs_first = shard_kvs_for(src["kvs"], alignment, 0, shard_count, total_t)
    kvs_rest = shard_kvs_for(src["kvs"], alignment, 1, shard_count, total_t)
    kv_len_first = sum(len(kv[3]) for kv in kvs_first)
    kv_len_rest = sum(len(kv[3]) for kv in kvs_rest)

    single_sizes = [
        gguf_join_split.align_up(24 + (kv_len_first if i == 0 else kv_len_rest) + entry_sizes[i], alignment) + spans[i]
        for i in range(total_t)
    ]
    if allow_oversized_single:
        normal_sizes = [sz for sz in single_sizes if max_shard_bytes is None or sz <= max_shard_bytes]
        lo = max(normal_sizes) if normal_sizes else min(single_sizes)
    else:
        lo = max(single_sizes)
    hi = gguf_join_split.align_up(24 + kv_len_first + sum(entry_sizes), alignment) + sum(spans)
    best: list[tuple[int, int]] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = can_partition_with_cap(
            spans,
            entry_sizes,
            kv_len_first,
            kv_len_rest,
            alignment,
            shard_count,
            mid,
            allow_oversized_single=allow_oversized_single,
        )
        if cand is not None:
            best = cand
            hi = mid - 1
        else:
            lo = mid + 1
    if best is None:
        fail("unable to compute valid shard partition")
    return best


def build_split_plan(
    input_path: Path,
    shard_count: int,
    prefix: str,
    max_shard_bytes: int,
    allow_oversized_single: bool = False,
) -> dict:
    input_path = Path(input_path).resolve()
    src = gguf_join_split.read_shard(str(input_path))
    spans = validate_input_shard(src)
    ranges = partition_tensors(
        src,
        spans,
        shard_count,
        allow_oversized_single=allow_oversized_single,
        max_shard_bytes=max_shard_bytes,
    )
    tensors = src["tensors"]
    total_t = len(tensors)
    alignment = src["alignment"]
    base_kvs = [kv for kv in src["kvs"] if kv[0] not in gguf_join_split.SPLIT_KEYS]
    rebuilt_joined_hdr = gguf_join_split.header_bytes(src["version"], base_kvs, tensors)
    rebuilt_data_start = gguf_join_split.align_up(len(rebuilt_joined_hdr), alignment)
    if rebuilt_data_start != src["data_start"]:
        fail(
            f"{input_path}: rebuilt joined data_start {rebuilt_data_start} != input data_start {src['data_start']}"
        )

    shards_plan: list[dict] = []
    for idx, (start_i, end_i) in enumerate(ranges):
        shard_tensors = tensors[start_i:end_i]
        slice_begin = shard_tensors[0]["offset"]
        slice_end = tensors[end_i]["offset"] if end_i < total_t else src["block_bytes"]
        block_len = slice_end - slice_begin
        kvs = shard_kvs_for(src["kvs"], alignment, idx, shard_count, total_t)
        local_tensors = [
            {
                "name": t["name"],
                "dims": t["dims"],
                "type": t["type"],
                "offset": t["offset"] - slice_begin,
                "bytes": t["bytes"],
            }
            for t in shard_tensors
        ]
        hdr = gguf_join_split.header_bytes(src["version"], kvs, local_tensors)
        data_start = gguf_join_split.align_up(len(hdr), alignment)
        shard_size = data_start + block_len
        remote = shard_filename(prefix, idx + 1, shard_count)
        if shard_size > max_shard_bytes and not (allow_oversized_single and len(shard_tensors) == 1):
            fail(
                f"{remote}: planned size {shard_size} ({shard_size / (1 << 30):.2f} GiB) "
                f"exceeds max {max_shard_bytes} ({max_shard_bytes / (1 << 30):.2f} GiB)"
            )
        shards_plan.append(
            {
                "shard": idx + 1,
                "split_no": idx,
                "remote": remote,
                "tensor_start": start_i,
                "tensor_end": end_i,
                "tensor_count": end_i - start_i,
                "first_tensor": shard_tensors[0]["name"],
                "last_tensor": shard_tensors[-1]["name"],
                "source_data_offset": src["data_start"] + slice_begin,
                "data_bytes": block_len,
                "header_bytes": data_start,
                "bytes": shard_size,
            }
        )

    joined_total = src["data_start"] + sum(s["data_bytes"] for s in shards_plan)
    if joined_total != src["size"]:
        fail(f"planned joined size {joined_total} != input size {src['size']}")

    return {
        "input": str(input_path),
        "prefix": prefix,
        "version": src["version"],
        "alignment": alignment,
        "total_tensors": total_t,
        "shard_count": shard_count,
        "joined_bytes": src["size"],
        "max_shard_bytes": max_shard_bytes,
        "shards": shards_plan,
        "_src": src,
        "_ranges": ranges,
    }


def public_plan(plan: dict) -> dict:
    return {k: v for k, v in plan.items() if not k.startswith("_")}


class BlockHasher:
    def __init__(self, block_bytes: int) -> None:
        self.block_bytes = block_bytes
        self.whole = hashlib.sha256()
        self.blocks: list[str] = []
        self._cur = hashlib.sha256()
        self._cur_len = 0
        self.total_bytes = 0

    def update(self, data: bytes | memoryview) -> None:
        view = memoryview(data)
        self.whole.update(view)
        self.total_bytes += len(view)
        pos = 0
        n = len(view)
        while pos < n:
            space = self.block_bytes - self._cur_len
            take = min(space, n - pos)
            self._cur.update(view[pos : pos + take])
            self._cur_len += take
            pos += take
            if self._cur_len == self.block_bytes:
                self.blocks.append(self._cur.hexdigest())
                self._cur = hashlib.sha256()
                self._cur_len = 0

    def finish(self) -> tuple[str, list[str]]:
        if self._cur_len > 0 or self.total_bytes == 0:
            self.blocks.append(self._cur.hexdigest())
            self._cur = hashlib.sha256()
            self._cur_len = 0
        return self.whole.hexdigest(), list(self.blocks)


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2)
        fp.write("\n")
        fp.flush()
        gguf_join_split.full_sync(fp.fileno())
    os.replace(tmp, path)
    gguf_join_split.sync_folder_of(str(path))


def update_manifest(manifest_path: Path, plan: dict, entry: dict, block_bytes: int) -> dict:
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("prefix") != plan["prefix"] or existing.get("shard_count") != plan["shard_count"]:
            fail(f"{manifest_path}: existing manifest does not match prefix/shard_count")
        by_shard = {int(a["shard"]): a for a in existing.get("artifacts", [])}
    else:
        by_shard = {}
    by_shard[int(entry["shard"])] = entry
    artifacts = [by_shard[k] for k in sorted(by_shard)]
    doc = {
        "prefix": plan["prefix"],
        "shard_count": plan["shard_count"],
        "joined_bytes": plan["joined_bytes"],
        "total_tensors": plan["total_tensors"],
        "alignment": plan["alignment"],
        "block_bytes": block_bytes,
        "artifacts": artifacts,
    }
    atomic_write_json(manifest_path, doc)
    return doc


def emit_shard(
    plan: dict,
    shard_num: int,
    out_path: Path,
    block_bytes: int,
    manifest_path: Path | None,
) -> dict:
    shard_count = plan["shard_count"]
    if not (1 <= shard_num <= shard_count):
        fail(f"--emit-shard must be between 1 and {shard_count}, got {shard_num}")
    idx = shard_num - 1
    src = plan["_src"]
    start_i, end_i = plan["_ranges"][idx]
    info = plan["shards"][idx]
    tensors = src["tensors"]
    alignment = src["alignment"]
    shard_tensors = tensors[start_i:end_i]
    slice_begin = shard_tensors[0]["offset"]
    local_tensors = [
        {
            "name": t["name"],
            "dims": t["dims"],
            "type": t["type"],
            "offset": t["offset"] - slice_begin,
            "bytes": t["bytes"],
        }
        for t in shard_tensors
    ]
    kvs = shard_kvs_for(src["kvs"], alignment, idx, shard_count, plan["total_tensors"])
    hdr = gguf_join_split.header_bytes(src["version"], kvs, local_tensors)
    pad_len = info["header_bytes"] - len(hdr)
    if pad_len < 0:
        fail(f"internal header size mismatch for shard {shard_num}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(out_path.name + ".partial")
    hasher = BlockHasher(block_bytes)

    try:
        with open(src["path"], "rb") as fin, open(partial, "wb") as fout:
            fout.write(hdr)
            hasher.update(hdr)
            if pad_len:
                zeros = b"\0" * pad_len
                fout.write(zeros)
                hasher.update(zeros)
            fin.seek(info["source_data_offset"])
            remaining = info["data_bytes"]
            while remaining > 0:
                chunk = fin.read(min(STREAM_CHUNK, remaining))
                if not chunk:
                    fail(f"{src['path']}: unexpected EOF while emitting shard {shard_num}")
                fout.write(chunk)
                hasher.update(chunk)
                remaining -= len(chunk)
            fout.flush()
            gguf_join_split.full_sync(fout.fileno())

        sha256_hex, blocks = hasher.finish()
        if hasher.total_bytes != info["bytes"]:
            fail(f"shard {shard_num}: wrote {hasher.total_bytes} bytes, planned {info['bytes']}")

        parsed = gguf_join_split.read_shard(str(partial))
        if parsed["size"] != info["bytes"] or parsed["alignment"] != alignment:
            fail(f"shard {shard_num}: output header verification mismatch")
        if gguf_join_split.kv_int(parsed, "split.no") != idx:
            fail(f"shard {shard_num}: split.no mismatch")
        if gguf_join_split.kv_int(parsed, "split.count") != shard_count:
            fail(f"shard {shard_num}: split.count mismatch")
        if gguf_join_split.kv_int(parsed, "split.tensors.count") != plan["total_tensors"]:
            fail(f"shard {shard_num}: split.tensors.count mismatch")
        if len(parsed["tensors"]) != info["tensor_count"]:
            fail(f"shard {shard_num}: tensor count mismatch")

        os.replace(partial, out_path)
        gguf_join_split.sync_folder_of(str(out_path))
    except BaseException:
        if partial.exists():
            try:
                partial.unlink()
            except OSError:
                pass
        raise

    entry = {
        "shard": shard_num,
        "remote": info["remote"],
        "bytes": info["bytes"],
        "sha256": sha256_hex,
        "blocks": blocks,
    }
    if manifest_path is not None:
        update_manifest(manifest_path, plan, entry, block_bytes)
    return entry


def print_plan_summary(plan: dict) -> None:
    print(
        f"Plan: {plan['shard_count']} shards for {plan['prefix']} "
        f"({plan['total_tensors']} tensors, alignment={plan['alignment']}, "
        f"joined={plan['joined_bytes']} B = {plan['joined_bytes'] / (1 << 30):.2f} GiB)"
    )
    for s in plan["shards"]:
        print(
            f"  shard {s['shard']:2d}/{plan['shard_count']}: {s['remote']} "
            f"{s['bytes'] / (1 << 30):6.2f} GiB ({s['bytes']} B, "
            f"{s['tensor_count']:4d} tensors: {s['first_tensor']} .. {s['last_tensor']})"
        )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Deterministically split a GGUF file into join-exact shards.")
    ap.add_argument("--input", required=True, help="Path to single input GGUF file")
    ap.add_argument("--shards", required=True, type=int, help="Number of output shards")
    ap.add_argument("--prefix", default=None, help="Output shard filename prefix (default: input stem)")
    ap.add_argument("--max-shard-gib", type=float, default=DEFAULT_MAX_SHARD_GIB, help="Maximum shard size in GiB")
    ap.add_argument(
        "--allow-oversized-single-tensor",
        action="store_true",
        help="Allow an indivisible single tensor larger than --max-shard-gib to occupy its own 1-tensor shard",
    )
    ap.add_argument("--block-bytes", type=int, default=DEFAULT_BLOCK_BYTES, help="Block hash stride in bytes")
    ap.add_argument("--plan-only", action="store_true", help="Compute and print partition plan without emitting shards")
    ap.add_argument("--plan-json", default=None, help="Optional path to write partition plan JSON")
    ap.add_argument("--emit-shard", type=int, default=None, help="1-based shard index to stream to --out")
    ap.add_argument("--out", default=None, help="Output path for --emit-shard")
    ap.add_argument("--manifest-out", default=None, help="Optional manifest JSON path to update with shard hash/blocks")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        fail(f"input file not found: {input_path}")
    prefix = args.prefix or input_path.stem
    max_shard_bytes = int(args.max_shard_gib * (1 << 30))
    if args.block_bytes <= 0:
        fail("--block-bytes must be positive")
    if not args.plan_only and args.emit_shard is None and args.plan_json is None:
        fail("specify --plan-only, --plan-json, or --emit-shard")
    if args.emit_shard is not None and not args.out:
        fail("--out is required with --emit-shard")
    if args.plan_only and args.emit_shard is not None:
        fail("--plan-only cannot be combined with --emit-shard")

    plan = build_split_plan(
        input_path,
        args.shards,
        prefix,
        max_shard_bytes,
        allow_oversized_single=args.allow_oversized_single_tensor,
    )
    if args.plan_json:
        atomic_write_json(Path(args.plan_json), public_plan(plan))
    if args.plan_only or args.emit_shard is None:
        print_plan_summary(plan)
        return 0

    entry = emit_shard(
        plan,
        args.emit_shard,
        Path(args.out),
        args.block_bytes,
        Path(args.manifest_out) if args.manifest_out else None,
    )
    print(
        f"emitted shard {entry['shard']}/{plan['shard_count']}: {entry['remote']} "
        f"({entry['bytes']} B = {entry['bytes'] / (1 << 30):.2f} GiB, "
        f"sha256={entry['sha256']}, blocks={len(entry['blocks'])})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
