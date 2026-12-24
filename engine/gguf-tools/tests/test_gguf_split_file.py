#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import gguf_join_split
import gguf_split_file


def kv_str(key: str, val: str) -> tuple[str, int, str, bytes]:
    kb = key.encode("utf-8")
    vb = val.encode("utf-8")
    raw = struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb
    return (key, 8, val, raw)


def kv_u32(key: str, val: int) -> tuple[str, int, int, bytes]:
    return gguf_split_file.kv_raw(key, 4, "<I", val)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def blocks_file(path: Path, block_bytes: int) -> list[str]:
    out = []
    with open(path, "rb") as f:
        while True:
            chunk = f.read(block_bytes)
            if not chunk:
                break
            out.append(hashlib.sha256(chunk).hexdigest())
    return out


def make_synthetic_gguf(path: Path, alignment: int, tensor_specs: list[tuple[str, list[int], int]]) -> None:
    kvs = [
        kv_str("general.architecture", "ergo"),
        kv_str("general.name", "Synthetic Split Test"),
        kv_u32("general.alignment", alignment),
        kv_u32("ergo.block_count", 4),
    ]
    tensors = []
    payloads = []
    off = 0
    for idx, (name, dims, qtype) in enumerate(tensor_specs):
        nbytes = gguf_join_split.g.tensor_bytes(qtype, dims, name)
        seed = hashlib.sha256(f"{idx}:{name}".encode("utf-8")).digest()
        buf = (seed * ((nbytes // len(seed)) + 1))[:nbytes]
        tensors.append({"name": name, "dims": dims, "type": qtype, "offset": off, "bytes": nbytes})
        payloads.append(buf)
        off = gguf_join_split.align_up(off + nbytes, alignment)

    hdr = gguf_join_split.header_bytes(3, kvs, tensors)
    data_start = gguf_join_split.align_up(len(hdr), alignment)
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(b"\0" * (data_start - len(hdr)))
        for t, buf in zip(tensors, payloads):
            cur = f.tell() - data_start
            if cur < t["offset"]:
                f.write(b"\0" * (t["offset"] - cur))
            f.write(buf)
        end_rel = f.tell() - data_start
        pad_end = gguf_join_split.align_up(end_rel, alignment) - end_rel
        if pad_end:
            f.write(b"\0" * pad_end)


class TestGgufSplitFile(unittest.TestCase):
    def _build_fixture(self, root: Path, alignment: int) -> Path:
        specs = [
            ("token_embd.weight", [256, 64], 0),
            ("output_norm.weight", [256], 0),
            ("output.weight", [256, 64], 30),
        ]
        for layer in range(12):
            specs.append((f"blk.{layer}.attn_norm.weight", [256], 0))
            specs.append((f"blk.{layer}.attn_qkv.weight", [256, 32], 8))
            specs.append((f"blk.{layer}.ffn_up_exps.weight", [256, 32, 4], 16))
            specs.append((f"blk.{layer}.ffn_down_exps.weight", [256, 32, 4], 10))
        src = root / "Synth-DenseQ8.gguf"
        make_synthetic_gguf(src, alignment, specs)
        return src

    def _run_round_trip(self, alignment: int) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = self._build_fixture(root, alignment)
            orig_size = src.stat().st_size
            orig_sha = sha256_file(src)
            plan_path = root / "plan.json"
            manifest_path = root / "manifest.json"
            block_bytes = 65536

            rc = gguf_split_file.main(
                [
                    "--input",
                    str(src),
                    "--shards",
                    "4",
                    "--prefix",
                    "Synth-DenseQ8",
                    "--plan-only",
                    "--plan-json",
                    str(plan_path),
                ]
            )
            self.assertEqual(rc, 0)
            plan_a = json.loads(plan_path.read_text(encoding="utf-8"))
            plan_b = gguf_split_file.public_plan(
                gguf_split_file.build_split_plan(src, 4, "Synth-DenseQ8", 48 << 30)
            )
            self.assertEqual(plan_a, plan_b)
            self.assertEqual(plan_a["shard_count"], 4)
            self.assertEqual(plan_a["joined_bytes"], orig_size)
            self.assertEqual(sum(s["tensor_count"] for s in plan_a["shards"]), 51)

            shard_paths = []
            for s_idx in range(1, 5):
                out_shard = root / f"Synth-DenseQ8-{s_idx:05d}-of-00004.gguf"
                rc = gguf_split_file.main(
                    [
                        "--input",
                        str(src),
                        "--shards",
                        "4",
                        "--prefix",
                        "Synth-DenseQ8",
                        "--block-bytes",
                        str(block_bytes),
                        "--emit-shard",
                        str(s_idx),
                        "--out",
                        str(out_shard),
                        "--manifest-out",
                        str(manifest_path),
                    ]
                )
                self.assertEqual(rc, 0)
                shard_paths.append(out_shard)
                parsed = gguf_join_split.read_shard(str(out_shard))
                self.assertEqual(gguf_join_split.kv_int(parsed, "split.no"), s_idx - 1)
                self.assertEqual(gguf_join_split.kv_int(parsed, "split.count"), 4)
                self.assertEqual(gguf_join_split.kv_int(parsed, "split.tensors.count"), 51)
                self.assertEqual(parsed["alignment"], alignment)
                if s_idx == 1:
                    self.assertEqual(gguf_join_split.kv_int(parsed, "ergo.block_count"), 4)
                else:
                    self.assertIsNone(gguf_join_split.kv_int(parsed, "ergo.block_count"))

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["joined_bytes"], orig_size)
            self.assertEqual(len(manifest["artifacts"]), 4)
            for s_idx, (art, sp) in enumerate(zip(manifest["artifacts"], shard_paths), 1):
                self.assertEqual(art["shard"], s_idx)
                self.assertEqual(art["remote"], sp.name)
                self.assertEqual(art["bytes"], sp.stat().st_size)
                self.assertEqual(art["sha256"], sha256_file(sp))
                self.assertEqual(art["blocks"], blocks_file(sp, block_bytes))

            rejoined = root / "Rejoined.gguf"
            res = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "gguf_join_split.py"), str(shard_paths[0]), str(rejoined)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertEqual(rejoined.stat().st_size, orig_size)
            self.assertEqual(sha256_file(rejoined), orig_sha)

    def test_round_trip_alignment_16384(self) -> None:
        self._run_round_trip(16384)

    def test_round_trip_alignment_32(self) -> None:
        self._run_round_trip(32)

    def test_max_shard_cap_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = self._build_fixture(root, 32)
            with self.assertRaises(SystemExit):
                gguf_split_file.build_split_plan(src, 4, "Synth-DenseQ8", 1024)

    def test_allow_oversized_single_tensor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            specs = [
                ("token_embd.weight", [256, 64], 0),
                ("blk.0.attn_qkv.weight", [256, 32], 8),
                ("blk.1.attn_qkv.weight", [256, 32], 8),
                ("blk.2.attn_qkv.weight", [256, 32], 8),
                ("blk.3.attn_qkv.weight", [256, 32], 8),
                ("blk.1.engram_embd.weight", [1024, 256], 0),
                ("blk.14.engram_embd.weight", [1024, 256], 0),
            ]
            src = root / "Synth-Engram.gguf"
            make_synthetic_gguf(src, 32, specs)
            cap = 200000
            with self.assertRaises(SystemExit):
                gguf_split_file.build_split_plan(src, 4, "Synth-Engram", cap)
            plan = gguf_split_file.build_split_plan(
                src, 4, "Synth-Engram", cap, allow_oversized_single=True
            )
            self.assertEqual(len(plan["shards"]), 4)
            self.assertLessEqual(plan["shards"][0]["bytes"], cap)
            self.assertLessEqual(plan["shards"][1]["bytes"], cap)
            self.assertEqual(plan["shards"][2]["tensor_count"], 1)
            self.assertEqual(plan["shards"][2]["first_tensor"], "blk.1.engram_embd.weight")
            self.assertEqual(plan["shards"][3]["tensor_count"], 1)
            self.assertEqual(plan["shards"][3]["first_tensor"], "blk.14.engram_embd.weight")


if __name__ == "__main__":
    unittest.main()
