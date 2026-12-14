#!/usr/bin/env python3
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TOOLS))

import ergo_fresh_mux as mux
import gguf_fixture as fx

MUX_SCRIPT = TOOLS / "ergo_fresh_mux.py"
JOIN_SCRIPT = TOOLS / "gguf_join_split.py"
RECIPE_SCRIPT = TOOLS.parent.parent / "recipes" / "ergo-iq2-mxfp4" / "ergo-iq2-mxfp4.sh"
RANGE_RE = re.compile(r"^bytes=(\d+)-(\d*)$")


def det_bytes(seed_label: str, nbytes: int) -> bytes:
    seed = int.from_bytes(hashlib.sha256(seed_label.encode("utf-8")).digest()[:8], "little")
    return random.Random(seed).randbytes(nbytes)


def ergo_synth_kvs(
    n_layers: int = 64,
    n_dense: int = 1,
    dim: int = 64,
    n_head: int = 4,
    n_head_kv: int = 2,
    head_dim: int = 16,
    n_ff_dense: int = 64,
    n_ff_shared: int = 64,
    n_ff_exp: int = 64,
    n_exp: int = 2,
    vocab: int = 32,
    alignment: int = 16384,
) -> tuple[list[tuple], str]:
    calib = "df70fc3c6930dca9d5260471a47b8ff5443e625755bdc04c7dfc882d8b7d41d0"
    tokens = [f"tok{i}" for i in range(vocab)]
    kvs = [
        ("general.architecture", fx.STR, "ergo"),
        ("general.name", fx.STR, "Amazon Ergo synthetic"),
        ("general.alignment", fx.U32, alignment),
        ("general.quantization_version", fx.U32, 2),
        ("ergo.calibration.sha256", fx.STR, calib),
        ("ergo.block_count", fx.U32, n_layers),
        ("ergo.context_length", fx.U32, 1024),
        ("ergo.embedding_length", fx.U32, dim),
        ("ergo.feed_forward_length", fx.U32, n_ff_dense),
        ("ergo.leading_dense_block_count", fx.U32, n_dense),
        ("ergo.expert_count", fx.U32, n_exp),
        ("ergo.expert_used_count", fx.U32, 1),
        ("ergo.expert_feed_forward_length", fx.U32, n_ff_exp),
        ("ergo.expert_shared_feed_forward_length", fx.U32, n_ff_shared),
        ("ergo.attention.head_count", fx.U32, n_head),
        ("ergo.attention.head_count_kv", fx.U32, n_head_kv),
        ("ergo.attention.key_length", fx.U32, head_dim),
        ("ergo.attention.sliding_window", fx.U32, 128),
        ("ergo.attention.global_period", fx.U32, 4),
        ("ergo.rope.freq_base", fx.F32, 1000000.0),
        ("ergo.attention.layer_norm_rms_epsilon", fx.F32, 1e-6),
        ("ergo.expert_weights_scale", fx.F32, 2.0),
        ("tokenizer.ggml.model", fx.STR, "bpe"),
        ("tokenizer.ggml.pre", fx.STR, "ergo"),
        ("tokenizer.ggml.tokens", fx.ARR, (fx.STR, tokens)),
        ("tokenizer.ggml.merges", fx.ARR, (fx.STR, ["a b"])),
        ("tokenizer.ggml.bos_token_id", fx.U32, 1),
        ("tokenizer.ggml.eos_token_id", fx.U32, 2),
        ("tokenizer.ggml.token_type", fx.ARR, (fx.I32, [1] * vocab)),
        ("ergo.expert_preload_order", fx.ARR, (fx.U32, [0, 1, 2, 3])),
    ]
    return kvs, calib


def write_gguf_raw(path: Path, kvs: list[tuple], tensors: list[tuple[str, list[int], int, bytes]], alignment: int) -> None:
    infos = bytearray()
    data = bytearray()
    off = 0
    for name, dims, ttype, payload in tensors:
        nbytes = mux.calc_tensor_bytes(ttype, dims, name)
        assert len(payload) == nbytes, (name, len(payload), nbytes)
        infos += fx._str(name) + struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<IQ", ttype, off)
        data += payload
        pad = (alignment - len(data) % alignment) % alignment
        data += b"\x00" * pad
        off = len(data)
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + fx.kv_bytes(kvs) + infos)
    head += b"\x00" * ((alignment - len(head) % alignment) % alignment)
    with open(path, "wb") as fp:
        fp.write(head)
        fp.write(data)


def build_synthetic_ergo_fixture(
    root: Path,
    n_layers: int = 64,
    n_dense: int = 1,
    alignment: int = 16384,
    dense_qtype: int = mux.QTYPE_Q8_0,
) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    dim, n_head, n_head_kv, head_dim = 64, 4, 2, 16
    n_ff_dense, n_ff_shared, n_ff_exp, n_exp, vocab = 64, 64, 64, 2, 32
    qd = n_head * head_dim
    qkv = (n_head + 2 * n_head_kv) * head_dim

    kvs, calib = ergo_synth_kvs(
        n_layers=n_layers,
        n_dense=n_dense,
        dim=dim,
        n_head=n_head,
        n_head_kv=n_head_kv,
        head_dim=head_dim,
        n_ff_dense=n_ff_dense,
        n_ff_shared=n_ff_shared,
        n_ff_exp=n_ff_exp,
        n_exp=n_exp,
        vocab=vocab,
        alignment=alignment,
    )

    base_tensors: list[tuple[str, list[int], int, bytes]] = []
    expected_joined_payloads: dict[str, tuple[int, bytes]] = {}

    def add_base(name: str, dims: list[int], qtype: int, keep: bool = True) -> None:
        nb = mux.calc_tensor_bytes(qtype, dims, name)
        payload = det_bytes("base:" + name, nb)
        base_tensors.append((name, dims, qtype, payload))
        if keep:
            expected_joined_payloads[name] = (qtype, payload)

    add_base("token_embd.weight", [dim, vocab], mux.QTYPE_F32)
    add_base("output_norm.weight", [dim], mux.QTYPE_F32)
    add_base("output.weight", [dim, vocab], mux.QTYPE_BF16)

    for il in range(n_layers):
        p = f"blk.{il}."
        for nm in (
            "attn_norm.weight",
            "post_attn_norm.weight",
            "attn_residual.weight",
            "ffn_norm.weight",
            "post_ffn_norm.weight",
            "ffn_residual.weight",
        ):
            add_base(p + nm, [dim], mux.QTYPE_F32)
        add_base(p + "attn_qkv.weight", [dim, qkv], dense_qtype)
        add_base(p + "attn_output.weight", [qd, dim], dense_qtype)
        add_base(p + "attn_q_norm.weight", [head_dim], mux.QTYPE_F32)
        add_base(p + "attn_k_norm.weight", [head_dim], mux.QTYPE_F32)
        if il < n_dense:
            add_base(p + "ffn_up.weight", [dim, n_ff_dense], dense_qtype)
            add_base(p + "ffn_down.weight", [n_ff_dense, dim], dense_qtype)
        else:
            add_base(p + "ffn_gate_inp.weight", [dim, n_exp], mux.QTYPE_BF16)
            add_base(p + "exp_probs_b.weight", [n_exp], mux.QTYPE_F32)
            add_base(p + "ffn_exp_norm.weight", [dim, n_exp], mux.QTYPE_F32)
            add_base(p + "ffn_shexp_norm.weight", [dim], mux.QTYPE_F32)
            add_base(p + "ffn_up_shexp.weight", [dim, n_ff_shared], dense_qtype)
            add_base(p + "ffn_down_shexp.weight", [n_ff_shared, dim], dense_qtype)
            add_base(p + "ffn_up_exps.weight", [dim, n_ff_exp, n_exp], mux.QTYPE_IQ2_XXS)
            add_base(p + "ffn_down_exps.weight", [n_ff_exp, dim, n_exp], mux.QTYPE_Q2_K, keep=False)

    base_path = root / "Ergo-IQ2_XXS-Q2_K-DenseQ8.gguf"
    write_gguf_raw(base_path, kvs, base_tensors, alignment)

    donor_dir = root / "donor"
    donor_dir.mkdir(parents=True, exist_ok=True)
    moe_layers = list(range(n_dense, n_layers))
    donor_per_shard = 5
    donor_groups = [moe_layers[i : i + donor_per_shard] for i in range(0, len(moe_layers), donor_per_shard)]
    donor_shard_count = 2 + len(donor_groups)
    donor_paths: list[Path] = []
    for gidx, layers in enumerate(donor_groups):
        shard_no = 3 + gidx
        split_no = shard_no - 1
        skvs = [
            ("general.alignment", fx.U32, alignment),
            ("split.no", fx.U32, split_no),
            ("split.count", fx.U32, donor_shard_count),
        ]
        stensors: list[tuple[str, list[int], int, bytes]] = []
        for il in layers:
            up_name = f"blk.{il}.ffn_up_exps.weight"
            dn_name = f"blk.{il}.ffn_down_exps.weight"
            up_nb = mux.calc_tensor_bytes(mux.QTYPE_MXFP4, [dim, n_ff_exp, n_exp], up_name)
            dn_nb = mux.calc_tensor_bytes(mux.QTYPE_MXFP4, [n_ff_exp, dim, n_exp], dn_name)
            up_payload = det_bytes("donor_up:" + up_name, up_nb)
            dn_payload = det_bytes("donor_down:" + dn_name, dn_nb)
            stensors.append((up_name, [dim, n_ff_exp, n_exp], mux.QTYPE_MXFP4, up_payload))
            stensors.append((dn_name, [n_ff_exp, dim, n_exp], mux.QTYPE_MXFP4, dn_payload))
            expected_joined_payloads[dn_name] = (mux.QTYPE_MXFP4, dn_payload)
        sp = donor_dir / f"Ergo-MXFP4-{shard_no:05d}-of-{donor_shard_count:05d}.gguf"
        write_gguf_raw(sp, skvs, stensors, alignment)
        donor_paths.append(sp)

    return {
        "base_path": base_path,
        "donor_dir": donor_dir,
        "donor_paths": donor_paths,
        "donor_shard_start": 3,
        "donor_shard_end": donor_shard_count,
        "donor_shard_count": donor_shard_count,
        "expected_payloads": expected_joined_payloads,
        "calib": calib,
        "alignment": alignment,
    }


class RangeFileServer:
    def __init__(self, root_dir: Path, fail_503_once: set[str] | None = None, drop_once_ranges: set[str] | None = None,
                 redirect_target: str | None = None):
        self.root_dir = root_dir
        self.fail_503_once = set(fail_503_once or set())
        self.drop_once_ranges = set(drop_once_ranges or set())
        self.redirect_target = redirect_target
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                name = os.path.basename(self.path)
                rng_hdr = self.headers.get("Range")
                auth_hdr = self.headers.get("Authorization")
                with server_ref._lock:
                    server_ref.requests.append({
                        "path": self.path,
                        "name": name,
                        "range": rng_hdr,
                        "auth": auth_hdr,
                    })
                    if server_ref.redirect_target is not None:
                        target = f"{server_ref.redirect_target.rstrip('/')}/{name}"
                        self.send_response(302)
                        self.send_header("Location", target)
                        self.end_headers()
                        return
                    if name in server_ref.fail_503_once and rng_hdr and not rng_hdr.startswith("bytes=0-"):
                        server_ref.fail_503_once.remove(name)
                        self.send_response(503)
                        self.send_header("Retry-After", "0")
                        self.end_headers()
                        return
                    drop_now = name in server_ref.drop_once_ranges and rng_hdr and not rng_hdr.startswith("bytes=0-")
                    if drop_now:
                        server_ref.drop_once_ranges.remove(name)

                fpath = server_ref.root_dir / name
                if not fpath.is_file():
                    self.send_response(404)
                    self.end_headers()
                    return
                total = fpath.stat().st_size
                if rng_hdr:
                    m = RANGE_RE.match(rng_hdr.strip())
                    if not m:
                        self.send_response(400)
                        self.end_headers()
                        return
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else total - 1
                    end = min(end, total - 1)
                    if start > end or start >= total:
                        self.send_response(416)
                        self.end_headers()
                        return
                    length = end - start + 1
                    with open(fpath, "rb") as fp:
                        fp.seek(start)
                        data = fp.read(length)
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    if drop_now and length > 64:
                        self.wfile.write(data[: length // 2])
                        self.wfile.flush()
                        return
                    self.wfile.write(data)
                    return
                data = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Length", str(total))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def run_cli(*args: str, ok: bool = True, env: dict | None = None) -> str:
    p = subprocess.run(
        [sys.executable, "-I", *[str(a) for a in args]],
        text=True,
        capture_output=True,
        env=env,
    )
    out = p.stdout + p.stderr
    assert (p.returncode == 0) == ok, out
    return out


class ErgoFreshMuxTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_streaming_block_hasher_matches_file_hasher(self):
        for size in (0, 17, 1024, 1024 * 3, 1024 * 3 + 99):
            payload = det_bytes(f"hash:{size}", size)
            p = self.root / f"blob_{size}.bin"
            p.write_bytes(payload)
            f_sz, f_sha, f_blks = mux.hash_file_blocks(p, block_bytes=1024)
            s = mux.StreamingBlockHasher(1024)
            pos = 0
            for step in (7, 500, 2500, 10000):
                if pos >= len(payload):
                    break
                s.update(payload[pos : pos + step])
                pos += step
            if pos < len(payload):
                s.update(payload[pos:])
            s_sz, s_sha, s_blks = s.finish()
            self.assertEqual((s_sz, s_sha, s_blks), (f_sz, f_sha, f_blks))

    def test_dry_run_checks_headers_only_and_reports_exact_layout(self):
        fx_data = build_synthetic_ergo_fixture(self.root, n_layers=64, n_dense=1, alignment=16384)
        with RangeFileServer(fx_data["donor_dir"]) as srv:
            out = run_cli(
                str(MUX_SCRIPT),
                "--base", str(fx_data["base_path"]),
                "--donor-base-url", srv.base_url,
                "--header-probe-bytes", "32768",
                "--dry-run",
                "--json",
            )
            summary = json.loads(out)
            self.assertEqual(summary["splitCount"], 10)
            self.assertEqual(summary["totalTensors"], 1149)
            self.assertEqual(summary["donorShardsInspected"], 13)
            self.assertEqual(summary["calibrationSha256"], fx_data["calib"])
            self.assertEqual(len(summary["shards"]), 10)
            self.assertEqual(summary["shards"][0]["tensorCount"], 1023)
            for idx in range(1, 10):
                self.assertEqual(summary["shards"][idx]["tensorCount"], 14)
                self.assertEqual(len(summary["shards"][idx]["layers"]), 7)
            self.assertEqual(len(srv.requests), 13)
            for req in srv.requests:
                self.assertEqual(req["range"], "bytes=0-32767")

    def test_full_round_trip_mux_join_delete_shards_and_emit_all_10_shards(self):
        fx_data = build_synthetic_ergo_fixture(self.root, n_layers=64, n_dense=1, alignment=16384)
        out_dir = self.root / "shards"
        manifest_path = out_dir / "shards-manifest.json"
        joined_path = self.root / "Ergo-IQ2_XXS-MXFP4-DenseQ8.gguf"
        reemit_dir = self.root / "reemitted"
        reemit_dir.mkdir()
        block_bytes = 65536

        with RangeFileServer(fx_data["donor_dir"]) as srv:
            run_cli(
                str(MUX_SCRIPT),
                "--base", str(fx_data["base_path"]),
                "--out-dir", str(out_dir),
                "--donor-base-url", srv.base_url,
                "--block-bytes", str(block_bytes),
                "--skip-space-check",
            )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["splitCount"], 10)
        self.assertEqual(manifest["totalTensors"], 1149)
        self.assertEqual(len(manifest["shards"]), 10)

        orig_hashes: dict[int, tuple[int, str, list[str]]] = {}
        shard_paths: list[Path] = []
        for s in manifest["shards"]:
            sp = out_dir / s["remote"]
            self.assertTrue(sp.is_file(), sp)
            sz, sha, blks = mux.hash_file_blocks(sp, block_bytes=block_bytes)
            self.assertEqual(sz, s["size"])
            self.assertEqual(sha, s["sha256"])
            self.assertEqual(blks, s["blocks"])
            self.assertGreater(len(blks), 1)
            orig_hashes[s["shardNo"]] = (sz, sha, blks)
            shard_paths.append(sp)

        run_cli(str(JOIN_SCRIPT), str(shard_paths[0]), str(joined_path), "--delete-shards")
        for sp in shard_paths:
            self.assertFalse(sp.exists(), f"{sp} should have been deleted by --delete-shards")
        self.assertTrue(joined_path.is_file())
        self.assertEqual(joined_path.stat().st_size, manifest["joinedBytes"])

        run_cli(
            str(MUX_SCRIPT),
            "--record-joined", str(joined_path),
            "--manifest", str(manifest_path),
        )
        manifest_after = json.loads(manifest_path.read_text(encoding="utf-8"))
        j_sz, j_sha, j_blks = mux.hash_file_blocks(joined_path, block_bytes=block_bytes)
        self.assertEqual(manifest_after["joinedBytes"], j_sz)
        self.assertEqual(manifest_after["joined"]["size"], j_sz)
        self.assertEqual(manifest_after["joined"]["sha256"], j_sha)
        self.assertEqual(manifest_after["joined"]["blocks"], j_blks)

        joined_parsed = mux.read_gguf_file(joined_path)
        self.assertEqual(len(joined_parsed["tensors"]), 1149)
        self.assertEqual(joined_parsed["kv_meta"]["ergo.calibration.sha256"], fx_data["calib"])
        self.assertEqual(joined_parsed["kv_meta"]["ergo.expert_preload_order"]["len"], 4)
        for sk in mux.SPLIT_KEYS:
            self.assertNotIn(sk, joined_parsed["kv_meta"])
        with open(joined_path, "rb") as jfp:
            for t in joined_parsed["tensors"]:
                want_qtype, want_bytes = fx_data["expected_payloads"][t["name"]]
                self.assertEqual(t["type"], want_qtype, t["name"])
                self.assertEqual(t["offset"] % 16384, 0, t["name"])
                jfp.seek(joined_parsed["data_start"] + t["offset"])
                self.assertEqual(jfp.read(t["bytes"]), want_bytes, t["name"])

        for shard_no in range(1, 11):
            emitted_path = reemit_dir / f"Ergo-IQ2_XXS-MXFP4-DenseQ8-{shard_no:05d}-of-00010.gguf"
            run_cli(
                str(MUX_SCRIPT),
                "--emit-shard", str(shard_no),
                "--joined", str(joined_path),
                "--out", str(emitted_path),
                "--manifest", str(manifest_path),
                "--skip-space-check",
            )
            self.assertTrue(emitted_path.is_file())
            e_sz, e_sha, e_blks = mux.hash_file_blocks(emitted_path, block_bytes=block_bytes)
            self.assertEqual((e_sz, e_sha, e_blks), orig_hashes[shard_no], f"shard {shard_no} mismatch")

        corrupt_joined = self.root / "corrupt.gguf"
        corrupt_bytes = bytearray(joined_path.read_bytes())
        last_tensor = joined_parsed["tensors"][-1]
        corrupt_bytes[joined_parsed["data_start"] + last_tensor["offset"] + 17] ^= 0xFF
        corrupt_joined.write_bytes(corrupt_bytes)
        bad_out = reemit_dir / "bad-shard-10.gguf"
        err = run_cli(
            str(MUX_SCRIPT),
            "--emit-shard", "10",
            "--joined", str(corrupt_joined),
            "--out", str(bad_out),
            "--manifest", str(manifest_path),
            "--skip-space-check",
            ok=False,
        )
        self.assertIn("sha256", err)
        self.assertFalse(bad_out.exists())
        self.assertFalse(bad_out.with_name(bad_out.name + ".partial").exists())

    def test_integrated_join_delete_shards_and_auth_redirect_isolation(self):
        fx_data = build_synthetic_ergo_fixture(self.root, n_layers=10, n_dense=1, alignment=16384)
        out_dir = self.root / "mux_out"
        joined_path = self.root / "Ergo-Fresh-Joined.gguf"
        dummy_auth_val = "unit-test-bearer-1"

        with RangeFileServer(fx_data["donor_dir"]) as cdn_srv:
            cdn_url_alt_host = f"http://localhost:{cdn_srv.port}"
            with RangeFileServer(fx_data["donor_dir"], redirect_target=cdn_url_alt_host) as hf_srv:
                env = dict(os.environ, HF_TOKEN=dummy_auth_val)
                out = run_cli(
                    str(MUX_SCRIPT),
                    "--base", str(fx_data["base_path"]),
                    "--out-dir", str(out_dir),
                    "--donor-base-url", hf_srv.base_url,
                    "--donor-shard-start", str(fx_data["donor_shard_start"]),
                    "--donor-shard-end", str(fx_data["donor_shard_end"]),
                    "--donor-shard-count", str(fx_data["donor_shard_count"]),
                    "--experts-per-shard", "1",
                    "--block-bytes", "131072",
                    "--join", str(joined_path),
                    "--delete-shards",
                    "--skip-space-check",
                    env=env,
                )
                self.assertNotIn(dummy_auth_val, out)
                self.assertTrue(hf_srv.requests)
                self.assertTrue(cdn_srv.requests)
                for req in hf_srv.requests:
                    self.assertEqual(req["auth"], f"Bearer {dummy_auth_val}")
                for req in cdn_srv.requests:
                    self.assertIsNone(req["auth"])

        self.assertTrue(joined_path.is_file())
        manifest_text = (out_dir / "shards-manifest.json").read_text(encoding="utf-8")
        self.assertNotIn(dummy_auth_val, manifest_text)
        manifest = json.loads(manifest_text)
        self.assertEqual(manifest["splitCount"], 10)
        self.assertIsNotNone(manifest["joined"])
        self.assertEqual(manifest["joined"]["size"], joined_path.stat().st_size)
        for s in manifest["shards"]:
            self.assertFalse((out_dir / s["remote"]).exists())

    def test_http_retry_midstream_drop_and_partial_resume(self):
        fx_data = build_synthetic_ergo_fixture(self.root, n_layers=10, n_dense=1, alignment=16384)
        ref_dir = self.root / "ref"
        res_dir = self.root / "resume"

        with RangeFileServer(fx_data["donor_dir"]) as srv:
            run_cli(
                str(MUX_SCRIPT),
                "--base", str(fx_data["base_path"]),
                "--out-dir", str(ref_dir),
                "--donor-base-url", srv.base_url,
                "--donor-shard-start", str(fx_data["donor_shard_start"]),
                "--donor-shard-end", str(fx_data["donor_shard_end"]),
                "--donor-shard-count", str(fx_data["donor_shard_count"]),
                "--experts-per-shard", "3",
                "--block-bytes", "65536",
                "--skip-space-check",
            )
        ref_manifest = json.loads((ref_dir / "shards-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(ref_manifest["splitCount"], 4)

        res_dir.mkdir(parents=True)
        shard1_name = ref_manifest["shards"][0]["remote"]
        (res_dir / shard1_name).write_bytes((ref_dir / shard1_name).read_bytes())

        shard2_meta = ref_manifest["shards"][1]
        shard2_name = shard2_meta["remote"]
        shard2_bytes = (ref_dir / shard2_name).read_bytes()
        base = mux.read_gguf_file(fx_data["base_path"])
        meta = mux.validate_ergo_base(base)
        with RangeFileServer(fx_data["donor_dir"]) as srv:
            donor_downs, _ = mux.inspect_donor_shards(
                srv.base_url, "Ergo-MXFP4",
                fx_data["donor_shard_start"], fx_data["donor_shard_end"], fx_data["donor_shard_count"],
                meta,
            )
        plan = mux.build_mux_plan(base, meta, donor_downs, experts_per_shard=3, alignment=16384)
        s2 = plan["shards"][1]
        done_t = 3
        done_in_t = 512
        committed_pos = s2["data_start"] + s2["tensors"][done_t]["local_offset"] + done_in_t
        (res_dir / (shard2_name + ".partial")).write_bytes(shard2_bytes[:committed_pos] + b"\xde\xad" * 30)
        sidecar = {
            "plan": mux._shard_plan_signature(s2, plan["split_count"]),
            "doneTensors": done_t,
            "doneBytesInTensor": done_in_t,
        }
        (res_dir / (shard2_name + ".partial.json")).write_text(json.dumps(sidecar), encoding="utf-8")

        fail_503 = {"Ergo-MXFP4-00003-of-00004.gguf"}
        drop_once = {"Ergo-MXFP4-00003-of-00004.gguf", "Ergo-MXFP4-00004-of-00004.gguf"}
        with RangeFileServer(fx_data["donor_dir"], fail_503_once=fail_503, drop_once_ranges=drop_once) as srv:
            with mock.patch.object(mux, "_SLEEP_FN", lambda _s: None):
                args = mux.build_arg_parser().parse_args([
                    "--base", str(fx_data["base_path"]),
                    "--out-dir", str(res_dir),
                    "--donor-base-url", srv.base_url,
                    "--donor-shard-start", str(fx_data["donor_shard_start"]),
                    "--donor-shard-end", str(fx_data["donor_shard_end"]),
                    "--donor-shard-count", str(fx_data["donor_shard_count"]),
                    "--experts-per-shard", "3",
                    "--block-bytes", "65536",
                    "--checkpoint-mib", "1",
                    "--skip-space-check",
                ])
                res_doc = mux.run_mux(args)
            self.assertEqual(len(srv.fail_503_once), 0)
            self.assertEqual(len(srv.drop_once_ranges), 0)

        self.assertEqual(
            [(s["shardNo"], s["size"], s["sha256"], s["blocks"]) for s in res_doc["shards"]],
            [(s["shardNo"], s["size"], s["sha256"], s["blocks"]) for s in ref_manifest["shards"]],
        )
        self.assertFalse((res_dir / (shard2_name + ".partial")).exists())
        self.assertFalse((res_dir / (shard2_name + ".partial.json")).exists())

    def test_rejects_bf16_dense_base_and_bad_donor_qtype(self):
        bf16_root = self.root / "bf16_base"
        bf16_root.mkdir()
        fx_bf16 = build_synthetic_ergo_fixture(bf16_root, n_layers=4, n_dense=1, alignment=16384, dense_qtype=mux.QTYPE_BF16)
        with RangeFileServer(fx_bf16["donor_dir"]) as srv:
            err = run_cli(
                str(MUX_SCRIPT),
                "--base", str(fx_bf16["base_path"]),
                "--donor-base-url", srv.base_url,
                "--donor-shard-start", str(fx_bf16["donor_shard_start"]),
                "--donor-shard-end", str(fx_bf16["donor_shard_end"]),
                "--donor-shard-count", str(fx_bf16["donor_shard_count"]),
                "--dry-run",
                ok=False,
            )
            self.assertIn("Q8_0 dense", err)

        good_root = self.root / "bad_donor"
        good_root.mkdir()
        fx_good = build_synthetic_ergo_fixture(good_root, n_layers=4, n_dense=1, alignment=16384)
        bad_shard = fx_good["donor_paths"][0]
        skvs = [("general.alignment", fx.U32, 16384), ("split.no", fx.U32, 2), ("split.count", fx.U32, 3)]
        bad_payload = det_bytes("bad_q2k", mux.calc_tensor_bytes(mux.QTYPE_Q2_K, [64, 64, 2], "blk.1.ffn_down_exps.weight"))
        write_gguf_raw(bad_shard, skvs, [("blk.1.ffn_down_exps.weight", [64, 64, 2], mux.QTYPE_Q2_K, bad_payload)], 16384)
        with RangeFileServer(fx_good["donor_dir"]) as srv:
            err = run_cli(
                str(MUX_SCRIPT),
                "--base", str(fx_good["base_path"]),
                "--donor-base-url", srv.base_url,
                "--donor-shard-start", str(fx_good["donor_shard_start"]),
                "--donor-shard-end", str(fx_good["donor_shard_end"]),
                "--donor-shard-count", str(fx_good["donor_shard_count"]),
                "--dry-run",
                ok=False,
            )
            self.assertIn("MXFP4", err)

    def test_token_resolution_fallback_order_and_recipe_dry_run(self):
        fake_home = self.root / "fake_home"
        jucee_dir = fake_home / ".jucee"
        jucee_dir.mkdir(parents=True)
        (jucee_dir / "hf_token").write_text("tok_from_jucee\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {}, clear=False), mock.patch.object(Path, "home", return_value=fake_home):
            os.environ.pop("HF_TOKEN", None)
            self.assertEqual(mux.resolve_hf_token(), "tok_from_jucee")
            hf_dir = fake_home / ".cache" / "huggingface"
            hf_dir.mkdir(parents=True)
            (hf_dir / "token").write_text("tok_from_hf_cache\n", encoding="utf-8")
            self.assertEqual(mux.resolve_hf_token(), "tok_from_hf_cache")
            os.environ["HF_TOKEN"] = "tok_from_env"
            self.assertEqual(mux.resolve_hf_token(), "tok_from_env")
            self.assertEqual(mux.resolve_hf_token("tok_explicit"), "tok_explicit")

        fx_data = build_synthetic_ergo_fixture(self.root / "recipe_fx", n_layers=4, n_dense=1, alignment=16384)
        with RangeFileServer(fx_data["donor_dir"]) as srv:
            env = dict(
                os.environ,
                BASE=str(fx_data["base_path"]),
                OUT_DIR=str(self.root / "recipe_out"),
            )
            p = subprocess.run(
                [
                    "sh", str(RECIPE_SCRIPT),
                    "--donor-base-url", srv.base_url,
                    "--donor-shard-start", str(fx_data["donor_shard_start"]),
                    "--donor-shard-end", str(fx_data["donor_shard_end"]),
                    "--donor-shard-count", str(fx_data["donor_shard_count"]),
                    "--experts-per-shard", "1",
                    "--dry-run",
                ],
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("Dry-run OK:", p.stdout)


if __name__ == "__main__":
    unittest.main()
