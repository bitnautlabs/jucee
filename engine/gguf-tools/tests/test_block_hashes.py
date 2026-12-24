#!/usr/bin/env python3
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

TESTS_DIR = Path(__file__).resolve().parent
TOOLS_DIR = TESTS_DIR.parent
DS4_DIR = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(TESTS_DIR))
import generate_block_hashes as gbh
import gguf_fixture as fx
import gguf_header as gh

RANGE_RE = re.compile(r"^bytes=(\d+)-(\d*)$")


def build_c_joiner(out_dir):
    src = TOOLS_DIR / "gguf_join_split.c"
    bin_path = Path(out_dir) / "jucee-gguf-join"
    subprocess.run(
        ["cc", "-O2", "-std=c11", "-o", str(bin_path), str(src)],
        check=True,
        capture_output=True,
        text=True,
    )
    return bin_path


def write_fake_download_script(path, target_id, repo, output_name, artifact_map):
    cases = []
    for remote, (sz, sha) in artifact_map.items():
        cases.append(
            f'    "{remote}")\n'
            f'      expected_bytes={sz}\n'
            f'      expected_sha={sha}\n'
            f'      ;;'
        )
    body = (
        '#!/bin/sh\n'
        'if [ "$1" = "--list-tsv" ]; then\n'
        f'  printf "{target_id}\\tDemo\\t1 KB\\t{repo}\\t{output_name}\\t\\t1\\n"\n'
        '  exit 0\n'
        'fi\n'
        'artifact_identity() {\n'
        '  case "$1" in\n'
        + "\n".join(cases) + "\n"
        '    *) return 1 ;;\n'
        '  esac\n'
        '}\n'
    )
    Path(path).write_text(body, encoding="utf-8")


class MockHFServer:
    def __init__(self, routes, redirect_to=None, fail_once=None, truncate_once=None,
                 ignore_range_paths=None, extra_byte_paths=None):
        self.routes = dict(routes)
        self.redirect_to = redirect_to
        self.fail_once = dict(fail_once or {})
        self.truncate_once = dict(truncate_once or {})
        self.ignore_range_paths = set(ignore_range_paths or ())
        self.extra_byte_paths = set(extra_byte_paths or ())
        self.requests = []
        self.bytes_served = 0
        self.lock = threading.Lock()
        self.httpd = None
        self.thread = None

    def __enter__(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                auth = self.headers.get("Authorization")
                rng = self.headers.get("Range")
                with parent.lock:
                    parent.requests.append({
                        "path": self.path,
                        "auth": auth,
                        "range": rng,
                    })
                    if parent.redirect_to is not None:
                        target = parent.redirect_to + self.path
                        self.send_response(302)
                        self.send_header("Location", target)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    if self.path in parent.fail_once:
                        code = parent.fail_once.pop(self.path)
                        self.send_response(code)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    data = parent.routes.get(self.path)
                    trunc = parent.truncate_once.pop(self.path, None) if data is not None else None
                    ignore_range = self.path in parent.ignore_range_paths
                    extra_byte = self.path in parent.extra_byte_paths

                if data is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                total = len(data)
                if rng and not ignore_range:
                    m = RANGE_RE.match(rng.strip())
                    if not m:
                        self.send_response(416)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else total - 1
                    if start >= total or end < start:
                        self.send_response(416)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    end = min(end, total - 1)
                    body = data[start:end + 1]
                    if extra_byte:
                        body = body + b"Z"
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {start}-{end}/*")
                        self.send_header("Connection", "close")
                        self.end_headers()
                    else:
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                        self.send_header("Content-Length", str(end - start + 1))
                        self.send_header("Connection", "close")
                        self.end_headers()
                else:
                    body = data + (b"Z" if extra_byte else b"")
                    self.send_response(200)
                    if not extra_byte:
                        self.send_header("Content-Length", str(len(data)))
                    self.send_header("Connection", "close")
                    self.end_headers()

                if trunc is not None:
                    send_bytes = body[:trunc]
                else:
                    send_bytes = body
                with parent.lock:
                    parent.bytes_served += len(send_bytes)
                self.wfile.write(send_bytes)
                self.wfile.flush()
                self.close_connection = True

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(
            target=self.httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self.thread.start()
        return self

    @property
    def base_url(self):
        host, port = self.httpd.server_address
        return f"http://{host}:{port}"

    def __exit__(self, exc_type, exc, tb):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5)


class BlockHashesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._joiner_tmp = tempfile.TemporaryDirectory()
        cls.c_joiner = build_c_joiner(cls._joiner_tmp.name)
        cls._orig_retry_sleep = gbh._retry_sleep
        gbh._retry_sleep = lambda attempt: None

    @classmethod
    def tearDownClass(cls):
        gbh._retry_sleep = cls._orig_retry_sleep
        cls._joiner_tmp.cleanup()

    def test_repo_manifest_is_valid(self):
        errs = gbh.verify_manifest(DS4_DIR / "block_hashes.json", DS4_DIR / "download_model.sh")
        self.assertEqual(errs, [])

    def test_fixture_single_and_sharded(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            single = root / "single.gguf"
            payload = bytes((i * 31) & 0xFF for i in range(150000))
            single.write_bytes(payload)
            rev = "a" * 40
            m1 = gbh.build_fixture_manifest(
                "tiny-single", "jucee/Tiny-GGUF", rev, "single.gguf",
                65536, [single], None,
            )
            art = m1["targets"]["tiny-single"]["artifacts"][0]
            self.assertEqual(art["bytes"], len(payload))
            self.assertEqual(art["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertEqual(len(art["blocks"]), 3)
            self.assertEqual(art["blocks"][0], hashlib.sha256(payload[:65536]).hexdigest())
            self.assertEqual(art["blocks"][1], hashlib.sha256(payload[65536:131072]).hexdigest())
            self.assertEqual(art["blocks"][2], hashlib.sha256(payload[131072:]).hexdigest())

            s1 = root / "tiny-00001-of-00002.gguf"
            s2 = root / "tiny-00002-of-00002.gguf"
            fx.write_gguf(
                s1,
                [("general.architecture", fx.STR, "llama"),
                 ("split.no", fx.U16, 0), ("split.count", fx.U16, 2), ("split.tensors.count", fx.I32, 2)],
                [("t0", [16], fx.F32_T, bytes(range(64)))],
            )
            fx.write_gguf(
                s2,
                [("split.no", fx.U16, 1), ("split.count", fx.U16, 2), ("split.tensors.count", fx.I32, 2)],
                [("t1", [16], fx.F32_T, bytes(range(64, 128)))],
            )
            m2 = gbh.build_fixture_manifest(
                "tiny-split", "jucee/Tiny-GGUF", rev, "tiny.gguf",
                128, [s1, s2], None,
            )
            t2 = m2["targets"]["tiny-split"]
            self.assertEqual(len(t2["artifacts"]), 2)
            self.assertGreater(t2["joinedBytes"], 0)
            self.assertEqual(t2["joinedBytes"], gbh.compute_joined_bytes([s1, s2]))

    def test_populate_target_refuses_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f = root / "demo.gguf"
            good = b"A" * 500
            f.write_bytes(good)
            good_sha = hashlib.sha256(good).hexdigest()
            fake_script = root / "download_model.sh"
            write_fake_download_script(fake_script, "demo", "jucee/Demo", "demo.gguf", {
                "demo.gguf": (len(good), good_sha),
            })
            manifest = {
                "version": 1,
                "blockBytes": 200,
                "targets": {
                    "demo": {
                        "repo": "jucee/Demo",
                        "revision": "b" * 40,
                        "output": "demo.gguf",
                        "artifacts": [{"remote": "demo.gguf", "bytes": len(good), "sha256": good_sha, "blocks": []}],
                    }
                },
            }
            entry = gbh.populate_target(manifest, "demo", root, fake_script)
            self.assertEqual(len(entry["artifacts"][0]["blocks"]), 3)

            f.write_bytes(b"B" * 500)
            with self.assertRaises(ValueError):
                gbh.populate_target(manifest, "demo", root, fake_script)

    def test_verify_manifest_catches_bad_revision_and_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            data = json.loads((DS4_DIR / "block_hashes.json").read_text(encoding="utf-8"))
            data["targets"]["ds41f-q2"]["revision"] = "main"
            data["targets"]["ds41f-q2"]["artifacts"][0]["blocks"] = ["0" * 64]
            p.write_text(json.dumps(data), encoding="utf-8")
            errs = gbh.verify_manifest(p, DS4_DIR / "download_model.sh")
            self.assertTrue(any("40-hex" in e for e in errs))
            self.assertTrue(any("block hashes" in e for e in errs))

    def test_verify_manifest_rejects_partial_blocks_and_missing_joined_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "partial.json"
            data = json.loads((DS4_DIR / "block_hashes.json").read_text(encoding="utf-8"))
            ms = data["targets"]["muse-spark-iq2xxs"]
            ms["artifacts"][0]["blocks"] = [ms["artifacts"][0]["sha256"]]
            ms["artifacts"][1]["blocks"] = []
            p.write_text(json.dumps(data), encoding="utf-8")
            errs = gbh.verify_manifest(p, DS4_DIR / "download_model.sh")
            self.assertTrue(any("partially populated" in e for e in errs), errs)

            for a in ms["artifacts"]:
                need = (a["bytes"] + data["blockBytes"] - 1) // data["blockBytes"]
                a["blocks"] = ["0" * 64] * need
                if need == 1:
                    a["blocks"] = [a["sha256"]]
            ms.pop("joinedBytes", None)
            p.write_text(json.dumps(data), encoding="utf-8")
            errs2 = gbh.verify_manifest(p, DS4_DIR / "download_model.sh")
            self.assertTrue(any("joinedBytes" in e for e in errs2), errs2)

    def test_fixture_refuses_writing_repo_manifest_and_init_preserves_matching_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f = root / "tiny.gguf"
            f.write_bytes(b"X" * 1024)
            res = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "generate_block_hashes.py"),
                 "--fixture", "--target", "tiny", "--repo", "jucee/Tiny",
                 "--revision", "a" * 40, "--output", "tiny.gguf", "--block-bytes", "512",
                 "--files", str(f), "--out", str(DS4_DIR / "block_hashes.json")],
                capture_output=True, text=True,
            )
            self.assertNotEqual(res.returncode, 0)

            existing = json.loads((DS4_DIR / "block_hashes.json").read_text(encoding="utf-8"))
            real_blocks = list(existing["targets"]["glm53-q2"]["artifacts"][0]["blocks"])
            self.assertEqual(len(real_blocks), 90)
            rebuilt = gbh.build_base_manifest(DS4_DIR / "download_model.sh", existing)
            self.assertEqual(rebuilt["targets"]["glm53-q2"]["artifacts"][0]["blocks"], real_blocks)

            stale = json.loads(json.dumps(existing))
            stale["targets"]["glm53-q2"]["artifacts"][0]["sha256"] = "0" * 64
            rebuilt_stale = gbh.build_base_manifest(DS4_DIR / "download_model.sh", stale)
            self.assertEqual(rebuilt_stale["targets"]["glm53-q2"]["artifacts"][0]["blocks"], [])

            wiped = gbh.build_base_manifest(DS4_DIR / "download_model.sh", existing, reset=True)
            self.assertEqual(wiped["targets"]["glm53-q2"]["artifacts"][0]["blocks"], [])

    def test_virtual_joined_bytes_matches_c_joiner_binary(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            muse_dir = root / "muse"
            muse_dir.mkdir()
            muse_paths, _, _, _ = fx.muse_split(str(muse_dir))
            muse_joined = root / "muse-joined.gguf"
            subprocess.run(
                [str(self.c_joiner), muse_paths[0], str(muse_joined)],
                check=True, capture_output=True, text=True,
            )
            headers = [
                gbh.parse_gguf_shard_header_from_file(p, capture_kept_kv=(i == 0))
                for i, p in enumerate(muse_paths)
            ]
            layout = gbh.compute_virtual_joined_layout(headers)
            self.assertEqual(layout["total"], muse_joined.stat().st_size)
            self.assertEqual(layout["data_start"], gh.parse(str(muse_joined))["data_start"])
            self.assertEqual(gbh.compute_joined_bytes(muse_paths), muse_joined.stat().st_size)

            custom_dir = root / "custom"
            custom_dir.mkdir()
            c1 = custom_dir / "custom-00001-of-00003.gguf"
            c2 = custom_dir / "custom-00002-of-00003.gguf"
            c3 = custom_dir / "custom-00003-of-00003.gguf"
            fx.write_gguf(
                c1,
                [("general.architecture", fx.STR, "llama"),
                 ("general.alignment", fx.U32, 4096),
                 ("split.no", fx.U16, 0), ("split.count", fx.U16, 3), ("split.tensors.count", fx.I32, 3)],
                [("blk.0.w", [17], fx.F32_T, bytes((i * 7) & 0xFF for i in range(68)))],
                alignment=4096,
            )
            fx.write_gguf(
                c2,
                [("general.alignment", fx.U32, 4096),
                 ("split.no", fx.U16, 1), ("split.count", fx.U16, 3), ("split.tensors.count", fx.I32, 3)],
                [("blk.1.w", [32], fx.Q8_0, bytes((i * 13) & 0xFF for i in range(34)))],
                alignment=4096,
            )
            with open(c2, "ab") as fp:
                fp.write(b"\x00" * 19)
            fx.write_gguf(
                c3,
                [("general.alignment", fx.U32, 4096),
                 ("split.no", fx.U16, 2), ("split.count", fx.U16, 3), ("split.tensors.count", fx.I32, 3)],
                [("blk.2.w", [13], fx.F16_T, bytes((i * 19) & 0xFF for i in range(26)))],
                alignment=4096,
            )
            custom_joined = root / "custom-joined.gguf"
            subprocess.run(
                [str(self.c_joiner), str(c1), str(custom_joined)],
                check=True, capture_output=True, text=True,
            )
            self.assertEqual(gbh.compute_joined_bytes([c1, c2, c3]), custom_joined.stat().st_size)

            unpadded_dir = root / "unpadded"
            unpadded_dir.mkdir()
            u1 = unpadded_dir / "unpad-00001-of-00002.gguf"
            u2 = unpadded_dir / "unpad-00002-of-00002.gguf"
            kvs_u1 = [
                ("general.architecture", fx.STR, "llama"),
                ("general.name", fx.STR, "oddlen"),
                ("split.no", fx.U16, 0),
                ("split.count", fx.U16, 2),
                ("split.tensors.count", fx.I32, 1),
            ]
            raw_u1 = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs_u1)) + fx.kv_bytes(kvs_u1)
            self.assertNotEqual(len(raw_u1) % 32, 0)
            u1.write_bytes(raw_u1)
            fx.write_gguf(
                u2,
                [("split.no", fx.U16, 1), ("split.count", fx.U16, 2), ("split.tensors.count", fx.I32, 1)],
                [("w0", [16], fx.F32_T, bytes(range(64)))],
                alignment=32,
            )
            unpadded_joined = root / "unpadded-joined.gguf"
            subprocess.run(
                [str(self.c_joiner), str(u1), str(unpadded_joined)],
                check=True, capture_output=True, text=True,
            )
            self.assertEqual(gbh.compute_joined_bytes([u1, u2]), unpadded_joined.stat().st_size)

    def test_streaming_hf_single_and_sharded_with_redirect_and_retries(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rev = "1" * 40
            repo = "jucee/Stream-Test"

            single_data = bytes((i * 29 + 7) & 0xFF for i in range(2500))
            single_sha = hashlib.sha256(single_data).hexdigest()
            single_path = root / "single.gguf"
            single_path.write_bytes(single_data)

            split_dir = root / "split"
            split_dir.mkdir()
            shard_paths, _, _, _ = fx.muse_split(str(split_dir))
            joined_c = root / "muse-c.gguf"
            subprocess.run(
                [str(self.c_joiner), shard_paths[0], str(joined_c)],
                check=True, capture_output=True, text=True,
            )

            shard_remotes = []
            artifact_map = {"single.gguf": (len(single_data), single_sha)}
            cdn_routes = {f"/{repo}/resolve/{rev}/single.gguf": single_data}
            for sp in shard_paths:
                p = Path(sp)
                remote = f"UD-IQ2_XXS/{p.name}"
                raw = p.read_bytes()
                shard_remotes.append((remote, len(raw), hashlib.sha256(raw).hexdigest()))
                artifact_map[remote] = (len(raw), hashlib.sha256(raw).hexdigest())
                cdn_routes[f"/{repo}/resolve/{rev}/{remote}"] = raw

            fake_script = root / "download_model.sh"
            write_fake_download_script(fake_script, "split-demo", repo, "muse.gguf", artifact_map)

            preserved_blocks = ["f" * 64] * 3
            manifest = {
                "version": 1,
                "blockBytes": 512,
                "targets": {
                    "glm53-q2": {
                        "repo": "jucee/GLM-5.3-Flash-GGUF",
                        "revision": "2" * 40,
                        "output": "GLM-5.3-Flash-Q2.gguf",
                        "artifacts": [{
                            "remote": "GLM-5.3-Flash-Q2.gguf",
                            "bytes": 1500,
                            "sha256": "e" * 64,
                            "blocks": list(preserved_blocks),
                        }],
                    },
                    "single-demo": {
                        "repo": repo,
                        "revision": rev,
                        "output": "single.gguf",
                        "artifacts": [{
                            "remote": "single.gguf",
                            "bytes": len(single_data),
                            "sha256": single_sha,
                            "blocks": [],
                        }],
                    },
                    "split-demo": {
                        "repo": repo,
                        "revision": rev,
                        "output": "muse.gguf",
                        "artifacts": [
                            {"remote": rem, "bytes": sz, "sha256": sha, "blocks": []}
                            for rem, sz, sha in shard_remotes
                        ],
                    },
                },
            }

            s0_url_path = f"/{repo}/resolve/{rev}/{shard_remotes[0][0]}"
            s1_url_path = f"/{repo}/resolve/{rev}/{shard_remotes[1][0]}"
            single_url_path = f"/{repo}/resolve/{rev}/single.gguf"

            with MockHFServer(
                cdn_routes,
                fail_once={single_url_path: 503},
                truncate_once={single_url_path: 700, s0_url_path: 600, s1_url_path: 300},
            ) as cdn, MockHFServer({}, redirect_to=cdn.base_url) as hub:
                gbh.populate_target_from_hf(
                    manifest, "single-demo", fake_script,
                    hf_base_url=hub.base_url,
                    token="secret-test-token",
                    max_retries=5,
                )
                gbh.populate_target_from_hf(
                    manifest, "split-demo", fake_script,
                    hf_base_url=hub.base_url,
                    token="secret-test-token",
                    max_retries=5,
                )
                self.assertTrue(any(r["auth"] == "Bearer secret-test-token" for r in hub.requests))
                self.assertTrue(all(r["auth"] is None for r in cdn.requests))

            self.assertEqual(
                manifest["targets"]["glm53-q2"]["artifacts"][0]["blocks"],
                preserved_blocks,
            )

            _, _, expected_single_blocks = gbh.hash_file_blocks(single_path, 512)
            self.assertEqual(
                manifest["targets"]["single-demo"]["artifacts"][0]["blocks"],
                expected_single_blocks,
            )

            self.assertEqual(manifest["targets"]["split-demo"]["joinedBytes"], joined_c.stat().st_size)
            for art, sp in zip(manifest["targets"]["split-demo"]["artifacts"], shard_paths):
                _, _, exp_blocks = gbh.hash_file_blocks(sp, 512)
                self.assertEqual(art["blocks"], exp_blocks)

    def test_streaming_hf_refuses_bad_sha_size_overflow_and_downgrade(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rev = "3" * 40
            repo = "jucee/Bad-Test"
            good = b"A" * 1200
            good_sha = hashlib.sha256(good).hexdigest()
            tampered = b"A" * 600 + b"B" + b"A" * 599
            fake_script = root / "download_model.sh"
            write_fake_download_script(fake_script, "bad-demo", repo, "bad.gguf", {
                "bad.gguf": (len(good), good_sha),
            })

            def make_manifest(revision=rev):
                return {
                    "version": 1,
                    "blockBytes": 512,
                    "targets": {
                        "keep": {
                            "repo": repo,
                            "revision": rev,
                            "output": "keep.gguf",
                            "artifacts": [{"remote": "keep.gguf", "bytes": 100, "sha256": "a" * 64, "blocks": ["a" * 64]}],
                        },
                        "bad-demo": {
                            "repo": repo,
                            "revision": revision,
                            "output": "bad.gguf",
                            "artifacts": [{"remote": "bad.gguf", "bytes": len(good), "sha256": good_sha, "blocks": []}],
                        },
                    },
                }

            url_path = f"/{repo}/resolve/{rev}/bad.gguf"

            with MockHFServer({url_path: tampered}) as srv:
                m = make_manifest()
                with self.assertRaises(ValueError):
                    gbh.populate_target_from_hf(m, "bad-demo", fake_script, hf_base_url=srv.base_url)
                self.assertEqual(m["targets"]["bad-demo"]["artifacts"][0]["blocks"], [])
                self.assertEqual(m["targets"]["keep"]["artifacts"][0]["blocks"], ["a" * 64])

            with MockHFServer({url_path: good[:-10]}) as srv:
                m = make_manifest()
                with self.assertRaises(ValueError):
                    gbh.populate_target_from_hf(m, "bad-demo", fake_script, hf_base_url=srv.base_url)

            with MockHFServer({url_path: good}, extra_byte_paths={url_path}) as srv:
                m = make_manifest()
                with self.assertRaises(ValueError):
                    gbh.populate_target_from_hf(m, "bad-demo", fake_script, hf_base_url=srv.base_url)

            with MockHFServer({url_path: good}, truncate_once={url_path: 700}, ignore_range_paths={url_path}) as srv:
                m = make_manifest()
                with self.assertRaises(ValueError):
                    gbh.populate_target_from_hf(m, "bad-demo", fake_script, hf_base_url=srv.base_url, max_retries=2)

            m_bad_rev = make_manifest(revision="main")
            with self.assertRaises(ValueError):
                gbh.populate_target_from_hf(m_bad_rev, "bad-demo", fake_script, hf_base_url="http://127.0.0.1:1")

            handler = gbh.SafeAuthRedirectHandler()
            req = urllib.request.Request("https://huggingface.co/a/b", headers={"Authorization": "Bearer secret"})
            with self.assertRaises(gbh.UnsafeRedirectError):
                handler.redirect_request(req, None, 302, "Found", {}, "http://cdn.example.com/a/b")
            req_http = urllib.request.Request("http://127.0.0.1:1/a/b")
            with self.assertRaises(gbh.UnsafeRedirectError):
                handler.redirect_request(req_http, None, 302, "Found", {}, "file:///etc/passwd")

            with MockHFServer({}, redirect_to="ftp://127.0.0.1") as srv:
                with self.assertRaises(gbh.UnsafeRedirectError):
                    gbh.fetch_hf_range(f"{srv.base_url}/x", 0, 10, max_retries=5)
                self.assertEqual(len(srv.requests), 1)
                with self.assertRaises(gbh.UnsafeRedirectError):
                    gbh.stream_hf_artifact_blocks(
                        f"{srv.base_url}/x", len(good), good_sha, 512, max_retries=5,
                    )
                self.assertEqual(len(srv.requests), 2)

            with MockHFServer({url_path: good}, ignore_range_paths={url_path}) as srv:
                with self.assertRaises(ValueError):
                    gbh.fetch_hf_range(f"{srv.base_url}{url_path}", 0, 99, expected_total=len(good) + 1)

            with MockHFServer({url_path: good}) as srv:
                def broken_progress(done_b, total_b, n_blks):
                    raise BrokenPipeError("stderr closed")

                with self.assertRaises(BrokenPipeError):
                    gbh.stream_hf_artifact_blocks(
                        f"{srv.base_url}{url_path}", len(good), good_sha, 512,
                        max_retries=5, progress=broken_progress,
                    )
                self.assertEqual(len(srv.requests), 1)

    def test_streaming_hf_state_file_resumes_without_redownloading_shards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rev = "4" * 40
            repo = "jucee/Resume-Test"
            split_dir = root / "split"
            split_dir.mkdir()
            shard_paths, _, _, _ = fx.muse_split(str(split_dir))
            joined_c = root / "resume-c.gguf"
            subprocess.run(
                [str(self.c_joiner), shard_paths[0], str(joined_c)],
                check=True, capture_output=True, text=True,
            )

            routes = {}
            artifact_map = {}
            arts = []
            for sp in shard_paths:
                p = Path(sp)
                raw = p.read_bytes()
                sha = hashlib.sha256(raw).hexdigest()
                routes[f"/{repo}/resolve/{rev}/{p.name}"] = raw
                artifact_map[p.name] = (len(raw), sha)
                arts.append({"remote": p.name, "bytes": len(raw), "sha256": sha, "blocks": []})

            fake_script = root / "download_model.sh"
            write_fake_download_script(fake_script, "resume-demo", repo, "resume.gguf", artifact_map)
            state_file = root / "state.json"
            manifest = {
                "version": 1,
                "blockBytes": 1024,
                "targets": {
                    "resume-demo": {
                        "repo": repo,
                        "revision": rev,
                        "output": "resume.gguf",
                        "artifacts": arts,
                    }
                },
            }

            missing_key = f"/{repo}/resolve/{rev}/{Path(shard_paths[2]).name}"
            partial_routes = {k: v for k, v in routes.items() if k != missing_key}
            with MockHFServer(partial_routes) as srv1:
                with self.assertRaises(urllib.error.HTTPError) as cm:
                    gbh.populate_target_from_hf(
                        manifest, "resume-demo", fake_script,
                        hf_base_url=srv1.base_url,
                        state_file=state_file,
                        max_retries=0,
                    )
                cm.exception.close()
            self.assertTrue(all(a["blocks"] == [] for a in manifest["targets"]["resume-demo"]["artifacts"]))
            self.assertTrue(state_file.is_file())

            with MockHFServer(routes) as srv2:
                gbh.populate_target_from_hf(
                    manifest, "resume-demo", fake_script,
                    hf_base_url=srv2.base_url,
                    state_file=state_file,
                    max_retries=1,
                )
                requested_paths = [r["path"] for r in srv2.requests]
                self.assertNotIn(f"/{repo}/resolve/{rev}/{Path(shard_paths[0]).name}", requested_paths)
                self.assertNotIn(f"/{repo}/resolve/{rev}/{Path(shard_paths[1]).name}", requested_paths)
                self.assertIn(missing_key, requested_paths)
                self.assertIn(f"/{repo}/resolve/{rev}/{Path(shard_paths[3]).name}", requested_paths)

            self.assertEqual(manifest["targets"]["resume-demo"]["joinedBytes"], joined_c.stat().st_size)
            for art, sp in zip(manifest["targets"]["resume-demo"]["artifacts"], shard_paths):
                _, _, exp_blocks = gbh.hash_file_blocks(sp, 1024)
                self.assertEqual(art["blocks"], exp_blocks)

    def test_populate_target_from_joined_matches_shards_and_refuses_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rev = "5" * 40
            repo = "jucee/Joined-Test"
            split_dir = root / "split"
            split_dir.mkdir()
            shard_paths, _, _, _ = fx.muse_split(str(split_dir))
            joined_c = root / "joined.gguf"
            subprocess.run(
                [str(self.c_joiner), shard_paths[0], str(joined_c)],
                check=True, capture_output=True, text=True,
            )

            routes = {}
            artifact_map = {}
            arts = []
            expected_blocks_by_shard = []
            for sp in shard_paths:
                p = Path(sp)
                raw = p.read_bytes()
                sha = hashlib.sha256(raw).hexdigest()
                routes[f"/{repo}/resolve/{rev}/{p.name}"] = raw
                artifact_map[p.name] = (len(raw), sha)
                arts.append({"remote": p.name, "bytes": len(raw), "sha256": sha, "blocks": []})
                _, _, exp_blks = gbh.hash_file_blocks(p, 1024)
                expected_blocks_by_shard.append(exp_blks)
                p.unlink()

            fake_script = root / "download_model.sh"
            write_fake_download_script(fake_script, "joined-demo", repo, "joined.gguf", artifact_map)
            manifest = {
                "version": 1,
                "blockBytes": 1024,
                "targets": {
                    "joined-demo": {
                        "repo": repo,
                        "revision": rev,
                        "output": "joined.gguf",
                        "artifacts": arts,
                    }
                },
            }

            with MockHFServer(routes) as srv:
                gbh.populate_target_from_joined(
                    manifest, "joined-demo", joined_c, fake_script,
                    hf_base_url=srv.base_url,
                )

            self.assertEqual(manifest["targets"]["joined-demo"]["joinedBytes"], joined_c.stat().st_size)
            for art, exp_blks in zip(manifest["targets"]["joined-demo"]["artifacts"], expected_blocks_by_shard):
                self.assertEqual(art["blocks"], exp_blks)

            tampered = bytearray(joined_c.read_bytes())
            tampered[-17] ^= 0x01
            joined_c.write_bytes(bytes(tampered))
            manifest_bad = json.loads(json.dumps(manifest))
            for a in manifest_bad["targets"]["joined-demo"]["artifacts"]:
                a["blocks"] = []
            manifest_bad["targets"]["joined-demo"].pop("joinedBytes", None)
            with MockHFServer(routes) as srv:
                with self.assertRaises(ValueError):
                    gbh.populate_target_from_joined(
                        manifest_bad, "joined-demo", joined_c, fake_script,
                        hf_base_url=srv.base_url,
                    )
            self.assertTrue(all(a["blocks"] == [] for a in manifest_bad["targets"]["joined-demo"]["artifacts"]))

    def test_cli_from_hf_and_from_joined_preserve_existing_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rev = "6" * 40
            repo = "jucee/Cli-Test"
            split_dir = root / "split"
            split_dir.mkdir()
            shard_paths, _, _, _ = fx.muse_split(str(split_dir))
            joined_c = root / "cli-joined.gguf"
            subprocess.run(
                [str(self.c_joiner), shard_paths[0], str(joined_c)],
                check=True, capture_output=True, text=True,
            )

            routes = {}
            artifact_map = {}
            arts = []
            for sp in shard_paths:
                p = Path(sp)
                raw = p.read_bytes()
                sha = hashlib.sha256(raw).hexdigest()
                routes[f"/{repo}/resolve/{rev}/{p.name}"] = raw
                artifact_map[p.name] = (len(raw), sha)
                arts.append({"remote": p.name, "bytes": len(raw), "sha256": sha, "blocks": []})

            fake_script = root / "download_model.sh"
            write_fake_download_script(fake_script, "cli-split", repo, "cli.gguf", artifact_map)
            keep_blocks = ["a" * 64, "b" * 64]
            manifest_path = root / "block_hashes.json"
            base_doc = {
                "version": 1,
                "blockBytes": 2048,
                "targets": {
                    "glm53-q2": {
                        "repo": "jucee/GLM-5.3-Flash-GGUF",
                        "revision": "7" * 40,
                        "output": "GLM-5.3-Flash-Q2.gguf",
                        "artifacts": [{
                            "remote": "GLM-5.3-Flash-Q2.gguf",
                            "bytes": 3000,
                            "sha256": "c" * 64,
                            "blocks": list(keep_blocks),
                        }],
                    },
                    "cli-split": {
                        "repo": repo,
                        "revision": rev,
                        "output": "cli.gguf",
                        "artifacts": arts,
                    },
                },
            }
            manifest_path.write_text(json.dumps(base_doc, indent=2) + "\n", encoding="utf-8")

            with MockHFServer(routes) as srv:
                res = subprocess.run(
                    [sys.executable, str(TOOLS_DIR / "generate_block_hashes.py"),
                     "--script", str(fake_script),
                     "--manifest", str(manifest_path),
                     "--target", "cli-split",
                     "--from-hf",
                     "--hf-base-url", srv.base_url,
                     "--quiet",
                     "--write"],
                    capture_output=True, text=True, check=True,
                )
                self.assertEqual(res.returncode, 0)

            after_hf = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(after_hf["targets"]["glm53-q2"]["artifacts"][0]["blocks"], keep_blocks)
            self.assertEqual(after_hf["targets"]["cli-split"]["joinedBytes"], joined_c.stat().st_size)

            manifest_joined = root / "block_hashes_joined.json"
            manifest_joined.write_text(json.dumps(base_doc, indent=2) + "\n", encoding="utf-8")
            with MockHFServer(routes) as srv:
                subprocess.run(
                    [sys.executable, str(TOOLS_DIR / "generate_block_hashes.py"),
                     "--script", str(fake_script),
                     "--manifest", str(manifest_joined),
                     "--target", "cli-split",
                     "--from-joined", str(joined_c),
                     "--hf-base-url", srv.base_url,
                     "--quiet",
                     "--write"],
                    capture_output=True, text=True, check=True,
                )

            after_joined = json.loads(manifest_joined.read_text(encoding="utf-8"))
            self.assertEqual(after_joined["targets"]["glm53-q2"]["artifacts"][0]["blocks"], keep_blocks)
            self.assertEqual(after_joined["targets"]["cli-split"], after_hf["targets"]["cli-split"])


if __name__ == "__main__":
    unittest.main()
