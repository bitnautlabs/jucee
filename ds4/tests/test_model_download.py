#!/usr/bin/env python3
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-tools" / "tests"))
import gguf_fixture as fx  # noqa: E402

Q2 = "DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf"
VISION = "DeepSeek-V4.1-Flash-Vision.gguf"
DS41_DFLY2 = "DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf"
GLM53_DFLY2 = "GLM-5.3-Flash-DFly2-Q4_K.gguf"
QWEN_Q2 = "Qwen3.8-Flash-Next-Q2.gguf"
QWEN_Q4 = "Qwen3.8-Flash-Next-Q4.gguf"
ARTIFACTS = {
    QWEN_Q2: (147207127040, "b1b93fa69aca5f187b0fb813aca8f3ec1beb5cf8cf0bd38cf041b93e0b6ccac9"),
    QWEN_Q4: (177280286720, "680944460a8cbe93ba8b6d7b6107213ffb7e22320bd913000e563ca0a0f25a8a"),
    Q2: (365713686528, "5296e85ff64b42ecb62c8d0c0c54e1caa07e3df8e93112f2365ebbaed62ce93a"),
    VISION: (970555552, "cc283f032b3e8b8d78aeb5fccaa14e97b859b0c53aae3cd6bffa690ddf0e9e15"),
    DS41_DFLY2: (8089815872, "f00d475c93a5f1ca9f9e7df647c3c2d01e3d2eb488296f31fa019c908972b499"),
    GLM53_DFLY2: (5875173568, "996cd15615e832e1bd2aa647e10c3369851a5b9d45bb6916904d7e8829686673"),
}
HY4_BASE = "Hy4-flash-Q4_K_M"
HY4 = HY4_BASE + ".gguf"
HY4_Q8_BASE = "Hy4-flash-Q8_0"
HY4_Q8 = HY4_Q8_BASE + ".gguf"
HY4_DFLY2 = "Hy4-flash-DFly2-Q8_0.gguf"
MUSE_BASE = "Muse-Spark-Open-816B-A42B-UD-IQ2_XXS"
MUSE_REMOTE = "UD-IQ2_XXS/" + MUSE_BASE
MUSE = MUSE_BASE + ".gguf"
MUSE_SHARDS = [f"{MUSE_REMOTE}-{i:05d}-of-00006.gguf" for i in range(1, 7)]
ARTIFACTS.update({
    MUSE_SHARDS[0]: (13079896, "ae5088022bfeb5d38203e72e0bd84d160ad016c6d52a01ae5443775151d31ab3"),
    MUSE_SHARDS[1]: (49978142592, "c2a142d343174da9de1863c9cb0e0fac6822599a1386e22ee7f9918382eb2f4e"),
    MUSE_SHARDS[2]: (49982687168, "ed9aef6098f7a1a28ab7c06adbc9a7f828848297529e5c61bc144d10f4bc6b71"),
    MUSE_SHARDS[3]: (49416673632, "92dcd5cc651dc092b3e48a19ebdcbd3d6e5cba02cabf859e8c2e892fb6616e9c"),
    MUSE_SHARDS[4]: (49263704352, "a68a5629e50437c88da9a21b82313786aef712531bd3144799d055454614f6a7"),
    MUSE_SHARDS[5]: (26914281664, "d3de32896c0bafff1dd438389b5d488216d971cd31ebb811aa6d640857e7b42c"),
})

MX_BASE = "DeepSeek-V4.1-Flash-1017-MXFP4-experts"
MX = MX_BASE + ".gguf"
MX_SHARDS = [f"{MX_BASE}-{i:05d}-of-00009.gguf" for i in range(1, 10)]
ARTIFACTS.update({
    MX_SHARDS[0]: (49353784544, "636918b09de6253bf41af29f06aac3ceeda220e46379d8a2058ef92c4e433ed8"),
    MX_SHARDS[1]: (49412635712, "b26d3fc1e6ae1be6c52665542f3c1fee6a33791478f26e6cd90b5a75940a9f96"),
    MX_SHARDS[2]: (49582960352, "20c7fe7adb0578336d8a5e5f9eed521aeb88e8c119ba46e0916cdaab28931c80"),
    MX_SHARDS[3]: (49418206432, "67592ba15870c4292a615666adcc2736b53cc345b2cccb1c36710a0a6caf15b4"),
    MX_SHARDS[4]: (49412829632, "ecd04e0aa71bfab8cfe79ea7fef7f35b6be0b6772455139e2081d6ce1dcc18ed"),
    MX_SHARDS[5]: (49257603776, "88214e0cc80fbae578b80c114527e6ce725199684e0b6849475c7d00b3d0f54c"),
    MX_SHARDS[6]: (2406482112, "38939faf3e4258f3ae333f0fa1954ce89515b75ceee90d37bf4ebe5fafe285e6"),
    MX_SHARDS[7]: (101377628544, "a9d1634da2ac57459a64b10b69ddedfadda7dcde0e71ca6e55bea7c293c4a9f0"),
    MX_SHARDS[8]: (101380404256, "b9832b355288c005da6ef444d02424464dd27f6ebdefeadbec2244264eb65285"),
})

Q8_BASE = "Muse-Spark-Open-816B-A42B-Q8_0"
Q8_DIR = Q8_BASE + "-split"
Q8_SHARDS = [f"{Q8_BASE}-{i:05d}-of-00010.gguf" for i in range(1, 11)]
IMATRIX = "imatrix_unsloth.gguf"
ARTIFACTS.update({
    Q8_SHARDS[0]: (13075817, "f5d73f5091cfc885efcf98c976a4e5b611ac401a47620f71b57624ff51d9c9f0"),
    Q8_SHARDS[1]: (98230657216, "a07475b341428f341edc1e12c0215806755f93970f16335a25082ad9b422bfb9"),
    Q8_SHARDS[2]: (97674219648, "26b1e7453dbe3a7096d9c5ef4e2706e85eb24f6c6553ad0bf2be4c3aa0f509da"),
    Q8_SHARDS[3]: (98064474912, "d50a9401d98942ea10219e8e03e0f08c3ecb2cce1f3aaa23c5cc6c5db4ea8297"),
    Q8_SHARDS[4]: (98039295264, "22532f74b32c43081b16bcc2ef65df03041a1574c183f7262e3e8a42f42dabc8"),
    Q8_SHARDS[5]: (99523447872, "702124c9dc6642c061533ad38ef3e078b4ffb3fbe4b078e62a45fc60fd6d5b7d"),
    Q8_SHARDS[6]: (99888285472, "a7e78d2e9e38dcf9d80915f7d6925b09d118026adba39ea4a1b491dac4988cee"),
    Q8_SHARDS[7]: (97987574816, "8ce1282f6fcd2ed99e6e2dc6c3c12efc645722bc28e6c5e00dca5ec263e7e40d"),
    Q8_SHARDS[8]: (97987148288, "22d2058a342277869f86f59fe359cd3c4886c03d99c96ed4d5fdbc55128e7504"),
    Q8_SHARDS[9]: (84240009568, "1f386c819dea90ec04056d9115edaa6f23bd756c7dd0bf002aabed6bce095208"),
    IMATRIX: (795674144, "b0cfec2311a7455f7411a328894eedc78b72d2595bbaadfae430e7850d72376e"),
})

_MUSE_DIR = tempfile.TemporaryDirectory()
_MUSE_PATHS, MUSE_TENSORS, _, _ = fx.muse_split(_MUSE_DIR.name, base=MUSE_BASE, data_shards=5)
_Q8_PATHS, _, _, _ = fx.muse_split(_MUSE_DIR.name, base=Q8_BASE, data_shards=9)
_MX_KVS, _MX_SHAPE = fx.muse_kvs()
_MX_TENSORS = (fx.muse_outer_tensors(_MX_SHAPE)[:1]
               + [t for il in range(_MX_SHAPE["layers"]) for t in fx.muse_layer_tensors(il, _MX_SHAPE)]
               + fx.muse_outer_tensors(_MX_SHAPE)[1:])
_MX_CUTS = [round(i * len(_MX_TENSORS) / 8) for i in range(9)]
_MX_PATHS = fx.write_split(_MUSE_DIR.name, MX_BASE, _MX_KVS,
                           [_MX_TENSORS[_MX_CUTS[i]:_MX_CUTS[i + 1]] for i in range(8)])
assert len(_MX_PATHS) == 9


def payload(name):
    if name in MX_SHARDS:
        return Path(_MX_PATHS[MX_SHARDS.index(name)]).read_bytes()
    if name in MUSE_SHARDS:
        return Path(_MUSE_PATHS[MUSE_SHARDS.index(name)]).read_bytes()
    if name in Q8_SHARDS:
        return Path(_Q8_PATHS[Q8_SHARDS.index(name)]).read_bytes()
    return (name + "\n").encode()


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve() / "source tree"
        self.root.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.out = self.root / "gguf files"
        self.script = self.root / "download_model.sh"
        text = (ROOT / "download_model.sh").read_text()
        for name, (size, sha) in ARTIFACTS.items():
            data = payload(name)
            self.assertIn("expected_bytes=" + str(size), text)
            self.assertIn("expected_sha=" + sha, text)
            text = text.replace("expected_bytes=" + str(size), "expected_bytes=" + str(len(data)))
            text = text.replace("expected_sha=" + sha, "expected_sha=" + hashlib.sha256(data).hexdigest())
        self.script.write_text(text)
        hf = self.bin / "hf"
        hf.write_text("""#!/usr/bin/env python3
import os
from pathlib import Path
import sys
args = sys.argv[1:]
if args == ['--version']:
    sys.exit(0)
assert args[0] == 'download'
assert '--token' not in args, args
if os.environ.get('HF_TOKEN_LOG'):
    Path(os.environ['HF_TOKEN_LOG']).write_text(os.environ.get('HF_TOKEN', ''))
assert args[1] == ('jucee/Qwen3.8-Flash-Next-GGUF' if args[2].startswith('Qwen')
                   else 'jucee/GLM-5.3-Flash-DFly2' if args[2].startswith('GLM-5.3-Flash-DFly2')
                   else 'jucee/Muse-Spark-Open-GGUF' if args[2].startswith('UD-IQ2_XXS/')
                   else 'unsloth/Muse-Spark-Open-816B-A42B-GGUF' if args[2] == 'imatrix_unsloth.gguf'
                   else 'ggml-org/Muse-Spark-Open-816B-A42B-GGUF' if args[2].startswith('Muse-Spark-Open-816B-A42B-Q8_0')
                   else 'jucee/DeepSeek-V4.1-Flash-DFly2' if args[2] == 'DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf'
                   else 'jucee/DeepSeek-V4.1-Flash-GGUF'), args
if os.environ.get('FAIL_DOWNLOAD'):
    sys.exit(7)
out = Path(args[args.index('--local-dir') + 1])
(out / args[2]).parent.mkdir(parents=True, exist_ok=True)
if args[2].startswith(('UD-IQ2_XXS/', 'Muse-Spark-Open-816B-A42B-Q8_0', 'DeepSeek-V4.1-Flash-1017-MXFP4')):
    (out / args[2]).write_bytes((Path(os.environ['MUSE_REMOTE']) / Path(args[2]).name).read_bytes())
else:
    (out / args[2]).write_bytes((args[2] + '\\n').encode())
""")
        hf.chmod(0o755)
        self.env = dict(os.environ, HOME=str(self.root / "home"), HF_TOKEN="",
                        HF_HOME=str(self.root / "hf home"), HF_HUB_OFFLINE="1",
                        PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
                        DS4_HF_CMD=str(hf), DS4_GGUF_DIR=str(self.out),
                        MUSE_REMOTE=_MUSE_DIR.name)
        tools = self.root / "gguf-tools"
        tools.mkdir()
        for name in ("gguf_join_split.py", "muse_spark_validate_gguf.py", "gguf_header.py"):
            (tools / name).write_bytes((ROOT / "gguf-tools" / name).read_bytes())

    def run_download(self, target, *options, ok=True):
        proc = subprocess.Popen(["sh", str(self.script), target, *options], env=self.env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True)
        try:
            stdout, stderr = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            stdout, stderr = proc.communicate()
            self.fail("download_model.sh %s timed out\n%s%s" % (target, stdout, stderr))
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        self.assertEqual(proc.returncode == 0, ok, stdout + stderr)
        return stdout + stderr

    def test_quants_vision_and_existing(self):
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-q2"))
        link = self.root / "ds4flash.gguf"
        self.assertEqual(link.resolve(), self.out / Q2)
        self.assertIn("Already downloaded", self.run_download("ds41f-q2"))
        out = self.run_download("ds41f-mxfp4")
        self.assertEqual(out.count("Verifying SHA-256"), 9, out)
        self.assertIn("Joining 9 shards", out)
        self.assertIn("joined 9 shards", out)
        self.assertEqual(link.resolve(), self.out / MX)
        self.assertEqual(self.joined_tensors(MX), self.shard_tensors(_MX_PATHS))
        self.assertEqual({p.name for p in self.out.iterdir()}, {Q2, MX})
        self.assertIn("Already downloaded", self.run_download("ds41f-mxfp4"))
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-vision"))
        self.assertEqual(link.resolve(), self.out / MX)
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-dfly2"))
        self.assertEqual(link.resolve(), self.out / MX)
        self.assertIn("Already downloaded", self.run_download("ds41f-dfly2"))
        self.assertIn("Verifying SHA-256", self.run_download("glm53-dfly2"))
        self.assertEqual(link.resolve(), self.out / MX)
        self.assertIn("Already downloaded", self.run_download("glm53-dfly2"))

    def test_truncated_and_corrupt_artifacts(self):
        self.out.mkdir()
        for target, name in (("ds41f-q2", Q2), ("ds41f-mxfp4", MX_SHARDS[0]), ("ds41f-vision", VISION),
                             ("ds41f-dfly2", DS41_DFLY2), ("glm53-dfly2", GLM53_DFLY2),
                             ("qwen38-q2", QWEN_Q2), ("qwen38-q4k", QWEN_Q4)):
            with self.subTest(target=target):
                path = self.out / name
                path.write_bytes(b"short")
                self.assertIn("Incorrect file size", self.run_download(target, ok=False))
                self.assertFalse((self.root / "ds4flash.gguf").exists())
                path.write_bytes(b"x" * len(payload(name)))
                self.assertIn("Checksum mismatch", self.run_download(target, ok=False))
                self.assertFalse((self.root / "ds4flash.gguf").exists())

    def test_qwen_is_one_verified_file(self):
        for target, name in (("qwen38-q2", QWEN_Q2), ("qwen38-q4k", QWEN_Q4)):
            self.assertIn("Verifying SHA-256", self.run_download(target))
            self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / name)
            self.assertEqual((self.out / name).read_bytes(), payload(name))
        self.assertEqual({p.name for p in self.out.iterdir()}, {QWEN_Q2, QWEN_Q4})
        self.assertIn("Already downloaded", self.run_download("qwen38-iq2"))
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / QWEN_Q2)
        self.assertNotIn("--ple", self.run_download("--help"))

    def test_failure_does_not_replace_link(self):
        self.run_download("ds41f-q2")
        self.env["FAIL_DOWNLOAD"] = "1"
        self.run_download("ds41f-mxfp4", ok=False)
        self.run_download("ds41f-vision", ok=False)
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / Q2)

    def test_partial_requires_explicit_cleanup(self):
        self.out.mkdir()
        (self.out / (Q2 + ".part")).write_bytes(b"partial")
        self.assertIn("cannot resume", self.run_download("ds41f-q2", ok=False))
        self.assertFalse((self.root / "ds4flash.gguf").exists())

    def test_mxfp4_refuses_a_corrupt_shard_and_keeps_its_shards_without_room(self):
        self.run_download("ds41f-q2")
        link = self.root / "ds4flash.gguf"
        (self.out / MX_SHARDS[3]).write_bytes(b"x" * len(payload(MX_SHARDS[3])))
        self.assertIn("Checksum mismatch", self.run_download("ds41f-mxfp4", ok=False))
        self.assertEqual(link.resolve(), self.out / Q2)
        self.assertFalse((self.out / MX).exists())
        for name, path in zip(MX_SHARDS, _MX_PATHS):
            (self.out / name).write_bytes(Path(path).read_bytes())
        (self.bin / "sitecustomize.py").write_text(
            "import shutil\nfrom collections import namedtuple\n"
            "shutil.disk_usage = lambda _: namedtuple('usage', 'total used free')(1, 1, 0)\n")
        self.env["PYTHONPATH"] = str(self.bin)
        self.assertIn("not enough free space", self.run_download("ds41f-mxfp4", ok=False))
        self.assertEqual({p.name for p in self.out.iterdir()}, {Q2} | set(MX_SHARDS))
        self.assertEqual(link.resolve(), self.out / Q2)
        del self.env["PYTHONPATH"]
        self.env["FAIL_DOWNLOAD"] = "1"
        out = self.run_download("ds41f-mxfp4")
        self.assertNotIn("Downloading", out)
        self.assertEqual(self.joined_tensors(MX), self.shard_tensors(_MX_PATHS))
        self.assertEqual(link.resolve(), self.out / MX)

    def joined_tensors(self, name=MUSE):
        sys.path.insert(0, str(ROOT / "gguf-tools"))
        import gguf_header
        info = gguf_header.parse(str(self.out / name))
        got = {}
        with (self.out / name).open("rb") as f:
            for t in info["tensors"]:
                f.seek(info["data_start"] + t["offset"])
                got[t["name"]] = f.read(t["bytes"])
        return got

    def shard_tensors(self, paths):
        want = {}
        for path in paths:
            sys.path.insert(0, str(ROOT / "gguf-tools"))
            import gguf_header
            info = gguf_header.parse(path)
            with open(path, "rb") as f:
                for t in info["tensors"]:
                    f.seek(info["data_start"] + t["offset"])
                    want[t["name"]] = f.read(t["bytes"])
        return want

    def test_muse_spark_fetches_six_shards_and_joins_them(self):
        out = self.run_download("muse-spark-iq2xxs")
        self.assertEqual(out.count("Verifying SHA-256"), 6, out)
        self.assertIn("Joining 6 shards", out)
        self.assertIn("joined 6 shards", out)
        self.assertIn("Muse Spark, 2 layers", out)
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / MUSE)
        self.assertEqual(self.joined_tensors(), self.shard_tensors(_MUSE_PATHS))
        self.assertEqual({p.name for p in self.out.iterdir()}, {MUSE})
        self.assertIn("Already downloaded", self.run_download("muse-spark-iq2xxs"))

    def test_muse_spark_resumes_a_join_without_refetching_consumed_shards(self):
        self.out.mkdir()
        for i, path in enumerate(_MUSE_PATHS):
            (self.out / Path(path).name).write_bytes(Path(path).read_bytes())
        sys.path.insert(0, str(ROOT / "gguf-tools"))
        import gguf_header
        import gguf_join_split as j
        local = [str(self.out / Path(p).name) for p in _MUSE_PATHS]
        target = str(self.out / MUSE)
        plan = j.make_plan(local)
        with open(target + ".partial", "wb") as f:
            f.write(plan["header"])
            gguf_header.pad_to(f, plan["alignment"])
        with open(target + ".partial", "r+b") as f:
            for i in range(2):
                j.copy_block(plan, i, f)
        rec = j.plan_record(plan, local, target)
        rec["done"] = 2
        with open(target + ".partial.json", "w") as fp:
            json.dump(rec, fp)
        os.unlink(local[0])
        os.unlink(local[1])
        self.env["FAIL_DOWNLOAD"] = "1"
        out = self.run_download("muse-spark-iq2xxs")
        self.assertIn("copying block 3 of 6", out)
        self.assertNotIn("Downloading", out)
        self.assertEqual(self.joined_tensors(), self.shard_tensors(_MUSE_PATHS))
        self.assertEqual({p.name for p in self.out.iterdir()}, {MUSE})

    def test_hy4_join_preflight_uses_unconsumed_shards(self):
        self.env["DS4_HF_CMD"] = str(self.bin / "no-hf")
        self.env["DS4_PYTHON"] = sys.executable
        for target_id, base, joined in (
            ("hy4-flash-q4km", HY4_BASE, HY4),
            ("hy4-flash-q8", HY4_Q8_BASE, HY4_Q8),
        ):
            with self.subTest(target=target_id):
                if self.out.exists():
                    for p in self.out.iterdir():
                        p.unlink()
                else:
                    self.out.mkdir()
                self.assertIn(f"{base}-00001-of-00002.gguf",
                              self.run_download(target_id, "--check", ok=False))
                paths = []
                for i, data in enumerate((b"abcdefgh", b"ijklmnop")):
                    kvs = [("general.architecture", fx.STR, "hy4"), ("split.no", fx.U16, i),
                           ("split.count", fx.U16, 2), ("split.tensors.count", fx.I32, 2)]
                    path = str(self.out / f"{base}-{i + 1:05d}-of-00002.gguf")
                    paths.append(fx.write_gguf(path, kvs, [(f"weight.{i}", [2], 0, data)]))
                want = self.shard_tensors(paths)
                import gguf_header
                import gguf_join_split as j
                target = str(self.out / joined)
                plan = j.make_plan(paths)
                with open(target + ".partial", "wb") as f:
                    f.write(plan["header"])
                    gguf_header.pad_to(f, plan["alignment"])
                with open(target + ".partial", "r+b") as f:
                    j.copy_block(plan, 0, f)
                rec = j.plan_record(plan, paths, target)
                rec["done"] = 1
                (self.out / (joined + ".partial.json")).write_text(json.dumps(rec))
                os.unlink(paths[0])
                self.run_download(target_id, "--check")
                self.assertFalse((self.out / joined).exists())
                self.run_download(target_id)
                self.assertEqual(self.joined_tensors(joined), want)
                self.assertEqual({p.name for p in self.out.iterdir()}, {joined})
                self.run_download(target_id, "--check")

    def test_hy4_dfly2_checks_consumed_source_spans(self):
        sys.path.insert(0, str(ROOT / "gguf-tools"))
        try:
            import dfly2_convert as d
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
            self.skipTest("DFly2 conversion needs numpy")
        tools = self.root / "gguf-tools"
        for name in ("dfly2_convert.py", "glm53_quantize.py", "glm53_manifest.py", "gguf_bf16_to_q8_0.py"):
            (tools / name).write_bytes((ROOT / "gguf-tools" / name).read_bytes())
        snapshot = self.root / "HY4 snapshot"
        snapshot.mkdir()
        self.out.mkdir()
        self.env.update(HY4_DFLY2_SNAPSHOT_DIR=str(snapshot), DS4_PYTHON=sys.executable,
                        DS4_HF_CMD=str(self.bin / "no-hf"))
        cfg = {
            "hidden_size": 32, "num_attention_heads": 2, "q_lora_rank": 32, "kv_lora_rank": 32,
            "qk_nope_head_dim": 32, "qk_rope_head_dim": 32, "v_head_dim": 32, "vocab_size": 128,
            "rms_norm_eps": 1e-5, "num_hidden_layers": 5, "dfly_num_hidden_layers": 5,
            "dfly_mtp_fusion": "slot0", "dfly_enable_hidden_correction": True, "dfly_mask_token_id": 0,
            "dfly_target_index_layer": list(range(5)), "dfly_target_kv_layers": list(range(5)),
            "dfly_target_index_topk": 2048, "layer_types": ["deepseek_sparse_attention"] * 5,
        }
        config = snapshot / "config.json"
        config.write_text(json.dumps(cfg))
        shard = snapshot / "model-00148-of-00148.safetensors"
        gate = d.SRC + "mtp_fusion.gate"
        kv = d.SRC + "0.self_attn.kv_b_proj.weight"
        payload = bytearray()
        header = {}
        for name, (shape, _) in d.expected_tensors(cfg).items():
            start = len(payload)
            n = math.prod(shape)
            if name == gate:
                payload += struct.pack("<H", 0x3F00) + struct.pack("<H", 0x4000) * (n - 1)
            elif name == kv:
                data = bytearray(2 * n)
                for h in range(2):
                    struct.pack_into("<H", data, 2 * ((64 * h + 1) * 32 + 3), 0x3F80 + h * 0x80)
                    struct.pack_into("<H", data, 2 * ((64 * h + 34) * 32 + 4), 0x4080 + h * 0x80)
                payload += data
            elif name == d.SRC + "mtp_fusion.eh_proj.weight":
                payload += struct.pack("<H", 0x3F80) * n
            else:
                payload += bytes(2 * n)
            header[name] = {"shape": shape, "dtype": "BF16", "data_offsets": [start, len(payload)]}
        header["model.unrelated.weight"] = {"shape": [1], "dtype": "BF16",
                                            "data_offsets": [len(payload), len(payload) + 2]}

        def write_shard():
            blob = json.dumps(header).encode()
            with shard.open("wb") as f:
                f.write(struct.pack("<Q", len(blob)))
                f.write(blob)
                f.write(payload)

        gate_start = header[gate]["data_offsets"][0]
        for name, offsets in (
            (gate, [gate_start, gate_start + 2]),
            (kv, [len(payload) - 8191, len(payload) + 1]),
            (gate, header[d.SRC + "final_norm.weight"]["data_offsets"]),
        ):
            with self.subTest(name=name):
                old = header[name]["data_offsets"]
                header[name]["data_offsets"] = offsets
                write_shard()
                self.run_download("hy4-dfly2", ok=False)
                self.assertFalse((self.out / HY4_DFLY2).exists())
                self.assertFalse((self.out / (HY4_DFLY2 + ".partial")).exists())
                header[name]["data_offsets"] = old
        with self.subTest(gate="nonfinite"):
            saved = struct.unpack_from("<H", payload, gate_start)[0]
            struct.pack_into("<H", payload, gate_start, 0x7FC0)
            write_shard()
            self.run_download("hy4-dfly2", ok=False)
            self.assertFalse((self.out / HY4_DFLY2).exists())
            struct.pack_into("<H", payload, gate_start, saved)
        write_shard()
        self.run_download("hy4-dfly2")

        def value(tensors, name, row, width, col):
            block = (row * width + col) // 32 * 34
            scale, *quants = struct.unpack_from("<e32b", tensors[name], block)
            return scale * quants[col % 32]

        bf16 = "drafter-bf16.gguf"
        proc = subprocess.run([sys.executable, str(tools / "dfly2_convert.py"), str(config), str(shard),
                               str(self.out / bf16), "--bf16"], text=True, capture_output=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        bf16_tensors = self.joined_tensors(bf16)
        self.assertEqual(bf16_tensors["blk.0.attn_q_a.weight"], bytes(2 * 32 * 32))
        result = self.joined_tensors(HY4_DFLY2)
        for name in ("blk.0.attn_k_b.weight", "blk.0.attn_v_b.weight", "mtp_fusion.eh_proj.weight"):
            self.assertEqual(result[name], bf16_tensors[name])

        for h in range(2):
            self.assertAlmostEqual(value(result, "blk.0.attn_k_b.weight", h * 32 + 3, 32, 1),
                                   2.0**h, delta=0.001)
            self.assertEqual(value(result, "blk.0.attn_k_b.weight", h * 32 + 1, 32, 3), 0)
            self.assertAlmostEqual(value(result, "blk.0.attn_v_b.weight", h * 32 + 2, 32, 4),
                                   4.0 * 2**h, delta=0.001)
        self.assertAlmostEqual(value(result, "mtp_fusion.eh_proj.weight", 0, 64, 63), 0.5, delta=0.001)
        self.assertAlmostEqual(value(result, "mtp_fusion.eh_proj.weight", 1, 64, 63), 2.0, delta=0.001)
        self.assertFalse((self.root / "ds4flash.gguf").exists())

    def test_muse_spark_q8_split_lands_as_ten_shards_and_the_matrix(self):
        out = self.run_download("muse-spark-q8-split")
        self.assertEqual(out.count("Verifying SHA-256"), 11, out)
        self.assertNotIn("Joining", out)
        folder = self.out / Q8_DIR
        self.assertEqual({p.name for p in folder.iterdir()}, set(Q8_SHARDS) | {IMATRIX})
        self.assertEqual({p.name for p in self.out.iterdir()}, {Q8_DIR})
        for name, path in zip(Q8_SHARDS, _Q8_PATHS):
            self.assertEqual((folder / name).read_bytes(), Path(path).read_bytes(), name)
        self.assertFalse((self.root / "ds4flash.gguf").exists())
        self.assertIn(f"The source for recipes/muse-spark-q2k-q4k.sh: {folder / Q8_SHARDS[0]}", out)
        again = self.run_download("muse-spark-q8-split")
        self.assertEqual(again.count("Already downloaded"), 11, again)
        self.assertNotIn("Downloading", again)
        listing = self.run_download("--list-tsv")
        row = [l for l in listing.splitlines() if l.startswith("muse-spark-q8-split\t")]
        self.assertEqual(len(row), 1, listing)
        fields = row[0].split("\t")
        self.assertEqual(fields[2], "814 GiB")
        self.assertEqual(fields[4], f"{Q8_DIR}/{Q8_SHARDS[0]}")
        self.assertEqual(fields[6], "0")

    def test_no_link_inside_an_app_bundle(self):
        resources = Path(self.tmp.name).resolve() / "Jucee.app" / "Contents" / "Resources"
        resources.mkdir(parents=True)
        (resources / "download_model.sh").write_text(self.script.read_text())
        self.script = resources / "download_model.sh"
        out = self.run_download("ds41f-q2")
        self.assertIn("Not linked: " + str(resources) + " is inside an app bundle.", out)
        self.assertEqual([p.name for p in resources.iterdir()], ["download_model.sh"])
        self.assertTrue((self.out / Q2).is_file())

    def test_help_and_invalid_target(self):
        help_text = self.run_download("--help")
        self.assertIn("muse-spark-iq2xxs", help_text)
        self.assertIn("ds41f-q2", help_text)
        self.assertIn("ds41f-mxfp4", help_text)
        self.assertNotIn("ds41f-q4", help_text)
        self.assertIn("ds41f-vision", help_text)
        self.assertIn("ds41f-dfly2", help_text)
        self.assertNotIn("ds41f-dspark", help_text)
        self.assertIn("./download_model.sh glm53-dfly2", help_text)
        self.assertIn("./download_model.sh hy4-dfly2", help_text)
        listed = {l.split("\t")[0] for l in self.run_download("--list-tsv").splitlines()}
        parked = {l.split("\t")[0] for l in self.run_download("--list-tsv-parked").splitlines()}
        self.assertFalse(listed & parked, listed & parked)
        for target in ("ds4f-q2", "ds4f-q2-q4", "ds4f-q4", "ds4f-mxfp4", "ds4f-dspark",
                       "ds4f-vision-q2", "ds4f-vision-q2-q4", "ds4f-vision-mxfp4", "ds4f-vision-encoder",
                       "ds4f-vision-dspark",
                       "glm53-full-q2", "glm53-full-q2-q4", "glm53full-dflash2", "pro-q2-imatrix",
                       "pro-q4-layers00-30", "pro-q4-layers31-output", "pro-q4-split", "glm-unsloth-q4",
                       "glm-antirez-iq2xxs", "glm-antirez-q2", "glm-antirez-q4"):
            self.assertNotIn(target, listed)
            self.assertIn(target, parked)
            self.assertIn(target, help_text)
        self.assertIn("glm53-q2", listed)
        self.assertIn("glm53-dfly2", listed)
        self.assertNotIn("glm53-dflash2", listed)
        self.assertNotIn("glm53-dflash2", parked)
        self.assertIn("ds41f-dfly2", listed)
        self.assertNotIn("ds41f-dspark", listed)
        self.assertIn("hy4-dfly2", listed)
        self.assertIn("Unknown model", self.run_download("nonexistent", ok=False))
        self.assertFalse(self.out.exists())

    def test_token_is_passed_in_env_not_argv(self):
        log = self.root / "seen_token"
        self.env["HF_TOKEN_LOG"] = str(log)
        self.env["HF_TOKEN"] = "hf_from_env"
        self.run_download("ds41f-q2")
        self.assertEqual(log.read_text(), "hf_from_env")
        (self.out / Q2).unlink()
        self.env["HF_TOKEN"] = ""
        self.run_download("ds41f-q2", "--token", "hf_from_flag")
        self.assertEqual(log.read_text(), "hf_from_flag")


if __name__ == "__main__":
    unittest.main()
