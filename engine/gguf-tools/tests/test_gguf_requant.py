#!/usr/bin/env python3

import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, TOOLS)

import gguf_fixture as fx  # noqa: E402
import gguf_header as gh  # noqa: E402

REQUANT = os.path.join(TOOLS, "gguf_requant.py")
VALIDATE = os.path.join(TOOLS, "muse_spark_validate_gguf.py")
LIB = os.path.join(TOOLS, "libds4quants.dylib")
STR, ARR, U32, F32 = fx.STR, fx.ARR, fx.U32, fx.F32
Q8_0, Q2_K, Q4_K, Q6_K, IQ2_XXS = fx.Q8_0, fx.Q2_K, fx.Q4_K, fx.Q6_K, fx.IQ2_XXS


def q8_0(x):
    x = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    amax = np.abs(x).max(axis=1)
    d = (amax / 127.0).astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0).astype(np.float32)
    q = np.rint(x * inv[:, None]).clip(-127, 127).astype(np.int8)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def run(args, ok=True):
    p = subprocess.run([sys.executable, "-I", REQUANT] + args, text=True, capture_output=True)
    out = p.stdout + p.stderr
    assert (p.returncode == 0) == ok, out
    return out


class RequantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(LIB):
            subprocess.run(["make", "-C", TOOLS, "quants-shared"], check=True, capture_output=True)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.rng = np.random.default_rng(7)
        self.kvs, self.s = fx.muse_kvs(embd=256, heads=16, kv_heads=2, head_dim=16, latent=256, ff=256)
        tensors = []
        for name, dims, ttype, data in fx.muse_outer_tensors(self.s)[:1]:
            tensors.append((name, dims, Q8_0, self.gauss(dims)))
        for il in range(self.s["layers"]):
            for name, dims, ttype, data in fx.muse_layer_tensors(il, self.s, expert_type=Q8_0, dense_type=Q8_0):
                tensors.append((name, dims, ttype, self.gauss(dims) if ttype == Q8_0 else data))
        for name, dims, ttype, data in fx.muse_outer_tensors(self.s)[1:]:
            tensors.append((name, dims, Q8_0 if ttype != fx.F32_T else ttype, self.gauss(dims) if ttype != fx.F32_T else data))
        self.tensors = tensors
        per = (len(tensors) + 2) // 3
        self.shards = fx.write_split(self.dir, "Muse-Spark-Open-test-Q8_0", self.kvs,
                                     [tensors[i:i + per] for i in range(0, len(tensors), per)])
        self.first = self.shards[0]
        self.out = os.path.join(self.dir, "out.gguf")
        self.imatrix = self.write_imatrix()

    def gauss(self, dims):
        n = 1
        for d in dims:
            n *= d
        return q8_0(self.rng.standard_normal(n).astype(np.float32).reshape(-1, dims[0]))

    def write_imatrix(self, path=None, drop=(), zero=()):
        s = self.s
        L, E, N = s["latent"], s["embd"], s["experts"]
        entries = []
        for il in range(s["layers"]):
            p = f"blk.{il}."
            for part, width in (("gate", L), ("up", L), ("down", s["ff"])):
                name = p + f"ffn_{part}_exps.weight"
                if name in drop:
                    continue
                sums = self.rng.uniform(0.5, 2.0, (N, width)).astype(np.float32)
                counts = np.full(N, 100.0, dtype=np.float32)
                for e in [e for (t, e) in zero if t == name]:
                    counts[e] = 0.0
                entries.append((name + ".in_sum2", [width, N], fx.F32_T, sums.tobytes()))
                entries.append((name + ".counts", [1, N], fx.F32_T, counts.tobytes()))
            for dense, width in (("attn_q", E), ("attn_output", s["heads"] * s["head_dim"]),
                                 ("ffn_latent_down", E), ("ffn_latent_up", L)):
                name = p + dense + ".weight"
                if name in drop:
                    continue
                entries.append((name + ".in_sum2", [width], fx.F32_T, self.rng.uniform(0.5, 2.0, width).astype(np.float32).tobytes()))
                entries.append((name + ".counts", [1], fx.F32_T, np.array([50.0], dtype=np.float32).tobytes()))
        kvs = [("general.type", STR, "imatrix"), ("imatrix.chunk_count", U32, 3),
               ("imatrix.chunk_size", U32, 512), ("imatrix.datasets", ARR, (STR, ["test"]))]
        path = path or os.path.join(self.dir, "imatrix.gguf")
        fx.write_gguf(path, kvs, entries)
        return path

    def rules(self, gateup="iq2_xxs", down="q4_k"):
        return ["--rule", f"{gateup}=ffn_(gate|up)_exps", "--rule", f"{down}=ffn_down_exps",
                "--rule", "q6_k=attn_q\\.|attn_output|^output\\.weight", "--rule", "q4_k=token_embd"]

    def source_bytes(self):
        want = {}
        for path in self.shards:
            info = gh.parse(path)
            with open(path, "rb") as f:
                for t in info["tensors"]:
                    f.seek(info["data_start"] + t["offset"])
                    want[t["name"]] = (t["type"], f.read(t["bytes"]))
        return want

    def test_split_to_one_calibrated_file(self):
        out = run([self.first, self.out] + self.rules() + ["--imatrix", self.imatrix, "--threads", "2"])
        self.assertIn("4 shards read in place", out)
        self.assertIn("iq2_xxs: relative RMS error", out)
        self.assertIn("q4_k: relative RMS error", out)
        self.assertIn("q6_k: relative RMS error", out)
        self.assertIn("1 converted tensors have no entry in the matrix and are written unweighted: token_embd.weight\n", out)
        self.assertFalse(os.path.exists(self.out + ".partial"))
        self.assertFalse(os.path.exists(self.out + ".partial.json"))
        info = gh.parse(self.out)
        types = {t["name"]: t["type"] for t in info["tensors"]}
        self.assertEqual(types["blk.0.ffn_gate_exps.weight"], IQ2_XXS)
        self.assertEqual(types["blk.1.ffn_down_exps.weight"], Q4_K)
        self.assertEqual(types["blk.0.attn_q.weight"], Q6_K)
        self.assertEqual(types["token_embd.weight"], Q4_K)
        self.assertEqual(types["blk.0.attn_k.weight"], Q8_0)
        self.assertEqual([t["name"] for t in info["tensors"]], [t[0] for t in self.tensors])
        src = self.source_bytes()
        with open(self.out, "rb") as f:
            for t in info["tensors"]:
                if types[t["name"]] == Q8_0 or types[t["name"]] == fx.F32_T:
                    f.seek(info["data_start"] + t["offset"])
                    self.assertEqual(f.read(t["bytes"]), src[t["name"]][1], t["name"])
        self.assertNotIn(b"split.count", info["kv_bytes"])
        p = subprocess.run([sys.executable, "-I", VALIDATE, self.out], text=True, capture_output=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("ffn_down_exps.weight Q4_K", p.stdout)

    def test_q2_k_experts_and_a_dense_q4_k_weighted_by_the_matrix(self):
        rules = ["--rule", "q2_k=ffn_(gate|up)_exps", "--rule", "q4_k=ffn_down_exps|attn_q\\.|attn_output|ffn_latent"]
        out = run([self.first, self.out] + rules + ["--imatrix", self.imatrix])
        self.assertIn("q2_k: relative RMS error", out)
        self.assertNotIn("unweighted", out)
        info = gh.parse(self.out)
        types = {t["name"]: t["type"] for t in info["tensors"]}
        self.assertEqual(types["blk.1.ffn_up_exps.weight"], Q2_K)
        self.assertEqual(types["blk.1.ffn_latent_up.weight"], Q4_K)

    def test_dequantize_reads_q8_0_back_exactly(self):
        lib = ctypes.CDLL(LIB)
        lib.ds4q_dequantize_row.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        lib.ds4q_dequantize_row.restype = ctypes.c_bool
        x = self.rng.standard_normal(256).astype(np.float32)
        q = np.frombuffer(q8_0(x.reshape(1, 256)), dtype=np.uint8).copy()
        y = np.empty(256, dtype=np.float32)
        self.assertTrue(lib.ds4q_dequantize_row(Q8_0, q.ctypes.data, y.ctypes.data, 256))
        d = q.reshape(8, 34)[:, 0:2].copy().view(np.float16).astype(np.float32)
        want = (q.reshape(8, 34)[:, 2:].copy().view(np.int8).astype(np.float32) * d).reshape(256)
        np.testing.assert_array_equal(y, want)
        self.assertFalse(lib.ds4q_dequantize_row(Q8_0, q.ctypes.data, y.ctypes.data, 250))
        self.assertFalse(lib.ds4q_dequantize_row(11, q.ctypes.data, y.ctypes.data, 256))

    def test_iq2_xxs_refuses_without_a_matrix_or_an_entry(self):
        out = run([self.first, self.out] + self.rules(), ok=False)
        self.assertIn("type iq2_xxs needs an importance matrix: give --imatrix", out)
        partial = self.write_imatrix(os.path.join(self.dir, "short.gguf"), drop=("blk.1.ffn_gate_exps.weight",))
        out = run([self.first, self.out] + self.rules() + ["--imatrix", partial], ok=False)
        self.assertIn("blk.1.ffn_gate_exps.weight: iq2_xxs needs an importance matrix entry", out)
        self.assertFalse(os.path.exists(self.out + ".partial"))

    def test_an_expert_without_calibration_rows_takes_its_weight_energy(self):
        zeroed = self.write_imatrix(os.path.join(self.dir, "zero.gguf"), zero=(("blk.0.ffn_up_exps.weight", 2),))
        out = run([self.first, self.out] + self.rules() + ["--imatrix", zeroed])
        self.assertIn("blk.0.ffn_up_exps.weight: expert 2 has no calibration rows; its weight energy stands in", out)
        self.assertEqual(out.count("weight energy stands in"), 1)

    def test_tensors_without_an_entry_are_written_unweighted_and_said(self):
        partial = self.write_imatrix(os.path.join(self.dir, "nodown.gguf"),
                                     drop=("blk.0.ffn_down_exps.weight", "blk.1.ffn_down_exps.weight"))
        out = run([self.first, self.out] + self.rules() + ["--imatrix", partial])
        self.assertIn("3 converted tensors have no entry in the matrix and are written unweighted: "
                      "token_embd.weight, blk.0.ffn_down_exps.weight, blk.1.ffn_down_exps.weight", out)

    def test_a_missing_shard_is_refused_before_writing(self):
        os.unlink(self.shards[2])
        out = run([self.first, self.out] + self.rules() + ["--imatrix", self.imatrix], ok=False)
        self.assertIn("the split is missing", out)
        self.assertIn(os.path.basename(self.shards[2]), out)
        self.assertFalse(os.path.exists(self.out + ".partial"))

    def test_a_shard_of_another_split_is_refused(self):
        other = os.path.join(self.dir, "other")
        os.mkdir(other)
        fx.muse_split(other, base="Muse-Spark-Open-test-Q8_0", data_shards=2)
        shutil.copy(os.path.join(other, "Muse-Spark-Open-test-Q8_0-00002-of-00003.gguf"), self.shards[1])
        out = run([self.first, self.out] + self.rules() + ["--imatrix", self.imatrix], ok=False)
        self.assertIn("says it is shard 1 of 3, expected 1 of 4", out)
        self.assertFalse(os.path.exists(self.out + ".partial"))

    def test_a_rule_that_matches_nothing_is_refused(self):
        out = run([self.first, self.out, "--rule", "q4_k=no_such_tensor"], ok=False)
        self.assertIn("matched nothing", out)
        self.assertFalse(os.path.exists(self.out + ".partial"))

    def test_a_stopped_run_resumes_the_same_plan_and_refuses_another(self):
        whole = os.path.join(self.dir, "whole.gguf")
        run([self.first, whole] + self.rules() + ["--imatrix", self.imatrix])
        p = subprocess.run([sys.executable, "-I", REQUANT, self.first, self.out] + self.rules()
                           + ["--imatrix", self.imatrix, "--stop-after", "9"], text=True, capture_output=True)
        self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
        self.assertIn("stopped after 9 tensors", p.stdout)
        self.assertTrue(os.path.exists(self.out + ".partial"))
        with open(self.out + ".partial.json") as fp:
            self.assertEqual(json.load(fp)["done"], 9)
        out = run([self.first, self.out] + self.rules(down="q2_k") + ["--imatrix", self.imatrix], ok=False)
        self.assertIn("is a different plan's", out)
        out = run([self.first, self.out] + self.rules() + ["--imatrix", self.imatrix])
        self.assertIn("resuming", out)
        self.assertIn("after 9 of", out)
        self.assertFalse(os.path.exists(self.out + ".partial.json"))
        with open(whole, "rb") as f1, open(self.out, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_one_file_is_a_source_too(self):
        joined = os.path.join(self.dir, "joined.gguf")
        subprocess.run([sys.executable, "-I", os.path.join(TOOLS, "gguf_join_split.py"), self.first, joined],
                       check=True, capture_output=True)
        out = run([joined, self.out, "--rule", "q4_k=ffn_down_exps", "--imatrix", self.imatrix])
        self.assertNotIn("shards read in place", out)
        self.assertIn("q4_k: relative RMS error", out)


if __name__ == "__main__":
    unittest.main()
