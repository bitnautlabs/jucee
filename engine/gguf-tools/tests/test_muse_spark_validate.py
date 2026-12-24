#!/usr/bin/env python3

import os
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, TOOLS)

import gguf_fixture as fx

VALIDATE = os.path.join(TOOLS, "muse_spark_validate_gguf.py")


def run(path, ok=True):
    p = subprocess.run([sys.executable, "-I", VALIDATE, path], text=True, capture_output=True)
    out = p.stdout + p.stderr
    assert (p.returncode == 0) == ok, out
    return out


class ValidateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.kvs, self.shape = fx.muse_kvs()
        self.path = os.path.join(self.tmp.name, "model.gguf")

    def tensors(self, **edit):
        s = self.shape
        ts = fx.muse_outer_tensors(s)[:1]
        for il in range(s["layers"]):
            ts += fx.muse_layer_tensors(il, s)
        ts += fx.muse_outer_tensors(s)[1:]
        out = []
        for name, dims, ttype, data in ts:
            if name in edit:
                e = edit[name]
                if e is None:
                    continue
                dims, ttype, data = e
            out.append((name, dims, ttype, data))
        return out

    def write(self, kvs=None, **edit):
        fx.write_gguf(self.path, kvs or self.kvs, self.tensors(**edit))
        return self.path

    def test_a_good_file_passes_and_reports_its_shape(self):
        out = run(self.write())
        self.assertIn("Muse Spark, 2 layers, 64 wide, 4/2 heads of 16, 4 experts top-2", out)
        self.assertIn("global layers [1]", out)
        self.assertIn("ffn_down_exps.weight IQ2_XXS", out)

    def test_refuses_a_shard(self):
        paths, _, _, _ = fx.muse_split(self.tmp.name)
        self.assertIn("join the shards first", run(paths[0], ok=False))
        self.assertIn("join the shards first", run(paths[1], ok=False))

    def test_refuses_another_architecture(self):
        kvs = [(k, t, "glm5-next" if k == "general.architecture" else v) for k, t, v in self.kvs]
        self.assertIn("not 'muse-spark'", run(self.write(kvs=kvs), ok=False))

    def test_refuses_types_the_engine_lacks(self):
        E, L, FF, N = (self.shape[k] for k in ("embd", "latent", "ff", "experts"))
        out = run(self.write(**{"blk.0.ffn_down_exps.weight": ([FF, L, N], fx.Q3_K, None)}), ok=False)
        self.assertIn("blk.0.ffn_down_exps.weight is Q3_K: the engine has no Q3_K kernel for a routed expert", out)
        QD = self.shape["heads"] * self.shape["head_dim"]
        out = run(self.write(**{"blk.1.attn_q.weight": ([E, QD], fx.Q2_K, None)}), ok=False)
        self.assertIn("Q2_K kernel for a dense projection", out)

    def test_refuses_a_missing_extra_or_misshapen_tensor(self):
        E = self.shape["embd"]
        self.assertIn("tensors missing, first blk.1.attn_gate.weight",
                      run(self.write(**{"blk.1.attn_gate.weight": None}), ok=False))
        self.assertIn("the header implies [64, 64]",
                      run(self.write(**{"blk.0.attn_q.weight": ([E, 2 * E], fx.Q8_0, None)}), ok=False))
        ts = self.tensors() + [("blk.0.ffn_gate_shexp.weight", [E, E], fx.Q8_0, None)]
        fx.write_gguf(self.path, self.kvs, ts)
        self.assertIn("the converter does not write, first blk.0.ffn_gate_shexp.weight", run(self.path, ok=False))

    def test_refuses_values_the_converter_did_not_fold(self):
        E, D = self.shape["embd"], self.shape["head_dim"]
        self.assertIn("residual gate was not resolved",
                      run(self.write(**{"blk.0.attn_resid_alpha.weight": ([E], fx.F32_T, fx.f32([1.3] * E))}), ok=False))
        self.assertIn("centred on zero",
                      run(self.write(**{"blk.1.ffn_norm.weight": ([E], fx.F32_T, fx.f32([0.0] * E))}), ok=False))
        self.assertIn("not one positive constant",
                      run(self.write(**{"blk.0.attn_q_norm.weight": ([D], fx.F32_T, fx.f32([1.0, 2.0] * (D // 2)))}), ok=False))
        self.assertIn("attn_k_norm is not ones",
                      run(self.write(**{"blk.1.attn_k_norm.weight": ([D], fx.F32_T, fx.f32([0.5] * D))}), ok=False))

    def test_refuses_inconsistent_metadata(self):
        kvs = [(k, t, (fx.BOOL, [1, 0, 1]) if k.endswith("sliding_window_pattern") else v)
               for k, t, v in self.kvs]
        self.assertIn("sliding_window_pattern has 3 entries for 2 layers", run(self.write(kvs=kvs), ok=False))
        kvs = [(k, t, v) for k, t, v in self.kvs if not k.endswith("moe_latent_size")]
        self.assertIn("missing metadata: muse-spark.moe_latent_size", run(self.write(kvs=kvs), ok=False))


if __name__ == "__main__":
    unittest.main()
