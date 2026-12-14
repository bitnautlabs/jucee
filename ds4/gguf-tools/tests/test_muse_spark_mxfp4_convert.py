#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TOOLS))

import gguf_fixture as fx
import gguf_header
import gguf_join_split
import muse_spark_mxfp4_convert as conv
import muse_spark_validate_gguf as val


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]):
    header = {}
    chunks = []
    off = 0
    for name, (dtype, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [off, off + len(raw)],
        }
        chunks.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


class MuseSparkMXFP4ConvertTests(unittest.TestCase):
    def test_selftest(self):
        conv.run_selftest()

    def test_q8_0_matches_c_quants_if_built(self):
        dylib = TOOLS / "libds4quants.dylib"
        if not dylib.exists():
            self.skipTest("libds4quants.dylib not built")
        lib = ctypes.CDLL(str(dylib))
        lib.ds4q_dequantize_row.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        lib.ds4q_dequantize_row.restype = ctypes.c_bool
        rng = np.random.default_rng(123)
        x = rng.normal(0.0, 0.5, size=(8, 128)).astype(np.float32)
        q8 = conv.quantize_q8_0_rows(x)
        out = np.empty_like(x)
        for r in range(8):
            row_bytes = q8[r].tobytes()
            ok = lib.ds4q_dequantize_row(8, ctypes.c_char_p(row_bytes), out[r].ctypes.data, 128)
            self.assertTrue(ok)
        self.assertLess(float(np.max(np.abs(out - x))), 0.02)

    def test_end_to_end_sharded_convert_join_and_validate(self):
        rng = np.random.default_rng(99)
        L, E, H, HK, D, N, LAT, FF, V = 3, 64, 4, 2, 16, 4, 32, 32, 16
        QD, KD = H * D, HK * D
        qk_scale = 5.4730064863875
        out_mult = 0.17677669529663687
        resid_temp = 0.3

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_dir = td_p / "source"
            out_dir = td_p / "out"
            src_dir.mkdir()

            kvs, _ = fx.muse_kvs(layers=L, embd=E, heads=H, kv_heads=HK, head_dim=D,
                                 experts=N, used=2, latent=LAT, ff=FF, vocab=V)
            tok_gguf = td_p / "tok.gguf"
            fx.write_gguf(str(tok_gguf), kvs, [])

            cfg = {
                "model_type": "muse_spark",
                "text_config": {
                    "num_hidden_layers": L,
                    "max_position_embeddings": 1024,
                    "hidden_size": E,
                    "intermediate_size": 2 * E,
                    "num_attention_heads": H,
                    "num_key_value_heads": HK,
                    "head_dim": D,
                    "rope_parameters": {"rope_theta": 500000.0},
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                    "sliding_window": 128,
                    "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
                    "num_local_experts": N,
                    "num_experts_per_tok": 2,
                    "moe_hidden_size": LAT,
                    "moe_intermediate_size": FF,
                    "routed_scaling_factor": 1.0,
                    "output_multiplier": out_mult,
                    "final_logit_softcapping": 20.0,
                    "qk_scale_factor": qk_scale,
                    "residual_gate_temperature": resid_temp,
                    "vocab_size": V,
                },
            }
            (src_dir / "config.json").write_text(json.dumps(cfg))

            s0: dict[str, tuple[str, np.ndarray]] = {}
            s1: dict[str, tuple[str, np.ndarray]] = {}

            s0["model.language_model.embed_tokens.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0, 0.1, (V, E))))
            out_norm_ref = rng.normal(0, 0.5, (E,)).astype(np.float32)
            s0["model.language_model.norm.weight"] = ("BF16", f32_to_bf16_u16(out_norm_ref))
            s0["lm_head.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0, 0.1, (V, E))))

            saved_l1_gate = {}
            saved_router0 = None
            saved_attn_gate0 = None
            saved_q0 = None
            saved_k0 = None
            saved_v0 = None

            for il in range(L):
                bucket = s0 if il < 2 else s1
                sp = f"model.language_model.layers.{il}."
                bucket[sp + "input_layernorm.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0.0, 0.1, (E,))))
                q_u16 = f32_to_bf16_u16(rng.normal(0, 0.1, (QD, E)))
                k_u16 = f32_to_bf16_u16(rng.normal(0, 0.1, (KD, E)))
                v_u16 = f32_to_bf16_u16(rng.normal(0, 0.1, (KD, E)))
                if il == 0:
                    saved_q0 = conv.bf16_u16_to_f32(q_u16)
                    saved_k0 = conv.bf16_u16_to_f32(k_u16)
                    saved_v0 = conv.bf16_u16_to_f32(v_u16)
                bucket[sp + "self_attn.q_proj.weight"] = ("BF16", q_u16)
                bucket[sp + "self_attn.k_proj.weight"] = ("BF16", k_u16)
                bucket[sp + "self_attn.v_proj.weight"] = ("BF16", v_u16)
                bucket[sp + "self_attn.gate_proj.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0, 0.1, (QD, E))))
                bucket[sp + "self_attn.o_proj.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0, 0.1, (E, QD))))

                ag = rng.normal(0.0, 0.8, (E,)).astype(np.float32)
                if il == 0:
                    saved_attn_gate0 = conv.bf16_u16_to_f32(f32_to_bf16_u16(ag))
                bucket[sp + "post_attention_residual_gate.gate"] = ("BF16", f32_to_bf16_u16(ag))
                bucket[sp + "pre_feedforward_layernorm.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0.0, 0.1, (E,))))
                rw = rng.normal(0.0, 0.5, (N, E)).astype(np.float32)
                if il == 0:
                    saved_router0 = rw.copy()
                bucket[sp + "mlp.gate.weight"] = ("F32", rw)
                bucket[sp + "mlp.gate.e_score_correction_bias"] = ("F32", rng.normal(0.0, 0.1, (N,)).astype(np.float32))
                bucket[sp + "mlp.pre_expert_proj.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0, 0.1, (LAT, E))))
                bucket[sp + "mlp.pre_expert_norm.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0.0, 0.1, (LAT,))))
                bucket[sp + "mlp.experts.post_expert_norm.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0.0, 0.1, (LAT,))))
                bucket[sp + "mlp.post_expert_proj.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0, 0.1, (E, LAT))))
                bucket[sp + "post_feedforward_layernorm.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0.0, 0.1, (E,))))
                bucket[sp + "post_feedforward_residual_gate.gate"] = ("BF16", f32_to_bf16_u16(rng.normal(0.0, 0.8, (E,))))

                for e in range(N):
                    for proj, rows, cols in (("gate_proj", FF, LAT), ("up_proj", FF, LAT), ("down_proj", LAT, FF)):
                        if il == 1:
                            codes = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
                            scales = rng.integers(110, 130, size=(rows, cols // 32), dtype=np.uint8)
                            bucket[f"{sp}mlp.experts.{e}.{proj}.weight_packed"] = ("U8", codes)
                            bucket[f"{sp}mlp.experts.{e}.{proj}.weight_scale"] = ("U8", scales)
                            if proj == "gate_proj":
                                saved_l1_gate[e] = (codes, scales)
                        else:
                            bucket[f"{sp}mlp.experts.{e}.{proj}.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0, 0.1, (rows, cols))))

            write_safetensors(src_dir / "model-00001-of-00002.safetensors", s0)
            write_safetensors(src_dir / "model-00002-of-00002.safetensors", s1)
            wmap = {k: "model-00001-of-00002.safetensors" for k in s0}
            wmap.update({k: "model-00002-of-00002.safetensors" for k in s1})
            (src_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))

            ns = argparse.Namespace(
                source_dir=str(src_dir),
                output_dir=str(out_dir),
                tokenizer_gguf=str(tok_gguf),
                prefix="MiniMuse",
                single_file=False,
                plan=False,
            )
            conv.run_convert(ns)

            shards = sorted(str(p) for p in out_dir.glob("MiniMuse-*-of-*.gguf"))
            self.assertEqual(len(shards), 2)

            joined = td_p / "MiniMuse.gguf"
            plan = gguf_join_split.make_plan(shards)
            with open(joined, "w+b") as out_f:
                out_f.write(plan["header"])
                gguf_header.pad_to(out_f, plan["alignment"])
                for bi in range(len(plan["blocks"])):
                    gguf_join_split.copy_block(plan, bi, out_f)
                    gguf_join_split.check_block(plan, bi, out_f)
            gguf_join_split.verify_output(str(joined), plan)

            p = subprocess.run(
                [sys.executable, "-I", str(TOOLS / "muse_spark_validate_gguf.py"), str(joined)],
                text=True,
                capture_output=True,
            )
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("MXFP4/Q8_0", p.stdout)

            jkv, jtensors, jds = val.read_header(str(joined))
            jby = {t["name"]: t for t in jtensors}
            self.assertEqual(jby["blk.0.ffn_gate_exps.weight"]["type"], conv.QTYPE_Q8_0)
            self.assertEqual(jby["blk.1.ffn_gate_exps.weight"]["type"], conv.QTYPE_MXFP4)
            self.assertEqual(jby["blk.2.ffn_gate_exps.weight"]["type"], conv.QTYPE_Q8_0)

            got_router = np.array(val.read_f32(str(joined), jds, jby["blk.0.ffn_gate_inp.weight"]), dtype=np.float32).reshape(N, E)
            np.testing.assert_allclose(got_router, saved_router0 * np.float32(out_mult), atol=1e-6)

            want_a, want_b = conv.resolve_residual_gate(saved_attn_gate0, resid_temp)
            got_a = np.array(val.read_f32(str(joined), jds, jby["blk.0.attn_resid_alpha.weight"]), dtype=np.float32)
            got_b = np.array(val.read_f32(str(joined), jds, jby["blk.0.attn_resid_beta.weight"]), dtype=np.float32)
            np.testing.assert_allclose(got_a, want_a, atol=1e-6)
            np.testing.assert_allclose(got_b, want_b, atol=1e-6)

            t_exp = jby["blk.1.ffn_gate_exps.weight"]
            exp_bytes = (LAT // 32) * 17 * FF
            with open(joined, "rb") as f:
                f.seek(jds + t_exp["offset"])
                raw = f.read(exp_bytes * N)
            for e in range(N):
                got_packed = np.frombuffer(raw[e * exp_bytes : (e + 1) * exp_bytes], dtype=np.uint8).reshape(FF, LAT // 32, 17)
                codes, scales = saved_l1_gate[e]
                np.testing.assert_array_equal(
                    conv.unpack_gguf_mxfp4_ref(got_packed),
                    conv.unpack_safetensors_mxfp4_ref(codes, scales),
                )

            def read_q8(name, rows, cols):
                info = jby[name]
                nbytes = rows * (cols // 32) * 34
                with open(joined, "rb") as f:
                    f.seek(jds + info["offset"])
                    buf = np.frombuffer(f.read(nbytes), dtype=np.uint8).reshape(rows * (cols // 32), 34)
                d = buf[:, :2].view(np.float16).astype(np.float32)
                q = buf[:, 2:].view(np.int8).astype(np.float32)
                return (d * q).reshape(rows, cols)

            want_q0 = saved_q0.reshape(H, 2, D // 2, E).transpose(0, 2, 1, 3).reshape(QD, E)
            want_k0 = saved_k0.reshape(HK, 2, D // 2, E).transpose(0, 2, 1, 3).reshape(KD, E)
            np.testing.assert_allclose(read_q8("blk.0.attn_q.weight", QD, E), want_q0, atol=2e-3)
            np.testing.assert_allclose(read_q8("blk.0.attn_k.weight", KD, E), want_k0, atol=2e-3)
            np.testing.assert_allclose(read_q8("blk.0.attn_v.weight", KD, E), saved_v0, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
