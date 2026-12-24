#!/usr/bin/env python3
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dsv41_dfly2_convert as conv  # noqa: E402


class TestDsv41Dfly2Convert(unittest.TestCase):
    def test_repack_mxfp4_lossless_nibbles(self):
        rng = np.random.default_rng(42)
        out_dim, in_dim = 4, 64
        nibbles = rng.integers(0, 16, size=(out_dim, in_dim), dtype=np.uint8)
        interleaved = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).astype(np.uint8)
        scales = rng.integers(100, 140, size=(out_dim, in_dim // 32), dtype=np.uint8)

        packed = conv.repack_mxfp4_expert(interleaved.tobytes(), scales.tobytes(), out_dim, in_dim, "test")
        blocks = np.frombuffer(packed, dtype=np.uint8).reshape(out_dim, in_dim // 32, 17)
        self.assertTrue(np.array_equal(blocks[:, :, 0], scales))
        for r in range(out_dim):
            for b in range(in_dim // 32):
                qs = blocks[r, b, 1:]
                for i in range(16):
                    self.assertEqual(int(qs[i] & 0x0F), int(nibbles[r, b * 32 + i]))
                    self.assertEqual(int(qs[i] >> 4), int(nibbles[r, b * 32 + 16 + i]))

    def test_repack_mxfp4_rejects_nan_scale(self):
        w = np.zeros((2, 16), dtype=np.uint8)
        s = np.array([[127], [255]], dtype=np.uint8)
        with self.assertRaises(SystemExit):
            conv.repack_mxfp4_expert(w.tobytes(), s.tobytes(), 2, 32, "bad_scale")

    def test_verify_q8_detects_corruption(self):
        rng = np.random.default_rng(7)
        vals = rng.standard_normal((8, 64)).astype(np.float32)
        encoded = bytearray(conv.f32_to_q8_0(vals))
        self.assertIsNone(conv.verify_q8(vals, bytes(encoded)))
        encoded[10] ^= 0x7F
        self.assertIsNotNone(conv.verify_q8(vals, bytes(encoded)))

    def _valid_config(self):
        return {
            "text_config": {
                "num_nextn_predict_layers": conv.LAYERS,
                "hidden_size": conv.HIDDEN,
                "num_attention_heads": conv.HEADS,
                "head_dim": conv.HEAD_DIM,
                "q_lora_rank": conv.Q_LORA_RANK,
                "o_lora_rank": conv.O_LORA_RANK,
                "o_groups": conv.O_GROUPS,
                "hc_mult": conv.HC_MULT,
                "num_hidden_layers": conv.TARGET_LAYERS,
                "vocab_size": 129280,
                "rms_norm_eps": conv.RMS_EPS,
            },
            "dfly_config": {
                "block_size": conv.BLOCK_SIZE,
                "causal_block": False,
                "target_kv_layers": list(conv.TARGET_KV_LAYERS),
                "target_index_layers": list(conv.TARGET_KV_LAYERS),
                "index_topk": conv.TOPK,
                "mtp_fusion": "slot0",
                "mask_token_id": 128799,
                "hidden_correction": {"intermediate_size": conv.HIDDEN},
                "attentive_correction": {
                    "block_keys": True,
                    "block_mode": "gated",
                    "block_kv_in": "hidden_embed",
                    "source_layer": -1,
                    "max_block_slots": conv.MAX_BLOCK_SLOTS,
                },
                "rope": {"theta": conv.ROPE_THETA},
            },
        }

    def test_check_config_accepts_valid_and_rejects_mismatches(self):
        parsed = conv.check_config(self._valid_config())
        self.assertEqual(parsed["vocab_size"], 129280)
        self.assertEqual(parsed["mask_token_id"], 128799)

        for mutate in (
            lambda c: c["dfly_config"].__setitem__("causal_block", True),
            lambda c: c["dfly_config"].__setitem__("target_kv_layers", [20, 28, 36]),
            lambda c: c["dfly_config"].__setitem__("block_size", 8),
            lambda c: c["dfly_config"]["rope"].__setitem__("theta", 10000.0),
        ):
            bad = self._valid_config()
            mutate(bad)
            with self.assertRaises(SystemExit):
                conv.check_config(bad)

    def test_eh_proj_gate_folding_matches_matmul(self):
        rng = np.random.default_rng(11)
        w = rng.standard_normal((8, 64)).astype(np.float32)
        gate = rng.standard_normal((8,)).astype(np.float32)
        x = rng.standard_normal((64,)).astype(np.float32)
        folded = (w * gate[:, None]).astype(np.float32)
        encoded = conv.f32_to_q8_0(folded)
        self.assertIsNone(conv.verify_q8(folded, encoded))
        np.testing.assert_allclose(folded @ x, gate * (w @ x), rtol=1e-5, atol=1e-5)

    def test_build_plan_rejects_missing_or_extra_tensor(self):
        with self.assertRaises(SystemExit):
            conv.build_plan({})


if __name__ == "__main__":
    unittest.main()
