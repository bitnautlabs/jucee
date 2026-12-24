#!/usr/bin/env python3

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qwen4_exp_convert import (
    DENSE_Q4_GROUPS,
    dense_q4_group_for_name,
    parse_dense_q4_groups,
)


class Qwen4ExpConvertTests(unittest.TestCase):
    def test_dense_q4_group_parser(self):
        self.assertEqual(
            parse_dense_q4_groups("linear-attention,output"),
            frozenset(("linear-attention", "output")),
        )
        self.assertEqual(parse_dense_q4_groups("all"), DENSE_Q4_GROUPS)
        with self.assertRaisesRegex(ValueError, "unknown dense Q4 group"):
            parse_dense_q4_groups("bogus")

    def test_dense_q4_tensor_groups(self):
        cases = {
            "token_embd.weight": "embedding",
            "output.weight": "output",
            "blk.4.attn_qkv.weight": "linear-attention",
            "blk.4.ssm_out.weight": "linear-attention",
            "blk.5.attn_output.weight": "full-attention",
            "blk.5.indexer.q_proj.weight": "full-attention",
            "blk.6.ffn_gate_shexp.weight": "shared-expert",
            "blk.7.ple_value.weight": "ple",
            "blk.48.nextn.eh_proj.weight": "mtp",
        }
        for name, group in cases.items():
            with self.subTest(name=name):
                self.assertEqual(dense_q4_group_for_name(name), group)
        self.assertIsNone(dense_q4_group_for_name("blk.4.ffn_gate_exps.weight"))
        self.assertIsNone(dense_q4_group_for_name("blk.4.hc_attn_down.weight"))


if __name__ == "__main__":
    unittest.main()
