#!/usr/bin/env python3
"""Check a Muse Spark Open GGUF before it is registered: one file, the family's
metadata, the converter's tensor set at the shapes the header implies, in
types the engine runs, with the values the converter folds in.

  muse_spark_validate_gguf.py MODEL.gguf [--quiet]

It reads the header and the small F32 vectors (a few MiB), never a weight
matrix. What it refuses, in its own words:

  - a shard of a split (`split.*` keys, or a header with no tensors): join
    it first with gguf_join_split.py;
  - an architecture other than `muse-spark`, or metadata the engine's open
    reads that is missing or inconsistent (the pattern array's length, the
    key and value lengths, the vocabulary against the token table);
  - a tensor missing, extra, or of another shape than the converter writes
    for this header;
  - a tensor type the engine has no kernel for in that role: Q3_K anywhere,
    IQ1 types, Q2_K on a dense projection;
  - folded values that are not folded: a residual coefficient outside
    (0, 1], a block norm gain centred on zero, a QK-norm that is not one
    constant, a K-norm that is not ones.

It prints the shape and what one token reads, so a wrong model is visible
even where every check passes.
"""

import argparse
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_header as g

ARCH = "muse-spark"
TYPE_NAME = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K",
             12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
             18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
             29: "IQ1_M", 30: "BF16", 39: "MXFP4"}
EXPERT_TYPES = {16, 10, 12, 13, 14, 8, 39}
DENSE_TYPES = {8, 2, 12, 13, 14, 1, 30}
EMBED_TYPES = {2, 12, 8, 1, 30, 0}
HEAD_TYPES = {8, 2, 12, 13, 14, 1, 30}
VECTOR_TYPES = {0}


def fail(msg):
    sys.exit("muse_spark_validate_gguf: " + msg)


def read_header(path):
    with open(path, "rb") as f:
        r = g.Reader(f)
        if f.read(4) != b"GGUF":
            fail(f"{path}: not a GGUF file")
        r.u("I")
        n_tensors = r.u("Q")
        n_kv = r.u("Q")
        kv = {}
        for _ in range(n_kv):
            key = r.string()
            t = r.u("I")
            kv[key] = r.full_value(t)
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u("I")
            dims = [r.u("Q") for _ in range(nd)]
            ttype = r.u("I")
            off = r.u("Q")
            tensors.append({"name": name, "dims": dims, "type": ttype, "offset": off})
        info_end = f.tell()
    alignment = int(kv.get("general.alignment", 32) or 32)
    data_start = (info_end + alignment - 1) // alignment * alignment
    return kv, tensors, data_start



def expected_tensors(kv):
    L = int(kv[f"{ARCH}.block_count"])
    E = int(kv[f"{ARCH}.embedding_length"])
    H = int(kv[f"{ARCH}.attention.head_count"])
    HK = int(kv[f"{ARCH}.attention.head_count_kv"])
    D = int(kv[f"{ARCH}.attention.key_length"])
    N = int(kv[f"{ARCH}.expert_count"])
    LAT = int(kv[f"{ARCH}.moe_latent_size"])
    FF = int(kv[f"{ARCH}.expert_feed_forward_length"])
    V = len(kv["tokenizer.ggml.tokens"])
    out = {"token_embd.weight": ([E, V], "embed"), "output_norm.weight": ([E], "vector"),
           "output.weight": ([E, V], "head")}
    for il in range(L):
        p = f"blk.{il}."
        out.update({
            p + "attn_norm.weight": ([E], "vector"),
            p + "attn_q.weight": ([E, H * D], "dense"),
            p + "attn_k.weight": ([E, HK * D], "dense"),
            p + "attn_v.weight": ([E, HK * D], "dense"),
            p + "attn_gate.weight": ([E, H * D], "dense"),
            p + "attn_output.weight": ([H * D, E], "dense"),
            p + "attn_q_norm.weight": ([D], "vector"),
            p + "attn_k_norm.weight": ([D], "vector"),
            p + "attn_resid_alpha.weight": ([E], "vector"),
            p + "attn_resid_beta.weight": ([E], "vector"),
            p + "ffn_norm.weight": ([E], "vector"),
            p + "ffn_gate_inp.weight": ([E, N], "vector"),
            p + "exp_probs_b.bias": ([N], "vector"),
            p + "ffn_latent_down.weight": ([E, LAT], "dense"),
            p + "ffn_pre_exp_norm.weight": ([LAT], "vector"),
            p + "ffn_gate_exps.weight": ([LAT, FF, N], "expert"),
            p + "ffn_up_exps.weight": ([LAT, FF, N], "expert"),
            p + "ffn_down_exps.weight": ([FF, LAT, N], "expert"),
            p + "ffn_post_exp_norm.weight": ([LAT], "vector"),
            p + "ffn_latent_up.weight": ([LAT, E], "dense"),
            p + "post_ffw_norm.weight": ([E], "vector"),
            p + "ffn_resid_alpha.weight": ([E], "vector"),
            p + "ffn_resid_beta.weight": ([E], "vector"),
        })
    return out


ROLE_TYPES = {"expert": EXPERT_TYPES, "dense": DENSE_TYPES, "embed": EMBED_TYPES,
              "head": HEAD_TYPES, "vector": VECTOR_TYPES}
ROLE_WORDS = {"expert": "a routed expert", "dense": "a dense projection",
              "embed": "the token embedding", "head": "the output head", "vector": "a vector"}


def check_metadata(kv, tensors):
    if any(k.startswith("split.") for k in kv) or not tensors:
        fail("this is one shard of a split; join the shards first with gguf-tools/gguf_join_split.py")
    arch = kv.get("general.architecture")
    if arch != ARCH:
        fail(f"general.architecture is {arch!r}, not {ARCH!r}")
    needed = ["block_count", "embedding_length", "attention.head_count", "attention.head_count_kv",
              "attention.key_length", "attention.value_length", "attention.layer_norm_rms_epsilon",
              "post_norm_epsilon", "attention.sliding_window", "attention.sliding_window_pattern",
              "rope.freq_base_swa", "expert_count", "expert_used_count", "moe_latent_size",
              "expert_feed_forward_length", "expert_gating_func", "expert_weights_norm",
              "expert_weights_scale", "logit_scale", "final_logit_softcapping"]
    missing = [k for k in needed if f"{ARCH}.{k}" not in kv]
    if missing:
        fail("missing metadata: " + ", ".join(f"{ARCH}.{k}" for k in missing))
    for k in ("tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens",
              "tokenizer.ggml.merges", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id"):
        if k not in kv:
            fail(f"missing metadata: {k}")
    if kv["tokenizer.ggml.model"] != "gpt2" or kv["tokenizer.ggml.pre"] != "gpt-4o":
        fail(f"tokenizer is {kv['tokenizer.ggml.model']}/{kv['tokenizer.ggml.pre']}, not gpt2/gpt-4o")
    L = int(kv[f"{ARCH}.block_count"])
    pattern = kv[f"{ARCH}.attention.sliding_window_pattern"]
    if len(pattern) != L:
        fail(f"sliding_window_pattern has {len(pattern)} entries for {L} layers")
    if kv[f"{ARCH}.attention.key_length"] != kv[f"{ARCH}.attention.value_length"]:
        fail("key_length and value_length differ; the graph assumes one head width")
    if int(kv[f"{ARCH}.attention.head_count"]) % int(kv[f"{ARCH}.attention.head_count_kv"]):
        fail("head_count is not a multiple of head_count_kv")
    if int(kv[f"{ARCH}.expert_gating_func"]) != 2:
        fail(f"expert_gating_func is {kv[f'{ARCH}.expert_gating_func']}, not 2 (sigmoid)")
    if not kv[f"{ARCH}.expert_weights_norm"]:
        fail("expert_weights_norm is false; the graph normalises the routing weights")
    if int(kv[f"{ARCH}.expert_used_count"]) > int(kv[f"{ARCH}.expert_count"]):
        fail("expert_used_count exceeds expert_count")
    return [i for i, p in enumerate(pattern) if not p]


def check_tensors(kv, tensors):
    want = expected_tensors(kv)
    got = {t["name"]: t for t in tensors}
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    if missing:
        fail(f"{len(missing)} tensors missing, first {missing[0]}")
    if extra:
        fail(f"{len(extra)} tensors the converter does not write, first {extra[0]}")
    for name, (dims, role) in want.items():
        t = got[name]
        if t["dims"] != dims:
            fail(f"{name} is {t['dims']}, the header implies {dims}")
        if t["type"] not in ROLE_TYPES[role]:
            tn = TYPE_NAME.get(t["type"], str(t["type"]))
            fail(f"{name} is {tn}: the engine has no {tn} kernel for {ROLE_WORDS[role]}")
    return want


def read_f32(path, data_start, t):
    n = 1
    for d in t["dims"]:
        n *= d
    with open(path, "rb") as f:
        f.seek(data_start + t["offset"])
        raw = f.read(4 * n)
    if len(raw) != 4 * n:
        fail(f"{t['name']}: the file ends inside the tensor")
    return struct.unpack("<%df" % n, raw)


def check_values(path, data_start, tensors, layers):
    by = {t["name"]: t for t in tensors}
    for il in range(layers):
        p = f"blk.{il}."
        for suffix in ("attn_resid_alpha", "attn_resid_beta", "ffn_resid_alpha", "ffn_resid_beta"):
            v = read_f32(path, data_start, by[p + suffix + ".weight"])
            if min(v) <= 0.0 or max(v) > 1.0:
                fail(f"{p}{suffix} is not in (0, 1]: the residual gate was not resolved at conversion")
        for suffix in ("attn_norm", "ffn_norm", "ffn_pre_exp_norm"):
            v = read_f32(path, data_start, by[p + suffix + ".weight"])
            mean = sum(v) / len(v)
            if abs(mean) < 0.5:
                fail(f"{p}{suffix} averages {mean:.3f}: a gain centred on zero, not the folded +1")
        q = read_f32(path, data_start, by[p + "attn_q_norm.weight"])
        if max(q) - min(q) > 1e-6 * max(1.0, abs(q[0])) or q[0] <= 0:
            fail(f"{p}attn_q_norm is not one positive constant (the converter writes qk_scale_factor)")
        k = read_f32(path, data_start, by[p + "attn_k_norm.weight"])
        if any(abs(x - 1.0) > 1e-6 for x in k):
            fail(f"{p}attn_k_norm is not ones")


def report(kv, tensors, want, globals_, data_start, path):
    L = int(kv[f"{ARCH}.block_count"])
    by = {t["name"]: t for t in tensors}
    size = os.path.getsize(path)
    bytes_of = {}
    for t in tensors:
        bytes_of[t["name"]] = g.tensor_bytes(t["type"], t["dims"], t["name"])
    experts = sum(b for n, b in bytes_of.items() if n.endswith("_exps.weight"))
    rest = sum(bytes_of.values()) - experts
    N, K = int(kv[f"{ARCH}.expert_count"]), int(kv[f"{ARCH}.expert_used_count"])
    per_token = rest - bytes_of["token_embd.weight"] + experts * K // N
    types = {}
    for t in tensors:
        key = t["name"].split(".", 2)[-1] if t["name"].startswith("blk.") else t["name"]
        types.setdefault(key, set()).add(TYPE_NAME.get(t["type"], str(t["type"])))
    print(f"{path}: Muse Spark, {L} layers, {kv[f'{ARCH}.embedding_length']} wide, "
          f"{kv[f'{ARCH}.attention.head_count']}/{kv[f'{ARCH}.attention.head_count_kv']} heads of "
          f"{kv[f'{ARCH}.attention.key_length']}, {N} experts top-{K} in a latent of "
          f"{kv[f'{ARCH}.moe_latent_size']}, window {kv[f'{ARCH}.attention.sliding_window']} on "
          f"{L - len(globals_)} layers, global layers {globals_[:4]}{'…' if len(globals_) > 4 else ''}, "
          f"vocabulary {len(kv['tokenizer.ggml.tokens'])}")
    print(f"  {len(tensors)} tensors, {size / 2**30:.2f} GiB; routed experts {experts / 2**30:.2f} GiB, "
          f"everything else {rest / 2**30:.2f} GiB; one token reads about {per_token / 2**30:.2f} GiB")
    print("  types: " + ", ".join(f"{k} {'/'.join(sorted(v))}" for k, v in sorted(types.items())
                                   if k.endswith("_exps.weight") or k in
                                   ("attn_q.weight", "attn_output.weight", "attn_gate.weight",
                                    "ffn_latent_down.weight", "token_embd.weight", "output.weight")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--quiet", action="store_true", help="print nothing on success")
    args = ap.parse_args()
    kv, tensors, data_start = read_header(args.model)
    globals_ = check_metadata(kv, tensors)
    want = check_tensors(kv, tensors)
    check_values(args.model, data_start, tensors, int(kv[f"{ARCH}.block_count"]))
    if not args.quiet:
        report(kv, tensors, want, globals_, data_start, args.model)


if __name__ == "__main__":
    main()
