import os
import struct

U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
SCALAR = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
          F32: "<f", BOOL: "<B", U64: "<Q", I64: "<q", F64: "<d"}
LAYOUT = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 10: (256, 84), 11: (256, 110),
          12: (256, 144), 14: (256, 210), 16: (256, 66), 2: (32, 18)}
F32_T, F16_T, Q8_0, Q2_K, Q3_K, Q4_K, Q6_K, IQ2_XXS, BF16, Q4_0 = 0, 1, 8, 10, 11, 12, 14, 16, 30, 2


def _str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _value(t, v):
    if t == STR:
        return _str(v)
    if t == ARR:
        et, items = v
        out = struct.pack("<IQ", et, len(items))
        return out + b"".join(_value(et, x) for x in items)
    return struct.pack(SCALAR[t], v)


def kv_bytes(kvs):
    return b"".join(_str(k) + struct.pack("<I", t) + _value(t, v) for k, t, v in kvs)


def tensor_bytes(ttype, dims):
    elems, size = LAYOUT[ttype]
    n = 1
    for d in dims:
        n *= d
    assert n % elems == 0, (ttype, dims)
    return n // elems * size


def write_gguf(path, kvs, tensors, alignment=32, version=3):
    infos = b""
    data = b""
    off = 0
    for name, dims, ttype, payload in tensors:
        nbytes = tensor_bytes(ttype, dims)
        if payload is None:
            payload = (name.encode("utf-8") * (nbytes // max(1, len(name)) + 1))[:nbytes]
        assert len(payload) == nbytes, (name, len(payload), nbytes)
        infos += _str(name) + struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<IQ", ttype, off)
        data += payload
        pad = (alignment - len(data) % alignment) % alignment
        data += b"\0" * pad
        off = len(data)
    head = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kvs)) + kv_bytes(kvs) + infos
    head += b"\0" * ((alignment - len(head) % alignment) % alignment)
    with open(path, "wb") as f:
        f.write(head + data)
    return path


def write_split(directory, base, kvs, shards, alignment=32):
    count = len(shards) + 1
    total = sum(len(s) for s in shards)
    paths = []
    for i in range(count):
        split_kvs = [("split.no", U16, i), ("split.count", U16, count),
                     ("split.tensors.count", I32, total)]
        if i == 0:
            file_kvs = kvs + split_kvs
            tensors = []
        else:
            file_kvs = [("general.architecture", STR, "muse-spark")] + split_kvs
            tensors = shards[i - 1]
        path = os.path.join(directory, f"{base}-{i + 1:05d}-of-{count:05d}.gguf")
        write_gguf(path, file_kvs, tensors, alignment)
        paths.append(path)
    return paths


def muse_kvs(layers=2, embd=64, heads=4, kv_heads=2, head_dim=16, experts=4, used=2,
             latent=32, ff=256, vocab=256, window=8):
    pattern = [not (i % 4 == 1) for i in range(layers)]
    tokens = [f"t{i}" for i in range(vocab)]
    kvs = [
        ("general.architecture", STR, "muse-spark"),
        ("general.name", STR, "Muse Spark Open test"),
        ("muse-spark.block_count", U32, layers),
        ("muse-spark.context_length", U32, 4096),
        ("muse-spark.embedding_length", U32, embd),
        ("muse-spark.feed_forward_length", U32, 2 * embd),
        ("muse-spark.attention.head_count", U32, heads),
        ("muse-spark.attention.head_count_kv", U32, kv_heads),
        ("muse-spark.attention.key_length", U32, head_dim),
        ("muse-spark.attention.value_length", U32, head_dim),
        ("muse-spark.attention.layer_norm_rms_epsilon", F32, 1e-5),
        ("muse-spark.post_norm_epsilon", F32, 1e-8),
        ("muse-spark.attention.sliding_window", U32, window),
        ("muse-spark.attention.sliding_window_pattern", ARR, (BOOL, [1 if p else 0 for p in pattern])),
        ("muse-spark.rope.freq_base", F32, 500000.0),
        ("muse-spark.rope.freq_base_swa", F32, 500000.0),
        ("muse-spark.expert_count", U32, experts),
        ("muse-spark.expert_used_count", U32, used),
        ("muse-spark.moe_latent_size", U32, latent),
        ("muse-spark.expert_feed_forward_length", U32, ff),
        ("muse-spark.expert_gating_func", U32, 2),
        ("muse-spark.expert_weights_norm", BOOL, 1),
        ("muse-spark.expert_weights_scale", F32, 1.0),
        ("muse-spark.logit_scale", F32, 0.1767766922712326),
        ("muse-spark.final_logit_softcapping", F32, 20.0),
        ("tokenizer.ggml.model", STR, "gpt2"),
        ("tokenizer.ggml.pre", STR, "gpt-4o"),
        ("tokenizer.ggml.tokens", ARR, (STR, tokens)),
        ("tokenizer.ggml.token_type", ARR, (I32, [1] * vocab)),
        ("tokenizer.ggml.merges", ARR, (STR, ["a b"])),
        ("tokenizer.ggml.bos_token_id", U32, 1),
        ("tokenizer.ggml.eos_token_id", U32, 2),
        ("tokenizer.ggml.eot_token_id", U32, 3),
        ("tokenizer.ggml.add_bos_token", BOOL, 1),
    ]
    shape = dict(layers=layers, embd=embd, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
                 experts=experts, used=used, latent=latent, ff=ff, vocab=vocab)
    return kvs, shape


def f32(values):
    return struct.pack("<%df" % len(values), *values)


def muse_layer_tensors(il, s, expert_type=IQ2_XXS, dense_type=Q8_0):
    E, L, FF, N = s["embd"], s["latent"], s["ff"], s["experts"]
    QD, KD, D = s["heads"] * s["head_dim"], s["kv_heads"] * s["head_dim"], s["head_dim"]
    p = f"blk.{il}."
    return [
        (p + "attn_norm.weight", [E], F32_T, f32([1.0 + 0.01 * i for i in range(E)])),
        (p + "attn_q.weight", [E, QD], dense_type, None),
        (p + "attn_k.weight", [E, KD], dense_type, None),
        (p + "attn_v.weight", [E, KD], dense_type, None),
        (p + "attn_gate.weight", [E, QD], dense_type, None),
        (p + "attn_output.weight", [QD, E], dense_type, None),
        (p + "attn_q_norm.weight", [D], F32_T, f32([5.4730064863875] * D)),
        (p + "attn_k_norm.weight", [D], F32_T, f32([1.0] * D)),
        (p + "attn_resid_alpha.weight", [E], F32_T, f32([0.7] * E)),
        (p + "attn_resid_beta.weight", [E], F32_T, f32([0.6] * E)),
        (p + "ffn_norm.weight", [E], F32_T, f32([1.0] * E)),
        (p + "ffn_gate_inp.weight", [E, N], F32_T, f32([0.01] * (E * N))),
        (p + "exp_probs_b.bias", [N], F32_T, f32([0.0] * N)),
        (p + "ffn_latent_down.weight", [E, L], dense_type, None),
        (p + "ffn_pre_exp_norm.weight", [L], F32_T, f32([1.0] * L)),
        (p + "ffn_gate_exps.weight", [L, FF, N], expert_type, None),
        (p + "ffn_up_exps.weight", [L, FF, N], expert_type, None),
        (p + "ffn_down_exps.weight", [FF, L, N], expert_type, None),
        (p + "ffn_post_exp_norm.weight", [L], F32_T, f32([1.0] * L)),
        (p + "ffn_latent_up.weight", [L, E], dense_type, None),
        (p + "post_ffw_norm.weight", [E], F32_T, f32([1.0] * E)),
        (p + "ffn_resid_alpha.weight", [E], F32_T, f32([0.8] * E)),
        (p + "ffn_resid_beta.weight", [E], F32_T, f32([0.5] * E)),
    ]


def muse_outer_tensors(s, embd_type=Q4_K, head_type=Q6_K):
    E, V = s["embd"], s["vocab"]
    return [("token_embd.weight", [E, V], embd_type, None),
            ("output_norm.weight", [E], F32_T, f32([1.0] * E)),
            ("output.weight", [E, V], head_type, None)]


def muse_split(directory, base="Muse-Spark-Open-test-UD-IQ2_XXS", data_shards=3, **kw):
    kvs, s = muse_kvs(**kw)
    tensors = muse_outer_tensors(s)[:1]
    for il in range(s["layers"]):
        tensors += muse_layer_tensors(il, s)
    tensors += muse_outer_tensors(s)[1:]
    per = (len(tensors) + data_shards - 1) // data_shards
    shards = [tensors[i:i + per] for i in range(0, len(tensors), per)]
    return write_split(directory, base, kvs, shards), tensors, kvs, s
