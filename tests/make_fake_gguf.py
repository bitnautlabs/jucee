#!/usr/bin/env python3
import argparse
import json
import os
import struct

STR, U32, U8, F32, BOOL, U64 = 8, 4, 0, 6, 7, 10
PAD_CAP = 2 * 1024 * 1024


ARR = 9


def kv_u32s(key, values, kind=U32):
    pack = "<B" if kind in (U8, BOOL) else "<I" if kind == U32 else "<Q"
    return (struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", ARR) +
            struct.pack("<I", kind) + struct.pack("<Q", len(values)) + b"".join(struct.pack(pack, v) for v in values))


def kv(key, kind, value):
    out = struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", kind)
    if kind == STR:
        out += struct.pack("<Q", len(value)) + value.encode()
    elif kind == U32:
        out += struct.pack("<I", value)
    elif kind == U64:
        out += struct.pack("<Q", value)
    elif kind == F32:
        out += struct.pack("<f", value)
    elif kind in (U8, BOOL):
        out += struct.pack("<B", 1 if value else 0) if kind == BOOL \
            else struct.pack("<B", value)
    else:
        raise ValueError(kind)
    return out


def tensor(name, dims, ttype, offset):
    out = struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims))
    for d in dims:
        out += struct.pack("<Q", d)
    return out + struct.pack("<I", ttype) + struct.pack("<Q", offset)


def gguf(path, arch, name, blocks, ctx, tensors=487, size=0, truncate=False,
         ngram=False, layers_key="block_count", trunk=None, nextn=None,
         exps=False, stages=False, vision_sidecar=None, extra=None, ctx_kind=U32, output_head=None):
    body = kv("general.architecture", STR, arch)
    body += kv("general.name", STR, name)
    body += kv(arch + "." + layers_key, U32, blocks)
    body += kv(arch + ".context_length", ctx_kind, ctx)
    body += kv("general.file_type", U8, 10)
    pairs = 5
    table = b""
    if trunk is not None:
        body += kv(arch + ".trunk_block_count", U32, trunk)
        pairs += 1
    if nextn is not None:
        body += kv(arch + ".nextn_predict_layers", U32, nextn)
        pairs += 1
    if extra is not None:
        body += extra[0]
        pairs += extra[1]
    table = b""
    if ngram:
        body += kv("general.alignment", U32, 16384)
        table = tensor("blk.0.attn_q.weight", [64, 64], 1, 0)
        table += tensor("per_layer_token_embd.weight", [160, 1000], 30, 16384)
        tensors = 2
        pairs += 1
    if exps:
        body += kv("general.alignment", U32, 32)
        table += tensor("blk.0.attn_q.weight", [64, 64], 1, 0)
        table += tensor("blk.0.ffn_up_exps.weight", [2, 128, 256], 0, 8192)
        table += tensor("blk.0.ffn_gate_exps.weight", [2, 128, 256], 0, 4096)
        table += tensor("per_layer_token_embd.weight", [160, 1000], 30, 16384)
        table += tensor("blk.1.ffn_down_exps.weight", [2, 128, 256], 0, 14336)
        table += tensor("blk.1.ffn_gate_exps.weight", [2, 128, 256], 0, 12288)
        tensors = 6
        pairs += 1
    if stages:
        body += kv("general.alignment", U32, 32)
        table += tensor("blk.2.ffn_down_exps.weight", [8192], 0, 8192)
        table += tensor("token_embd.weight", [256], 0, 0)
        table += tensor("blk.0.attn_q.weight", [2048], 0, 1024)
        table += tensor("output.weight", [384], 0, 16896)
        table += tensor("blk.0.ffn_gate_exps.weight", [1024], 0, 3072)
        table += tensor("blk.1.attn_q.weight", [4096], 0, 4096)
        table += tensor("output_norm.weight", [128], 0, 16384)
        table += tensor("blk.1.engram_embd.weight", [4096], 0, 18432)
        tensors = 8
        pairs += 1
    if output_head is not None:
        cols, rows, kind = output_head
        table = tensor("output.weight", [cols, rows], kind, 0)
        tensors = 1
    if vision_sidecar is not None:
        body += kv(arch + ".vision.sidecar_required", BOOL, vision_sidecar)
        pairs += 1
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", tensors)
    head += struct.pack("<Q", pairs)
    data = head + body + table
    if truncate:
        data = data[:24]
    with open(path, "wb") as f:
        f.write(data)
        f.write(b"\0" * max(0, size - len(data)))
    return path


def moe(path, arch="glm5-next", name="GLM 5.3 MoE", blocks=4, ctx=8192,
        experts=256, dense=4 << 30, expert_bytes=40 << 30, count_key="expert_count", extra=None):
    body = kv("general.architecture", STR, arch)
    body += kv("general.name", STR, name)
    body += kv(arch + ".block_count", U32, blocks)
    body += kv(arch + ".context_length", U32, ctx)
    body += kv(arch + "." + count_key, U32, experts)
    body += kv("general.alignment", U32, 32)
    pairs = 6
    if extra is not None:
        body += extra[0]
        pairs += extra[1]
    table = tensor("blk.0.attn_q.weight", [64, 64], 1, 0)
    table += tensor("blk.0.ffn_gate_exps.weight", [experts, 64, 64], 0, dense)
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 2) + struct.pack("<Q", pairs)
    data = head + body + table
    start = (len(data) + 31) // 32 * 32
    with open(path, "wb") as f:
        f.write(data)
        f.truncate(start + dense + expert_bytes)
    return path


def smoke(out, cap):
    gguf(os.path.join(out, "DeepSeek-V4-Flash.gguf"), "deepseek4",
         "DeepSeek V4 Flash", 61, 163840, size=min(24 << 30, cap), ctx_kind=U64)
    gguf(os.path.join(out, "Qwen3.8-Mixed.gguf"), "qwen4exp",
         "Qwen3.8 Mixed", 48, 131072, size=min(31 << 30, cap))
    gguf(os.path.join(out, "DeepSeek-V4.1-Flash-Q2.gguf"), "deepseek41",
         "DeepSeek V4.1 Flash", 40, 1048576, tensors=1046, size=min(24 << 30, cap),
         layers_key="num_hidden_layers")
    gguf(os.path.join(out, "Muse-Spark-Open-Test.gguf"), "muse-spark",
         "Muse Spark Open", 62, 1048576, tensors=1429, size=min(2 << 20, cap))
    gguf(os.path.join(out, "Qwen3.8-Ngram.gguf"), "qwen4exp",
         "Qwen3.8 Ngram", 30, 262144, size=min(2 << 20, cap), ngram=True)
    with open(os.path.join(out, "broken.gguf"), "wb") as f:
        f.write(b"GGUF")
    with open(os.path.join(out, "not-a-model.gguf.txt"), "w") as f:
        f.write("a .txt file is never offered\n")


def console(out, cap):
    gguf(os.path.join(out, "DeepSeek-V4-Flash-Q4_K_M.gguf"), "deepseek4",
         "DeepSeek V4 Flash", 61, 163840, 487, min(23622320128, cap))
    gguf(os.path.join(out, "GLM-4.7-Air-UD-Q4_K_XL.gguf"), "glm4moe",
         "GLM 4.7 Air", 48, 131072, 612, min(57982058496, cap))
    gguf(os.path.join(out, "GLM-5.3-Flash-Q4.gguf"), "glm5-next",
         "GLM 5.3 Flash", 45, 131072, 492, min(65176698880, cap))
    gguf(os.path.join(out, "gpt-oss-120b-MXFP4.gguf"), "gptoss",
         "gpt-oss-120b", 36, 131072, 274, min(65176698880, cap))
    gguf(os.path.join(out, "partial-download.gguf"), "deepseek4",
         "half a file", 61, 163840, 487, min(4 << 20, cap), truncate=True)
    missing = os.path.join(out, "Qwen3.8-27B-Q6_K.gguf")
    if os.path.exists(missing):
        os.unlink(missing)
    with open(os.path.join(out, "README.txt"), "w") as f:
        f.write("not a model\n")


def trunk(out, cap):
    gguf(os.path.join(out, "GLM-5.3-Flash-Q4.gguf"), "glm5-next",
         "GLM 5.3 Flash", 46, 262144, 492, min(96 << 30, cap),
         trunk=45)
    gguf(os.path.join(out, "GLM-DSA-90B-Q4.gguf"), "glm-dsa",
         "GLM DSA 90B", 48, 262144, 520, min(80 << 30, cap),
         nextn=3)
    gguf(os.path.join(out, "Qwen3.8-Flash-Q4.gguf"), "qwen4exp",
         "Qwen3.8 Flash", 49, 262144, 489, min(60 << 30, cap),
         nextn=1)
    hy4(os.path.join(out, "Hy4-flash-Q4_K_M.gguf"))


HY4_STARTS = [0, 742600768, 1136996416, 1351494976, 3837094464, 6364756928, 8892419392, 11420081856,
              13569008576, 15785243968, 18312906432, 20529141824, 22678068544, 25205731008, 27447212096,
              29663447488, 32123801280, 34340036672, 36556272064, 39083934528, 41232861248, 43449096640,
              45976759104, 48192994496, 50367166912, 52894829376, 55111064768, 57327300160, 59787653952,
              62003889344, 64220124736, 66747787200, 68896713920, 71112949312, 73665857472, 75882092864,
              78031019584, 80558682048, 82774917440, 84991152832, 87451506624, 89979169088, 92506831552,
              95034494016, 97494847808, 104981024192]
HY4_DATA_BYTES = 168341640128


def hy4(path, *, arch="hy_v4_flash", namespace="hy_v4_flash", conflicting=False):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hy4_graph_bytes.json")) as f:
        shape = {k: v for k, v in json.load(f)["shape"].items() if k != "tokens"}
    fields = [(namespace + "." + k, v) for k, v in shape.items()]
    if conflicting:
        bad = {"block_count": 46, "nextn_predict_layers": 2, "attention.indexer.types": [0]}
        fields = [("hy4.block_count", shape["block_count"]),
                  ("hy4.attention.indexer.types", shape["attention.indexer.types"])]
        fields += [("hy_v4_flash." + k, bad.get(k, v)) for k, v in shape.items()]
        fields += [("hy4.nextn_predict_layers", shape["nextn_predict_layers"])]
    body = b"" if conflicting else kv("general.architecture", STR, arch)
    body += kv("general.name", STR, "HY4-Flash")
    body += kv("general.alignment", U32, 32)
    for key, v in fields:
        if isinstance(v, list):
            body += kv_u32s(key, v, U32 if max(v) < 1 << 32 else U64)
        else:
            body += kv(key, U32 if v < 1 << 32 else U64, v)
    if conflicting:
        body += kv("general.architecture", STR, arch)
    names = (["output.weight", "token_embd.weight"] + ["blk.%d.attn_norm.weight" % i for i in range(43)]
             + ["per_layer_token_embd.weight"])
    table = b"".join(tensor(n, [1], 0, o) for n, o in zip(names, HY4_STARTS))
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(names)) + struct.pack("<Q", 3 + len(fields))
    data = head + body + table
    start = (len(data) + 31) // 32 * 32
    with open(path, "wb") as f:
        f.write(data)
        f.truncate(start + HY4_DATA_BYTES)
    return path

def ergo(path, up_qt=16, down_qt=10, dense_qt=30):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ergo_graph_bytes.json")) as f:
        shape = json.load(f)["shape"]
    vocab_n = shape["tokens"]
    fields = [("ergo." + k, v) for k, v in shape.items() if k != "tokens"]
    body = kv("general.architecture", STR, "ergo")
    body += kv("general.name", STR, "Amazon Ergo")
    body += kv("general.alignment", U32, 16384)
    for key, v in fields:
        body += kv(key, U32 if v < 1 << 32 else U64, v)
    tok_key = "tokenizer.ggml.tokens"
    body += struct.pack("<Q", len(tok_key)) + tok_key.encode() + struct.pack("<IIQ", ARR, STR, vocab_n)
    body += (struct.pack("<Q", 1) + b"a") * vocab_n
    dim, head, nq, nkv = shape["embedding_length"], shape["attention.key_length"], shape["attention.head_count"], shape["attention.head_count_kv"]
    dense, shared, mid, nexp = shape["feed_forward_length"], shape["expert_shared_feed_forward_length"], shape["expert_feed_forward_length"], shape["expert_count"]
    align = 16384
    def qbytes(qtype, dims):
        if qtype == 0:
            n = 1
            for d in dims: n *= d
            return n * 4
        if qtype == 30:
            n = 1
            for d in dims: n *= d
            return n * 2
        if qtype == 8:
            return (dims[0] // 32) * 34 * dims[1] * (dims[2] if len(dims) > 2 else 1)
        if qtype == 16:
            return (dims[0] // 256) * 66 * dims[1] * (dims[2] if len(dims) > 2 else 1)
        if qtype == 10:
            return (dims[0] // 256) * 84 * dims[1] * (dims[2] if len(dims) > 2 else 1)
        if qtype == 39:
            return (dims[0] // 32) * 17 * dims[1] * (dims[2] if len(dims) > 2 else 1)
        raise ValueError(qtype)
    entries = []
    entries.append(("token_embd.weight", [dim, vocab_n], 0))
    entries.append(("output_norm.weight", [dim], 0))
    entries.append(("output.weight", [dim, vocab_n], 30))
    routed = []
    for i in range(shape["block_count"]):
        for nm in ("attn_norm", "post_attn_norm", "attn_residual", "ffn_norm", "post_ffn_norm", "ffn_residual"):
            entries.append((f"blk.{i}.{nm}.weight", [dim], 0))
        entries.append((f"blk.{i}.attn_qkv.weight", [dim, (nq + 2 * nkv) * head], dense_qt))
        entries.append((f"blk.{i}.attn_output.weight", [nq * head, dim], dense_qt))
        entries.append((f"blk.{i}.attn_q_norm.weight", [head], 0))
        entries.append((f"blk.{i}.attn_k_norm.weight", [head], 0))
        if i < shape["leading_dense_block_count"]:
            entries.append((f"blk.{i}.ffn_up.weight", [dim, dense], dense_qt))
            entries.append((f"blk.{i}.ffn_down.weight", [dense, dim], dense_qt))
        else:
            entries.append((f"blk.{i}.ffn_gate_inp.weight", [dim, nexp], 30))
            entries.append((f"blk.{i}.exp_probs_b.weight", [nexp], 0))
            entries.append((f"blk.{i}.ffn_exp_norm.weight", [dim, nexp], 0))
            entries.append((f"blk.{i}.ffn_shexp_norm.weight", [dim], 0))
            entries.append((f"blk.{i}.ffn_up_shexp.weight", [dim, shared], dense_qt))
            entries.append((f"blk.{i}.ffn_down_shexp.weight", [shared, dim], dense_qt))
            routed.append((f"blk.{i}.ffn_up_exps.weight", [dim, mid, nexp], up_qt))
            routed.append((f"blk.{i}.ffn_down_exps.weight", [mid, dim, nexp], down_qt))
    all_t = entries + routed
    off = 0
    table = b""
    for nm, dims, qt in all_t:
        table += tensor(nm, dims, qt, off)
        off += (qbytes(qt, dims) + align - 1) // align * align
    head_bytes = b"GGUF" + struct.pack("<IQQ", 3, len(all_t), 4 + len(fields))
    data = head_bytes + body + table
    start = (len(data) + align - 1) // align * align
    with open(path, "wb") as f:
        f.write(data)
        f.truncate(start + off)
    return path


def ergo_dspark(path, q8=True):
    dim, ff, nh, nkv, hd, vocab, rank, layers = 8192, 16384, 64, 8, 128, 262144, 256, 5
    targets = [1, 16, 31, 46, 61]
    align = 32
    kvs = [
        kv("general.architecture", STR, "dspark"),
        kv("general.name", STR, "Ergo-DSpark"),
        kv("general.alignment", U32, align),
        kv("dspark.block_count", U32, layers),
        kv("dspark.embedding_length", U32, dim),
        kv("dspark.feed_forward_length", U32, ff),
        kv("dspark.attention.head_count", U32, nh),
        kv("dspark.attention.head_count_kv", U32, nkv),
        kv("dspark.attention.key_length", U32, hd),
        kv("dspark.attention.layer_norm_rms_epsilon", F32, 1e-12),
        kv("dspark.attention.sliding_window", U32, 32768),
        kv("dspark.attention.causal", BOOL, True),
        kv("dspark.rope.freq_base", F32, 1000000.0),
        kv("dspark.vocab_size", U32, vocab),
        kv("dspark.block_size", U32, 8),
        kv("dspark.mask_token_id", U32, 4),
        kv_u32s("dspark.target_layer_ids", targets),
        kv("dspark.target_layer_count", U32, 64),
        kv("dspark.target_embedding_length", U32, dim),
        kv("dspark.markov.rank", U32, rank),
        kv("dspark.confidence.with_markov", BOOL, True),
        kv("dspark.sample_from_anchor", BOOL, True),
    ]
    qt_m = 8 if q8 else 30
    def qbytes(qt, dims):
        n = 1
        for d in dims: n *= d
        if qt == 0: return n * 4
        if qt == 30: return n * 2
        if qt == 8: return (n // 32) * 34
        raise ValueError(qt)
    entries = [
        ("dflash.fc.weight", [len(targets) * dim, dim], qt_m),
        ("dflash.hidden_norm.weight", [dim], 0),
        ("dflash.output_norm.weight", [dim], 0),
        ("dspark.markov.w1.weight", [rank, vocab], 30),
        ("dspark.markov.w2.weight", [rank, vocab], 30),
        ("dspark.confidence.proj.weight", [dim + rank], 0),
        ("dspark.confidence.proj.bias", [1], 0),
    ]
    for i in range(layers):
        entries += [
            (f"blk.{i}.attn_norm.weight", [dim], 0),
            (f"blk.{i}.ffn_norm.weight", [dim], 0),
            (f"blk.{i}.attn_q.weight", [dim, nh * hd], qt_m),
            (f"blk.{i}.attn_k.weight", [dim, nkv * hd], qt_m),
            (f"blk.{i}.attn_v.weight", [dim, nkv * hd], qt_m),
            (f"blk.{i}.attn_output.weight", [nh * hd, dim], qt_m),
            (f"blk.{i}.attn_q_norm.weight", [hd], 0),
            (f"blk.{i}.attn_k_norm.weight", [hd], 0),
            (f"blk.{i}.ffn_gate.weight", [dim, ff], qt_m),
            (f"blk.{i}.ffn_up.weight", [dim, ff], qt_m),
            (f"blk.{i}.ffn_down.weight", [ff, dim], qt_m),
        ]
    off = 0
    table = b""
    for nm, dims, qt in entries:
        table += tensor(nm, dims, qt, off)
        off += (qbytes(qt, dims) + align - 1) // align * align
    body = b"".join(kvs)
    head_bytes = b"GGUF" + struct.pack("<IQQ", 3, len(entries), len(kvs))
    data = head_bytes + body + table
    start = (len(data) + align - 1) // align * align
    with open(path, "wb") as f:
        f.write(data)
        f.truncate(start + off)
    return path


def exps(out, cap):
    gguf(os.path.join(out, "DeepSeek-V4.1-Flash-Exps.gguf"), "deepseek41",
         "DeepSeek V4.1 Flash", 40, 1048576, size=min(2 << 20, cap),
         layers_key="num_hidden_layers", exps=True)


def stages(out, cap):
    gguf(os.path.join(out, "DeepSeek-V4.1-Stages.gguf"), "deepseek41",
         "DeepSeek V4.1 Stages", 3, 1048576, size=min(2 << 20, cap),
         layers_key="num_hidden_layers", stages=True)


def slots(out, cap):
    arch = "deepseek41"
    body = kv("general.architecture", STR, arch)
    body += kv("general.name", STR, "DeepSeek V4.1 Slots")
    body += kv(arch + ".block_count", U32, 3)
    body += kv(arch + ".context_length", U32, 8192)
    body += kv(arch + ".expert_count", U32, 4)
    body += kv("general.alignment", U32, 32)
    table = tensor("blk.0.ffn_gate_exps.weight", [512, 64, 4], 12, 0)
    table += tensor("blk.0.ffn_up_exps.weight", [512, 64, 4], 12, 73728)
    table += tensor("blk.0.ffn_down_exps.weight", [512, 64, 4], 12, 147456)
    table += tensor("blk.1.ffn_gate_exps.weight", [512, 64, 4], 8, 221184)
    table += tensor("blk.1.ffn_up_exps.weight", [512, 64, 4], 8, 360448)
    table += tensor("blk.1.ffn_down_exps.weight", [64, 512, 4], 39, 499712)
    table += tensor("blk.2.ffn_gate_exps.weight", [512, 64, 4], 12, 569344)
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 7) + struct.pack("<Q", 6)
    data = head + body + table
    start = (len(data) + 31) // 32 * 32
    with open(os.path.join(out, "DeepSeek-V4.1-Slots.gguf"), "wb") as f:
        f.write(data)
        f.truncate(start + 643072)

    arch = "glm5-next"
    body = kv("general.architecture", STR, arch)
    body += kv(arch + ".block_count", U32, 7)
    body += kv(arch + ".trunk_block_count", U32, 6)
    body += kv(arch + ".nextn_predict_layers", U32, 1)
    body += kv(arch + ".leading_dense_block_count", U32, 1)
    body += kv(arch + ".expert_count", U32, 4)
    table = b""
    offset = 0
    for layer, types in enumerate(((10, 10, 10), (10, 10, 10), (16, 16, 10),
                                   (8, 8, 8), (10, 10, 10), (10, 10, 10), (10, 10, 10))):
        for role, kind in zip(("gate", "up", "down"), types):
            table += tensor(f"blk.{layer}.ffn_{role}_exps.weight", [512, 64, 4], kind, offset)
            offset += 4 * {8: 34816, 10: 10752, 16: 8448}[kind]
    data = b"GGUF" + struct.pack("<IQQ", 3, 21, 6) + body + table
    start = (len(data) + 31) // 32 * 32
    with open(os.path.join(out, "GLM-5.3-Flash-Slots.gguf"), "wb") as f:
        f.write(data)
        f.truncate(start + offset)


def cache(out, cap):
    glm = (kv("glm5-next.attention.kv_lora_rank", U32, 512) + kv("glm5-next.attention.rope_dimension_count", U32, 0) +
           kv("glm5-next.attention.indexer.key_length", U32, 128) + kv("glm5-next.attention.indexer.pool_size", U32, 4) +
           kv("glm5-next.linear_attention.head_count", U32, 64) + kv("glm5-next.embedding_length", U32, 4096), 6)
    gguf(os.path.join(out, "GLM-5.3-Flash-Cache.gguf"), "glm5-next", "GLM 5.3 Flash Cache", 46, 1048576,
         size=min(2 << 20, cap), trunk=45, extra=glm)
    ratios = [0, 0] + [4 if i % 2 == 0 else 128 for i in range(41)]
    v4 = (kv("deepseek4.attention.key_length", U32, 512) + kv("deepseek4.attention.sliding_window", U32, 128) +
          kv("deepseek4.attention.indexer.key_length", U32, 128) + kv_u32s("deepseek4.attention.compress_ratios", ratios) +
          kv("deepseek4-vision.attention.key_length", U32, 64) + kv("deepseek4.embedding_length", U32, 4096), 6)
    gguf(os.path.join(out, "DeepSeek-V4-Cache.gguf"), "deepseek4", "DeepSeek V4 Cache", 43, 1048576,
         size=min(2 << 20, cap), nextn=1, extra=v4)
    vocab = ["<think>"] + ["a"] * 65535 + ["<think>", "</tool_response>", "<think>", "b"]
    key = "tokenizer.ggml.tokens"
    tokens = struct.pack("<Q", len(key)) + key.encode() + struct.pack("<IIQ", ARR, STR, len(vocab))
    tokens += b"".join(struct.pack("<Q", len(s)) + s.encode() for s in vocab)
    qw = (kv("qwen4exp.attention.head_count_kv", U32, 2) + kv("qwen4exp.attention.key_length", U32, 256) +
          kv("qwen4exp.attention.indexer.key_length", U32, 128) + kv("qwen4exp.full_attention_interval", U32, 4) +
          kv("qwen4exp.embedding_length", U32, 2560) + tokens, 6)
    gguf(os.path.join(out, "Qwen3.8-Cache.gguf"), "qwen4exp", "Qwen 3.8 Cache", 49, 262144,
         size=min(2 << 20, cap), nextn=1, extra=qw, output_head=(2560, len(vocab), 8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--set", choices=["smoke", "console", "trunk", "exps", "stages", "slots", "cache"], required=True)
    ap.add_argument("--full", action="store_true",
                    help="pad files to their real sizes instead of 2 MiB")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cap = (1 << 40) if a.full else PAD_CAP
    sets = {"smoke": smoke, "console": console, "trunk": trunk, "exps": exps, "stages": stages, "slots": slots,
            "cache": cache}
    sets[a.set](a.out, cap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
