#!/usr/bin/env python3
"""Validate an official Qwen3.5 safetensors snapshot (0.8B/2B/4B) for conversion.

Checks the text-config conformance table, the exact text tensor inventory
(names, shapes, dtypes), the tokenizer files, and the stripped extra scopes
(vision tower and MTP block). The converter refuses to run when this fails.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys

DTYPE_BYTES = {
    "BOOL": 1,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
MTP_RE = re.compile(r"^mtp\.(.+)$")

TEXT_ROOT = "model.language_model"


def fail(message):
    raise ValueError(message)


def checked_product(values, label):
    result = 1
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            fail(f"{label}: invalid shape dimension {value!r}")
        result *= value
        if result > (1 << 63) - 1:
            fail(f"{label}: tensor element count overflows int64")
    return result


def load_safetensors_header(path):
    try:
        file_size = os.path.getsize(path)
        with open(path, "rb") as fp:
            header_length = struct.unpack("<Q", fp.read(8))[0]
            if header_length > (1 << 31) - 1:
                fail(f"{path}: header length overflow")
            header = fp.read(header_length)
        document = json.loads(header.decode("utf-8"))
    except (OSError, ValueError) as error:
        fail(f"{path}: invalid safetensors header: {error}")
    if not isinstance(document, dict):
        fail(f"{path}: header is not an object")

    payload_size = file_size - 8 - header_length
    tensors = {}
    spans = []
    for name, entry in document.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            fail(f"{path}: bad metadata for {name}")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if dtype not in DTYPE_BYTES:
            fail(f"{path}: unsupported dtype {dtype!r} for {name}")
        if not isinstance(shape, list):
            fail(f"{path}: invalid shape for {name}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(value, int) or isinstance(value, bool) for value in offsets)
        ):
            fail(f"{path}: invalid data offsets for {name}")
        start, end = offsets
        if start < 0 or end < start or end > payload_size:
            fail(f"{path}: out-of-range data offsets for {name}")
        nbytes = checked_product(shape, name) * DTYPE_BYTES[dtype]
        if end - start != nbytes:
            fail(f"{path}: byte count mismatch for {name}: {end - start} != {nbytes}")
        tensors[name] = {
            "dtype": dtype,
            "shape": shape,
            "offset": 8 + header_length + start,
            "nbytes": nbytes,
        }
        spans.append((start, end, name))

    cursor = 0
    for start, end, name in sorted(spans):
        if start != cursor:
            fail(f"{path}: gap or overlap before {name}: {start} != {cursor}")
        cursor = end
    if cursor != payload_size:
        fail(f"{path}: unclaimed payload bytes: {payload_size - cursor}")
    return tensors


def expect(actual, expected, label):
    if actual != expected:
        fail(f"{label}: got {actual!r}, expected {expected!r}")


def product(values):
    result = 1
    for value in values:
        result *= int(value)
    return result


def load_config(snapshot):
    path = os.path.join(snapshot, "config.json")
    if not os.path.isfile(path):
        fail(f"snapshot missing config.json at {snapshot}")
    with open(path, "r") as fp:
        return json.load(fp)


def validate_weight_map(weight_map, config):
    expected = expected_text_tensors(config)
    text = {}
    visual = {}
    mtp = {}
    unknown = {}
    for name in weight_map:
        if name.startswith(f"{TEXT_ROOT}."):
            text[name] = weight_map[name]
        elif name.startswith("model.visual."):
            visual[name] = weight_map[name]
        elif MTP_RE.match(name):
            mtp[name] = weight_map[name]
        else:
            unknown[name] = weight_map[name]
    if unknown:
        fail(f"unknown snapshot tensors: {sorted(unknown)[:5]}")
    missing = sorted(set(expected) - set(text))
    if missing:
        fail(f"missing official text tensors: {missing[:5]} ({len(missing)} total)")
    unexpected = sorted(set(text) - set(expected))
    if unexpected:
        fail(f"unexpected official text tensors: {unexpected[:5]} ({len(unexpected)} total)")
    if "lm_head.weight" in weight_map:
        fail("snapshot declares lm_head.weight despite tie_word_embeddings")
    return text, visual, mtp


def validate_config(config):
    text = config.get("text_config")
    if not isinstance(text, dict):
        fail("config.json: missing text_config object")
    expect(config.get("model_type"), "qwen3_5", "config.json model_type")
    expect(config.get("architectures"), ["Qwen3_5ForConditionalGeneration"], "config.json architectures")

    required = {
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "eos_token_id": 248044,
        "rms_norm_eps": 1e-6,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 4,
        "mtp_num_hidden_layers": 1,
        "tie_word_embeddings": True,
        "attn_output_gate": True,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_only_layers": [],
    }
    for key, value in required.items():
        expect(text.get(key), value, f"text_config.{key}")

    hidden = text.get("hidden_size")
    inter = text.get("intermediate_size")
    if not isinstance(hidden, int) or isinstance(hidden, bool) or \
            hidden < 256 or hidden % 32:
        fail(f"text_config.hidden_size: {hidden!r} not a positive multiple of 32")
    if not isinstance(inter, int) or isinstance(inter, bool) or \
            inter < 256 or inter % 32:
        fail(f"text_config.intermediate_size: {inter!r} not a positive multiple of 32")
    num_layers = text.get("num_hidden_layers")
    if not isinstance(num_layers, int) or isinstance(num_layers, bool) or \
            not 1 <= num_layers <= 64:
        fail(f"text_config.num_hidden_layers: {num_layers!r} outside 1..64"
             " (DS4 runtime layer cap)")

    rope = text.get("rope_parameters")
    if not isinstance(rope, dict):
        fail("text_config.rope_parameters: missing")
    expect(rope.get("rope_type"), "default", "rope_parameters.rope_type")
    expect(rope.get("rope_theta"), 10000000, "rope_parameters.rope_theta")
    expect(rope.get("partial_rotary_factor"), 0.25, "rope_parameters.partial_rotary_factor")
    expect(rope.get("mrope_interleaved"), True, "rope_parameters.mrope_interleaved")
    expect(rope.get("mrope_section"), [11, 11, 10], "rope_parameters.mrope_section")

    layer_types = text.get("layer_types")
    if not isinstance(layer_types, list) or len(layer_types) != num_layers:
        fail(f"text_config.layer_types: expected {num_layers} entries")
    interval = text.get("full_attention_interval")
    if not isinstance(interval, int) or isinstance(interval, bool) or interval < 1:
        fail(f"text_config.full_attention_interval: invalid {interval!r}")
    if "full_attention" not in layer_types:
        fail("text_config.layer_types contains no full_attention layer")
    for index, kind in enumerate(layer_types):
        if kind not in ("linear_attention", "full_attention"):
            fail(f"layer_types[{index}]: unknown kind")
        want = "full_attention" if (index + 1) % interval == 0 else "linear_attention"
        if kind != want:
            fail(f"layer_types[{index}]: {kind} violates interval-{interval} mix")

    expect(text.get("num_attention_heads") * text.get("head_dim") % 2, 0,
           "rotary divisibility")

    return text


def expected_text_tensors(config):
    hidden = config["hidden_size"]
    inter = config["intermediate_size"]
    vocab = config["vocab_size"]
    key_heads = config["linear_num_key_heads"]
    key_dim = config["linear_key_head_dim"]
    value_heads = config["linear_num_value_heads"]
    value_dim = config["linear_value_head_dim"]
    n_head = config["num_attention_heads"]
    n_kv = config["num_key_value_heads"]
    head_dim = config["head_dim"]
    conv = config["linear_conv_kernel_dim"]
    layers = config["layer_types"]
    k_total = key_heads * key_dim
    v_total = value_heads * value_dim

    expected = {}

    def add(name, shape, dtype):
        if name in expected:
            fail(f"expected tensor {name!r} registered twice")
        expected[name] = {"shape": shape, "dtype": dtype}

    add(f"{TEXT_ROOT}.embed_tokens.weight", [vocab, hidden], "BF16")
    add(f"{TEXT_ROOT}.norm.weight", [hidden], "BF16")

    for il, kind in enumerate(layers):
        base = f"{TEXT_ROOT}.layers.{il}."
        add(base + "input_layernorm.weight", [hidden], "BF16")
        add(base + "post_attention_layernorm.weight", [hidden], "BF16")
        add(base + "mlp.gate_proj.weight", [inter, hidden], "BF16")
        add(base + "mlp.up_proj.weight", [inter, hidden], "BF16")
        add(base + "mlp.down_proj.weight", [hidden, inter], "BF16")
        if kind == "linear_attention":
            add(base + "linear_attn.in_proj_qkv.weight", [3 * k_total, hidden], "BF16")
            add(base + "linear_attn.in_proj_z.weight", [v_total, hidden], "BF16")
            add(base + "linear_attn.in_proj_a.weight", [value_heads, hidden], "BF16")
            add(base + "linear_attn.in_proj_b.weight", [value_heads, hidden], "BF16")
            add(base + "linear_attn.conv1d.weight", [3 * k_total, 1, conv], "BF16")
            add(base + "linear_attn.dt_bias", [value_heads], "BF16")
            add(base + "linear_attn.A_log", [value_heads], "F32")
            add(base + "linear_attn.norm.weight", [key_dim], "F32")
            add(base + "linear_attn.out_proj.weight", [hidden, v_total], "BF16")
        else:
            add(base + "self_attn.q_proj.weight", [2 * n_head * head_dim, hidden], "BF16")
            add(base + "self_attn.k_proj.weight", [n_kv * head_dim, hidden], "BF16")
            add(base + "self_attn.v_proj.weight", [n_kv * head_dim, hidden], "BF16")
            add(base + "self_attn.o_proj.weight", [hidden, n_head * head_dim], "BF16")
            add(base + "self_attn.q_norm.weight", [head_dim], "BF16")
            add(base + "self_attn.k_norm.weight", [head_dim], "BF16")
    return expected


def validate_tokenizers(snapshot):
    paths = {
        "tokenizer.json": os.path.join(snapshot, "tokenizer.json"),
        "tokenizer_config.json": os.path.join(snapshot, "tokenizer_config.json"),
        "vocab.json": os.path.join(snapshot, "vocab.json"),
        "merges.txt": os.path.join(snapshot, "merges.txt"),
        "chat_template.jinja": os.path.join(snapshot, "chat_template.jinja"),
    }
    missing = [name for name, path in paths.items() if not os.path.isfile(path)]
    if missing:
        fail(f"snapshot missing tokenizer files: {missing}")

    with open(paths["tokenizer.json"], "r") as fp:
        tokenizer = json.load(fp)
    model = tokenizer.get("model") or {}
    expect(model.get("type"), "BPE", "tokenizer.json model type")
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        fail("tokenizer.json model.vocab is empty")
    expect(len(vocab), 248044, "tokenizer.json BPE vocab size")
    merges = model.get("merges")
    if not isinstance(merges, (list, tuple)) or not merges:
        fail("tokenizer.json model.merges is empty")
    expect(len(merges), 247587, "tokenizer.json merge count")
    expect(tokenizer.get("version"), "1.0", "tokenizer.json version")

    with open(paths["tokenizer_config.json"], "r") as fp:
        tokenizer_config = json.load(fp)
    expect(tokenizer_config.get("eos_token"), "<|im_end|>", "tokenizer_config eos_token")
    expect(tokenizer_config.get("bos_token"), None, "tokenizer_config bos_token")
    expect(tokenizer_config.get("pad_token"), "<|endoftext|>", "tokenizer_config pad_token")
    added = tokenizer_config.get("added_tokens_decoder")
    if not isinstance(added, dict) or not added:
        fail("tokenizer_config added_tokens_decoder is empty")

    with open(paths["vocab.json"], "r") as fp:
        vocab_json = json.load(fp)
    expect(len(vocab_json), len(vocab), "vocab.json vs tokenizer.json vocab size")
    expect(vocab_json == vocab, True, "vocab.json must match tokenizer.json vocab")

    merges_txt = []
    with open(paths["merges.txt"], "r") as fp:
        for line in fp:
            if line.startswith("#version"):
                continue
            parts = line.rstrip("\n").split(" ")
            if len(parts) == 2:
                merges_txt.append(parts)
            elif line.strip():
                fail(f"merges.txt: unexpected line {line.rstrip()!r}")
    expect(len(merges_txt), len(merges), "merges.txt vs tokenizer.json merge count")

    with open(paths["chat_template.jinja"], "r") as fp:
        template = fp.read()
    if not template.strip():
        fail("chat_template.jinja is empty")
    return {
        "vocab": len(vocab),
        "merges": len(merges),
        "template_chars": len(template),
    }


def validate_snapshot(snapshot):
    config = load_config(snapshot)
    text_config = validate_config(config)

    index_path = os.path.join(snapshot, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        fail(f"snapshot missing model.safetensors.index.json at {snapshot}")
    with open(index_path, "r") as fp:
        index = json.load(fp)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        fail("weight_map is empty")

    text, visual, mtp = validate_weight_map(weight_map, text_config)

    shard_names = sorted(set(weight_map.values()))
    shard_tensors = {}
    for shard in shard_names:
        path = os.path.join(snapshot, shard)
        if not os.path.isfile(path):
            fail(f"snapshot missing shard file {shard}")
        shard_tensors[shard] = load_safetensors_header(path)

    total_bytes = 0
    expected = expected_text_tensors(text_config)
    for shard, header in shard_tensors.items():
        names = set(header)
        if names != set(name for name, shard_name in weight_map.items()
                        if shard_name == shard):
            fail(f"{shard}: header does not match weight_map")
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            if name in expected:
                expect(entry["shape"], expected[name]["shape"], f"{name} shape")
                if entry["dtype"] != expected[name]["dtype"]:
                    fail(f"{name}: dtype {entry['dtype']!r} not {expected[name]['dtype']!r}")
            total_bytes += entry["nbytes"]

    tokenizer_summary = validate_tokenizers(snapshot)
    return {
        "snapshot": os.path.abspath(snapshot),
        "shards": shard_names,
        "text_tensors": len(text),
        "visual_tensors": len(visual),
        "mtp_tensors": len(mtp),
        "total_payload_gib": round(total_bytes / 1024 ** 3, 3),
        "tokenizer": tokenizer_summary,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", nargs="?",
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "data", "qwen35-08b"),
                        help="official Qwen3.5 snapshot directory")
    parser.add_argument("--json", action="store_true", help="emit a JSON summary")
    args = parser.parse_args(argv)
    try:
        summary = validate_snapshot(args.snapshot)
    except ValueError as error:
        print(f"qwen35-manifest: FAIL: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(f"qwen35-manifest: OK: {summary['text_tensors']} text tensors, "
              f"{summary['visual_tensors']} visual (stripped), "
              f"{summary['mtp_tensors']} MTP (stripped), "
              f"{summary['total_payload_gib']} GiB, "
              f"vocab {summary['tokenizer']['vocab']}, "
              f"merges {summary['tokenizer']['merges']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
