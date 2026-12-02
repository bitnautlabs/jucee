#!/usr/bin/env python3
"""Build DwarfStar Qwen3.5 draft GGUF files (0.8B/2B/4B) from official HF weights.

Recipes:
  ref    — exact BF16/F32 pass-through (numerical parity oracle artifact)
  q4km   — Q4_K for large 2D matrices, BF16 for the small low-rank GDN
           projections, F32 for every 1D vector and the depthwise conv1d

The output is a support draft GGUF; the vision tower and MTP block are
dropped. Tensor names and orientations follow the DS4 GLM conventions:
2D matrices are stored [in_dim, out_dim], 1D vectors are F32, and the fused
GDN depthwise conv1d weight is stored [kernel_width, channels]. The tokenizer
section is synthesized from the official tokenizer files; tokenizer.json
remains the byte-level source of truth for token strings and merge ranks.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import time

import numpy as np

from glm53_quantize import (
    GGUF_ALIGNMENT,
    GGUF_ARRAY,
    GGUF_STRING,
    QTYPE_BF16,
    QTYPE_F32,
    QTYPE_Q4_K,
    QTYPE_NAMES,
    Quantizer,
    SourceDB,
    TensorPlan,
    align,
    kv_bool,
    kv_f32,
    kv_string,
    kv_u32,
    kv_u32_array,
    kv_u64,
    pack_string,
    print_plan,
    qtype_nbytes,
    tensor_header,
)
import qwen35_manifest

TEXT_ROOT = qwen35_manifest.TEXT_ROOT
QWEN35_PREFIX = "qwen35"


def fail(message):
    raise ValueError(message)


def kv_string_array(key, values):
    return (
        pack_string(key)
        + struct.pack("<II", GGUF_ARRAY, GGUF_STRING)
        + struct.pack("<Q", len(values))
        + b"".join(pack_string(value) for value in values)
    )


def qwen_recipe_qtype(name, shape, recipe, role):
    if role == "gdn_conv":
        return QTYPE_F32
    if len(shape) == 1:
        return QTYPE_F32
    if len(shape) == 2:
        if recipe == "ref":
            return QTYPE_BF16
        if recipe == "q4km":
            return QTYPE_Q4_K if shape[0] % 256 == 0 else QTYPE_BF16
        fail(f"unknown recipe {recipe!r}")
    fail(f"{name}: unsupported rank {len(shape)}")


def build_plan(db, config, recipe):
    expected = qwen35_manifest.expected_text_tensors(config)
    plan = []
    seen = set()
    key_heads = config["linear_num_key_heads"]
    key_dim = config["linear_key_head_dim"]
    conv = config["linear_conv_kernel_dim"]

    def add(gguf_name, source, role, shape=None):
        if gguf_name in seen:
            fail(f"duplicate GGUF tensor name {gguf_name!r}")
        seen.add(gguf_name)
        source_shape = db.info(source)["shape"]
        target_shape = tuple(shape) if shape is not None else tuple(reversed(source_shape))
        if qwen35_manifest.product(target_shape) != qwen35_manifest.product(source_shape):
            fail(f"{gguf_name}: shape {target_shape} does not preserve {source_shape}")
        qtype = qwen_recipe_qtype(gguf_name, target_shape, recipe, role)
        item = TensorPlan(gguf_name, target_shape, qtype, role, source)
        item.nbytes = qtype_nbytes(qtype, target_shape)
        plan.append(item)

    add("token_embd.weight", f"{TEXT_ROOT}.embed_tokens.weight", "embedding")
    add("output_norm.weight", f"{TEXT_ROOT}.norm.weight", "final_norm")

    for il, kind in enumerate(config["layer_types"]):
        base = f"{TEXT_ROOT}.layers.{il}."
        gguf_base = f"blk.{il}."
        add(gguf_base + "attn_norm.weight", base + "input_layernorm.weight", "norm")
        add(gguf_base + "ffn_norm.weight", base + "post_attention_layernorm.weight", "norm")
        add(gguf_base + "ffn_gate.weight", base + "mlp.gate_proj.weight", "dense_ffn")
        add(gguf_base + "ffn_up.weight", base + "mlp.up_proj.weight", "dense_ffn")
        add(gguf_base + "ffn_down.weight", base + "mlp.down_proj.weight", "dense_ffn")
        if kind == "linear_attention":
            add(gguf_base + "gdn_in_proj_qkv.weight",
                base + "linear_attn.in_proj_qkv.weight", "gdn")
            add(gguf_base + "gdn_in_proj_z.weight",
                base + "linear_attn.in_proj_z.weight", "gdn")
            add(gguf_base + "gdn_in_proj_a.weight",
                base + "linear_attn.in_proj_a.weight", "gdn")
            add(gguf_base + "gdn_in_proj_b.weight",
                base + "linear_attn.in_proj_b.weight", "gdn")
            add(gguf_base + "gdn_conv1d.weight",
                base + "linear_attn.conv1d.weight", "gdn_conv",
                shape=(conv, 3 * key_heads * key_dim))
            add(gguf_base + "gdn_dt_bias.weight", base + "linear_attn.dt_bias", "gdn")
            add(gguf_base + "gdn_a_log.weight", base + "linear_attn.A_log", "gdn")
            add(gguf_base + "gdn_norm.weight", base + "linear_attn.norm.weight", "gdn_norm")
            add(gguf_base + "gdn_output.weight", base + "linear_attn.out_proj.weight", "gdn")
        else:
            add(gguf_base + "attn_q.weight", base + "self_attn.q_proj.weight", "attention")
            add(gguf_base + "attn_k.weight", base + "self_attn.k_proj.weight", "attention")
            add(gguf_base + "attn_v.weight", base + "self_attn.v_proj.weight", "attention")
            add(gguf_base + "attn_output.weight", base + "self_attn.o_proj.weight", "attention")
            add(gguf_base + "attn_q_norm.weight", base + "self_attn.q_norm.weight", "norm")
            add(gguf_base + "attn_k_norm.weight", base + "self_attn.k_norm.weight", "norm")
    names = [item.name for item in plan]
    if len(names) != len(set(names)):
        fail("duplicate GGUF tensor names in conversion plan")
    offset = 0
    for item in plan:
        item.offset = offset
        offset += align(item.nbytes)
    return plan


def tokenizer_records(snapshot, vocab_size):
    with open(os.path.join(snapshot, "tokenizer.json"), "r") as fp:
        tokenizer = json.load(fp)
    model = tokenizer.get("model") or {}
    vocab = model.get("vocab")
    merges = model.get("merges")
    added = tokenizer.get("added_tokens")
    if not isinstance(vocab, dict) or not isinstance(added, list) or not isinstance(merges, list):
        fail(f"{snapshot}/tokenizer.json: unsupported structure")

    tokens = [None] * vocab_size
    for token, token_id in vocab.items():
        if not isinstance(token, str) or not isinstance(token_id, int):
            fail("invalid base vocabulary entry")
        if token_id < 0 or token_id >= vocab_size or tokens[token_id] is not None:
            fail(f"duplicate or out-of-range token id {token_id}")
        tokens[token_id] = token
    for entry in added:
        token = entry.get("content") if isinstance(entry, dict) else None
        token_id = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(token, str) or not isinstance(token_id, int):
            fail("invalid added token entry")
        if token_id < 0 or token_id >= vocab_size or tokens[token_id] is not None:
            fail(f"duplicate or out-of-range added token id {token_id}")
        tokens[token_id] = token
    for token_id, token in enumerate(tokens):
        if token is None:
            tokens[token_id] = f"[PAD{token_id}]"

    for merge in merges:
        if not isinstance(merge, str) or " " not in merge:
            fail(f"tokenizer.json: unexpected merge {merge!r}")

    records = [
        kv_string("tokenizer.ggml.model", "qwen35"),
        kv_string("tokenizer.ggml.pre", "qwen35"),
        kv_string_array("tokenizer.ggml.tokens", tokens),
        kv_string_array("tokenizer.ggml.merges", list(merges)),
        kv_u32("tokenizer.ggml.eos_token_id", 248046),
        kv_string("tokenizer.chat_template", snapshot_chat_template(snapshot)),
    ]
    return records, tokens


def snapshot_chat_template(snapshot):
    path = os.path.join(snapshot, "chat_template.jinja")
    with open(path, "r") as fp:
        template = fp.read()
    if not template.strip():
        fail(f"{path}: chat template is empty")
    return template


KNOWN_MODEL_NAMES = {
    "qwen35-08b": "Qwen3.5-0.8B",
    "qwen35-2b": "Qwen3.5-2B",
    "qwen35-4b": "Qwen3.5-4B",
}


def resolve_model_name(snapshot, explicit):
    if explicit:
        return explicit
    derived = KNOWN_MODEL_NAMES.get(os.path.basename(os.path.abspath(snapshot)))
    if derived is None:
        fail("cannot derive general.name from snapshot directory; pass --model-name")
    return derived


def model_metadata(config, source_revision, model_name):
    layers = config["layer_types"]
    rope_dim = int(config["head_dim"] *
                   config["rope_parameters"]["partial_rotary_factor"])
    records = [
        kv_string("general.architecture", QWEN35_PREFIX),
        kv_string("general.name", model_name),
        kv_u32("general.alignment", GGUF_ALIGNMENT),
        kv_u32(f"{QWEN35_PREFIX}.block_count", len(layers)),
        kv_u32_array(f"{QWEN35_PREFIX}.layer_types",
                     [1 if kind == "full_attention" else 0 for kind in layers]),
        kv_u64(f"{QWEN35_PREFIX}.context_length", config["max_position_embeddings"]),
        kv_u32(f"{QWEN35_PREFIX}.embedding_length", config["hidden_size"]),
        kv_u32(f"{QWEN35_PREFIX}.vocab_size", config["vocab_size"]),
        kv_u32(f"{QWEN35_PREFIX}.feed_forward_length", config["intermediate_size"]),
        kv_u32(f"{QWEN35_PREFIX}.attention.head_count", config["num_attention_heads"]),
        kv_u32(f"{QWEN35_PREFIX}.attention.head_count_kv", config["num_key_value_heads"]),
        kv_u32(f"{QWEN35_PREFIX}.attention.key_length", config["head_dim"]),
        kv_f32(f"{QWEN35_PREFIX}.attention.layer_norm_rms_epsilon",
               float(config["rms_norm_eps"])),
        kv_u32(f"{QWEN35_PREFIX}.attention.rope_dimension_count", rope_dim),
        kv_f32(f"{QWEN35_PREFIX}.attention.rope_theta",
               float(config["rope_parameters"]["rope_theta"])),
        kv_bool(f"{QWEN35_PREFIX}.attention.mrope_interleaved", True),
        kv_u32_array(f"{QWEN35_PREFIX}.attention.mrope_section",
                     config["rope_parameters"]["mrope_section"]),
        kv_bool(f"{QWEN35_PREFIX}.attention.output_gate",
                bool(config["attn_output_gate"])),
        kv_u32(f"{QWEN35_PREFIX}.linear_attention.head_count",
               config["linear_num_key_heads"]),
        kv_u32(f"{QWEN35_PREFIX}.linear_attention.value_head_count",
               config["linear_num_value_heads"]),
        kv_u32(f"{QWEN35_PREFIX}.linear_attention.key_head_dimension",
               config["linear_key_head_dim"]),
        kv_u32(f"{QWEN35_PREFIX}.linear_attention.value_head_dimension",
               config["linear_value_head_dim"]),
        kv_u32(f"{QWEN35_PREFIX}.linear_attention.conv_kernel",
               config["linear_conv_kernel_dim"]),
        kv_u32(f"{QWEN35_PREFIX}.eos_token_id", config["eos_token_id"]),
    ]
    if source_revision:
        records.append(kv_string("general.source.revision", source_revision))
    return records


def transform_qwen(values, item):
    if len(values.shape) == 1:
        return values
    if len(item.shape) == 2 and len(values.shape) == 2:
        return values
    if len(item.shape) == 2 and len(values.shape) == 3:
        rotated = np.ascontiguousarray(values.transpose(2, 0, 1))
        return np.ascontiguousarray(rotated.reshape(rotated.shape[0], -1))
    fail(f"cannot map source shape {values.shape} to target {item.shape}")


def flush_subnormal_weights(values, item):
    if item.qtype == QTYPE_Q4_K:
        values[np.abs(values) < 1.0e-30] = 0.0
    return values


def write_item(fp, item, db, quantizer):
    values = quantizer.to_f32(db, item.source)
    values = transform_qwen(values, item)
    values = flush_subnormal_weights(values, item)
    data = quantizer.encode(values, item.qtype)
    if len(data) != item.nbytes:
        fail(f"{item.name}: generated {len(data)} bytes, expected {item.nbytes}")
    fp.write(data)


def resolve_out_path(path):
    if os.path.isabs(path):
        return path
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, path)


def write_gguf(args, plan, kv_records, tokenizer_records, db, quantizer):
    args.out = resolve_out_path(args.out)
    data_offset, data_bytes = print_plan(plan, kv_records, tokenizer_records)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    free = shutil.disk_usage(out_dir).free
    reserve = int(args.reserve_gib * (1 << 30))
    if free < data_offset + data_bytes + reserve:
        fail(f"insufficient free space for the output plus its "
             f"{args.reserve_gib:g} GiB reserve")

    if os.path.exists(args.out) and not args.overwrite:
        fail(f"output exists: {args.out}; use --overwrite")

    all_kv = kv_records + tokenizer_records
    header = (
        b"GGUF"
        + struct.pack("<IQQ", 3, len(plan), len(all_kv))
        + b"".join(all_kv)
        + b"".join(tensor_header(item) for item in plan)
    )
    if len(header) > data_offset:
        fail("GGUF header exceeds planned data offset")

    partial = args.out + ".partial"
    with open(partial, "wb") as fp:
        fp.write(header)
        fp.write(bytes(data_offset - len(header)))
        started = time.monotonic()
        for index, item in enumerate(plan, 1):
            if fp.tell() != data_offset + item.offset:
                fail(f"output offset mismatch for {item.name}")
            item_started = time.monotonic()
            write_item(fp, item, db, quantizer)
            fp.write(bytes(align(item.nbytes) - item.nbytes))
            elapsed = time.monotonic() - item_started
            total_elapsed = time.monotonic() - started
            print(
                f"[{index:4d}/{len(plan):4d}] {item.name} {QTYPE_NAMES[item.qtype]} "
                f"{item.nbytes / (1 << 20):.1f} MiB {elapsed:.1f}s total={total_elapsed / 60:.1f}m",
                file=sys.stderr,
                flush=True,
            )
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(partial, args.out)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", required=True,
                        help="official Qwen3.5 snapshot directory")
    parser.add_argument("--out", help="output GGUF")
    parser.add_argument("--artifact", choices=("ref", "q4km"), default="q4km")
    parser.add_argument("--model-name", default=None,
                        help="general.name (default: derived from snapshot dir)")
    parser.add_argument("--reserve-gib", type=float, default=32.0,
                        help="free-space floor to keep after writing")
    parser.add_argument("--source-revision", default=None)
    parser.add_argument("--quants-library", help="path to libds4quants")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.dry_run and not args.out:
        parser.error("--out is required unless --dry-run is used")
    return args


def build_source_db(hf_dir, text_config):
    return SourceDB(
        hf_dir,
        index_validator=lambda weight_map: qwen35_manifest.validate_weight_map(
            weight_map, text_config),
        scale_validator=lambda tensors: None,
    )


def main():
    args = parse_args()
    snapshot = args.hf
    qwen35_manifest.validate_snapshot(snapshot)
    config = qwen35_manifest.load_config(snapshot)
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        fail("config.json: missing text_config object")
    db = build_source_db(snapshot, text_config)
    try:
        plan = build_plan(db, text_config, args.artifact)
        records, tokens = tokenizer_records(snapshot, text_config["vocab_size"])
        kv_records = model_metadata(text_config, args.source_revision,
                                    resolve_model_name(snapshot, args.model_name))
        if args.dry_run:
            print_plan(plan, kv_records, records)
            print(f"tokenizer tokens: {len(tokens)}", file=sys.stderr)
        else:
            suffix = "dylib" if sys.platform == "darwin" else "so"
            library = (args.quants_library or os.path.join(
                os.path.dirname(os.path.abspath(__file__)), f"libds4quants.{suffix}"))
            if not os.path.isfile(library):
                fail(f"quantizer library not found: {library}; run make -C gguf-tools")
            quantizer = Quantizer(library)
            write_gguf(args, plan, kv_records, records, db, quantizer)
            print(f"qwen35-convert: wrote {args.out}", file=sys.stderr)
    finally:
        db.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"qwen35-convert: error: {error}", file=sys.stderr)
        sys.exit(1)
