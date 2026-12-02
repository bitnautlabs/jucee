#!/usr/bin/env python3
"""Validate a Qwen3.5 draft GGUF against the snapshot-derived conversion plan."""

from __future__ import annotations

import argparse
import io
import os
import math
import struct

from glm53_quantize import (
    GGUF_ALIGNMENT,
    GGUF_ARRAY,
    GGUF_BOOL,
    GGUF_FLOAT32,
    GGUF_STRING,
    GGUF_UINT32,
    GGUF_UINT64,
    QTYPE_NAMES,
    Quantizer,
    align,
    fail,
    read_exact,
    read_gguf_string,
    read_u32,
    read_u64,
    skip_gguf_value,
)
import qwen35_convert
import qwen35_manifest

F32_KEYS = frozenset({"qwen35.attention.layer_norm_rms_epsilon",
                      "qwen35.attention.rope_theta"})


def metadata_expectations(text, model_name):
    layers = text["layer_types"]
    rope = text["rope_parameters"]
    return {
        "general.architecture": "qwen35",
        "general.name": model_name,
        "general.alignment": GGUF_ALIGNMENT,
        "tokenizer.ggml.model": "qwen35",
        "tokenizer.ggml.pre": "qwen35",
        "tokenizer.ggml.eos_token_id": 248046,
        "qwen35.eos_token_id": text["eos_token_id"],
        "qwen35.block_count": len(layers),
        "qwen35.context_length": text["max_position_embeddings"],
        "qwen35.embedding_length": text["hidden_size"],
        "qwen35.vocab_size": text["vocab_size"],
        "qwen35.feed_forward_length": text["intermediate_size"],
        "qwen35.attention.head_count": text["num_attention_heads"],
        "qwen35.attention.head_count_kv": text["num_key_value_heads"],
        "qwen35.attention.key_length": text["head_dim"],
        "qwen35.attention.layer_norm_rms_epsilon": text["rms_norm_eps"],
        "qwen35.attention.rope_dimension_count":
            int(text["head_dim"] * rope["partial_rotary_factor"]),
        "qwen35.attention.rope_theta": rope["rope_theta"],
        "qwen35.attention.mrope_interleaved": True,
        "qwen35.attention.mrope_section": tuple(rope["mrope_section"]),
        "qwen35.attention.output_gate": bool(text["attn_output_gate"]),
        "qwen35.linear_attention.head_count": text["linear_num_key_heads"],
        "qwen35.linear_attention.value_head_count": text["linear_num_value_heads"],
        "qwen35.linear_attention.key_head_dimension": text["linear_key_head_dim"],
        "qwen35.linear_attention.value_head_dimension": text["linear_value_head_dim"],
        "qwen35.linear_attention.conv_kernel": text["linear_conv_kernel_dim"],
    }


def read_selected_metadata(fp, value_type):
    if value_type == GGUF_STRING:
        return read_gguf_string(fp, "GGUF metadata string")
    if value_type == GGUF_UINT32:
        return read_u32(fp, "GGUF metadata uint32")
    if value_type == GGUF_UINT64:
        return read_u64(fp, "GGUF metadata uint64")
    if value_type == GGUF_FLOAT32:
        return struct.unpack("<f", read_exact(fp, 4, "GGUF metadata float32"))[0]
    if value_type == GGUF_BOOL:
        return bool(read_exact(fp, 1, "GGUF metadata bool")[0])
    if value_type == GGUF_ARRAY:
        element_type = read_u32(fp, "GGUF array element type")
        count = read_u64(fp, "GGUF array count")
        if element_type == GGUF_UINT32:
            return tuple(read_u32(fp, "GGUF array element") for _ in range(count))
        skip_gguf_value(fp, value_type)
        return None
    skip_gguf_value(fp, value_type)
    return None


def verify_gguf_payload(fp, data_offset, plan, db, quantizer):
    verified = 0
    for index, item in enumerate(plan, 1):
        fp.seek(data_offset + item.offset)
        sink = io.BytesIO()
        qwen35_convert.write_item(sink, item, db, quantizer)
        payload = sink.getvalue()
        stored = read_exact(fp, item.nbytes, item.name)
        if stored != payload:
            fail(f"{item.name}: stored payload differs from the pinned conversion")
        padding = read_exact(fp, align(item.nbytes) - item.nbytes, f"{item.name} padding")
        if any(padding):
            fail(f"{item.name}: nonzero alignment padding")
        verified += item.nbytes
        if index % 50 == 0 or index == len(plan):
            print(f"verified payloads: {index}/{len(plan)} ({verified} bytes)")
    return verified


def validate(path, hf_dir, artifact, source_revision, do_verify=False,
             model_name=None):
    config = qwen35_manifest.load_config(hf_dir)
    text_config = config.get("text_config")
    qwen35_manifest.validate_snapshot(hf_dir)
    db = qwen35_convert.build_source_db(hf_dir, text_config)
    plan = qwen35_convert.build_plan(db, text_config, artifact)
    records, tokens = qwen35_convert.tokenizer_records(hf_dir, text_config["vocab_size"])
    kv_records = qwen35_convert.model_metadata(
        text_config, source_revision,
        qwen35_convert.resolve_model_name(hf_dir, model_name))
    suffix = "dylib" if os.uname().sysname == "Darwin" else "so"
    library = os.path.join(os.path.dirname(os.path.abspath(qwen35_convert.__file__)),
                           f"libds4quants.{suffix}")
    quantizer = Quantizer(library)

    with open(path, "rb") as fp:
        if read_exact(fp, 4, "GGUF magic") != b"GGUF":
            fail(f"{path}: not a GGUF file")
        version = read_u32(fp, "GGUF version")
        if version != 3:
            fail(f"{path}: expected GGUF v3, got v{version}")
        tensor_count = read_u64(fp, "GGUF tensor count")
        metadata_count = read_u64(fp, "GGUF metadata count")
        if tensor_count != len(plan):
            fail(f"tensor count {tensor_count} != expected {len(plan)}")

        expected_metadata = metadata_expectations(text_config,
            qwen35_convert.resolve_model_name(hf_dir, model_name))
        selected = {}
        wanted = set(expected_metadata)
        for _ in range(metadata_count):
            key = read_gguf_string(fp, "GGUF metadata key")
            value_type = read_u32(fp, "GGUF metadata type")
            if key in wanted:
                selected[key] = read_selected_metadata(fp, value_type)
            else:
                skip_gguf_value(fp, value_type)

        for key, expected in expected_metadata.items():
            actual = selected.get(key)
            if key in F32_KEYS:
                ok = actual is not None and math.isclose(actual, expected, rel_tol=1e-6)
            else:
                ok = actual == expected
            if not ok:
                print(f"{key}: got {actual!r}, expected {expected!r}", file=sys.stderr)
                fail(f"metadata mismatch: {key}")

        seen = set()
        for index, item in enumerate(plan):
            name = read_gguf_string(fp, f"tensor {index} name")
            n_dims = read_u32(fp, f"tensor {index} rank")
            shape = tuple(read_u64(fp, f"tensor {index} dimension") for _ in range(n_dims))
            qtype = read_u32(fp, f"tensor {index} type")
            offset = read_u64(fp, f"tensor {index} offset")
            if name in seen:
                fail(f"duplicate tensor name: {name}")
            seen.add(name)
            if name != item.name:
                fail(f"tensor {index} name {name!r} != expected {item.name!r}")
            if shape != item.shape:
                fail(f"{name}: shape {shape} != expected {item.shape}")
            if qtype != item.qtype:
                fail(f"{name}: type {QTYPE_NAMES.get(qtype, qtype)} != "
                     f"expected {QTYPE_NAMES[item.qtype]}")
            if offset != item.offset:
                fail(f"{name}: offset {offset} != expected {item.offset}")

        data_offset = align(fp.tell())
        expected_size = data_offset
        if plan:
            last = plan[-1]
            expected_size += last.offset + align(last.nbytes)
        actual_size = os.fstat(fp.fileno()).st_size
        if actual_size != expected_size:
            fail(f"file size {actual_size} != expected {expected_size}")

        role_bytes = {}
        type_bytes = {}
        for item in plan:
            role_bytes[item.role] = role_bytes.get(item.role, 0) + item.nbytes
            type_name = QTYPE_NAMES[item.qtype]
            type_bytes[type_name] = type_bytes.get(type_name, 0) + item.nbytes

        verified_bytes = 0
        if do_verify:
            verified_bytes = verify_gguf_payload(fp, data_offset, plan, db, quantizer)

    db.close()

    print(
        f"validated {path}: {len(plan)} tensors, {actual_size} bytes, "
        f"data offset {data_offset}, tokens {len(tokens)}"
    )
    print("types: " + ", ".join(f"{key}={value}" for key, value in sorted(type_bytes.items())))
    print("roles: " + ", ".join(f"{key}={value}" for key, value in sorted(role_bytes.items())))
    if do_verify:
        print(f"payloads matched the pinned conversion: {verified_bytes} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", required=True,
                        help="official Qwen3.5 snapshot directory")
    parser.add_argument("--gguf", required=True, help="GGUF to validate")
    parser.add_argument("--artifact", choices=("ref", "q4km"), required=True)
    parser.add_argument("--model-name", default=None,
                        help="expected general.name (default: derived)")
    parser.add_argument("--verify-payload", action="store_true")
    parser.add_argument("--source-revision", default=None)
    args = parser.parse_args()
    validate(args.gguf, args.hf, args.artifact, args.source_revision,
             args.verify_payload, args.model_name)


if __name__ == "__main__":
    main()
