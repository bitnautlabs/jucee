#!/usr/bin/env python3
"""Build DwarfStar's asymmetric Q2 GGUF for the full GLM-5.3 model."""

from __future__ import annotations

import argparse
import json
import os
import sys

import glm53_quantize as q
from glm53_manifest import validate_glm53_full_index


EXPERT_COUNT = 256
BLOCK_COUNT = 79
MTP_BLOCK = 78


def source_prefix(layer):
    return f"model.layers.{layer}"


def add_experts(plan, db, layer, part, qtype):
    source = f"{source_prefix(layer)}.mlp.experts.{{expert}}.{part}_proj.weight"
    shape = db.info(source.format(expert=0))["shape"]
    if len(shape) != 2:
        q.fail(f"expert source is not a matrix: {source.format(expert=0)}")
    for expert in range(EXPERT_COUNT):
        name = source.format(expert=expert)
        if db.info(name)["shape"] != shape:
            q.fail(f"expert shape mismatch: {name}")
    item = q.TensorPlan(
        f"blk.{layer}.ffn_{part}_exps.weight",
        (shape[1], shape[0], EXPERT_COUNT),
        qtype,
        f"routed_{part}",
        source=source,
        expert_layer=layer,
        expert_part=part,
        expert_count=EXPERT_COUNT,
    )
    item.nbytes = q.qtype_nbytes(qtype, item.shape)
    plan.append(item)


def indexer_owner(layer, indexer_types):
    if layer == MTP_BLOCK:
        return layer
    owner = None
    for current in range(layer + 1):
        if indexer_types[current] == "full":
            owner = current
    if owner is None:
        q.fail(f"layer {layer} has no indexer owner")
    return owner


def add_attention(plan, db, layer, indexer_types):
    prefix = f"{source_prefix(layer)}.self_attn"
    owner_prefix = f"{source_prefix(indexer_owner(layer, indexer_types))}.self_attn"
    mapping = (
        ("attn_q_a", prefix, "q_a_proj.weight", q.QTYPE_Q8_0),
        ("attn_q_a_norm", prefix, "q_a_layernorm.weight", q.QTYPE_F32),
        ("attn_q_b", prefix, "q_b_proj.weight", q.QTYPE_Q8_0),
        ("attn_kv_a_mqa", prefix, "kv_a_proj_with_mqa.weight", q.QTYPE_Q8_0),
        ("attn_kv_a_norm", prefix, "kv_a_layernorm.weight", q.QTYPE_F32),
        ("attn_output", prefix, "o_proj.weight", q.QTYPE_Q8_0),
        ("indexer.attn_q_b", owner_prefix, "indexer.wq_b.weight", q.QTYPE_Q8_0),
        ("indexer.attn_k", owner_prefix, "indexer.wk.weight", q.QTYPE_Q8_0),
        ("indexer.k_norm", owner_prefix, "indexer.k_norm.weight", q.QTYPE_F32),
        ("indexer.k_norm", owner_prefix, "indexer.k_norm.bias", q.QTYPE_F32),
        ("indexer.proj", owner_prefix, "indexer.weights_proj.weight", q.QTYPE_F32),
    )
    for target, source_base, source_tail, qtype in mapping:
        suffix = ".bias" if source_tail.endswith(".bias") else ".weight"
        target_name = target + (".bias" if suffix == ".bias" else ".weight")
        q.add_regular(
            plan,
            db,
            f"blk.{layer}.{target_name}",
            f"{source_base}.{source_tail}",
            qtype,
            "dsa",
        )

    combined = f"{prefix}.kv_b_proj.weight"
    expected = [64 * (192 + 256), 512]
    if db.info(combined)["shape"] != expected:
        q.fail(f"unexpected kv_b shape for layer {layer}: {db.info(combined)['shape']}")
    q.add_regular(
        plan,
        db,
        f"blk.{layer}.attn_k_b.weight",
        combined,
        q.QTYPE_Q8_0,
        "dsa",
        shape=(192, 512, 64),
        transform="kv_b_k",
    )
    q.add_regular(
        plan,
        db,
        f"blk.{layer}.attn_v_b.weight",
        combined,
        q.QTYPE_Q8_0,
        "dsa",
        shape=(512, 256, 64),
        transform="kv_b_v",
    )


def add_ffn(plan, db, layer, provisional_q2k=False, q4_layers=frozenset()):
    prefix = f"{source_prefix(layer)}.mlp"
    if layer < 3:
        for part in ("gate", "up", "down"):
            q.add_regular(
                plan,
                db,
                f"blk.{layer}.ffn_{part}.weight",
                f"{prefix}.{part}_proj.weight",
                q.QTYPE_Q8_0,
                "dense_ffn",
            )
        return

    q.add_regular(
        plan,
        db,
        f"blk.{layer}.ffn_gate_inp.weight",
        f"{prefix}.gate.weight",
        q.QTYPE_F32,
        "router",
    )
    q.add_regular(
        plan,
        db,
        f"blk.{layer}.exp_probs_b.bias",
        f"{prefix}.gate.e_score_correction_bias",
        q.QTYPE_F32,
        "router",
    )
    expert_qtype = (
        q.QTYPE_Q4_K
        if layer in q4_layers
        else q.QTYPE_Q2_K
        if provisional_q2k or layer == MTP_BLOCK
        else q.QTYPE_IQ2_XXS
    )
    for part in ("gate", "up", "down"):
        add_experts(plan, db, layer, part, expert_qtype)
    for part in ("gate", "up", "down"):
        q.add_regular(
            plan,
            db,
            f"blk.{layer}.ffn_{part}_shexp.weight",
            f"{prefix}.shared_experts.{part}_proj.weight",
            q.QTYPE_Q8_0,
            "shared_expert",
        )


def build_plan(db, config, provisional_q2k=False, q4_layers=frozenset()):
    plan = []
    q.add_regular(plan, db, "token_embd.weight", "model.embed_tokens.weight", q.QTYPE_Q8_0, "embedding")
    indexer_types = config["indexer_types"]
    if len(indexer_types) != MTP_BLOCK:
        q.fail(f"expected {MTP_BLOCK} indexer types, got {len(indexer_types)}")

    for layer in range(BLOCK_COUNT):
        prefix = source_prefix(layer)
        q.add_regular(
            plan,
            db,
            f"blk.{layer}.attn_norm.weight",
            f"{prefix}.input_layernorm.weight",
            q.QTYPE_F32,
            "norm",
        )
        add_attention(plan, db, layer, indexer_types)
        q.add_regular(
            plan,
            db,
            f"blk.{layer}.ffn_norm.weight",
            f"{prefix}.post_attention_layernorm.weight",
            q.QTYPE_F32,
            "norm",
        )
        add_ffn(plan, db, layer, provisional_q2k, q4_layers)
        if layer == MTP_BLOCK:
            q.add_regular(
                plan,
                db,
                f"blk.{layer}.nextn.eh_proj.weight",
                f"{prefix}.eh_proj.weight",
                q.QTYPE_Q8_0,
                "mtp",
            )
            for target, source in (
                ("enorm", "enorm.weight"),
                ("hnorm", "hnorm.weight"),
                ("shared_head_norm", "shared_head.norm.weight"),
            ):
                q.add_regular(
                    plan,
                    db,
                    f"blk.{layer}.nextn.{target}.weight",
                    f"{prefix}.{source}",
                    q.QTYPE_F32,
                    "mtp",
                )

    q.add_regular(plan, db, "output_norm.weight", "model.norm.weight", q.QTYPE_F32, "output")
    q.add_regular(plan, db, "output.weight", "lm_head.weight", q.QTYPE_Q8_0, "output")

    names = [item.name for item in plan]
    if len(names) != 1809:
        q.fail(f"full GLM-5.3 plan has {len(names)} tensors, expected 1809")
    if len(names) != len(set(names)):
        q.fail("duplicate GGUF tensor names in full GLM-5.3 plan")
    offset = 0
    for item in plan:
        item.offset = offset
        offset += q.align(item.nbytes)
    return plan


def model_metadata(hf_dir, source_revision):
    with open(os.path.join(hf_dir, "chat_template.jinja"), "rb") as fp:
        chat_template = fp.read()
    return [
        q.kv_string("general.architecture", "glm-dsa"),
        q.kv_string("general.name", "GLM-5.3"),
        q.kv_string("general.basename", "GLM-5.3"),
        q.kv_string("general.version", "5.3"),
        q.kv_string("general.license", "glm-5.3"),
        q.kv_string("general.source.repo_url", "https://huggingface.co/zai-org/GLM-5.3"),
        q.kv_string("general.source.revision", source_revision),
        q.kv_u32("general.alignment", q.GGUF_ALIGNMENT),
        q.kv_u32("general.quantization_version", 2),
        q.kv_u32("glm-dsa.block_count", BLOCK_COUNT),
        q.kv_u32("glm-dsa.nextn_predict_layers", 1),
        q.kv_u64("glm-dsa.context_length", 1048576),
        q.kv_u32("glm-dsa.embedding_length", 6144),
        q.kv_u32("glm-dsa.vocab_size", 154880),
        q.kv_u32("glm-dsa.feed_forward_length", 12288),
        q.kv_u32("glm-dsa.expert_feed_forward_length", 2048),
        q.kv_u32("glm-dsa.expert_count", EXPERT_COUNT),
        q.kv_u32("glm-dsa.expert_used_count", 8),
        q.kv_u32("glm-dsa.expert_shared_count", 1),
        q.kv_u32("glm-dsa.leading_dense_block_count", 3),
        q.kv_u32("glm-dsa.expert_group_count", 1),
        q.kv_u32("glm-dsa.expert_group_used_count", 1),
        q.kv_u32("glm-dsa.expert_gating_func", 2),
        q.kv_f32("glm-dsa.expert_weights_scale", 2.5),
        q.kv_bool("glm-dsa.expert_weights_norm", True),
        q.kv_f32("glm-dsa.attention.layer_norm_rms_epsilon", 1.0e-5),
        q.kv_u32("glm-dsa.attention.head_count", 64),
        q.kv_u32("glm-dsa.attention.head_count_kv", 1),
        q.kv_u32("glm-dsa.attention.key_length", 576),
        q.kv_u32("glm-dsa.attention.value_length", 512),
        q.kv_u32("glm-dsa.attention.key_length_mla", 256),
        q.kv_u32("glm-dsa.attention.value_length_mla", 256),
        q.kv_u32("glm-dsa.attention.q_lora_rank", 2048),
        q.kv_u32("glm-dsa.attention.kv_lora_rank", 512),
        q.kv_u32("glm-dsa.attention.indexer.head_count", 32),
        q.kv_u32("glm-dsa.attention.indexer.key_length", 128),
        q.kv_u32("glm-dsa.attention.indexer.top_k", 2048),
        q.kv_u32("glm-dsa.rope.dimension_count", 64),
        q.kv_f32("glm-dsa.rope.freq_base", 8000000.0),
        q.kv_string("tokenizer.chat_template", chat_template),
    ]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", required=True, help="official zai-org/GLM-5.3 FP8 snapshot")
    parser.add_argument("--tokenizer-template", required=True, help="compatible GLM GGUF tokenizer source")
    parser.add_argument("--out", help="output GGUF")
    parser.add_argument("--imatrix", help="DwarfStar/llama.cpp importance matrix")
    parser.add_argument(
        "--provisional-q2k",
        action="store_true",
        help="use Q2_K for every routed expert to build a fast calibration model",
    )
    parser.add_argument(
        "--provisional-q4k",
        action="store_true",
        help="use Q4_K for every routed expert (except the MTP block) to build a Q4_K donor for splicing",
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--source-revision", default="e0b07fd2751b42d5efa199cc02c2b271deadc516")
    parser.add_argument("--quants-library", help="path to libds4quants")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--q4-layers",
        default="",
        metavar="SPEC",
        help=(
            "routed experts on these layers use Q4_K (for example 72-77); "
            "combine with --provisional-q2k for the mixed recipe, or with "
            "--verify to describe the spliced artifact"
        ),
    )
    parser.add_argument(
        "--verify",
        metavar="GGUF",
        help="walk this GGUF and check its tensor table against the plan",
    )
    args = parser.parse_args()
    if args.threads < 1 or args.threads > 64:
        parser.error("--threads must be between 1 and 64")
    if not args.dry_run and not args.out and not args.verify:
        parser.error("--out is required unless --dry-run or --verify is used")
    if args.verify and (args.dry_run or args.out or args.resume or args.overwrite):
        parser.error("--verify takes no output-side options")
    if args.provisional_q4k and args.q4_layers:
        parser.error("--provisional-q4k and --q4-layers are exclusive")
    args.q4_layer_set = parse_q4_layers(args.q4_layers)
    return args


def parse_q4_layers(spec):
    if not spec:
        return frozenset()
    layers = set()
    for part in spec.split(","):
        if "-" in part:
            low, high = part.split("-")
            if not low.isdigit() or not high.isdigit() or int(low) > int(high):
                q.fail(f"bad --q4-layers range: {part}")
            layers.update(range(int(low), int(high) + 1))
        elif part.isdigit():
            layers.add(int(part))
        else:
            q.fail(f"bad --q4-layers entry: {part}")
    for layer in layers:
        if not 0 <= layer < BLOCK_COUNT:
            q.fail(f"--q4-layers: {layer} is outside 0..{BLOCK_COUNT - 1}")
    if MTP_BLOCK in layers:
        q.fail(f"--q4-layers must not include the MTP block ({MTP_BLOCK})")
    return frozenset(layers)


def verify_gguf(path, plan, source_revision):
    from glm53_validate_gguf import read_selected_metadata, skip_gguf_value

    with open(path, "rb") as fp:
        if q.read_exact(fp, 4, "GGUF magic") != b"GGUF":
            q.fail(f"{path}: not a GGUF file")
        version = q.read_u32(fp, "GGUF version")
        if version != 3:
            q.fail(f"{path}: expected GGUF v3, got v{version}")
        tensor_count = q.read_u64(fp, "GGUF tensor count")
        metadata_count = q.read_u64(fp, "GGUF metadata count")
        if tensor_count != len(plan):
            q.fail(f"{path}: tensor count {tensor_count} != expected {len(plan)}")
        revision = None
        for _ in range(metadata_count):
            key = q.read_gguf_string(fp, "GGUF metadata key")
            value_type = q.read_u32(fp, "GGUF metadata type")
            if key == "general.source.revision":
                revision = read_selected_metadata(fp, value_type)
            else:
                skip_gguf_value(fp, value_type)
        if revision != source_revision:
            q.fail(f"{path}: source revision {revision!r} != expected {source_revision!r}")
        seen = set()
        type_bytes = {}
        for index, item in enumerate(plan):
            name = q.read_gguf_string(fp, f"tensor {index} name")
            n_dims = q.read_u32(fp, f"tensor {index} rank")
            shape = tuple(
                q.read_u64(fp, f"tensor {index} dimension") for _ in range(n_dims)
            )
            qtype = q.read_u32(fp, f"tensor {index} type")
            offset = q.read_u64(fp, f"tensor {index} offset")
            if name in seen:
                q.fail(f"{path}: duplicate tensor name {name!r}")
            seen.add(name)
            if name != item.name:
                q.fail(f"tensor {index}: name {name!r} != expected {item.name!r}")
            if shape != item.shape:
                q.fail(f"{name}: shape {shape} != expected {item.shape}")
            if qtype != item.qtype:
                q.fail(
                    f"{name}: type {q.QTYPE_NAMES.get(qtype, qtype)} != "
                    f"expected {q.QTYPE_NAMES[item.qtype]}"
                )
            if offset != item.offset:
                q.fail(f"{name}: offset {offset} != expected {item.offset}")
            type_bytes[q.QTYPE_NAMES[item.qtype]] = (
                type_bytes.get(q.QTYPE_NAMES[item.qtype], 0) + item.nbytes
            )
        data_offset = q.align(fp.tell())
        last = plan[-1]
        expected_size = data_offset + last.offset + q.align(last.nbytes)
        actual_size = os.fstat(fp.fileno()).st_size
        if actual_size != expected_size:
            q.fail(f"{path}: file size {actual_size} != expected {expected_size}")

    print(f"verified {path}: {len(plan)} tensors, {actual_size} bytes, layout matches the plan")
    print("types: " + ", ".join(f"{key}={value}" for key, value in sorted(type_bytes.items())))


def main():
    args = parse_args()
    with open(os.path.join(args.hf, "config.json"), "rb") as fp:
        config = json.load(fp)
    if config.get("architectures") != ["GlmMoeDsaForCausalLM"]:
        q.fail(f"unexpected architecture: {config.get('architectures')!r}")
    db = q.SourceDB(args.hf, validate_glm53_full_index)
    try:
        q4_layers = args.q4_layer_set
        if args.provisional_q4k:
            q4_layers = frozenset(range(3, BLOCK_COUNT))
        plan = build_plan(db, config, args.provisional_q2k, q4_layers)
        if args.verify:
            verify_gguf(args.verify, plan, args.source_revision)
            return
        tokenizer_records, template_tokens = q.load_tokenizer_records(args.tokenizer_template)
        q.validate_tokenizer_template(args.hf, template_tokens, 154880)
        kv_records = model_metadata(args.hf, args.source_revision)
        if args.dry_run:
            q.print_plan(plan, kv_records, tokenizer_records)
        else:
            q.write_gguf(args, plan, kv_records, tokenizer_records, db)
            print(f"glm53-full-quantize: wrote {args.out}", file=sys.stderr)
    finally:
        db.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"glm53-full-quantize: error: {error}", file=sys.stderr)
        sys.exit(1)
