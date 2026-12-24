#!/usr/bin/env python3
import numpy as np
import re

_STRUCTURAL_TAG = re.compile(
    r"<｜DSML｜[^>]*>|</｜DSML｜[^>]*>|"
    r"<\|(?:system|user|assistant|observation)\|>|"
    r"</?(?:think|tool_result|tool_response|tool_call|arg_key|arg_value)>"
)
_GLM_TOOL_CALL = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


def _message_structural_spans(message, prompt_format, target_start, target_end):
    spans = [
        (target_start + m.start(), target_start + m.end())
        for m in _STRUCTURAL_TAG.finditer(message["content"])
    ]
    if prompt_format == "glm":
        spans.extend(
            (target_start + m.start(), target_start + m.end())
            for m in _GLM_TOOL_CALL.finditer(message["content"])
        )
    return [(s, e) for s, e in spans if e > target_start and s < target_end]


def run(prompt, messages, step_scores, offsets,
        pool=13, chunk=32, keep=0.25, delimiter="[...]", prompt_format="deepseek"):
    imp = np.mean(np.stack(step_scores), axis=0)
    imp_np = np.asarray(imp, dtype=np.float32).reshape(-1)

    pad = pool // 2
    kernel = np.full(pool, 1.0 / pool, dtype=np.float32)
    chunks = []
    structural_spans = []
    for message_index, message in enumerate(messages):
        if not message["eligible"]:
            continue
        indices = message["draft_token_indices"]
        if not indices:
            continue
        local_scores = imp_np[indices]
        smoothed = np.convolve(np.pad(local_scores, (pad, pad)), kernel, mode="valid")
        target_start = message["select_start"]
        target_end = message["select_end"]
        draft_start = message["draft_start"]
        message_structural = _message_structural_spans(
            message, prompt_format, target_start, target_end
        )
        structural_spans.extend(message_structural)

        for local_start in range(0, len(indices), chunk):
            local_end = min(local_start + chunk, len(indices))
            token_index = indices[local_start]
            if local_start == 0:
                char_start = target_start
            else:
                char_start = message["target_start"] + max(
                    0, offsets[token_index][0] - draft_start
                )
            if local_end == len(indices):
                char_end = target_end
            else:
                next_token = indices[local_end]
                char_end = message["target_start"] + max(
                    0, offsets[next_token][0] - draft_start
                )
            char_start = min(max(char_start, target_start), target_end)
            char_end = min(max(char_end, char_start), target_end)
            forced = any(
                char_end > s and char_start < e for s, e in message_structural
            )
            chunks.append({
                "message": message_index,
                "token_start": token_index,
                "token_end": indices[local_end - 1] + 1,
                "text_start": char_start,
                "text_end": char_end,
                "score": float(np.mean(smoothed[local_start:local_end])),
                "forced": forced,
            })

    candidates = [i for i, c in enumerate(chunks) if not c["forced"]]
    forced = [i for i, c in enumerate(chunks) if c["forced"]]
    keep_n = max(1, int(round(keep * len(candidates)))) if candidates else 0
    selected = sorted(candidates, key=lambda i: chunks[i]["score"], reverse=True)[:keep_n]
    kept = sorted(forced + selected, key=lambda i: chunks[i]["text_start"])

    eligible_ranges = sorted((m["select_start"], m["select_end"])
                             for m in messages if m["eligible"])
    keep_ranges = []
    cursor = 0
    for start, end in eligible_ranges:
        if cursor < start:
            keep_ranges.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < len(prompt):
        keep_ranges.append((cursor, len(prompt)))
    keep_ranges.extend(structural_spans)
    keep_ranges.extend((chunks[i]["text_start"], chunks[i]["text_end"]) for i in kept)
    keep_ranges = sorted((lo, hi) for lo, hi in keep_ranges if hi > lo)
    merged_ranges = []
    for lo, hi in keep_ranges:
        if merged_ranges and lo <= merged_ranges[-1][1]:
            merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], hi))
        else:
            merged_ranges.append((lo, hi))
    compressed = f" {delimiter} ".join(prompt[lo:hi] for lo, hi in merged_ranges)

    return {
        "chunks": chunks,
        "selected": selected,
        "forced": forced,
        "output_spans": merged_ranges,
        "compressed": compressed,
    }
