#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path


TOOL_PAIRS = (
    ("<tool_call>", "</tool_call>"),
    ("<tool_response>", "</tool_response>"),
    ("<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>"),
    ("<｜DSML｜invoke", "</｜DSML｜invoke>"),
)

TOOL_MARKER = re.compile(
    r"</?(?:tool_call|tool_response)>|"
    r"<｜DSML｜tool_calls>|</｜DSML｜tool_calls>|"
    r"<｜DSML｜invoke[^>]*>|</｜DSML｜invoke>"
)


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def normalized_spans(value, prompt: str | None = None,
                     units: str = "characters") -> list[tuple[int, int]]:
    char_to_byte = None
    if units == "characters" and prompt is not None:
        char_to_byte = [0]
        total = 0
        for char in prompt:
            total += len(char.encode("utf-8"))
            char_to_byte.append(total)
    elif units != "utf8-bytes":
        raise ValueError(f"unsupported span offset units {units!r}")
    spans: list[tuple[int, int]] = []
    for item in value or ():
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"invalid output span {item!r}")
        start, end = int(item[0]), int(item[1])
        if start < 0 or end < start:
            raise ValueError(f"invalid output span [{start}, {end})")
        if char_to_byte is not None:
            if end >= len(char_to_byte):
                raise ValueError(f"character span [{start}, {end}) exceeds prompt")
            start, end = char_to_byte[start], char_to_byte[end]
        if start != end:
            spans.append((start, end))
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def span_bytes(spans: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in spans)


def span_intersection(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    total = 0
    ia = ib = 0
    while ia < len(a) and ib < len(b):
        start = max(a[ia][0], b[ib][0])
        end = min(a[ia][1], b[ib][1])
        if end > start:
            total += end - start
        if a[ia][1] <= b[ib][1]:
            ia += 1
        else:
            ib += 1
    return total


def selection_margin(scores: dict) -> dict:
    details = scores.get("chunks_detail") or []
    selected = {int(index) for index in scores.get("selected_chunks") or []}
    forced = {int(index) for index in scores.get("forced_chunks") or []}
    kept = [float(row["score"]) for index, row in enumerate(details)
            if index in selected and index not in forced]
    dropped = [float(row["score"]) for index, row in enumerate(details)
               if index not in selected and index not in forced]
    selected_floor = min(kept) if kept else None
    rejected_ceiling = max(dropped) if dropped else None
    margin = None
    if selected_floor is not None and rejected_ceiling is not None:
        margin = selected_floor - rejected_ceiling
    return {
        "selected_floor": selected_floor,
        "rejected_ceiling": rejected_ceiling,
        "boundary_margin": margin,
        "selected_chunks": len(selected),
        "forced_chunks": len(forced),
        "total_chunks": int(scores.get("chunks", len(details))),
    }


def tool_framing(text: str) -> dict:
    errors: list[str] = []
    counts = {}
    for opening, closing in TOOL_PAIRS:
        opened = text.count(opening)
        closed = text.count(closing)
        counts[opening] = {"open": opened, "close": closed}
        if opened != closed:
            errors.append(f"{opening}: {opened} open / {closed} close")
    for match in re.finditer(r"<｜DSML｜invoke(?P<attrs>[^>]*)>", text):
        if not re.search(r'\bname="[^"]+"', match.group("attrs")):
            errors.append("DSML invoke is missing its name attribute")
    return {"valid": not errors, "errors": errors, "counts": counts}


def tool_marker_sequence(text: str) -> list[str]:
    return TOOL_MARKER.findall(text)


def file_info(path: Path | None) -> dict | None:
    if path is None:
        return None
    data = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def compressed_info(path: Path | None) -> dict | None:
    if path is None:
        return None
    text = path.read_text(encoding="utf-8")
    return {
        "file": file_info(path),
        "tool_framing": tool_framing(text),
    }


def answer_info(path: Path | None, expected: str | None) -> dict | None:
    if path is None:
        return None
    text = path.read_text(encoding="utf-8")
    return {
        "file": file_info(path),
        "expected_text": expected,
        "expected_text_found": expected in text if expected is not None else None,
        "tool_framing": tool_framing(text),
    }


def compare(args: argparse.Namespace) -> dict:
    mlx = load_json(args.mlx_scores)
    native = load_json(args.native_scores)
    prompt_text = args.prompt.read_text(encoding="utf-8") if args.prompt else None
    mlx_spans = normalized_spans(
        mlx.get("output_spans"), prompt_text,
        mlx.get("offset_units", "characters"))
    native_spans = normalized_spans(
        native.get("output_spans"), prompt_text,
        native.get("offset_units", "characters"))
    intersection = span_intersection(mlx_spans, native_spans)
    mlx_bytes = span_bytes(mlx_spans)
    native_bytes = span_bytes(native_spans)
    union = mlx_bytes + native_bytes - intersection
    prompt_markers = tool_marker_sequence(prompt_text or "")
    mlx_output_text = (args.mlx_output.read_text(encoding="utf-8")
                       if args.mlx_output else "")
    native_output_text = (args.native_output.read_text(encoding="utf-8")
                          if args.native_output else "")
    return {
        "fixture": args.fixture,
        "prompt": file_info(args.prompt),
        "mlx": {
            "scores": str(args.mlx_scores),
            "model": mlx.get("model"),
            "draft_prompt_tokens": mlx.get("draft_prompt_tokens"),
            "source_tokens": mlx.get("source_tokens"),
            "lookahead_ids": mlx.get("lookahead_ids"),
            "lookahead_text": mlx.get("lookahead_text"),
            "selection": selection_margin(mlx),
            "selected_span_bytes": mlx_bytes,
            "compressed": compressed_info(args.mlx_output),
            "answer": answer_info(args.mlx_answer, args.expected_text),
        },
        "native": {
            "scores": str(args.native_scores),
            "model": native.get("model"),
            "draft_prompt_tokens": native.get("draft_prompt_tokens"),
            "source_tokens": native.get("source_tokens"),
            "lookahead_ids": native.get("lookahead_ids"),
            "lookahead_text": native.get("lookahead_text"),
            "selection": selection_margin(native),
            "selected_span_bytes": native_bytes,
            "compressed": compressed_info(args.native_output),
            "answer": answer_info(args.native_answer, args.expected_text),
        },
        "comparison": {
            "selected_byte_intersection": intersection,
            "selected_byte_union": union,
            "selected_byte_jaccard": intersection / union if union else 1.0,
            "mlx_selected_byte_recall": intersection / mlx_bytes if mlx_bytes else 1.0,
            "native_selected_byte_recall": intersection / native_bytes if native_bytes else 1.0,
            "lookahead_ids_equal": mlx.get("lookahead_ids") == native.get("lookahead_ids"),
            "lookahead_text_equal": mlx.get("lookahead_text") == native.get("lookahead_text"),
            "compressed_byte_delta": (
                os.path.getsize(args.native_output) - os.path.getsize(args.mlx_output)
                if args.native_output and args.mlx_output else None
            ),
            "mlx_tool_markers_preserved": (
                tool_marker_sequence(mlx_output_text) == prompt_markers
                if args.mlx_output and args.prompt else None
            ),
            "native_tool_markers_preserved": (
                tool_marker_sequence(native_output_text) == prompt_markers
                if args.native_output and args.prompt else None
            ),
        },
    }


def finite_or_none(value):
    return value if value is None or math.isfinite(value) else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--mlx-scores", required=True, type=Path)
    parser.add_argument("--native-scores", required=True, type=Path)
    parser.add_argument("--mlx-output", type=Path)
    parser.add_argument("--native-output", type=Path)
    parser.add_argument("--mlx-answer", type=Path)
    parser.add_argument("--native-answer", type=Path)
    parser.add_argument("--expected-text")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        report = compare(args)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.error(str(error))
    for side in ("mlx", "native"):
        for key, value in report[side]["selection"].items():
            report[side]["selection"][key] = finite_or_none(value)
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
