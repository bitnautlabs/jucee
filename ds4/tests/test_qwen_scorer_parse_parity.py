#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", default="gguf/Qwen3.5-0.8B-Q4_K_M.gguf", nargs="?")
    ap.add_argument("snapshot", default="gguf-tools/data/qwen35-08b", nargs="?")
    args = ap.parse_args()

    model = ROOT / args.model
    snap = ROOT / args.snapshot
    bin_path = ROOT / "tests" / "test_qwen_scorer_parse"
    if not bin_path.exists():
        print("ERROR: build tests/test_qwen_scorer_parse first", file=sys.stderr)
        return 2

    from transformers import AutoTokenizer
    import qwen_scorer_parse_ref as ref
    tok = AutoTokenizer.from_pretrained(str(snap))
    tok = ref.make_draft_tokenizer(tok)


    fixtures = ROOT / "tests" / "fixtures" / "qwen_scorer_parse"
    files = sorted(p for p in fixtures.glob("*.json") if p.name != "index.json")
    if not files:
        print("ERROR: no fixture cases", file=sys.stderr)
        return 2

    failures = 0
    for fx in files:
        case = json.loads(fx.read_text())
        name = case["name"]
        prompt = case["prompt"]
        syntax = case.get("syntax", "auto")
        plain_system = case.get("plain_system")

        cmd = [str(bin_path), str(model), str(fx.with_suffix(".txt"))]
        cmd += ["--syntax", syntax]
        if plain_system:
            cmd += ["--plain-system", plain_system]

        ptxt = fx.with_suffix(".txt")
        ptxt.write_text(prompt, encoding="utf-8")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"FAIL (crashed): {name}\n{proc.stderr}", file=sys.stderr)
            failures += 1
            continue
        native = json.loads(proc.stdout)

        try:
            system, messages, fmt = ref._parse_target_prompt(prompt, plain_system, syntax)
            ids, offsets, rendered, stable_tokens = ref._draft_tokens_and_offsets(
                tok, system, messages, prompt, fmt)
        except Exception as exc:
            print(f"FAIL (reference error): {name}: {exc}", file=sys.stderr)
            failures += 1
            continue

        def byte_offset(s, ci):
            return len(s[:ci].encode("utf-8"))
        ref_msgs = []
        for m in messages:
            t0 = byte_offset(prompt, m["target_start"])
            t1 = byte_offset(prompt, m["target_end"])
            d0 = byte_offset(rendered, m.get("draft_start", 0))
            d1 = byte_offset(rendered, m.get("draft_end", 0))
            ref_msgs.append({
                "role": {"system": 0, "user": 1, "assistant": 2}[m["role"]],
                "target_start": t0,
                "target_end": t1,
                "draft_start": d0,
                "draft_end": d1,
                "pinned": bool(m.get("pinned", False)),
                "draft_token_indices": m.get("draft_token_indices", []),
            })
        ref_obj = {
            "format": fmt,
            "system": system,
            "messages": ref_msgs,
            "ids": ids,
            "stable_tokens": stable_tokens,
            "rendered": rendered,
        }
        ok = ref_obj == native
        if not ok:
            failures += 1
            print(f"FAIL: {name}")
            print("  native: " + json.dumps(native, ensure_ascii=False)[:400])
            print("  ref   : " + json.dumps(ref_obj, ensure_ascii=False)[:400])
        else:
            print(f"ok: {name} ({len(ids)} tokens, {len(messages)} messages)")

    print(f"\n{'PASS' if failures == 0 else 'FAIL'} ({len(files) - failures}/{len(files)})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
