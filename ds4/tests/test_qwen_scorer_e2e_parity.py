#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def byte_offsets_from_offsets_mapping(text, offset_mapping):
    out = []
    for s, e in offset_mapping:
        out.append([len(text[:s].encode("utf-8")), len(text[:e].encode("utf-8"))])
    return out


def build_fixture(snap, prompt, out_path, pool=3, chunk=4, keep=0.5):
    from transformers import AutoTokenizer
    import qwen_scorer_parse_ref as ref

    tok = AutoTokenizer.from_pretrained(str(snap))
    tok = ref.make_draft_tokenizer(tok)

    system, messages, fmt = ref._parse_target_prompt(prompt, None, "auto")
    ids, offsets, rendered, stable = ref._draft_tokens_and_offsets(
        tok, system, messages, prompt, fmt)
    boff = byte_offsets_from_offsets_mapping(prompt, offsets)

    def byte_offset(s, ci):
        return len(s[:ci].encode("utf-8"))

    msgs = []
    for m in messages:
        t0 = byte_offset(prompt, m["target_start"])
        t1 = byte_offset(prompt, m["target_end"])
        d0 = byte_offset(rendered, m.get("draft_start", 0))
        d1 = byte_offset(rendered, m.get("draft_end", 0))
        msgs.append({
            "role": {"system": 0, "user": 1, "assistant": 2}[m["role"]],
            "content": m["content"],
            "pinned": bool(m.get("pinned", False)),
            "target_start": t0,
            "target_end": t1,
            "select_start": t0,
            "select_end": t1,
            "eligible": True,
            "draft_start": d0,
            "draft_end": d1,
            "draft_token_indices": m.get("draft_token_indices", []),
        })

    fx = {
        "prompt": prompt,
        "draft_ids": ids,
        "offsets": boff,
        "messages": msgs,
        "lookahead": 1,
        "pool": pool,
        "chunk": chunk,
        "keep": keep,
        "delimiter": "[...]",
    }
    out_path.write_text(json.dumps(fx, indent=2))
    return fx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", default="gguf/Qwen3.5-0.8B-BF16-ref.gguf", nargs="?")
    ap.add_argument("snapshot", default="gguf-tools/data/qwen35-08b", nargs="?")
    args = ap.parse_args()

    model = ROOT / args.model
    snap = ROOT / args.snapshot
    bin_path = ROOT / "tests" / "test_qwen_scorer_e2e"
    if not bin_path.exists():
        print("ERROR: build tests/test_qwen_scorer_e2e first", file=sys.stderr)
        return 2

    tmp = Path("/tmp") / "dse2e"
    tmp.mkdir(parents=True, exist_ok=True)
    fx_path = tmp / "fx.json"

    prompt = ("hello world this is a small deterministic fixture for the "
              "numerical gate")
    fx = build_fixture(snap, prompt, fx_path)

    json.dump(fx["draft_ids"], open(tmp / "fx.json.ids.json", "w"))
    json.dump(fx["offsets"], open(tmp / "fx.json.offs.json", "w"))
    json.dump(fx["messages"], open(tmp / "fx.json.msgs.json", "w"))

    proc = subprocess.run([str(bin_path), str(model), str(fx_path)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"FAIL (C crashed):\n{proc.stderr}", file=sys.stderr)
        return 1
    native = json.loads(proc.stdout)

    orac = subprocess.run(
        ["python3", "tests/qwen_scorer_e2e_ref.py", str(model), str(fx_path)],
        capture_output=True, text=True, cwd=str(ROOT))
    if orac.returncode != 0:
        print(f"FAIL (oracle crashed):\n{orac.stderr}", file=sys.stderr)
        return 1
    ref = json.loads(orac.stdout)

    failures = 0
    def fail(msg):
        nonlocal failures
        failures += 1
        print(f"FAIL: {msg}", file=sys.stderr)

    if native["lookahead"] != ref["lookahead"]:
        fail(f"lookahead token: C={native['lookahead']} P={ref['lookahead']}")

    ni, ri = native["imp"], ref["imp"]
    if len(ni) != len(ri):
        fail(f"imp length: C={len(ni)} P={len(ri)}")
    else:
        for i, (a, b) in enumerate(zip(ni, ri)):
            if abs(a - b) > 1e-4 * max(1.0, abs(b)):
                fail(f"imp[{i}]: C={a:.6g} P={b:.6g}")

    if native["compressed"] != ref["compressed"]:
        fail(f"compressed mismatch: C={native['compressed']!r} P={ref['compressed']!r}")

    cspans = [list(x) for x in native["output_spans"]]
    pspans = [list(x) for x in ref["output_spans"]]
    if cspans != pspans:
        fail(f"spans mismatch: C={native['output_spans']} P={ref['output_spans']}")

    nc, pr = native["chunk_list"], ref["chunks"]
    if len(nc) != len(pr):
        fail(f"chunk count: C={len(nc)} P={len(pr)}")
    else:
        for i, (c, p) in enumerate(zip(nc, pr)):
            if c["text_start"] != p["text_start"] or c["text_end"] != p["text_end"] \
                    or bool(c["forced"]) != bool(p["forced"]):
                fail(f"chunk[{i}] span/forced mismatch: C={c} P={p}")
            if abs(c["score"] - p["score"]) > 1e-4 * max(1.0, abs(p["score"])):
                fail(f"chunk[{i}] score mismatch: C={c['score']:.6g} P={p['score']:.6g}")

    cs = sorted(native["selected_list"])
    ps = sorted(ref["selected"] + ref["forced"])
    if cs != ps:
        fail(f"selected mismatch: C={cs} P={ps}")

    if failures == 0:
        print(f"ok: e2e ({len(fx['draft_ids'])} draft tokens, "
              f"{len(ref['compressed'])} bytes compressed)")
        print("PASS (1/1)")
        return 0
    print("FAIL (0/1)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
