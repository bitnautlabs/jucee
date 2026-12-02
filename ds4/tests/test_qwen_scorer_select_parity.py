#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixtures", default="tests/fixtures/qwen_scorer_select", nargs="?")
    args = ap.parse_args()

    import qwen_scorer_select_ref as ref

    fdir = ROOT / args.fixtures
    files = sorted(p for p in fdir.glob("*.json")
                   if p.name != "index.json"
                   and not p.name.endswith((".imp.json", ".off.json", ".msgs.json",
                                            ".struct.json")))
    if not files:
        print("ERROR: no fixture cases", file=sys.stderr)
        return 2

    bin_path = ROOT / "tests" / "test_qwen_scorer_select"
    failures = 0
    for fx in files:
        case = json.loads(fx.read_text(encoding="utf-8"))
        name = fx.stem
        prompt = case["prompt"]
        imp = case["importance"]
        offsets = case["offsets"]
        pool = case.get("pool", 13)
        chunk = case.get("chunk", 32)
        keep = case.get("keep", 0.25)
        delimiter = case.get("delimiter", "[...]")
        msgs = case["messages"]
        steps = case.get("steps", [imp])

        tmpdir = Path("/tmp") / f"dssel_{name}"
        tmpdir.mkdir(parents=True, exist_ok=True)
        imp_path = tmpdir / "imp.json"
        imp_path.write_text(json.dumps(imp))
        ptext = tmpdir / "prompt.txt"
        ptext.write_text(prompt, encoding="utf-8")
        off_path = tmpdir / "off.json"
        off_path.write_text(json.dumps(offsets))
        msg_path = tmpdir / "msgs.json"
        msg_path.write_text(json.dumps(msgs))

        structural = case.get("structural")
        if structural is None:
            structural = []
            for m in msgs:
                structural += ref._message_structural_spans(
                    m, case.get("prompt_format", "deepseek"),
                    m["target_start"], m["target_end"])
        cmd = [str(bin_path), str(imp_path), str(ptext),
               "--pool", str(pool), "--chunk", str(chunk),
               "--keep", str(keep), "--delimiter", delimiter,
               "--offsets", str(off_path), "--messages", str(msg_path)]
        if structural:
            spath = tmpdir / "struct.json"
            spath.write_text(json.dumps([[int(a), int(b)] for a, b in structural]))
            cmd += ["--structural", str(spath)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"FAIL (crashed): {name}\n{proc.stderr}", file=sys.stderr)
            failures += 1
            continue
        native = json.loads(proc.stdout)

        mdicts = []
        for m in msgs:
            mdicts.append({k: m[k] for k in
                           ("role", "content", "pinned", "target_start",
                            "target_end", "select_start", "select_end",
                            "eligible", "draft_start", "draft_token_indices")})
        try:
            r = ref.run(prompt, mdicts, steps, offsets,
                        pool=pool, chunk=chunk, keep=keep, delimiter=delimiter)
        except Exception as exc:
            print(f"FAIL (reference error): {name}: {exc}", file=sys.stderr)
            failures += 1
            continue

        def fail(msg):
            nonlocal failures
            failures += 1
            print(f"FAIL: {name}: {msg}", file=sys.stderr)

        if native["compressed"] != r["compressed"]:
            fail("compressed mismatch: C=%r P=%r" % (native["compressed"], r["compressed"]))

        cspans = [list(x) for x in native["output_spans"]]
        pspans = [list(x) for x in r["output_spans"]]
        if cspans != pspans:
            fail(f"spans mismatch: C={native['output_spans']} P={r['output_spans']}")

        nc = native["chunk_list"]
        pr = r["chunks"]
        if len(nc) != len(pr):
            fail(f"chunk count mismatch: C={len(nc)} P={len(pr)}")
        else:
            for i, (c, p) in enumerate(zip(nc, pr)):
                if c["text_start"] != p["text_start"] or c["text_end"] != p["text_end"] \
                        or bool(c["forced"]) != bool(p["forced"]):
                    fail(f"chunk[{i}] span/forced mismatch: C={c} P={p}")
                if abs(c["score"] - p["score"]) > 1e-4 * max(1.0, abs(p["score"])):
                    fail(f"chunk[{i}] score mismatch: C={c['score']:.6g} P={p['score']:.6g}")

        cs = sorted(native["selected_list"])
        ps = sorted(r["selected"] + r["forced"])
        if cs != ps:
            fail(f"selected mismatch: C={cs} P={ps}")

        print(f"ok: {name} ({len(imp)} tokens, {len(r['chunks'])} chunks, "
              f"{len(r['compressed'])} bytes compressed)")

    print(f"\n{'PASS' if failures == 0 else 'FAIL'} ({len(files) - failures}/{len(files)})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
