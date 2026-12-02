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

    fixture = ROOT / "tests" / "fixtures" / "qwen_chat_template_golden.json"
    goldens = {}
    if fixture.exists():
        goldens = json.loads(fixture.read_text())
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(snap))

    cases = [
        ("one-shot", None, "Hello, world!"),
        ("one-shot-system", "You are helpful.", "Hi there!"),
        ("serialized", None, "<|User|>hello\n<|Assistant|>hi"),
        ("serialized-system", "sys", "<|User|>hello\n<|Assistant|>hi"),
    ]

    bin_path = ROOT / "tests" / "test_qwen_template"
    if not bin_path.exists():
        print("ERROR: build tests/test_qwen_template first", file=sys.stderr)
        return 2

    failures = 0
    for label, system, content in cases:
        golden = goldens[label]

        cmd = [str(bin_path), str(model)]
        if system:
            cmd += ["--system", system]
        cmd.append(content)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"FAIL (crashed): {label} {content!r}\n{proc.stderr}", file=sys.stderr)
            failures += 1
            continue
        native = json.loads(proc.stdout)
        one = native["one_shot"]
        ser = native["serialized"]
        ok = one == golden and ser == golden
        if not ok:
            failures += 1
            print(f"FAIL: {label}")
            print(f"  golden={golden!r}")
            print(f"  one   ={one!r}")
            print(f"  ser   ={ser!r}")
        else:
            print(f"ok: {label}")

    snap_tmpl = goldens["_template"]
    proc = subprocess.run([str(bin_path), str(model), ""], capture_output=True, text=True)
    native = json.loads(proc.stdout)
    gguf_tmpl = native["template"]
    ok_tmpl = gguf_tmpl == snap_tmpl
    if not ok_tmpl:
        failures += 1
        print("FAIL: template identity")
        print(f"  snapshot len={len(snap_tmpl)}")
        print(f"  gguf     len={len(gguf_tmpl) if gguf_tmpl else 0}")
    else:
        print("ok: template identity (pinned to official chat_template.jinja)")

    print(f"\n{'PASS' if failures == 0 else 'FAIL'} ({len(cases) + 1 - failures}/{len(cases) + 1})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
