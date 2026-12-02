#!/usr/bin/env python3
"""Check Jucee agent rules and linked docs for broken paths, public leaks, and config drift.

Usage:
    python3 scripts/doc-lint.py [--help]
"""
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE_DOCS = (
    "AGENTS.md",
    "CONTRIBUTING.md",
    "ds4/AGENT.md",
    "ds4/CONTRIBUTING.md",
    "scripts/README.md",
)
PUBLIC_DOCS = (
    "CONTRIBUTING.md",
    "ds4/AGENT.md",
    "ds4/CONTRIBUTING.md",
    "ds4/docs/TESTING.md",
    "scripts/README.md",
)
GATE_REACH_DOCS = (
    "AGENTS.md",
    "ds4/docs/TESTING.md",
)
SHAPES_ENGINE_FILES = (
    "engine_ds4.c",
    "argv.c",
    "registry.c",
    "supervisor.c",
    "util.c",
    "launch.c",
    "relay.c",
    "cluster.c",
    "tensor.c",
    "settings.c",
    "status.c",
    "gguf.c",
)
PATH_PREFIXES = (
    "scripts/",
    "clients/",
    "docs/",
    "ds4/",
    "supervisor/",
    "launcher/",
    "tests/",
    "recipes/",
    "console/",
    "models/",
    "core/",
    "gguf-tools/",
    "speed-bench/",
)
ALLOWED_MISSING = frozenset({
    "ds4/tests/test_tp_link",
    "tests/tp_e2e.py",
    "scripts/jw.py",
    "launcher/Jucee.app",
})
PUBLIC_FORBIDDEN_RE = (
    (re.compile(r"jucee-work"), "desk-local jucee-work path"),
    (re.compile(r"/Users/"), "absolute macOS home path"),
    (re.compile(r"~/work/"), "legacy ~/work/ directory"),
    (re.compile(r"/tmp/[A-Za-z0-9_.-]+"), "hardcoded /tmp/ file path"),
)


def check_paths(errors):
    for rel in RULE_DOCS:
        full = os.path.join(REPO, rel)
        if not os.path.exists(full):
            if rel == "AGENTS.md":
                continue
            errors.append(f"missing rule doc: {rel}")
            continue
        text = open(full).read()
        seen = set()
        for lineno, line in enumerate(text.splitlines(), 1):
            for span in re.findall(r"`([^`]+)`", line):
                for raw in re.split(r"[\s,;()\"']+", span):
                    tok = raw.strip(".,:;()[]{}")
                    if not tok.startswith(PATH_PREFIXES):
                        continue
                    if any(ch in tok for ch in ("<", ">", "*", "$", "=", "|", "[", "]")):
                        continue
                    if tok in ALLOWED_MISSING or tok in seen:
                        continue
                    seen.add(tok)
                    candidates = [os.path.join(REPO, tok)]
                    if rel.startswith("ds4/"):
                        candidates.insert(0, os.path.join(REPO, "ds4", tok))
                    if not any(os.path.exists(c) for c in candidates):
                        errors.append(f"{rel}:{lineno}: broken path reference `{tok}`")


def check_public_leaks(errors):
    for rel in PUBLIC_DOCS:
        full = os.path.join(REPO, rel)
        if not os.path.exists(full):
            continue
        for lineno, line in enumerate(open(full).read().splitlines(), 1):
            for pattern, label in PUBLIC_FORBIDDEN_RE:
                m = pattern.search(line)
                if m:
                    errors.append(f"{rel}:{lineno}: public doc contains {label} (`{m.group(0)}`)")


def check_gate_reach_dedup(errors):
    for rel in GATE_REACH_DOCS:
        full = os.path.join(REPO, rel)
        if not os.path.exists(full):
            continue
        text = open(full).read()
        if "scripts/gate_reach.py" not in text:
            errors.append(f"{rel}: must cite `scripts/gate_reach.py` as gate-reach authority")
        hits = [name for name in SHAPES_ENGINE_FILES if re.search(rf"\b{re.escape(name)}\b", text)]
        if len(hits) >= 8:
            errors.append(
                f"{rel}: duplicates {len(hits)} supervisor SHAPES_ENGINE filenames inline; defer to scripts/gate_reach.py"
            )


def check_claude_settings_ports(errors):
    path = os.path.join(REPO, ".claude", "settings.json")
    if not os.path.exists(path):
        return
    data = json.load(open(path))
    allow = set((data.get("permissions") or {}).get("allow") or [])
    for rule in sorted(allow):
        if ":8000/" in rule:
            counterpart = rule.replace(":8000/", ":47291/")
            if counterpart not in allow:
                errors.append(f".claude/settings.json: missing :47291 counterpart for {rule}")


def main(argv):
    if any(arg in ("-h", "--help") for arg in argv):
        print(__doc__.strip())
        return 0
    errors = []
    check_paths(errors)
    check_public_leaks(errors)
    check_gate_reach_dedup(errors)
    check_claude_settings_ports(errors)
    if errors:
        for err in errors:
            print(f"FAIL doc-lint: {err}", file=sys.stderr)
        return 1
    print("doc-lint: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
