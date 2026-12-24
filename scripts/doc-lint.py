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
    "README.md",
    "SUPPORT_MATRIX.md",
    "SECURITY.md",
    "engine/CONTRIBUTING.md",
    "engine/README.md",
    "engine/docs/TESTING.md",
    "engine/docs/ADDING_A_FAMILY.md",
    "engine/docs/SHARED_GPU_LAYER.md",
    "engine/docs/DISTRIBUTED.md",
    "engine/docs/MODELS.md",
    "engine/docs/FEATURES.md",
    "engine/docs/PERFORMANCE.md",
    "engine/docs/SERVER.md",
    "engine/docs/SPECULATIVE_DECODING.md",
    "engine/docs/SPECULATIVE_PREFILL.md",
    "engine/docs/SSD_STREAMING.md",
    "engine/docs/METAL.md",
    "docs/APP_BUNDLE.md",
    "docs/CLUSTER.md",
    "docs/CONSOLE.md",
    "docs/ENGINE.md",
    "docs/NODE_LOSS.md",
    "docs/PROXY.md",
    "docs/SPLIT_DOWNLOADS.md",
    "docs/STATES.md",
    "docs/TOPOLOGY.md",
    "supervisor/README.md",
    "launcher/README.md",
    "console/README.md",
    "clients/README.md",
    "recipes/README.md",
    "scripts/README.md",
    "tests/README.md",
)
PUBLIC_DOCS = tuple(d for d in RULE_DOCS if d != "AGENTS.md")
GATE_REACH_DOCS = (
    "AGENTS.md",
    "engine/docs/TESTING.md",
    "supervisor/README.md",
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
    "engine/",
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
    "engine/tests/test_tp_link",
    "tests/tp_e2e.py",
    "scripts/jw.py",
    "launcher/Jucee.app",
    "launcher/Jucee.dmg",
    "supervisor/jucee-supervisor",
    "engine/jucee-engine",
    "engine/ds4",
    "engine/ds4-bench",
    "engine/ds4-agent",
    "engine/ds4-eval",
    "engine/ds4_test",
    "engine/ds4_agent_test",
    "engine/tests/test_deepseek41_graph",
    "engine/tests/test_metal_ssd_experts",
    "engine/tests/test_metal_session_batch",
    "engine/tests/test_qwen4_prefill",
    "engine/gguf-tools/quality-testing/score_official",
    "engine/gguf-tools/quality-testing/score_llama",
    "gguf-tools/quality-testing/score_official",
    "gguf-tools/quality-testing/score_llama",
    "engine/gguf-tools/deepseek4-quantize",
    "gguf-tools/deepseek4-quantize",
    "console/mock/",
    "engine/models/",
    "engine/core/",
    "engine/tests/",
    "engine/docs/",
    "docs/",
    "scripts/",
    "clients/",
    "supervisor/",
    "launcher/",
    "tests/",
    "recipes/",
    "console/",
    "models/",
    "core/",
    "gguf-tools/",
    "speed-bench/",
})
PUBLIC_FORBIDDEN_RE = (
    (re.compile(r"jucee-work"), "desk-local jucee-work path"),
    (re.compile(r"/Users/"), "absolute macOS home path"),
    (re.compile(r"~/work/"), "legacy ~/work/ directory"),
    (re.compile(r"/tmp/[A-Za-z0-9_.-]+"), "hardcoded /tmp/ file path"),
)
SCRIPT_CONTRIBUTING_QUOTE_RE = re.compile(r'CONTRIBUTING\.md,\s*\\?"([^"\\]+)\\?"')


def path_exists(rel, tok):
    if tok.startswith("tests/out/"):
        return True
    candidates = [os.path.join(REPO, tok)]
    if rel.startswith("engine/"):
        candidates.insert(0, os.path.join(REPO, "engine", tok))
    elif rel.startswith("supervisor/"):
        candidates.insert(0, os.path.join(REPO, "supervisor", tok))
    elif rel.startswith("launcher/"):
        candidates.insert(0, os.path.join(REPO, "launcher", tok))
    for c in candidates:
        if os.path.exists(c):
            return True
        if "/tests/" in c and (os.path.exists(c + ".c") or os.path.exists(c + ".m")):
            return True
    return False


def check_paths(errors):
    for rel in RULE_DOCS:
        full = os.path.join(REPO, rel)
        if not os.path.exists(full):
            continue
        text = open(full, encoding="utf-8").read()
        seen = set()
        in_fence = False
        for lineno, line in enumerate(text.splitlines(), 1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            spans = [line] if in_fence else re.findall(r"`([^`]+)`", line)
            for span in spans:
                for raw in re.split(r"[\s,;()\"']+", span):
                    tok = raw.strip(".,:;()[]{}")
                    if not tok.startswith(PATH_PREFIXES):
                        continue
                    if any(ch in tok for ch in ("<", ">", "*", "$", "=", "|", "[", "]", "?", "{", "}")):
                        continue
                    if tok.endswith("/") or tok in ALLOWED_MISSING or tok in seen:
                        continue
                    if re.search(r":\d+(?:-\d+)?$", tok):
                        tok = re.sub(r":\d+(?:-\d+)?$", "", tok)
                    if tok in ALLOWED_MISSING or tok in seen:
                        continue
                    seen.add(tok)
                    if not path_exists(rel, tok):
                        errors.append(f"{rel}:{lineno}: broken path reference `{tok}`")


def check_public_leaks(errors):
    for rel in PUBLIC_DOCS:
        full = os.path.join(REPO, rel)
        if not os.path.exists(full):
            continue
        for lineno, line in enumerate(open(full, encoding="utf-8").read().splitlines(), 1):
            for pattern, label in PUBLIC_FORBIDDEN_RE:
                m = pattern.search(line)
                if m:
                    errors.append(f"{rel}:{lineno}: public doc contains {label} (`{m.group(0)}`)")


def check_gate_reach_dedup(errors):
    for rel in GATE_REACH_DOCS:
        full = os.path.join(REPO, rel)
        if not os.path.exists(full):
            continue
        text = open(full, encoding="utf-8").read()
        if "scripts/gate_reach.py" not in text:
            errors.append(f"{rel}: must cite `scripts/gate_reach.py` as gate-reach authority")
        hits = [name for name in SHAPES_ENGINE_FILES if re.search(rf"\b{re.escape(name)}\b", text)]
        if len(hits) >= 8:
            errors.append(
                f"{rel}: duplicates {len(hits)} supervisor SHAPES_ENGINE filenames inline; defer to scripts/gate_reach.py"
            )


def check_contributing_quotes(errors):
    contrib_path = os.path.join(REPO, "CONTRIBUTING.md")
    if not os.path.exists(contrib_path):
        return
    contrib = " ".join(open(contrib_path, encoding="utf-8").read().replace("`", "").split())
    scripts_dir = os.path.join(REPO, "scripts")
    for name in sorted(os.listdir(scripts_dir)):
        if not name.endswith((".py", ".sh", ".md")):
            continue
        full = os.path.join(scripts_dir, name)
        if not os.path.isfile(full):
            continue
        text = open(full, encoding="utf-8").read()
        for m in SCRIPT_CONTRIBUTING_QUOTE_RE.finditer(text):
            quote = " ".join(m.group(1).replace("`", "").split())
            if quote not in contrib:
                errors.append(f"scripts/{name}: stale CONTRIBUTING.md quote `{quote}`")


def check_scripts_readme_coverage(errors):
    readme_path = os.path.join(REPO, "scripts", "README.md")
    if not os.path.exists(readme_path):
        return
    readme = open(readme_path, encoding="utf-8").read()
    excluded = set()
    ex_path = os.path.join(REPO, "scripts", "publish-exclude.txt")
    if os.path.exists(ex_path):
        for line in open(ex_path, encoding="utf-8"):
            line = line.strip()
            if line.startswith("scripts/"):
                excluded.add(os.path.basename(line))
    scripts_dir = os.path.join(REPO, "scripts")
    for name in sorted(os.listdir(scripts_dir)):
        if name in excluded or not name.endswith((".py", ".sh")):
            continue
        if name not in readme:
            errors.append(f"scripts/README.md: omits public script `scripts/{name}`")


def check_claude_settings_ports(errors):
    path = os.path.join(REPO, ".claude", "settings.json")
    if not os.path.exists(path):
        return
    data = json.load(open(path, encoding="utf-8"))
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
    check_contributing_quotes(errors)
    check_scripts_readme_coverage(errors)
    check_claude_settings_ports(errors)
    if errors:
        for err in errors:
            print(f"FAIL doc-lint: {err}", file=sys.stderr)
        return 1
    print("doc-lint: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
