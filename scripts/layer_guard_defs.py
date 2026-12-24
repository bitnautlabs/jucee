#!/usr/bin/env python3
import re, subprocess, sys

ROOT = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
MIN_TOKENS = 40
TAG = re.compile(r"layer:\s*(own|faster than core)\s*:\s*\S", re.I)
KERNEL = re.compile(r"\bkernel\s+void\s+(kernel_\w+)\s*\(")
HOSTFN = re.compile(r"^(?:static\s+|inline\s+)*[A-Za-z_][\w\s\*]*?\b(ds4_gpu_\w+)\s*\(")


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout


def staged(path):
    return git("show", f":{path}")


def owner(path):
    m = re.match(r"engine/models/(\w+)/", path)
    if m: return m.group(1)
    if path.startswith("engine/core/"): return "core"
    return "shared"


def strip(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def defs(path, text):
    lines = text.split("\n"); out = []
    is_metal = path.endswith(".metal")
    for i, l in enumerate(lines):
        m = KERNEL.search(l) if is_metal else (HOSTFN.match(l) if not l[:1].isspace() else None)
        if not m: continue
        j, depth, started, body = i, 0, False, []
        while j < len(lines) and j < i + 4000:
            s = strip(lines[j])
            if not started and ";" in s and "{" not in s and ")" in s and j > i: break
            if not started and "{" in s: started = True
            if started:
                body.append(lines[j]); depth += s.count("{") - s.count("}")
                if depth <= 0: break
            j += 1
        if started: out.append((m.group(1), i, "\n".join(body)))
    return out


def tokens(name, body):
    toks = re.findall(r"[A-Za-z_]\w*|\d[\w.]*|\S", strip(body))
    return tuple("NAME" if t == name else t for t in toks)


def main():
    files = [f for f in git("ls-files", "-s", "engine/core", "engine/models", "engine/ds4_metal.m").split("\n") if f]
    files = [f.split("\t", 1)[1] for f in files]
    files = [f for f in files if f.endswith((".metal", ".m", ".c")) and "/tests/" not in f]
    changed = set(git("diff", "--cached", "--name-only", "--diff-filter=AMR").split())
    added_lines = {}
    for f in changed:
        if f not in files: continue
        nums = set()
        for h in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", git("diff", "--cached", "-U0", "--", f), re.M):
            start, n = int(h.group(1)), int(h.group(2) or 1)
            nums.update(range(start - 1, start - 1 + n))
        added_lines[f] = nums
    corpus = {}
    new_defs = []
    head_text = git("grep", "-h", "-o", "-E",
                    r"(kernel[[:space:]]+void[[:space:]]+kernel_[[:alnum:]_]+|ds4_gpu_[[:alnum:]_]+[[:space:]]*\()",
                    "HEAD", "--", "engine", "ds4")
    head_names = set(re.findall(r"(kernel_\w+|ds4_gpu_\w+)", head_text))
    for f in files:
        text = staged(f)
        for name, i, body in defs(f, text):
            tk = tokens(name, body)
            if len(tk) >= MIN_TOKENS: corpus.setdefault(tk, []).append((f, name))
            if f in added_lines and i in added_lines[f]:
                new_defs.append((f, name, i, tk, text.split("\n")))
    refusals = []
    for f, name, i, tk, lines in new_defs:
        mine = owner(f)
        if len(tk) >= MIN_TOKENS:
            twins = [(p, n) for p, n in corpus.get(tk, []) if (p, n) != (f, name) and owner(p) != mine
                     and (owner(p) == "core" or owner(p) not in ("shared",))]
            if twins:
                p, n = twins[0]
                refusals.append(f"{f}: {name} is {n} in {p} token for token -- call the shared one (in engine/core/, "
                                f"moved there first if it is another family's)")
        if mine not in ("core", "shared") and name not in head_names:
            above = "\n".join(lines[max(0, i - 4):i + 1])
            if not TAG.search(above):
                refusals.append(f"{f}: {name} is new in a family's folder with no reason tag on the lines above it "
                                f"('layer: own: <the family's own math or format>' or 'layer: faster than core: "
                                f"<measurement>'); shared work goes in engine/core/")
    for r in refusals: print("layer-guard: " + r)
    return 1 if refusals else 0


if __name__ == "__main__":
    sys.exit(main())
