#!/bin/bash
set -u
ROOT=$(git rev-parse --show-toplevel) || exit 2
BASE=$ROOT/scripts/layer-guard.baseline
scan() {
  git -C "$ROOT" grep --cached -n -E "(kernel|ds4_gpu)_(qwen4|glm53|glm|dsv41|dsv4|deepseek4|muse|hy4|ergo|qwen35|mistral5|m5)_[A-Za-z0-9_]+" -- \
      'engine/*.c' 'engine/*.m' 'engine/*.h' 'engine/*.metal' 'engine/core/*' 'engine/metal/*' 'engine/models/*' 2>/dev/null |
  python3 -c '
import sys, re
def fam_of_id(i):
    for tok, fam in (("_qwen4_", "qwen"), ("_qwen35_", "qwen35"), ("_dsv41_", "v41"),
                     ("_glm53_", "glm"), ("_glm_", "glm"), ("_muse_", "muse"),
                     ("_hy4_", "hy4"), ("_ergo_", "ergo"), ("_mistral5_", "mistral5"),
                     ("_m5_", "mistral5")):
        if tok in i: return fam
    return "v4"
def fam_of_file(f):
    if f == "engine/ds4_qwen_runtime.c": return "qwen35"
    m = re.match(r"engine/models/(\w+)/", f)
    return {"qwen4": "qwen", "glm53": "glm", "dsv4": "v4", "dsv41": "v41"}.get(m.group(1), m.group(1)) if m else "shared"
seen = set()
pat = re.compile(r"\b(?:kernel|ds4_gpu)_(?:qwen4|glm53|glm|dsv41|dsv4|deepseek4|muse|hy4|ergo|qwen35|mistral5|m5)_\w+")
for line in sys.stdin:
    f, _, text = line.rstrip("\n").split(":", 2)
    if f.startswith("engine/tests/") or f.endswith(".h"): continue
    code = text.split("//", 1)[0]
    if code.lstrip().startswith(("*", "/*")): continue
    ff = fam_of_file(f)
    for ident in pat.findall(code):
        if ff != fam_of_id(ident): seen.add(f + "\t" + ident)
print("\n".join(sorted(seen)))
'
}
case ${1:-check} in
  check)
    [ -f "$BASE" ] || { echo "layer-guard: this tree has no baseline yet; nothing checked"; exit 0; }
    NOW=$(scan)
    NEW=$(comm -13 <(sed '/^$/d' "$BASE" | sort) <(printf "%s\n" "$NOW" | sed '/^$/d' | sort))
    GONE=$(comm -23 <(sed '/^$/d' "$BASE" | sort) <(printf "%s\n" "$NOW" | sed '/^$/d' | sort) | wc -l | tr -d ' ')
    [ "$GONE" -gt 0 ] && echo "layer-guard: $GONE baseline crossings are gone; scripts/layer-guard.sh baseline drops them"
    if [ -n "$NEW" ]; then
      echo "layer-guard: a family-named kernel or GPU call is reached from another family or the shared files:"
      printf "  %s\n" $NEW | sed 's/\t/  /'
      echo "Move the operation into engine/core/ under a core name (CONTRIBUTING.md, \"Keep shared GPU operations in engine/core/\")."
      exit 1
    fi
    python3 "$ROOT/scripts/layer_guard_defs.py" || exit 1 ;;
  baseline)
    NOW=$(scan | sed '/^$/d' | sort)
    if [ -f "$BASE" ]; then
      ADD=$(comm -13 <(sort "$BASE") <(printf "%s\n" "$NOW") | python3 -c '
import sys, collections
old = collections.Counter(l.split("\t")[0] for l in open(sys.argv[1]) if l.strip())
now = collections.Counter(l.split("\t")[0] for l in sys.argv[2].splitlines() if l.strip())
add = [l.rstrip("\n") for l in sys.stdin if l.strip()]
grow = {f for f in {a.split("\t")[0] for a in add} if now[f] > old[f]}
for a in add:
    if a.split("\t")[0] in grow: print(a)
    else: print("renamed in place: " + a, file=sys.stderr)
' "$BASE" "$NOW")
      [ -n "$ADD" ] && { echo "layer-guard: the baseline only shrinks; these are new:"; printf "  %s\n" "$ADD"; exit 1; }
    fi
    if [ -n "$NOW" ]; then printf "%s\n" "$NOW" > "$BASE"; else : > "$BASE"; fi
    echo "layer-guard: baseline $(sed '/^$/d' "$BASE" | wc -l | tr -d ' ') crossings" ;;
  install)
    H=$(git -C "$ROOT" rev-parse --git-path hooks)/pre-commit
    [ -f "$H" ] || { echo "layer-guard: no pre-commit hook; install personal-guard.sh first"; exit 1; }
    grep -q "layer-guard.sh" "$H" || python3 - "$H" <<'PY'
import sys
p = sys.argv[1]; L = open(p).read().rstrip("\n").split("\n")
i = max(k for k, l in enumerate(L) if l.strip() == "exit 0")
L[i:i] = ['G="$(git rev-parse --show-toplevel)/scripts/layer-guard.sh"; if [ -x "$G" ]; then "$G" check || exit 1; fi']
open(p, "w").write("\n".join(L) + "\n")
PY
    echo "layer-guard: on $H" ;;
  *) echo "usage: layer-guard.sh check|baseline|install"; exit 2 ;;
esac
