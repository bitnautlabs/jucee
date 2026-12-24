#!/bin/bash
set -u
cd "$(dirname "$0")/.."

[ "${I_CONFIRM_TARGET:-0}" = "1" ] || {
    echo "REFUSED: this launches ds4-agent on the target model (90.9 GiB)."
    echo "Human-run only. Read this script, then re-run with:"
    echo "    I_CONFIRM_TARGET=1 probes/agent_native_accept.sh"
    exit 1
}

MODEL="${DS4_TARGET_MODEL:-ds4flash.gguf}"
[ -f "$MODEL" ] || { echo "target '$MODEL' not found; set DS4_TARGET_MODEL"; exit 1; }
FIX=tests/long_context_story_prompt.txt
[ -f "$FIX" ] || { echo "missing fixture $FIX"; exit 1; }
DRAFT=gguf/Qwen3.5-0.8B-Q4_K_M.gguf
[ -f "$DRAFT" ] || { echo "missing draft $DRAFT"; exit 1; }
free_gib=$(df -k /System/Volumes/Data | awk 'NR==2{print int($4/1048576)}')
[ "$free_gib" -ge 15 ] || { echo "disk free ${free_gib} GiB < 15; abort"; exit 1; }
pgrep -x jucee-engine >/dev/null && { echo "a jucee-engine is running; stop it first"; exit 1; }

RD=/tmp/agent_native_accept
mkdir -p "$RD"
echo "== free disk: ${free_gib} GiB; results in $RD =="

python3 - <<'PY'
import re, json
t = open('tests/long_context_story_prompt.txt').read()
ones = {w: i for i, w in enumerate(['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve','thirteen','fourteen','fifteen','sixteen','seventeen','eighteen','nineteen'])}
tens = {w: 10*i for i, w in enumerate(['','','twenty','thirty','forty','fifty','sixty','seventy','eighty','ninety'])}
def w2n(s):
    v = 0
    for p in s.lower().replace('-',' ').replace(' and ',' ').split():
        if p in ones: v += ones[p]
        elif p in tens: v += tens[p]
        else: return None
    return v
truth = {m.group(1): str(w2n(m.group(2))) for m in re.finditer(
    r'\b(Bob|Alice|Clara|Diego|Elena|Felix|Greta|Hugo|Iris|Jonas|Kira|Leo|Marta|Nadia|Owen|Priya) was assigned the number ([a-z\- ]+?)\.', t)}
assert len(truth) == 16, truth
json.dump(truth, open('/tmp/agent_truth.json', 'w'))
print('truth derived: 16 entries')
PY

{
    cat "$FIX"
    printf '\n'
    printf 'Second turn, same ledger: reply with exactly one line, the number you assigned to Iris, in the form Iris=number. No prose.\n'
} | /usr/bin/time -l ./ds4-agent \
        --model "$MODEL" \
        --spec-prefill \
        --spec-prefill-model "$DRAFT" \
        --spec-prefill-keep 0.25 --spec-prefill-batch 2048 \
        --trace "$RD/agent.trace" \
        --non-interactive 2>&1 | tee "$RD/agent.log"

echo "== scoring =="
python3 - <<'PY'
import json, re
truth = json.load(open('/tmp/agent_truth.json'))
names = list(truth)
log = open('/tmp/agent_native_accept/agent.log', errors='replace').read()

arch = re.search(r'\[sp-native\] arch: layers=(\d+) hidden=(\d+) ffn=(\d+).*', log)
ok_arch = bool(arch and arch.group(1) == '24' and arch.group(2) == '1024')
print(('PASS' if ok_arch else 'FAIL'), 'native draft engaged:',
      arch.group(0).strip() if arch else 'no arch line')

comp = re.findall(r'speculative prefill:\s*(\d+)\s*->\s*(\d+)', log)
keep_ok = any(int(b) < int(a) * 0.6 for a, b in comp)
print(('PASS' if keep_ok else 'WARN'), 'compression events:', comp or 'none parsed')

first = {}
for m in re.finditer(r'(' + '|'.join(names) + r')\s*=\s*(\d+)', log):
    first.setdefault(m.group(1), m.group(2))
score = sum(1 for n in names if first.get(n) == truth[n])
wrong = [f"{n}={first[n]}!={truth[n]}" for n in names if n in first and first[n] != truth[n]]
print(('PASS' if score == 16 else 'FAIL'),
      f'ledger {score}/16 correct', f'wrong={wrong}' if wrong else '')

iris2 = re.findall(r'Iris\s*=\s*(\d+)', log)
print(('PASS' if len(iris2) >= 2 and iris2[-1] == truth['Iris'] else 'WARN'),
      f'Iris turn-2 reply: {iris2[-1] if iris2 else "not found"} (truth {truth["Iris"]}, occurrences {len(iris2)})')

trace = open('/tmp/agent_native_accept/agent.trace', errors='replace').read() if __import__('os').path.exists('/tmp/agent_native_accept/agent.trace') else ''
reuse = re.findall(r'cached=(\d+)', log + '\n' + trace)
reused = [int(n) for n in reuse if int(n) > 0]
print(('PASS' if reused else 'WARN'), 'target KV reuse:',
      f'cached>0 observed (max {max(reused)})' if reused else 'no cached>0 line in log/trace')

print(('PASS' if 'FAIL' not in log and 'error' not in log.lower() else 'WARN'),
      'no error/FAIL lines in log')
PY

echo "== done. Full log: $RD/agent.log (peak RSS line above from /usr/bin/time) =="
echo "   Oracle parity (dev harness, no target): python3 probes/sp_scorer.py"
echo "   -- the in-process MLX worker was removed in Phase 6."
