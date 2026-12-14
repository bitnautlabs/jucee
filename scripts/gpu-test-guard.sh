#!/bin/sh
stuck=$(python3 -c 'import os, re, subprocess, time
pat = re.compile(r"^(?:test_|ds4(?:$|[-_]))")
def scan():
    r = subprocess.run(["ps", "-axo", "pid=,stat=,comm="], capture_output=True, text=True)
    out = {}
    for line in (r.stdout if r.returncode == 0 else "").splitlines():
        p = line.strip().split(None, 2)
        if len(p) < 3 or "E" not in p[1]: continue
        name = os.path.basename(p[2].strip().strip("()"))
        if pat.match(name): out[p[0]] = (p[0], p[1], p[2].strip())
    return out
first = scan()
if first:
    time.sleep(0.3)
    second = scan()
    rows = [second[k] for k in first if k in second]
    if rows:
        desc = ", ".join(f"PID {pid} ({comm}, {stat})" for pid, stat, comm in rows)
        print(f"REBOOT REQUIRED: {desc} is wedged in macOS kernel exit (?E) and holding GPU memory; reboot this Mac before running GPU tests")
' 2>/dev/null)
if [ -n "$stuck" ]; then
  printf '%s\n' "$stuck"
  exit 0
fi
[ -n "${DS4_TEST_ALLOW_BUSY:-}" ] && exit 0
if [ -z "${JW_KT_CPU_ONLY:-}" ]; then
  other=$(python3 -c 'import os, re, shlex, subprocess
r = subprocess.run(["ps", "-axo", "pid=,ppid=,stat=,args="], capture_output=True, text=True)
rows, ppids = [], {}
for line in (r.stdout if r.returncode == 0 else "").splitlines():
    p = line.strip().split(None, 3)
    if len(p) < 4: continue
    ppids[p[0]] = p[1]
    rows.append(p)
anc, cur = set(), str(os.getpid())
while cur and cur not in anc:
    anc.add(cur)
    cur = ppids.get(cur, "")
pat = re.compile(r"(?:^|/)tests/test_[A-Za-z0-9_]+$")
for pid, _, stat, args in rows:
    if pid in anc or "Z" in stat or "E" in stat: continue
    try: argv0 = shlex.split(args)[0]
    except Exception: argv0 = args.split()[0]
    if pat.search(argv0):
        print(f"another ds4 test is already running (PID {pid}: {argv0}); wait for it to finish so GPU tests do not collide on Metal, or set DS4_TEST_ALLOW_BUSY=1")
        break
' 2>/dev/null)
  if [ -n "$other" ]; then
    printf '%s\n' "$other"
    exit 0
  fi
fi
jucee_port() {
  if [ -r "$HOME/.jucee/port" ]; then tr -dc '0-9' < "$HOME/.jucee/port"
  elif [ -f "$HOME/.jucee/models.ini" ] || [ -f "$HOME/.ds4/models.ini" ]; then echo 8000
  else echo 47291; fi
}
body=$(curl -s -m 3 --noproxy '*' "http://127.0.0.1:${JUCEE_PORT:-$(jucee_port)}/instance" 2>/dev/null) || exit 0
read -r state model <<EOF
$(printf '%s' "$body" | python3 -c 'import json, sys
try: d = json.load(sys.stdin)
except Exception: d = {}
print(d.get("state") or "", d.get("modelId") or "")')
EOF
case "$state" in
  ""|off|failed) exit 0 ;;
esac
echo "this machine has ${model:-a model} loaded ($state), and a GPU test now would take memory that model needs. Stop the model first, or set DS4_TEST_ALLOW_BUSY=1"
