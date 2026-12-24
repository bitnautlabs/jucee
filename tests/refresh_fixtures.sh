#!/bin/bash
# Refresh the console's fixtures from a supervisor that is really answering.
#
# `console/mock/*.json` is what `?mock=1` draws the whole page from — the design
# is reviewed against it, and the console harness reads several of them as its
# own fixtures. They are copies of payloads a supervisor sent, kept by hand,
# which is how a fixture comes to be missing a field the server has been sending
# for a month: the page is then reviewed, and tested, against a server that does
# not exist any more.
#
# This starts a supervisor on this machine's own fixtures — the fake engine, the
# fake downloader, the console GGUF set — reads every payload the mock mode
# reads, and compares them, field by field, with the ones in the repository. It
# writes nothing over `console/mock/` unless told to.
#
#   tests/refresh_fixtures.sh                  # dump and compare
#   tests/refresh_fixtures.sh --out /tmp/x     # keep the dump to look at
#
# What it found the first time it ran changes what "refresh the fixtures" can
# mean. The committed fixtures are **not** a stale copy of a live server: they
# are a *richer machine* — three models, four peers, a transfer in flight, a
# metrics history — and this machine, alone, cannot produce them. A live dump is
# a different shape: `peers.json` is 378 bytes against the fixture's 7453,
# because there are no other machines, and `flags.json` is `{}` because the fake
# engine serves no flags.
#
# So the useful thing this does is say exactly where the two disagree: which
# fields the fixtures are missing and which they carry that the server has
# stopped sending. That is the drift the audit was worried about, and it is
# reported rather than overwritten.
#
# Two files are deliberately never compared or written: `state.solo.json` and
# `state.degraded.json` describe machines a healthy supervisor cannot be asked
# to be — one that has measured nothing, and a cluster of one — so they stay
# hand-made. `logs` is not read either: the mock mode asks for it without an
# extension and a supervisor's own log is about the machine it runs on, not
# about the fixtures.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
BIN=${REFRESH_SUPERVISOR:-$HERE/c_supervisor.sh}
OUT=
KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT=$2; KEEP=1; shift 2 ;;
    -h|--help) sed -n '2,37p' "$0"; exit 0 ;;
    *) echo "refresh_fixtures: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -x "$BIN" ] || { echo "refresh_fixtures: no supervisor at $BIN (build it with make -C supervisor)" >&2; exit 1; }
command -v python3 >/dev/null || { echo "refresh_fixtures: python3 is needed" >&2; exit 1; }

PORT=${REFRESH_PORT:-8873}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/ds4-fixtures.XXXXXX")
[ -n "$OUT" ] || OUT=$WORK/dump
SUP=
cleanup() {
  [ -n "$SUP" ] && kill "$SUP" 2>/dev/null
  rm -rf "$WORK"
  exit "${1:-0}"
}
trap 'exit 1' INT TERM
trap cleanup EXIT

mkdir -p "$OUT" "$WORK/models"
python3 "$HERE/make_fake_gguf.py" --set console "$WORK/models" >/dev/null

cat > "$WORK/models.ini" <<EOF
[deepseek-v4-flash]
model = $WORK/models/DeepSeek-V4-Flash-Q4_K_M.gguf
ctx = 32768

[glm-air]
model = $WORK/models/GLM-4.7-Air-UD-Q4_K_XL.gguf
ctx = 131072

[gpt-oss]
model = $WORK/models/gpt-oss-120b-MXFP4.gguf
ctx = 65536

[deepseek-32k]
model = $WORK/models/DeepSeek-V4-Flash-Q4_K_M.gguf
ctx = 32768
EOF
printf 'a fake app bundle\n' > "$WORK/app.zip"
cat > "$WORK/nodes.json" <<EOF
[{"nodeId":"ghost","name":"a machine that is off","host":"127.0.0.1","port":1,"model":"","seenAt":0}]
EOF

cat > "$WORK/child.sh" <<'EOF'
#!/bin/sh
echo "0921 16:32:11 jucee-engine: chat ctx=0..7:7 prompt start"
echo "0921 16:32:12 jucee-engine: chat ctx=0..7:7 prefill chunk 7/7 (100.0%) chunk=0.00 t/s avg=7.61 t/s 0.920s"
echo "0921 16:32:12 jucee-engine: chat ctx=0..7:7 prompt done 0.920s"
echo "0921 16:32:12 jucee-engine: chat ctx=0..7:7 TTFT(first generated token)=0.923s draft=0.000s"
echo "0921 16:32:14 jucee-engine: chat ctx=7..57:50 gen=50 THINKING decoding chunk=23.21 t/s avg=23.21 t/s 2.154s"
echo "0921 16:32:25 jucee-engine: ds4: memory: KV 0.61 GiB + buffers 0.25 GiB + resident model 87.34 GiB = 88.20 GiB planned"
echo "0921 16:32:25 jucee-engine: ds4: memory detail: ctx=32768 prefill_cap=4096 backend=metal"
echo "0921 16:32:27 jucee-engine: chat ctx=0..7:7 gen=351 finish=stop reason=stop token token=1 15.695s"
exec python3 "__HERE__/legacy_server.py" "$@"
EOF
sed -i '' "s|__HERE__|$HERE|" "$WORK/child.sh" 2>/dev/null \
  || sed -i "s|__HERE__|$HERE|" "$WORK/child.sh"
chmod +x "$WORK/child.sh"

"$BIN" --port "$PORT" --host 127.0.0.1 --no-peers --allow-control \
  --dashboard-dir "$ROOT/console" --models-dir "$WORK/models" \
  --registry "$WORK/models.ini" --log "$WORK/sup.log" \
  --downloader "$HERE/fake_downloader.sh" \
  --self "$WORK/child.sh" --app-bundle "$WORK/app.zip" \
  --nodes-file "$WORK/nodes.json" > "$WORK/stdout" 2>&1 &
SUP=$!
for _ in $(seq 1 60); do
  curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$PORT/health" && break
  sleep 0.1
done

curl -s --noproxy '*' -o /dev/null -X POST -H 'Content-Type: application/json' \
  -d '{"modelId":"deepseek-v4-flash"}' "http://127.0.0.1:$PORT/instance"
for _ in $(seq 1 60); do
  curl -s --noproxy '*' "http://127.0.0.1:$PORT/instance" | grep -q '"state":"ready"' && break
  sleep 0.25
done
sleep 1

written=0
for pair in "supervisor.json:supervisor" "models.json:models" "scan.json:models/scan" \
            "catalog.json:models/catalog" "download.json:models/download" \
            "peers.json:peers" "flags.json:v1/feature-flags" "state.json:state"; do
  name=${pair%%:*}
  route=${pair#*:}
  body=$(curl -s --noproxy '*' "http://127.0.0.1:$PORT/$route")
  if [ -z "$body" ]; then
    echo "refresh_fixtures: /$route answered nothing; $name left alone" >&2
    continue
  fi
  if printf '%s' "$body" | python3 -c '
import json, sys
obj = json.load(sys.stdin)
with open(sys.argv[1] + ".new", "w") as f:
    json.dump(obj, f, indent=2, ensure_ascii=False)
    f.write("\n")
' "$OUT/$name" 2>/dev/null; then
    mv "$OUT/$name.new" "$OUT/$name"
    written=$((written + 1))
  else
    rm -f "$OUT/$name.new"
    echo "refresh_fixtures: /$route did not answer JSON; $name left alone" >&2
  fi
done

echo "refresh_fixtures: wrote $written files into $OUT"
python3 - "$OUT" "$ROOT/console/mock" <<'DRIFT'
import json, os, sys
dumped, committed = sys.argv[1], sys.argv[2]

def keys_of(obj):
    if isinstance(obj, dict):
        return set(obj)
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        return set(obj[0])
    return set()

drift = 0
for name in sorted(os.listdir(dumped)):
    if not name.endswith(".json"):
        continue
    repo_path = os.path.join(committed, name)
    if not os.path.exists(repo_path):
        print("  %-18s not in the repository at all" % name)
        drift += 1
        continue
    with open(os.path.join(dumped, name)) as f:
        live = json.load(f)
    with open(repo_path) as f:
        repo = json.load(f)
    if not keys_of(live):
        print("  %-18s nothing to compare: this answer was empty" % name)
        continue
    missing = keys_of(live) - keys_of(repo)
    extra = keys_of(repo) - keys_of(live)
    if not missing and not extra:
        print("  %-18s the same fields" % name)
        continue
    drift += 1
    print("  %-18s" % name)
    if missing:
        print("      the fixture is missing: %s" % ", ".join(sorted(missing)))
    if extra:
        print("      this answer did not have: %s" % ", ".join(sorted(extra)))
print("refresh_fixtures: %d of the fixtures differ in their fields" % drift)
DRIFT
if [ "$KEEP" = "1" ]; then
  echo "  (the dump is in $OUT; console/mock was not touched)"
else
  echo "  (console/mock was not touched)"
fi
echo "  (state.solo.json and state.degraded.json are hand-made and were not touched)"
