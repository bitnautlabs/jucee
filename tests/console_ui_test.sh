#!/bin/bash

export DS4_NO_PEERS=1
export DS4_TEST_SPEED=${DS4_TEST_SPEED:-0.1}
export DS4_TEST_STEP=0.1
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${1:-$HERE/c_supervisor.sh}
[ -x "$BIN" ] || { echo "console ui: no supervisor at $BIN (build it with make -C supervisor)" >&2; exit 1; }
ROOT="$HERE/.."
CONSOLE="$ROOT/console"
PORT=${PORT:-8490}
PLAIN_PORT=$((PORT + 1))
RO_PORT=$((PORT + 2))
LEGACY_PORT=$((PORT + 3))

command -v node >/dev/null 2>&1 || {
  echo "console ui: node is not installed — the suite did not run" >&2; exit 2; }
jsdom_modules() {
  if [ -d "$HERE/node_modules/jsdom" ]; then
    echo "$HERE/node_modules"
    return
  fi
  common=$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null) || return
  main=$(dirname "$common")
  if [ -d "$main/tests/node_modules/jsdom" ]; then
    echo "$main/tests/node_modules"
  fi
}
JSM=$(jsdom_modules)
[ -n "$JSM" ] && export NODE_PATH="$JSM${NODE_PATH:+:$NODE_PATH}"
(cd "$HERE" && node -e "require.resolve('jsdom')") >/dev/null 2>&1 || {
  echo "console ui: jsdom is not installed (cd tests && npm install in the main checkout; a worktree uses that copy) — the suite did not run" >&2
  exit 2; }

WORK=$(mktemp -d "${TMPDIR:-/tmp}/ds4-console-ui.XXXXXX") || exit 1
SUP=; PLAIN=; RO=; LEGACY=
cleanup() {
  [ -n "$SUP" ] && kill $SUP 2>/dev/null
  [ -n "$PLAIN" ] && kill $PLAIN 2>/dev/null
  [ -n "$RO" ] && kill $RO 2>/dev/null
  [ -n "$LEGACY" ] && kill $LEGACY 2>/dev/null
  cd /; rm -rf "$WORK"
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM
mkdir -p "$WORK/sup" "$WORK/ro" || exit 1

python3 "$HERE/make_fake_gguf.py" "$WORK/models" --set console || exit 1
printf '#!/bin/sh\nexec python3 "%s/fake_model_server.py" "$@"\n' "$HERE" > "$WORK/fake_child.sh"
chmod +x "$WORK/fake_child.sh"

cat > "$WORK/models.ini" <<EOF
# Jucee model registry

[deepseek-v4-flash]
model = $WORK/models/DeepSeek-V4-Flash-Q4_K_M.gguf
ctx = 32768

[glm-4.7-air]
model = $WORK/models/GLM-4.7-Air-UD-Q4_K_XL.gguf

[qwen38-27b]
model = $WORK/models/Qwen3.8-27B-Q6_K.gguf
EOF

RECORD="$HERE/out/console-failed.txt"
MODES="fixtures nomodel live legacy plain readonly"
mkdir -p "$HERE/out" || exit 1
RERUN_FROM=
if [ "${RERUN:-}" = failed ]; then
  [ -f "$RECORD" ] || { echo "console ui: no run is recorded in $RECORD; run the whole suite first" >&2; exit 1; }
  RERUN_FROM="$WORK/rerun"
  cp "$RECORD" "$RERUN_FROM"
  [ -s "$RERUN_FROM" ] || { echo "console ui: nothing failed in the run $RECORD records"; exit 0; }
  echo "console ui: running again what failed or was not reached (mode, suite):"
  sed 's/^/  /' "$RERUN_FROM"
fi
: > "$RECORD"
export CONSOLE_UI_RECORD="$RECORD"

wants() { [ -z "$RERUN_FROM" ] || grep -q "^$1 " "$RERUN_FROM"; }
only() {
  [ -n "$RERUN_FROM" ] || return 0
  grep -qx "$1 \*" "$RERUN_FROM" && return 0
  printf -- '--only=%s' "$(sed -n "s/^$1 //p" "$RERUN_FROM" | paste -sd , -)"
}
failed() {
  grep -q "^$1 " "$RECORD" || echo "$1 *" >> "$RECORD"
  after=
  for m in $MODES; do
    if [ -n "$after" ] && wants "$m"; then
      if [ -n "$RERUN_FROM" ]; then grep "^$m " "$RERUN_FROM" >> "$RECORD"; else echo "$m *" >> "$RECORD"; fi
    fi
    [ "$m" = "$1" ] && after=1
  done
  echo "console ui: what to run again is in $RECORD (RERUN=failed tests/console_ui_test.sh)"
  exit 1
}

if wants fixtures; then
  echo "== the console against its own fixtures =="
  node "$HERE/console_ui_test.js" --fixtures $(only fixtures) || failed fixtures
  echo
fi

if wants nomodel; then
  echo "== the console on a machine with nothing loaded =="
  node "$HERE/console_ui_test.js" --nomodel $(only nomodel) || failed nomodel
  echo
fi

if wants live; then
  echo "== the console against a running supervisor =="
  HOME="$WORK/sup" "$BIN" --supervise --no-peers --allow-control --cors --self "$WORK/fake_child.sh" \
    --downloader "$HERE/fake_downloader.sh" \
    --models-dir "$WORK/models" --registry "$WORK/models.ini" \
    --log "$WORK/sup/supervisor.log" --child-timeout 30 --child-arg --cpu \
    --dashboard-dir "$CONSOLE" --host 127.0.0.1 --port "$PORT" > "$WORK/sup.stdout" 2>&1 &
  SUP=$!
  for _ in $(seq 1 50); do
    curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$PORT/health" && break
    sleep 0.1
  done
  curl -s --noproxy '*' -X POST -H 'Content-Type: application/json' \
    -d '{"modelId":"deepseek-v4-flash"}' "http://127.0.0.1:$PORT/instance" > /dev/null
  for _ in $(seq 1 100); do
    curl -s --noproxy '*' "http://127.0.0.1:$PORT/instance" | grep -q '"state":"ready"' && break
    sleep 0.2
  done
  DS4_TEST_SPEED=1 node "$HERE/console_ui_test.js" --live "http://127.0.0.1:$PORT/" $(only live) || failed live
  kill $SUP 2>/dev/null; wait $SUP 2>/dev/null; SUP=
  echo
fi

if wants legacy; then
  echo "== the console against a server that predates the contract =="
  python3 "$HERE/legacy_server.py" "$LEGACY_PORT" > "$WORK/legacy.stdout" 2>&1 &
  LEGACY=$!
  for _ in $(seq 1 50); do
    curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$LEGACY_PORT/v1/models" && break
    sleep 0.1
  done
  node "$HERE/console_ui_test.js" --legacy "http://127.0.0.1:$LEGACY_PORT/" $(only legacy) || failed legacy
  kill $LEGACY 2>/dev/null; wait $LEGACY 2>/dev/null; LEGACY=
  echo
fi

if wants plain; then
  echo "== the console against a server that is not a supervisor =="
  python3 "$HERE/fake_model_server.py" --port "$PLAIN_PORT" --dashboard-dir "$CONSOLE" \
    > "$WORK/plain.stdout" 2>&1 &
  PLAIN=$!
  for _ in $(seq 1 50); do
    curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$PLAIN_PORT/health" && break
    sleep 0.1
  done
  node "$HERE/console_ui_test.js" --plain "http://127.0.0.1:$PLAIN_PORT/" $(only plain) || failed plain
  kill $PLAIN 2>/dev/null; wait $PLAIN 2>/dev/null; PLAIN=
  echo
fi

if wants readonly; then
  echo "== the console against a supervisor that cannot write =="
  HOME="$WORK/ro" "$BIN" --supervise --no-peers --self "$WORK/fake_child.sh" \
    --downloader "$HERE/fake_downloader.sh" \
    --models-dir "$WORK/models" --registry "$WORK/models.ini" \
    --log "$WORK/ro/supervisor.log" --dashboard-dir "$CONSOLE" \
    --host 127.0.0.1 --port "$RO_PORT" > "$WORK/ro.stdout" 2>&1 &
  RO=$!
  for _ in $(seq 1 50); do
    curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$RO_PORT/health" && break
    sleep 0.1
  done
  node "$HERE/console_ui_test.js" --readonly "http://127.0.0.1:$RO_PORT/" $(only readonly) || failed readonly
  kill $RO 2>/dev/null; wait $RO 2>/dev/null; RO=
  echo
fi

echo "console ui: ok"
