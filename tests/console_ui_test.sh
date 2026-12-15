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
  echo "console ui: node is not installed; the suite did not run" >&2; exit 2; }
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
  echo "console ui: jsdom is not installed (cd tests && npm install in the main checkout; a worktree uses that copy); the suite did not run" >&2
  exit 2; }

WORK=$(mktemp -d "${TMPDIR:-/tmp}/ds4-console-ui.XXXXXX") || exit 1
SUP=; PLAIN=; RO=; LEGACY=; JOBS_RUNNING=; RECORD=
stop_all() {
  local servers="$SUP $PLAIN $RO $LEGACY" p
  for p in $servers; do kill "$p" 2>/dev/null; done
  for p in $JOBS_RUNNING; do kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null; done
  for _ in $(seq 1 50); do
    local alive=
    for p in $servers; do kill -0 "$p" 2>/dev/null && alive=1; done
    for p in $JOBS_RUNNING; do kill -0 -- "-$p" 2>/dev/null && alive=1; done
    [ -z "$alive" ] && break
    sleep 0.1
  done
  for p in $servers; do kill -KILL "$p" 2>/dev/null; done
  for p in $JOBS_RUNNING; do kill -KILL -- "-$p" 2>/dev/null; wait "$p" 2>/dev/null; done
  SUP=; PLAIN=; RO=; LEGACY=; JOBS_RUNNING=
}
cleanup() {
  trap - EXIT INT TERM
  stop_all
  [ -n "$RECORD" ] && rm -f "$RECORD.new"
  cd /; rm -rf "$WORK"
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
mkdir -p "$WORK/sup" "$WORK/ro" || exit 1

make -s -C "$ROOT/supervisor" >&2 || { echo "console ui: the supervisor did not build" >&2; exit 1; }
export DS4_PLANNER_BIN=${DS4_PLANNER_BIN:-$ROOT/supervisor/jucee-supervisor}

printf '#!/bin/sh\nexec python3 "%s/fake_model_server.py" "$@"\n' "$HERE" > "$WORK/fake_child.sh"
chmod +x "$WORK/fake_child.sh"

model_set() {
  python3 "$HERE/make_fake_gguf.py" "$1/models" --set console || return 1
  cat > "$1/models.ini" <<EOF
# Jucee model registry

[deepseek-v4-flash]
model = $1/models/DeepSeek-V4-Flash-Q4_K_M.gguf
ctx = 32768

[glm-4.7-air]
model = $1/models/GLM-4.7-Air-UD-Q4_K_XL.gguf

[qwen38-27b]
model = $1/models/Qwen3.8-27B-Q6_K.gguf
EOF
}
model_set "$WORK" || exit 1
model_set "$WORK/ro" || exit 1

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
: > "$RECORD.new"
export CONSOLE_UI_RECORD="$RECORD.new"
publish_record() { mv "$RECORD.new" "$RECORD"; }

wants() { [ -z "$RERUN_FROM" ] || grep -q "^$1 " "$RERUN_FROM"; }
only() {
  [ -n "$RERUN_FROM" ] || return 0
  grep -qx "$1 \*" "$RERUN_FROM" && return 0
  printf -- '--only=%s' "$(sed -n "s/^$1 //p" "$RERUN_FROM" | paste -sd , -)"
}
failed() {
  grep -q "^$1 " "$RECORD.new" || echo "$1 *" >> "$RECORD.new"
  after=
  for m in $MODES; do
    if [ -n "$after" ] && wants "$m"; then
      if [ -n "$RERUN_FROM" ]; then grep "^$m " "$RERUN_FROM" >> "$RECORD.new"; else echo "$m *" >> "$RECORD.new"; fi
    fi
    [ "$m" = "$1" ] && after=1
  done
  publish_record
  echo "console ui: what to run again is in $RECORD (RERUN=failed tests/console_ui_test.sh)"
  exit 1
}

wait_up() {
  for _ in $(seq 1 50); do
    curl -s --noproxy '*' -o /dev/null "$1" && return 0
    sleep 0.1
  done
}

title_fixtures="the console against its own fixtures"
run_fixtures() {
  node "$HERE/console_ui_test.js" --fixtures $(only fixtures)
}

title_nomodel="the console on a machine with nothing loaded"
run_nomodel() {
  node "$HERE/console_ui_test.js" --nomodel $(only nomodel)
}

title_live="the console against a running supervisor"
run_live() {
  HOME="$WORK/sup" "$BIN" --supervise --no-peers --allow-control --cors --self "$WORK/fake_child.sh" \
    --downloader "$HERE/fake_downloader.sh" \
    --models-dir "$WORK/models" --registry "$WORK/models.ini" \
    --log "$WORK/sup/supervisor.log" --child-timeout 30 --child-arg --cpu \
    --dashboard-dir "$CONSOLE" --host 127.0.0.1 --port "$PORT" > "$WORK/sup.stdout" 2>&1 &
  SUP=$!
  wait_up "http://127.0.0.1:$PORT/health"
  curl -s --noproxy '*' -X POST -H 'Content-Type: application/json' \
    -d '{"modelId":"deepseek-v4-flash"}' "http://127.0.0.1:$PORT/instance" > /dev/null
  for _ in $(seq 1 100); do
    curl -s --noproxy '*' "http://127.0.0.1:$PORT/instance" | grep -q '"state":"ready"' && break
    sleep 0.2
  done
  DS4_TEST_SPEED=1 node "$HERE/console_ui_test.js" --live "http://127.0.0.1:$PORT/" $(only live)
  rc=$?
  kill $SUP 2>/dev/null; wait $SUP 2>/dev/null; SUP=
  return $rc
}

title_legacy="the console against a server that predates the contract"
run_legacy() {
  python3 "$HERE/legacy_server.py" "$LEGACY_PORT" > "$WORK/legacy.stdout" 2>&1 &
  LEGACY=$!
  wait_up "http://127.0.0.1:$LEGACY_PORT/v1/models"
  node "$HERE/console_ui_test.js" --legacy "http://127.0.0.1:$LEGACY_PORT/" $(only legacy)
  rc=$?
  kill $LEGACY 2>/dev/null; wait $LEGACY 2>/dev/null; LEGACY=
  return $rc
}

title_plain="the console against a server that is not a supervisor"
run_plain() {
  python3 "$HERE/fake_model_server.py" --port "$PLAIN_PORT" --dashboard-dir "$CONSOLE" \
    > "$WORK/plain.stdout" 2>&1 &
  PLAIN=$!
  wait_up "http://127.0.0.1:$PLAIN_PORT/health"
  node "$HERE/console_ui_test.js" --plain "http://127.0.0.1:$PLAIN_PORT/" $(only plain)
  rc=$?
  kill $PLAIN 2>/dev/null; wait $PLAIN 2>/dev/null; PLAIN=
  return $rc
}

title_readonly="the console against a supervisor that cannot write"
run_readonly() {
  HOME="$WORK/ro" "$BIN" --supervise --no-peers --self "$WORK/fake_child.sh" \
    --downloader "$HERE/fake_downloader.sh" \
    --models-dir "$WORK/ro/models" --registry "$WORK/ro/models.ini" \
    --log "$WORK/ro/supervisor.log" --dashboard-dir "$CONSOLE" \
    --host 127.0.0.1 --port "$RO_PORT" > "$WORK/ro.stdout" 2>&1 &
  RO=$!
  wait_up "http://127.0.0.1:$RO_PORT/health"
  node "$HERE/console_ui_test.js" --readonly "http://127.0.0.1:$RO_PORT/" $(only readonly)
  rc=$?
  kill $RO 2>/dev/null; wait $RO 2>/dev/null; RO=
  return $rc
}

took() {
  if [ "$1" -ge 60 ]; then printf '%dm%02ds' $(($1 / 60)) $(($1 % 60)); else printf '%ds' "$1"; fi
}

if [ "${CONSOLE_UI_JOBS:-}" = 1 ] || [ -n "$RERUN_FROM" ]; then
  for m in $MODES; do
    wants "$m" || continue
    eval "echo \"== \$title_$m ==\""
    "run_$m" || failed "$m"
    echo
  done
  publish_record
  echo "console ui: ok"
  exit 0
fi

rm -f "$HERE"/out/console-{fixtures,nomodel,live,legacy,plain,readonly}.log
T0=$(date +%s)
echo "console ui: $(echo $MODES | wc -w | tr -d ' ') modes at once"
set -m
for m in $MODES; do
  ( set +m; trap - INT TERM EXIT; SUP=; PLAIN=; RO=; LEGACY=; JOBS_RUNNING=
    trap '[ -n "$SUP" ] && kill $SUP; [ -n "$PLAIN" ] && kill $PLAIN; [ -n "$RO" ] && kill $RO; [ -n "$LEGACY" ] && kill $LEGACY; exit 143' TERM
    start=$(date +%s)
    CONSOLE_UI_RECORD="$WORK/record.$m" "run_$m"
    rc=$?
    echo "$rc $(( $(date +%s) - start ))" > "$WORK/rc.$m"
    exit $rc
  ) > "$WORK/log.$m" 2>&1 < /dev/null &
  JOBS_RUNNING="$JOBS_RUNNING $!"
  eval "pid_$m=$!"
done
set +m
bad=
for m in $MODES; do
  eval "wait \$pid_$m"
  read -r rc secs < "$WORK/rc.$m" 2>/dev/null || { rc=1; secs=0; }
  counts=$(awk '/^[0-9]+ passed, [0-9]+ failed$/ { c = $0 } END { print c }' "$WORK/log.$m")
  [ "$rc" = 0 ] && verdict=ok || verdict="FAILED (exit $rc)"
  printf '  %-9s %-28s %6s  %s\n' "$m" "${counts:-no count}" "$(took "$secs")" "$verdict"
done
JOBS_RUNNING=
for m in $MODES; do
  read -r rc secs < "$WORK/rc.$m" 2>/dev/null || rc=1
  [ "$rc" = 0 ] && continue
  bad="$bad $m"
  if [ -s "$WORK/record.$m" ]; then cat "$WORK/record.$m" >> "$RECORD.new"; else echo "$m *" >> "$RECORD.new"; fi
  cp "$WORK/log.$m" "$HERE/out/console-$m.log"
  echo
  eval "echo \"==== $m failed: \$title_$m; its whole output: $HERE/out/console-$m.log\""
  awk '/^== .* ==$/ { sec = $0 }
       /^  FAIL  |^harness failed|^  shard .*FAILED/ { if (sec != last) { print sec; last = sec } print }' "$WORK/log.$m"
  echo "---- its last lines:"
  tail -n 15 "$WORK/log.$m"
done
publish_record
echo
if [ -n "$bad" ]; then
  echo "console ui: failed:$bad ($(took $(( $(date +%s) - T0 ))) wall)"
  echo "console ui: what to run again is in $RECORD (RERUN=failed tests/console_ui_test.sh)"
  exit 1
fi
echo "console ui: ok ($(took $(( $(date +%s) - T0 ))) wall)"
