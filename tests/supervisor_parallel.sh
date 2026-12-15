#!/bin/bash
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${1:-}
JOBS=${2:-4}
[ -n "$BIN" ] && [ -x "$BIN" ] || { echo "supervisor suite: no binary at '${BIN}' (run make in supervisor/)" >&2; exit 1; }
case "$JOBS" in
  ''|*[!0-9]*|0?*) echo "supervisor suite: SUP_TEST_JOBS='$JOBS' is not a plain whole number" >&2; exit 1 ;;
esac
BASE=${SUP_TEST_PORT_BASE:-11000}
case "$BASE" in
  ''|*[!0-9]*|0?*) echo "supervisor suite: SUP_TEST_PORT_BASE='$BASE' is not a plain whole number" >&2; exit 1 ;;
esac
if [ "$JOBS" -lt 2 ] || [ "$JOBS" -gt 32 ]; then
  echo "supervisor suite: SUP_TEST_JOBS=$JOBS: shards run 2 to 32 at a time (1 runs in one process)" >&2
  exit 1
fi
if [ "$BASE" -lt 1024 ] || [ $((BASE + (JOBS + 1) * 1000)) -gt 49151 ]; then
  echo "supervisor suite: SUP_TEST_PORT_BASE=$BASE with $JOBS shards runs outside 1024..49151" >&2
  exit 1
fi

RECORD=${SUP_TEST_RECORD:-$HERE/out/supervisor-failed.txt}
mkdir -p "$HERE/out" "$(dirname "$RECORD")" || exit 1
OUT=$(mktemp -d "${TMPDIR:-/tmp}/sup-par.XXXXXX") || exit 1

NAMES=(); PIDS=(); RCS=(); LOGS=(); STARTED=(); TOOK=(); PORTS=()
E2E_PORT=$((BASE + JOBS * 1000))


start_job() {
  local name=$1 ports=$2; shift 2
  local i=${#NAMES[@]}
  NAMES[i]=$name; PORTS[i]=$ports; LOGS[i]=$OUT/job$i.log; RCS[i]=; TOOK[i]=
  STARTED[i]=$SECONDS
  "$@" > "${LOGS[i]}" 2>&1 < /dev/null &
  PIDS[i]=$!
}

stop_all() {
  local i n
  for i in "${!PIDS[@]}"; do
    [ -z "${RCS[i]}" ] || continue
    kill -TERM -- "-${PIDS[i]}" 2>/dev/null || kill -TERM "${PIDS[i]}" 2>/dev/null
  done
  for n in $(seq 1 100); do
    local alive=0
    for i in "${!PIDS[@]}"; do
      [ -z "${RCS[i]}" ] && kill -0 -- "-${PIDS[i]}" 2>/dev/null && alive=1
    done
    [ $alive = 0 ] && break
    sleep 0.1
  done
  for i in "${!PIDS[@]}"; do
    [ -z "${RCS[i]}" ] || continue
    kill -KILL -- "-${PIDS[i]}" 2>/dev/null
    wait "${PIDS[i]}" 2>/dev/null
  done
  for round in 1 2 3; do
    sig=TERM; [ "$round" -gt 1 ] && sig=KILL
    for d in "${TMPDIR:-/tmp}"/ds4-suite.*; do
      [ -f "$d/.owner.pid" ] || continue
      owner=$(cat "$d/.owner.pid" 2>/dev/null)
      [ -n "$owner" ] && kill -0 "$owner" 2>/dev/null && continue
      for p in $(pgrep -f "${d##*/}" 2>/dev/null); do kill -"$sig" "$p" 2>/dev/null; done
      rm -rf "$d"
    done
    for p in $(pgrep -f 'ds4-suite\.' 2>/dev/null); do
      d=$(ps -o command= -p "$p" 2>/dev/null | grep -oE '/[^ ]*/ds4-suite\.[A-Za-z0-9]{6}' | head -1)
      [ -n "$d" ] && [ ! -d "$d" ] && kill -"$sig" "$p" 2>/dev/null
    done
    sleep 0.5
  done
}

on_signal() {
  trap '' INT TERM
  echo
  echo "supervisor suite: stopping every shard..."
  stop_all
  rm -rf "$OUT"
  echo "supervisor suite: stopped; $RECORD is unchanged"
  exit "$1"
}
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
trap 'rm -rf "$OUT"' EXIT

counts() {
  awk '/^[0-9]+ passed, [0-9]+ failed$/ { p = $1; f = $3; seen = 1 }
       END { if (seen) print p, f; else print "", "" }' "$1"
}

took() {
  local s=$1
  if [ "$s" -ge 60 ]; then printf '%dm%02ds' $((s / 60)) $((s % 60)); else printf '%ds' "$s"; fi
}

T0=$SECONDS
echo "supervisor suite: $JOBS shards and 2 E2E scripts at once (ports $BASE..$((E2E_PORT + 108)))"
rm -f "$HERE"/out/supervisor-shard-*.log "$HERE"/out/supervisor-*_e2e.sh.log
set -m
for k in $(seq 1 "$JOBS"); do
  port=$((BASE + (k - 1) * 1000))
  start_job "shard $k/$JOBS" "$port-$((port + 434))" \
    env PORT="$port" SUP_TEST_SHARD="$k/$JOBS" SUP_TEST_RECORD="$OUT/shard$k.record" \
    sh "$HERE/supervisor_c_test.sh" "$BIN"
done
start_job "node_loss_e2e.sh" "$E2E_PORT-$((E2E_PORT + 2))" \
  env NODE_LOSS_PORT="$E2E_PORT" sh "$HERE/node_loss_e2e.sh" "$BIN"
start_job "app_update_e2e.sh" "$((E2E_PORT + 100))-$((E2E_PORT + 108))" \
  env APP_UPDATE_PORT="$((E2E_PORT + 100))" sh "$HERE/app_update_e2e.sh" "$BIN"
set +m

left=${#PIDS[@]}
while [ "$left" -gt 0 ]; do
  for i in "${!PIDS[@]}"; do
    [ -z "${RCS[i]}" ] || continue
    kill -0 "${PIDS[i]}" 2>/dev/null && continue
    wait "${PIDS[i]}" 2>/dev/null
    RCS[i]=$?
    TOOK[i]=$((SECONDS - STARTED[i]))
    left=$((left - 1))
    read -r p f <<EOF
$(counts "${LOGS[i]}")
EOF
    if [ "${RCS[i]}" = 0 ]; then verdict=ok; else verdict="FAILED (exit ${RCS[i]})"; fi
    printf '  %-18s %-12s %5s passed %4s failed  %7s  %s\n' "${NAMES[i]}" "${PORTS[i]}" \
      "${p:-?}" "${f:-?}" "$(took "${TOOK[i]}")" "$verdict"
  done
  [ "$left" -gt 0 ] && sleep 0.5
done
trap '' INT TERM

total_p=0; total_f=0; bad=0
: > "$RECORD.new"
for i in "${!PIDS[@]}"; do
  read -r p f <<EOF
$(counts "${LOGS[i]}")
EOF
  total_p=$((total_p + ${p:-0})); total_f=$((total_f + ${f:-0}))
  case "${NAMES[i]}" in
    shard*)
      k=${NAMES[i]#shard }; k=${k%/*}
      if [ -f "$OUT/shard$k.record" ]; then
        cat "$OUT/shard$k.record" >> "$RECORD.new"
      elif [ "${RCS[i]}" != 0 ]; then
        echo "supervisor suite: ${NAMES[i]} left no record of its sections" >&2
      fi ;;
    *) [ "${RCS[i]}" = 0 ] || echo "e2e:${NAMES[i]}" >> "$RECORD.new" ;;
  esac
  [ "${RCS[i]}" = 0 ] && continue
  bad=$((bad + 1))
  keep="$HERE/out/supervisor-$(printf '%s' "${NAMES[i]}" | tr ' /' '--').log"
  cp "${LOGS[i]}" "$keep"
  echo
  echo "==== ${NAMES[i]} failed (exit ${RCS[i]}); its whole log: $keep"
  awk '/^== .* ==$/ { sec = $0 }
       / FAILED: / { if (sec != last) { print sec; last = sec } print }' "${LOGS[i]}"
  echo "---- its last lines:"
  tail -n 15 "${LOGS[i]}" | grep -v '^supervisor suite: the sections to run again'
done
mv "$RECORD.new" "$RECORD"

echo
echo "$total_p passed, $total_f failed  ($JOBS shards + 2 E2E scripts, $(took $((SECONDS - T0))) wall)"
if [ "$bad" -gt 0 ]; then
  [ -s "$RECORD" ] && echo "supervisor suite: the sections to run again are in $RECORD (make test RERUN=failed)"
  exit 1
fi
exit 0
