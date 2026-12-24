#!/bin/sh
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${1:-$HERE/../supervisor/jucee-supervisor}
[ -x "$BIN" ] || { echo "no binary at $BIN (run make in supervisor/)" >&2; exit 1; }
PORT=${NODE_LOSS_PORT:-9851}
LOST_AFTER=${NODE_LOSS_AFTER:-4}
REPORT=${NODE_LOSS_REPORT:-$HERE/out/node_loss_report.md}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/node-loss.XXXXXX") || exit 1
export DS4_LOCK_FILE="$WORK/ds4.lock"
export JUCEE_TEST_HOST_MEMORY="137438953472 137438953472 4294967296 8589934592 128849018880"
export HOME="$WORK/home"
mkdir -p "$HOME"

PIDS=""
STOPPED=""
cleanup() {
  status=$?
  trap - EXIT INT TERM
  for p in $STOPPED; do kill -CONT "$p" 2>/dev/null; done
  for p in $PIDS; do kill "$p" 2>/dev/null; done
  sleep 0.5
  for p in $PIDS; do kill -9 "$p" 2>/dev/null; done
  stop_strays
  rm -rf "$WORK"
  exit "$status"
}
WORK_PATTERN=$(printf '%s/' "$WORK" | sed 's/[.[\*^$()+?{|]/\\&/g')
stop_strays() {
  pkill -f "$WORK_PATTERN" 2>/dev/null
}
trap 'exit 1' INT TERM
trap cleanup EXIT

pass=0; fail=0
ok()  { pass=$((pass + 1)); printf '  %-60s ok\n' "$1"; }
bad() { fail=$((fail + 1)); printf '  %-60s FAILED: %s\n' "$1" "$2"; }

ROWS="$WORK/rows"
: > "$ROWS"
row() {
  printf '| %s | %s | %s | %s | %s |\n' "$1" "$2" "$3" "$4" "$5" >> "$ROWS"
}

if curl -s --noproxy '*' -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/health"; then
  echo "node_loss_e2e: something is already answering on port $PORT." >&2
  echo "Stop it, or run this with NODE_LOSS_PORT=<a free port>." >&2
  exit 1
fi

mkdir -p "$WORK/models"
python3 "$HERE/make_fake_gguf.py" --set smoke "$WORK/models" >/dev/null 2>&1
cat > "$WORK/models.ini" <<EOF
[flash]
model = $WORK/models/DeepSeek-V4-Flash.gguf
ctx = 8192
EOF

mkdir -p "$WORK/engine"
cat > "$WORK/engine/jucee-engine" <<EOF
#!/bin/sh
say() { python3 "$HERE/status_say.py" "\$1" 2>/dev/null; }
case " \$* " in
  *" --co-prefill-serve "*)
    trap 'exit 143' TERM
    say '{"t":"state","kind":"helper","state":"seated","peers":[],"work":0,"prefillRows":0,"decodeTokens":0,"dropped":0}'
    while :; do sleep 1 & wait \$!; done ;;
  *" --role worker "*)
    trap 'exit 143' TERM
    if [ -z "\${FAKE_NO_JOIN:-}" ]; then
      say '{"t":"state","kind":"worker","state":"serving","peers":[],"work":0,"prefillRows":0,"decodeTokens":0,"dropped":0}'

      case " \$* " in
        *" --tensor-parallel "*) echo "ds4-tp: worker connected, transport=tcp gate-timeout=750ms" ;;
        *) echo "ds4: distributed worker: connected to coordinator 127.0.0.1:9911" ;;
      esac
    fi
    while :; do
      if [ -n "\${FAKE_DISCONNECT_TRIGGER:-}" ] && [ -f "\$FAKE_DISCONNECT_TRIGGER" ]; then
        rm -f "\$FAKE_DISCONNECT_TRIGGER"
        echo "ds4: distributed worker: coordinator disconnected; reconnecting"
        say '{"t":"state","kind":"worker","state":"connecting","peers":[],"work":0,"prefillRows":0,"decodeTokens":0,"dropped":0}'
      fi
      sleep 1 & wait \$!
    done ;;
  *" --role "*) [ -n "\${FAKE_LEADER_DELAY:-}" ] && sleep "\$FAKE_LEADER_DELAY" ;;
  *) [ -n "\${FAKE_SINGLE_DELAY:-}" ] && sleep "\$FAKE_SINGLE_DELAY"
     if [ -n "\${FAKE_DIES_OF_WORLD:-}" ]; then
       sleep 2
       echo "ds4-tp: rdma completion error: wc status 4"
       echo "ds4-tp: the tensor-parallel world failed; this run cannot answer again"
       echo "tp worker MTP: Qwen3.8 mtp: verify failed"
       echo "ds4: Metal cleanup discarded 1 live tensor handles"
       say '{"t":"state","kind":"stage","state":"failed","peers":[],"work":0,"prefillRows":0,"decodeTokens":0,"dropped":0}'
       exit 1
     fi ;;
esac
python3 "$HERE/fake_model_server.py" "\$@" \
  --fake-tokens "one| two| three| four| five| six| seven| eight| nine| ten| eleven| twelve| thirteen| fourteen| fifteen| sixteen| seventeen| eighteen| nineteen| twenty" \
  --fake-delay 0.5 &
child=\$!
trap 'kill \$child 2>/dev/null; wait \$child 2>/dev/null; exit 0' TERM INT
while kill -0 \$child 2>/dev/null; do
  if [ -n "\${FAKE_TP_TRIGGER:-}" ] && [ -f "\$FAKE_TP_TRIGGER" ]; then
    rm -f "\$FAKE_TP_TRIGGER"
    echo "ds4-tp: worker link 0 (rank 1) failed — whole world marked failed"
    echo "ds4-tp: the tensor-parallel world failed; this run cannot answer again"
    say '{"t":"state","kind":"stage","state":"failed","peers":[],"work":0,"prefillRows":0,"decodeTokens":0,"dropped":0}'
  fi
  if [ -n "\${FAKE_TP_CARRY_TRIGGER:-}" ] && [ -f "\$FAKE_TP_CARRY_TRIGGER" ]; then
    rm -f "\$FAKE_TP_CARRY_TRIGGER"
    echo "ds4-tp: the tensor-parallel world failed; the leader carries on alone as one machine"
    say '{"t":"state","kind":"stage","state":"serving_alone","peers":[],"work":0,"prefillRows":0,"decodeTokens":0,"dropped":0}'
  fi
  if [ -n "\${FAKE_ROUTE_DROP_TRIGGER:-}" ] && [ -f "\$FAKE_ROUTE_DROP_TRIGGER" ]; then
    rm -f "\$FAKE_ROUTE_DROP_TRIGGER"
    say '{"t":"state","kind":"coordinator","state":"routing","peers":[],"work":0,"prefillRows":0,"decodeTokens":0,"dropped":0}'
  fi
  sleep 0.2
done
EOF
chmod +x "$WORK/engine/jucee-engine"
cp "$WORK/engine/jucee-engine" "$WORK/engine/ds4"

start() {
  name=$1; port=$2; shift 2
  home="$WORK/$name"
  mkdir -p "$home/.jucee"
  rm -f "$home/sup.log" "$home/out"
  printf '{"nodeId":"%s","friendlyName":"%s"}\n' "node-$name" "$name" > "$home/.jucee/node.json"
  env HOME="$home" "$@" "$BIN" --port "$port" --host 127.0.0.1 --no-peers --allow-control \
    --dashboard-dir "$HERE/../console" --models-dir "$WORK/models" \
    --registry "$WORK/models.ini" --log "$home/sup.log" \
    --nodes-file "$home/nodes.json" --lost-after "$LOST_AFTER" \
    --self "$WORK/engine/jucee-engine" > "$home/out" 2>&1 &
  eval "PID_$name=\$!"
  PIDS="$PIDS $!"
  for _ in $(seq 1 50); do
    curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$port/health" && return 0
    sleep 0.1
  done
  return 1
}
stop_all() {
  for p in $STOPPED; do kill -CONT "$p" 2>/dev/null; done
  STOPPED=""
  for p in $PIDS; do kill "$p" 2>/dev/null; done
  sleep 1
  for p in $PIDS; do kill -9 "$p" 2>/dev/null; done
  PIDS=""
  stop_strays
  sleep 0.5
}
freeze() { kill -STOP "$1"; STOPPED="$STOPPED $1"; }
thaw() { kill -CONT "$1"; }

inst() { curl -s --noproxy '*' --max-time 3 "http://127.0.0.1:$1/instance"; }
field() {
  printf '%s' "$1" | python3 -c 'import json,sys
try: v = json.load(sys.stdin).get(sys.argv[1])
except Exception: v = None
print("" if v is None else (json.dumps(v) if isinstance(v, (dict, list)) else v))' "$2"
}
wait_for() {
  _until=$(( $(date +%s) + $1 ))
  while :; do
    if inst "$2" | python3 -c 'import json,sys
try: i = json.load(sys.stdin)
except Exception: sys.exit(1)
sys.exit(0 if eval(sys.argv[1]) else 1)' "$3" 2>/dev/null; then return 0; fi
    [ "$(date +%s)" -ge "$_until" ] && return 1
    sleep 0.25
  done
}
now() { python3 -c 'import time; print("%.1f" % time.time())'; }
since() { python3 -c 'import sys,time; print("%.1f" % (time.time() - float(sys.argv[1])))' "$1"; }

pipeline_body() {
  printf '{"modelId":"flash","role":"coordinator","layers":"0:20","listen":"0.0.0.0 9911","workers":[{"host":"127.0.0.1","port":%s,"node":"node-%s","modelId":"flash","role":"worker","layers":"21:output","listen":"0.0.0.0 9912"}],"failover":%s}' \
    "$4" "$3" "$5"
}
both_ways() {
  printf '[{"lost":"node-%s","node":"node-%s","host":"127.0.0.1","port":%s,"body":{"modelId":"flash"}},{"lost":"node-%s","node":"node-%s","host":"127.0.0.1","port":%s,"body":{"modelId":"flash"}}]' \
    "$3" "$1" "$2" "$1" "$3" "$4"
}
launch() {
  curl -s --noproxy '*' -X POST -H 'Content-Type: application/json' -d "$2" \
    "http://127.0.0.1:$1/instance"
}

echo "== a machine that goes =="

echo
echo "-- a pipeline worker goes silent mid-answer --"
L=$PORT; W=$((PORT + 1))
start Lead "$L" FAKE_SINGLE_DELAY=3 && start Work "$W" \
  || bad "two machines start" "no health"
python3 - "$(curl -s --noproxy '*' "http://127.0.0.1:$L/supervisor")" <<'GIVENCHECK'
import json, sys
host = json.loads(sys.argv[1])['host']
G = 1 << 30
given = {'memoryPhysicalBytes': 128 * G, 'memoryUsableBytes': 128 * G, 'systemWiredBytes': 4 * G,
         'systemAppBytes': 8 * G, 'gpuBudgetBytes': 120 * G, 'workingSetBytes': 120 * G,
         'memoryAvailableBytes': 116 * G, 'memoryCeilingBytes': 114 * G}
assert {k: host[k] for k in given} == given, host
GIVENCHECK
[ $? = 0 ] && ok "a suite's machine has the memory the suite gives it, whatever this Mac holds" \
           || bad "a suite's machine has the memory the suite gives it, whatever this Mac holds" \
                "$(curl -s --noproxy '*' "http://127.0.0.1:$L/supervisor" | head -c 400)"
launch "$L" "$(pipeline_body Lead "$L" Work "$W" "$(both_ways Lead "$L" Work "$W")")" > /dev/null
wait_for 20 "$L" 'i["state"] == "ready"' \
  && ok "the run is ready across both machines" \
  || bad "the run is ready across both machines" "$(inst "$L")"
RUN1=$(field "$(inst "$L")" runId)
watch=$(inst "$W" | python3 -c 'import json,sys
try: w = json.load(sys.stdin).get("watches") or {}
except Exception: w = {}
hosts = [h for h in (w.get("hosts") or "").split(",") if h]
uniq = len(hosts) == len(set(hosts))
print("%s:%s" % ("127.0.0.1" if ("127.0.0.1" in hosts and uniq) else ",".join(hosts), w.get("port","")))' 2>/dev/null)
[ "$watch" = "127.0.0.1:$L" ] \
  && ok "the worker watches its leader" \
  || bad "the worker watches its leader" "$(inst "$W" | head -c 300)"
curl -s --noproxy '*' -N -X POST -H 'Content-Type: application/json' \
  -d '{"model":"flash","messages":[{"role":"user","content":"hi"}],"stream":true}' \
  "http://127.0.0.1:$L/v1/chat/completions" > "$WORK/stream1" 2>/dev/null &
STREAM1=$!
sleep 1.5
gone=$(now)
freeze "$PID_Work"
wait_for $((LOST_AFTER + 15)) "$L" 'i["state"] == "failed" or i.get("failover")' ; noticed=$(since "$gone")
wait_for 20 "$L" 'i["state"] == "starting" and i.get("failover")' \
  && ok "the leader hands the run on as soon as it calls the worker lost" \
  || bad "the leader hands the run on as soon as it calls the worker lost" "$(inst "$L")"
waited=$(curl -s --noproxy '*' --max-time 30 -o "$WORK/waited" -w '%{http_code}' -X POST \
  -H 'Content-Type: application/json' \
  -d '{"model":"flash","messages":[{"role":"user","content":"again"}],"stream":false}' \
  "http://127.0.0.1:$L/v1/chat/completions")
[ "$waited" = "200" ] \
  && ok "a request made during the load waits for it and is answered" \
  || bad "a request made during the load waits for it and is answered" "HTTP $waited $(head -c 200 "$WORK/waited")"
now1=$(inst "$L")
if [ "$(field "$now1" state)" = "ready" ] && [ -z "$(field "$now1" role)" ] \
   && printf '%s' "$(field "$now1" failover)" | grep -q '"said": "127.0.0.1 stopped answering"' \
   && [ "$(field "$now1" runId)" != "$RUN1" ]; then
  ok "the model runs on the leader alone, saying which machine went"
  r1=ok
else
  bad "the model runs on the leader alone, saying which machine went" "$now1"
  r1=FAILED
fi
row "pipeline worker goes silent mid-answer" "Single on the leader, from the plan" \
  "$(field "$now1" state), failover $(field "$now1" failover | tr -d '\n' | cut -c1-80)" "$noticed" "$r1"
wait "$STREAM1" 2>/dev/null
if grep -q '"type":"run_lost"' "$WORK/stream1" \
   && grep -q '127.0.0.1 stopped answering; the answer was cut off' "$WORK/stream1" \
   && tail -c 40 "$WORK/stream1" | grep -q '\[DONE\]' \
   && grep -q '"content":"one"' "$WORK/stream1"; then
  ok "the answer in flight ends with the reason, after what had arrived"
  row "the answer in flight" "error event naming the machine, then [DONE]" "as expected" "-" ok
else
  bad "the answer in flight ends with the reason, after what had arrived" "$(tail -c 300 "$WORK/stream1")"
  row "the answer in flight" "error event naming the machine, then [DONE]" "$(tail -c 80 "$WORK/stream1" | tr '\n' ' ')" "-" FAILED
fi
thaw "$PID_Work"
wait_for 20 "$W" 'i["state"] == "off" and not i.get("watches") and not i.get("modelId")' \
  && ok "the worker that comes back gives back its slice and is idle" \
  || bad "the worker that comes back gives back its slice and is idle" "$(inst "$W")"
[ "$(field "$(inst "$L")" state)" = "ready" ] \
  && ok "and the run on the leader carries on" \
  || bad "and the run on the leader carries on" "$(inst "$L")"
row "the worker comes back" "idle; the run on the leader carries on" \
  "worker $(field "$(inst "$W")" state), leader $(field "$(inst "$L")" state)" "-" \
  "$([ "$(field "$(inst "$W")" state)" = off ] && echo ok || echo FAILED)"
stop_all

echo
echo "-- a pipeline leader goes silent --"
start Lead "$L" && start Work "$W" || bad "two machines start" "no health"
launch "$L" "$(pipeline_body Lead "$L" Work "$W" "$(both_ways Lead "$L" Work "$W")")" > /dev/null
wait_for 20 "$L" 'i["state"] == "ready"' \
  || bad "the run is ready" "$(inst "$L")"
gone=$(now)
freeze "$PID_Lead"
wait_for $((LOST_AFTER + 15)) "$W" 'i.get("failover") is not None'; noticed=$(since "$gone")
wait_for 20 "$W" 'i["state"] == "ready" and i.get("failover")'
now2=$(inst "$W")
if [ "$(field "$now2" state)" = "ready" ] && [ -z "$(field "$now2" role)" ] \
   && printf '%s' "$(field "$now2" failover)" | grep -q '"lost": "Lead"'; then
  ok "the worker runs the model alone, naming the leader that went"
  r2=ok
else
  bad "the worker runs the model alone, naming the leader that went" "$now2"
  r2=FAILED
fi
row "pipeline leader goes silent" "Single on the worker, from the plan" \
  "$(field "$now2" state), failover $(field "$now2" failover | cut -c1-80)" "$noticed" "$r2"
answer=$(curl -s --noproxy '*' --max-time 30 -X POST -H 'Content-Type: application/json' \
  -d '{"model":"flash","messages":[{"role":"user","content":"hi"}],"stream":false}' \
  "http://127.0.0.1:$W/v1/chat/completions")
printf '%s' "$answer" | grep -q '"content":"one"' \
  && ok "and answers" \
  || bad "and answers" "$answer"
thaw "$PID_Lead"
wait_for 20 "$L" 'i["state"] != "ready"' \
  && ok "the leader that comes back ends its run" \
  || bad "the leader that comes back ends its run" "$(inst "$L")"
sleep 3
if [ "$(field "$(inst "$L")" state)" != "ready" ] \
   && [ "$(field "$(inst "$L")" state)" != "starting" ]; then
  ok "and does not start a second copy"
  row "the leader comes back" "ends its run; one copy runs" "leader $(field "$(inst "$L")" state): $(field "$(inst "$L")" lastError)" "-" ok
else
  bad "and does not start a second copy" "$(inst "$L")"
  row "the leader comes back" "ends its run; one copy runs" "leader $(field "$(inst "$L")" state)" "-" FAILED
fi
stop_all

echo
echo "-- a pipeline worker's engine crashes --"
start Lead "$L" && start Work "$W" || bad "two machines start" "no health"
launch "$L" "$(pipeline_body Lead "$L" Work "$W" "$(both_ways Lead "$L" Work "$W")")" > /dev/null
wait_for 20 "$L" 'i["state"] == "ready"' || bad "the run is ready" "$(inst "$L")"
wpid=$(field "$(inst "$W")" processId)
gone=$(now)
[ -n "$wpid" ] && [ "$wpid" != "0" ] && kill -TERM "$wpid"
wait_for 20 "$L" 'i.get("failover") is not None'; noticed=$(since "$gone")
wait_for 20 "$L" 'i["state"] == "ready" and i.get("failover")'
now3=$(inst "$L")
if [ "$(field "$now3" state)" = "ready" ] && [ -n "$(field "$now3" failover)" ]; then
  ok "the leader runs alone and records the worker's failure"
  r3=ok
else
  bad "the leader runs alone and records the worker's failure" "$now3"
  r3=FAILED
fi
w3=$(inst "$W")
[ -n "$(field "$w3" lastError)" ] \
  && ok "and the worker keeps its own record of why" \
  || bad "and the worker keeps its own record of why" "$w3"
row "pipeline worker's engine crashes" "Single on the leader within two polls" \
  "$(field "$now3" state), said $(field "$now3" failover | cut -c1-70)" "$noticed" "$r3"
stop_all

echo
echo "-- a worker stopped at its own machine --"
start Lead "$L" && start Work "$W" || bad "two machines start" "no health"
launch "$L" "$(pipeline_body Lead "$L" Work "$W" "$(both_ways Lead "$L" Work "$W")")" > /dev/null
wait_for 20 "$L" 'i["state"] == "ready"' || bad "the run is ready" "$(inst "$L")"
gone=$(now)
curl -s --noproxy '*' -o /dev/null -X DELETE -H 'Content-Type: application/json' -d '{"by":"console"}' \
  "http://127.0.0.1:$W/instance"
wait_for 20 "$L" 'i["state"] == "failed"'; noticed=$(since "$gone")
sleep 3
now4=$(inst "$L")
if [ "$(field "$now4" state)" = "failed" ] \
   && [ "$(field "$now4" lastError)" = "127.0.0.1 was stopped" ]; then
  ok "the run ends, and nothing is started in its place"
  r4=ok
else
  bad "the run ends, and nothing is started in its place" "$now4"
  r4=FAILED
fi
row "a worker stopped at its own machine" "the run ends; no failover" \
  "$(field "$now4" state): $(field "$now4" lastError)" "$noticed" "$r4"
stop_all

echo
echo "-- a worker goes and nothing fits without it --"
start Lead "$L" && start Work "$W" || bad "two machines start" "no health"
nofit='[{"lost":"node-Work","why":"about 152 GiB to load; Lead can hold 41 GiB of weights."}]'
launch "$L" "$(pipeline_body Lead "$L" Work "$W" "$nofit")" > /dev/null
wait_for 20 "$L" 'i["state"] == "ready"' || bad "the run is ready" "$(inst "$L")"
gone=$(now)
freeze "$PID_Work"
wait_for $((LOST_AFTER + 15)) "$L" 'i["state"] == "failed"'; noticed=$(since "$gone")
sleep 2
now5=$(inst "$L")
if [ "$(field "$now5" state)" = "failed" ] \
   && [ "$(field "$now5" lastError)" = "127.0.0.1 stopped answering. about 152 GiB to load; Lead can hold 41 GiB of weights." ]; then
  ok "the run ends with the loss and the plan's own reason"
  r5=ok
else
  bad "the run ends with the loss and the plan's own reason" "$now5"
  r5=FAILED
fi
row "a worker goes, nothing fits" "the run ends; the plan's sentence" \
  "$(field "$now5" state): $(field "$now5" lastError)" "$noticed" "$r5"
stop_all

echo
echo "-- a tensor world fails --"
LOST_SAVED=$LOST_AFTER
LOST_AFTER=60
start Lead "$L" FAKE_TP_TRIGGER="$WORK/tp-trigger" && start Work "$W" \
  || bad "two machines start" "no health"
LOST_AFTER=$LOST_SAVED
tp_body=$(printf '{"modelId":"flash","role":"coordinator","listen":"0.0.0.0 9911","tensorParallel":true,"transport":"auto","tpWorkers":2,"workers":[{"host":"127.0.0.1","port":%s,"node":"node-Work","modelId":"flash","role":"worker","tensorParallel":true,"transport":"auto"}],"failover":%s}' \
  "$W" "$(both_ways Lead "$L" Work "$W")")
launch "$L" "$tp_body" > /dev/null
wait_for 20 "$L" 'i["state"] == "ready"' && wait_for 20 "$W" 'i["state"] == "ready"' \
  || bad "the tensor run is ready" "$(inst "$L") / $(inst "$W")"
gone=$(now)
touch "$WORK/tp-trigger"
wait_for 10 "$L" 'i.get("failover") is not None'; noticed=$(since "$gone")
now6=$(inst "$L")
if printf '%s' "$(field "$now6" failover)" | grep -q 'connection between this machine and 127.0.0.1 failed'; then
  ok "the leader hands the run on at once, on the engine's word"
  r6=ok
else
  bad "the leader hands the run on at once, on the engine's word" "$now6"
  r6=FAILED
fi
wait_for 15 "$W" 'i["state"] == "off"' \
  && ok "and the worker gives back its half" \
  || bad "and the worker gives back its half" "$(inst "$W")"
row "tensor world fails" "handed on at once, not after the window (60 s here)" \
  "failover $(field "$now6" failover | cut -c1-70)" "$noticed" "$r6"
stop_all

echo
echo "-- a tensor leader carries on alone --"
start Lead "$L" FAKE_TP_CARRY_TRIGGER="$WORK/tp-carry" && start Work "$W" \
  || bad "two machines start" "no health"
launch "$L" "$tp_body" > /dev/null
wait_for 20 "$L" 'i["state"] == "ready"' && wait_for 20 "$W" 'i["state"] == "ready"' \
  || bad "the tensor run is ready" "$(inst "$L") / $(inst "$W")"
gone=$(now)
touch "$WORK/tp-carry"
wait_for 15 "$W" 'i["state"] == "off"'; noticed=$(since "$gone")
sleep 1
now7=$(inst "$L")
if printf '%s' "$now7" | python3 -c '
import json, sys
i = json.load(sys.stdin)
assert i["state"] == "ready" and i.get("failover") is None and i["tensorParallel"] is False and i.get("role") is None and i.get("decodeLeader") is False, i
' 2>/dev/null && [ "$(field "$(inst "$W")" state)" = "off" ]; then
  ok "a leader that carries on alone keeps the run as one machine, relaunches nothing, and the worker gives back its half"
  r7=ok
else
  bad "a leader that carries on alone keeps the run as one machine, relaunches nothing, and the worker gives back its half" \
      "$now7 / $(inst "$W")"
  r7=FAILED
fi
row "tensor world fails, the leader carries on" "the run stays on the leader, nothing relaunched" \
  "$(field "$now7" state), tensor $(field "$now7" tensorParallel)" "$noticed" "$r7"
stop_all

echo
echo "-- a tensor leader waits for a worker --"
start Lead "$L" FAKE_LEADER_DELAY=15 && start Work "$W" FAKE_NO_JOIN=1 || bad "two machines start" "no health"
launch "$L" "$tp_body" > /dev/null
if wait_for 15 "$L" 'i["state"] == "starting" and (i.get("waiting") or {}).get("name") == "127.0.0.1" and (i.get("loading") or {}).get("label") == "waiting for 127.0.0.1"'; then
  ok "the leader names the worker its world is waiting for"
  row "a tensor worker not yet joined" "the leader publishes it in waiting" "waiting $(field "$(inst "$L")" waiting)" "-" ok
else
  bad "the leader names the worker its world is waiting for" "$(inst "$L")"
  row "a tensor worker not yet joined" "the leader publishes it in waiting" "$(field "$(inst "$L")" waiting)" "-" FAILED
fi
stop_all

echo
echo "-- a worker goes silent while the run starts --"
start Lead "$L" FAKE_NO_ROUTE=1 && start Work "$W" FAKE_NO_JOIN=1 || bad "two machines start" "no health"
launch "$L" "$(pipeline_body Lead "$L" Work "$W" "$(both_ways Lead "$L" Work "$W")")" > /dev/null
wait_for 10 "$L" 'i["state"] == "starting"' || bad "the run is starting" "$(inst "$L")"
sleep 2
gone=$(now)
freeze "$PID_Work"
wait_for $((LOST_AFTER + 15)) "$L" 'i.get("failover") is not None'; noticed=$(since "$gone")
now7=$(inst "$L")
if printf '%s' "$(field "$now7" failover)" | grep -q '127.0.0.1 stopped answering while loading layers 21 to output'; then
  ok "the leader hands the run on, saying what was loading"
  r7=ok
else
  bad "the leader hands the run on, saying what was loading" "$now7"
  r7=FAILED
fi
row "a worker goes while the run starts" "handed on; names the slice it was loading" \
  "failover $(field "$now7" failover | cut -c1-80)" "$noticed" "$r7"
stop_all

echo
echo "-- three machines, the leader goes --"
X=$((PORT + 2))
start Lead "$L" && start Work "$W" && start Third "$X" || bad "three machines start" "no health"
three=$(printf '{"modelId":"flash","role":"coordinator","layers":"0:10","listen":"0.0.0.0 9911","workers":[{"host":"127.0.0.1","port":%s,"node":"node-Work","modelId":"flash","role":"worker","layers":"11:20","listen":"0.0.0.0 9912"},{"host":"127.0.0.1","port":%s,"node":"node-Third","modelId":"flash","role":"worker","layers":"21:output","listen":"0.0.0.0 9913"}],"failover":[{"lost":"node-Lead","node":"node-Work","host":"127.0.0.1","port":%s,"body":{"modelId":"flash","role":"coordinator","layers":"0:15","listen":"0.0.0.0 9921","workers":[{"host":"127.0.0.1","port":%s,"node":"node-Third","modelId":"flash","role":"worker","layers":"16:output","listen":"0.0.0.0 9922"}]}}]}' \
  "$W" "$X" "$W" "$X")
launch "$L" "$three" > /dev/null
wait_for 25 "$L" 'i["state"] == "ready"' || bad "the run of three is ready" "$(inst "$L")"
gone=$(now)
freeze "$PID_Lead"
wait_for $((LOST_AFTER + 20)) "$W" 'i.get("failover") is not None'; noticed=$(since "$gone")
wait_for 25 "$W" 'i["state"] == "ready" and i.get("role") == "coordinator"'
wait_for 30 "$X" 'i.get("layers") == "16:output" and i["state"] == "ready"'
now8=$(inst "$W"); third8=$(inst "$X")
if [ "$(field "$now8" role)" = "coordinator" ] && [ "$(field "$now8" layers)" = "0:15" ] \
   && [ "$(field "$third8" role)" = "worker" ] && [ "$(field "$third8" layers)" = "16:output" ] \
   && [ "$(field "$third8" runId)" = "$(field "$now8" runId)" ]; then
  ok "the named survivor leads the other, split as the plan said"
  r8=ok
else
  bad "the named survivor leads the other, split as the plan said" "$now8 / $third8"
  r8=FAILED
fi
row "three machines, the leader goes" "Work leads Third: 0:15 / 16:output" \
  "Work $(field "$now8" role) $(field "$now8" layers), Third $(field "$third8" role) $(field "$third8" layers)" \
  "$noticed" "$r8"
stop_all

echo
echo "-- three machines, cascading 3 -> 2 -> 1 failover --"
mkdir -p "$WORK/Work" "$WORK/Third"
printf '[{"nodeId":"node-Third","name":"Third","host":"127.0.0.1","port":%s}]\n' "$X" > "$WORK/Work/nodes.json"
printf '[{"nodeId":"node-Work","name":"Work","host":"127.0.0.1","port":%s}]\n' "$W" > "$WORK/Third/nodes.json"
start_peered() {
  name=$1; port=$2; shift 2
  home="$WORK/$name"
  mkdir -p "$home/.jucee"
  rm -f "$home/sup.log" "$home/out"
  printf '{"nodeId":"%s","friendlyName":"%s"}\n' "node-$name" "$name" > "$home/.jucee/node.json"
  env HOME="$home" "$@" "$BIN" --port "$port" --host 127.0.0.1 --no-advertise --allow-control \
    --dashboard-dir "$HERE/../console" --models-dir "$WORK/models" \
    --registry "$WORK/models.ini" --log "$home/sup.log" \
    --nodes-file "$home/nodes.json" --lost-after "$LOST_AFTER" \
    --self "$WORK/engine/jucee-engine" > "$home/out" 2>&1 &
  eval "PID_$name=\$!"
  PIDS="$PIDS $!"
  for _ in $(seq 1 50); do
    curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$port/health" && return 0
    sleep 0.1
  done
  return 1
}
start Lead "$L" && start_peered Work "$W" && start_peered Third "$X" || bad "three machines start" "no health"
sleep 2
launch "$L" "$three" > /dev/null
wait_for 25 "$L" 'i["state"] == "ready"' || bad "the run of three is ready" "$(inst "$L")"
freeze "$PID_Lead"
wait_for $((LOST_AFTER + 20)) "$W" 'i.get("failover") is not None and i["state"] == "ready" and i.get("role") == "coordinator"'
wait_for 30 "$X" 'i.get("layers") == "16:output" and i["state"] == "ready"'
run_mid=$(field "$(inst "$W")" runId)
gone=$(now)
freeze "$PID_Third"
wait_for $((LOST_AFTER + 20)) "$W" "i['state'] == 'ready' and i.get('role','') == '' and i.get('runId') != '$run_mid'"; noticed=$(since "$gone")
now_casc=$(inst "$W")
if [ "$(field "$now_casc" state)" = "ready" ] && [ -z "$(field "$now_casc" role)" ] \
   && [ "$(field "$now_casc" runId)" != "$run_mid" ]; then
  ok "surviving pair re-arms failover and cascades to single on second loss"
  rcasc=ok
else
  bad "surviving pair re-arms failover and cascades to single on second loss" "$now_casc"
  rcasc=FAILED
fi
row "cascading 3 -> 2 -> 1 failover" "Work cascades from 2-node coordinator to Single" \
  "$(field "$now_casc" state) role='$(field "$now_casc" role)'" "$noticed" "$rcasc"
stop_all

echo
echo "-- co-prefill helper goes silent; leader sheds it in place --"
start Lead "$L" && start Work "$W" || bad "two machines start" "no health"
helper_body=$(printf '{"modelId":"flash","workers":[{"host":"127.0.0.1","port":%s,"node":"node-Work","modelId":"flash","role":"helper","helper":true,"layers":"0:10","listen":"0.0.0.0 9912"}],"failover":%s}' \
  "$W" "$(both_ways Lead "$L" Work "$W")")
launch "$L" "$helper_body" > /dev/null
wait_for 20 "$L" 'i["state"] == "ready" and i.get("helper") is True' && wait_for 20 "$W" 'i["state"] == "ready"' \
  || bad "co-prefill run is ready" "$(inst "$L") / $(inst "$W")"
hrun=$(field "$(inst "$L")" runId)
hpid=$(field "$(inst "$L")" processId)
gone=$(now)
freeze "$PID_Work"
wait_for $((LOST_AFTER + 15)) "$L" 'i["state"] == "ready" and i.get("helper") is False'; noticed=$(since "$gone")
now_hs=$(inst "$L")
if [ "$(field "$now_hs" state)" = "ready" ] && [ "$(field "$now_hs" helper)" = "False" ] \
   && [ "$(field "$now_hs" runId)" = "$hrun" ] && [ "$(field "$now_hs" processId)" = "$hpid" ] \
   && [ -z "$(field "$now_hs" failover)" ]; then
  ok "leader sheds dead helper in place without reloading weights"
  rhs=ok
else
  bad "leader sheds dead helper in place without reloading weights" "$now_hs"
  rhs=FAILED
fi
row "co-prefill helper goes silent" "leader sheds helper in place; same runId and pid" \
  "$(field "$now_hs" state) helper=$(field "$now_hs" helper)" "$noticed" "$rhs"
stop_all

echo
echo "-- co-prefill leader goes silent; helper fails over to single --"
start Lead "$L" && start Work "$W" || bad "two machines start" "no health"
launch "$L" "$helper_body" > /dev/null
wait_for 20 "$L" 'i["state"] == "ready"' && wait_for 20 "$W" 'i["state"] == "ready"' \
  || bad "co-prefill run is ready" "$(inst "$L") / $(inst "$W")"
gone=$(now)
freeze "$PID_Lead"
wait_for $((LOST_AFTER + 20)) "$W" 'i.get("failover") is not None and i["state"] == "ready"'; noticed=$(since "$gone")
now_hl=$(inst "$W")
if [ "$(field "$now_hl" state)" = "ready" ] \
   && printf '%s' "$(field "$now_hl" failover)" | grep -q 'Lead stopped answering'; then
  ok "co-prefill helper watches leader and fails over to single"
  rhl=ok
else
  bad "co-prefill helper watches leader and fails over to single" "$now_hl"
  rhl=FAILED
fi
row "co-prefill leader goes silent" "helper fails over to Single naming Lead" \
  "$(field "$now_hl" state) failover=$(field "$now_hl" failover | cut -c1-60)" "$noticed" "$rhl"
stop_all

echo
echo "-- pipeline coordinator reports routing; fast 2-poll failover --"
LOST_SAVED=$LOST_AFTER
LOST_AFTER=60
start Lead "$L" FAKE_ROUTE_DROP_TRIGGER="$WORK/route-drop" && start Work "$W" \
  || bad "two machines start" "no health"
LOST_AFTER=$LOST_SAVED
launch "$L" "$(pipeline_body Lead "$L" Work "$W" "$(both_ways Lead "$L" Work "$W")")" > /dev/null
wait_for 20 "$L" 'i["state"] == "ready"' && wait_for 20 "$W" 'i["state"] == "ready"' \
  || bad "pipeline run is ready" "$(inst "$L") / $(inst "$W")"
sleep 3
gone=$(now)
kill -9 "$PID_Work" 2>/dev/null
touch "$WORK/route-drop"
wait_for 25 "$L" 'i.get("failover") is not None'; noticed=$(since "$gone")
now_rt=$(inst "$L")
fast_rt=$(python3 -c 'import sys; print("yes" if float(sys.argv[1]) < 20 else "no")' "$noticed")
if [ "$fast_rt" = yes ] && printf '%s' "$(field "$now_rt" failover)" | grep -q 'stopped answering'; then
  ok "coordinator routing triggers 2-poll failover in $noticed s, not 60 s"
  rrt=ok
else
  bad "coordinator routing triggers 2-poll failover in $noticed s, not 60 s" "$now_rt"
  rrt=FAILED
fi
row "pipeline coordinator routing drop" "handed on in two polls, not the 60 s window" \
  "failover $(field "$now_rt" failover | cut -c1-60)" "$noticed" "$rrt"
stop_all

leader_quits() {
  echo
  echo "-- the leader quits; the worker's engine $2 --"
  LOST_SAVED=$LOST_AFTER
  LOST_AFTER=60
  start Lead "$L" && start Work "$W" FAKE_DISCONNECT_TRIGGER="$WORK/disconnect" \
    || bad "two machines start" "no health"
  LOST_AFTER=$LOST_SAVED
  launch "$L" "$(pipeline_body Lead "$L" Work "$W" "$(both_ways Lead "$L" Work "$W")")" > /dev/null
  wait_for 20 "$L" 'i["state"] == "ready"' || bad "the run is ready" "$(inst "$L")"
  lpid=$(field "$(inst "$L")" processId)
  wpid=$(field "$(inst "$W")" processId)
  gone=$(now)
  kill -9 "$PID_Lead" 2>/dev/null
  [ -n "$lpid" ] && { pkill -9 -P "$lpid" 2>/dev/null; kill -9 "$lpid" 2>/dev/null; }
  if [ "$1" = exits ]; then
    [ -n "$wpid" ] && kill -TERM "$wpid" 2>/dev/null
  else
    touch "$WORK/disconnect"
  fi
  wait_for 30 "$W" 'i.get("failover") is not None'; noticed=$(since "$gone")
  now9=$(inst "$W")
  fast=$(python3 -c 'import sys; print("yes" if float(sys.argv[1]) < 20 else "no")' "$noticed")
  if printf '%s' "$(field "$now9" failover)" | grep -q '"said": "Lead stopped answering"' && [ "$fast" = yes ]; then
    ok "the worker takes over in $noticed s, not after the 60 s window"
    r9=ok
  else
    bad "the worker takes over in $noticed s, not after the 60 s window" "$now9"
    r9=FAILED
  fi
  row "the leader quits; the worker's engine $2" "handed on in two polls, not the 60 s window" \
    "failover $(field "$now9" failover | cut -c1-60)" "$noticed" "$r9"
  stop_all
}
leader_quits exits "exits (tensor)"
leader_quits says "says coordinator disconnected (pipeline)"

echo
echo "-- an engine that dies of its world failing --"
start Lead "$L" FAKE_DIES_OF_WORLD=1 || bad "the machine starts" "no health"
launch "$L" '{"modelId":"flash"}' > /dev/null
wait_for 20 "$L" 'i["state"] == "failed"'
said10=$(field "$(inst "$L")" lastError)
if [ -n "$said10" ]; then
  ok "its record says why the run stopped"
  row "an engine dies of its world failing" "the record says why the run stopped" "$said10" "-" ok
else
  bad "its record says why the run stopped" "$said10"
  row "an engine dies of its world failing" "the record says why the run stopped" "$said10" "-" FAILED
fi
stop_all

echo
echo "-- failover routes through viaHost when the surviving leader needs a surviving holder --"
H=$((PORT + 2))
start Lead "$L" && start Work "$W" && start Hold "$H" \
  || bad "three machines start" "no health"
fo_via=$(printf '[{"lost":"node-Work","node":"node-Lead","host":"127.0.0.1","port":%s,"viaHost":"127.0.0.1","viaPort":%s,"body":{"modelId":"flash"}}]' "$L" "$H")
launch "$L" "$(pipeline_body Lead "$L" Work "$W" "$fo_via")" > /dev/null
wait_for 20 "$L" 'i["state"] == "ready"' && wait_for 20 "$W" 'i["state"] == "ready"' \
  || bad "the 3-node viaHost failover run is ready" "$(inst "$L") / $(inst "$W")"
gone=$(now)
freeze "$PID_Work"
wait_for $((LOST_AFTER + 20)) "$L" 'i.get("failover") is not None and i["state"] == "ready"'; noticed=$(since "$gone")
now_via=$(inst "$L")
if printf '%s' "$(field "$now_via" failover)" | grep -q 'stopped answering' \
  && grep -q "launch: asked 127.0.0.1:$L to lead" "$WORK/Hold/sup.log"; then
  ok "failover with viaHost launches through the surviving holder"
  rvia=ok
else
  bad "failover with viaHost launches through the surviving holder" "$now_via | $(tail -5 "$WORK/Hold/sup.log")"
  rvia=FAILED
fi
row "failover with viaHost" "routed through surviving holder /cluster/launch" \
  "failover $(field "$now_via" failover | cut -c1-60)" "$noticed" "$rvia"
stop_all

mkdir -p "$(dirname "$REPORT")"
{
  echo "# A machine that goes: E2E report"
  echo
  echo "Written by \`tests/node_loss_e2e.sh\` against \`$(basename "$BIN")\` at commit"
  echo "\`$(git -C "$HERE/.." rev-parse --short=9 HEAD 2>/dev/null || echo unknown)\`, with"
  echo "\`--lost-after $LOST_AFTER\`. A frozen supervisor stands in for a machine that is gone."
  echo "Seconds are from the loss to the run noticing it. The cases are the rows of"
  echo "\`docs/NODE_LOSS.md\` that loopback can reach; the engine's keepalive needs a real"
  echo "cable pulled (the drill at the end of that document)."
  echo
  echo "| case | expected | seen | seconds | result |"
  echo "| --- | --- | --- | --- | --- |"
  cat "$ROWS"
  echo
  echo "$pass checks passed, $fail failed."
} > "$REPORT"
echo
echo "report: $REPORT"
printf '\n%s passed, %s failed\n' "$pass" "$fail"
[ "$fail" = "0" ]
