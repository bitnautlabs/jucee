#!/bin/bash
set -u
PEER=${PEER:?set PEER to the peer supervisor address (an address it was found at)}
FILE=${FILE:?set FILE to the name of a model file the peer holds, about 1 GB}
jucee_port() {
  if [ -r "$HOME/.jucee/port" ]; then tr -dc '0-9' < "$HOME/.jucee/port"
  elif [ -f "$HOME/.jucee/models.ini" ] || [ -f "$HOME/.ds4/models.ini" ]; then echo 8000
  else echo 47291; fi
}
PEER_PORT=${PEER_PORT:-$(jucee_port)}
PORT=${PORT:-8199}
SUP=${SUP:-supervisor/jucee-supervisor}
OUT=${OUT:-$(mktemp -d /tmp/fastest-route.XXXXXX)}
mkdir -p "$OUT/home/.jucee" "$OUT/models"
fail=0
say() { echo "$*" | tee -a "$OUT/summary.txt"; }

curl -s -m3 "http://$PEER:$PEER_PORT/supervisor" > "$OUT/peer-supervisor.json" ||
    { echo "FAIL: $PEER:$PEER_PORT does not answer"; exit 1; }

python3 -I - "$OUT/peer-supervisor.json" > "$OUT/pairs.tsv" <<'PY'
import ipaddress, json, subprocess, sys
peer = json.load(open(sys.argv[1]))
mine = {}
for line in subprocess.run(["ifconfig"], capture_output=True, text=True).stdout.splitlines():
    if line and not line[0].isspace():
        name = line.split(":")[0]
    elif line.strip().startswith("inet ") and "netmask" in line:
        f = line.split()
        mask = int(f[3], 16)
        net = ipaddress.ip_network(f"{f[1]}/{bin(mask).count('1')}", strict=False)
        if not net.is_loopback:
            mine[name] = (f[1], net)
for i in peer.get("host", {}).get("interfaces", []):
    a = i.get("ipv4")
    if not a or i.get("loopback") or not i.get("up"):
        continue
    for name, (own, net) in mine.items():
        if own != a and ipaddress.ip_address(a) in net:
            print(f"{a}\t{name}")
PY
[ -s "$OUT/pairs.tsv" ] || { echo "FAIL: no interface here shares a subnet with $PEER"; exit 1; }
best_if=""; best_rate=0
while IFS=$'\t' read -r addr ifname; do
    rate=$(curl -s -m20 --interface "$ifname" -o /dev/null -w '%{speed_download}' \
        "http://$addr:$PEER_PORT/models/file?name=$FILE" 2>/dev/null)
    rate=${rate%.*}; rate=${rate:-0}
    say "measured $addr over $ifname: $((rate / 1000000)) MB/s"
    if [ "$rate" -gt "$best_rate" ]; then best_rate=$rate; best_if=$ifname; fi
done < "$OUT/pairs.tsv"
[ -n "$best_if" ] || { echo "FAIL: nothing moved a byte from $PEER"; exit 1; }
say "fastest measured: $best_if at $((best_rate / 1000000)) MB/s"

HOME="$OUT/home" "$SUP" --port "$PORT" --host 127.0.0.1 --no-advertise --allow-control \
    --models-dir "$OUT/models" --registry "$OUT/home/.jucee/models.ini" \
    --nodes-file "$OUT/home/.jucee/nodes.json" --log "$OUT/supervisor.log" \
    > "$OUT/supervisor.out" 2>&1 &
SUP_PID=$!
trap 'kill $SUP_PID 2>/dev/null; wait $SUP_PID 2>/dev/null' EXIT

route_via=""
for _ in $(seq 1 60); do
    route_via=$(curl -s -m2 "http://127.0.0.1:$PORT/peers" | python3 -I -c "
import json, sys
peer = sys.argv[1]
for p in json.load(sys.stdin).get('peers', []):
    r = p.get('route') or {}
    if not p.get('self') and (p.get('ip') == peer or p.get('host') == peer or peer in (p.get('addresses') or [])) and r.get('via'):
        print(r['via']); break
" "$PEER" 2>/dev/null)
    [ -n "$route_via" ] && break
    sleep 1
done
if [ -z "$route_via" ]; then
    say "FAIL: no route to $PEER published in a minute"; fail=1
elif [ "$route_via" != "$best_if" ]; then
    say "FAIL: route to $PEER is held to $route_via; $best_if measured fastest"; fail=1
else
    say "ok: route to $PEER is held to $route_via"
fi

curl -s -m5 -X POST -H 'Content-Type: application/json' "http://127.0.0.1:$PORT/models/pull" \
    -d "{\"host\":\"$PEER\",\"port\":$PEER_PORT,\"file\":\"$FILE\"}" > "$OUT/pull-request.json"
pull_via=""; started=$(python3 -I -c 'import time;print(int(time.time()*1000))')
for _ in $(seq 1 600); do
    curl -s -m2 "http://127.0.0.1:$PORT/models/pull" > "$OUT/pull.json"
    v=$(python3 -I -c "import json;d=json.load(open('$OUT/pull.json'));print(d.get('via') or '')" 2>/dev/null)
    [ -n "$v" ] && pull_via=$v
    stage=$(python3 -I -c "import json;print(json.load(open('$OUT/pull.json')).get('stage',''))" 2>/dev/null)
    [ "$stage" = complete ] || [ "$stage" = failed ] && break
    sleep 0.2
done
elapsed_ms=$(( $(python3 -I -c 'import time;print(int(time.time()*1000))') - started ))
size=$(stat -f %z "$OUT/models/$FILE" 2>/dev/null || echo 0)
line=$(grep "pulling $FILE from" "$OUT/supervisor.log" | head -1)
[ -n "$line" ] || line="(no pull line in the log)"
say "pull: stage $stage, $size bytes; log: ${line#*: }"
case "$line" in
    *" over $best_if "*|*" over $best_if,"*) say "ok: the pull came over $best_if" ;;
    *) say "FAIL: the pull did not come over $best_if"; fail=1 ;;
esac
if [ "$stage" != complete ] || [ "$size" -le 0 ]; then
    say "FAIL: the pull did not complete"; fail=1
else
    [ "$elapsed_ms" -lt 1 ] && elapsed_ms=1
    floor=$(( best_rate / 4 ))
    observed=$(( size * 1000 / elapsed_ms ))
    say "pull: $((observed / 1000000)) MB/s over ${elapsed_ms} ms, request to complete (floor $((floor / 1000000)) MB/s)"
    if [ "$observed" -lt "$floor" ]; then
        say "FAIL: the pull ran slower than a quarter of $best_if's measured rate"; fail=1
    fi
fi

[ $fail = 0 ] && say "result ok" || say "result FAIL"
echo "artifacts: $OUT"
exit $fail
