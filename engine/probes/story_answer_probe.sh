#!/bin/bash
set -u
cd "$(dirname "$0")/.."
PORT=38777
RD=/tmp/story_probe
mkdir -p "$RD"

python3 - <<'PY'
import re,json
t=open('tests/long_context_story_prompt.txt').read()
ones={w:i for i,w in enumerate(['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve','thirteen','fourteen','fifteen','sixteen','seventeen','eighteen','nineteen'])}
tens={w:10*i for i,w in enumerate(['','','twenty','thirty','forty','fifty','sixty','seventy','eighty','ninety'])}
def w2n(s):
    v=0
    for p in s.lower().replace('-',' ').replace(' and ',' ').split():
        if p in ones: v+=ones[p]
        elif p in tens: v+=tens[p]
        else: return None
    return v
truth={m.group(1):str(w2n(m.group(2))) for m in re.finditer(r'\b(Bob|Alice|Clara|Diego|Elena|Felix|Greta|Hugo|Iris|Jonas|Kira|Leo|Marta|Nadia|Owen|Priya) was assigned the number ([a-z\- ]+?)\.',t)}
assert len(truth)==16,truth
json.dump(truth,open('/tmp/story_truth.json','w'))
print('truth: 16 entries; Bob=',truth['Bob'])
PY

srvargs=("$@")
[ ${#srvargs[@]} -eq 0 ] && srvargs=(--model "${DS4_TARGET_MODEL:-ds4flash.gguf}")
MODEL_PATH="${srvargs[$(( ${#srvargs[@]} - 1 ))]}"
case " ${srvargs[*]} " in *" --model "*) ;; *) echo "no --model in srvargs - refusing"; exit 1;; esac
[ -f "$MODEL_PATH" ] || { echo "target model '$MODEL_PATH' not found (pass path or set DS4_TARGET_MODEL)"; exit 1; }

case " ${srvargs[*]} " in
  *"--spec-prefill"*) SPEC_LIVE=1;;
  *) SPEC_LIVE=0;;
esac
if [ "$SPEC_LIVE" = 1 ]; then
  echo "NOTE: server runs with live spec-prefill; only ORIGINAL fixtures are"
  echo "      accepted (this exercises the shipped native path end to end)."
fi
echo "== starting server on :$PORT (large target model; Ctrl-C when done) =="
./jucee-engine "${srvargs[@]}" --port "$PORT" &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
READY=0
for i in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then READY=1; break; fi
  kill -0 $SRV 2>/dev/null || { echo "server died during startup"; exit 1; }
  sleep 2
done
[ $READY -eq 1 ] || { echo "server never answered /v1/models"; exit 1; }

ask () {
  python3 -c '
import json,os,sys
t=open(sys.argv[1]).read()
if sys.argv[4]=="1" and os.path.basename(sys.argv[1]).startswith("story_native_comp"):
    sys.exit("REFUSE: pre-compressed file + live spec-prefill server = double compression")
print(json.dumps({"model":"ds4flash","prompt":t,
 "temperature":1,"seed":int(sys.argv[2]),"max_tokens":4096,
 "thinking":False,"reasoning_effort":"none"}))' "$1" "$3" "$4" > "$RD/$2.req.json"
  curl -s "http://127.0.0.1:$PORT/v1/completions" \
    -H 'Content-Type: application/json' --data @"$RD/$2.req.json" \
    > "$RD/$2.response.json"
  python3 - "$RD/$2.response.json" <<'PY'
import json,re,sys
truth=json.load(open('/tmp/story_truth.json'))
names=list(truth)
raw=open(sys.argv[1]).read()
try: txt=json.loads(raw)['choices'][0].get('text','')
except Exception: txt=raw
fr=re.search(r'"finish_reason"\s*:\s*"(\w+)"',raw)
fr=fr.group(1) if fr else '?'
first={}
for m in re.finditer(r'('+'|'.join(names)+r')\s*=\s*(\d+)',txt):
    first.setdefault(m.group(1),m.group(2))
ok=sum(1 for n in names if first.get(n)==truth[n])
wrong=[f"{n}={first[n]}!={truth[n]}" for n in names if n in first and first[n]!=truth[n]]
print(f"{sys.argv[1].split('/')[-1]}: seen {len(first)}/16 correct {ok}/16 wrong={wrong} finish={fr} len={len(txt)}")
PY
}

echo "--- A: compressed story, seed 4242, reasoning OFF ---"
ask /tmp/story_native_comp.txt A_comp_s4242 4242 0
echo "--- B: compressed story, seed 7, reasoning OFF ---"
ask /tmp/story_native_comp.txt B_comp_s7 7 0
echo "--- C: original uncompressed, seed 4242 (control) ---"
echo "--- C: ORIGINAL uncompressed on a NO-spec server (control) ---"
ask tests/long_context_story_prompt.txt C_orig_s4242 4242 0

echo "--- N1: production native path (live server MUST run --spec-prefill), original, seed 4242 ---"
if [ "$SPEC_LIVE" = 1 ]; then
  ask tests/long_context_story_prompt.txt N1_prod_s4242 4242 1
else
  echo "skipped: relaunch with a second server including --spec-prefill"
fi

echo "done - results in $RD; Ctrl-C the server now"
