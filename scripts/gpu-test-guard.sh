#!/bin/sh
[ -n "${DS4_TEST_ALLOW_BUSY:-}" ] && exit 0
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
