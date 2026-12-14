#!/bin/sh
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${1:-$HERE/../supervisor/jucee-supervisor}
[ -x "$BIN" ] || { echo "no binary at $BIN (run make in supervisor/)" >&2; exit 1; }
INSTALLER=$HERE/../launcher/Sources/Jucee/Resources/installer/jucee-install-update.sh
[ -x "$INSTALLER" ] || { echo "no installer at $INSTALLER" >&2; exit 1; }
PORT=${APP_UPDATE_PORT:-9931}
GIVER_PORT=$PORT
TAKER_PORT=$((PORT + 1))
FEED_PORT=$((PORT + 2))
REL_PORT=$((PORT + 3))
STRANGER_PORT=$((PORT + 4))
FALLBACK_PORT=$((PORT + 5))
DEAD_PORT=$((PORT + 6))
ZIP_FALLBACK_PORT=$((PORT + 7))
MANIFEST_ONLY_PORT=$((PORT + 8))
WORK=$(mktemp -d "${TMPDIR:-/tmp}/app-update.XXXXXX") || exit 1
export DS4_LOCK_FILE="$WORK/ds4.lock"
export HOME="$WORK/home"
mkdir -p "$HOME"

cleanup() {
  status=$?
  trap - EXIT INT TERM
  [ -n "${GIVER:-}" ] && kill "$GIVER" 2>/dev/null
  [ -n "${TAKER:-}" ] && kill "$TAKER" 2>/dev/null
  [ -n "${FEEDER:-}" ] && kill "$FEEDER" 2>/dev/null
  [ -n "${REL:-}" ] && kill "$REL" 2>/dev/null
  [ -n "${STRANGER:-}" ] && kill "$STRANGER" 2>/dev/null
  [ -n "${FALLBACK_SUP:-}" ] && kill "$FALLBACK_SUP" 2>/dev/null
  [ -n "${ZIP_FALLBACK_SUP:-}" ] && kill "$ZIP_FALLBACK_SUP" 2>/dev/null
  [ -n "${MANIFEST_ONLY_FEEDER:-}" ] && kill "$MANIFEST_ONLY_FEEDER" 2>/dev/null
  rm -rf "$WORK"
  exit "$status"
}
trap 'exit 1' INT TERM
trap cleanup EXIT

pass=0; fail=0
ok()  { pass=$((pass + 1)); printf '  %-60s ok\n' "$1"; }
bad() { fail=$((fail + 1)); printf '  %-60s FAILED: %s\n' "$1" "$2"; }

for p in "$GIVER_PORT" "$TAKER_PORT" "$FEED_PORT" "$REL_PORT" "$STRANGER_PORT" "$FALLBACK_PORT" "$DEAD_PORT" "$ZIP_FALLBACK_PORT" "$MANIFEST_ONLY_PORT"; do
  if curl -s --noproxy '*' -o /dev/null --max-time 2 "http://127.0.0.1:$p/health"; then
    echo "app_update_e2e: something is already answering on port $p." >&2
    echo "Stop it, or run this with APP_UPDATE_PORT=<a free port>." >&2
    exit 1
  fi
done

mkdir -p "$WORK/models" "$WORK/giver-cfg" "$WORK/taker-cfg"
python3 "$HERE/make_fake_gguf.py" --set smoke "$WORK/models" >/dev/null 2>&1
cat > "$WORK/taker-cfg/models.ini" <<EOF
[flash]
model = $WORK/models/DeepSeek-V4-Flash.gguf
ctx = 8192
EOF
: > "$WORK/giver-cfg/models.ini"
cat > "$WORK/child.sh" <<EOF
#!/bin/sh
exec python3 "$HERE/fake_model_server.py" "\$@"
EOF
chmod +x "$WORK/child.sh"

for app in "$WORK/new/Jucee.app" "$WORK/install/Jucee.app" "$WORK/rel-install/Jucee.app"; do
  mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
  cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.jucee.fixture</string>
<key>CFBundleExecutable</key><string>Jucee</string>
<key>CFBundleName</key><string>Jucee</string>
<key>CFBundlePackageType</key><string>APPL</string>
</dict></plist>
PLIST
  printf '#!/bin/sh\nexit 0\n' > "$app/Contents/MacOS/Jucee"
  chmod +x "$app/Contents/MacOS/Jucee"
done
printf 'new build\n' > "$WORK/new/Jucee.app/Contents/Resources/marker.txt"
printf 'old build\n' > "$WORK/install/Jucee.app/Contents/Resources/marker.txt"
printf 'old build\n' > "$WORK/rel-install/Jucee.app/Contents/Resources/marker.txt"
/usr/bin/codesign -f -s - "$WORK/new/Jucee.app" >/dev/null 2>&1
(cd "$WORK/new" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/Jucee.app.zip") 2>/dev/null

mkdir -p "$WORK/giver-home" "$WORK/taker-home" "$WORK/giver-models"
TAKER_HOME="$WORK/taker-home"
HOME="$WORK/giver-home" "$BIN" --port "$GIVER_PORT" --host 127.0.0.1 --no-peers \
  --allow-control --dashboard-dir "$HERE/../console" \
  --models-dir "$WORK/giver-models" --registry "$WORK/giver-cfg/models.ini" \
  --app-bundle "$WORK/Jucee.app.zip" > "$WORK/giver.out" 2>&1 &
GIVER=$!
HOME="$TAKER_HOME" "$BIN" --port "$TAKER_PORT" --host 127.0.0.1 --no-peers \
  --allow-control --dashboard-dir "$HERE/../console" \
  --models-dir "$WORK/models" --registry "$WORK/taker-cfg/models.ini" \
  --self "$WORK/child.sh" --install-root "$WORK/install" > "$WORK/taker.out" 2>&1 &
TAKER=$!
for _ in $(seq 1 50); do
  curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$GIVER_PORT/health" \
    && curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$TAKER_PORT/health" && break
  sleep 0.1
done

echo "== the app update, from one machine's stage to the installer =="

curl -s --noproxy '*' -o /dev/null -X POST -H 'Content-Type: application/json' \
  -d '{"modelId":"flash"}' "http://127.0.0.1:$TAKER_PORT/instance"
ready=""
for _ in $(seq 1 50); do
  curl -s --noproxy '*' "http://127.0.0.1:$TAKER_PORT/instance" | grep -q '"state":"ready"' \
    && ready=yes && break
  sleep 0.2
done
if [ -z "$ready" ]; then
  bad "an update is refused while a model runs" "the model never became ready"
else
  refused=$(curl -s --noproxy '*' -w '\n%{http_code}' -X POST -H 'Content-Type: application/json' \
    -d "{\"host\":\"127.0.0.1\",\"port\":$GIVER_PORT}" "http://127.0.0.1:$TAKER_PORT/app/pull")
  [ "$(printf '%s' "$refused" | tail -n 1)" = "409" ] \
    && printf '%s' "$refused" | grep -q 'a model is loaded' \
    && ok "an update is refused while a model runs" \
    || bad "an update is refused while a model runs" "$(printf '%s' "$refused" | tr '\n' ' ' | head -c 200)"
fi
curl -s --noproxy '*' -o /dev/null -X DELETE "http://127.0.0.1:$TAKER_PORT/instance"
for _ in $(seq 1 50); do
  curl -s --noproxy '*' "http://127.0.0.1:$TAKER_PORT/instance" | grep -q '"state":"off"' && break
  sleep 0.2
done

curl -s --noproxy '*' -o /dev/null -X POST -H 'Content-Type: application/json' \
  -d "{\"host\":\"127.0.0.1\",\"port\":$GIVER_PORT}" "http://127.0.0.1:$TAKER_PORT/app/pull"
staged=""
for _ in $(seq 1 40); do
  curl -s --noproxy '*' "http://127.0.0.1:$TAKER_PORT/models/pull" | grep -q '"staged":true' \
    && staged=yes && break
  sleep 0.25
done
[ -n "$staged" ] && ok "an unclustered machine stages an app update from a peer" \
  || bad "an unclustered machine stages an app update from a peer" "$(curl -s --noproxy '*' "http://127.0.0.1:$TAKER_PORT/models/pull" | head -c 200)"

staged_manifest="$TAKER_HOME/.jucee/updates/Jucee.app.json"
mv "$staged_manifest" "$WORK/held-manifest.json"
gone=""
for _ in $(seq 1 20); do
  curl -s --noproxy '*' "http://127.0.0.1:$TAKER_PORT/models/pull" | grep -q '"staged":false' \
    && gone=yes && break
  sleep 0.25
done
mv "$WORK/held-manifest.json" "$staged_manifest"
[ -n "$gone" ] && grep -q "the staged build is no longer on disk" "$WORK/taker.out" \
  && ok "a staged build gone from disk is staged no longer, and says so" \
  || bad "a staged build gone from disk is staged no longer, and says so" \
         "$(curl -s --noproxy '*' "http://127.0.0.1:$TAKER_PORT/models/pull" | head -c 200)"
back=""
for _ in $(seq 1 20); do
  curl -s --noproxy '*' "http://127.0.0.1:$TAKER_PORT/models/pull" | grep -q '"staged":true' \
    && back=yes && break
  sleep 0.25
done
[ -n "$back" ] && grep -q "a staged build is on disk" "$WORK/taker.out" \
  && ok "and a staged build back on disk is staged again" \
  || bad "and a staged build back on disk is staged again" \
         "$(curl -s --noproxy '*' "http://127.0.0.1:$TAKER_PORT/models/pull" | head -c 200)"

rm -f "$staged_manifest" "$TAKER_HOME/.jucee/updates/Jucee.app.zip"
/usr/bin/codesign -f -s - -r '=designated => anchor apple generic and certificate leaf[subject.OU] = "4NM5W66BSE"' \
  "$WORK/install/Jucee.app" >/dev/null 2>&1
curl -s --noproxy '*' -o /dev/null -X POST -H 'Content-Type: application/json' \
  -d "{\"host\":\"127.0.0.1\",\"port\":$GIVER_PORT}" "http://127.0.0.1:$TAKER_PORT/app/pull"
peer_refused=""
for _ in $(seq 1 40); do
  pull_json=$(curl -s --noproxy '*' "http://127.0.0.1:$TAKER_PORT/models/pull")
  if printf '%s' "$pull_json" | grep -q '"stage":"failed"'; then
    peer_refused="$pull_json"
    break
  fi
  sleep 0.25
done
printf '%s' "$peer_refused" | grep -q 'not signed by the developer who signed this app' \
  && [ ! -f "$staged_manifest" ] \
  && ok "an unclustered peer pull refuses an ad-hoc build when the installed app requires a developer signature" \
  || bad "an unclustered peer pull refuses an ad-hoc build when the installed app requires a developer signature" \
         "$(printf '%s' "$peer_refused" | head -c 200)"

/usr/bin/codesign -f -s - -r '=designated => identifier "com.jucee.fixture"' \
  "$WORK/install/Jucee.app" >/dev/null 2>&1
curl -s --noproxy '*' -o /dev/null -X POST -H 'Content-Type: application/json' \
  -d "{\"host\":\"127.0.0.1\",\"port\":$GIVER_PORT}" "http://127.0.0.1:$TAKER_PORT/app/pull"
req_staged=""
for _ in $(seq 1 40); do
  curl -s --noproxy '*' "http://127.0.0.1:$TAKER_PORT/models/pull" | grep -q '"staged":true' \
    && req_staged=yes && break
  sleep 0.25
done
peer_req=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("requirement", ""))' \
  "$staged_manifest" 2>/dev/null)
[ -n "$req_staged" ] && [ "$peer_req" = 'identifier "com.jucee.fixture"' ] \
  && ok "an unclustered peer pull records the installed app signing requirement in the manifest" \
  || bad "an unclustered peer pull records the installed app signing requirement in the manifest" "staged=$req_staged req=$peer_req"

rm -f "$staged_manifest" "$TAKER_HOME/.jucee/updates/Jucee.app.zip"
CLUSTER_KEY=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
printf '%s\n' "$CLUSTER_KEY" > "$WORK/taker-cfg/cluster.key"
curl -s --noproxy '*' -o /dev/null -X POST -H 'Content-Type: application/json' \
  -d "{\"host\":\"127.0.0.1\",\"port\":$GIVER_PORT}" "http://127.0.0.1:$TAKER_PORT/app/pull"
sig_refused=""
for _ in $(seq 1 40); do
  pull_json=$(curl -s --noproxy '*' "http://127.0.0.1:$TAKER_PORT/models/pull")
  if printf '%s' "$pull_json" | grep -q '"stage":"failed"'; then
    sig_refused="$pull_json"
    break
  fi
  sleep 0.25
done
printf '%s' "$sig_refused" | grep -q "came without this cluster's signature" \
  && [ ! -f "$staged_manifest" ] \
  && ok "a clustered peer pull refuses an unsigned build from an unclustered peer" \
  || bad "a clustered peer pull refuses an unsigned build from an unclustered peer" \
         "$(printf '%s' "$sig_refused" | head -c 200)"

printf '%s\n' "$CLUSTER_KEY" > "$WORK/giver-cfg/cluster.key"
curl -s --noproxy '*' -o /dev/null -X POST -H 'Content-Type: application/json' \
  -d "{\"host\":\"127.0.0.1\",\"port\":$GIVER_PORT}" "http://127.0.0.1:$TAKER_PORT/app/pull"
clustered_staged=""
for _ in $(seq 1 40); do
  curl -s --noproxy '*' "http://127.0.0.1:$TAKER_PORT/models/pull" | grep -q '"staged":true' \
    && clustered_staged=yes && break
  sleep 0.25
done
clustered_req=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("requirement", ""))' \
  "$staged_manifest" 2>/dev/null)
[ -n "$clustered_staged" ] && [ "$clustered_req" = 'identifier "com.jucee.fixture"' ] \
  && ok "a clustered peer pull with a valid cluster signature stages with the signing requirement" \
  || bad "a clustered peer pull with a valid cluster signature stages with the signing requirement" "staged=$clustered_staged req=$clustered_req"

kill "$GIVER" "$TAKER" 2>/dev/null
wait "$GIVER" "$TAKER" 2>/dev/null
GIVER=; TAKER=
MANIFEST="$TAKER_HOME/.jucee/updates/Jucee.app.json"
root=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("installRoot", ""))' \
  "$MANIFEST" 2>/dev/null)
if [ "$root" != "$WORK/install" ]; then
  bad "the installer puts the staged build in place" \
      "the manifest names ${root:-no folder}, not $WORK/install"
else
  HOME="$TAKER_HOME" "$INSTALLER" --manifest "$MANIFEST" \
    --install-root "$WORK/install" --health-cmd true > "$WORK/installer.out" 2>&1
  grep -q 'new build' "$WORK/install/Jucee.app/Contents/Resources/marker.txt" 2>/dev/null \
    && ok "the installer puts the staged build in place" \
    || bad "the installer puts the staged build in place" "$(tail -n 3 "$WORK/installer.out" | tr '\n' ' ')"
fi
printf '#!/bin/sh\nprintf "%%s\\n" "$1" >> "%s"\n' "$WORK/opened" > "$WORK/record-open"
chmod +x "$WORK/record-open"
printf '{"zip":"%s","sha256":"%s","bytes":1,"installRoot":"%s"}\n' "$WORK/Jucee.app.zip" \
  0000000000000000000000000000000000000000000000000000000000000000 "$WORK/install" > "$MANIFEST"
HOME="$TAKER_HOME" "$INSTALLER" --manifest "$MANIFEST" --install-root "$WORK/install" \
  --health-cmd true --open-cmd "$WORK/record-open" > "$WORK/refused.out" 2>&1
[ -f "$MANIFEST.rejected" ] && [ ! -f "$MANIFEST" ] && grep -qx "$WORK/install/Jucee.app" "$WORK/opened" 2>/dev/null \
  && ok "a build the installer refuses is set aside and the installed app is started again" \
  || bad "a build the installer refuses is set aside and the installed app is started again" \
         "$(tail -n 3 "$WORK/refused.out" | tr '\n' ' ')"
HOME="$TAKER_HOME" "$INSTALLER" --manifest "$MANIFEST" --install-root "$WORK/install" \
  --health-cmd true --open-cmd "$WORK/record-open" > "$WORK/unstaged.out" 2>&1
[ "$(grep -cx "$WORK/install/Jucee.app" "$WORK/opened" 2>/dev/null)" = 2 ] \
  && ok "and with nothing staged the app that quit for it is started again" \
  || bad "and with nothing staged the app that quit for it is started again" \
         "$(tail -n 2 "$WORK/unstaged.out" | tr '\n' ' ')"

printf 'protected build\n' > "$WORK/install/Jucee.app/Contents/Resources/marker.txt"
/usr/bin/codesign -f -s - -r '=designated => anchor apple generic and certificate leaf[subject.OU] = "4NM5W66BSE"' \
  "$WORK/install/Jucee.app" >/dev/null 2>&1
ADHOC_SUM=$(/usr/bin/shasum -a 256 "$WORK/Jucee.app.zip" | awk '{print $1}')
rm -f "$MANIFEST.rejected"
printf '{"zip":"%s","sha256":"%s","bytes":1,"installRoot":"%s"}\n' "$WORK/Jucee.app.zip" \
  "$ADHOC_SUM" "$WORK/install" > "$MANIFEST"
HOME="$TAKER_HOME" "$INSTALLER" --manifest "$MANIFEST" --install-root "$WORK/install" \
  --health-cmd true --open-cmd "$WORK/record-open" > "$WORK/adhoc-refused.out" 2>&1
adhoc_rc=$?
[ "$adhoc_rc" != "0" ] && [ -f "$MANIFEST.rejected" ] && [ ! -f "$MANIFEST" ] \
  && grep -q 'protected build' "$WORK/install/Jucee.app/Contents/Resources/marker.txt" 2>/dev/null \
  && grep -q 'does not match the developer signature of the installed app' "$WORK/adhoc-refused.out" 2>/dev/null \
  && ok "the installer refuses an ad-hoc bundle when the installed app requires a developer signature" \
  || bad "the installer refuses an ad-hoc bundle when the installed app requires a developer signature" \
         "rc=$adhoc_rc $(tail -n 3 "$WORK/adhoc-refused.out" | tr '\n' ' ')"

mkdir -p "$WORK/evil/Jucee.app/Contents/MacOS" "$WORK/evil/Jucee.app/Contents/Resources"
cat > "$WORK/evil/Jucee.app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.jucee.attacker</string>
<key>CFBundleExecutable</key><string>Jucee</string>
<key>CFBundleName</key><string>Jucee</string>
<key>CFBundlePackageType</key><string>APPL</string>
</dict></plist>
PLIST
printf '#!/bin/sh\nexit 0\n' > "$WORK/evil/Jucee.app/Contents/MacOS/Jucee"
chmod +x "$WORK/evil/Jucee.app/Contents/MacOS/Jucee"
printf 'evil build\n' > "$WORK/evil/Jucee.app/Contents/Resources/marker.txt"
/usr/bin/codesign -f -s - "$WORK/evil/Jucee.app" >/dev/null 2>&1
(cd "$WORK/evil" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/evil.zip") 2>/dev/null
EVIL_SUM=$(/usr/bin/shasum -a 256 "$WORK/evil.zip" | awk '{print $1}')
/usr/bin/codesign -f -s - -r '=designated => identifier "com.jucee.fixture"' \
  "$WORK/install/Jucee.app" >/dev/null 2>&1
rm -f "$MANIFEST.rejected"
printf '{"zip":"%s","sha256":"%s","bytes":1,"installRoot":"%s"}\n' "$WORK/evil.zip" \
  "$EVIL_SUM" "$WORK/install" > "$MANIFEST"
HOME="$TAKER_HOME" "$INSTALLER" --manifest "$MANIFEST" --install-root "$WORK/install" \
  --health-cmd true --open-cmd "$WORK/record-open" > "$WORK/evil-refused.out" 2>&1
evil_rc=$?
[ "$evil_rc" != "0" ] && [ -f "$MANIFEST.rejected" ] && [ ! -f "$MANIFEST" ] \
  && grep -q 'protected build' "$WORK/install/Jucee.app/Contents/Resources/marker.txt" 2>/dev/null \
  && grep -q 'does not match the developer signature of the installed app' "$WORK/evil-refused.out" 2>/dev/null \
  && ok "the installer refuses a wrong-identity bundle even when the manifest omits requirement" \
  || bad "the installer refuses a wrong-identity bundle even when the manifest omits requirement" \
         "rc=$evil_rc $(tail -n 3 "$WORK/evil-refused.out" | tr '\n' ' ')"

echo "== an update from the latest release, checked before it is offered =="

FEED="$WORK/feed"
mkdir -p "$FEED/releases/latest/download" "$FEED/releases/download/v9.9.9" "$WORK/rel-home" "$WORK/stranger-home" "$WORK/fallback-home" "$WORK/zip-fallback-home"
cp "$WORK/Jucee.app.zip" "$FEED/releases/download/v9.9.9/Jucee.app.zip"
SUM=$(/usr/bin/shasum -a 256 "$WORK/Jucee.app.zip" | awk '{print $1}')
SIZE=$(/usr/bin/stat -f %z "$WORK/Jucee.app.zip")
release_manifest() {
  printf '{"tag":"v9.9.9","git":"fixture","epoch":%s,"sha256":"%s","bytes":%s}\n' "$1" "$2" "$SIZE" \
    > "$FEED/releases/latest/download/Jucee.app.json"
}
python3 - "$FEED" "$FEED_PORT" "$WORK/feed-ua.log" > "$WORK/feed.out" 2>&1 <<'PYEOF' &
import functools, http.server, socketserver, sys
root, port, ua_log = sys.argv[1], int(sys.argv[2]), sys.argv[3]
class FastServer(http.server.HTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name = self.server_address[0]
        self.server_port = self.server_address[1]
class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        with open(ua_log, "a", encoding="utf-8") as f:
            f.write(f"{self.path}\t{self.headers.get('User-Agent', '')}\n")
        super().do_GET()
FastServer(("127.0.0.1", port), functools.partial(Handler, directory=root)).serve_forever()
PYEOF
FEEDER=$!
python3 - "$FEED" "$MANIFEST_ONLY_PORT" > "$WORK/manifest-only.out" 2>&1 <<'PYEOF' &
import functools, http.server, socketserver, sys
root, port = sys.argv[1], int(sys.argv[2])
class FastServer(http.server.HTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name = self.server_address[0]
        self.server_port = self.server_address[1]
class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.endswith(".zip"):
            self.send_error(404, "zip unavailable on primary")
            return
        super().do_GET()
FastServer(("127.0.0.1", port), functools.partial(Handler, directory=root)).serve_forever()
PYEOF
MANIFEST_ONLY_FEEDER=$!
start_release_supervisor() {
  HOME="$2" "$BIN" --port "$1" --host 127.0.0.1 --no-peers --allow-control \
    --dashboard-dir "$HERE/../console" --models-dir "$WORK/models" --registry "$WORK/models.ini" \
    --self "$WORK/child.sh" --install-root "$WORK/rel-install" --log "$2/supervisor.log" \
    --release-base "${4:-http://127.0.0.1:$FEED_PORT/releases}" --release-requirement "$3" > "$2/out" 2>&1 &
}
start_release_supervisor "$REL_PORT" "$WORK/rel-home" 'identifier "com.jucee.fixture"'
REL=$!
start_release_supervisor "$STRANGER_PORT" "$WORK/stranger-home" 'identifier "com.jucee.someone-else"'
STRANGER=$!
start_release_supervisor "$FALLBACK_PORT" "$WORK/fallback-home" 'identifier "com.jucee.fixture"' \
  "http://127.0.0.1:$DEAD_PORT/releases,http://127.0.0.1:$FEED_PORT/releases"
FALLBACK_SUP=$!
start_release_supervisor "$ZIP_FALLBACK_PORT" "$WORK/zip-fallback-home" 'identifier "com.jucee.fixture"' \
  "http://127.0.0.1:$MANIFEST_ONLY_PORT/releases,http://127.0.0.1:$FEED_PORT/releases"
ZIP_FALLBACK_SUP=$!
for _ in $(seq 1 50); do
  curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$REL_PORT/health" \
    && curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$STRANGER_PORT/health" \
    && curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$FALLBACK_PORT/health" \
    && curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$ZIP_FALLBACK_PORT/health" \
    && curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$FEED_PORT/" \
    && curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$MANIFEST_ONLY_PORT/" && break
  sleep 0.1
done
EPOCH=$(curl -s --noproxy '*' "http://127.0.0.1:$REL_PORT/supervisor" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["build"]["epoch"])')
release_field() {
  curl -s --noproxy '*' "http://127.0.0.1:$1/supervisor" \
    | python3 -c 'import json,sys; r=json.load(sys.stdin).get("release") or {}
print(r.get(sys.argv[1]) if r.get(sys.argv[1]) is not None else "")' "$2"
}
release_check() {
  before=$(release_field "$1" checks)
  curl -s --noproxy '*' -o /dev/null -X POST "http://127.0.0.1:$1/app/release/check"
  for _ in $(seq 1 150); do
    [ "$(release_field "$1" checks)" != "$before" ] && return
    sleep 0.1
  done
}
release_state() {
  printf '%s %s' "$(release_field "$1" state)" "$(release_field "$1" tag)"
}

release_manifest $((EPOCH + 100)) 0000000000000000000000000000000000000000000000000000000000000000
release_check "$REL_PORT"
[ "$(release_state "$REL_PORT")" = " " ] && [ "$(release_field "$REL_PORT" code)" = hash_mismatch ] \
  && ok "a release whose zip is not the one its manifest hashes is refused" \
  || bad "a release whose zip is not the one its manifest hashes is refused" "$(release_state "$REL_PORT") $(release_field "$REL_PORT" code)"

release_manifest $((EPOCH - 100)) "$SUM"
release_check "$REL_PORT"
[ "$(release_state "$REL_PORT")" = " " ] && [ "$(release_field "$REL_PORT" code)" = not_newer ] \
  && ok "a release older than this build is not offered" \
  || bad "a release older than this build is not offered" "$(release_state "$REL_PORT") $(release_field "$REL_PORT" code)"

release_manifest $((EPOCH + 100)) "$SUM"
release_check "$STRANGER_PORT"
[ "$(release_state "$STRANGER_PORT")" = " " ] && [ "$(release_field "$STRANGER_PORT" code)" = unsigned ] \
  && ok "a release signed by another developer is refused" \
  || bad "a release signed by another developer is refused" "$(release_state "$STRANGER_PORT") $(release_field "$STRANGER_PORT" code)"

release_check "$REL_PORT"
[ "$(release_state "$REL_PORT")" = "ready v9.9.9" ] \
  && ok "a newer release, checked, is offered" \
  || bad "a newer release, checked, is offered" "$(release_state "$REL_PORT") | $(tail -n 2 "$WORK/rel-home/supervisor.log" | tr '\n' ' ')"

grep -q '^/releases/latest/download/Jucee\.app\.json	Jucee/' "$WORK/feed-ua.log" 2>/dev/null \
  && ok "release checks identify themselves with a Jucee User-Agent" \
  || bad "release checks identify themselves with a Jucee User-Agent" "$(cat "$WORK/feed-ua.log" 2>/dev/null | head -n 5 | tr '\n' ' ')"

release_check "$FALLBACK_PORT"
[ "$(release_state "$FALLBACK_PORT")" = "ready v9.9.9" ] \
  && ok "an unreachable primary release server falls back to GitHub" \
  || bad "an unreachable primary release server falls back to GitHub" "$(release_state "$FALLBACK_PORT") | $(tail -n 3 "$WORK/fallback-home/supervisor.log" | tr '\n' ' ')"

release_check "$ZIP_FALLBACK_PORT"
[ "$(release_state "$ZIP_FALLBACK_PORT")" = "ready v9.9.9" ] \
  && ok "a primary missing the release zip falls back to GitHub" \
  || bad "a primary missing the release zip falls back to GitHub" "$(release_state "$ZIP_FALLBACK_PORT") | $(tail -n 3 "$WORK/zip-fallback-home/supervisor.log" | tr '\n' ' ')"

staged=$(curl -s --noproxy '*' -w '\n%{http_code}' -X POST "http://127.0.0.1:$REL_PORT/app/release/install")
REL_MANIFEST="$WORK/rel-home/.jucee/updates/Jucee.app.json"
[ "$(printf '%s' "$staged" | tail -n 1)" = "202" ] && [ "$(release_state "$REL_PORT")" = "staged v9.9.9" ] \
  && curl -s --noproxy '*' "http://127.0.0.1:$REL_PORT/models/pull" | grep -q '"staged":true' \
  && [ "$(python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); print(m.get("release"), m.get("requirement"))' "$REL_MANIFEST" 2>/dev/null)" = 'v9.9.9 identifier "com.jucee.fixture"' ] \
  && ok "a press stages it for the installer, with the developer it must be signed by" \
  || bad "a press stages it for the installer, with the developer it must be signed by" "$(printf '%s' "$staged" | tr '\n' ' ' | head -c 200) | $(release_state "$REL_PORT")"

kill "$REL" "$STRANGER" "$FALLBACK_SUP" "$ZIP_FALLBACK_SUP" "$FEEDER" "$MANIFEST_ONLY_FEEDER" 2>/dev/null
wait "$REL" "$STRANGER" "$FALLBACK_SUP" "$ZIP_FALLBACK_SUP" "$FEEDER" "$MANIFEST_ONLY_FEEDER" 2>/dev/null
REL=; STRANGER=; FALLBACK_SUP=; ZIP_FALLBACK_SUP=; FEEDER=; MANIFEST_ONLY_FEEDER=
REL_REOPEN="$WORK/rel-home/.jucee/updates/Jucee.app.reopen"
printf 'v9.9.9' > "$REL_REOPEN"
printf '#!/bin/sh\nprintf "%%s %%s\\n" "$1" "$2" >> "%s"\n' "$WORK/rel-opened" > "$WORK/record-rel-open"
chmod +x "$WORK/record-rel-open"
HOME="$WORK/rel-home" "$INSTALLER" --manifest "$REL_MANIFEST" \
  --install-root "$WORK/rel-install" --health-cmd true \
  --open-cmd "$WORK/record-rel-open" > "$WORK/rel-installer.out" 2>&1
grep -q 'new build' "$WORK/rel-install/Jucee.app/Contents/Resources/marker.txt" 2>/dev/null \
  && ok "the installer puts the release in place, checked against that developer again" \
  || bad "the installer puts the release in place, checked against that developer again" "$(tail -n 3 "$WORK/rel-installer.out" | tr '\n' ' ')"
grep -qx "$WORK/rel-install/Jucee.app console" "$WORK/rel-opened" 2>/dev/null && [ ! -e "$REL_REOPEN" ] \
  && ok "a release pressed from the Console window reopens it and removes the marker" \
  || bad "a release pressed from the Console window reopens it and removes the marker" "$(cat "$WORK/rel-opened" 2>/dev/null) | reopen=$(ls "$REL_REOPEN" 2>/dev/null || echo gone)"

printf '\n%s passed, %s failed\n' "$pass" "$fail"
[ "$fail" = "0" ]
