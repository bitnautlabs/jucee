#!/bin/sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
SCRIPT="$HERE/../Sources/Jucee/Resources/installer/jucee-install-update.sh"
[ -x "$SCRIPT" ] || { echo "no installer script at $SCRIPT" >&2; exit 1; }

plist_field() {
    /usr/bin/python3 -c 'import plistlib,sys; print(plistlib.load(open(sys.argv[1], "rb")).get(sys.argv[2], ""))' \
        "$1" "$2" 2>/dev/null
}

pass=0
fail=0
ok()  { printf '  ok    %s\n' "$1"; pass=$((pass + 1)); }
bad() {
    printf '  FAIL  %s  %s\n' "$1" "${2:-}"
    [ -f "$WORK/.jucee/update.log" ] && /usr/bin/tail -n 3 "$WORK/.jucee/update.log" | /usr/bin/sed 's/^/    log: /'
    fail=$((fail + 1))
}

WORK=$(mktemp -d "${TMPDIR:-/tmp}/ds4-update-seam.XXXXXX") || exit 1
trap 'rm -rf "$WORK"' EXIT

DUMMY_BIN="$WORK/dummy-bin"
cat > "$WORK/dummy-bin.c" <<'EOF'
#include <stdlib.h>
#include <unistd.h>
int main(int argc, char **argv) {
    if (argc > 1) {
        int secs = atoi(argv[1]);
        if (secs > 0) sleep((unsigned)secs);
    }
    return 0;
}
EOF
/usr/bin/cc -O2 -o "$DUMMY_BIN" "$WORK/dummy-bin.c" || { echo "could not build dummy binary" >&2; exit 1; }

make_app() {
    dir=$1; version=$2; marker=$3
    mkdir -p "$dir/Contents/MacOS"
    cat > "$dir/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>Jucee</string>
<key>CFBundleIdentifier</key><string>com.ds4.launcher</string>
<key>CFBundleShortVersionString</key><string>$version</string>
</dict></plist>
EOF
    /bin/cp "$DUMMY_BIN" "$dir/Contents/MacOS/Jucee"
    chmod +x "$dir/Contents/MacOS/Jucee"
    /usr/bin/codesign -f -s - "$dir/Contents/MacOS/Jucee" >/dev/null 2>&1
    /usr/bin/codesign -f -s - "$dir" >/dev/null 2>&1
}

install_root="$WORK/Applications"
mkdir -p "$install_root"
make_app "$install_root/Jucee.app" "1.0-old" "$WORK/old-ran"
make_app "$WORK/new/Jucee.app" "2.0-new" "$WORK/new-ran"
( cd "$WORK/new" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/Jucee.app.zip" )
sha=$(/usr/bin/shasum -a 256 "$WORK/Jucee.app.zip" | /usr/bin/awk '{print $1}')

manifest() {
    cat > "$1" <<EOF
{"zip": "$WORK/Jucee.app.zip", "sha256": "$2", "bytes": 1, "stagedAt": 0,
 "installRoot": "$install_root"}
EOF
}

echo "== a verified archive is installed =="
manifest "$WORK/Jucee.app.json" "$sha"
HOME="$WORK" "$SCRIPT" --manifest "$WORK/Jucee.app.json" \
    --install-root "$install_root" --health-cmd true >/dev/null 2>&1
[ ! -e "$WORK/Jucee.app.zip" ] && [ ! -e "$WORK/Jucee.app.json" ] \
    && ok "and the staged archive is cleared away" \
    || bad "and the staged archive is cleared away" "$(ls "$WORK" | tr '\n' ' ')"

echo "== bytes that do not match the manifest are refused =="
rm -rf "$install_root"; mkdir -p "$install_root"
make_app "$install_root/Jucee.app" "3.0-here" "$WORK/here-ran"
( cd "$WORK/new" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/Jucee.app.zip" )
manifest "$WORK/Jucee.app.json" "0000000000000000000000000000000000000000000000000000000000000000"
HOME="$WORK" "$SCRIPT" --manifest "$WORK/Jucee.app.json" \
    --install-root "$install_root" --health-cmd true >/dev/null 2>&1
[ "$(plist_field "$install_root/Jucee.app/Contents/Info.plist" CFBundleShortVersionString)" = "3.0-here" ] \
    && ok "the installed app is left exactly as it was" \
    || bad "the installed app is left exactly as it was" "$(ls "$install_root")"
[ -f "$WORK/Jucee.app.json.rejected" ] \
    && ok "and it is set aside so it is not tried again" \
    || bad "and it is set aside so it is not tried again" "$(ls "$WORK" | tr '\n' ' ')"

echo "== a build that does not come up is rolled back =="
rm -rf "$install_root"; mkdir -p "$install_root"
make_app "$install_root/Jucee.app" "4.0-good" "$WORK/good-ran"
( cd "$WORK/new" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/Jucee.app.zip" )
sha=$(/usr/bin/shasum -a 256 "$WORK/Jucee.app.zip" | /usr/bin/awk '{print $1}')
manifest "$WORK/Jucee.app.json" "$sha"
/bin/sh -c "sleep 300 # $install_root/Jucee.app/Contents/MacOS/" &
DECOY_PID=$!
sleep 0.3
HOME="$WORK" "$SCRIPT" --manifest "$WORK/Jucee.app.json" \
    --install-root "$install_root" --health-cmd false >/dev/null 2>&1
kill -0 "$DECOY_PID" 2>/dev/null \
    && ok "a process that only mentions the path is left alone" \
    || bad "a process that only mentions the path is left alone" "the decoy was killed"
kill "$DECOY_PID" 2>/dev/null
[ "$(plist_field "$install_root/Jucee.app/Contents/Info.plist" CFBundleShortVersionString)" = "4.0-good" ] \
    && ok "the previous build is back in place" \
    || bad "the previous build is back in place" "$(ls "$install_root")"
[ -f "$WORK/Jucee.app.json.rejected" ] \
    && ok "and the same build will not be tried again" \
    || bad "and the same build will not be tried again" "$(ls "$WORK" | tr '\n' ' ')"

running_app() {
    make_app "$1" "$2" "$3"
}

echo "== an app still running from the install root keeps the update staged =="
rm -rf "$install_root"; mkdir -p "$install_root"
running_app "$install_root/Jucee.app" "11.0-running" "$WORK/running-ran"
make_app "$WORK/new/Jucee.app" "12.0-next" "$WORK/next2-ran"
( cd "$WORK/new" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/Jucee.app.zip" )
sha=$(/usr/bin/shasum -a 256 "$WORK/Jucee.app.zip" | /usr/bin/awk '{print $1}')
manifest "$WORK/Jucee.app.json" "$sha"
"$install_root/Jucee.app/Contents/MacOS/Jucee" 300 &
RUNNING_PID=$!
sleep 0.3
HOME="$WORK" "$SCRIPT" --manifest "$WORK/Jucee.app.json" \
    --install-root "$install_root" --health-cmd true --open-cmd true >/dev/null 2>&1
[ "$(plist_field "$install_root/Jucee.app/Contents/Info.plist" CFBundleShortVersionString)" = "11.0-running" ] \
    && ok "the running app's build stays installed" \
    || bad "the running app's build stays installed" "$(ls "$install_root")"
[ -e "$WORK/Jucee.app.zip" ] && [ -e "$WORK/Jucee.app.json" ] \
    && ok "and the update stays staged for when it quits" \
    || bad "and the update stays staged for when it quits" "$(ls "$WORK" | tr '\n' ' ')"
kill -0 "$RUNNING_PID" 2>/dev/null \
    && ok "and the running app is not stopped" \
    || bad "and the running app is not stopped" "pid $RUNNING_PID is gone"
kill "$RUNNING_PID" 2>/dev/null

echo "== a build that does not come up has the copy it started stopped =="
rm -rf "$install_root"; mkdir -p "$install_root"
make_app "$install_root/Jucee.app" "13.0-good" "$WORK/good2-ran"
running_app "$WORK/new/Jucee.app" "14.0-silent" "$WORK/silent-ran"
( cd "$WORK/new" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/Jucee.app.zip" )
sha=$(/usr/bin/shasum -a 256 "$WORK/Jucee.app.zip" | /usr/bin/awk '{print $1}')
manifest "$WORK/Jucee.app.json" "$sha"
started="$WORK/started.pids"
: > "$started"
HOME="$WORK" "$SCRIPT" --manifest "$WORK/Jucee.app.json" --install-root "$install_root" --health-cmd false \
    --open-cmd "start() { \"\$1/Contents/MacOS/Jucee\" 300 & echo \$! >> '$started'; }; start" >/dev/null 2>&1
SILENT_PID=$(/usr/bin/head -1 "$started")
[ -n "$SILENT_PID" ] && ! kill -0 "$SILENT_PID" 2>/dev/null \
    && ok "the build that did not answer is stopped" \
    || bad "the build that did not answer is stopped" "pid ${SILENT_PID:-none} still running"
[ "$(plist_field "$install_root/Jucee.app/Contents/Info.plist" CFBundleShortVersionString)" = "13.0-good" ] \
    && ok "and the previous build is back in place" \
    || bad "and the previous build is back in place" "$(ls "$install_root")"
while read -r pid; do kill "$pid" 2>/dev/null; done < "$started"

echo "== a bundle whose seal does not verify is refused, not repaired =="
rm -rf "$install_root"; mkdir -p "$install_root"
make_app "$install_root/Jucee.app" "7.0-here" "$WORK/here3-ran"
make_app "$WORK/tampered/Jucee.app" "8.0-tampered" "$WORK/tampered-ran"
printf 'echo tampered\n' >> "$WORK/tampered/Jucee.app/Contents/MacOS/Jucee"
( cd "$WORK/tampered" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/tampered.zip" )
mv "$WORK/tampered.zip" "$WORK/Jucee.app.zip"
sha=$(/usr/bin/shasum -a 256 "$WORK/Jucee.app.zip" | /usr/bin/awk '{print $1}')
manifest "$WORK/Jucee.app.json" "$sha"
HOME="$WORK" "$SCRIPT" --manifest "$WORK/Jucee.app.json" \
    --install-root "$install_root" --health-cmd true >/dev/null 2>&1
[ "$(plist_field "$install_root/Jucee.app/Contents/Info.plist" CFBundleShortVersionString)" = "7.0-here" ] \
    && ok "a tampered build is refused" \
    || bad "a tampered build is refused" "$(ls "$install_root")"
[ -f "$WORK/Jucee.app.json.rejected" ] \
    && ok "and it is set aside so it is not tried again" \
    || bad "and it is set aside so it is not tried again" "$(ls "$WORK" | tr '\n' ' ')"

echo "== a link out of the bundle is refused =="
rm -rf "$install_root"; mkdir -p "$install_root"
make_app "$install_root/Jucee.app" "9.0-here" "$WORK/here4-ran"
make_app "$WORK/linked/Jucee.app" "10.0-linked" "$WORK/linked-ran"
mkdir -p "$WORK/linked/Jucee.app/Contents/Resources"
ln -s /etc/passwd "$WORK/linked/Jucee.app/Contents/Resources/escape"
/usr/bin/codesign -f -s - "$WORK/linked/Jucee.app" >/dev/null 2>&1
( cd "$WORK/linked" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/linked.zip" )
mv "$WORK/linked.zip" "$WORK/Jucee.app.zip"
sha=$(/usr/bin/shasum -a 256 "$WORK/Jucee.app.zip" | /usr/bin/awk '{print $1}')
manifest "$WORK/Jucee.app.json" "$sha"
HOME="$WORK" "$SCRIPT" --manifest "$WORK/Jucee.app.json" \
    --install-root "$install_root" --health-cmd true >/dev/null 2>&1
[ "$(plist_field "$install_root/Jucee.app/Contents/Info.plist" CFBundleShortVersionString)" = "9.0-here" ] \
    && ok "a build with a link out of it is refused" \
    || bad "a build with a link out of it is refused" "$(ls "$install_root")"

echo "== the archive this build makes is one that machine will install =="
recipe=$(/usr/bin/awk '/^app:/{f=1; print; next} f&&/^[^ \t#]/{exit} f' "$HERE/../Makefile")
first_sign=$(printf '%s\n' "$recipe" | /usr/bin/grep -nE 'codesign|[$][(]CODESIGN[)]' | /usr/bin/head -1 | /usr/bin/cut -d: -f1)
zip_line=$(printf '%s\n' "$recipe" | /usr/bin/grep -n 'ditto -c -k' | /usr/bin/head -1 | /usr/bin/cut -d: -f1)
last_sign=$(printf '%s\n' "$recipe" | /usr/bin/grep -nE 'codesign|[$][(]CODESIGN[)]' | /usr/bin/tail -1 | /usr/bin/cut -d: -f1)
[ -n "$first_sign" ] && [ -n "$zip_line" ] && [ "$first_sign" -lt "$zip_line" ] \
    && ok "the bundle is sealed before it is archived" \
    || bad "the bundle is sealed before it is archived" "sign=$first_sign zip=$zip_line"
[ -n "$last_sign" ] && [ "$last_sign" -gt "$zip_line" ] \
    && ok "and sealed again once the archive is inside it" \
    || bad "and sealed again once the archive is inside it" "sign=$last_sign zip=$zip_line"
if [ -f "$HERE/../Jucee.app/Contents/Resources/app/Jucee.app.zip" ]; then
    UNPACKED=$(mktemp -d "$WORK/seal.XXXXXX")
    if /usr/bin/ditto -x -k "$HERE/../Jucee.app/Contents/Resources/app/Jucee.app.zip" "$UNPACKED" 2>/dev/null \
        && /usr/bin/codesign -v "$UNPACKED/Jucee.app" >/dev/null 2>&1; then
        ok "and the archive on disk verifies once unpacked"
    else
        bad "and the archive on disk verifies once unpacked" "$(/usr/bin/codesign -v "$UNPACKED/Jucee.app" 2>&1 | /usr/bin/head -1)"
    fi
    /bin/rm -rf "$UNPACKED"
fi

echo "== the agent takes its own file with it =="
rm -rf "$install_root"; mkdir -p "$install_root"
make_app "$install_root/Jucee.app" "5.0-here" "$WORK/here2-ran"
make_app "$WORK/new/Jucee.app" "6.0-next" "$WORK/next-ran"
( cd "$WORK/new" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/Jucee.app.zip" )
sha=$(/usr/bin/shasum -a 256 "$WORK/Jucee.app.zip" | /usr/bin/awk '{print $1}')
manifest "$WORK/Jucee.app.json" "$sha"
plist="$WORK/Library/LaunchAgents/com.ds4.launcher.update.plist"
mkdir -p "$(dirname "$plist")"; : > "$plist"
HOME="$WORK" "$SCRIPT" --manifest "$WORK/Jucee.app.json" \
    --install-root "$install_root" --health-cmd true --plist "$plist" >/dev/null 2>&1
[ ! -e "$plist" ] && ok "the agent's own file is removed after installing" \
    || bad "the agent's own file is removed after installing" "$(ls "$(dirname "$plist")")"
: > "$plist"
HOME="$WORK" "$SCRIPT" --manifest "$WORK/nothing-staged.json" \
    --install-root "$install_root" --health-cmd true --plist "$plist" >/dev/null 2>&1
[ ! -e "$plist" ] && ok "and one that runs with nothing staged removes itself too" \
    || bad "and one that runs with nothing staged removes itself too" "$(ls "$(dirname "$plist")")"

manifest_release() {
    cat > "$1" <<EOF
{"zip": "$WORK/Jucee.app.zip", "sha256": "$2", "bytes": 1, "stagedAt": 0,
 "installRoot": "$install_root", "release": "$3"}
EOF
}

echo "== a press from the Console window reopens it; other installs stay in the background =="
mode_log="$WORK/open.modes"
record_mode="rec() { printf '%s\n' \"\$2\" >> '$mode_log'; }; rec"
reopen="$WORK/Jucee.app.reopen"

rm -rf "$install_root"; mkdir -p "$install_root"
make_app "$install_root/Jucee.app" "15.0-old" "$WORK/old15-ran"
make_app "$WORK/new/Jucee.app" "16.0-new" "$WORK/new16-ran"
( cd "$WORK/new" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/Jucee.app.zip" )
sha=$(/usr/bin/shasum -a 256 "$WORK/Jucee.app.zip" | /usr/bin/awk '{print $1}')
manifest_release "$WORK/Jucee.app.json" "$sha" "v1.4.0"
printf 'v1.4.0' > "$reopen"
: > "$mode_log"
HOME="$WORK" "$SCRIPT" --manifest "$WORK/Jucee.app.json" \
    --install-root "$install_root" --health-cmd true --open-cmd "$record_mode" >/dev/null 2>&1
[ "$(cat "$mode_log")" = "console" ] && [ ! -e "$reopen" ] \
    && ok "a matching reopen marker opens the Console window and clears the marker" \
    || bad "a matching reopen marker opens the Console window and clears the marker" "mode=$(cat "$mode_log") reopen=$(ls "$reopen" 2>/dev/null || echo gone)"

rm -rf "$install_root"; mkdir -p "$install_root"
make_app "$install_root/Jucee.app" "15.0-old" "$WORK/old15-ran"
( cd "$WORK/new" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/Jucee.app.zip" )
sha=$(/usr/bin/shasum -a 256 "$WORK/Jucee.app.zip" | /usr/bin/awk '{print $1}')
manifest_release "$WORK/Jucee.app.json" "$sha" "v1.4.0"
rm -f "$reopen"
: > "$mode_log"
HOME="$WORK" "$SCRIPT" --manifest "$WORK/Jucee.app.json" \
    --install-root "$install_root" --health-cmd true --open-cmd "$record_mode" >/dev/null 2>&1
[ "$(cat "$mode_log")" = "background" ] \
    && ok "with no marker a release install stays in the background" \
    || bad "with no marker a release install stays in the background" "mode=$(cat "$mode_log")"

rm -rf "$install_root"; mkdir -p "$install_root"
make_app "$install_root/Jucee.app" "15.0-old" "$WORK/old15-ran"
( cd "$WORK/new" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/Jucee.app.zip" )
sha=$(/usr/bin/shasum -a 256 "$WORK/Jucee.app.zip" | /usr/bin/awk '{print $1}')
manifest_release "$WORK/Jucee.app.json" "$sha" "v1.4.0"
printf 'v1.3.0' > "$reopen"
: > "$mode_log"
HOME="$WORK" "$SCRIPT" --manifest "$WORK/Jucee.app.json" \
    --install-root "$install_root" --health-cmd true --open-cmd "$record_mode" >/dev/null 2>&1
[ "$(cat "$mode_log")" = "background" ] && [ ! -e "$reopen" ] \
    && ok "a marker for an older release stays in the background and is removed" \
    || bad "a marker for an older release stays in the background and is removed" "mode=$(cat "$mode_log") reopen=$(ls "$reopen" 2>/dev/null || echo gone)"

rm -rf "$install_root"; mkdir -p "$install_root"
make_app "$install_root/Jucee.app" "15.0-old" "$WORK/old15-ran"
( cd "$WORK/new" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/Jucee.app.zip" )
sha=$(/usr/bin/shasum -a 256 "$WORK/Jucee.app.zip" | /usr/bin/awk '{print $1}')
manifest "$WORK/Jucee.app.json" "$sha"
printf 'v1.4.0' > "$reopen"
: > "$mode_log"
HOME="$WORK" "$SCRIPT" --manifest "$WORK/Jucee.app.json" \
    --install-root "$install_root" --health-cmd true --open-cmd "$record_mode" >/dev/null 2>&1
[ "$(cat "$mode_log")" = "background" ] && [ ! -e "$reopen" ] \
    && ok "a peer manifest without a release stays in the background and clears any stale marker" \
    || bad "a peer manifest without a release stays in the background and clears any stale marker" "mode=$(cat "$mode_log") reopen=$(ls "$reopen" 2>/dev/null || echo gone)"

rm -rf "$install_root"; mkdir -p "$install_root"
make_app "$install_root/Jucee.app" "15.0-old" "$WORK/old15-ran"
( cd "$WORK/new" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/Jucee.app.zip" )
manifest_release "$WORK/Jucee.app.json" "0000000000000000000000000000000000000000000000000000000000000000" "v1.4.0"
printf 'v1.4.0' > "$reopen"
: > "$mode_log"
HOME="$WORK" "$SCRIPT" --manifest "$WORK/Jucee.app.json" \
    --install-root "$install_root" --health-cmd true --open-cmd "$record_mode" >/dev/null 2>&1
[ "$(cat "$mode_log")" = "console" ] && [ ! -e "$reopen" ] \
    && ok "a refused release with a matching marker still reopens the Console and clears the marker" \
    || bad "a refused release with a matching marker still reopens the Console and clears the marker" "mode=$(cat "$mode_log") reopen=$(ls "$reopen" 2>/dev/null || echo gone)"

rm -rf "$install_root"; mkdir -p "$install_root"
make_app "$install_root/Jucee.app" "15.0-old" "$WORK/old15-ran"
( cd "$WORK/new" && /usr/bin/ditto -c -k --keepParent Jucee.app "$WORK/Jucee.app.zip" )
sha=$(/usr/bin/shasum -a 256 "$WORK/Jucee.app.zip" | /usr/bin/awk '{print $1}')
manifest_release "$WORK/Jucee.app.json" "$sha" "v1.4.0"
printf 'v1.4.0' > "$reopen"
: > "$mode_log"
HOME="$WORK" "$SCRIPT" --manifest "$WORK/Jucee.app.json" \
    --install-root "$install_root" --health-cmd false --open-cmd "$record_mode" >/dev/null 2>&1
[ "$(tr '\n' ',' < "$mode_log")" = "console,console," ] && [ ! -e "$reopen" ] \
    && ok "a rolled-back release with a matching marker reopens the Console and clears the marker" \
    || bad "a rolled-back release with a matching marker reopens the Console and clears the marker" "modes=$(tr '\n' ',' < "$mode_log") reopen=$(ls "$reopen" 2>/dev/null || echo gone)"

printf 'v1.4.0' > "$WORK/nothing-staged.reopen"
: > "$mode_log"
HOME="$WORK" "$SCRIPT" --manifest "$WORK/nothing-staged.json" \
    --install-root "$install_root" --health-cmd true --open-cmd "$record_mode" >/dev/null 2>&1
[ "$(cat "$mode_log")" = "background" ] && [ ! -e "$WORK/nothing-staged.reopen" ] \
    && ok "with nothing staged a stale marker is removed and the app opens in the background" \
    || bad "with nothing staged a stale marker is removed and the app opens in the background" "mode=$(cat "$mode_log") reopen=$(ls "$WORK/nothing-staged.reopen" 2>/dev/null || echo gone)"

printf '\n%d passed, %d failed\n' "$pass" "$fail"
[ "$fail" = 0 ]
