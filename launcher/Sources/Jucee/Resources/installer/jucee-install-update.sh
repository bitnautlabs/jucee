#!/bin/sh
set -u

WORK=
MANIFEST=
MANIFEST_OLD=
INSTALL_ROOT=/Applications
PID=
PORT=0
HEALTH_CMD=
OPEN_CMD=
PLIST=
LABEL=
LOG="$HOME/.jucee/update.log"
mkdir -p "$(dirname "$LOG")" 2>/dev/null

while [ $# -gt 0 ]; do
    case "$1" in
        --manifest) MANIFEST=$2; shift 2;;
        --manifest-old) MANIFEST_OLD=$2; shift 2;;
        --install-root) INSTALL_ROOT=$2; shift 2;;
        --pid) PID=$2; shift 2;;
        --port) PORT=$2; shift 2;;
        --health-cmd) HEALTH_CMD=$2; shift 2;;
        --open-cmd) OPEN_CMD=$2; shift 2;;
        --plist) PLIST=$2; shift 2;;
        --label) LABEL=$2; shift 2;;
        *) echo "unknown argument: $1" >&2; exit 2;;
    esac
done

trap 'rm -f "$PLIST" 2>/dev/null; rm -rf "$WORK" 2>/dev/null' EXIT

say() {
    printf '%s %s\n' "$(date '+%F %T')" "$1" >> "$LOG"
    echo "$1"
}

finish() {
    if [ -n "$PLIST" ]; then
        /bin/launchctl bootout "gui/$(id -u)" "$PLIST" >/dev/null 2>&1
    fi
}

plist_field() {
    /usr/bin/python3 -c 'import plistlib,sys; print(plistlib.load(open(sys.argv[1], "rb")).get(sys.argv[2], ""))' \
        "$1" "$2" 2>/dev/null
}

manifest_field() {
    /usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ""))' \
        "$1" "$2" 2>/dev/null
}

fail() {
    say "$1"
    finish
    exit 1
}

open_app() {
    if [ -n "$OPEN_CMD" ]; then
        /bin/sh -c "$OPEN_CMD \"\$1\"" sh "$1" >>"$LOG" 2>&1
    else
        /usr/bin/open -g -a "$1" --args --background 2>>"$LOG"
    fi
}

start_installed() {
    if [ ! -d "$INSTALL_ROOT/Jucee.app" ]; then
        say "there is no installed app to start at $INSTALL_ROOT/Jucee.app"
    elif open_app "$INSTALL_ROOT/Jucee.app"; then
        say "started the installed build again"
    else
        say "could not start the installed build; it may need opening by hand"
    fi
}

refuse() {
    say "$1"
    [ -f "$MANIFEST" ] && /bin/mv "$MANIFEST" "$MANIFEST.rejected" 2>/dev/null
    start_installed
    finish
    exit 1
}

i=0
while [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; do
    i=$((i + 1))
    [ "$i" -gt 300 ] && fail "the app (pid $PID) is still running; leaving the update staged"
    sleep 0.2
done

if [ ! -f "$MANIFEST" ]; then
    say "nothing staged; removing this agent"
    start_installed
    finish
    exit 0
fi

ZIP=$(manifest_field "$MANIFEST" zip)
WANT=$(manifest_field "$MANIFEST" sha256)
BUILD=$(manifest_field "$MANIFEST" build)
ROOT=$(manifest_field "$MANIFEST" installRoot)
[ -n "$ROOT" ] && INSTALL_ROOT=$ROOT
[ -f "$ZIP" ] || refuse "the staged archive is gone: $ZIP"

GOT=$(/usr/bin/shasum -a 256 "$ZIP" 2>/dev/null | /usr/bin/awk '{print $1}')
if [ -z "$GOT" ]; then
    refuse "the staged archive could not be read: $ZIP"
fi
if [ "$GOT" != "$WANT" ]; then
    refuse "refusing the staged build: $ZIP hashes to $GOT, not $WANT"
fi

WORK="$HOME/.jucee/updates/unpacking"
/bin/rm -rf "$WORK"
/bin/mkdir -p "$WORK"
if ! /usr/bin/ditto -x -k "$ZIP" "$WORK" 2>>"$LOG"; then
    refuse "the staged archive could not be unpacked"
fi
NEW="$WORK/Jucee.app"
[ -d "$NEW" ] || refuse "the staged archive does not contain Jucee.app"

if ! /usr/bin/python3 - "$NEW" <<'PY'
import os, sys
root = os.path.realpath(sys.argv[1])
for dirpath, dirnames, filenames in os.walk(root):
    for name in dirnames + filenames:
        p = os.path.join(dirpath, name)
        if os.path.islink(p):
            target = os.path.realpath(os.path.join(dirpath, os.readlink(p)))
            if target != root and not target.startswith(root + os.sep):
                print(p + " -> " + target)
                sys.exit(1)
sys.exit(0)
PY
then
    refuse "the staged build contains a link out of the bundle"
fi

if ! /usr/bin/codesign -v "$NEW" >/dev/null 2>&1; then
    refuse "refusing the staged build: its signature does not verify"
fi
REQUIREMENT=$(manifest_field "$MANIFEST" requirement)
if [ -n "$REQUIREMENT" ] && ! /usr/bin/codesign --verify --deep --strict -R "=$REQUIREMENT" "$NEW" >/dev/null 2>&1; then
    refuse "refusing the staged build: it is not signed by the developer its release names ($REQUIREMENT)"
fi
NAME=$(plist_field "$NEW/Contents/Info.plist" CFBundleExecutable)
if [ -z "$NAME" ] || [ ! -x "$NEW/Contents/MacOS/$NAME" ]; then
    refuse "the staged build has no executable to start"
fi
VERSION=$(plist_field "$NEW/Contents/Info.plist" CFBundleShortVersionString)

OLD="$INSTALL_ROOT/Jucee.app"
STAMP=$(date '+%Y%m%d%H%M%S')
KEPT="$INSTALL_ROOT/.Jucee.app.$STAMP"
for pid in $(/usr/bin/pgrep -f "$OLD/Contents/MacOS/" 2>/dev/null); do
    exe=$(/usr/bin/ps -o comm= -p "$pid" 2>/dev/null)
    [ "$exe" = "$OLD/Contents/MacOS/$NAME" ] && fail "the app (pid $pid) is still running; leaving the update staged"
done
if [ -d "$OLD" ]; then
    /bin/mv "$OLD" "$KEPT" || refuse "the installed app could not be moved aside"
fi
if ! /bin/mv "$NEW" "$OLD"; then
    [ -d "$KEPT" ] && /bin/mv "$KEPT" "$OLD"
    refuse "the staged build could not be put in place"
fi
say "installed $VERSION into $INSTALL_ROOT (previous build kept at $KEPT)"

if open_app "$OLD"; then
    say "started the new build"
else
    say "could not start the new build; it may need opening by hand"
fi

PORT_FILE="$HOME/.jucee/port"
if [ -z "$HEALTH_CMD" ] && [ -r "$PORT_FILE" ]; then
    stored=$(tr -dc '0-9' < "$PORT_FILE")
    [ -n "$stored" ] && [ "$stored" -gt 0 ] && PORT=$stored
fi

health() {
    if [ -n "$HEALTH_CMD" ]; then
        /bin/sh -c "$HEALTH_CMD" >/dev/null 2>&1
    elif [ "$PORT" -gt 0 ]; then
        /usr/bin/curl -s -m 1 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null || return 1
        if [ -n "$BUILD" ]; then
            /usr/bin/curl -s -m 1 "http://127.0.0.1:$PORT/supervisor" 2>/dev/null \
                | /usr/bin/grep -q "\"git\":\"$BUILD\"" || return 1
        fi
    else
        return 0
    fi
}

i=0
up=false
while [ "$i" -lt 60 ]; do
    if health; then up=true; break; fi
    sleep 0.5
    i=$((i + 1))
done

if [ "$up" = true ]; then
    say "the new build is serving; removing the previous one"
    /bin/rm -rf "$KEPT"
    /bin/rm -f "$ZIP" "$MANIFEST"
    /bin/rm -rf "$WORK"
    finish
    exit 0
fi

say "the new build did not answer; putting the previous one back"
for pid in $(/usr/bin/pgrep -f "$OLD/Contents/MacOS/" 2>/dev/null); do
    exe=$(/usr/bin/ps -o comm= -p "$pid" 2>/dev/null)
    [ "$exe" = "$OLD/Contents/MacOS/$NAME" ] && /bin/kill "$pid" 2>/dev/null
done
for pid in $(/usr/bin/pgrep -f "$OLD/Contents/Resources/" 2>/dev/null); do
    exe=$(/usr/bin/ps -o comm= -p "$pid" 2>/dev/null)
    case "$exe" in
        "$OLD"/Contents/Resources/supervisor/*|"$OLD"/Contents/Resources/ds4-server)
            /bin/kill "$pid" 2>/dev/null ;;
    esac
done
sleep 1
for pid in $(/usr/bin/pgrep -f "$OLD/Contents/Resources/" 2>/dev/null); do
    exe=$(/usr/bin/ps -o comm= -p "$pid" 2>/dev/null)
    case "$exe" in
        "$OLD"/Contents/Resources/supervisor/*|"$OLD"/Contents/Resources/ds4-server)
            /bin/kill -9 "$pid" 2>/dev/null ;;
    esac
done
sleep 1
/bin/rm -rf "$OLD"
if [ -d "$KEPT" ]; then
    /bin/mv "$KEPT" "$OLD"
    if open_app "$OLD"; then
        say "rolled back to the previous build and started it"
    else
        say "rolled back to the previous build; it may need opening by hand"
    fi
else
    say "there was no previous build to put back"
fi
/bin/mv "$MANIFEST" "$MANIFEST.rejected" 2>/dev/null
/bin/rm -f "$ZIP"
/bin/rm -rf "$WORK"
finish
exit 1
