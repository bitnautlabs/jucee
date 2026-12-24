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
OPEN_MODE=background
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

REOPEN=
[ -n "$MANIFEST" ] && REOPEN="${MANIFEST%.json}.reopen"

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
    /usr/libexec/PlistBuddy -c "Print :$2" "$1" 2>/dev/null
}

manifest_field() {
    _val=$(/usr/bin/plutil -extract "$2" raw -o - "$1" 2>/dev/null) || return 1
    printf '%s\n' "$_val"
}

fail() {
    say "$1"
    finish
    exit 1
}

open_app() {
    if [ -n "$OPEN_CMD" ]; then
        /bin/sh -c "$OPEN_CMD \"\$1\" \"\$2\"" sh "$1" "$OPEN_MODE" >>"$LOG" 2>&1
    elif [ "$OPEN_MODE" = console ]; then
        /usr/bin/open -a "$1" 2>>"$LOG"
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
    [ -n "$REOPEN" ] && /bin/rm -f "$REOPEN"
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
    [ -n "$REOPEN" ] && /bin/rm -f "$REOPEN"
    say "nothing staged; removing this agent"
    start_installed
    finish
    exit 0
fi

RELEASE=$(manifest_field "$MANIFEST" release)
if [ -n "$RELEASE" ] && [ -n "$REOPEN" ] && [ -f "$REOPEN" ] \
    && [ "$(/bin/cat "$REOPEN" 2>/dev/null)" = "$RELEASE" ]; then
    OPEN_MODE=console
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

ROOT_REAL=$(/bin/realpath "$NEW" 2>/dev/null) || refuse "the staged build could not be resolved"
BAD_LINK=$(/usr/bin/find "$ROOT_REAL" -type l -exec /bin/sh -c '
    root=$1; shift
    for p do
        t=$(/bin/realpath "$p" 2>/dev/null) || { printf "%s -> (unresolved)\n" "$p"; exit 0; }
        case "$t" in
            "$root"|"$root"/*) ;;
            *) printf "%s -> %s\n" "$p" "$t"; exit 0 ;;
        esac
    done
' sh "$ROOT_REAL" {} + 2>/dev/null)
if [ -n "$BAD_LINK" ]; then
    say "$BAD_LINK"
    refuse "the staged build contains a link out of the bundle"
fi

OLD="$INSTALL_ROOT/Jucee.app"
if ! /usr/bin/codesign --verify --deep --strict "$NEW" >/dev/null 2>&1; then
    refuse "refusing the staged build: its signature does not verify"
fi
INSTALLED_REQ=
if [ -d "$OLD" ]; then
    if OLD_SIGN_INFO=$(/usr/bin/codesign -dv "$OLD" 2>&1); then
        OLD_TEAM=$(printf '%s\n' "$OLD_SIGN_INFO" | /usr/bin/sed -n 's/^TeamIdentifier=//p' | /usr/bin/head -n 1)
        case "$OLD_TEAM" in
            ""|*[!A-Za-z0-9]*) OLD_TEAM= ;;
        esac
        if [ -n "$OLD_TEAM" ]; then
            INSTALLED_REQ="anchor apple generic and certificate leaf[subject.OU] = \"$OLD_TEAM\""
        else
            INSTALLED_REQ=$(/usr/bin/codesign -dr - "$OLD" 2>&1 | /usr/bin/sed -n 's/^designated => //p' | /usr/bin/head -n 1)
            if printf '%s\n' "$OLD_SIGN_INFO" | /usr/bin/grep -qx 'Signature=adhoc'; then
                case "$INSTALLED_REQ" in
                    *"cdhash "*) INSTALLED_REQ= ;;
                esac
            elif [ -z "$INSTALLED_REQ" ]; then
                refuse "refusing the staged build: could not determine the signing requirement of the installed app"
            fi
        fi
    fi
fi
REQUIREMENT=$(manifest_field "$MANIFEST" requirement)
if [ -n "$INSTALLED_REQ" ] && ! /usr/bin/codesign --verify --deep --strict -R "=$INSTALLED_REQ" "$NEW" >/dev/null 2>&1; then
    refuse "refusing the staged build: it does not match the developer signature of the installed app ($INSTALLED_REQ)"
fi
if [ -n "$REQUIREMENT" ] && ! /usr/bin/codesign --verify --deep --strict -R "=$REQUIREMENT" "$NEW" >/dev/null 2>&1; then
    refuse "refusing the staged build: it is not signed by the developer its manifest names ($REQUIREMENT)"
fi
NAME=$(plist_field "$NEW/Contents/Info.plist" CFBundleExecutable)
if [ -z "$NAME" ] || [ ! -x "$NEW/Contents/MacOS/$NAME" ]; then
    refuse "the staged build has no executable to start"
fi
VERSION=$(plist_field "$NEW/Contents/Info.plist" CFBundleShortVersionString)

STAMP=$(date '+%Y%m%d%H%M%S')
KEPT="$INSTALL_ROOT/.Jucee.app.$STAMP"
for pid in $(/usr/bin/pgrep -f "$OLD/Contents/MacOS/" 2>/dev/null); do
    exe=$(/bin/ps -o comm= -p "$pid" 2>/dev/null)
    [ "$exe" = "$OLD/Contents/MacOS/$NAME" ] && fail "the app (pid $pid) is still running; leaving the update staged"
done
[ -n "$REOPEN" ] && /bin/rm -f "$REOPEN"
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
    exe=$(/bin/ps -o comm= -p "$pid" 2>/dev/null)
    [ "$exe" = "$OLD/Contents/MacOS/$NAME" ] && /bin/kill "$pid" 2>/dev/null
done
for pid in $(/usr/bin/pgrep -f "$OLD/Contents/Resources/" 2>/dev/null); do
    exe=$(/bin/ps -o comm= -p "$pid" 2>/dev/null)
    case "$exe" in
        "$OLD"/Contents/Resources/supervisor/*|"$OLD"/Contents/Resources/jucee-engine|"$OLD"/Contents/Resources/ds4-server)
            /bin/kill "$pid" 2>/dev/null ;;
    esac
done
sleep 1
for pid in $(/usr/bin/pgrep -f "$OLD/Contents/Resources/" 2>/dev/null); do
    exe=$(/bin/ps -o comm= -p "$pid" 2>/dev/null)
    case "$exe" in
        "$OLD"/Contents/Resources/supervisor/*|"$OLD"/Contents/Resources/jucee-engine|"$OLD"/Contents/Resources/ds4-server)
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
