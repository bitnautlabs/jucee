#!/bin/sh
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
SRC=""
CHECK=""
LOCAL=""
for arg in "$@"; do
  case "$arg" in
    --check) CHECK=1 ;;
    --local) LOCAL=1 ;;
    *) SRC="$arg" ;;
  esac
done
if [ -n "$SRC" ]; then
  :
elif [ "$LOCAL" = "1" ] && [ -d "$HERE/../Jucee.app" ]; then
  SRC="$HERE/../Jucee.app"
else
  SRC="$HERE/../Jucee.dmg"
fi
jucee_port() {
  if [ -r "$HOME/.jucee/port" ]; then tr -dc '0-9' < "$HOME/.jucee/port"
  elif [ -f "$HOME/.jucee/models.ini" ] || [ -f "$HOME/.ds4/models.ini" ]; then echo 8000
  else echo 47291; fi
}
PORT=${PORT:-$(jucee_port)}
SUP_URL=${SUP_URL:-http://127.0.0.1:$PORT}

if [ -d "$SRC" ]; then
  [ -f "$SRC/Contents/Info.plist" ] || { echo "not an app bundle: $SRC"; exit 1; }
else
  [ -f "$SRC" ] || { echo "no DMG at $SRC — run make -C launcher dmg (or make -C launcher app with --local) first"; exit 1; }
fi

read_held() {
  instance=$(curl -s -m 3 "$SUP_URL/instance" 2>/dev/null || true)
  state=""
  held=""
  if [ -n "$instance" ]; then
    said=$(printf '%s' "$instance" | python3 -c '
import json, sys
try: d = json.load(sys.stdin)
except Exception: sys.exit(0)
state = str(d.get("state") or "")
held = str(d.get("installHeldBy") or "")
answers = d.get("answersInFlight")
if not held and state not in ("", "off", "failed"):
    held = "a model is loaded"
elif not held and isinstance(answers, int) and answers != 0:
    held = "an answer is in flight through this machine"
print(state)
print(held)' 2>/dev/null)
    state=$(printf '%s\n' "$said" | sed -n '1p')
    held=$(printf '%s\n' "$said" | sed -n '2p')
  fi
}
read_held

updates="${DS4_UPDATES:-$HOME/.jucee/updates}"
staged=""
if [ -f "$updates/Jucee.app.json" ]; then staged="$updates/Jucee.app.json"; fi

if [ "$CHECK" = "1" ]; then
  if [ -n "$staged" ]; then echo "a build is staged: the app installs it by itself once nothing holds this machine";
  elif [ -n "$held" ]; then echo "this machine is held: $held; installing would cut it";
  else echo "nothing holds this machine: safe to install"; fi
  exit 0
fi

if [ -n "$staged" ] && [ "${FORCE:-}" != "1" ]; then
  echo "a build is already staged ($staged): the app installs it by itself once"
  echo "nothing is loaded. Nothing to hand-install over it."
  echo "FORCE=1 drops the staged build and installs this DMG instead."
  exit 1
fi

if [ -n "$staged" ]; then
  mv "$staged" "$staged.cancelled"
  if [ -f "$updates/Jucee.app.zip" ]; then mv "$updates/Jucee.app.zip" "$updates/Jucee.app.zip.cancelled"; fi
  echo "dropped the staged build; installing this DMG instead"
fi

if [ "$held" = "an answer is in flight through this machine" ] && [ "${FORCE:-}" != "1" ]; then
  printf 'an answer is in flight through this machine; waiting for it to end'
  answer_polls=0
  while [ "$held" = "an answer is in flight through this machine" ]; do
    if [ "$answer_polls" -ge 600 ]; then
      echo
      echo "an answer has been in flight for over 30 minutes; nothing was installed. FORCE=1 installs anyway." >&2
      exit 1
    fi
    answer_polls=$((answer_polls + 1))
    printf '.'
    sleep 3
    read_held
  done
  echo ' done'
fi

if [ -n "$held" ] && [ "${FORCE:-}" != "1" ]; then
  echo "this machine is held: $held. Installing would cut it."
  echo "Let it finish, then run this again. FORCE=1 installs anyway."
  exit 1
fi

echo "installing $(basename "$SRC") into /Applications (this machine's model is ${state:-unknown}${LOCAL:+, local only})"
MOUNT=""
cleanup() {
  if [ -n "$MOUNT" ]; then
    hdiutil detach "$MOUNT" -quiet 2>/dev/null || true
    rmdir "$MOUNT" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM
INCOMING=/Applications/.Jucee.app.new
rm -rf "$INCOMING"
if [ -d "$SRC" ]; then
  cp -R "$SRC" "$INCOMING"
else
  MOUNT=$(mktemp -d)
  hdiutil attach "$SRC" -nobrowse -mountpoint "$MOUNT" -quiet
  cp -R "$MOUNT/Jucee.app" "$INCOMING"
fi
if [ "$LOCAL" = "1" ]; then
  rm -rf "$INCOMING/Contents/Resources/app"
  codesign -f -s - "$INCOMING" >/dev/null
fi
codesign -v "$INCOMING" || { rm -rf "$INCOMING"; echo "the copied app did not verify; nothing was replaced" >&2; exit 1; }
osascript -e 'quit app "Jucee"' >/dev/null 2>&1 || true
quit_waited=0
while curl -s -m 2 -o /dev/null "$SUP_URL/health" 2>/dev/null; do
  quit_waited=$((quit_waited + 1))
  if [ "$quit_waited" -ge 30 ]; then
    rm -rf "$INCOMING"
    echo "the supervisor still answers $SUP_URL/health 30 s after the app was told to quit, so it outlived the app or was started without it; nothing was replaced. Stop that supervisor, then run this again." >&2
    exit 1
  fi
  sleep 1
done
sleep 2
rm -rf /Applications/Jucee.app
mv "$INCOMING" /Applications/Jucee.app
if [ -n "${JW_LANE:-}" ]; then
  open -g /Applications/Jucee.app --args --background
else
  open /Applications/Jucee.app
fi
waited=0
while [ "$waited" -lt 90 ]; do
  if curl -s -m 2 -o /dev/null -w '%{http_code}' "$SUP_URL/health" 2>/dev/null | grep -qx 200; then break; fi
  waited=$((waited + 1))
  sleep 1
done
if [ "$waited" -ge 90 ]; then
  echo "the app started but its supervisor has not answered $SUP_URL/health in 90 s" >&2
  exit 1
fi
echo "the supervisor answers on port $PORT ${waited}s after the app started"
ver=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' /Applications/Jucee.app/Contents/Info.plist)
if [ "$LOCAL" = "1" ]; then
  app_bundle=$(curl -s -m 3 "$SUP_URL/supervisor" 2>/dev/null | python3 -c 'import json,sys
try: d=json.load(sys.stdin)
except Exception: sys.exit(0)
b=d.get("build") or {}
print("true" if (d.get("appBundle") is True or b.get("appBundle") is True) else "false")' 2>/dev/null)
  if [ "$app_bundle" != "false" ]; then
    echo "FAIL --local install still advertises appBundle=$app_bundle; peers could pull it" >&2
    exit 1
  fi
  if [ -n "${JW_LANE:-}" ]; then
    curl -s -m 3 -X PUT -H 'Content-Type: application/json' -d '{"seconds":21600}' "$SUP_URL/update/hold" >/dev/null 2>&1 || true
  fi
  echo "installed and started (local only, appBundle=false): $ver"
else
  echo "installed and started: $ver"
fi
