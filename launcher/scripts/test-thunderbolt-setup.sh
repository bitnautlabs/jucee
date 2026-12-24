#!/bin/bash
set -eu

SCRIPT="$(cd "$(dirname "$0")/.." && pwd)/Sources/Jucee/Resources/installer/jucee-thunderbolt-setup.sh"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

BIN="$TMP/bin"
STATE="$TMP/state"
SUPPORT="$TMP/Application Support/Jucee"
APPS="$TMP/Applications"
PLIST="$TMP/com.jucee.thunderbolt.plist"
LOG="$TMP/com.jucee.thunderbolt.log"
PREFS="$TMP/preferences.plist"
mkdir -p "$BIN" "$STATE" "$APPS/Jucee.app/Contents/Resources/supervisor"
touch "$APPS/Jucee.app/Contents/Resources/supervisor/jucee-supervisor"
touch "$APPS/Jucee.app/Contents/Resources/jucee-engine"
touch "$APPS/Jucee.app/Contents/Resources/ds4"

cat > "$BIN/networksetup" <<'MOCK'
#!/bin/bash
STATE="${MOCK_STATE:?}"
echo "$*" >> "$STATE/networksetup.log"
case "${1:-}" in
  -listallhardwareports)
    printf 'Hardware Port: Thunderbolt 1\nDevice: en2\nEthernet Address: aa:bb:cc:dd:ee:01\n\n'
    printf 'Hardware Port: Thunderbolt 2\nDevice: en3\nEthernet Address: aa:bb:cc:dd:ee:02\n\n'
    ;;
  -listnetworkserviceorder)
    if [ -f "$STATE/service-en2" ]; then
      printf '(1) Jucee Thunderbolt 1\n(Hardware Port: Thunderbolt 1, Device: en2)\n'
    fi
    if [ -f "$STATE/service-en3" ]; then
      printf '(2) Jucee Thunderbolt 2\n(Hardware Port: Thunderbolt 2, Device: en3)\n'
    fi
    ;;
  -createnetworkservice)
    if [ -f "$STATE/bridge0-up" ] || [ -f "$STATE/fail-create" ]; then
      echo "** Error: Unable to access the System Configuration database."
      exit 1
    fi
    case "${3:-}" in
      "Thunderbolt 1") touch "$STATE/service-en2" ;;
      "Thunderbolt 2") touch "$STATE/service-en3" ;;
    esac
    ;;
  -setdhcp)
    :
    ;;
  -getnetworkserviceenabled)
    if [ "${2:-}" = "Thunderbolt Bridge" ]; then
      if [ ! -f "$STATE/bridge-service" ]; then
        echo "Thunderbolt Bridge is not a recognized network service."
        echo "** Error: The parameters were not valid."
        exit 4
      fi
      cat "$STATE/bridge-service"
    fi
    ;;
  -setnetworkserviceenabled)
    if [ "${2:-}" = "Thunderbolt Bridge" ]; then
      if [ "${3:-}" = "off" ]; then
        printf 'Disabled\n' > "$STATE/bridge-service"
      elif [ "${3:-}" = "on" ]; then
        printf 'Enabled\n' > "$STATE/bridge-service"
      fi
    fi
    ;;
  -detectnewhardware)
    if [ ! -f "$STATE/bridge-service" ]; then
      printf 'Disabled\n' > "$STATE/bridge-service"
    fi
    ;;
esac
MOCK

cat > "$BIN/ifconfig" <<'MOCK'
#!/bin/bash
STATE="${MOCK_STATE:?}"
echo "$*" >> "$STATE/ifconfig.log"
if [ "${1:-}" = "bridge0" ] && [ "${2:-}" = "destroy" ]; then
  rm -f "$STATE/bridge0-up"
  exit 0
fi
if [ "${1:-}" = "bridge0" ] && [ "${2:-}" = "deletem" ]; then
  exit 0
fi
if [ "${1:-}" = "bridge0" ]; then
  if [ -f "$STATE/bridge0-up" ]; then
    printf 'bridge0: flags=8863\n\tmember: en2 flags=3\n\tmember: en3 flags=3\n'
    exit 0
  fi
  exit 1
fi
exit 0
MOCK

cat > "$BIN/launchctl" <<'MOCK'
#!/bin/bash
echo "$*" >> "${MOCK_STATE:?}/launchctl.log"
exit 0
MOCK

cat > "$BIN/osascript" <<'MOCK'
#!/bin/bash
STATE="${MOCK_STATE:?}"
echo "$*" >> "$STATE/osascript.log"
rm -f "$STATE/service-en2" "$STATE/service-en3"
exit 0
MOCK

cat > "$BIN/socketfilterfw" <<'MOCK'
#!/bin/bash
STATE="${MOCK_STATE:?}"
echo "$*" >> "$STATE/socketfilterfw.log"
case "${1:-}" in
  --getglobalstate)
    if [ -f "$STATE/fw-blockall" ]; then
      echo "Firewall is enabled. (State = 2)"
    elif [ -f "$STATE/fw-on" ]; then
      echo "Firewall is enabled. (State = 1)"
    else
      echo "Firewall is disabled. (State = 0)"
    fi
    ;;
esac
exit 0
MOCK

chmod +x "$BIN/networksetup" "$BIN/ifconfig" "$BIN/launchctl" "$BIN/osascript" "$BIN/socketfilterfw"

failed=0
ok() {
  local label="$1" cond="$2" detail="${3:-}"
  if eval "$cond"; then
    printf '  ok    %s\n' "$label"
  else
    printf '  FAIL  %s%s\n' "$label" "${detail:+ ($detail)}"
    failed=$((failed + 1))
  fi
}

seed_prefs() {
  rm -f "$PREFS"
  /usr/libexec/PlistBuddy \
    -c "Add :VirtualNetworkInterfaces dict" \
    -c "Add :VirtualNetworkInterfaces:Bridge dict" \
    -c "Add :VirtualNetworkInterfaces:Bridge:bridge0 dict" \
    -c "Add :VirtualNetworkInterfaces:Bridge:bridge0:UserDefinedName string Thunderbolt Bridge" \
    "$PREFS" >/dev/null
}

run_tb() {
  PATH="$BIN:$PATH" \
  MOCK_STATE="$STATE" \
  JUCEE_TB_PREFS="$PREFS" \
  JUCEE_TB_PLIST="$PLIST" \
  JUCEE_TB_LOG="$LOG" \
  JUCEE_TB_GRACE_S=0 \
  JUCEE_TB_APP_ROOTS="$APPS" \
  JUCEE_TB_ALLOW_RM_DIR=1 \
  JUCEE_TB_OSASCRIPT="$BIN/osascript" \
  JUCEE_TB_SOCKETFILTERFW="$BIN/socketfilterfw" \
  /bin/bash "$SCRIPT" "$@"
}

seed_prefs
printf 'Enabled\n' > "$STATE/bridge-service"
touch "$STATE/bridge0-up"
touch "$STATE/fw-on"
: > "$LOG"
: > "$STATE/socketfilterfw.log"

run_tb --install "$SUPPORT"

ok "install writes plist with WatchPaths and 60s StartInterval" \
  'grep -q "<key>WatchPaths</key>" "$PLIST" && grep -q "<integer>60</integer>" "$PLIST"'
ok "install backs up bridge0 plist and prior enabled state before deleting bridge0" \
  '[ -s "$SUPPORT/bridge0.plist" ] && [ "$(cat "$SUPPORT/tb-bridge-enabled")" = "1" ] && ! /usr/libexec/PlistBuddy -c "Print :VirtualNetworkInterfaces:Bridge:bridge0" "$PREFS" >/dev/null 2>&1'
ok "install destroys bridge0 BEFORE creating Jucee Thunderbolt services for every port" \
  '[ -f "$STATE/service-en2" ] && [ -f "$STATE/service-en3" ] && [ "$(cat "$STATE/bridge-service")" = "Disabled" ]'
ok "install allows jucee-supervisor, jucee-engine, and ds4 in Firewall when Firewall is enabled" \
  'grep -q -- "--add $APPS/Jucee.app/Contents/Resources/supervisor/jucee-supervisor" "$STATE/socketfilterfw.log" && grep -q -- "--unblockapp $APPS/Jucee.app/Contents/Resources/supervisor/jucee-supervisor" "$STATE/socketfilterfw.log" && grep -q -- "--add $APPS/Jucee.app/Contents/Resources/jucee-engine" "$STATE/socketfilterfw.log" && grep -q -- "--unblockapp $APPS/Jucee.app/Contents/Resources/jucee-engine" "$STATE/socketfilterfw.log" && grep -q -- "--add $APPS/Jucee.app/Contents/Resources/ds4" "$STATE/socketfilterfw.log" && grep -q -- "--unblockapp $APPS/Jucee.app/Contents/Resources/ds4" "$STATE/socketfilterfw.log"'

: > "$STATE/networksetup.log"
run_tb --check >/dev/null
order_calls=$(grep -c -- "-listnetworkserviceorder" "$STATE/networksetup.log" || echo 0)
ok "check caches networkserviceorder once across multiple Thunderbolt ports" \
  '[ "$order_calls" -eq 1 ]' "calls=$order_calls"

: > "$STATE/networksetup.log"
run_tb --scheduled "$SUPPORT"
ok "scheduled skips apply within the 30-minute throttle window after a passing apply" \
  '[ ! -s "$STATE/networksetup.log" ]'

rm -f "$STATE/service-en3"
touch "$STATE/fail-create"
run_tb --install "$SUPPORT" >/dev/null 2>&1 && install_rc=0 || install_rc=$?
ok "failed install exits nonzero and does not stamp .last-apply" \
  '[ "$install_rc" -ne 0 ] && [ ! -f "$SUPPORT/.last-apply" ] && grep -q "apply incomplete" "$LOG"'

rm -f "$STATE/fail-create"
run_tb --scheduled "$SUPPORT"
ok "next scheduled tick self-heals immediately after a failed install" \
  '[ -f "$STATE/service-en3" ] && [ -f "$SUPPORT/.last-apply" ]'

printf '09\n' > "$SUPPORT/.last-apply"
: > "$STATE/networksetup.log"
run_tb --scheduled "$SUPPORT"
ok "scheduled handles leading-zero timestamps safely and re-checks" \
  'grep -q -- "-listallhardwareports" "$STATE/networksetup.log"'

printf '%s\n' $(( $(date +%s) + 3600 )) > "$SUPPORT/.last-apply"
: > "$STATE/networksetup.log"
run_tb --scheduled "$SUPPORT"
ok "scheduled does not stay throttled forever after a backward clock jump" \
  'grep -q -- "-listallhardwareports" "$STATE/networksetup.log"'

mv "$APPS/Jucee.app" "$APPS/Jucee.app.prev"
run_tb --scheduled "$SUPPORT"
ok "scheduled does not uninstall during a Jucee.app.prev update swap" \
  '[ -f "$PLIST" ] && [ -d "$SUPPORT" ]'

mv "$APPS/Jucee.app.prev" "$APPS/.Jucee.app.9999"
run_tb --scheduled "$SUPPORT"
ok "scheduled does not uninstall during a .Jucee.app.* staged swap" \
  '[ -f "$PLIST" ] && [ -d "$SUPPORT" ]'

rm -rf "$APPS/.Jucee.app.9999"
rm -f "$STATE/bridge-service"
: > "$STATE/networksetup.log"
: > "$STATE/osascript.log"
: > "$STATE/launchctl.log"
run_tb --scheduled "$SUPPORT"

ok "scheduled uninstalls once Jucee.app is gone, restoring bridge0 and re-enabling Thunderbolt Bridge via detectnewhardware" \
  '[ ! -f "$PLIST" ] && [ ! -f "$LOG" ] && [ ! -d "$SUPPORT" ] && [ ! -f "$STATE/service-en2" ] && [ ! -f "$STATE/service-en3" ] && /usr/libexec/PlistBuddy -c "Print :VirtualNetworkInterfaces:Bridge:bridge0:UserDefinedName" "$PREFS" 2>/dev/null | grep -qx "Thunderbolt Bridge" && grep -q -- "-detectnewhardware" "$STATE/networksetup.log" && [ "$(cat "$STATE/bridge-service")" = "Enabled" ] && grep -q "bootout system/com.jucee.thunderbolt" "$STATE/launchctl.log"'

mkdir -p "$APPS/Jucee.app/Contents/Resources/supervisor"
touch "$APPS/Jucee.app/Contents/Resources/supervisor/jucee-supervisor"
touch "$APPS/Jucee.app/Contents/Resources/jucee-engine"
rm -f "$STATE/fw-on"
: > "$STATE/socketfilterfw.log"
seed_prefs
printf 'Disabled\n' > "$STATE/bridge-service"
touch "$STATE/bridge0-up"
run_tb --install "$SUPPORT"
ok "firewall helper skips --add when Firewall is disabled" \
  '! grep -q -- "--add" "$STATE/socketfilterfw.log"'

rm -rf "$APPS/Jucee.app"
run_tb --scheduled "$SUPPORT"
ok "uninstall respects a previously disabled Thunderbolt Bridge" \
  '[ "$(cat "$STATE/bridge-service")" = "Disabled" ] && /usr/libexec/PlistBuddy -c "Print :VirtualNetworkInterfaces:Bridge:bridge0:UserDefinedName" "$PREFS" 2>/dev/null | grep -qx "Thunderbolt Bridge"'

CUSTOM="$TMP/custom/Jucee.app"
mkdir -p "$CUSTOM/Contents/Resources/installer" "$CUSTOM/Contents/Resources/supervisor"
cp "$SCRIPT" "$CUSTOM/Contents/Resources/installer/jucee-thunderbolt-setup.sh"
touch "$CUSTOM/Contents/Resources/supervisor/jucee-supervisor"
touch "$CUSTOM/Contents/Resources/jucee-engine"
touch "$STATE/fw-on"
: > "$STATE/socketfilterfw.log"
PATH="$BIN:/usr/bin:/bin:/usr/sbin:/sbin" \
MOCK_STATE="$STATE" \
JUCEE_TB_PREFS="$PREFS" \
JUCEE_TB_PLIST="$PLIST" \
JUCEE_TB_LOG="$LOG" \
JUCEE_TB_APP_ROOTS="$APPS" \
JUCEE_TB_SOCKETFILTERFW="$BIN/socketfilterfw" \
  /bin/bash "$CUSTOM/Contents/Resources/installer/jucee-thunderbolt-setup.sh" --firewall
ok "firewall helper derives bundle path from running script outside /Applications" \
  'grep -q -- "--add $CUSTOM/Contents/Resources/jucee-engine" "$STATE/socketfilterfw.log" && grep -q -- "--unblockapp $CUSTOM/Contents/Resources/jucee-engine" "$STATE/socketfilterfw.log"'

touch "$STATE/fw-blockall"
set +e
block_out=$(PATH="$BIN:/usr/bin:/bin:/usr/sbin:/sbin" \
MOCK_STATE="$STATE" \
JUCEE_TB_PREFS="$PREFS" \
JUCEE_TB_PLIST="$PLIST" \
JUCEE_TB_LOG="$LOG" \
JUCEE_TB_APP_ROOTS="$APPS" \
JUCEE_TB_SOCKETFILTERFW="$BIN/socketfilterfw" \
  /bin/bash "$CUSTOM/Contents/Resources/installer/jucee-thunderbolt-setup.sh" --firewall 2>&1)
block_rc=$?
set -e
rm -f "$STATE/fw-blockall"
ok "firewall helper reports Block all incoming connections instead of succeeding silently" \
  '[ "$block_rc" -eq 2 ] && printf "%s" "$block_out" | grep -q "Block all incoming connections"'

if [ "$failed" -eq 0 ]; then
  echo "thunderbolt setup: ok"
else
  echo "thunderbolt setup: $failed failed"
  exit 1
fi
