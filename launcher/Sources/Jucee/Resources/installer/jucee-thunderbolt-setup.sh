#!/bin/bash
set -u

PREFS="${JUCEE_TB_PREFS:-/Library/Preferences/SystemConfiguration/preferences.plist}"
LABEL=com.jucee.thunderbolt
PLIST="${JUCEE_TB_PLIST:-/Library/LaunchDaemons/$LABEL.plist}"
LOG="${JUCEE_TB_LOG:-/var/log/$LABEL.log}"
GRACE_S="${JUCEE_TB_GRACE_S:-3}"
PLISTBUDDY="${JUCEE_TB_PLISTBUDDY:-/usr/libexec/PlistBuddy}"
OSASCRIPT="${JUCEE_TB_OSASCRIPT:-/usr/bin/osascript}"
SOCKETFILTERFW="${JUCEE_TB_SOCKETFILTERFW:-/usr/libexec/ApplicationFirewall/socketfilterfw}"

log_msg() {
    [ -n "$LOG" ] || return 0
    printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >> "$LOG" 2>/dev/null || true
}

ns() {
    local out rc try
    for try in 1 2 3 4 5; do
        out=$(networksetup "$@" 2>&1); rc=$?
        case "$out" in
            *"Unable to access the System Configuration database"*) sleep 1 ;;
            *) [ -n "$out" ] && printf '%s\n' "$out"; return $rc ;;
        esac
    done
    log_msg "networksetup $* failed: $out"
    printf '%s\n' "$out" >&2
    return 1
}

tb_ports() {
    networksetup -listallhardwareports | awk -F': ' '
        $1 == "Hardware Port" { port = $2 }
        $1 == "Device" && port ~ /^Thunderbolt [0-9]+$/ { print port "\t" $2; port = "" }'
}

service_order_cache=""
refresh_service_order() {
    service_order_cache=$(networksetup -listnetworkserviceorder 2>/dev/null || true)
}

has_service() {
    if [ -n "$service_order_cache" ]; then
        printf '%s\n' "$service_order_cache" | grep -q "Device: $1)"
    else
        networksetup -listnetworkserviceorder | grep -q "Device: $1)"
    fi
}

bridge_members() {
    ifconfig bridge0 2>/dev/null | awk '/member:/ { print $2 }'
}

check() {
    local why="" port dev
    refresh_service_order
    while IFS=$'\t' read -r port dev; do
        [ -n "$dev" ] || continue
        has_service "$dev" || why="$why${why:+; }$port ($dev) has no network service of its own"
    done < <(tb_ports)
    local members
    members=$(bridge_members | tr '\n' ' ')
    [ -n "$members" ] && why="$why${why:+; }Thunderbolt Bridge holds ${members% }"
    if [ -n "$why" ]; then
        echo "$why"
        return 1
    fi
    return 0
}

active() {
    local port dev
    while IFS=$'\t' read -r port dev; do
        [ -n "$dev" ] || continue
        ifconfig "$dev" 2>/dev/null | grep -q "status: active" && return 0
    done < <(tb_ports)
    return 1
}

backup_bridge_state() {
    local dir="$1"
    [ -d "$dir" ] || return 0
    if [ ! -f "$dir/tb-bridge-enabled" ]; then
        local state
        state=$(networksetup -getnetworkserviceenabled "Thunderbolt Bridge" 2>/dev/null || true)
        case "$state" in
            Enabled) printf '1\n' > "$dir/tb-bridge-enabled" 2>/dev/null || true ;;
            Disabled) printf '0\n' > "$dir/tb-bridge-enabled" 2>/dev/null || true ;;
        esac
    fi
    if [ ! -f "$dir/bridge0.plist" ] && "$PLISTBUDDY" -c "Print :VirtualNetworkInterfaces:Bridge:bridge0" "$PREFS" >/dev/null 2>&1; then
        "$PLISTBUDDY" -x -c "Print :VirtualNetworkInterfaces:Bridge:bridge0" "$PREFS" > "$dir/bridge0.plist" 2>/dev/null || rm -f "$dir/bridge0.plist"
    fi
}

restore_bridge_state() {
    local dir="$1"
    local bak="$dir/bridge0.plist"
    if [ -s "$bak" ] && ! "$PLISTBUDDY" -c "Print :VirtualNetworkInterfaces:Bridge:bridge0" "$PREFS" >/dev/null 2>&1; then
        "$PLISTBUDDY" -c "Print :VirtualNetworkInterfaces" "$PREFS" >/dev/null 2>&1 || \
            "$PLISTBUDDY" -c "Add :VirtualNetworkInterfaces dict" "$PREFS" >/dev/null 2>&1 || true
        "$PLISTBUDDY" -c "Print :VirtualNetworkInterfaces:Bridge" "$PREFS" >/dev/null 2>&1 || \
            "$PLISTBUDDY" -c "Add :VirtualNetworkInterfaces:Bridge dict" "$PREFS" >/dev/null 2>&1 || true
        "$PLISTBUDDY" -c "Add :VirtualNetworkInterfaces:Bridge:bridge0 dict" "$PREFS" >/dev/null 2>&1 || true
        "$PLISTBUDDY" -c "Merge \"$bak\" :VirtualNetworkInterfaces:Bridge:bridge0" "$PREFS" >/dev/null 2>&1 || true
    fi
    local want_enable=1
    if [ -r "$dir/tb-bridge-enabled" ] && [ "$(cat "$dir/tb-bridge-enabled" 2>/dev/null)" = "0" ]; then
        want_enable=0
    fi
    local state
    state=$(networksetup -getnetworkserviceenabled "Thunderbolt Bridge" 2>/dev/null) || state=""
    case "$state" in
        Enabled|Disabled) ;;
        *)
            ns -detectnewhardware >/dev/null 2>&1 || true
            state=$(networksetup -getnetworkserviceenabled "Thunderbolt Bridge" 2>/dev/null) || state=""
            ;;
    esac
    if [ "$want_enable" -eq 1 ] && [ "$state" = "Disabled" ]; then
        ns -setnetworkserviceenabled "Thunderbolt Bridge" on || true
    fi
}

find_app_bundle() {
    local p root
    if [ -n "${JUCEE_TB_APP_ROOTS:-}" ]; then
        local old_ifs="$IFS"
        IFS=':'
        for root in $JUCEE_TB_APP_ROOTS; do
            if [ -d "$root/Jucee.app" ]; then
                IFS="$old_ifs"
                printf '%s\n' "$root/Jucee.app"
                return 0
            fi
        done
        IFS="$old_ifs"
        return 1
    fi
    for p in /Applications/Jucee.app /Users/*/Applications/Jucee.app; do
        if [ -d "$p" ]; then
            printf '%s\n' "$p"
            return 0
        fi
    done
    return 1
}

allow_firewall_binaries() {
    [ -x "$SOCKETFILTERFW" ] || return 0
    local state
    state=$("$SOCKETFILTERFW" --getglobalstate 2>/dev/null || true)
    case "$state" in
        *"State = 2"*)
            log_msg "firewall is set to block all incoming connections"
            echo "macOS Firewall is set to Block all incoming connections. Turn that off in System Settings > Network > Firewall > Options." >&2
            return 2
            ;;
        *"State = 1"*|*"enabled"*) ;;
        *) return 0 ;;
    esac
    local app="" self_app="" bin found=0 rc=0
    self_app=$(cd "$(dirname "$0")/../../.." 2>/dev/null && pwd || true)
    case "$self_app" in
        *.app)
            if [ -f "$self_app/Contents/Resources/jucee-engine" ] || [ -f "$self_app/Contents/Resources/supervisor/jucee-supervisor" ]; then
                app="$self_app"
            fi
            ;;
    esac
    if [ -z "$app" ]; then
        app=$(find_app_bundle 2>/dev/null || true)
    fi
    if [ -z "$app" ]; then
        log_msg "firewall: Jucee.app not found"
        echo "Jucee.app was not found." >&2
        return 1
    fi
    for bin in \
        "$app/Contents/Resources/supervisor/jucee-supervisor" \
        "$app/Contents/Resources/jucee-engine" \
        "$app/Contents/Resources/ds4" \
        "$app/Contents/Resources/ds4-server"; do
        [ -f "$bin" ] || continue
        found=1
        "$SOCKETFILTERFW" --add "$bin" >/dev/null 2>&1 || { log_msg "socketfilterfw --add $bin failed"; rc=1; }
        "$SOCKETFILTERFW" --unblockapp "$bin" >/dev/null 2>&1 || { log_msg "socketfilterfw --unblockapp $bin failed"; rc=1; }
    done
    if [ "$found" -eq 0 ]; then
        log_msg "firewall: no Jucee binaries found in $app"
        echo "No Jucee binaries were found in $app." >&2
        return 1
    fi
    return $rc
}

teardown_bridge() {
    if networksetup -getnetworkserviceenabled "Thunderbolt Bridge" 2>/dev/null | grep -qx Enabled; then
        ns -setnetworkserviceenabled "Thunderbolt Bridge" off || true
    fi
    if "$PLISTBUDDY" -c "Print :VirtualNetworkInterfaces:Bridge:bridge0" "$PREFS" >/dev/null 2>&1; then
        "$PLISTBUDDY" -c "Delete :VirtualNetworkInterfaces:Bridge:bridge0" "$PREFS" || true
    fi
    if ifconfig bridge0 >/dev/null 2>&1; then
        local m
        for m in $(bridge_members); do ifconfig bridge0 deletem "$m" 2>/dev/null || true; done
        ifconfig bridge0 destroy 2>/dev/null || true
    fi
}

apply() {
    local dir="${1:-/Library/Application Support/Jucee}"
    allow_firewall_binaries || true
    check >/dev/null && return 0
    backup_bridge_state "$dir"
    teardown_bridge
    refresh_service_order
    local port dev
    while IFS=$'\t' read -r port dev; do
        [ -n "$dev" ] || continue
        has_service "$dev" && continue
        ns -createnetworkservice "Jucee $port" "$port" || continue
        ns -setdhcp "Jucee $port"
    done < <(tb_ports)
    if ifconfig bridge0 >/dev/null 2>&1; then
        teardown_bridge
    fi
    local why
    if why=$(check); then
        return 0
    fi
    log_msg "apply incomplete: $why"
    printf '%s\n' "$why"
    return 1
}

app_installed() {
    local p root
    if [ -n "${JUCEE_TB_APP_ROOTS:-}" ]; then
        local old_ifs="$IFS"
        IFS=':'
        for root in $JUCEE_TB_APP_ROOTS; do
            for p in "$root/Jucee.app" "$root/Jucee.app.prev" "$root"/.Jucee.app.*; do
                if [ -d "$p" ]; then IFS="$old_ifs"; return 0; fi
            done
        done
        IFS="$old_ifs"
        return 1
    fi
    for p in /Applications/Jucee.app /Applications/Jucee.app.prev /Applications/.Jucee.app.* \
             /Users/*/Applications/Jucee.app /Users/*/Applications/Jucee.app.prev /Users/*/Applications/.Jucee.app.*; do
        [ -d "$p" ] && return 0
    done
    return 1
}

remove_jucee_services() {
    "$OSASCRIPT" -l JavaScript <<'JXA' >/dev/null 2>&1 || true
ObjC.import("SystemConfiguration");
ObjC.import("Foundation");
var prefs = $.SCPreferencesCreate(null, $("com.jucee.thunderbolt"), null);
if (prefs && $.SCPreferencesLock(prefs, true)) {
  try {
    var raw = $.SCNetworkServiceCopyAll(prefs);
    var svcs = raw ? ObjC.castRefToObject(raw) : null;
    var changed = false;
    for (var i = 0; svcs && i < svcs.count; i++) {
      var svc = svcs.objectAtIndex(i);
      var ref = $.SCNetworkServiceGetName(svc);
      if (!ref) continue;
      var name = ObjC.unwrap(ObjC.castRefToObject(ref));
      if (typeof name === "string" && name.indexOf("Jucee Thunderbolt ") === 0) {
        if ($.SCNetworkServiceRemove(svc)) changed = true;
      }
    }
    if (changed) {
      $.SCPreferencesCommitChanges(prefs);
      $.SCPreferencesApplyChanges(prefs);
    }
  } finally {
    $.SCPreferencesUnlock(prefs);
  }
}
JXA
}

uninstall() {
    local dir="${1:-/Library/Application Support/Jucee}"
    remove_jucee_services
    restore_bridge_state "$dir"
    rm -f "$PLIST" "$LOG"
    if [ "$dir" = "/Library/Application Support/Jucee" ] || [ -n "${JUCEE_TB_ALLOW_RM_DIR:-}" ]; then
        rm -rf "$dir"
    fi
    launchctl bootout "system/$LABEL" 2>/dev/null || launchctl remove "$LABEL" 2>/dev/null || true
    return 0
}

scheduled() {
    local dir="${1:-/Library/Application Support/Jucee}"
    if ! app_installed; then
        sleep "$GRACE_S"
        if ! app_installed; then
            uninstall "$dir"
            return 0
        fi
    fi
    local stamp="$dir/.last-apply" now last=0
    now=$(date +%s)
    [ -r "$stamp" ] && last=$(cat "$stamp" 2>/dev/null || echo 0)
    case "$last" in ''|*[!0-9]*|0*) last=0 ;; esac
    if [ "$now" -ge "$last" ] && [ $((now - last)) -lt 1800 ]; then
        return 0
    fi
    if apply "$dir"; then
        date +%s > "$stamp" 2>/dev/null || true
        return 0
    fi
    rm -f "$stamp" 2>/dev/null || true
    return 1
}

install() {
    local dir=$1
    mkdir -p "$dir" || return 1
    cp "$0" "$dir/jucee-thunderbolt-setup.sh" || return 1
    [ "$(id -u)" -eq 0 ] && chown root:wheel "$dir/jucee-thunderbolt-setup.sh"
    chmod 755 "$dir/jucee-thunderbolt-setup.sh"
    cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>$dir/jucee-thunderbolt-setup.sh</string>
    <string>--scheduled</string>
    <string>$dir</string>
  </array>
  <key>WatchPaths</key>
  <array>
    <string>/Applications</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>StartInterval</key><integer>60</integer>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
</dict>
</plist>
EOF
    [ "$(id -u)" -eq 0 ] && chown root:wheel "$PLIST"
    chmod 644 "$PLIST"
    launchctl bootout system "$PLIST" 2>/dev/null || true
    apply "$dir"
    local rc=$?
    if [ "$rc" -eq 0 ]; then
        date +%s > "$dir/.last-apply" 2>/dev/null || true
    else
        rm -f "$dir/.last-apply" 2>/dev/null || true
    fi
    launchctl bootstrap system "$PLIST" 2>/dev/null || true
    return $rc
}

case "${1:-}" in
    --check) check ;;
    --active) active ;;
    --apply) apply "${2:-/Library/Application Support/Jucee}" ;;
    --firewall) allow_firewall_binaries ;;
    --scheduled) scheduled "${2:-/Library/Application Support/Jucee}" ;;
    --uninstall) uninstall "${2:-/Library/Application Support/Jucee}" ;;
    --install) install "${2:-/Library/Application Support/Jucee}" ;;
    *) echo "usage: $0 --check | --active | --apply [dir] | --firewall | --scheduled [dir] | --uninstall [dir] | --install [dir]" >&2; exit 2 ;;
esac
