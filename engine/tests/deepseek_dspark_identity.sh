#!/bin/sh
set -eu

model=${1:?model path}
dspark=${2:?DSpark support path}
tokens=${3:-256}
here=$(cd "$(dirname "$0")/.." && pwd)
confs=${DS4_DSPARK_ID_CONF:-"default 0.5"}
long_bytes=${DS4_DSPARK_ID_LONG:-24000}
denv=${DS4_DSPARK_ID_ENV:-}
out=${DS4_DSPARK_ID_KEEP:-}
if [ -n "$out" ]; then mkdir -p "$out"; else
    out=$(mktemp -d "${TMPDIR:-/tmp}/deepseek_dspark_identity.XXXXXX")
    trap 'rm -rf "$out"' EXIT
fi

[ -x "$here/ds4" ] || { echo "build ds4 first (make ds4)" >&2; exit 2; }
cp "$here/tests/deepseek_decode_identity_prompt.txt" "$out/short.txt"
prompts="short"
if [ "$long_bytes" -gt 0 ]; then
    head -c "$long_bytes" "$here/speed-bench/promessi_sposi.txt" > "$out/long.txt"
    prompts="short long"
fi

run() {
    name=$1; prompt=$2; ctx=$3; shift 3
    envs=""
    while [ "$1" != "--" ]; do envs="$envs $1"; shift; done
    shift
    # shellcheck disable=SC2086
    env $envs "$here/ds4" -m "$model" --ctx "$ctx" --temp 0 -n "$tokens" --nothink "$@" \
        --prompt-file "$out/$prompt.txt" > "$out/$name.out" 2> "$out/$name.err" || {
        echo "FAIL: $name: engine exited $?" >&2; tail -5 "$out/$name.err" >&2
        echo "FAIL FAIL"; return; }
    tps=$(sed -n 's/.*generation: \([0-9.]*\) t\/s.*/\1/p' "$out/$name.err" | tail -1)
    sha=$(shasum -a 256 < "$out/$name.out" | cut -c1-16)
    printf '%s %s\n' "$tps" "$sha"
}

echo "model:  $model"
echo "dspark: $dspark  tokens $tokens  thresholds $confs"
echo "env:    $denv"
fail=0
printf '%-8s %-12s %10s  %s\n' prompt run decode sha256
for p in $prompts; do
    bytes=$(wc -c < "$out/$p.txt")
    ctx=$(( bytes / 2 + tokens + 2048 ))
    [ "$ctx" -ge 8192 ] || ctx=8192
    set -- $(run "$p-plain" "$p" "$ctx" -- )
    [ "$1" != FAIL ] || exit 1
    ref=$2
    printf '%-8s %-12s %10s  %s\n' "$p" plain "$1" "$2"
    for c in $confs; do
        # shellcheck disable=SC2086
        if [ "$c" = default ]; then conf_arg=""; else conf_arg="--dspark-confidence $c"; fi
        # shellcheck disable=SC2086
        set -- $(run "$p-dspark-$c" "$p" "$ctx" DS4_DSPARK_STATS=1 $denv -- \
                     --dspark --mtp-model "$dspark" $conf_arg)
        [ "$1" != FAIL ] || exit 1
        mark=""
        [ "$2" = "$ref" ] || { mark="  DIFFERS"; fail=1; }
        printf '%-8s %-12s %10s  %s%s\n' "$p" "dspark $c" "$1" "$2" "$mark"
    done
done
echo
if [ "$fail" -ne 0 ]; then
    echo "FAIL: DSpark wrote different text from plain decode (outputs in $out)" >&2
    exit 1
fi
echo "PASS: every DSpark run wrote plain decode's text"
