#!/bin/sh
set -eu

model=${1:?model path}
tokens=${2:-256}
rounds=${3:-2}
here=$(cd "$(dirname "$0")/.." && pwd)
prompt=${DS4_BENCH_PROMPT:-$here/tests/deepseek_decode_identity_prompt.txt}
ctx=${DS4_BENCH_CTX:-8192}
extra=${DS4_BENCH_EXTRA_ARGS:-}
default_extra=${DS4_BENCH_DEFAULT_ARGS:-}
control=${DS4_BENCH_CONTROL:-"DS4_METAL_DISABLE_DSV4_INDEXER_ROWS=1"}
out=${DS4_BENCH_KEEP:-}
if [ -n "$out" ]; then mkdir -p "$out"; else
    out=$(mktemp -d "${TMPDIR:-/tmp}/deepseek_decode_bench.XXXXXX")
    trap 'rm -rf "$out"' EXIT
fi

[ -x "$here/ds4" ] || { echo "build ds4 first (make ds4)" >&2; exit 2; }
[ -r "$prompt" ] || { echo "prompt file missing: $prompt" >&2; exit 2; }
if [ -n "${DS4_BENCH_PROMPT_BYTES:-}" ]; then
    head -c "$DS4_BENCH_PROMPT_BYTES" "$prompt" > "$out/prompt.txt"
    prompt=$out/prompt.txt
    need=$(( DS4_BENCH_PROMPT_BYTES / 2 + tokens + 1024 ))
    [ "$ctx" -ge "$need" ] || ctx=$need
fi

run() {
    name=$1; shift
    case $name in default*) side_extra=$default_extra ;; *) side_extra= ;; esac
    # shellcheck disable=SC2086
    env "$@" "$here/ds4" -m "$model" --ctx "$ctx" --temp 0 -n "$tokens" --nothink $extra $side_extra \
        --prompt-file "$prompt" > "$out/$name.out" 2> "$out/$name.err" || {
        echo "FAIL: $name: engine exited $?" >&2; tail -5 "$out/$name.err" >&2; exit 1; }
    pre=$(sed -n 's/.*prefill: \([0-9.]*\) t\/s.*/\1/p' "$out/$name.err" | tail -1)
    tps=$(sed -n 's/.*generation: \([0-9.]*\) t\/s.*/\1/p' "$out/$name.err" | tail -1)
    sha=$(shasum -a 256 < "$out/$name.out" | cut -c1-16)
    printf '%s %s %s %s\n' "$name" "$pre" "$tps" "$sha"
}

echo "model:   $model"
echo "prompt:  $prompt  ctx $ctx  tokens $tokens  rounds $rounds"
echo "control: $control"
[ -z "$default_extra" ] || echo "default: $default_extra"
echo "warm-up: $(run warmup | cut -d' ' -f3) t/s"
echo
printf '%-12s %12s %12s  %s\n' run prefill decode sha256
ref=""
i=1
while [ "$i" -le "$rounds" ]; do
    for order in "default control" "control default"; do
        for side in $order; do
            if [ "$side" = default ]; then line=$(run "default-$i"); else line=$(run "control-$i" $control); fi
            set -- $line
            printf '%-12s %12s %12s  %s\n' "$1" "$2" "$3" "$4"
            [ -n "$ref" ] || ref=$4
            [ "$4" = "$ref" ] || { echo "FAIL: $1 produced different greedy text ($4 vs $ref)" >&2; exit 1; }
        done
    done
    i=$((i + 1))
done
echo
echo "PASS: every run produced the same greedy text ($ref)"
