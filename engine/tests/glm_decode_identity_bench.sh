#!/bin/sh
set -eu

model=${1:?model path}
tokens=${2:-256}
rounds=${3:-2}
here=$(cd "$(dirname "$0")/.." && pwd)
prompt=${DS4_BENCH_PROMPT:-$here/tests/glm_decode_identity_prompt.txt}
ctx=${DS4_BENCH_CTX:-8192}
extra=${DS4_BENCH_EXTRA_ARGS:-}
default_extra=${DS4_BENCH_DEFAULT_ARGS:-}
control=${DS4_BENCH_CONTROL:-"DS4_METAL_DISABLE_GLM53_KDA_QK_PAIR=1 \
DS4_METAL_DISABLE_GLM53_KDA_SMALL_FUSE=1 \
DS4_METAL_DISABLE_Q8_MV_SMALL_K=1 \
DS4_METAL_DISABLE_Q8_MV_MULTI=1 \
DS4_METAL_MOE_SUM_ONE_TG=1 \
DS4_METAL_DISABLE_GLM53_HC_SPLIT_NORM=1 \
DS4_METAL_DISABLE_GLM53_HC_NORM_MIX=1 \
DS4_METAL_DISABLE_GLM_DSA_QKV_A_FUSE=1 \
DS4_METAL_DISABLE_GLM_PARALLEL_FFN=1 \
DS4_METAL_DISABLE_GLM53_KDA_QKV_Q8_FUSE=1"}
out=$(mktemp -d "${TMPDIR:-/tmp}/glm_decode_bench.XXXXXX")
trap 'rm -rf "$out"' EXIT

[ -x "$here/ds4" ] || { echo "build ds4 first (make ds4)" >&2; exit 2; }
[ -r "$prompt" ] || { echo "prompt file missing: $prompt" >&2; exit 2; }

run() {
    name=$1; shift
    case $name in default*) side_extra=$default_extra ;; *) side_extra= ;; esac
    # shellcheck disable=SC2086
    env "$@" "$here/ds4" -m "$model" --ctx "$ctx" --temp 0 -n "$tokens" --nothink $extra $side_extra \
        --prompt-file "$prompt" > "$out/$name.out" 2> "$out/$name.err" || {
        echo "FAIL: $name: engine exited $?" >&2; tail -5 "$out/$name.err" >&2; exit 1; }
    tps=$(sed -n 's/.*generation: \([0-9.]*\) t\/s.*/\1/p' "$out/$name.err" | tail -1)
    sha=$(shasum -a 256 < "$out/$name.out" | cut -c1-16)
    printf '%s %s %s\n' "$name" "$tps" "$sha"
}

echo "model:   $model"
echo "prompt:  $prompt  ctx $ctx  tokens $tokens  rounds $rounds"
echo "control: $control"
[ -z "$default_extra" ] || echo "default: $default_extra"
echo "warm-up: $(run warmup | cut -d' ' -f2) t/s"
echo
printf '%-12s %10s  %s\n' run tok/s sha256
ref=""
i=1
while [ "$i" -le "$rounds" ]; do
    for order in "default control" "control default"; do
        for side in $order; do
            if [ "$side" = default ]; then line=$(run "default-$i"); else line=$(run "control-$i" $control); fi
            set -- $line
            printf '%-12s %10s  %s\n' "$1" "$2" "$3"
            [ -n "$ref" ] || ref=$3
            [ "$3" = "$ref" ] || { echo "FAIL: $1 produced different greedy text ($3 vs $ref)" >&2; exit 1; }
        done
    done
    i=$((i + 1))
done
echo
echo "PASS: every run produced the same greedy text ($ref)"
