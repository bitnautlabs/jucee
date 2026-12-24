#!/bin/sh

set -e
cd "$(dirname "$0")/.." || exit 1

DS4="${DS4:-./ds4}"
MODEL="${MODEL:-ds4flash.gguf}"
DRAFT_MODEL="${DRAFT_MODEL:-$HOME/.omlx/models/mlx-community/Qwen3.5-0.8B-MLX-4bit}"
CTX="${CTX:-32768}"
CHUNK="${CHUNK:-32}"
LOOKAHEAD="${LOOKAHEAD:-8}"
POOL="${POOL:-13}"
SCORE_BATCH="${SCORE_BATCH:-2048}"
TARGET_BATCH="${TARGET_BATCH:-}"
N="${N:-1}"
KEEP="${2:-0.25}"

PROMPT="${1:?usage: spec_prefill.sh PROMPT_FILE [KEEP_RATE]}"
[ -f "$PROMPT" ] || { echo "no such prompt file: $PROMPT" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "no such model: $MODEL" >&2; exit 1; }
[ -d "$DRAFT_MODEL" ] || { echo "no such draft model: $DRAFT_MODEL" >&2; exit 1; }

PY=/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3
export PYTHONPATH=/Applications/oMLX.app/Contents/Resources:/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages

COMP=$(mktemp /tmp/sp.XXXXXX)
DRAFT_TIME=$(mktemp /tmp/sp-draft-time.XXXXXX)
RUN_TIME=$(mktemp /tmp/sp-run-time.XXXXXX)
trap 'rm -f "$COMP" "$DRAFT_TIME" "$RUN_TIME"' EXIT

PROMPT_BYTES=$(wc -c < "$PROMPT" | tr -d ' ')
MODEL_SIZE=$(du -h "$MODEL" | awk '{print $1}')

echo "== SPEC-PREFILL BENCHMARK =="
echo "   model:       $MODEL"
echo "   model size:  $MODEL_SIZE"
echo "   draft model: $DRAFT_MODEL"
echo "   context:     $CTX tokens"
echo "   input:       $PROMPT ($PROMPT_BYTES bytes)"
echo "   keep rate:   $KEEP (selection chunks: $CHUNK tokens)"
echo "   draft batch: $SCORE_BATCH tokens"
echo "   lookahead:   $LOOKAHEAD generated tokens"
echo "   smoothing:   AvgPool1D width $POOL"
if [ -n "$TARGET_BATCH" ]; then
    echo "   target batch: $TARGET_BATCH tokens"
else
    echo "   target batch: auto (ds4 backend default)"
fi
echo "   generation:  $N token(s) (1 = time to first token)"

echo "== scoring with Qwen3.5-0.8B (keep ${KEEP}) =="
if ! /usr/bin/time -lp -o "$DRAFT_TIME" \
    "$PY" probes/sp_scorer.py --prompt-file "$PROMPT" --model "$DRAFT_MODEL" \
        --keep "$KEEP" --chunk "$CHUNK" --lookahead "$LOOKAHEAD" --pool "$POOL" \
        --prefill-chunk "$SCORE_BATCH" --out "$COMP" >/dev/null
then
    echo "draft scorer failed" >&2
    exit 1
fi
DRAFT_REAL=$(awk '$1 == "real" {print $2}' "$DRAFT_TIME")
DRAFT_PEAK=$(awk '/peak memory footprint/ {printf "%.2f", $1 / 1073741824}' "$DRAFT_TIME")
COMP_BYTES=$(wc -c < "$COMP" | tr -d ' ')
echo "   draft wall time:   ${DRAFT_REAL}s"
echo "   draft peak memory: ${DRAFT_PEAK} GiB"
echo "   compressed prompt: $COMP ($COMP_BYTES bytes; temporary, removed at exit)"
awk -v before="$PROMPT_BYTES" -v after="$COMP_BYTES" 'BEGIN {
    printf "   byte reduction:    %.1f%% (%0.2fx smaller)\n",
           100 * (1 - after / before), before / after
}'

timeit() {
    label="$1"; file="$2"
    bytes=$(wc -c < "$file" | tr -d ' ')
    echo "== $label =="
    echo "   input bytes: $bytes"
    echo "   ds4 logs:"
    set -- "$DS4" --model "$MODEL" --prompt-file "$file" --ctx "$CTX" --tokens "$N"
    if [ -n "$TARGET_BATCH" ]; then
        set -- "$@" --prefill-chunk "$TARGET_BATCH"
    fi
    if /usr/bin/time -lp -o "$RUN_TIME" "$@"
    then
        :
    else
        rc=$?
        echo "   FAILED (exit $rc)" >&2
        return "$rc"
    fi
    LAST_REAL=$(awk '$1 == "real" {print $2}' "$RUN_TIME")
    LAST_USER=$(awk '$1 == "user" {print $2}' "$RUN_TIME")
    LAST_SYS=$(awk '$1 == "sys" {print $2}' "$RUN_TIME")
    LAST_PEAK=$(awk '/peak memory footprint/ {printf "%.2f", $1 / 1073741824}' "$RUN_TIME")
    echo "   process timing: wall ${LAST_REAL}s | user ${LAST_USER}s | sys ${LAST_SYS}s | peak ${LAST_PEAK} GiB"
}

NATIVE_REAL=""
if [ "${NATIVE:-0}" = "1" ]; then
    timeit "DeepSeek native target prefill (full prompt)" "$PROMPT"
    NATIVE_REAL="$LAST_REAL"
    NATIVE_PEAK="$LAST_PEAK"
fi
timeit "SPEC-PREFILL (compressed)" "$COMP"
SPEC_REAL="$LAST_REAL"
SPEC_PEAK="$LAST_PEAK"

echo "== SUMMARY =="
if [ -n "$NATIVE_REAL" ]; then
    awk -v native="$NATIVE_REAL" -v draft="$DRAFT_REAL" -v spec="$SPEC_REAL" \
        -v draft_peak="$DRAFT_PEAK" -v native_peak="$NATIVE_PEAK" -v spec_peak="$SPEC_PEAK" 'BEGIN {
        total = draft + spec
        saved = native - total
        printf "   DeepSeek native target prefill wall: %.2fs\n", native
        printf "   draft/scorer wall:        %.2fs\n", draft
        printf "   DeepSeek compressed target prefill wall: %.2fs\n", spec
        printf "   speculative total wall:   %.2fs (draft + compressed target)\n", total
        printf "   target-only speedup:       %.2fx\n", native / spec
        printf "   end-to-end speedup:        %.2fx\n", native / total
        printf "   end-to-end time saved:     %.2fs (%.1f%%)\n", saved, 100 * saved / native
        printf "   peak memory (draft/native/spec): %.2f / %.2f / %.2f GiB\n", draft_peak, native_peak, spec_peak
    }'
else
    awk -v draft="$DRAFT_REAL" -v spec="$SPEC_REAL" 'BEGIN {
        printf "   draft/scorer wall:        %.2fs\n", draft
        printf "   DeepSeek compressed target prefill wall: %.2fs\n", spec
        printf "   speculative total wall:   %.2fs\n", draft + spec
        print  "   native comparison:        skipped (set NATIVE=1)"
    }'
fi
