#!/bin/sh
set -eu

DS4_BIN=${DS4_BIN:-./ds4}
MODEL=${DS4_TEST_MODEL:?set DS4_TEST_MODEL to a GLM-5.3 GGUF with an MTP block}
TOKENS=${DS4_MTP_FUSED_TOKENS:-192}
OUT=${OUT:-./glm_mtp_fused_out}
mkdir -p "$OUT"

prompt="$OUT/prompt.txt"
cat > "$prompt" <<'EOF'
Write a Python module that parses an INI file into nested dictionaries. Support
sections, comments starting with ';' or '#', quoted values, and line
continuations. Include docstrings and a short example at the bottom.
EOF

run() {
    label=$1; shift
    env DS4_GLM_MTP_STATS=1 "$@" "$DS4_BIN" --model "$MODEL" --ctx 8192 --mtp \
        --temp 0 --nothink -n "$TOKENS" --prompt-file "$prompt" \
        > "$OUT/$label.txt" 2> "$OUT/$label.log" || {
        echo "FAIL: $label run exited non-zero"; tail -5 "$OUT/$label.log"; exit 1; }
    line=$(grep 'GLM MTP scheduler' "$OUT/$label.log" | tail -1)
    [ -n "$line" ] || { echo "FAIL: $label printed no MTP stats"; exit 1; }
    echo "$line" > "$OUT/$label.stats"
}

field() { sed -n "s/.* $2=\([0-9]*\).*/\1/p" "$OUT/$1.stats"; }

run fused
run unfused DS4_GLM_DISABLE_MTP_FUSED=1
run replay DS4_GLM_DISABLE_MTP_SPEC_PREFIX=1

fail=0
for v in unfused replay; do
    if ! cmp -s "$OUT/fused.txt" "$OUT/$v.txt"; then
        echo "FAIL: fused output differs from $v"; fail=1
    fi
done
for k in verify accepted; do
    if [ "$(field fused $k)" != "$(field unfused $k)" ]; then
        echo "FAIL: $k: fused $(field fused $k), unfused $(field unfused $k)"; fail=1
    fi
done
verify=$(field fused verify); accepted=$(field fused accepted)
if [ "${accepted:-0}" -eq 0 ] || [ "$accepted" -ge "${verify:-0}" ]; then
    echo "FAIL: need both accepts and rejects (verify=$verify accepted=$accepted)"; fail=1
fi
if [ "$(field fused fused)" != "$verify" ]; then
    echo "FAIL: fused run counted $(field fused fused) fused cycles of $verify"; fail=1
fi
if [ "$(field unfused fused)" != 0 ]; then
    echo "FAIL: unfused run counted $(field unfused fused) fused cycles"; fail=1
fi

{
    echo "model $(basename "$MODEL")"
    echo "tokens $TOKENS"
    for v in fused unfused replay; do
        echo "$v $(shasum -a 256 < "$OUT/$v.txt" | cut -c1-16) $(cat "$OUT/$v.stats")"
    done
    [ $fail = 0 ] && echo "result ok" || echo "result FAIL"
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
[ $fail = 0 ]
