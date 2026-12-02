#!/bin/sh
set -eu

DS4_BIN=${DS4_BIN:-./ds4}
MODEL=${DS4_TEST_MODEL:?set DS4_TEST_MODEL to a GLM-5.3 Flash GGUF}
SRC=${DS4_DFLASH_SRC:?set DS4_DFLASH_SRC to the drafter checkpoint directory}
Q8=${DS4_DFLASH_Q8:?set DS4_DFLASH_Q8 to the Q8_0 drafter GGUF}
BF16=${DS4_DFLASH_BF16:?set DS4_DFLASH_BF16 to the BF16 drafter GGUF}
TOKENS=${DS4_DFLASH_TOKENS:-384}
OUT=${OUT:-./glm_dflash_out}
mkdir -p "$OUT"

prompt="$OUT/prompt.txt"
cat > "$prompt" <<'EOF'
Write a Python module that parses an INI file into nested dictionaries. Support
sections, comments starting with ';' or '#', quoted values, and line
continuations. Include docstrings and a short example at the bottom.
EOF

run() {
    label=$1; shift
    envs=""
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs="$envs $1"; shift; done
    [ $# -gt 0 ] && shift
    # shellcheck disable=SC2086
    env DS4_DFLASH_STATS=1 $envs "$DS4_BIN" --model "$MODEL" --ctx 8192 \
        --temp 0 --nothink -n "$TOKENS" --prompt-file "$prompt" "$@" \
        > "$OUT/$label.txt" 2> "$OUT/$label.log" || {
        echo "FAIL: $label run exited non-zero"; tail -5 "$OUT/$label.log"; exit 1; }
    grep -o 'generation: [0-9.]* t/s' "$OUT/$label.log" | tail -1 | \
        sed 's/generation: \([0-9.]*\) t\/s/\1/' > "$OUT/$label.tps"
}
stats() { grep 'ds4: DFlash: cycles=' "$OUT/$1.log" | tail -1; }
field() { stats "$1" | sed -n "s/.* $2=\([0-9.]*\).*/\1/p"; }

run target
run dflash -- --mtp-model "$Q8" --dflash
run keep1 DS4_DFLASH_FORCE_KEEP=1 -- --mtp-model "$Q8" --dflash
rm -rf "$OUT/dump"; mkdir -p "$OUT/dump"
run parity DS4_DFLASH_DUMP="$OUT/dump" DS4_DFLASH_DUMP_CYCLES=4 -- --mtp-model "$BF16" --dflash

fail=0
if ! cmp -s "$OUT/dflash.txt" "$OUT/keep1.txt"; then
    echo "FAIL: DFlash text differs from the keep-one-row run"; fail=1
fi
cycles=$(field dflash cycles); full=$(field dflash full)
mean=$(field dflash tokens_per_cycle)
if [ -z "$cycles" ] || [ "$cycles" -eq 0 ]; then
    echo "FAIL: the DFlash run counted no cycles"; fail=1
elif [ "${full:-0}" -eq 0 ] || [ "$full" -ge "$cycles" ]; then
    echo "FAIL: need whole and partial blocks (cycles=$cycles full=$full)"; fail=1
fi
if [ -n "$mean" ] && ! awk -v m="$mean" 'BEGIN { exit !(m >= 2.0) }'; then
    echo "FAIL: $mean tokens per cycle; a working drafter keeps more"; fail=1
fi
if ! python3 tests/dflash2_reference.py --draft "$SRC" --target "$MODEL" \
        --dump "$OUT/dump" --tol 0.01 > "$OUT/reference.txt" 2>&1; then
    echo "FAIL: the draft passes differ from the reference"; fail=1
fi
part=$(cmp "$OUT/target.txt" "$OUT/dflash.txt" 2>/dev/null | sed -n 's/.* char \([0-9]*\),.*/\1/p')

{
    echo "model $(basename "$MODEL")"
    echo "drafter $(basename "$Q8")"
    echo "tokens $TOKENS"
    for v in target dflash keep1 parity; do
        echo "$v $(shasum -a 256 < "$OUT/$v.txt" | cut -c1-16) tok/s=$(cat "$OUT/$v.tps") $(stats "$v" | sed 's/^ds4: //')"
    done
    echo "speedup $(awk -v a="$(cat "$OUT/dflash.tps")" -v b="$(cat "$OUT/target.tps")" 'BEGIN { printf "%.2fx", a / b }')"
    echo "target_vs_dflash_text ${part:+parts at char $part}${part:-identical}"
    sed 's/^/reference /' "$OUT/reference.txt"
    [ $fail = 0 ] && echo "result ok" || echo "result FAIL"
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
[ $fail = 0 ]
