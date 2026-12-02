#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_NATIVE=gguf/Qwen3.5-0.8B-Q4_K_M.gguf
MODEL_MLX="${DS4_ORACLE_MLX:-$HOME/.omlx/models/mlx-community/Qwen3.5-0.8B-MLX-4bit}"
FIX=tests/long_context_c_review_prompt.txt
GEN=tests/generate_long_context_c_review_prompt.py
OUT=/tmp/c_review_gate
mkdir -p "$OUT"
fail=0

python3 "$GEN" "$OUT/regen.txt" >/dev/null
if cmp -s "$FIX" "$OUT/regen.txt"; then
  echo "PASS fixture regenerates byte-identically ($(wc -c <"$FIX") B)"
else
  echo "FAIL fixture not byte-reproducible"; fail=1
fi

run_policy () {
  local tag=$1 chunk=$2 delim=$3
  echo "== $tag: chunk=$chunk delimiter=$delim =="
  ./tests/qwen_native_quality --model "$MODEL_NATIVE" --prompt-file "$FIX" \
    --target-syntax auto --chunk "$chunk" --delimiter "$delim" --keep 0.25 \
    --out "$OUT/native_$tag.comp.txt" --scores "$OUT/native_$tag.scores.json"
  python3 probes/sp_scorer.py --model "$MODEL_MLX" --prompt-file "$FIX" \
    --target-syntax auto --chunk "$chunk" --delimiter "$delim" --keep 0.25 \
    --out "$OUT/mlx_$tag.comp.txt" --scores "$OUT/mlx_$tag.scores.json"
  python3 tests/qwen_quality_gate.py --fixture "c-review-$tag" \
    --prompt "$FIX" --mlx-scores "$OUT/mlx_$tag.scores.json" \
    --native-scores "$OUT/native_$tag.scores.json" \
    --mlx-output "$OUT/mlx_$tag.comp.txt" --native-output "$OUT/native_$tag.comp.txt" \
    --out "$OUT/gate_$tag.json"
  python3 - "$OUT/gate_$tag.json" "$OUT/native_$tag.comp.txt" "$OUT/mlx_$tag.comp.txt" <<'PY'
import json,sys
rep=json.load(open(sys.argv[1]))
jacc=rep["comparison"]["selected_byte_jaccard"]
print("  gate report:",sys.argv[1])
print(f"  selected-byte jaccard: {jacc:.4f}  "
      f"(native recall {rep['comparison']['native_selected_byte_recall']:.4f})")
if jacc < 0.5:
    print("  FAIL selection jaccard below 0.5 floor"); sys.exit(1)
sent=["pct = strtod(","return ratio / total;","bad number: %s","scrub_filter_pct",
      "errno=0","ERANGE","SUSPECT","report_scrub_status"]
for f in sys.argv[2:]:
    t=open(f).read()
    missing=[s for s in sent if s not in t]
    if missing:
        print(f"  FAIL sentinels lost in {f}: {missing}"); sys.exit(1)
    print(f"  sentinels survive {f.split('/')[-1]}: all 8")
PY
}

run_policy c2 32 "[...]" || fail=1
run_policy c3 128 "// omitted" || fail=1

if [ -n "${DS4_TARGET_CMD:-}" ]; then
  echo "== optional target diagnosis (DS4_TARGET_CMD set) =="
  for tag in c2 c3; do
    ans="$($DS4_TARGET_CMD "$OUT/native_$tag.comp.txt")"
    echo "$ans" > "$OUT/answer_$tag.txt"
    if echo "$ans" | grep -q "BUG: scrub_filter_pct" && echo "$ans" | grep -Eqi "errno=0|ERANGE"; then
      echo "  PASS diagnosis $tag"
    else
      echo "  FAIL diagnosis $tag: $ans"; fail=1
    fi
  done
else
  echo "note: target diagnosis skipped (needs production GGUF; set DS4_TARGET_CMD)"
fi

[ $fail -eq 0 ] && echo "C-REVIEW GATE PASS" || { echo "C-REVIEW GATE FAIL"; exit 1; }
