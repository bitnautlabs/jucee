#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PAIRS="${1:-12}"
PROMPT="${2:-tests/long_context_story_prompt.txt}"
MODEL_NATIVE=gguf/Qwen3.5-0.8B-Q4_K_M.gguf
MODEL_MLX="${DS4_ORACLE_MLX:-$HOME/.omlx/models/mlx-community/Qwen3.5-0.8B-MLX-4bit}"
OUT=/tmp/paired_bench
mkdir -p "$OUT"

[ -f "$PROMPT" ] || { echo "missing prompt fixture $PROMPT"; exit 1; }
[ -f "$MODEL_NATIVE" ] || { echo "missing draft GGUF $MODEL_NATIVE"; exit 1; }
[ -d "$MODEL_MLX" ] || { echo "missing oracle model $MODEL_MLX"; exit 1; }

BUSY=$(pgrep -fl "jucee-engine|ds4-agent|qwen_native_quality|sp_scorer" \
       | grep -v "supervisor" || true)
if [ -n "$BUSY" ]; then
  echo "another inference process is running - sequential GPU policy, refusing:"
  echo "$BUSY"; exit 1
fi

run_native () {
  /usr/bin/time -p ./tests/qwen_native_quality --model "$MODEL_NATIVE" \
    --prompt-file "$PROMPT" --target-syntax auto --chunk 32 --delimiter '[...]' \
    --keep 0.25 --out "$1" --scores "$2" 2>&1 | awk '/^real/{print $2}'
}
run_mlx () {
  /usr/bin/time -p python3 probes/sp_scorer.py --model "$MODEL_MLX" \
    --prompt-file "$PROMPT" --target-syntax auto --chunk 32 --delimiter '[...]' \
    --keep 0.25 --out "$1" --scores "$2" 2>&1 | awk '/^real/{print $2}'
}

echo "== paired bench: $PAIRS pairs on $PROMPT ($(wc -c <"$PROMPT") B), sequential interleaved =="
: > "$OUT/pairs.tsv"
for i in $(seq 1 "$PAIRS"); do
  if [ $((i % 2)) -eq 1 ]; then first=nat; second=mlx; else first=mlx; second=nat; fi
  for leg in "$first" "$second"; do
    if [ "$leg" = nat ]; then
      t=$(run_native "$OUT/nat_$i.comp.txt" "$OUT/nat_$i.scores.json")
    else
      t=$(run_mlx "$OUT/mlx_$i.comp.txt" "$OUT/mlx_$i.scores.json")
    fi
    printf '%s\t%s\t%s\n' "$i" "$leg" "$t" >> "$OUT/pairs.tsv"
  done
  cmp -s "$OUT/nat_$i.comp.txt" "$OUT/nat_1.comp.txt" || { echo "FAIL native output drifted at pair $i"; exit 1; }
  cmp -s "$OUT/mlx_$i.comp.txt" "$OUT/mlx_1.comp.txt" || { echo "FAIL mlx output drifted at pair $i"; exit 1; }
  n=$(awk -v i="$i" '$1==i && $2=="nat"{print $3}' "$OUT/pairs.tsv" | tail -1)
  m=$(awk -v i="$i" '$1==i && $2=="mlx"{print $3}' "$OUT/pairs.tsv" | tail -1)
  echo "pair $(printf '%2d' "$i"): native ${n}s  mlx ${m}s  native/mlx $(python3 -c "print(f'{$n/$m:.3f}')")"
done

python3 - "$OUT/pairs.tsv" <<'PY'
import sys, statistics
rows = [l.split('\t') for l in open(sys.argv[1]).read().splitlines()]
pairs = {}
for i, leg, t in rows:
    pairs.setdefault(i, {})[leg] = float(t)
ratios = [p['nat'] / p['mlx'] for p in pairs.values() if 'nat' in p and 'mlx' in p]
nat = [p['nat'] for p in pairs.values() if 'nat' in p]
mlx = [p['mlx'] for p in pairs.values() if 'mlx' in p]
print(f"pairs={len(ratios)}  native hot-min(overall)={min(nat):.2f}s  mlx hot-min(overall)={min(mlx):.2f}s")
print(f"per-pair native/mlx ratio: median={statistics.median(ratios):.3f}  "
      f"min={min(ratios):.3f}  max={max(ratios):.3f}")
print(f"=> native wall = {statistics.median(ratios):.2f}x the oracle on this case "
      f"(<1 means native faster)")
PY
echo "PAIRS DONE - raw data: $OUT/pairs.tsv"
