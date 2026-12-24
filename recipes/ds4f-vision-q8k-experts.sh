#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
HF_SRC=${HF_SRC:-$MODELS/hf/DeepSeek-V4-Flash-Vision-Exp}
REV=e46e16bf6035c6f317eb2ac7458eb0362926d402
SRC=$MODELS/DeepSeek-V4-Flash-Vision-Exp-Layers37-42Q4KExperts-OtherExpertLayersIQ2XXSGateUp-Q2KDown-AProjQ8-SExpQ8-OutQ8.gguf
DST=$MODELS/DeepSeek-V4-Flash-Vision-Exp-Q8KExperts-AProjQ8-SExpQ8-OutQ8.gguf
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$HERE/engine/gguf-tools

for f in "$SRC" "$HF_SRC/model.safetensors.index.json"; do
    [ -f "$f" ] || { echo "$f is not there (the template: ./engine/download_model.sh ds4f-vision-q2-q4; the source: HF_SRC)" >&2; exit 1; }
done
if [ -f "$DST" ]; then
    echo "$DST already exists" >&2
    exit 1
fi
make -C "$T" deepseek4-quantize
Q() { "$T/deepseek4-quantize" --hf "$HF_SRC" --template "$SRC" --source-revision "$REV" "$@"; }
plan=$(Q --experts q8_K --dry-run)
n=$(echo "$plan" | grep -ciE '^type_change: blk\.[0-9]+\.ffn_(gate|up|down)_exps\.weight .* -> q8_K$' || true)
other=$(echo "$plan" | grep '^type_change:' | grep -vc '_exps\.weight' || true)
if [ "$n" != 129 ] || [ "$other" != 0 ]; then
    echo "the plan changes $n of 129 routed expert tensors to Q8_K and $other other tensors" >&2
    exit 1
fi
echo "$plan" | grep -E '^(type_changes|approx_file_bytes):'
Q --experts q8_K --threads 8 --out "$DST"
