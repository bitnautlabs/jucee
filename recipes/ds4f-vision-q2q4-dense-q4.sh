#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
FAMILY=${FAMILY:-attention-proj}
HF_SRC=${HF_SRC:-$MODELS/hf/DeepSeek-V4-Flash-Vision-Exp}
REV=e46e16bf6035c6f317eb2ac7458eb0362926d402
SRC=$MODELS/DeepSeek-V4-Flash-Vision-Exp-Layers37-42Q4KExperts-OtherExpertLayersIQ2XXSGateUp-Q2KDown-AProjQ8-SExpQ8-OutQ8.gguf
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$HERE/engine/gguf-tools
case $FAMILY in
    attention-proj) NAME=AProj ;;
    shared) NAME=SExp ;;
    output) NAME=Out ;;
    *) echo "FAMILY is attention-proj, shared or output" >&2; exit 1 ;;
esac
DST=$MODELS/DeepSeek-V4-Flash-Vision-Exp-Q2Q4Mix-${NAME}Q4K.gguf

for f in "$SRC" "$HF_SRC/model.safetensors.index.json"; do
    [ -f "$f" ] || { echo "$f is not there (the template: ./engine/download_model.sh ds4f-vision-q2-q4; the source: HF_SRC)" >&2; exit 1; }
done
if [ -f "$DST" ]; then
    echo "$DST already exists" >&2
    exit 1
fi
[ -n "${IMATRIX:-}" ] && [ ! -f "$IMATRIX" ] && { echo "$IMATRIX is not there" >&2; exit 1; }
make -C "$T" deepseek4-quantize

Q() { "$T/deepseek4-quantize" --hf "$HF_SRC" --template "$SRC" --source-revision "$REV" \
        ${IMATRIX:+--imatrix "$IMATRIX"} "$@"; }
for tensor in blk.0.ffn_gate_exps.weight blk.40.ffn_down_exps.weight; do
    out=$(Q --compare-tensor "$tensor")
    g=$(echo "$out" | sed -n 's/^generated_fnv1a64: //p')
    r=$(echo "$out" | sed -n 's/^reference_fnv1a64: //p')
    if [ -z "$g" ] || [ "$g" != "$r" ]; then
        echo "$tensor does not regenerate as the template's ($g against $r): the experts would change too" >&2
        exit 1
    fi
done
plan=$(Q --$FAMILY q4_k --dry-run)
changes=$(echo "$plan" | grep -c '^type_change:' || true)
experts=$(echo "$plan" | grep '^type_change:' | grep -c '_exps\.weight' || true)
if [ "$changes" = 0 ] || [ "$experts" != 0 ]; then
    echo "the plan changes $changes tensors, $experts of them routed experts" >&2
    exit 1
fi
echo "$plan" | grep -E '^(type_changes|approx_file_bytes):'
Q --$FAMILY q4_k --out "$DST"
