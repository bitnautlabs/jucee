#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
SRC=${SRC:-$MODELS/Ergo-IQ2_XXS-Q2_K.gguf}
DST=${DST:-$MODELS/Ergo-IQ2_XXS-Q2_K-DenseQ8.gguf}
HERE=$(cd "$(dirname "$0")/.." && pwd)

if [ ! -f "$SRC" ]; then
    echo "$SRC is not there: ./engine/download_model.sh ergo-q2 fetches it" >&2
    exit 1
fi
if [ -f "$DST" ]; then
    echo "$DST already exists" >&2
    exit 1
fi

mkdir -p "$(dirname "$DST")"
python3 "$HERE/engine/gguf-tools/gguf_bf16_to_q8_0.py" "$SRC" "$DST" \
    --match '^blk\.[0-9]+\.attn_(qkv|output)\.weight$' \
    --match '^blk\.[0-9]+\.ffn_(up|down)(_shexp)?\.weight$'
