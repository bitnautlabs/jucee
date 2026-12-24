#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
SRC=$MODELS/GLM-5.3-Flash-Q4_K.gguf
DST=$MODELS/GLM-5.3-Flash-Q4_K-AttnQ8.gguf
HERE=$(cd "$(dirname "$0")/.." && pwd)

if [ ! -f "$SRC" ]; then
    echo "$SRC is not there: ./engine/download_model.sh glm53-q4 fetches it" >&2
    exit 1
fi
if [ -f "$DST" ]; then
    echo "$DST already exists" >&2
    exit 1
fi

python3 "$HERE/engine/gguf-tools/gguf_bf16_to_q8_0.py" "$SRC" "$DST" \
    --match '^blk\.[0-9]+\.kda_(q|k|v|output)\.weight$' \
    --match '^output\.weight$'
