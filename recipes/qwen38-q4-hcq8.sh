#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
SRC=$MODELS/Qwen3.8-Flash-Next-Q4.gguf
DST=$MODELS/Qwen3.8-Flash-Next-Q4-HCQ8.gguf
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$HERE/engine/gguf-tools

[ -f "$SRC" ] || { echo "missing $SRC (./engine/download_model.sh qwen38-q4k)"; exit 1; }
python3 "$T/gguf_bf16_to_q8_0.py" \
    --match '^blk\.[0-9]+\.hc_(attn|ffn)_(down|up)\.weight$' \
    "$SRC" "$DST"
