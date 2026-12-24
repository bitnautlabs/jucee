#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
SRC=$MODELS/Qwen3.8-Flash-Next-Q4.gguf
DST=$MODELS/Qwen3.8-Flash-Next-Q4-MixQ4KQ6K.gguf
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$HERE/engine/gguf-tools

[ -f "$SRC" ] || { echo "missing $SRC (./engine/download_model.sh qwen38-q4k)"; exit 1; }
python3 "$T/gguf_requant.py" "$SRC" "$DST" \
    --rule 'q4_k=^blk\.[0-9]+\.(attn_qkv|attn_q)\.weight$' \
    --rule 'q6_k=^blk\.[0-9]+\.(attn_gate|ssm_out|attn_output)\.weight$'
