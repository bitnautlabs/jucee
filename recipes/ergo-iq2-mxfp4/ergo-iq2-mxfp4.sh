#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
BASE=${BASE:-$MODELS/Ergo-IQ2_XXS-Q2_K-DenseQ8.gguf}
OUT_DIR=${OUT_DIR:-./ergo-iq2-mxfp4-build}
PREFIX=${PREFIX:-Ergo-IQ2_XXS-MXFP4-DenseQ8}
HERE=$(cd "$(dirname "$0")" && pwd)

exec python3 "$HERE/../../engine/gguf-tools/ergo_fresh_mux.py" \
    --base "$BASE" \
    --out-dir "$OUT_DIR" \
    --prefix "$PREFIX" "$@"
