#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/models}
SRC=${SRC:-$MODELS/DeepSeek-V4.1-Flash-1214-MXFP4-experts.gguf}
DST=${DST:-$MODELS/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf}
IMATRIX=${IMATRIX:-$MODELS/custom-quants/deepseek41-1214-calibration-32768.dat}
THREADS=${THREADS:-32}
HERE=$(cd "$(dirname "$0")/.." && pwd)

if [ ! -f "$SRC" ]; then
    echo "$SRC is not there" >&2
    exit 1
fi
if [ ! -f "$IMATRIX" ]; then
    echo "$IMATRIX is not there" >&2
    exit 1
fi
if [ -f "$DST" ]; then
    echo "$DST already exists" >&2
    exit 1
fi

TMP_LIB="$HERE/engine/gguf-tools/libds4quants.dylib"
cc -O3 -shared -fPIC "$HERE/engine/gguf-tools/quants.c" -o "$TMP_LIB" -lm -lpthread
mkdir -p "$(dirname "$DST")"
exec python3 "$HERE/engine/gguf-tools/deepseek41_mxfp4_to_q2.py" \
    --src "$SRC" \
    --dst "$DST" \
    --imatrix "$IMATRIX" \
    --quants-library "$TMP_LIB" \
    --threads "$THREADS"
