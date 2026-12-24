#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/models}
SRC=${SRC:-$MODELS/custom-quants/Mistral-5-Nano-95B-MXFP4.gguf}
W1_QUANT=${W1_QUANT:-iq2_xxs}
case "$W1_QUANT" in
    iq2_xxs) TAG=IQ2XXS ;;
    q2_k) TAG=Q2K ;;
    *) echo "W1_QUANT must be iq2_xxs or q2_k" >&2; exit 1 ;;
esac
DST=${DST:-$MODELS/custom-quants/Mistral-5-Nano-95B-${TAG}-w1.gguf}
IMATRIX=${IMATRIX:-$MODELS/custom-quants/mistral5-nano-imatrix.dat}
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
exec python3 "$HERE/engine/gguf-tools/mistral5_w1_quant.py" \
    --src "$SRC" \
    --dst "$DST" \
    --imatrix "$IMATRIX" \
    --quants-library "$TMP_LIB" \
    --w1-quant "$W1_QUANT" \
    --threads "$THREADS"
