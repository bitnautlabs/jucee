#!/bin/sh
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
WORKDIR=${WORKDIR:-$HOME/jucee-work/sessions/mistral5-m1/convert-build}
OUT=${OUT:-${DST:-$HOME/Models/custom-quants/Mistral-5-Nano-95B-MXFP4.gguf}}
REV=${REV:-main}

exec python3 "$HERE/../engine/gguf-tools/mistral5_mxfp4_convert.py" \
    --workdir "$WORKDIR" --out "$OUT" --revision "$REV" "$@"
