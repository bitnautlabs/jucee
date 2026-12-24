#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
DST=$MODELS/Muse-Spark-Open-DFlash2-Q8_0.gguf
HERE=$(cd "$(dirname "$0")/.." && pwd)
URL=https://huggingface.co/jucee/Muse-Spark-Open-DFlash2/resolve/main
SRC=$MODELS/Muse-Spark-Open-DFlash2-checkpoint
WEIGHTS=$SRC/model.safetensors
WEIGHTS_BYTES=8768333792

[ $# -eq 0 ] || { echo "usage: $0" >&2; exit 2; }
if [ -f "$DST" ]; then
    echo "$DST already exists" >&2
    exit 1
fi

mkdir -p "$SRC"
curl -fL -o "$SRC/config.json" "$URL/config.json"
if [ "$(stat -f %z "$WEIGHTS" 2>/dev/null || stat -c %s "$WEIGHTS" 2>/dev/null || echo 0)" != "$WEIGHTS_BYTES" ]; then
    curl -fL -C - -o "$WEIGHTS" "$URL/model.safetensors"
fi
size=$(stat -f %z "$WEIGHTS" 2>/dev/null || stat -c %s "$WEIGHTS")
if [ "$size" != "$WEIGHTS_BYTES" ]; then
    echo "$WEIGHTS is $size bytes, expected $WEIGHTS_BYTES" >&2
    exit 1
fi

python3 "$HERE/engine/gguf-tools/dflash2_convert.py" "$SRC" "$DST" --q8 --name Muse-Spark-Open-DFlash2
