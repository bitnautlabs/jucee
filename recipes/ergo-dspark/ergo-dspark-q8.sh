#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
SRC=${SRC:-$MODELS/Amazon-Ergo-dspark}
DST=$MODELS/Ergo-DSpark-Q8.gguf
HERE=$(cd "$(dirname "$0")" && pwd)
URL=https://huggingface.co/Amazon-FMR/Ergo-dspark/resolve/main

if [ -f "$DST" ]; then
    echo "$DST already exists" >&2
    exit 1
fi

mkdir -p "$MODELS" "$SRC"
for f in config.json LICENSE.md; do
    curl -fL -o "$SRC/$f" "$URL/$f"
done

if [ ! -s "$SRC/model.safetensors" ]; then
    curl -fL -C - -o "$SRC/model.safetensors" "$URL/model.safetensors"
fi

python3 "$HERE/../../engine/gguf-tools/dspark_convert.py" --q8 --name "Amazon Ergo DSpark" "$SRC" "$DST" "$@"
