#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
DST=$MODELS/GLM-5.3-DFlash2-Q8_0.gguf
HERE=$(cd "$(dirname "$0")/.." && pwd)

if [ -f "$DST" ]; then
    echo "$DST already exists" >&2
    exit 1
fi

cd "$HERE/engine"
DS4_GGUF_DIR=$MODELS ./download_model.sh glm53full-dflash2 "$@"
