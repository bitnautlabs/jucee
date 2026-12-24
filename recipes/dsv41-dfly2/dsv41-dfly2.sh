#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
SRC=${SRC:-$MODELS/DS-V4.1-Flash-DFly2-B6}
DST=$MODELS/DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf
HERE=$(cd "$(dirname "$0")" && pwd)
URL=https://huggingface.co/AngelSlim/DS-V4.1-Flash-DFly2-B6/resolve/main

if [ -f "$DST" ]; then
    echo "$DST already exists" >&2
    exit 1
fi

mkdir -p "$MODELS" "$SRC"
for f in config.json model.safetensors.index.json LICENSE README.md; do
    curl -fL -o "$SRC/$f" "$URL/$f"
done

download_shard() {
    file=$1
    expect=$2
    path=$SRC/$file
    size=$(stat -f %z "$path" 2>/dev/null || stat -c %s "$path" 2>/dev/null || echo 0)
    if [ "$size" != "$expect" ]; then
        curl -fL -C - -o "$path" "$URL/$file"
    fi
    size=$(stat -f %z "$path" 2>/dev/null || stat -c %s "$path")
    if [ "$size" != "$expect" ]; then
        echo "$path is $size bytes, expected $expect" >&2
        exit 1
    fi
}

download_shard model-00001-of-00004.safetensors 2735851872
download_shard model-00002-of-00004.safetensors 2735851872
download_shard model-00003-of-00004.safetensors 2735851872
download_shard model-00004-of-00004.safetensors 639969728

python3 "$HERE/../../engine/gguf-tools/dsv41_dfly2_convert.py" "$SRC" "$DST" "$@"
