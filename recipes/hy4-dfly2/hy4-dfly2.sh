#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
case "${1:-}" in
    "") WEIGHTS=Q8_0 ;;
    --bf16) WEIGHTS=BF16 ;;
    *) echo "usage: $0 [--bf16]" >&2; exit 2 ;;
esac
[ $# -le 1 ] || { echo "usage: $0 [--bf16]" >&2; exit 2; }
DST=$MODELS/Hy4-flash-DFly2-$WEIGHTS.gguf
HERE=$(cd "$(dirname "$0")" && pwd)
URL=https://huggingface.co/tencent/Hy4-flash/resolve/main
CONFIG=$MODELS/Hy4-flash-config.json
SHARD=$MODELS/Hy4-flash-model-00148-of-00148.safetensors
SHARD_BYTES=1691383434

if [ -f "$DST" ]; then
    echo "$DST already exists" >&2
    exit 1
fi

mkdir -p "$MODELS"
curl -fL -o "$CONFIG" "$URL/config.json"
if [ "$(stat -f %z "$SHARD" 2>/dev/null || stat -c %s "$SHARD" 2>/dev/null || echo 0)" != "$SHARD_BYTES" ]; then
    curl -fL -C - -o "$SHARD" "$URL/model-00148-of-00148.safetensors"
fi
size=$(stat -f %z "$SHARD" 2>/dev/null || stat -c %s "$SHARD")
if [ "$size" != "$SHARD_BYTES" ]; then
    echo "$SHARD is $size bytes, expected $SHARD_BYTES" >&2
    exit 1
fi

python3 "$HERE/../../engine/gguf-tools/dfly2_convert.py" "$CONFIG" "$SHARD" "$DST" "$@"
