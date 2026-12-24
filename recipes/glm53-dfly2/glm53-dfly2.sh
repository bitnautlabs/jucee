#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
MODE=""
WEIGHTS="Q4_K"
case "${1:-}" in
    ""|--dense-q4) ;;
    --attn-q8) MODE="--attn-q8"; WEIGHTS="Q4_K-AttnQ8" ;;
    --q8) MODE="--q8"; WEIGHTS="Q8_0" ;;
    --bf16) MODE="--bf16"; WEIGHTS="BF16" ;;
    *) echo "usage: $0 [--attn-q8|--q8|--bf16]" >&2; exit 2 ;;
esac
[ $# -le 1 ] || { echo "usage: $0 [--attn-q8|--q8|--bf16]" >&2; exit 2; }

DST=$MODELS/GLM-5.3-Flash-DFly2-$WEIGHTS.gguf
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
SRC=${GLM53_DFLY2_SRC:-$MODELS/GLM-5.3-Flash-DFly2-B6}
URL=https://huggingface.co/AngelSlim/GLM-5.3-Flash-DFly2-B6/resolve/main

if [ -f "$DST" ]; then
    echo "$DST already exists" >&2
    exit 1
fi

mkdir -p "$MODELS" "$SRC"

need_out_kb=7340032
case "$WEIGHTS" in
    Q8_0) need_out_kb=11534336 ;;
    BF16) need_out_kb=22020096 ;;
esac
need_src_bytes=0
for shard_spec in \
    "model-00001-of-00004.safetensors:5378247000" \
    "model-00002-of-00004.safetensors:5368767356" \
    "model-00003-of-00004.safetensors:5369837284" \
    "model-00004-of-00004.safetensors:4566583192"
do
    shard=${shard_spec%:*}
    want=${shard_spec#*:}
    got=$(stat -f %z "$SRC/$shard" 2>/dev/null || stat -c %s "$SRC/$shard" 2>/dev/null || echo 0)
    if [ "$got" -lt "$want" ]; then
        need_src_bytes=$((need_src_bytes + want - got))
    fi
done
need_src_kb=$(((need_src_bytes + 1023) / 1024))
src_dev=$(df -Pk "$SRC" | awk 'NR==2 {print $1}')
out_dev=$(df -Pk "$MODELS" | awk 'NR==2 {print $1}')
src_avail_kb=$(df -Pk "$SRC" | awk 'NR==2 {print $4}')
out_avail_kb=$(df -Pk "$MODELS" | awk 'NR==2 {print $4}')
if [ "$src_dev" = "$out_dev" ]; then
    need_total_kb=$((need_src_kb + need_out_kb + 1048576))
    if [ "$out_avail_kb" -lt "$need_total_kb" ]; then
        echo "not enough free disk space on $MODELS: need ~$(((need_total_kb + 1048575) / 1048576)) GiB, have $((out_avail_kb / 1048576)) GiB (set MODELS= and GLM53_DFLY2_SRC= on a volume with room)" >&2
        exit 1
    fi
else
    if [ "$need_src_kb" -gt 0 ] && [ "$src_avail_kb" -lt $((need_src_kb + 1048576)) ]; then
        echo "not enough free disk space on $SRC: need ~$(((need_src_kb + 2097151) / 1048576)) GiB, have $((src_avail_kb / 1048576)) GiB" >&2
        exit 1
    fi
    if [ "$out_avail_kb" -lt $((need_out_kb + 1048576)) ]; then
        echo "not enough free disk space on $MODELS: need ~$(((need_out_kb + 2097151) / 1048576)) GiB, have $((out_avail_kb / 1048576)) GiB" >&2
        exit 1
    fi
fi

for f in config.json model.safetensors.index.json LICENSE README.md; do
    if [ ! -f "$SRC/$f" ]; then
        curl -fL -o "$SRC/$f" "$URL/$f"
    fi
done

for shard_spec in \
    "model-00001-of-00004.safetensors:5378247000" \
    "model-00002-of-00004.safetensors:5368767356" \
    "model-00003-of-00004.safetensors:5369837284" \
    "model-00004-of-00004.safetensors:4566583192"
do
    shard=${shard_spec%:*}
    want=${shard_spec#*:}
    path="$SRC/$shard"
    got=$(stat -f %z "$path" 2>/dev/null || stat -c %s "$path" 2>/dev/null || echo 0)
    if [ "$got" != "$want" ]; then
        curl -fL -C - -o "$path" "$URL/$shard"
    fi
    got=$(stat -f %z "$path" 2>/dev/null || stat -c %s "$path")
    if [ "$got" != "$want" ]; then
        echo "$path is $got bytes, expected $want" >&2
        exit 1
    fi
done

make -C "$ROOT/engine/gguf-tools" quants-shared
if [ -n "$MODE" ]; then
    python3 "$ROOT/engine/gguf-tools/glm53_dfly2_convert.py" "$SRC" "$DST" "$MODE" --name "GLM-5.3-Flash-DFly2-$WEIGHTS"
else
    python3 "$ROOT/engine/gguf-tools/glm53_dfly2_convert.py" "$SRC" "$DST" --name "GLM-5.3-Flash-DFly2-$WEIGHTS"
fi
