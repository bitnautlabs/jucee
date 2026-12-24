#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
GROUPS=${GROUPS:-linear-attention,full-attention}
HF_META=${HF_META:-$MODELS/hf/GLM-5.3-Flash-source-metadata}
REV=84c6a6aa9497188e15a635ba793b0f95a79b1033
SRC=$MODELS/GLM-5.3-Flash-Q2.gguf
DST=$MODELS/GLM-5.3-Flash-Q2-DenseQ4K-$(echo "$GROUPS" | tr ',' '+').gguf
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$HERE/engine/gguf-tools

if [ ! -f "$SRC" ]; then
    echo "$SRC is not there: ./engine/download_model.sh glm53-q2 fetches it" >&2
    exit 1
fi
if [ -f "$DST" ]; then
    echo "$DST already exists" >&2
    exit 1
fi
mkdir -p "$HF_META"
make -C "$T" quants-shared

python3 "$T/glm53_quantize.py" \
    --hf "$HF_META" --remote-repo zai-org/GLM-5.3-Flash --source-revision "$REV" \
    --tokenizer-template "$SRC" --baseline "$SRC" \
    --artifact q2 --dense-q4 "$GROUPS" \
    --quants-library "$T/libds4quants.dylib" --threads 8 \
    --out "$DST"

python3 "$T/glm53_validate_gguf.py" \
    --hf "$HF_META" --remote-repo zai-org/GLM-5.3-Flash --source-revision "$REV" \
    --gguf "$DST" --baseline "$SRC" \
    --artifact q2 --dense-q4 "$GROUPS"
