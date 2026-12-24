#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
HF_SRC=${HF_SRC:-$MODELS/hf/Qwen3.8-Flash-Next}
REV=de4b8e4d43b917e7706784d8bb445c9af86a3540
SRC=$MODELS/Qwen3.8-Flash-Next-Q4.gguf
WORK=${WORK:-$MODELS/work/qwen38-iq2xxs-experts}
DST=$MODELS/Qwen3.8-Flash-Next-IQ2XXSImatrix-MXFP4Down-MTP.gguf
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$HERE/engine/gguf-tools

for f in "$SRC" "$HF_SRC/model.safetensors.index.json" "${IMATRIX:?IMATRIX names the imatrix file}"; do
    [ -f "$f" ] || { echo "$f is not there (the template: ./engine/download_model.sh qwen38-q4k)" >&2; exit 1; }
done
if [ -f "$DST" ]; then
    echo "$DST already exists" >&2
    exit 1
fi
make -C "$T" quants-shared
mkdir -p "$WORK"

python3 "$T/qwen4_iq2.py" quantize --source "$HF_SRC" --imatrix "$IMATRIX" \
    --library "$T/libds4quants.dylib" --experts-dir "$WORK" --threads 8
python3 "$T/qwen4_iq2.py" assemble --template "$SRC" --experts-dir "$WORK" --out "$DST.main"

if python3 "$T/gguf_tensor_inventory.py" "$DST.main" | grep -q "disk-only n-grams"; then
    mv "$DST.main" "$DST"
else
    python3 "$T/qwen4_native_ngrams.py" --model "$DST.main" --source "$SRC" \
        --source-revision "$REV" --output "$DST"
    rm -f "$DST.main"
fi
