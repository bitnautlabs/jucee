#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/Models}
GATEUP=${GATEUP:-iq2_xxs}
DOWN=${DOWN:-q4_k}
DENSE=${DENSE:-ud}
THREADS=${THREADS:-16}
SRC_DIR=$MODELS/Muse-Spark-Open-816B-A42B-Q8_0-split
SRC=$SRC_DIR/Muse-Spark-Open-816B-A42B-Q8_0-00001-of-00010.gguf
IMATRIX=${IMATRIX:-$SRC_DIR/imatrix_unsloth.gguf}
HERE=$(cd "$(dirname "$0")/.." && pwd)
T=$HERE/engine/gguf-tools

case $GATEUP in
    iq2_xxs) GU=IQ2XXS ;;
    q2_k) GU=Q2K ;;
    *) echo "GATEUP is iq2_xxs or q2_k" >&2; exit 1 ;;
esac
case $DOWN in
    q4_k) DN=Q4K ;;
    q2_k) DN=Q2K ;;
    *) echo "DOWN is q4_k or q2_k" >&2; exit 1 ;;
esac
case $DENSE in
    ud) SUFFIX= ;;
    q4k) SUFFIX=-DenseQ4K ;;
    *) echo "DENSE is ud or q4k" >&2; exit 1 ;;
esac
DST=$MODELS/Muse-Spark-Open-816B-A42B-${GU}GateUp-${DN}Down$SUFFIX.gguf

for f in "$SRC" "$IMATRIX"; do
    [ -f "$f" ] || { echo "$f is not there (./engine/download_model.sh muse-spark-q8-split fetches both)" >&2; exit 1; }
done
if [ -f "$DST" ]; then
    echo "$DST already exists" >&2
    exit 1
fi
make -C "$T" quants-shared

if [ "$DENSE" = q4k ]; then
    DENSE_RULES="--rule q4_k=attn_q\\.|attn_output|attn_gate\\.|ffn_latent_(down|up) --rule q6_k=^output\\.weight"
else
    DENSE_RULES="--rule q6_k=attn_q\\.|attn_output|^output\\.weight"
fi

# shellcheck disable=SC2086
python3 "$T/gguf_requant.py" "$SRC" "$DST" \
    --rule "$GATEUP=ffn_(gate|up)_exps" --rule "$DOWN=ffn_down_exps" \
    $DENSE_RULES --rule "q4_k=token_embd" \
    --imatrix "$IMATRIX" --threads "$THREADS"
python3 "$T/muse_spark_validate_gguf.py" "$DST"
