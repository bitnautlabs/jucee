#!/bin/sh
set -eu

SOURCE_DIR=${SOURCE_DIR:-./Muse-Spark-Open-MXFP4/source}
OUTPUT_DIR=${OUTPUT_DIR:-./Muse-Spark-Open-MXFP4}
HERE=$(cd "$(dirname "$0")" && pwd)

python3 "$HERE/../../engine/gguf-tools/muse_spark_mxfp4_convert.py" \
    --source-dir "$SOURCE_DIR" \
    --output-dir "$OUTPUT_DIR" "$@"
