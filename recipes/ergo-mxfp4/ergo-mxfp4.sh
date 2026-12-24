#!/bin/sh
set -eu

WORKDIR=${WORKDIR:-./ergo-mxfp4-build}
HERE=$(cd "$(dirname "$0")" && pwd)

python3 "$HERE/../../engine/gguf-tools/ergo_mxfp4_convert.py" --workdir "$WORKDIR" "$@"
