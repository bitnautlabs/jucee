#!/bin/sh
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
make -s -C "$HERE/../supervisor" >&2
exec "$HERE/../supervisor/jucee-supervisor" "$@"
