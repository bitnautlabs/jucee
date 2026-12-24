#!/bin/sh
set -eu

MODELS=${MODELS:-$HOME/models}
SRC=${SRC:-$MODELS/DeepSeek-V4.1-Flash-1214-MXFP4-experts.gguf}
DST=${DST:-$MODELS/custom-quants/deepseek41-1214-calibration-32768.dat}
DS4_BIN=${DS4_BIN:-/Applications/Jucee.app/Contents/Resources/ds4}
CTX=${CTX:-4096}
MAX_TOKENS=${MAX_TOKENS:-32768}
INTERLEAVE=${INTERLEAVE:-1}
HERE=$(cd "$(dirname "$0")/.." && pwd)
DATASET=${DATASET:-$HERE/engine/gguf-tools/imatrix/dataset/rendered_prompts.txt}

if [ ! -f "$SRC" ]; then
    echo "$SRC is not there" >&2
    exit 1
fi
if [ ! -f "$DATASET" ]; then
    echo "$DATASET is not there" >&2
    exit 1
fi
if [ ! -x "$DS4_BIN" ]; then
    echo "$DS4_BIN is not executable" >&2
    exit 1
fi

mkdir -p "$(dirname "$DST")"
RUN_DATASET=$DATASET
if [ "$INTERLEAVE" = "1" ]; then
    RUN_DATASET="${DST}.prompts.txt"
    python3 - "$DATASET" "$RUN_DATASET" <<'PY'
import collections, re, sys
src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()
marker = re.compile(r"(?m)^===== DS4_IMATRIX_PROMPT [^\n]+ =====\n")
matches = list(marker.finditer(text))
buckets = collections.OrderedDict()
for i, m in enumerate(matches):
    end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
    block = text[m.start():end].strip() + "\n\n"
    parts = m.group(0).split()
    cat = parts[3] if len(parts) > 3 else "other"
    mode = parts[4] if len(parts) > 4 else "default"
    buckets.setdefault((cat, mode), []).append(block)
out = []
keys = list(buckets.keys())
idx = 0
while keys:
    next_keys = []
    for k in keys:
        arr = buckets[k]
        if idx < len(arr):
            out.append(arr[idx])
            if idx + 1 < len(arr):
                next_keys.append(k)
    keys = next_keys
    idx += 1
with open(dst, "w", encoding="utf-8") as fp:
    fp.writelines(out)
print(f"interleaved {len(out)} prompts across {len(buckets)} (category, mode) buckets -> {dst}", flush=True)
PY
fi

cd "$(dirname "$DS4_BIN")"
"$DS4_BIN" \
    -m "$SRC" \
    --metal \
    --ssd-streaming \
    --ctx "$CTX" \
    --imatrix-dataset "$RUN_DATASET" \
    --imatrix-out "$DST" \
    --imatrix-max-tokens "$MAX_TOKENS"
if [ "$INTERLEAVE" = "1" ]; then
    rm -f "$RUN_DATASET"
fi
