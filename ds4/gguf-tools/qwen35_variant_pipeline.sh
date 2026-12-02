#!/bin/bash
set -u

SIZE="${1:?usage: $0 <2b|4b> [--skip-download]}"
SKIP_DL=0
[ "${2:-}" = "--skip-download" ] && SKIP_DL=1

ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
SNAP="$ROOT/gguf-tools/data/qwen35-$SIZE"
SIZE_UP=$(echo "$SIZE" | tr 'a-z' 'A-Z')
GGUF="$ROOT/gguf/Qwen3.5-$SIZE_UP-Q4_K_M.gguf"
NAME="Qwen3.5-$SIZE_UP"
LOG=/tmp/q35_${SIZE}_pipeline.log
DISK_MIN_GIB=14
RESERVE_GIB=8

say() { echo "[$(date +%H:%M:%S)] $*"; }
die() { say "FAIL: $*"; exit 1; }

cd "$ROOT/gguf-tools" || die "no gguf-tools"

free_kib=$(df -k /System/Volumes/Data | awk 'NR==2{print $4}')
free_gib=$((free_kib / 1048576))
say "disk free: ${free_gib} GiB (floor ${DISK_MIN_GIB})"
[ "$free_gib" -ge "$DISK_MIN_GIB" ] || die "insufficient disk before start"

if [ "$SKIP_DL" -eq 0 ]; then
    say "downloading official snapshot $SIZE ..."
    hf download "Qwen/Qwen3.5-$SIZE_UP" --local-dir "$SNAP" >/tmp/q35_${SIZE}_dl.log 2>&1 \
        || die "hf download failed (see /tmp/q35_${SIZE}_dl.log)"
    say "snapshot on disk"
fi
[ -f "$SNAP/config.json" ] || die "no snapshot at $SNAP"

for f in tokenizer.json vocab.json merges.txt tokenizer_config.json chat_template.jinja; do
    a=$(shasum -a 256 "data/qwen35-08b/$f" 2>/dev/null | cut -c1-16)
    b=$(shasum -a 256 "$SNAP/$f" 2>/dev/null | cut -c1-16)
    [ -n "$a" ] && [ "$a" = "$b" ] && say "tokenizer $f: SAME as 0.8B" \
        || say "tokenizer $f: DIFFERS from 0.8B (watch for contract gaps)"
done

python3 - "$SNAP" <<'PY' || die "config summary failed"
import json, sys
t = json.load(open(sys.argv[1] + "/config.json"))
t = t.get("text_config", t)
keys = ("hidden_size", "intermediate_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "head_dim",
        "vocab_size", "full_attention_interval", "linear_conv_kernel_dim",
        "linear_key_head_dim", "linear_num_value_heads")
for k in keys:
    print(f"config {k} = {t.get(k)}")
mix = {x: t["layer_types"].count(x) for x in set(t["layer_types"])}
print("config layer mix =", mix)
PY

python3 qwen35_manifest.py "$SNAP" || die "manifest contract rejected snapshot"

python3 qwen35_convert.py --hf "$SNAP" --dry-run 2>/dev/null | grep -E "^file_bytes" \
    || die "dry-run failed"
python3 qwen35_convert.py --hf "$SNAP" --out "$GGUF" --artifact q4km \
    --reserve-gib "$RESERVE_GIB" >/tmp/q35_${SIZE}_convert.log 2>&1 \
    || die "convert failed (see /tmp/q35_${SIZE}_convert.log)"
ls -la "$GGUF"
say "converted"

python3 qwen35_validate_gguf.py --hf "$SNAP" --gguf "$GGUF" --artifact q4km \
    --verify-payload >/tmp/q35_${SIZE}_validate.log 2>&1 \
    || { tail -5 /tmp/q35_${SIZE}_validate.log; die "payload validation failed"; }
grep -E "^validated|payloads matched" /tmp/q35_${SIZE}_validate.log

printf 'The old lighthouse keeper kept a ledger of every ship that passed after dark, writing the hour, the bearing, and the colour of its lights. One winter the ink froze, and he switched to pencil, and his notes grew fainter each week until the whole season was a grey whisper on damp paper. Spring brought a supply boat and a crate of ink, but the keeper discovered he no longer remembered which shade he had used for friendly vessels and which for smugglers. He started again from the first page, copying what he could, inventing only where the paper had gone blank.' > /tmp/q35_${SIZE}_probe.txt

say "gate: quality probe"
/usr/bin/time -l "$ROOT/tests/qwen_native_quality" --model "$GGUF" \
    --prompt-file /tmp/q35_${SIZE}_probe.txt --target-syntax auto --chunk 64 \
    --delimiter '[...]' --keep 0.5 --out /tmp/q35_${SIZE}_probe.out \
    --scores /tmp/q35_${SIZE}_scores.json >/tmp/q35_${SIZE}_probe.log 2>&1 \
    || { grep -E "unsupported|error" /tmp/q35_${SIZE}_probe.log | head -3; die "quality probe failed"; }
grep -E "arch:|quality result|maximum resident" /tmp/q35_${SIZE}_probe.log

say "gate: lifecycle determinism (two runs)"
for run in 1 2; do
    DS4_LC_HASH=1 "$ROOT/tests/test_qwen_lifecycle" "$GGUF" \
        >/tmp/q35_${SIZE}_lc_$run.log 2>&1 \
        || die "lifecycle run $run failed"
done
grep LCHASH /tmp/q35_${SIZE}_lc_1.log | sort | uniq -c
if diff <(grep LCHASH /tmp/q35_${SIZE}_lc_1.log | sort) \
        <(grep LCHASH /tmp/q35_${SIZE}_lc_2.log | sort) >/dev/null; then
    say "lifecycle hashes DETERMINISTIC across runs"
else
    die "lifecycle hashes diverged between runs"
fi
grep -c PASS /tmp/q35_${SIZE}_lc_1.log | grep -qx 6 || grep -E "PASS|FAIL" /tmp/q35_${SIZE}_lc_1.log | tail -2

say "gate: spec-prefill-native"
"$ROOT/tests/test_spec_prefill_native" "$GGUF" \
    >/tmp/q35_${SIZE}_spn.log 2>&1 || die "spec-prefill-native failed"
tail -1 /tmp/q35_${SIZE}_spn.log

free_kib=$(df -k /System/Volumes/Data | awk 'NR==2{print $4}')
say "PIPELINE COMPLETE: $NAME validated; disk free now $((free_kib / 1048576)) GiB"
