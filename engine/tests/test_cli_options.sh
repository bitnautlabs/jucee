#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")/.."

PASS=0
FAIL=0
LOG=$(mktemp)

ok()   { PASS=$((PASS+1)); echo "ok $1"; }
fail() { FAIL=$((FAIL+1)); echo "FAIL $1"; }

assert_grep() {
    if grep -q -- "$2" "$3" 2>/dev/null; then ok "$1"; else
        fail "$1 (pattern not in $3)"
        echo "    --- content of $3 ---"
        head -20 "$3" | sed 's/^/    /'
    fi
}

assert_not_grep() {
    if grep -q -- "$2" "$3" 2>/dev/null; then
        fail "$1 (obsolete pattern found in $3)"
    else
        ok "$1"
    fi
}

BINS=(./ds4 ./jucee-engine ./ds4-bench ./ds4-agent)
NAMES=(ds4 jucee-engine ds4-bench ds4-agent)

for i in "${!BINS[@]}"; do
    name=${NAMES[$i]}; bin=${BINS[$i]}
    if [ ! -x "$bin" ]; then
        fail "$name not built — skipping help check"
        continue
    fi
    "$bin" --help > "$LOG" 2>&1 || true
    assert_grep "$name --help offers --metal | --cpu" "--metal | --cpu" "$LOG"
    for gone in --cuda --rocm --gpu-vram --gpu-devices --cuda-tensor-parallel; do
        assert_not_grep "$name --help omits $gone" "$gone" "$LOG"
    done
    if grep -qiE "cuda|rocm" "$LOG"; then
        fail "$name --help still names CUDA or ROCm"
        grep -iE "cuda|rocm" "$LOG" | head -5 | sed 's/^/    /'
    else
        ok "$name --help names neither CUDA nor ROCm"
    fi
    if [ "$name" != "ds4-bench" ]; then
        "$bin" --help runtime > "$LOG" 2>&1 || true
        assert_grep "$name --help runtime mentions --mtp" \
            "--mtp" "$LOG"
        assert_grep "$name --help runtime mentions --mtp-model" \
            "--mtp-model" "$LOG"
        assert_grep "$name --help runtime mentions --mtp-exact-sampling" \
            "mtp-exact-sampling" "$LOG"
        assert_not_grep "$name --help runtime omits --glm-mtp" \
            "--glm-mtp" "$LOG"
    else
        "$bin" --help runtime > "$LOG" 2>&1 || true
        assert_grep "$name --help runtime mentions --mtp-model" \
            "--mtp-model FILE" "$LOG"
        assert_grep "$name --help runtime mentions --dspark" "--dspark" "$LOG"
        assert_grep "$name --help runtime mentions --dspark-confidence" \
            "--dspark-confidence" "$LOG"
    fi
    if [ "$name" = "ds4" ]; then
        "$bin" --help distributed > "$LOG" 2>&1 || true
        assert_grep "$name --help distributed mentions --tensor-parallel-token-prefill" \
            "tensor-parallel-token-prefill" "$LOG"
        if grep -v -- "--tp-workers" "$LOG" | grep -q -- "--tp-"; then
            fail "$name --help distributed omits old --tp spellings"
        else
            ok "$name --help distributed omits old --tp spellings"
        fi
    fi
done

if [ -x ./ds4-eval ]; then
    ./ds4-eval --help runtime > "$LOG" 2>&1 || true
    assert_grep "ds4-eval --help runtime mentions --mtp-model" \
        "--mtp-model" "$LOG"
    ./ds4-eval --mtp-model /dev/null -m /dev/null --questions 1 \
        > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] && ! grep -q "unknown option" "$LOG"; then
        ok "ds4-eval parses --mtp-model"
    else
        fail "ds4-eval rejected --mtp-model in option parsing"
    fi
    ./ds4-eval --mtp /dev/null -m /dev/null --questions 1 > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] && grep -q "unknown option" "$LOG"; then
        ok "ds4-eval rejects obsolete --mtp FILE spelling"
    else
        fail "ds4-eval retained obsolete --mtp FILE spelling"
    fi

    ./ds4-eval --metal --tensor-parallel --role coordinator \
        --listen 127.0.0.1 9911 --transport tcp \
        --tensor-parallel-token-prefill --debug-hash 2 \
        --rdma-device rdma-test --rdma-gid-index 0 \
        -m /dev/null --questions 1 > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] &&
       grep -qE "model file is too small|another ds4 process is already running" "$LOG" &&
       ! grep -q "unknown option" "$LOG"; then
        ok "ds4-eval tensor-parallel coordinator options reach model loading"
    else
        fail "ds4-eval tensor-parallel coordinator options did not reach model loading"
        head -10 "$LOG" | sed 's/^/    /'
    fi

    ./ds4-eval --metal --tensor-parallel --role worker \
        --coordinator 127.0.0.1 9911 -m /dev/null > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] && grep -q "serving mode; start workers with ./ds4" "$LOG"; then
        ok "ds4-eval tensor-parallel worker directs users to ds4"
    else
        fail "ds4-eval tensor-parallel worker returned the wrong error"
        head -10 "$LOG" | sed 's/^/    /'
    fi
fi

if [ -x ./ds4-bench ]; then
    ./ds4-bench --dspark --dspark-confidence 0 --mtp-model /dev/null \
        -m /dev/null --prompt-file /dev/null > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] && ! grep -q "unknown option" "$LOG"; then
        ok "ds4-bench parses basic DSpark options"
    else
        fail "ds4-bench rejected basic DSpark options in option parsing"
    fi

    ./ds4-bench --dspark -m /dev/null --prompt-file /dev/null > "$LOG" 2>&1
    rc=$?
    if [ $rc -eq 2 ] && grep -q -- \
        "--dspark requires --mtp-model FILE" "$LOG"; then
        ok "ds4-bench requires a DSpark support model"
    else
        fail "ds4-bench did not reject --dspark without --mtp-model"
    fi
fi

for i in 0 1 3; do
    name=${NAMES[$i]}; bin=${BINS[$i]}
    [ -x "$bin" ] || continue
    "$bin" --mtp-exact-sampling --mtp-model /dev/null -m /dev/null \
        > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] && ! grep -q "unknown option" "$LOG"; then
        ok "$name parses --mtp-exact-sampling"
    else
        fail "$name rejected --mtp-exact-sampling in option parsing"
    fi
done

for i in 0 1 3; do
    name=${NAMES[$i]}; bin=${BINS[$i]}
    [ -x "$bin" ] || continue
    for flag in --mtp --mtp-timing; do
        "$bin" "$flag" -m /dev/null > "$LOG" 2>&1
        rc=$?
        if [ $rc -ne 0 ] && ! grep -q "unknown option" "$LOG"; then
            ok "$name parses $flag"
        else
            fail "$name rejected $flag in option parsing"
        fi
    done
    for flag in --glm-mtp --glm-mtp-timing; do
        "$bin" "$flag" -m /dev/null > "$LOG" 2>&1
        rc=$?
        if [ $rc -ne 0 ] && grep -q "unknown option" "$LOG"; then
            ok "$name rejects obsolete $flag"
        else
            fail "$name retained obsolete $flag"
        fi
    done
done

for i in 0 1 3; do
    name=${NAMES[$i]}; bin=${BINS[$i]}
    [ -x "$bin" ] || continue
    "$bin" --dspark-exact-sampling -m /dev/null > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] && grep -q "unknown option" "$LOG"; then
        ok "$name rejects provisional --dspark-exact-sampling"
    else
        fail "$name retained provisional --dspark-exact-sampling"
    fi
done

for i in "${!BINS[@]}"; do
    name=${NAMES[$i]}; bin=${BINS[$i]}
    [ -x "$bin" ] || continue
    extra=""
    [ "$name" = "ds4-bench" ] && extra="--prompt-file /dev/null"
    for flag in --cuda --rocm "--gpu-vram 40" "--gpu-devices 0" --cuda-tensor-parallel; do
        "$bin" $flag -m /dev/null $extra > "$LOG" 2>&1
        rc=$?
        if [ $rc -ne 0 ] && grep -q "unknown option: ${flag%% *}" "$LOG"; then
            ok "$name rejects removed ${flag%% *}"
        else
            fail "$name did not reject removed ${flag%% *} as an unknown option (rc=$rc)"
            head -5 "$LOG" | sed 's/^/    /'
        fi
    done
done
if [ -x ./ds4-eval ]; then
    for flag in --cuda --rocm; do
        ./ds4-eval $flag -m /dev/null --questions 1 > "$LOG" 2>&1
        rc=$?
        if [ $rc -ne 0 ] && grep -q "unknown option: $flag" "$LOG"; then
            ok "ds4-eval rejects removed $flag"
        else
            fail "ds4-eval did not reject removed $flag as an unknown option (rc=$rc)"
        fi
    done
fi

BACKEND_BINS=(./ds4 ./jucee-engine ./ds4-bench ./ds4-agent ./ds4-eval)
BACKEND_NAMES=(ds4 jucee-engine ds4-bench ds4-agent ds4-eval)
for i in "${!BACKEND_BINS[@]}"; do
    name=${BACKEND_NAMES[$i]}; bin=${BACKEND_BINS[$i]}
    [ -x "$bin" ] || continue
    for backend in cuda rocm; do
        "$bin" --backend "$backend" -m /dev/null > "$LOG" 2>&1
        rc=$?
        if [ $rc -eq 2 ] && grep -q "backends are: metal, cpu" "$LOG"; then
            ok "$name --backend $backend is refused, naming metal and cpu"
        else
            fail "$name --backend $backend was not refused with the metal/cpu list (rc=$rc)"
            head -5 "$LOG" | sed 's/^/    /'
        fi
    done
    "$bin" --backend metal -m /dev/null > "$LOG" 2>&1
    if grep -qE "unknown option|invalid backend|invalid value for --backend|valid( server)? backends are" "$LOG"; then
        fail "$name --backend metal was refused while parsing"
        head -5 "$LOG" | sed 's/^/    /'
    else
        ok "$name --backend metal parses"
    fi
done

if [ -x ./ds4 ]; then
    ./ds4 --metal --tensor-parallel --role coordinator --listen 127.0.0.1 9911 \
        --layers 0:1 -m /dev/null > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] && grep -q "splits layers by world" "$LOG"; then
        ok "tensor parallel rejects explicit layer slices"
    else
        fail "tensor parallel accepted --layers or returned the wrong error"
    fi

    ./ds4 --tensor-parallel --role worker -m /dev/null > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] && grep -q "requires --coordinator HOST PORT" "$LOG"; then
        ok "tensor-parallel worker requires coordinator address"
    else
        fail "tensor-parallel worker returned the wrong missing-address error"
    fi

    ./ds4 --metal --tensor-parallel --role coordinator --listen 127.0.0.1 9911 \
        --transport tcp --tensor-parallel-token-prefill --debug-hash 2 \
        --rdma-device rdma-test --rdma-gid-index 0 \
        --inspect -m /dev/null > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] &&
       grep -qE "model file is too small|another ds4 process is already running" "$LOG" &&
       ! grep -q "requires --layers" "$LOG"; then
        ok "tensor-parallel common options reach model loading"
    else
        fail "tensor-parallel common options did not reach model loading"
    fi

    for old_arg in \
        "--tp-coordinator 9911" \
        "--tp-lead 9911" \
        "--tp-coordinator-host 127.0.0.1" \
        "--tp-lead-host 127.0.0.1" \
        "--tp-worker 127.0.0.1 9911" \
        "--tp-transport tcp" \
        "--tp-debug-hash 2" \
        "--tp-token-prefill"
    do
        ./ds4 $old_arg -m /dev/null > "$LOG" 2>&1
        rc=$?
        if [ $rc -ne 0 ] && grep -q "unknown option" "$LOG"; then
            ok "obsolete ${old_arg%% *} is rejected"
        else
            fail "obsolete ${old_arg%% *} was not rejected"
        fi
    done
fi

if [ -x ./ds4-agent ]; then
    ./ds4-agent --metal --non-interactive -p test \
        -m /dev/null > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] && ! grep -q "unknown option" "$LOG"; then
        ok "ds4-agent parses advertised --metal"
    else
        fail "ds4-agent rejected advertised --metal"
    fi

    ./ds4-agent --metal --tensor-parallel --role coordinator \
        --listen 127.0.0.1 9911 --transport tcp \
        --tensor-parallel-token-prefill --debug-hash 2 \
        --rdma-device rdma-test --rdma-gid-index 0 \
        --non-interactive -p test -m /dev/null > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] &&
       grep -qE "model file is too small|another ds4 process is already running" "$LOG" &&
       ! grep -q "unknown option" "$LOG"; then
        ok "ds4-agent tensor-parallel coordinator options reach model loading"
    else
        fail "ds4-agent tensor-parallel coordinator options did not reach model loading"
        head -10 "$LOG" | sed 's/^/    /'
    fi

    ./ds4-agent --metal --tensor-parallel --role worker \
        --coordinator 127.0.0.1 9911 -m /dev/null > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] && grep -q "serving mode; start workers with ./ds4" "$LOG"; then
        ok "ds4-agent tensor-parallel worker directs users to ds4"
    else
        fail "ds4-agent tensor-parallel worker returned the wrong error"
        head -10 "$LOG" | sed 's/^/    /'
    fi

    PROMPT_FILE=$(mktemp)
    printf 'prompt file parser smoke\n' > "$PROMPT_FILE"
    ./ds4-agent --non-interactive --prompt-file "$PROMPT_FILE" \
        --raw-prompt -m /dev/null > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] &&
       grep -qE "model file is too small|another ds4 process is already running" "$LOG" &&
       ! grep -q "unknown option" "$LOG"; then
        ok "ds4-agent --prompt-file reaches model loading"
    else
        fail "ds4-agent --prompt-file did not reach model loading"
        head -10 "$LOG" | sed 's/^/    /'
    fi

    ./ds4-agent --non-interactive -p inline --prompt-file "$PROMPT_FILE" \
        -m /dev/null > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] && grep -q "specify only one" "$LOG"; then
        ok "ds4-agent rejects two initial prompt sources"
    else
        fail "ds4-agent accepted two initial prompt sources"
    fi
    rm -f "$PROMPT_FILE"
fi

if [ -x ./jucee-engine ]; then
    ./jucee-engine --batch-plain-from 3 -m /dev/null > "$LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ] &&
       grep -qE "model file is too small|another ds4 process is already running" "$LOG" &&
       ! grep -q "unknown option" "$LOG"; then
        ok "jucee-engine --batch-plain-from reaches model loading"
    else
        fail "jucee-engine --batch-plain-from did not reach model loading"
        head -10 "$LOG" | sed 's/^/    /'
    fi

    ./jucee-engine --batch-plain-from -1 -m /dev/null > "$LOG" 2>&1
    rc=$?
    if [ $rc -eq 2 ] && grep -q "invalid value for --batch-plain-from" "$LOG"; then
        ok "jucee-engine refuses a negative --batch-plain-from"
    else
        fail "jucee-engine accepted a negative --batch-plain-from"
        head -10 "$LOG" | sed 's/^/    /'
    fi
fi

rm -f "$LOG"

echo ""
echo "test_cli_options: PASS=$PASS FAIL=$FAIL"
if [ $FAIL -gt 0 ]; then
    exit 1
fi
exit 0
