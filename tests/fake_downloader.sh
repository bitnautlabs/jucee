#!/bin/sh
set -u

OUT_DIR=${DS4_GGUF_DIR:-./gguf}

list() {
    printf 'tiny-run\tTiny model for tests, about 0.5 KB\t0.5 KB\ttests/tiny\ttiny-run.gguf\t\t1\n'
    printf 'tiny-two\tTiny model with a side file\t1 KB\ttests/tiny\ttiny-two.gguf\ttiny-two-enc.gguf\t1\n'
    printf 'tiny-side\tTiny side file, not a model\t0.1 KB\ttests/tiny\ttiny-side.gguf\t\t0\n'
    printf 'tiny-fail\tModel whose fetch fails\t\ttests/tiny\ttiny-fail.gguf\t\t1\n'
    printf 'tiny-slow\tModel that takes its time\t0.5 KB\ttests/tiny\ttiny-slow.gguf\t\t1\n'
    printf 'tiny-heavy\tLarge model scheduling fixture\t16 GiB\ttests/tiny\ttiny-heavy.gguf\t\t1\n'
    printf 'tiny-join\tModel fetched in two silent parts\t2 KB\ttests/tiny\ttiny-join.gguf\t\t1\n'
    printf 'tiny-shards\tModel fetched in two silent shards\t2 KB\ttests/tiny\ttiny-shards.gguf\t\t1\n'
    printf 'tiny-deep\tModel whose writer is a grandchild\t2 KB\ttests/tiny\ttiny-deep.gguf\t\t1\n'
    printf 'ds4f-q2\tDeepSeek V4 Flash Q2_K\t81 GiB\tantirez/deepseek-v4-gguf\tdeepseek-q2.gguf\t\t1\n'
    printf 'ds4f-dspark\tDeepSeek V4 Flash DSpark support\t5.6 GiB\tantirez/deepseek-v4-gguf\tdspark-support.gguf\t\t0\n'
    printf 'ds41f-q2\tDeepSeek V4.1 Flash 1214 calibrated Q2\t341 GiB\tjucee/DeepSeek-V4.1-Flash-GGUF\tDeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf\t\t1\n'
    printf 'ds41f-vision\tMatching V4.1 Flash vision encoder\t0.9 GiB\tjucee/DeepSeek-V4.1-Flash-GGUF\tDeepSeek-V4.1-Flash-1214-Vision.gguf\t\t0\n'
    printf 'ds41f-dfly2\tDeepSeek V4.1 Flash DFly2 drafter (MXFP4 + Q8_0 attention, Apache 2.0)\t7.5 GiB\tjucee/DeepSeek-V4.1-Flash-DFly2\tDeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf\t\t0\n'
    printf 'muse-spark-iq2xxs\tMuse Spark Open 816B-A42B, Unsloth UD-IQ2_XXS routed experts\t210 GiB\tjucee/Muse-Spark-Open-GGUF\tmuse-spark-iq2xxs.gguf\t\t1\n'
    printf 'muse-spark-dflash2\tMuse Spark Open DFlash 2 drafter\t4.4 GiB\tjucee/Muse-Spark-Open-DFlash2\tMuse-Spark-Open-DFlash2-Q8_0.gguf\t\t0\n'
    printf 'ds4f-vision-q2\tDeepSeek V4 Flash Vision Q2_K\t82 GiB\tantirez/deepseek-v4-gguf\tvision-q2.gguf\tvision-encoder.gguf\t1\n'
    printf 'ds4f-vision-encoder\tDeepSeek V4 Flash Vision encoder\t0.9 GiB\tantirez/deepseek-v4-gguf\tvision-encoder.gguf\t\t0\n'
    printf 'ds4f-vision-dspark\tDeepSeek V4 Flash Vision DSpark support\t5.6 GiB\tantirez/deepseek-v4-gguf\tvision-dspark.gguf\t\t0\n'
    printf 'qwen38-q4k\tQwen3.8 Flash Next Q4_K\t120 GiB\tjucee/Qwen3.8-Flash-Next-GGUF\tqwen-q4k.gguf\t\t1\n'
    printf 'glm53-q2\tGLM 5.3 Flash Q2\t90 GiB\tjucee/GLM-5.3-Flash-GGUF\tGLM-5.3-Flash-Q2.gguf\t\t1\n'
    printf 'glm53-vision\tGLM 5.3 Flash vision encoder\t1.1 GiB\tjucee/GLM-5.3-Flash-GGUF\tGLM-5.3-Flash-Vision-Encoder.gguf\t\t0\n'
    printf 'glm53-dfly2\tGLM 5.3 Flash DFly2 drafter\t5.5 GiB\tjucee/GLM-5.3-Flash-DFly2\tGLM-5.3-Flash-DFly2-Q4_K.gguf\t\t0\n'
    printf 'glm53-full-q2\tGLM 5.3 IQ2_XXS / Q2_K\t197 GiB\tunsloth/GLM-5.3-GGUF\tGLM-5.3-UD-IQ2_XXS.gguf\t\t1\n'
    printf 'glm53full-dflash2\tGLM 5.3 DFlash 2 drafter\t2.3 GiB\tincoai/GLM-5.3-DFlash2\tGLM-5.3-DFlash2-Q8_0.gguf\t\t0\n'
    printf 'qwen38-vision\tQwen3.8 Flash Next vision encoder\t0.6 GiB\tjucee/Qwen3.8-Flash-Next-GGUF\tqwen-mmproj.gguf\t\t0\n'
    printf 'tiny-short\tRow from an older script\t1 KB\ttests/tiny\ttiny-short.gguf\t\n'
    printf 'tiny-broken\tOnly two columns\n'
}

if [ "${1:-}" = "--list-tsv" ]; then
    [ -n "${DS4_FAKE_CALLS:-}" ] && printf 'list\n' >> "$DS4_FAKE_CALLS"
    list
    exit 0
fi

if [ "${1:-}" = "--list-tsv-parked" ]; then
    printf 'ds4f-vision-q2-q4\tDeepSeek V4 Flash Vision Q2 / Q4\t91 GiB\tantirez/deepseek-v4-gguf\tvision-q2-q4.gguf\tvision-encoder.gguf\t1\n'
    exit 0
fi

target=${1:-}
[ -n "$target" ] || { echo "usage: fake_downloader.sh TARGET|--list-tsv [--dir DIR]" >&2; exit 2; }
shift

while [ $# -gt 0 ]; do
    case "$1" in
        --dir)
            shift
            [ $# -gt 0 ] || { echo "Missing value after --dir" >&2; exit 2; }
            OUT_DIR=$1
            ;;
        --token)
            shift
            ;;
        --check)
            CHECK=1
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
    shift
done

if [ "${CHECK:-0}" = 1 ]; then
    case "$target" in
        glm53full-dflash2) drafter=GLM-5.3-DFlash2-Q8_0.gguf ;;
        muse-spark-dflash2) drafter=Muse-Spark-Open-DFlash2-Q8_0.gguf ;;
        *) exit 0 ;;
    esac
    [ -s "$OUT_DIR/$drafter" ] && exit 0
    if [ -e "$OUT_DIR/.no-numpy" ]; then
        echo "Building the DFlash 2 drafter $drafter needs Python 3 with numpy. Install it with: python3 -m pip install numpy"
        exit 3
    fi
    exit 0
fi

[ -n "${DS4_FAKE_FETCHES:-}" ] && printf '%s\n' "$target" >> "$DS4_FAKE_FETCHES"

bar() {
    printf '%s %s%%\r' "####################################################" "$1"
}

write_file() {
    mkdir -p "$OUT_DIR" 2>/dev/null
    head -c "$2" /dev/urandom > "$OUT_DIR/$1"
}

grow_file() {
    mkdir -p "$OUT_DIR" 2>/dev/null
    i=0
    while [ $i -lt $2 ]; do
        head -c "$3" /dev/urandom >> "$OUT_DIR/$1"
        sleep "${DS4_TEST_STEP:-0.1}"
        i=$((i + 1))
    done
}

case "$target" in
    tiny-run)
        echo "Resolving tests/tiny/tiny-run.gguf"
        bar 0
        sleep 0.2
        bar 40
        sleep 0.2
        bar 100
        echo "100% of 512 bytes written"
        write_file tiny-run.gguf 512
        echo "Done."
        ;;
    tiny-two)
        bar 50
        write_file tiny-two.gguf 700
        echo "Fetching the side file"
        write_file tiny-two-enc.gguf 100
        echo "Done."
        ;;
    tiny-side)
        write_file tiny-side.gguf 100
        echo "Done."
        ;;
    tiny-slow)
        i=0
        while [ $i -lt 100 ]; do
            bar $((i * 2))
            sleep "${DS4_TEST_STEP:-0.1}"
            i=$((i + 1))
        done
        write_file "$target.gguf" 512
        echo "Done."
        ;;
    tiny-heavy)
        i=0
        while [ $i -lt 40 ]; do
            bar $((i * 2))
            sleep "${DS4_TEST_STEP:-0.1}"
            i=$((i + 1))
        done
        write_file "$target.gguf" 512
        echo "Done."
        ;;
    tiny-join)
        echo "from https://huggingface.co/tests/tiny"
        echo "using fake-hf download"
        echo "If the download stops, run the same command again to resume it."
        echo "Downloading tiny-join.gguf.part1"
        grow_file tiny-join.gguf.part1 4 256
        echo "from https://huggingface.co/tests/tiny"
        echo "using fake-hf download"
        echo "If the download stops, run the same command again to resume it."
        echo "Downloading tiny-join.gguf.part2"
        grow_file tiny-join.gguf.part2 4 256
        echo "Joining Q4 download parts"
        mv "$OUT_DIR/tiny-join.gguf.part1" "$OUT_DIR/tiny-join.gguf.assembling"
        cat "$OUT_DIR/tiny-join.gguf.part2" >> "$OUT_DIR/tiny-join.gguf.assembling"
        rm "$OUT_DIR/tiny-join.gguf.part2"
        echo "Verifying SHA-256: $OUT_DIR/tiny-join.gguf.assembling"
        sleep "${DS4_TEST_STEP:-0.1}"
        mv "$OUT_DIR/tiny-join.gguf.assembling" "$OUT_DIR/tiny-join.gguf"
        echo "Done."
        ;;
    tiny-shards)
        echo "Downloading tiny-shards-00001-of-00002.gguf"
        grow_file tiny-shards-00001-of-00002.gguf.part 4 256
        mv "$OUT_DIR/tiny-shards-00001-of-00002.gguf.part" "$OUT_DIR/tiny-shards-00001-of-00002.gguf"
        echo "Downloading tiny-shards-00002-of-00002.gguf"
        grow_file tiny-shards-00002-of-00002.gguf.part 4 256
        mv "$OUT_DIR/tiny-shards-00002-of-00002.gguf.part" "$OUT_DIR/tiny-shards-00002-of-00002.gguf"
        echo "Joining 2 shards into $OUT_DIR/tiny-shards.gguf"
        cat "$OUT_DIR/tiny-shards-00001-of-00002.gguf" "$OUT_DIR/tiny-shards-00002-of-00002.gguf" > "$OUT_DIR/tiny-shards.gguf.partial"
        rm -f "$OUT_DIR/tiny-shards-00001-of-00002.gguf" "$OUT_DIR/tiny-shards-00002-of-00002.gguf"
        sleep "${DS4_TEST_STEP:-0.1}"
        mv "$OUT_DIR/tiny-shards.gguf.partial" "$OUT_DIR/tiny-shards.gguf"
        echo "Done."
        ;;
    tiny-deep)
        echo "from https://huggingface.co/tests/tiny"
        echo "using fake-hf download"
        echo "If the download stops, run the same command again to resume it."
        echo "Downloading tiny-deep.gguf"
        sh "$0" tiny-deep-part --dir "$OUT_DIR"
        mv "$OUT_DIR/.cache/huggingface/download/tiny-deep.gguf.incomplete" \
           "$OUT_DIR/tiny-deep.gguf" 2>/dev/null
        echo "path=$OUT_DIR/tiny-deep.gguf"
        echo "Done."
        ;;
    tiny-deep-part)
        mkdir -p "$OUT_DIR/.cache/huggingface/download" 2>/dev/null
        sh -c 'step=$1; i=0; while [ $i -lt 10 ]; do
            head -c 256 /dev/urandom
            sleep "$step"; i=$((i + 1))
        done' hf-writer "${DS4_TEST_STEP:-0.1}" \
            >> "$OUT_DIR/.cache/huggingface/download/tiny-deep.gguf.incomplete"
        ;;
    tiny-fail)
        echo "Resolving tests/tiny/tiny-fail.gguf"
        bar 10
        echo "the remote refused the request (401)" >&2
        exit 1
        ;;
    ds4f-q2)
        write_file deepseek-q2.gguf 700
        echo "Done."
        ;;
    muse-spark-iq2xxs)
        echo "Joining 6 shards into $OUT_DIR/muse-spark-iq2xxs.gguf"
        write_file muse-spark-iq2xxs.gguf 700
        echo "Done."
        ;;
    muse-spark-dflash2)
        write_file Muse-Spark-Open-DFlash2-Q8_0.gguf 100
        echo "Done."
        ;;
    ds4f-dspark)
        write_file dspark-support.gguf 100
        echo "Done."
        ;;
    ds41f-q2)
        write_file DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf 700
        echo "Done."
        ;;
    ds41f-vision)
        write_file DeepSeek-V4.1-Flash-1214-Vision.gguf 100
        echo "Done."
        ;;
    ds41f-dfly2)
        write_file DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf 100
        echo "Done."
        ;;
    ds4f-vision-q2)
        write_file vision-q2.gguf 700
        write_file vision-encoder.gguf 100
        echo "Done."
        ;;
    ds4f-vision-encoder)
        write_file vision-encoder.gguf 100
        echo "Done."
        ;;
    ds4f-vision-dspark)
        write_file vision-dspark.gguf 100
        echo "Done."
        ;;
    qwen38-q4k)
        write_file qwen-q4k.gguf 700
        echo "Done."
        ;;
    glm53-q2)
        write_file GLM-5.3-Flash-Q2.gguf 700
        echo "Done."
        ;;
    glm53-vision)
        write_file GLM-5.3-Flash-Vision-Encoder.gguf 100
        echo "Done."
        ;;
    glm53-dfly2)
        write_file GLM-5.3-Flash-DFly2-Q4_K.gguf 100
        echo "Done."
        ;;
    glm53-full-q2)
        write_file GLM-5.3-UD-IQ2_XXS.gguf 700
        echo "Done."
        ;;
    glm53full-dflash2)
        write_file GLM-5.3-DFlash2-Q8_0.gguf 100
        echo "Done."
        ;;
    qwen38-vision)
        write_file qwen-mmproj.gguf 100
        echo "Done."
        ;;
    *)
        echo "Unknown model: $target" >&2
        exit 1
        ;;
esac
