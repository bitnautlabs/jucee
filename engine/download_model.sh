#!/bin/sh
set -e
export PYTHONDONTWRITEBYTECODE=1

GLM_UNSLOTH_REPO="unsloth/GLM-5.2-GGUF"
GLM_ANTIREZ_REPO="antirez/GLM-5.2-GGUF"
GLM53_REPO="jucee/GLM-5.3-Flash-GGUF"
GLM53_FP8_REPO="antirez/glm-5.3-flash-gguf"
GLM53_FULL_REPO="antirez/glm-5.3-gguf"
QWEN38_REPO="jucee/Qwen3.8-Flash-Next-GGUF"
QWEN38_MMPROJ_REPO="jucee/Qwen3.8-Flash-Next-GGUF"
DEFAULT_REPO="antirez/deepseek-v4-gguf"
REPO="$DEFAULT_REPO"
DS41_REPO="jucee/DeepSeek-V4.1-Flash-GGUF"
DS41_Q2_FILE="DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf"
DS41_MXFP4_BASE="DeepSeek-V4.1-Flash-1214-MXFP4-experts"
DS41_MXFP4_FILE="$DS41_MXFP4_BASE.gguf"
DS41_MXFP4_SHARDS=9
DS41_VISION_FILE="DeepSeek-V4.1-Flash-1214-Vision.gguf"
DS41_DFLY2_REPO="jucee/DeepSeek-V4.1-Flash-DFly2"
DS41_DFLY2_FILE="DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf"
DS4F_Q2_FILE="DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf"
DS4F_Q4_FILE="DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-imatrix-0731.gguf"
DS4F_MXFP4_FILE="DeepSeek-V4-Flash-MXFP4Experts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-mxfp4-0731.gguf"
DS4F_Q2_Q4_FILE="DeepSeek-V4-Flash-Layers37-42Q4KExperts-OtherExpertLayersIQ2XXSGateUp-Q2KDown-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-fixed-0731.gguf"
PRO_Q2_IMATRIX_FILE="DeepSeek-V4-Pro-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-Instruct-imatrix-0813.gguf"
PRO_Q4_LAYERS00_30_FILE="DeepSeek-V4-Pro-Q4K-Layers00-30.gguf"
PRO_Q4_LAYERS31_OUTPUT_FILE="DeepSeek-V4-Pro-Q4K-Layers-31-output.gguf"
DS4F_DSPARK_FILE="DeepSeek-V4-Flash-DSpark-support-0731.gguf"
DS4F_VISION_Q2_FILE="DeepSeek-V4-Flash-Vision-Exp-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8.gguf"
DS4F_VISION_Q2_Q4_FILE="DeepSeek-V4-Flash-Vision-Exp-Layers37-42Q4KExperts-OtherExpertLayersIQ2XXSGateUp-Q2KDown-AProjQ8-SExpQ8-OutQ8.gguf"
DS4F_VISION_MXFP4_FILE="DeepSeek-V4-Flash-Vision-Exp-MXFP4Experts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out.gguf"
DS4F_VISION_ENCODER_FILE="DeepSeek-V4-Flash-Vision-Encoder.gguf"
DS4F_VISION_DSPARK_FILE="DeepSeek-V4-Flash-Vision-Exp-DSpark-support.gguf"
GLM_UNSLOTH_Q4_REMOTE_BASE="UD-Q4_K_XL/GLM-5.2-UD-Q4_K_XL"
GLM_UNSLOTH_Q4_LOCAL_BASE="GLM-5.2-UD-Q4_K_XL"
GLM_UNSLOTH_Q4_FIRST_FILE="$GLM_UNSLOTH_Q4_LOCAL_BASE-00001-of-00011.gguf"
GLM_ANTIREZ_IQ2XXS_FILE="GLM-5.2-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf"
GLM_ANTIREZ_Q2_FILE="GLM-5.2-UD-Q2_K_RoutedQ2K.gguf"
GLM_ANTIREZ_Q4_FILE="GLM-5.2-UD-Q4_K_RoutedQ4K.gguf"
GLM53_FULL_Q2_FILE="GLM-5.3-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf"
GLM53_FULL_Q2Q4_FILE="GLM-5.3-Q2K-Q4K.gguf"
GLM53_Q2_FILE="GLM-5.3-Flash-Q2.gguf"
GLM53_Q4_FILE="GLM-5.3-Flash-Q4_K-AttnQ8.gguf"
GLM53_FP8_FILE="GLM-5.3-Flash-FP8.gguf"
GLM53_VISION_FILE="GLM-5.3-Flash-Vision-Encoder.gguf"
GLM53_DFLY2_REPO="jucee/GLM-5.3-Flash-DFly2"
GLM53_DFLY2_FILE="GLM-5.3-Flash-DFly2-Q4_K.gguf"
GLM53FULL_DFLASH2_REPO="incoai/GLM-5.3-DFlash2"
GLM53FULL_DFLASH2_FILE="GLM-5.3-DFlash2-Q8_0.gguf"
QWEN38_Q4_FILE="Qwen3.8-Flash-Next-Q4.gguf"
QWEN38_Q2_FILE="Qwen3.8-Flash-Next-Q2.gguf"
QWEN38_VISION_FILE="mmproj-Qwen3.8-Flash-Next-Q8_0.gguf"
MUSE_SPARK_REPO="jucee/Muse-Spark-Open-GGUF"
MUSE_SPARK_IQ2XXS_REMOTE_BASE="UD-IQ2_XXS/Muse-Spark-Open-816B-A42B-UD-IQ2_XXS"
MUSE_SPARK_IQ2XXS_LOCAL_BASE="Muse-Spark-Open-816B-A42B-UD-IQ2_XXS"
MUSE_SPARK_IQ2XXS_FILE="$MUSE_SPARK_IQ2XXS_LOCAL_BASE.gguf"
MUSE_SPARK_IQ2XXS_SHARDS=6
MUSE_SPARK_MXFP4_REMOTE_BASE="MXFP4/Muse-Spark-Open-816B-A42B-MXFP4"
MUSE_SPARK_MXFP4_LOCAL_BASE="Muse-Spark-Open-816B-A42B-MXFP4"
MUSE_SPARK_MXFP4_FILE="$MUSE_SPARK_MXFP4_LOCAL_BASE.gguf"
MUSE_SPARK_MXFP4_SHARDS=10
MUSE_SPARK_Q8_REPO="ggml-org/Muse-Spark-Open-816B-A42B-GGUF"
MUSE_SPARK_Q8_BASE="Muse-Spark-Open-816B-A42B-Q8_0"
MUSE_SPARK_Q8_SHARDS=10
MUSE_SPARK_DFLASH2_REPO="jucee/Muse-Spark-Open-DFlash2"
MUSE_SPARK_DFLASH2_FILE="Muse-Spark-Open-DFlash2-Q8_0.gguf"
MUSE_SPARK_VISION_REMOTE_FILE="mmproj-Q8_0.gguf"
MUSE_SPARK_VISION_FILE="mmproj-Muse-Spark-Open-Q8_0.gguf"
MUSE_SPARK_Q8_DIR="$MUSE_SPARK_Q8_BASE-split"
MUSE_SPARK_Q8_FIRST="$MUSE_SPARK_Q8_BASE-00001-of-00010.gguf"
MUSE_SPARK_IMATRIX_REPO="unsloth/Muse-Spark-Open-816B-A42B-GGUF"
MUSE_SPARK_IMATRIX_FILE="imatrix_unsloth.gguf"
HY4_REPO="jucee/Hy4-flash-GGUF"
HY4_Q4KM_REMOTE_BASE="Hy4-flash-Q4_K_M"
HY4_Q4KM_LOCAL_BASE="Hy4-flash-Q4_K_M"
HY4_Q4KM_FILE="$HY4_Q4KM_LOCAL_BASE.gguf"
HY4_Q4KM_SHARDS=2
HY4_Q8_REMOTE_BASE="Hy4-flash-Q8_0"
HY4_Q8_LOCAL_BASE="Hy4-flash-Q8_0"
HY4_Q8_FILE="$HY4_Q8_LOCAL_BASE.gguf"
HY4_Q8_SHARDS=2
HY4_VISION_FILE="mmproj-Hy4-flash-bf16.gguf"
HY4_DFLY2_REPO="jucee/Hy4-flash-DFly2"
HY4_DFLY2_FILE="Hy4-flash-DFly2-Q8_0.gguf"
ERGO_REPO="jucee/Amazon-Ergo-GGUF"
ERGO_Q2_BASE="Ergo-IQ2_XXS-Q2_K-DenseQ8"
ERGO_Q2_FILE="$ERGO_Q2_BASE.gguf"
ERGO_Q2_SHARDS=8
ERGO_FRESH_BASE="Ergo-IQ2_XXS-MXFP4-DenseQ8"
ERGO_FRESH_FILE="$ERGO_FRESH_BASE.gguf"
ERGO_FRESH_SHARDS=10
ERGO_MXFP4_BASE="Ergo-MXFP4"
ERGO_MXFP4_FILE="$ERGO_MXFP4_BASE.gguf"
ERGO_MXFP4_SHARDS=15
ERGO_DSPARK_REPO="jucee/Amazon-Ergo-DSpark"
ERGO_DSPARK_FILE="Ergo-DSpark-Q8.gguf"
MISTRAL5_REPO="jucee/Mistral-5-Nano-95B-GGUF"
MISTRAL5_MXFP4_BASE="Mistral-5-Nano-95B-MXFP4"
MISTRAL5_MXFP4_FILE="$MISTRAL5_MXFP4_BASE.gguf"
MISTRAL5_MXFP4_SHARDS=2

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OUT_DIR=${DS4_GGUF_DIR:-"$ROOT/gguf"}
abs_out_dir() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s\n' "$ROOT/$1" ;;
    esac
}
OUT_DIR=$(abs_out_dir "$OUT_DIR")
QWEN35_REF_FILE="Qwen3.5-0.8B-BF16-ref.gguf"
QWEN35_Q4KM_FILE="Qwen3.5-0.8B-Q4_K_M.gguf"
TOKEN=${HF_TOKEN:-}

usage() {
    cat <<EOF
DwarfStar GGUF downloader

Usage:
  ./download_model.sh ds41f-q2 [--token TOKEN]
  ./download_model.sh ds41f-mxfp4 [--token TOKEN]
  ./download_model.sh ds41f-vision [--token TOKEN]
  ./download_model.sh ds41f-dfly2 [--token TOKEN]
  ./download_model.sh glm53-q2 [--token TOKEN]
  ./download_model.sh glm53-q4 [--token TOKEN]
  ./download_model.sh glm53-fp8 [--token TOKEN]
  ./download_model.sh glm53-vision [--token TOKEN]
  ./download_model.sh glm53-dfly2 [--token TOKEN]
  ./download_model.sh qwen35-08b-draft [--token TOKEN]
  ./download_model.sh qwen35-08b-ref [--token TOKEN]
  ./download_model.sh qwen38-q2 [--token TOKEN]
  ./download_model.sh qwen38-q4k [--token TOKEN]
  ./download_model.sh qwen38-vision [--token TOKEN]
  ./download_model.sh hy4-flash-q4km [--token TOKEN]
  ./download_model.sh hy4-flash-q8 [--token TOKEN]
  ./download_model.sh hy4-vision [--token TOKEN]
  ./download_model.sh hy4-dfly2 [--token TOKEN]
  ./download_model.sh muse-spark-iq2xxs [--token TOKEN]
  ./download_model.sh muse-spark-mxfp4 [--token TOKEN]
  ./download_model.sh muse-spark-q8-split [--token TOKEN]
  ./download_model.sh muse-spark-vision [--token TOKEN]
  ./download_model.sh muse-spark-dflash2 [--token TOKEN]
  ./download_model.sh ergo-q2 [--token TOKEN]
  ./download_model.sh ergo-iq2-mxfp4 [--token TOKEN]
  ./download_model.sh ergo-mxfp4 [--token TOKEN]
  ./download_model.sh ergo-dspark [--token TOKEN]
  ./download_model.sh mistral5-mxfp4 [--token TOKEN]

Targets:

  ds41f-q2
       DeepSeek V4.1 Flash 1214 calibrated Q2, about 341 GiB on disk. Main weights
       occupy 152 GiB; Engram tables stay on disk. Use SSD streaming
       on one 128 GB Mac, tensor parallelism on two, or a larger resident Mac.

  ds41f-vision
       Matching V4.1 Flash vision encoder, about 0.9 GiB. Add --vision FILE
       to the language-model command. Does not update ./ds4flash.gguf.

  ds41f-dfly2
       DeepSeek V4.1 Flash DFly2 drafter (MXFP4 + Q8_0 attention, Apache 2.0,
       from AngelSlim/DS-V4.1-Flash-DFly2-B6), about 7.5 GiB on disk. Enable
       with --dflash --mtp-model beside a V4.1 Flash GGUF. This target does
       not update ./ds4flash.gguf.

  ds41f-mxfp4
       DeepSeek V4.1 Flash 1214 with MXFP4 routed experts, about 467 GiB on
       disk. Main weights occupy 278 GiB; Engram tables stay on disk. The
       released MXFP4 experts are kept as they are, not requantized. Runs on
       a 256 GB + 128 GB pair with tensor parallelism or as a pipeline, or
       resident on a 512 GB Mac. Nine shards, joined into one GGUF here;
       allow another 95 GiB of free disk space while joining.

  glm53-q2
       GLM 5.3 Flash imatrix Q2 GGUF, about 90 GiB on disk. Intended for
       resident inference on 128 GB Macs.

  glm53-q4
       GLM 5.3 Flash Q4_K with Q8_0 attention GGUF, about 173.2 GiB on disk.
       Intended for two-Mac tensor parallelism or single-Mac SSD streaming.

  glm53-fp8
       Text-only GLM 5.3 Flash native FP8 GGUF, about 305 GiB on disk. It
       preserves the released weights without requantization. DwarfStar
       inference support for this paired FP8-code/scale format is pending.

  glm53-vision
       GLM 5.3 Flash vision encoder, about 1.1 GiB on disk. Load it separately
       with --vision; this target does not update ./ds4flash.gguf.

  glm53-dfly2
       GLM 5.3 Flash DFly2 drafter (Q4_K experts and dense projections, Q8_0 MLA k_b/v_b, Apache 2.0),
       about 5.5 GiB on disk. Use it with --dflash --mtp-model beside a GLM 5.3
       Flash GGUF; measured, it beats both the model's own MTP block and DFlash 2
       with the same text. This target does not update ./ds4flash.gguf.

  qwen38-q2 (alias: qwen38-iq2)
       Qwen3.8-Flash-Next Q2: one 137.10 GiB GGUF. Main/MTP weights
       occupy 41.73 GiB; original BF16 n-grams stay on disk.
       Imatrix IQ2_XXS gate/up and Q2_K down experts (640 logical inputs,
       padded to 768 on disk), with higher-precision dense/control tensors.
       Smaller option for 64 GB Macs: start with --ctx 8192 and
       --prefill-chunk 1024. Context buffers need additional RAM.
       Keep the file on a local SSD. Add --mtp for speculation.

  qwen38-q4k
       Qwen3.8-Flash-Next Q4: one 165.11 GiB GGUF. Main/MTP weights
       occupy 69.74 GiB; original BF16 n-grams stay on disk.
       Imatrix Q4_K gate/up and MXFP4 down routed experts. Fits 128 GB
       Macs with room for context buffers. Add --mtp for speculation.

  qwen38-vision
       Qwen3.8-Flash-Next vision encoder, about 0.6 GiB on disk. Load it
       with --vision; this target does not update ./ds4flash.gguf.

  hy4-flash-q4km
       HY4-Flash (219B, 11.6B active), AngelSlim's Q4_K_M, about 157 GiB on
       disk. Q4_K gate/up experts, Q6_K and Q4_K down experts, Q8_0 dense
       weights; 59 GiB of the file are Engram tables the engine reads off the
       disk. Two
       shards, joined into one GGUF here; allow another 98 GiB of free disk
       space while joining, which keeps the shards until each one is written
       into the file. Fits one 256 GB Mac resident; on a 128 GB Mac, check
       whether the model and context buffers fit in the available memory.

  hy4-flash-q8
       HY4-Flash (219B, 11.6B active) Q8_0, about 213.1 GiB on disk. Q8_0
       routed experts and dense weights; 59 GiB of the file are Engram tables the
       engine reads off the disk. Two shards, joined into one GGUF here;
       allow another 155 GiB of free disk space while joining, which keeps
       the shards until each one is written into the file. Fits one 256 GB
       Mac resident or two 128 GB Macs as a pipeline or tensor world.

  hy4-vision
       HY4-Flash vision encoder (SigLIP2-So400m with its MLP projector),
       about 1 GiB on disk. Load it with --vision; this target does not
       update ./ds4flash.gguf.

  hy4-dfly2
       HY4-Flash DFly2 drafter (Q8_0), about 0.8 GiB on disk, converted from
       tencent/Hy4-flash under the Tencent Hy License and published in
       jucee/Hy4-flash-DFly2. Use it with --dflash --mtp-model beside an
       HY4-Flash GGUF. This target does not update ./ds4flash.gguf.

  muse-spark-iq2xxs
       Muse Spark Open 816B-A42B, Unsloth UD-IQ2_XXS routed experts. Six
       shards, about 210 GiB on disk, joined into one GGUF here; allow
       another 47 GiB of free disk space while joining. Fits a 256 GB Mac
       resident with room for its caches, runs on 128 GB with SSD streaming,
       or runs across two Macs as a pipeline or tensor world.

  muse-spark-mxfp4
       Muse Spark Open 816B-A42B, MXFP4 routed experts (layers 1 to 60) with
       Q8_0 edge layers (0, 61) and Q8_0 dense projections. Ten shards, about
       429.29 GiB on disk, joined into one GGUF here; allow another 45 GiB of
       free disk space while joining. Fits a 512 GB Mac resident, runs across
       Macs with tensor parallelism or as a pipeline, or on 128 GB+ Macs with
       SSD streaming.

  muse-spark-q8-split
       Muse Spark Open 816B-A42B, ggml-org's Q8_0 as published, about 814 GiB
       on disk: ten shards kept as a split in their own folder, with Unsloth's
       importance matrix (0.74 GiB) beside them. Not a model to run here; the
       source recipes/muse-spark-q2k-q4k.sh reads in place to write the
       house's 2- and 4-bit files.

  muse-spark-vision
       Muse Spark Open vision encoder (Q8_0), about 2.0 GiB on disk. Load it
       with --vision; this target does not update ./ds4flash.gguf.

  muse-spark-dflash2
       Muse Spark Open DFlash 2 drafter (Q8_0), about 4.4 GiB on disk,
       converted from nvidia/Muse-Spark-Open-816B-A42B-DFlash2 under the
       NVIDIA Open Model Agreement and published in jucee/Muse-Spark-Open-DFlash2.
       Use it with --dflash --mtp-model beside a Muse Spark GGUF. This target
       does not update ./ds4flash.gguf.

  ergo-q2 (alias: ergo)
       Amazon Ergo with IQ2_XXS up and Q2_K down routed experts and Q8_0 dense
       projections, about 326.54 GiB joined on disk. Eight shards, joined into
       one GGUF here; allow another 43 GiB of free disk space while joining.
       Token embeddings (8 GiB) stay on disk. Keep the file on a local SSD and
       run with --ssd-streaming, across 384 GB+ of Macs with tensor parallelism
       or as a pipeline, or resident on a 512 GB Mac.

  ergo-iq2-mxfp4
       Amazon Ergo with IQ2_XXS up and lossless native MXFP4 down routed experts
       and Q8_0 dense projections, about 428.92 GiB joined on disk. Ten shards,
       joined into one GGUF here; allow another 45 GiB of free disk space while
       joining. Token embeddings (8 GiB) stay on disk. Runs resident on a 512 GB
       Mac, across 512 GB+ of Macs with tensor parallelism or as a pipeline, or
       on 128 GB+ Macs with SSD streaming.

  ergo-mxfp4
       Amazon Ergo native MXFP4 routed experts losslessly repacked from
       Amazon-FMR/Ergo, about 583.00 GiB joined on disk. Fifteen shards, joined
       into one GGUF here; allow another 43 GiB of free disk space while joining.
       Token embeddings (8 GiB) stay on disk. Runs resident across 768 GB+ of Macs
       with tensor parallelism or as a pipeline, or on 128 GB+ Macs with SSD
       streaming.

  ergo-dspark
       Amazon Ergo DSpark speculative drafter (Q8_0), about 3.32 GiB on disk.
       Use it with --dspark --mtp-model beside an Amazon Ergo GGUF. This target
       does not update ./ds4flash.gguf.

  mistral5-mxfp4
       Mistral 5 Nano (95B, 7B active) native MXFP4 routed experts and Q8_0 dense
       weights, about 51.39 GiB joined on disk. Two shards, joined into one GGUF
       here; allow another 26 GiB of free disk space while joining. Built-in MTP
       drafter included. Runs resident on a 96 or 128 GB Mac, on a 64 GB Mac with
       SSD streaming, or across Macs with tensor parallelism or as a pipeline.

Not offered in the app this release: DeepSeek V4 Flash and its Vision Experimental (V4.1
Flash is the release's DeepSeek), the full GLM 5.3 (a fast follow), DeepSeek V4 PRO and
GLM 5.2 are parked (their files run, and these targets still download by hand):
  ./download_model.sh ds4f-q2 [--token TOKEN]
  ./download_model.sh ds4f-q2-q4 [--token TOKEN]
  ./download_model.sh ds4f-q4 [--token TOKEN]
  ./download_model.sh ds4f-mxfp4 [--token TOKEN]
  ./download_model.sh ds4f-dspark [--token TOKEN]
  ./download_model.sh ds4f-vision-q2 [--token TOKEN]
  ./download_model.sh ds4f-vision-q2-q4 [--token TOKEN]
  ./download_model.sh ds4f-vision-mxfp4 [--token TOKEN]
  ./download_model.sh ds4f-vision-encoder [--token TOKEN]
  ./download_model.sh ds4f-vision-dspark [--token TOKEN]
  ./download_model.sh glm53-full-q2 [--token TOKEN]
  ./download_model.sh glm53-full-q2-q4 [--token TOKEN]
  ./download_model.sh glm53full-dflash2 [--token TOKEN]
  ./download_model.sh pro-q2-imatrix [--token TOKEN]
  ./download_model.sh pro-q4-layers00-30 [--token TOKEN]
  ./download_model.sh pro-q4-layers31-output [--token TOKEN]
  ./download_model.sh pro-q4-split [--token TOKEN]
  ./download_model.sh glm-unsloth-q4 [--token TOKEN]
  ./download_model.sh glm-antirez-iq2xxs [--token TOKEN]
  ./download_model.sh glm-antirez-q2 [--token TOKEN]
  ./download_model.sh glm-antirez-q4 [--token TOKEN]

    ds4f-q2
         DeepSeek V4 Flash with 2-bit routed experts, about 81 GiB on disk.

    ds4f-q2-q4
         Mixed Flash quant: mostly q2 routed experts, with the last 6 layers
         using q4 routed experts. About 91 GiB on disk.

    ds4f-q4
         DeepSeek V4 Flash with 4-bit routed experts, about 153 GiB on disk.

    ds4f-mxfp4
         Native DeepSeek V4 Flash MXFP4 routed experts, about 145 GiB on disk.
         The released MXFP4 experts are kept as they are, not requantized.

    ds4f-dspark
         Optional DSpark speculative decoding support GGUF for Flash 0731, about
         5.6 GiB. Enable it with --dspark and --mtp-model when running ds4 or jucee-engine.

    ds4f-vision-q2
         DeepSeek V4 Flash Vision Experimental with 2-bit routed experts, about
         81 GiB, plus its vision encoder.

    ds4f-vision-q2-q4
         Mixed Vision Experimental quant with routed experts in layers 37-42 at
         Q4_K and the others at 2 bits, about 91 GiB, plus its vision encoder.

    ds4f-vision-mxfp4
         Native MXFP4 Vision Experimental model, about 145 GiB, plus its vision
         encoder. Intended for two 128 GB Macs using tensor parallelism, or a
         larger Mac.

    ds4f-vision-encoder
         Standalone Vision Experimental encoder, about 0.9 GiB. Use this when
         the matching language GGUF is already present.

    ds4f-vision-dspark
         Matching DSpark speculative decoding support for Vision Experimental,
         about 5.6 GiB. It is not compatible with the 0731 language checkpoint.

    glm53-full-q2
         Full GLM 5.3 routed IQ2_XXS/Q2_K GGUF, about 197 GiB on disk.
         Intended for 256 GB machines or SSD streaming on smaller systems.

    glm53-full-q2-q4
         Full GLM 5.3 mixed GGUF: Q2_K base with Q4_K routed experts on the
         last six layers, about 257 GiB on disk. Intended for a resident
         two-machine pipeline, for example 256 GB + 128 GB Macs; too large
         for one machine to hold resident.

    glm53full-dflash2
         GLM 5.3 DFlash 2 drafter for the full model, about 2.3 GiB on disk.
         Built here from incoai/GLM-5.3-DFlash2 (Apache 2.0) with
         gguf-tools/dflash2_convert.py --q8. Use it with --dflash --mtp-model
         beside a GLM 5.3 (glm-dsa) GGUF. This target does not update
         ./ds4flash.gguf.

    pro-q2-imatrix
         DeepSeek V4 PRO 0813 q2 imatrix quant, as a single GGUF file. About
         433 GiB on disk; intended for 512 GB RAM machines.

    pro-q4-layers00-30
         First half of the DeepSeek V4 PRO Q4 routed-expert quant, layers 0..30.
         Use on the coordinator in a two-Mac-Studio distributed run. About 426 GiB.

    pro-q4-layers31-output
         Second half of the DeepSeek V4 PRO Q4 routed-expert quant, layers
         31..output. Use on the worker in a two-Mac-Studio distributed run.
         About 412 GiB.

    pro-q4-split
         Downloads both PRO Q4 split files into the download directory. About
         838 GiB total. This target does not update ./ds4flash.gguf.

    glm-unsloth-q4
         GLM 5.2 Unsloth UD-Q4_K_XL quant from unsloth/GLM-5.2-GGUF.
         Downloads all 11 shards, about 435 GiB on disk, and links
         ./ds4flash.gguf to the first shard.

    glm-antirez-iq2xxs
         GLM 5.2 antirez routed IQ2_XXS GGUF from antirez/GLM-5.2-GGUF.
         About 197 GiB on disk. Includes Q2_K block 78 and is intended for
         reduced-memory testing.

    glm-antirez-q2
         GLM 5.2 antirez routed Q2_K GGUF from antirez/GLM-5.2-GGUF.
         About 244 GiB on disk.

    glm-antirez-q4
         GLM 5.2 antirez routed Q4_K GGUF from antirez/GLM-5.2-GGUF.
         About 404 GiB on disk.

Options:
  --token TOKEN  Hugging Face token. Otherwise HF_TOKEN or the local HF token
                 cache is used if present.
  --dir DIR      Where to write the files. Overrides DS4_GGUF_DIR, and is here
                 so a program can say which directory it wants without editing
                 somebody's environment: the server passes its --models-dir
                 here, which keeps the directory in the process's argv where
                 ps can see it instead of hidden in an inherited variable.

Environment:
  DS4_GGUF_DIR   Directory used for downloaded GGUF files.
                 Default: ./gguf
  DS4_HF_CMD     The Hugging Face CLI to run, and the only one tried.
                 Default: the first hf that runs in /opt/homebrew/bin,
                 /usr/local/bin, ~/Library/Python/*/bin, ~/.local/bin, then PATH.
  DS4_CURL_CMD   The curl binary to run when hf is absent or resuming a .part file.
                 Default: curl on PATH or /usr/bin/curl.
  DS4_JOINER     The native GGUF shard joiner binary to run for split models.
                 Default: ./jucee-gguf-join beside this script (falling back to
                 Python gguf_join_split.py when absent).

After main-model downloads the script updates:
  ./ds4flash.gguf -> <download directory>/<selected model>

Then the default commands work:
  ./ds4 -p "Hello"
  ./jucee-engine --ctx 100000

Qwen3.8 includes its n-grams and MTP; add --mtp to enable speculation:
  ./ds4 --mtp

After downloading DSpark support, enable it explicitly:
  ./ds4 --dspark --mtp-model <download directory>/$DS4F_DSPARK_FILE

Large and sharded files use the official Hugging Face CLI (hf) when installed
and fall back to curl automatically.
EOF
}

if [ $# -eq 0 ]; then
    usage
    exit 1
fi

local_download_name() {
    case "$1" in
        "$MUSE_SPARK_Q8_BASE"-*|"$MUSE_SPARK_IMATRIX_FILE")
            printf '%s\n' "$MUSE_SPARK_Q8_DIR/$1"
            return
            ;;
        "$MUSE_SPARK_VISION_REMOTE_FILE")
            printf '%s\n' "$MUSE_SPARK_VISION_FILE"
            return
            ;;
    esac
    if [ "${FLATTEN_DOWNLOADS:-0}" -eq 1 ]; then
        basename "$1"
    else
        printf '%s\n' "$1"
    fi
}

list_targets() {
    US=$(printf '\037')
    usage | awk -v tgt="$1" -v dsc="$2" '
$0 ~ ("^" tgt "[a-z0-9][a-z0-9-]*$") || $0 ~ ("^" tgt "[a-z0-9][a-z0-9-]* [(]alias:") {
        if (id != "") emit(); id = $1; desc = ""; next }
    id != "" && $0 ~ ("^" dsc) { l = $0; sub(/^ +/, "", l)
        desc = (desc == "" ? l : desc " " l); next }
    id != "" { emit(); id = "" }
    END { if (id != "") emit() }
    function emit() {
        sz = ""
        if (match(desc, /[Aa]bout [0-9][0-9.]* ?(GB|GiB|TB)/))
            sz = substr(desc, RSTART + 6, RLENGTH - 6)
        else if (match(desc, /one [0-9][0-9.]* ?(GB|GiB|TB)/))
            sz = substr(desc, RSTART + 4, RLENGTH - 4)
        lbl = desc
        if (match(lbl, /\.[ ]/)) lbl = substr(lbl, 1, RSTART - 1)
        printf "%s%c%s%c%s\n", id, 31, sz, 31, lbl
    }
' | while IFS="$US" read -r t size label; do
        MODEL=$t
        resolve_target
        repo=$REPO
        [ -n "$repo" ] || repo=$DEFAULT_REPO
        model_out=$MODEL_FILE
        [ -n "$model_out" ] && model_out=$(local_download_name "$MODEL_FILE")
        extra=
        for f in $MODEL_FILES; do
            name=$(local_download_name "$f")
            [ "$name" = "$model_out" ] && continue
            case " $extra " in *" $name "*) continue ;; esac
            extra=${extra:+"$extra "}$name
        done
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$t" "$label" "$size" "$repo" "$model_out" "$extra" "$LINK_MODEL"
    done
}


if [ $# -eq 0 ]; then
    usage
    exit 1
fi

MODEL=$1
shift

resolve_target() {
    MODEL_FILES=
    LINK_MODEL=1
    FORCE_HF_DOWNLOAD=0
    FLATTEN_DOWNLOADS=0
    REPO="$DEFAULT_REPO"
    DFLASH2_WEIGHTS=model.safetensors
    DFLASH2_NAME="DFlash 2"

case "$MODEL" in
    ds4f-q2) MODEL_FILE=$DS4F_Q2_FILE ;;
    ds4f-q2-q4) MODEL_FILE=$DS4F_Q2_Q4_FILE ;;
    ds4f-q4) MODEL_FILE=$DS4F_Q4_FILE ;;
    ds4f-mxfp4) MODEL_FILE=$DS4F_MXFP4_FILE; FORCE_HF_DOWNLOAD=1 ;;
    ds4f-dspark) MODEL_FILE=$DS4F_DSPARK_FILE; LINK_MODEL=0 ;;
    ds4f-vision-q2)
        MODEL_FILE=$DS4F_VISION_Q2_FILE
        MODEL_FILES="$MODEL_FILE $DS4F_VISION_ENCODER_FILE"
        FORCE_HF_DOWNLOAD=1
        ;;
    ds4f-vision-q2-q4)
        MODEL_FILE=$DS4F_VISION_Q2_Q4_FILE
        MODEL_FILES="$MODEL_FILE $DS4F_VISION_ENCODER_FILE"
        FORCE_HF_DOWNLOAD=1
        ;;
    ds4f-vision-mxfp4)
        MODEL_FILE=$DS4F_VISION_MXFP4_FILE
        MODEL_FILES="$MODEL_FILE $DS4F_VISION_ENCODER_FILE"
        FORCE_HF_DOWNLOAD=1
        ;;
    ds4f-vision-encoder)
        MODEL_FILE=$DS4F_VISION_ENCODER_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    ds4f-vision-dspark)
        MODEL_FILE=$DS4F_VISION_DSPARK_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    ds41f-q2)
        REPO=$DS41_REPO
        MODEL_FILE=$DS41_Q2_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    ds41f-mxfp4)
        REPO=$DS41_REPO
        MODEL_FILE=$DS41_MXFP4_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    ds41f-vision)
        REPO=$DS41_REPO
        MODEL_FILE=$DS41_VISION_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    ds41f-dfly2)
        REPO=$DS41_DFLY2_REPO
        MODEL_FILE=$DS41_DFLY2_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    pro-q2-imatrix) MODEL_FILE=$PRO_Q2_IMATRIX_FILE ;;
    pro-q4-layers00-30) MODEL_FILE=$PRO_Q4_LAYERS00_30_FILE; LINK_MODEL=0 ;;
    pro-q4-layers31-output) MODEL_FILE=$PRO_Q4_LAYERS31_OUTPUT_FILE; LINK_MODEL=0 ;;
    pro-q4-split)
        MODEL_FILES="$PRO_Q4_LAYERS00_30_FILE $PRO_Q4_LAYERS31_OUTPUT_FILE"
        LINK_MODEL=0
        ;;
    glm-unsloth-q4)
        REPO=$GLM_UNSLOTH_REPO
        MODEL_FILE=$GLM_UNSLOTH_Q4_FIRST_FILE
        MODEL_FILES=
        for part in 00001 00002 00003 00004 00005 00006 00007 00008 00009 00010 00011; do
            MODEL_FILES="$MODEL_FILES $GLM_UNSLOTH_Q4_REMOTE_BASE-${part}-of-00011.gguf"
        done
        FORCE_HF_DOWNLOAD=1
        FLATTEN_DOWNLOADS=1
        ;;
    glm-antirez-q2)
        REPO=$GLM_ANTIREZ_REPO
        MODEL_FILE=$GLM_ANTIREZ_Q2_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    glm-antirez-iq2xxs)
        REPO=$GLM_ANTIREZ_REPO
        MODEL_FILE=$GLM_ANTIREZ_IQ2XXS_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    glm-antirez-q4)
        REPO=$GLM_ANTIREZ_REPO
        MODEL_FILE=$GLM_ANTIREZ_Q4_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    glm53-full-q2)
        REPO=$GLM53_FULL_REPO
        MODEL_FILE=$GLM53_FULL_Q2_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    glm53-full-q2-q4)
        REPO=$GLM53_FULL_REPO
        MODEL_FILE=$GLM53_FULL_Q2Q4_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    glm53-q2)
        REPO=$GLM53_REPO
        MODEL_FILE=$GLM53_Q2_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    glm53-q4)
        REPO=$GLM53_REPO
        MODEL_FILE=$GLM53_Q4_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    glm53-fp8)
        REPO=$GLM53_FP8_REPO
        MODEL_FILE=$GLM53_FP8_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    glm53-vision)
        REPO=$GLM53_REPO
        MODEL_FILE=$GLM53_VISION_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    glm53-dfly2)
        REPO=$GLM53_DFLY2_REPO
        MODEL_FILE=$GLM53_DFLY2_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    glm53full-dflash2)
        REPO=$GLM53FULL_DFLASH2_REPO
        MODEL_FILE=$GLM53FULL_DFLASH2_FILE
        DFLASH2_SNAPSHOT_DIR=${GLM53FULL_DFLASH2_SNAPSHOT_DIR:-}
        DFLASH2_BUILD=1
        LINK_MODEL=0
        ;;
    qwen35-08b-draft)
        MODEL_FILE=$QWEN35_Q4KM_FILE
        QWEN35_ARTIFACT=q4km
        LINK_MODEL=0
        ;;
    qwen35-08b-ref)
        MODEL_FILE=$QWEN35_REF_FILE
        QWEN35_ARTIFACT=ref
        LINK_MODEL=0
        ;;
    qwen38-q2|qwen38-iq2)
        REPO=$QWEN38_REPO
        MODEL_FILE=$QWEN38_Q2_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    qwen38-q4k)
        REPO=$QWEN38_REPO
        MODEL_FILE=$QWEN38_Q4_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    qwen38-vision)
        REPO=$QWEN38_MMPROJ_REPO
        MODEL_FILE=$QWEN38_VISION_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    hy4-flash-q4km)
        REPO=$HY4_REPO
        MODEL_FILE=$HY4_Q4KM_FILE
        FORCE_HF_DOWNLOAD=1
        FLATTEN_DOWNLOADS=1
        ;;
    hy4-flash-q8)
        REPO=$HY4_REPO
        MODEL_FILE=$HY4_Q8_FILE
        FORCE_HF_DOWNLOAD=1
        FLATTEN_DOWNLOADS=1
        ;;
    hy4-vision)
        REPO=$HY4_REPO
        MODEL_FILE=$HY4_VISION_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    hy4-dfly2)
        REPO=$HY4_DFLY2_REPO
        MODEL_FILE=$HY4_DFLY2_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    muse-spark-iq2xxs)
        REPO=$MUSE_SPARK_REPO
        MODEL_FILE=$MUSE_SPARK_IQ2XXS_FILE
        FORCE_HF_DOWNLOAD=1
        FLATTEN_DOWNLOADS=1
        ;;
    muse-spark-mxfp4)
        REPO=$MUSE_SPARK_REPO
        MODEL_FILE=$MUSE_SPARK_MXFP4_FILE
        FORCE_HF_DOWNLOAD=1
        FLATTEN_DOWNLOADS=1
        ;;
    muse-spark-vision)
        REPO=$MUSE_SPARK_REPO
        MODEL_FILE=$MUSE_SPARK_VISION_REMOTE_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    muse-spark-dflash2)
        REPO=$MUSE_SPARK_DFLASH2_REPO
        MODEL_FILE=$MUSE_SPARK_DFLASH2_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    muse-spark-q8-split)
        REPO=$MUSE_SPARK_Q8_REPO
        MODEL_FILE=$MUSE_SPARK_Q8_FIRST
        MODEL_FILES=$MUSE_SPARK_IMATRIX_FILE
        i=1
        while [ "$i" -le "$MUSE_SPARK_Q8_SHARDS" ]; do
            MODEL_FILES="$MODEL_FILES $MUSE_SPARK_Q8_BASE-$(printf '%05d' "$i")-of-00010.gguf"
            i=$((i + 1))
        done
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    ergo-q2|ergo)
        REPO=$ERGO_REPO
        MODEL_FILE=$ERGO_Q2_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    ergo-iq2-mxfp4)
        REPO=$ERGO_REPO
        MODEL_FILE=$ERGO_FRESH_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    ergo-mxfp4)
        REPO=$ERGO_REPO
        MODEL_FILE=$ERGO_MXFP4_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    ergo-dspark)
        REPO=$ERGO_DSPARK_REPO
        MODEL_FILE=$ERGO_DSPARK_FILE
        FORCE_HF_DOWNLOAD=1
        LINK_MODEL=0
        ;;
    mistral5-mxfp4|mistral5)
        REPO=$MISTRAL5_REPO
        MODEL_FILE=$MISTRAL5_MXFP4_FILE
        FORCE_HF_DOWNLOAD=1
        ;;
    -h|--help|help)
        usage
        exit 0
        ;;
    *)
        echo "Unknown model: $MODEL" >&2
        echo >&2
        usage >&2
        exit 1
        ;;
esac

}

if [ "$MODEL" = "--list-tsv" ]; then
    list_targets "  " "       "
    exit 0
fi

if [ "$MODEL" = "--list-tsv-parked" ]; then
    list_targets "    " "         "
    exit 0
fi

resolve_target


while [ $# -gt 0 ]; do
    case "$1" in
        --token)
            shift
            if [ $# -eq 0 ]; then
                echo "Missing value after --token" >&2
                exit 1
            fi
            TOKEN=$1
            ;;
        --dir)
            shift
            if [ $# -eq 0 ]; then
                echo "Missing value after --dir" >&2
                exit 1
            fi
            OUT_DIR=$(abs_out_dir "$1")
            ;;
        --check)
            CHECK_ONLY=1
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
    shift
done

if [ -z "$TOKEN" ] && [ -s "$HOME/.cache/huggingface/token" ]; then
    TOKEN=$(cat "$HOME/.cache/huggingface/token")
fi

source_dir() {
    case "$ROOT" in
        *.app/Contents/*) printf '%s\n' "$OUT_DIR/.sources/$1" ;;
        *) printf '%s\n' "$ROOT/gguf-tools/data/$1" ;;
    esac
}

is_apple_python_stub() {
    [ "$(/bin/realpath "$1" 2>/dev/null || printf '%s' "$1")" = /usr/bin/python3 ]
}

python_that_imports() {
    if [ -n "${DS4_PYTHON:-}" ]; then
        if "$DS4_PYTHON" -c "import $1" >/dev/null 2>&1; then
            printf '%s\n' "$DS4_PYTHON"
            return 0
        fi
        echo "DS4_PYTHON=$DS4_PYTHON cannot import $1." >&2
        return 1
    fi
    apple_tools=0
    dev_dir=$(xcode-select -p 2>/dev/null || true)
    [ -n "$dev_dir" ] && [ -x "$dev_dir/usr/bin/python3" ] && apple_tools=1
    for py in /opt/homebrew/bin/python3 /usr/local/bin/python3 "$(command -v python3 2>/dev/null || true)" /usr/bin/python3; do
        [ -n "$py" ] || continue
        [ "$apple_tools" -eq 0 ] && is_apple_python_stub "$py" && continue
        if "$py" -c "import $1" >/dev/null 2>&1; then
            printf '%s\n' "$py"
            return 0
        fi
    done
    return 1
}

need_python() {
    PY=$(python_that_imports "$1") || {
        if [ "$1" = sys ]; then
            echo "$2 needs Python 3, and none was found" >&2
            echo "(tried DS4_PYTHON, /opt/homebrew/bin/python3, /usr/local/bin/python3, python3 on PATH, and /usr/bin/python3 when Apple's command line tools are installed)." >&2
            echo "Install it with:" >&2
            echo "  xcode-select --install" >&2
        else
            echo "$2 needs Python 3 with $1, and none was found" >&2
            echo "(tried DS4_PYTHON, /opt/homebrew/bin/python3, /usr/local/bin/python3, python3 on PATH, and /usr/bin/python3 when Apple's command line tools are installed)." >&2
            echo "Install it with:" >&2
            echo "  python3 -m pip install $1" >&2
        fi
        exit 1
    }
}

needs_hf_download() {
    if [ "${FORCE_HF_DOWNLOAD:-0}" -eq 1 ]; then
        return 0
    fi
    case "$1" in
        "$PRO_Q2_IMATRIX_FILE"|"$PRO_Q4_LAYERS00_30_FILE"|"$PRO_Q4_LAYERS31_OUTPUT_FILE")
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

hf_runs() {
    "$1" --version >/dev/null 2>&1
}

find_hf_command() {
    if [ -n "${DS4_HF_CMD:-}" ]; then
        if hf_runs "$DS4_HF_CMD"; then
            printf '%s\n' "$DS4_HF_CMD"
            return 0
        fi
        echo "DS4_HF_CMD=$DS4_HF_CMD does not run." >&2
        return 1
    fi
    for dir in /opt/homebrew/bin /usr/local/bin "$HOME"/Library/Python/*/bin "$HOME"/.local/bin; do
        if [ -x "$dir/hf" ] && hf_runs "$dir/hf"; then
            printf '%s\n' "$dir/hf"
            return 0
        fi
    done
    if command -v hf >/dev/null 2>&1 && hf_runs hf; then
        printf '%s\n' hf
        return 0
    fi
    return 1
}

curl_runs() {
    "$1" --version >/dev/null 2>&1
}

find_curl_command() {
    if [ -n "${DS4_CURL_CMD:-}" ]; then
        if curl_runs "$DS4_CURL_CMD"; then
            printf '%s\n' "$DS4_CURL_CMD"
            return 0
        fi
        echo "DS4_CURL_CMD=$DS4_CURL_CMD does not run." >&2
        return 1
    fi
    if command -v curl >/dev/null 2>&1 && curl_runs curl; then
        printf '%s\n' curl
        return 0
    fi
    if [ -x /usr/bin/curl ] && curl_runs /usr/bin/curl; then
        printf '%s\n' /usr/bin/curl
        return 0
    fi
    return 1
}

find_joiner() {
    if [ -n "${DS4_JOINER:-}" ]; then
        if [ -f "$DS4_JOINER" ] && [ -x "$DS4_JOINER" ]; then
            printf '%s\n' "$DS4_JOINER"
            return 0
        fi
        return 1
    fi
    for cand in "$ROOT/jucee-gguf-join" "$ROOT/gguf-tools/jucee-gguf-join" "$ROOT/ds4-gguf-join" "$ROOT/gguf-tools/ds4-gguf-join"; do
        if [ -x "$cand" ]; then
            printf '%s\n' "$cand"
            return 0
        fi
    done
    return 1
}

joiner_setting_refused() {
    [ -n "${DS4_JOINER:-}" ] || return 1
    [ -f "$DS4_JOINER" ] && [ -x "$DS4_JOINER" ] && return 1
    printf 'DS4_JOINER names %s, which is not an executable file; point it at jucee-gguf-join or unset it.\n' "$DS4_JOINER"
}

cannot_fetch() {
    echo "$1"
    exit 3
}

hf_fetch_possible() {
    out="$OUT_DIR/$(local_download_name "$1")"
    [ -s "$out" ] && return 0
    if [ -e "$out.part" ]; then
        find_curl_command >/dev/null 2>&1 && return 0
        cannot_fetch "Resuming $out.part needs curl, and none was found."
    fi
    find_hf_command >/dev/null 2>&1 && return 0
    find_curl_command >/dev/null 2>&1 && return 0
    cannot_fetch "Fetching $1 needs curl or the Hugging Face CLI (hf), and neither was found."
}

check_joined() {
    [ -s "$OUT_DIR/$3" ] && return 0
    if refusal=$(joiner_setting_refused); then
        cannot_fetch "$refusal"
    fi
    native_joiner=$(find_joiner 2>/dev/null || true)
    py_joiner=
    if [ -z "$native_joiner" ]; then
        py_joiner=$(python_that_imports sys 2>/dev/null || true)
    fi
    if [ -z "$native_joiner" ] && [ -z "$py_joiner" ]; then
        cannot_fetch "Joining the shards of $3 needs jucee-gguf-join or Python 3."
    fi
    of=$(printf '%05d' "$2")
    consumed=0
    if [ -e "$OUT_DIR/$3.partial.json" ]; then
        if [ -n "$native_joiner" ]; then
            consumed=$("$native_joiner" --done "$OUT_DIR/$3.partial.json" "$OUT_DIR/$3" 2>/dev/null || echo 0)
        else
            consumed=$("$py_joiner" -c 'import json, os, sys; d=json.load(open(sys.argv[1])); print(int(d.get("done", 0)) if os.path.basename(d.get("out") or "") == os.path.basename(sys.argv[2]) else 0)' \
                "$OUT_DIR/$3.partial.json" "$OUT_DIR/$3" 2>/dev/null || echo 0)
        fi
    fi
    i=1
    while [ "$i" -le "$2" ]; do
        [ "$i" -gt "$consumed" ] && hf_fetch_possible "$1-$(printf '%05d' "$i")-of-$of.gguf"
        i=$((i + 1))
    done
    return 0
}

check_target() {
    if [ -n "${QWEN35_ARTIFACT:-}" ]; then
        case "$ROOT" in
            *.app/Contents/*)
                cannot_fetch "The Qwen3.5-0.8B draft is built only from a source checkout: this app does not carry gguf-tools/libds4quants."
                ;;
        esac
        python_that_imports numpy >/dev/null 2>&1 ||
            cannot_fetch "Building the Qwen3.5-0.8B draft needs Python 3 with numpy. Install it with: python3 -m pip install numpy"
        [ -n "${QWEN35_SNAPSHOT_DIR:-}" ] || QWEN35_SNAPSHOT_DIR=$(source_dir qwen35-08b)
        qwen35_snapshot_files_present && return 0
        find_hf_command >/dev/null 2>&1 ||
            cannot_fetch "Fetching the Qwen3.5-0.8B checkpoint needs the official Hugging Face CLI. Install it with: python3 -m pip install -U huggingface_hub hf_xet"
        return 0
    fi
    if [ -n "${DFLASH2_BUILD:-}" ]; then
        [ -s "$OUT_DIR/$MODEL_FILE" ] && return 0
        python_that_imports numpy >/dev/null 2>&1 ||
            cannot_fetch "Building the $DFLASH2_NAME drafter $MODEL_FILE needs Python 3 with numpy. Install it with: python3 -m pip install numpy"
        snap=${DFLASH2_SNAPSHOT_DIR:-$(source_dir "$MODEL")}
        [ -s "$snap/config.json" ] && [ -s "$snap/$DFLASH2_WEIGHTS" ] && return 0
        find_hf_command >/dev/null 2>&1 ||
            cannot_fetch "Fetching the $DFLASH2_NAME drafter's checkpoint needs the official Hugging Face CLI. Install it with: python3 -m pip install -U huggingface_hub hf_xet"
        return 0
    fi
    case "$MODEL" in
        ds41f-mxfp4)
            check_joined "$DS41_MXFP4_BASE" "$DS41_MXFP4_SHARDS" "$DS41_MXFP4_FILE"
            return 0
            ;;
        ergo-q2|ergo)
            check_joined "$ERGO_Q2_BASE" "$ERGO_Q2_SHARDS" "$ERGO_Q2_FILE"
            return 0
            ;;
        ergo-iq2-mxfp4)
            check_joined "$ERGO_FRESH_BASE" "$ERGO_FRESH_SHARDS" "$ERGO_FRESH_FILE"
            return 0
            ;;
        ergo-mxfp4)
            check_joined "$ERGO_MXFP4_BASE" "$ERGO_MXFP4_SHARDS" "$ERGO_MXFP4_FILE"
            return 0
            ;;
        mistral5-mxfp4|mistral5)
            check_joined "$MISTRAL5_MXFP4_BASE" "$MISTRAL5_MXFP4_SHARDS" "$MISTRAL5_MXFP4_FILE"
            return 0
            ;;
        hy4-flash-q4km)
            check_joined "$HY4_Q4KM_REMOTE_BASE" "$HY4_Q4KM_SHARDS" "$HY4_Q4KM_FILE"
            return 0
            ;;
        hy4-flash-q8)
            check_joined "$HY4_Q8_REMOTE_BASE" "$HY4_Q8_SHARDS" "$HY4_Q8_FILE"
            return 0
            ;;
        muse-spark-iq2xxs)
            check_joined "$MUSE_SPARK_IQ2XXS_REMOTE_BASE" "$MUSE_SPARK_IQ2XXS_SHARDS" "$MUSE_SPARK_IQ2XXS_FILE"
            return 0
            ;;
        muse-spark-mxfp4)
            check_joined "$MUSE_SPARK_MXFP4_REMOTE_BASE" "$MUSE_SPARK_MXFP4_SHARDS" "$MUSE_SPARK_MXFP4_FILE"
            return 0
            ;;
        muse-spark-q8-split)
            i=1
            while [ "$i" -le "$MUSE_SPARK_Q8_SHARDS" ]; do
                hf_fetch_possible "$MUSE_SPARK_Q8_BASE-$(printf '%05d' "$i")-of-00010.gguf"
                i=$((i + 1))
            done
            hf_fetch_possible "$MUSE_SPARK_IMATRIX_FILE"
            return 0
            ;;
    esac
    for file in ${MODEL_FILES:-$MODEL_FILE}; do
        if needs_hf_download "$file"; then
            hf_fetch_possible "$file"
        fi
    done
    return 0
}

artifact_identity() {
    case "$1" in
        "$QWEN38_Q2_FILE")
            expected_bytes=147207127040
            expected_sha=b1b93fa69aca5f187b0fb813aca8f3ec1beb5cf8cf0bd38cf041b93e0b6ccac9
            ;;
        "$QWEN38_Q4_FILE")
            expected_bytes=177280286720
            expected_sha=680944460a8cbe93ba8b6d7b6107213ffb7e22320bd913000e563ca0a0f25a8a
            ;;
        "$QWEN38_VISION_FILE")
            expected_bytes=616703104
            expected_sha=b2e9b5e4a44c107f8867e67dbf09b607fd99ae33c1a97a60a6720aeb252a9dad
            ;;
        "$GLM53_Q2_FILE")
            expected_bytes=96505816384
            expected_sha=e81fd6241c6e55a64e1e14e47a3eab61a173fa8d7e4b5c1d1848827119705b32
            ;;
        "$GLM53_Q4_FILE")
            expected_bytes=186002597184
            expected_sha=5d4fbd9d633497e1de5557496081bb28c727e1f104353a27ca87d23c12646fce
            ;;
        "$GLM53_FP8_FILE")
            expected_bytes=327209059584
            expected_sha=59275e79a5246835226230616b3865fb599c661f242c38316b1cf82869bd14c9
            ;;
        "$GLM53_VISION_FILE")
            expected_bytes=1127280960
            expected_sha=ae23e14c6979e889051b2e4a39351abcdafb161e18e606fae4d8c40095a4bf3a
            ;;
        "$HY4_Q4KM_REMOTE_BASE-00001-of-00002.gguf")
            expected_bytes=104986517504
            expected_sha=d6f76e5620f949bb50b23d0104786a4d091c487b6bee331facbeb996445ebe14
            ;;
        "$HY4_Q4KM_REMOTE_BASE-00002-of-00002.gguf")
            expected_bytes=63360616128
            expected_sha=ecd6a0ecd7f258b1ee9211bf566261ae33efc1743ad40f58cb5004cf7b051839
            ;;
        "$HY4_Q8_REMOTE_BASE-00001-of-00002.gguf")
            expected_bytes=165498607232
            expected_sha=3877d75cf739dd9ae4b99850711ab0a67a600809f4f5a624495ae3df4a21c4de
            ;;
        "$HY4_Q8_REMOTE_BASE-00002-of-00002.gguf")
            expected_bytes=63360616128
            expected_sha=c3589e8789026f7de689a5bd2258daf018deddcbd903a443713051a6d84351a9
            ;;
        "$HY4_VISION_FILE")
            expected_bytes=1044397440
            expected_sha=8c33a48ef57480abf4854126964058a2015b5da3b773b14c847c995cf8899bda
            ;;
        "$DS41_Q2_FILE")
            expected_bytes=365713686528
            expected_sha=f311ee9443e845fc2d468fc3d8b5a0bbd26f3a584a1964577c94eecc643aab32
            ;;
        "$DS41_MXFP4_BASE-00001-of-00009.gguf")
            expected_bytes=41953345536
            expected_sha=13629e5caeca60461419b8fdb50462631a84550a1a904ffa5154d9f39beb9bbe
            ;;
        "$DS41_MXFP4_BASE-00002-of-00009.gguf")
            expected_bytes=42012180480
            expected_sha=6c1ab492f0d5ea591616de5338fd7be93f7303a3d9336a37f6664fd6e3bdd1a2
            ;;
        "$DS41_MXFP4_BASE-00003-of-00009.gguf")
            expected_bytes=42182344704
            expected_sha=51097ee017ff6359633b6bb1c8e2e4c487c0dfd91c6b0c6171cd5df99f9b10fe
            ;;
        "$DS41_MXFP4_BASE-00004-of-00009.gguf")
            expected_bytes=42006937600
            expected_sha=1f559b71b4cc8873946bada94f16eb15cba9453e7ad4bbeaa1f838e92964e404
            ;;
        "$DS41_MXFP4_BASE-00005-of-00009.gguf")
            expected_bytes=42012344320
            expected_sha=c788f1b6fb95e90cd04bdde95489e4f5330b30f7584cf7e33923c4ec2ac73ebf
            ;;
        "$DS41_MXFP4_BASE-00006-of-00009.gguf")
            expected_bytes=44355551232
            expected_sha=f45fe5cbd1658bbbcbce9f9b18b2d2e1fded3bf8799539122d672aa1f072d806
            ;;
        "$DS41_MXFP4_BASE-00007-of-00009.gguf")
            expected_bytes=44328435712
            expected_sha=8fc2626dadc824aa3810d6e32cf9f076054e0e76154540f44d167a82ecf0c096
            ;;
        "$DS41_MXFP4_BASE-00008-of-00009.gguf")
            expected_bytes=101377654784
            expected_sha=a92ec835a74d3dcde7fe6f737ca629e824e01934fcbb0ecf5a8cd6d9cf676881
            ;;
        "$DS41_MXFP4_BASE-00009-of-00009.gguf")
            expected_bytes=101380423680
            expected_sha=7b19e3b4c191ee5aa1d65a2ef3ad00224ae6aab05ec18c2f07fb19ee2370b3d4
            ;;
        "$DS41_VISION_FILE")
            expected_bytes=970555552
            expected_sha=b7d1c614d43b558406db57487271e3c821d0fa80fdd5ad519b5d07d69d23a53c
            ;;
        "$DS41_DFLY2_FILE")
            expected_bytes=8089815872
            expected_sha=f00d475c93a5f1ca9f9e7df647c3c2d01e3d2eb488296f31fa019c908972b499
            ;;
        "$GLM53_DFLY2_FILE")
            expected_bytes=5875173568
            expected_sha=996cd15615e832e1bd2aa647e10c3369851a5b9d45bb6916904d7e8829686673
            ;;
        "$HY4_DFLY2_FILE")
            expected_bytes=898757760
            expected_sha=561f56fb1d4349be4f3eda8956597ad349314f09c9471267b24bc5ca9d1f9ff2
            ;;
        "$MUSE_SPARK_VISION_REMOTE_FILE")
            expected_bytes=2183868768
            expected_sha=c3a0613bb2be1dde38faec3d1d1bf2c118013626ab9623936de500a656232ed3
            ;;
        "$MUSE_SPARK_DFLASH2_FILE")
            expected_bytes=4756414848
            expected_sha=3c48c7cb13fed916f9276cb9564dbc53018d629c26e6241eee0d15b468b17d29
            ;;
        "$MUSE_SPARK_IQ2XXS_REMOTE_BASE-00001-of-00006.gguf")
            expected_bytes=13079896
            expected_sha=ae5088022bfeb5d38203e72e0bd84d160ad016c6d52a01ae5443775151d31ab3
            ;;
        "$MUSE_SPARK_IQ2XXS_REMOTE_BASE-00002-of-00006.gguf")
            expected_bytes=49978142592
            expected_sha=c2a142d343174da9de1863c9cb0e0fac6822599a1386e22ee7f9918382eb2f4e
            ;;
        "$MUSE_SPARK_IQ2XXS_REMOTE_BASE-00003-of-00006.gguf")
            expected_bytes=49982687168
            expected_sha=ed9aef6098f7a1a28ab7c06adbc9a7f828848297529e5c61bc144d10f4bc6b71
            ;;
        "$MUSE_SPARK_IQ2XXS_REMOTE_BASE-00004-of-00006.gguf")
            expected_bytes=49416673632
            expected_sha=92dcd5cc651dc092b3e48a19ebdcbd3d6e5cba02cabf859e8c2e892fb6616e9c
            ;;
        "$MUSE_SPARK_IQ2XXS_REMOTE_BASE-00005-of-00006.gguf")
            expected_bytes=49263704352
            expected_sha=a68a5629e50437c88da9a21b82313786aef712531bd3144799d055454614f6a7
            ;;
        "$MUSE_SPARK_IQ2XXS_REMOTE_BASE-00006-of-00006.gguf")
            expected_bytes=26914281664
            expected_sha=d3de32896c0bafff1dd438389b5d488216d971cd31ebb811aa6d640857e7b42c
            ;;
        "$MUSE_SPARK_MXFP4_REMOTE_BASE-00001-of-00010.gguf")
            expected_bytes=36548427776
            expected_sha=9b769e3385510240d3bbae46d2c21dba2c1acfeb8738cb1f5f70d4531168e903
            ;;
        "$MUSE_SPARK_MXFP4_REMOTE_BASE-00002-of-00010.gguf")
            expected_bytes=47915745280
            expected_sha=4050fb0d89fe6dbc7eae6963c5f487a8136ce17f1d334baf0b7b63e18f0fd123
            ;;
        "$MUSE_SPARK_MXFP4_REMOTE_BASE-00003-of-00010.gguf")
            expected_bytes=47915745280
            expected_sha=611c0ceac1b2a4a9dedd9cdcaa42c808ad743d5473ed68ba1c5ff1d0be161327
            ;;
        "$MUSE_SPARK_MXFP4_REMOTE_BASE-00004-of-00010.gguf")
            expected_bytes=47915745280
            expected_sha=ada12dec47a5c9feb8189f31a296767c3b5d5a25f2687f7ed8faca54b915986b
            ;;
        "$MUSE_SPARK_MXFP4_REMOTE_BASE-00005-of-00010.gguf")
            expected_bytes=47915745280
            expected_sha=b0cb0deb96e29a7ab7f0a7d3f94ddd1ddc6af96047ddc2332eadd91b793fc31c
            ;;
        "$MUSE_SPARK_MXFP4_REMOTE_BASE-00006-of-00010.gguf")
            expected_bytes=47915745280
            expected_sha=c6ae83e4d53600653d256fd796b1f460371cd5dde467a471b296facb2ca31aa0
            ;;
        "$MUSE_SPARK_MXFP4_REMOTE_BASE-00007-of-00010.gguf")
            expected_bytes=47915745280
            expected_sha=904a1ecaef52681810df4bc0b4b122240d2b04e449b360c7e80185b01dfa7f93
            ;;
        "$MUSE_SPARK_MXFP4_REMOTE_BASE-00008-of-00010.gguf")
            expected_bytes=47915745280
            expected_sha=fc5958103f255414f2b7df53d18099650fc3c2980cfc8213e68ba594834baa4f
            ;;
        "$MUSE_SPARK_MXFP4_REMOTE_BASE-00009-of-00010.gguf")
            expected_bytes=47915745280
            expected_sha=2bc5a01542b98140913d63c322b84e280cd70784117eb462279bae95d70e8aa2
            ;;
        "$MUSE_SPARK_MXFP4_REMOTE_BASE-00010-of-00010.gguf")
            expected_bytes=41070641152
            expected_sha=4717aa67f4c0fcf03a82a6bcdf5e5446397605031c1db403c0305cf42de94799
            ;;
        "$MUSE_SPARK_Q8_BASE-00001-of-00010.gguf")
            expected_bytes=13075817
            expected_sha=f5d73f5091cfc885efcf98c976a4e5b611ac401a47620f71b57624ff51d9c9f0
            ;;
        "$MUSE_SPARK_Q8_BASE-00002-of-00010.gguf")
            expected_bytes=98230657216
            expected_sha=a07475b341428f341edc1e12c0215806755f93970f16335a25082ad9b422bfb9
            ;;
        "$MUSE_SPARK_Q8_BASE-00003-of-00010.gguf")
            expected_bytes=97674219648
            expected_sha=26b1e7453dbe3a7096d9c5ef4e2706e85eb24f6c6553ad0bf2be4c3aa0f509da
            ;;
        "$MUSE_SPARK_Q8_BASE-00004-of-00010.gguf")
            expected_bytes=98064474912
            expected_sha=d50a9401d98942ea10219e8e03e0f08c3ecb2cce1f3aaa23c5cc6c5db4ea8297
            ;;
        "$MUSE_SPARK_Q8_BASE-00005-of-00010.gguf")
            expected_bytes=98039295264
            expected_sha=22532f74b32c43081b16bcc2ef65df03041a1574c183f7262e3e8a42f42dabc8
            ;;
        "$MUSE_SPARK_Q8_BASE-00006-of-00010.gguf")
            expected_bytes=99523447872
            expected_sha=702124c9dc6642c061533ad38ef3e078b4ffb3fbe4b078e62a45fc60fd6d5b7d
            ;;
        "$MUSE_SPARK_Q8_BASE-00007-of-00010.gguf")
            expected_bytes=99888285472
            expected_sha=a7e78d2e9e38dcf9d80915f7d6925b09d118026adba39ea4a1b491dac4988cee
            ;;
        "$MUSE_SPARK_Q8_BASE-00008-of-00010.gguf")
            expected_bytes=97987574816
            expected_sha=8ce1282f6fcd2ed99e6e2dc6c3c12efc645722bc28e6c5e00dca5ec263e7e40d
            ;;
        "$MUSE_SPARK_Q8_BASE-00009-of-00010.gguf")
            expected_bytes=97987148288
            expected_sha=22d2058a342277869f86f59fe359cd3c4886c03d99c96ed4d5fdbc55128e7504
            ;;
        "$MUSE_SPARK_Q8_BASE-00010-of-00010.gguf")
            expected_bytes=84240009568
            expected_sha=1f386c819dea90ec04056d9115edaa6f23bd756c7dd0bf002aabed6bce095208
            ;;
        "$MUSE_SPARK_IMATRIX_FILE")
            expected_bytes=795674144
            expected_sha=b0cfec2311a7455f7411a328894eedc78b72d2595bbaadfae430e7850d72376e
            ;;
        "$ERGO_Q2_BASE-00001-of-00008.gguf")
            expected_bytes=43599167488
            expected_sha=65bfb1a870b91304408230b3c69502251eac3b10a2f240e5179b009401f2a8d7
            ;;
        "$ERGO_Q2_BASE-00002-of-00008.gguf")
            expected_bytes=45298499584
            expected_sha=f10bd417df6cf932c7241ab5b25879ef94add351da48f0fb549bdbe372e230f8
            ;;
        "$ERGO_Q2_BASE-00003-of-00008.gguf")
            expected_bytes=45298499584
            expected_sha=b160078d3c83419caf54996d80c53a987ac69f5ee1b4d5235caa9d4f9a29f6f4
            ;;
        "$ERGO_Q2_BASE-00004-of-00008.gguf")
            expected_bytes=45298499584
            expected_sha=6b278517256cb1145260cb82fb02998f6c860f902eb0ed66e3ee40ce3472240b
            ;;
        "$ERGO_Q2_BASE-00005-of-00008.gguf")
            expected_bytes=45298499584
            expected_sha=639f338f9fb4eb6c88a01a98226e02b38e2ab315eb21888fc81bda8c637e8a90
            ;;
        "$ERGO_Q2_BASE-00006-of-00008.gguf")
            expected_bytes=45298499584
            expected_sha=07dba7595038695990068ddc554af447e32d17935471e395b6e1d50b36f82729
            ;;
        "$ERGO_Q2_BASE-00007-of-00008.gguf")
            expected_bytes=45298499584
            expected_sha=594995ece827061ae4a9b87dcb6d47f2ae00ddddd3972dee5893af79d3786ca2
            ;;
        "$ERGO_Q2_BASE-00008-of-00008.gguf")
            expected_bytes=35232169984
            expected_sha=0b12c9daa871792e5151da3bdae95b1ffd2d871675ba3a9c266db50088ff527b
            ;;
        "$ERGO_FRESH_BASE-00001-of-00010.gguf")
            expected_bytes=33532837888
            expected_sha=fa626b3c90f87307c21149fc74e69662521d5b2596566b6937bad13cce3a35bc
            ;;
        "$ERGO_FRESH_BASE-00002-of-00010.gguf")
            expected_bytes=47445983232
            expected_sha=252163410e428f8d15434141f0d939cba052a2b678b7500e3eb0fb33b1e9f30c
            ;;
        "$ERGO_FRESH_BASE-00003-of-00010.gguf")
            expected_bytes=47445983232
            expected_sha=1a6ad4d35e9f85ea63e4dd0a0c38abaac0e779ea6b31b1e073564af3e686a46b
            ;;
        "$ERGO_FRESH_BASE-00004-of-00010.gguf")
            expected_bytes=47445983232
            expected_sha=ba5317873832625867e1b9fe3c9939ec8b126f48ced149a20eab2c9012873adb
            ;;
        "$ERGO_FRESH_BASE-00005-of-00010.gguf")
            expected_bytes=47445983232
            expected_sha=8db69f3d59fc39dbeac662ebde7edda45c77cb0fa10fa2d1b6231e015d52375f
            ;;
        "$ERGO_FRESH_BASE-00006-of-00010.gguf")
            expected_bytes=47445983232
            expected_sha=d3adadc6ac6556c3405b9caf23c1094b12cc314d026de8de01349f43fa303844
            ;;
        "$ERGO_FRESH_BASE-00007-of-00010.gguf")
            expected_bytes=47445983232
            expected_sha=cae6c2c6a362cfbe4e19db74fa6301b612afa214a240804caa1d0c955186e36f
            ;;
        "$ERGO_FRESH_BASE-00008-of-00010.gguf")
            expected_bytes=47445983232
            expected_sha=2159c3d1739adb77fe52abf0edffb0c6bd5e0029379f8862d7ede52077881561
            ;;
        "$ERGO_FRESH_BASE-00009-of-00010.gguf")
            expected_bytes=47445983232
            expected_sha=e0c7d60728799031ad088bcdc5c400ee326d526bb8ed239ef47101cb5341ff98
            ;;
        "$ERGO_FRESH_BASE-00010-of-00010.gguf")
            expected_bytes=47445983232
            expected_sha=f1e007ef34202662e907cc0796e0f479c9bfc28f4a05705543e07b056453339c
            ;;
        "$ERGO_MXFP4_BASE-00001-of-00015.gguf")
            expected_bytes=25941704704
            expected_sha=447e47caee342fd89c7b2b4f7be05be2a277da23abba3b8401b364c3038b9d9b
            ;;
        "$ERGO_MXFP4_BASE-00002-of-00015.gguf")
            expected_bytes=25081380864
            expected_sha=6bf7868c7e331900642d08fbd8717ff4f6ed5f5365ebb27ed19a2722d566521d
            ;;
        "$ERGO_MXFP4_BASE-00003-of-00015.gguf")
            expected_bytes=45634043904
            expected_sha=bb08affcc7ef7fa111e95f06aea99bb379edd57af21ad31770026486c69d9284
            ;;
        "$ERGO_MXFP4_BASE-00004-of-00015.gguf")
            expected_bytes=45634043904
            expected_sha=be298b26cb8885f5a54bd82b473283d3120f96ee19152b65399775b967c889a1
            ;;
        "$ERGO_MXFP4_BASE-00005-of-00015.gguf")
            expected_bytes=45634043904
            expected_sha=42f7b1e9f02a5622f79124980daad2915c43945f4c3f2c4494fcc744166f5f41
            ;;
        "$ERGO_MXFP4_BASE-00006-of-00015.gguf")
            expected_bytes=45634043904
            expected_sha=25e15543b8da6da033eaf633198c548d8b21cf2481a3ec9c82315302a00217c5
            ;;
        "$ERGO_MXFP4_BASE-00007-of-00015.gguf")
            expected_bytes=45634043904
            expected_sha=b4dd5e9e3b39f2900814e777bfe7a4de14e297872be20284f323d037d3cd7c4f
            ;;
        "$ERGO_MXFP4_BASE-00008-of-00015.gguf")
            expected_bytes=45634043904
            expected_sha=0a0decedbacd80047c6066580a27ec5b2efe897d61b52f03bde0b7aa6f95e200
            ;;
        "$ERGO_MXFP4_BASE-00009-of-00015.gguf")
            expected_bytes=45634043904
            expected_sha=e244f2fc349cf431a8089e8e654da3984f0b65e1948c0905490293b81b158024
            ;;
        "$ERGO_MXFP4_BASE-00010-of-00015.gguf")
            expected_bytes=45634043904
            expected_sha=c81d89437569f0ee024c1603f9410a66a5b9693cd485890d241aea025cfa151f
            ;;
        "$ERGO_MXFP4_BASE-00011-of-00015.gguf")
            expected_bytes=45634043904
            expected_sha=94e3a857903ba650918f36fdc00bfc8064209a52dd950f3ab5ab66f582681217
            ;;
        "$ERGO_MXFP4_BASE-00012-of-00015.gguf")
            expected_bytes=45634043904
            expected_sha=6f0e0764e373e63df2ca9ef41138729323f16bb6661eeb439a346ccee52150e3
            ;;
        "$ERGO_MXFP4_BASE-00013-of-00015.gguf")
            expected_bytes=45634043904
            expected_sha=6f001dd9c55ce019ddfafad5fb015c992c37ee4fbb27ec201046425ad63a9612
            ;;
        "$ERGO_MXFP4_BASE-00014-of-00015.gguf")
            expected_bytes=45634043904
            expected_sha=34aa948630e36bf233c2aa3c280ff7ef9fd667a916e64ae656c4ed76c9a2a858
            ;;
        "$ERGO_MXFP4_BASE-00015-of-00015.gguf")
            expected_bytes=27380432896
            expected_sha=0d40c988952dead2a7eb081ef006d61f12eee5e92263007636e81bc06b787b28
            ;;
        "$ERGO_DSPARK_FILE")
            expected_bytes=3566643808
            expected_sha=c4873ba87d13feb5145b7f487e9bd4371da17bd676c853656c70461c4d630619
            ;;
        "$MISTRAL5_MXFP4_BASE-00001-of-00002.gguf")
            expected_bytes=27586723840
            expected_sha=7631e0abbde34251ec718583ab246bd4c7d9048dd5b2a1217c728593f913a29b
            ;;
        "$MISTRAL5_MXFP4_BASE-00002-of-00002.gguf")
            expected_bytes=27589738496
            expected_sha=1822a75adc69de8ffdfc79f9ba71b0a619034566ca69ab554e1c1191f5f5fb06
            ;;
        *) return 1 ;;
    esac
}

reject_download() {
    echo "$1" >&2
    case "$2" in
        *.part)
            rm -f "$2"
            echo "It can never match, so it was removed; run the same command again to download it afresh." >&2
            ;;
        *)
            echo "Move it aside and run the same command again." >&2
            ;;
    esac
    exit 1
}

verify_download() {
    artifact_identity "$1" || return 0
    if [ "$(wc -c < "$2")" -ne "$expected_bytes" ]; then
        reject_download "Incorrect file size: $2." "$2"
    fi
    echo "Verifying SHA-256: $2"
    if command -v sha256sum >/dev/null 2>&1; then
        actual_sha=$(sha256sum < "$2")
    else
        actual_sha=$(shasum -a 256 < "$2")
    fi
    actual_sha=${actual_sha%% *}
    if [ "$actual_sha" != "$expected_sha" ]; then
        reject_download "Checksum mismatch: $2. The file was not accepted." "$2"
    fi
}

free_disk_bytes() {
    if [ -n "${DS4_DOWNLOAD_FREE_BYTES:-}" ]; then
        printf '%s\n' "$DS4_DOWNLOAD_FREE_BYTES"
        return 0
    fi
    probe=$1
    while [ ! -d "$probe" ]; do
        parent=$(dirname "$probe")
        [ "$parent" = "$probe" ] && break
        probe=$parent
    done
    df -Pk "$probe" 2>/dev/null | awk 'NR==2 { printf "%.0f\n", $4 * 1024 }'
}

format_bytes() {
    awk -v b="$1" 'BEGIN {
        if (b >= 1073741824) printf "%.1f GiB\n", b / 1073741824
        else if (b >= 1048576) printf "%.1f MiB\n", b / 1048576
        else printf "%.0f B\n", b
    }'
}

require_disk_space() {
    req_label=$1
    req_bytes=$2
    [ "$req_bytes" -gt 0 ] 2>/dev/null || return 0
    avail_bytes=$(free_disk_bytes "$OUT_DIR")
    case "$avail_bytes" in
        ''|*[!0-9]*) return 0 ;;
    esac
    if [ "$avail_bytes" -lt "$req_bytes" ]; then
        echo "Not enough free disk space in $OUT_DIR for $req_label: need $(format_bytes "$req_bytes"), have $(format_bytes "$avail_bytes"). Free disk space and try again." >&2
        exit 1
    fi
}

download_one_curl() {
    file=$1
    out=$2
    part="$out.part"
    url="https://huggingface.co/$REPO/resolve/main/$file"

    part_bytes=0
    if [ -e "$part" ] && [ ! -s "$part" ]; then
        rm -f "$part"
    fi
    if [ -s "$part" ] && artifact_identity "$file"; then
        part_bytes=$(wc -c < "$part" | tr -d ' ')
        if [ "$part_bytes" -eq "$expected_bytes" ]; then
            verify_download "$file" "$part"
            mv "$part" "$out"
            return
        elif [ "$part_bytes" -gt "$expected_bytes" ]; then
            reject_download "Incorrect file size: $part." "$part"
        fi
    fi

    if artifact_identity "$file"; then
        need_bytes=$((expected_bytes - part_bytes))
        require_disk_space "$file" "$need_bytes"
    fi

    CURL_CMD=$(find_curl_command) || {
        echo "Downloading $file needs curl or the Hugging Face CLI (hf), and neither was found." >&2
        exit 1
    }

    if [ -t 2 ]; then
        curl_progress=--progress-meter
    else
        curl_progress=-sS
    fi

    echo "from https://huggingface.co/$REPO"
    echo "using $CURL_CMD"
    echo "If the download stops, run the same command again to resume it."
    echo "Downloading $file"

    curl_rc=0
    if [ -n "$TOKEN" ]; then
        clean_token=$(printf '%s' "$TOKEN" | tr -d '\r\n' | sed 's/\\/\\\\/g; s/"/\\"/g')
        printf 'header = "Authorization: Bearer %s"\n' "$clean_token" | \
            "$CURL_CMD" -K - -fL "$curl_progress" --retry 3 --retry-all-errors --retry-delay 2 -C - -o "$part" "$url" || curl_rc=$?
    else
        "$CURL_CMD" -fL "$curl_progress" --retry 3 --retry-all-errors --retry-delay 2 -C - -o "$part" "$url" || curl_rc=$?
    fi
    if [ "$curl_rc" -ne 0 ]; then
        if [ "$curl_rc" -eq 23 ]; then
            echo "The disk filled while writing $file (curl exit 23). Free disk space and retry to resume." >&2
        fi
        exit "$curl_rc"
    fi

    if [ ! -s "$part" ]; then
        echo "Download finished but expected file is missing: $part" >&2
        exit 1
    fi
    verify_download "$file" "$part"
    mv "$part" "$out"
}

download_one_hf() {
    file=$1
    local_file=$(local_download_name "$file")
    out="$OUT_DIR/$local_file"
    hf_out="$OUT_DIR/$file"
    part="$out.part"

    mkdir -p "$(dirname "$out")"

    if [ -s "$out" ]; then
        verify_download "$file" "$out"
        echo "Already downloaded: $out"
        return
    fi

    if [ -e "$part" ]; then
        download_one_curl "$file" "$out"
        return
    fi

    HF_CMD=$(find_hf_command || true)
    if [ -z "$HF_CMD" ]; then
        download_one_curl "$file" "$out"
        return
    fi

    if artifact_identity "$file"; then
        require_disk_space "$file" "$expected_bytes"
    fi

    echo "from https://huggingface.co/$REPO"
    echo "using $HF_CMD download"
    echo "If the download stops, run the same command again to resume it."
    echo "Downloading $file"

    if [ -n "$TOKEN" ]; then
        HF_TOKEN="$TOKEN" "$HF_CMD" download "$REPO" "$file" --repo-type model --local-dir "$OUT_DIR"
    else
        "$HF_CMD" download "$REPO" "$file" --repo-type model --local-dir "$OUT_DIR"
    fi

    if [ "$hf_out" != "$out" ] && [ -s "$hf_out" ]; then
        mv "$hf_out" "$out"
        if [ "$(dirname "$hf_out")" != "$OUT_DIR" ]; then
            rmdir "$(dirname "$hf_out")" 2>/dev/null || true
        fi
    fi

    if [ ! -s "$out" ]; then
        echo "Hugging Face download finished but expected file is missing: $out" >&2
        exit 1
    fi
    verify_download "$file" "$out"
}

download_one() {
    file=$1
    local_file=$(local_download_name "$file")
    out="$OUT_DIR/$local_file"
    aria2_part="$out.aria2"

    if needs_hf_download "$file"; then
        download_one_hf "$file"
        return
    fi

    mkdir -p "$(dirname "$out")"

    if [ -e "$aria2_part" ]; then
        echo "Found incomplete aria2 download sidecar: $aria2_part" >&2
        echo "Finish or remove that partial download before using this curl downloader." >&2
        exit 1
    fi

    if [ -s "$out" ]; then
        echo "Already downloaded: $out"
        return
    fi

    download_one_curl "$file" "$out"
}

qwen35_snapshot_files_present() {
    [ -s "$QWEN35_SNAPSHOT_DIR/config.json" ] &&
    [ -s "$QWEN35_SNAPSHOT_DIR/model.safetensors.index.json" ] &&
    [ -s "$QWEN35_SNAPSHOT_DIR/model.safetensors-00001-of-00001.safetensors" ] &&
    [ -s "$QWEN35_SNAPSHOT_DIR/tokenizer.json" ] &&
    [ -s "$QWEN35_SNAPSHOT_DIR/tokenizer_config.json" ] &&
    [ -s "$QWEN35_SNAPSHOT_DIR/vocab.json" ] &&
    [ -s "$QWEN35_SNAPSHOT_DIR/merges.txt" ] &&
    [ -s "$QWEN35_SNAPSHOT_DIR/chat_template.jinja" ]
}

download_qwen35_snapshot() {
    if qwen35_snapshot_files_present; then
        echo "Already downloaded: $QWEN35_SNAPSHOT_DIR"
        return
    fi
    HF_CMD=$(find_hf_command) || {
        echo "The Qwen draft snapshot requires the official Hugging Face CLI." >&2
        echo "Install it with:" >&2
        echo "  python3 -m pip install -U huggingface_hub hf_xet" >&2
        exit 1
    }
    mkdir -p "$QWEN35_SNAPSHOT_DIR"
    echo "Downloading official Qwen/Qwen3.5-0.8B snapshot"
    echo "into $QWEN35_SNAPSHOT_DIR"
    if [ -n "$TOKEN" ]; then
        HF_TOKEN="$TOKEN" "$HF_CMD" download Qwen/Qwen3.5-0.8B \
            --include "*.json" --include "*.jinja" --include "*.txt" \
            --include "model.safetensors-*" \
            --local-dir "$QWEN35_SNAPSHOT_DIR"
    else
        "$HF_CMD" download Qwen/Qwen3.5-0.8B \
            --include "*.json" --include "*.jinja" --include "*.txt" \
            --include "model.safetensors-*" \
            --local-dir "$QWEN35_SNAPSHOT_DIR"
    fi
    if ! qwen35_snapshot_files_present; then
        echo "Hugging Face download finished but snapshot files are missing" >&2
        exit 1
    fi
}

build_qwen35_draft() {
    need_python numpy "Building the Qwen3.5-0.8B draft"
    suffix=so
    [ "$(uname -s)" = Darwin ] && suffix=dylib
    if [ ! -s "$ROOT/gguf-tools/libds4quants.$suffix" ]; then
        case "$ROOT" in
            *.app/Contents/*)
                echo "Building the Qwen3.5-0.8B draft needs gguf-tools/libds4quants.$suffix, which this app does not carry; run it from a source checkout." >&2
                exit 1
                ;;
        esac
        make -C "$ROOT/gguf-tools" "libds4quants.$suffix" || exit 1
    fi
    [ -n "${QWEN35_SNAPSHOT_DIR:-}" ] || QWEN35_SNAPSHOT_DIR=$(source_dir qwen35-08b)
    download_qwen35_snapshot
    "$PY" "$ROOT/gguf-tools/qwen35_manifest.py" "$QWEN35_SNAPSHOT_DIR" || exit 1
    out="$OUT_DIR/$MODEL_FILE"
    verify=--verify-payload
    if [ -s "$out" ]; then
        echo "Already built: $out"
        verify=""
    else
        "$PY" "$ROOT/gguf-tools/qwen35_convert.py" \
            --hf "$QWEN35_SNAPSHOT_DIR" --artifact "$QWEN35_ARTIFACT" --out "$out" || exit 1
    fi
    "$PY" "$ROOT/gguf-tools/qwen35_validate_gguf.py" \
        --hf "$QWEN35_SNAPSHOT_DIR" --gguf "$out" --artifact "$QWEN35_ARTIFACT" $verify || exit 1
}

if [ "${CHECK_ONLY:-0}" -eq 1 ]; then
    check_target
    exit 0
fi

if [ -n "${QWEN35_ARTIFACT:-}" ]; then
    build_qwen35_draft
    echo
    echo "Qwen3.5-0.8B draft GGUF built: $OUT_DIR/$MODEL_FILE"
    echo "Use it with --spec-prefill-model $OUT_DIR/$MODEL_FILE"
    exit 0
fi

download_dflash2_snapshot() {
    if [ -s "$DFLASH2_SNAPSHOT_DIR/config.json" ] &&
       [ -s "$DFLASH2_SNAPSHOT_DIR/$DFLASH2_WEIGHTS" ]; then
        echo "Already downloaded: $DFLASH2_SNAPSHOT_DIR"
        return
    fi
    HF_CMD=$(find_hf_command) || {
        echo "The $DFLASH2_NAME checkpoint requires the official Hugging Face CLI." >&2
        echo "Install it with:" >&2
        echo "  python3 -m pip install -U huggingface_hub hf_xet" >&2
        exit 1
    }
    mkdir -p "$DFLASH2_SNAPSHOT_DIR"
    echo "Downloading $REPO (converted here to Q8_0)"
    echo "into $DFLASH2_SNAPSHOT_DIR"
    if [ -n "$TOKEN" ]; then
        HF_TOKEN="$TOKEN" "$HF_CMD" download "$REPO" \
            --include "config.json" --include "$DFLASH2_WEIGHTS" \
            --local-dir "$DFLASH2_SNAPSHOT_DIR"
    else
        "$HF_CMD" download "$REPO" \
            --include "config.json" --include "$DFLASH2_WEIGHTS" \
            --local-dir "$DFLASH2_SNAPSHOT_DIR"
    fi
    if [ ! -s "$DFLASH2_SNAPSHOT_DIR/config.json" ] ||
       [ ! -s "$DFLASH2_SNAPSHOT_DIR/$DFLASH2_WEIGHTS" ]; then
        echo "Hugging Face download finished but the checkpoint files are missing" >&2
        exit 1
    fi
}

build_dflash2() {
    out="$OUT_DIR/$MODEL_FILE"
    if [ -s "$out" ]; then
        echo "Already built: $out"
        return
    fi
    need_python numpy "Building the $DFLASH2_NAME drafter $MODEL_FILE"
    own_source=0
    if [ -z "$DFLASH2_SNAPSHOT_DIR" ]; then
        DFLASH2_SNAPSHOT_DIR=$(source_dir "$MODEL")
        own_source=1
    fi
    download_dflash2_snapshot
    "$PY" "$ROOT/gguf-tools/dflash2_convert.py" "$DFLASH2_SNAPSHOT_DIR" "$out" --q8 --name "${REPO##*/}" || exit 1
    if [ "$own_source" -eq 1 ]; then
        case "$ROOT" in
            *.app/Contents/*)
                rm -rf "$DFLASH2_SNAPSHOT_DIR"
                rmdir "$OUT_DIR/.sources" 2>/dev/null || true
                ;;
        esac
    fi
}

if [ -n "${DFLASH2_BUILD:-}" ]; then
    build_dflash2
    echo
    echo "$DFLASH2_NAME drafter built: $OUT_DIR/$MODEL_FILE"
    echo "Use it with --dflash --mtp-model $OUT_DIR/$MODEL_FILE"
    exit 0
fi

download_joined_split() {
    split_remote=$1
    split_local=$2
    split_count=$3
    split_out="$OUT_DIR/$4"
    split_check=${5:-}
    if [ -s "$split_out" ]; then
        [ ! -e "$split_out.partial" ] && rm -f "$split_out.partial.json"
        echo "Already downloaded: $split_out"
        return
    fi
    if refusal=$(joiner_setting_refused); then
        echo "$refusal" >&2
        exit 1
    fi
    NATIVE_JOINER=$(find_joiner || true)
    if [ -z "$NATIVE_JOINER" ]; then
        need_python sys "Joining the shards of $4"
    fi
    split_of=$(printf '%05d' "$split_count")
    consumed=0
    if [ -e "$split_out.partial.json" ]; then
        if [ -n "$NATIVE_JOINER" ]; then
            consumed=$("$NATIVE_JOINER" --done "$split_out.partial.json" "$split_out" 2>/dev/null || echo 0)
        else
            consumed=$("$PY" -c 'import json, os, sys; d=json.load(open(sys.argv[1])); print(int(d.get("done", 0)) if os.path.basename(d.get("out") or "") == os.path.basename(sys.argv[2]) else 0)' \
                "$split_out.partial.json" "$split_out" 2>/dev/null || echo 0)
        fi
    fi
    total_need=0
    max_shard=0
    i=1
    while [ "$i" -le "$split_count" ]; do
        if [ "$i" -gt "$consumed" ]; then
            shard_remote="$split_remote-$(printf '%05d' "$i")-of-$split_of.gguf"
            shard_out="$OUT_DIR/$(local_download_name "$shard_remote")"
            if artifact_identity "$shard_remote"; then
                if [ "$expected_bytes" -gt "$max_shard" ]; then
                    max_shard=$expected_bytes
                fi
                if [ ! -s "$shard_out" ]; then
                    shard_have=0
                    if [ -s "$shard_out.part" ]; then
                        shard_have=$(wc -c < "$shard_out.part" | tr -d ' ')
                    fi
                    if [ "$shard_have" -lt "$expected_bytes" ]; then
                        total_need=$((total_need + expected_bytes - shard_have))
                    fi
                fi
            fi
        fi
        i=$((i + 1))
    done
    if [ "$total_need" -gt 0 ]; then
        join_extra=$max_shard
        if [ "$max_shard" -ge 1073741824 ]; then
            join_extra=$((max_shard + 1073741824))
        fi
        require_disk_space "$4" "$((total_need + join_extra))"
    fi
    i=1
    while [ "$i" -le "$split_count" ]; do
        if [ "$i" -gt "$consumed" ]; then
            download_one_hf "$split_remote-$(printf '%05d' "$i")-of-$split_of.gguf"
        fi
        i=$((i + 1))
    done
    echo "Joining $split_count shards into $split_out"
    if [ -n "$NATIVE_JOINER" ]; then
        "$NATIVE_JOINER" "$OUT_DIR/$split_local-00001-of-$split_of.gguf" "$split_out" --delete-shards || exit 1
    else
        "$PY" "$ROOT/gguf-tools/gguf_join_split.py" \
            "$OUT_DIR/$split_local-00001-of-$split_of.gguf" "$split_out" --delete-shards || exit 1
    fi
    if [ -n "$split_check" ]; then
        CHECK_PY=$(python_that_imports sys 2>/dev/null || true)
        if [ -n "$CHECK_PY" ]; then
            "$CHECK_PY" "$ROOT/gguf-tools/$split_check" "$split_out" || exit 1
        else
            echo "Every shard of $4 matched its SHA-256; the deeper check of the joined file ($split_check) needs Python 3 and was skipped."
        fi
    fi
}

download_muse_spark_q8_split() {
    i=1
    while [ "$i" -le "$MUSE_SPARK_Q8_SHARDS" ]; do
        REPO=$MUSE_SPARK_Q8_REPO download_one_hf "$MUSE_SPARK_Q8_BASE-$(printf '%05d' "$i")-of-00010.gguf"
        i=$((i + 1))
    done
    REPO=$MUSE_SPARK_IMATRIX_REPO download_one_hf "$MUSE_SPARK_IMATRIX_FILE"
    echo "The source for recipes/muse-spark-q2k-q4k.sh: $OUT_DIR/$MUSE_SPARK_Q8_DIR/$MUSE_SPARK_Q8_FIRST"
}

if [ "$MODEL" = "ds41f-mxfp4" ]; then
    download_joined_split "$DS41_MXFP4_BASE" "$DS41_MXFP4_BASE" "$DS41_MXFP4_SHARDS" "$DS41_MXFP4_FILE"
elif [ "$MODEL" = "ergo-q2" ] || [ "$MODEL" = "ergo" ]; then
    download_joined_split "$ERGO_Q2_BASE" "$ERGO_Q2_BASE" "$ERGO_Q2_SHARDS" "$ERGO_Q2_FILE"
elif [ "$MODEL" = "ergo-iq2-mxfp4" ]; then
    download_joined_split "$ERGO_FRESH_BASE" "$ERGO_FRESH_BASE" "$ERGO_FRESH_SHARDS" "$ERGO_FRESH_FILE"
elif [ "$MODEL" = "ergo-mxfp4" ]; then
    download_joined_split "$ERGO_MXFP4_BASE" "$ERGO_MXFP4_BASE" "$ERGO_MXFP4_SHARDS" "$ERGO_MXFP4_FILE"
elif [ "$MODEL" = "mistral5-mxfp4" ] || [ "$MODEL" = "mistral5" ]; then
    download_joined_split "$MISTRAL5_MXFP4_BASE" "$MISTRAL5_MXFP4_BASE" "$MISTRAL5_MXFP4_SHARDS" "$MISTRAL5_MXFP4_FILE"
elif [ "$MODEL" = "muse-spark-iq2xxs" ]; then
    download_joined_split "$MUSE_SPARK_IQ2XXS_REMOTE_BASE" "$MUSE_SPARK_IQ2XXS_LOCAL_BASE" \
        "$MUSE_SPARK_IQ2XXS_SHARDS" "$MUSE_SPARK_IQ2XXS_FILE" muse_spark_validate_gguf.py
elif [ "$MODEL" = "muse-spark-mxfp4" ]; then
    download_joined_split "$MUSE_SPARK_MXFP4_REMOTE_BASE" "$MUSE_SPARK_MXFP4_LOCAL_BASE" \
        "$MUSE_SPARK_MXFP4_SHARDS" "$MUSE_SPARK_MXFP4_FILE" muse_spark_validate_gguf.py
elif [ "$MODEL" = "hy4-flash-q4km" ]; then
    download_joined_split "$HY4_Q4KM_REMOTE_BASE" "$HY4_Q4KM_LOCAL_BASE" \
        "$HY4_Q4KM_SHARDS" "$HY4_Q4KM_FILE"
elif [ "$MODEL" = "hy4-flash-q8" ]; then
    download_joined_split "$HY4_Q8_REMOTE_BASE" "$HY4_Q8_LOCAL_BASE" \
        "$HY4_Q8_SHARDS" "$HY4_Q8_FILE"
elif [ "$MODEL" = "muse-spark-q8-split" ]; then
    download_muse_spark_q8_split
elif [ -n "$MODEL_FILES" ]; then
    for file in $MODEL_FILES; do
        download_one "$file"
    done
else
    download_one "$MODEL_FILE"
fi

if [ "$MODEL" = "ds4f-dspark" ]; then
    echo
    echo "DSpark support downloaded. Enable it explicitly:"
    echo "  ./ds4 --dspark -m ./ds4flash.gguf --mtp-model $OUT_DIR/$DS4F_DSPARK_FILE"
elif [ "$MODEL" = "ds4f-vision-dspark" ]; then
    echo
    echo "Vision Experimental DSpark support downloaded. Use it only with the matching checkpoint:"
    echo "  ./ds4 --dspark -m ./ds4flash.gguf --mtp-model $OUT_DIR/$DS4F_VISION_DSPARK_FILE"
elif [ "$MODEL" = "ergo-dspark" ]; then
    echo
    echo "Ergo DSpark support downloaded. Enable it explicitly:"
    echo "  ./ds4 --dspark -m ./ds4flash.gguf --mtp-model $OUT_DIR/$ERGO_DSPARK_FILE"
elif [ "$MODEL" = "pro-q4-layers00-30" ] || [ "$MODEL" = "pro-q4-layers31-output" ] || [ "$MODEL" = "pro-q4-split" ]; then
    echo
    echo "Downloaded PRO Q4 distributed split file(s). Use them with --layers,"
    echo "for example coordinator layers 0:30 and worker layers 31:output."
elif [ "$LINK_MODEL" -eq 1 ]; then
    case "$ROOT" in
        *.app/Contents/*)
            echo "Not linked: $ROOT is inside an app bundle."
            echo "Model is ready at $OUT_DIR/$MODEL_FILE"
            ;;
        *)
            if ln -sfn "$OUT_DIR/$MODEL_FILE" "$ROOT/ds4flash.gguf" 2>/dev/null; then
                echo "Linked $ROOT/ds4flash.gguf -> $OUT_DIR/$MODEL_FILE"
            else
                echo "Not linked: $ROOT is not writable. That is expected inside a bundle."
                echo "Model is ready at $OUT_DIR/$MODEL_FILE"
            fi
            ;;
    esac
fi

echo
echo "Done."
if [ "$MODEL" = qwen38-q2 ] || [ "$MODEL" = qwen38-iq2 ]; then
    echo "Run with an 8K starting context:"
    echo "  ./ds4 --ctx 8192 --prefill-chunk 1024"
    echo "Add --mtp to enable speculation."
elif [ "$MODEL" = qwen38-q4k ]; then
    echo "Run ./ds4. Add --mtp to enable speculation."
elif [ "$MODEL_FILE" = "$ERGO_Q2_FILE" ] || [ "$MODEL_FILE" = "$ERGO_FRESH_FILE" ] || [ "$MODEL_FILE" = "$ERGO_MXFP4_FILE" ]; then
    echo "Run ./ds4 --ssd-streaming --ctx 8192"
elif [ "$MODEL" = mistral5-mxfp4 ] || [ "$MODEL" = mistral5 ]; then
    echo "Run ./ds4. Add --mtp to enable speculation."
fi
if [ "$MODEL" = qwen38-vision ]; then
    echo
    echo "Qwen3.8 vision encoder downloaded. Pass it with --vision, for example:"
    printf '  ./ds4 --vision "%s/%s"\n' "$OUT_DIR" "$QWEN38_VISION_FILE"
fi
