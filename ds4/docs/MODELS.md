# Models and Vision

[README](../README.md) | [Getting started](../README.md#start-here)

DwarfStar is not a general GGUF runner. Use the download targets below: other
GGUFs may have unsupported tensor layouts, metadata, or quantization mixes.
Run `./download_model.sh --help` for filenames and all available targets.

Main-model downloads update `ds4flash.gguf`. Encoders, draft models, packaged
FP8 weights, and split PRO pieces do not. Pass `-m FILE` to avoid depending on
which model was downloaded last.

Downloads come over curl, which every Mac has, or over the Hugging Face CLI
where it is installed. Only the checkpoints behind the Qwen3.5-0.8B prompt
scorer and GLM-5.3's DFlash 2 drafter need the CLI, and the script prints
installation instructions when they do. Authentication is optional for public
weights; your cached Hugging Face token or `HF_TOKEN` is used when present.
Every file the app offers is checked against its pinned size and SHA-256
before it is kept. A partial file that can never match is removed, so running
the same command again fetches it afresh.

Shards are joined into one GGUF by `ds4-gguf-join`, which the app carries and
`make` builds in a source checkout; `gguf-tools/gguf_join_split.py` joins them
only where that program is missing.

The other drafters are published as GGUFs and downloaded like the models; the
recipes in `recipes/` rebuild them from the original checkpoints. GLM-5.3's
DFlash 2 drafter (`glm53full-dflash2`) is built here from its published
checkpoint, which needs a Python 3 that imports numpy (`DS4_PYTHON`, else
Homebrew's, `/usr/local/bin`, `python3` on `PATH`, and `/usr/bin/python3` only
where Apple's command line tools are installed). Its checkpoint goes under
`gguf-tools/data/` in a source checkout and under `MODELS_DIR/.sources/` from the
app, which removes it once the drafter is built. `./download_model.sh TARGET
--check` says whether this machine can fetch TARGET without fetching anything:
exit 0, or exit 3 with the reason as its last line; the app asks it of every
step of a package before it starts the package.

## DeepSeek V4

DeepSeek V4 Flash is not in the release: the engine keeps it because DeepSeek
V4.1 Flash shares its code. The app's Downloads lists V4.1 Flash, and V4 Flash's
targets download by hand. No gate runs it.

| Target | Use |
| --- | --- |
| `ds4f-q2` | Flash 0731, about 81 GiB; starting point for 96/128 GB systems |
| `ds4f-q2-q4` | Mostly Q2, with the last six routed-expert layers at Q4; needs more memory |
| `ds4f-q4` | Flash 0731 Q4; larger-memory or distributed systems |
| `ds4f-mxfp4` | Native MXFP4 routed experts; larger-memory or distributed systems |
| `pro-q2-imatrix` | PRO 0813; 512 GB resident target, or SSD streaming (parked: not offered in the app this release, downloads by hand) |
| `pro-q4-split` | Both PRO Q4 pieces for pipeline execution (parked, as above) |

```sh
./download_model.sh ds4f-q2
./ds4
```

The Flash Q2 recipe spends most of its compression on routed experts:
IQ2_XXS gate/up and Q2_K down. Other components use higher precision, including
Q8 projections, shared experts and output, plus F16/F32 tensors. They are not
all untouched source weights. The imatrix guides the routed quantization.

The MXFP4 recipe preserves DeepSeek's released MXFP4 routed experts without
requantizing them.

To build weights rather than download them, see [GGUF tools](../gguf-tools/README.md).

## DeepSeek V4.1 Flash

V4.1 Flash text and vision inference work on Metal. It needs its own
GGUF, tokenizer and inference graph; V4 Flash weights and DSpark support files
are not interchangeable with it.

| Target | File size | Main weights |
| --- | ---: | ---: |
| `ds41f-q2` | 341 GiB | 152 GiB |
| `ds41f-mxfp4` | 467 GiB | 278 GiB |

Q2 uses imatrix-calibrated routed experts; MXFP4 is the 1017 checkpoint with
its routed experts in MXFP4 as released, not requantized. Both include 189 GiB
of Engram tables. Engram rows are read directly from the file as needed in every mode,
never loaded as a resident table. Keep the GGUF on a fast local SSD.

On one 128 GB Mac, use SSD streaming. Leave the expert cache budget automatic:

```sh
./download_model.sh ds41f-q2
./ds4 -m gguf/DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf \
  --ssd-streaming --ctx 32768
```

Use `ds4-agent` or `ds4-server` with the same model and memory options.
`--think-level 25` sets reasoning effort explicitly; the range is 1 to 100,
with 0 disabling thinking. `/think 25` changes it in the CLI or native agent.
`--think` selects 75 and `--think-max` selects 100.

For two 128 GB Macs, follow the [TP/RDMA setup](DISTRIBUTED.md), passing this
GGUF with `-m` on both ranks and omitting `--ssd-streaming`. Each rank holds
about 81 GiB of main weights, plus context and runtime buffers. Both machines
need the complete GGUF on disk. A 256 GB or larger Mac can instead hold all
main weights; full residency has been tested on an M3 Ultra with 512 GB.

MXFP4 replaced the calibrated Q4. It runs on a 256 GB + 128 GB pair, either
with tensor parallelism over Thunderbolt 5 RDMA or as a two-machine pipeline,
or resident on one 512 GB Mac.
Download it with `./download_model.sh ds41f-mxfp4` and select
`gguf/DeepSeek-V4.1-Flash-1017-MXFP4-experts.gguf`. It is published as nine
shards; the script verifies each and joins them into one GGUF, deleting each
shard once its block is copied and checked, so allow another 95 GiB of free
disk space while joining. Rerun the command to resume an interrupted download
or join.

Large SSD prefills process layers in wide batches, overlapping computation
with the next layer's reads.
Short appends keep using the expert cache.
Resident and TP inference also batch continued prefills automatically.

For concurrent serving, see [session batching](SERVER.md#multiple-sessions).
Each slot needs its own context memory; start with `--ctx 4096` before
increasing both context and slot count. DSpark is not implemented for V4.1.
Pipeline stages begin at layers 1, 2, 8, 14 or 20, and hold their layers resident
(see [pipeline parallelism](DISTRIBUTED.md#deepseek-v41-flash)).

Scalar, batched and tensor-parallel execution are not numerically identical.
Q4 batched prefill showed a small probability-score loss on the short official
continuation test, with unchanged overall top-token agreement. See the
[QA results](../QA_BEFORE_RELEASES.md#15-deepseek-v41-flash) for details
and remaining differences.

For images, download the matching encoder and add it to the same command:

```sh
./download_model.sh ds41f-vision
./ds4-agent -m gguf/DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf \
  --ssd-streaming --vision gguf/DeepSeek-V4.1-Flash-Vision.gguf
```

Vision works with SSD streaming, full residency and two-Mac TP. Pass the encoder
on both TP ranks. Use `/read image.png` in `ds4`, `view_image` in `ds4-agent`,
or the [server image API](SERVER.md#images). V4 Flash vision encoders do not
work with V4.1. See [conversion](../gguf-tools/README.md#convert-deepseek-v41-flash)
to build the GGUFs from safetensors.

## Qwen3.8 Flash Next

`./download_model.sh qwen38-q2` downloads one **137.10 GiB** GGUF: 41.73 GiB
of main/MTP weights and 95.37 GiB of original BF16 n-grams kept on disk.
Its gate/up experts use IQ2_XXS; down experts use Q2_K with 640 logical inputs
padded to 768 in the weight file. It replaces the larger MXFP4-down IQ2 release.
For 64 GB Macs, start at 8K context with a 1,024-token prefill chunk; runtime
allocations add to the main weights, but the n-gram table is not mapped or
preloaded. Keep the GGUF on a fast local SSD.
The larger `qwen38-q4k` target uses 165.11 GiB on disk and 69.74 GiB for
resident weights, before runtime buffers.
This model runs on Metal and joins pipeline parallelism across ranks ([Distributed](DISTRIBUTED.md)).
The script links `ds4flash.gguf` to the combined GGUF:

```sh
./ds4 --ctx 8192 --prefill-chunk 1024
```

Add `--mtp` for speculation; no second file is needed.
See [Qwen setup](QWEN38_FLASH_NEXT.md)
for memory, conversion, vision, and sampling details.

Vision uses a separate encoder. `./download_model.sh qwen38-vision` downloads
the Q8_0 mmproj from
[jucee/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/jucee/Qwen3.8-Flash-Next-GGUF);
pass it at runtime with `--vision`.

## GLM 5.3 Flash

| Target | Approximate file size | Use |
| --- | ---: | --- |
| `glm53-q2` | 90 GiB | One 128 GB Mac |
| `glm53-q4` | 173.2 GiB | One 256 GB Mac, two 128 GB Macs, or 128 GB with SSD streaming |
| `glm53-fp8` | 305 GiB | Packaged native weights only; inference not implemented |

```sh
./download_model.sh glm53-q2
./ds4 -m gguf/GLM-5.3-Flash-Q2.gguf --ctx 32768
```

GLM 5.3 Flash has recurrent KDA layers, sparse DSA attention, hyper-connections,
and a built-in MTP block. The Q2 file uses imatrix-guided IQ2_XXS gate/up and
Q2_K down experts. Q4 is the higher-precision alternative.

Q2 is close enough to a 128 GB machine's memory budget that other workloads
and context size matter. Follow the [Metal](METAL.md) starting configuration
for your machine.

Ordinary decode is the default. Enable the embedded draft block with `--mtp`:

```sh
./ds4-agent -m gguf/GLM-5.3-Flash-Q2.gguf --mtp --ctx 50000
```

No second model file is needed. See [sampling behavior](SPECULATIVE_DECODING.md)
before choosing between the default opportunistic mode and exact sampling.

## Full GLM 5.3 and GLM 5.2

The full GLM 5.3 is not offered in the app this release (a fast follow): its targets are left out of
`--list-tsv`, the catalog the console reads, and still download by hand. Parked targets are listed
apart by `--list-tsv-parked`, which the supervisor reads only to give a hand-fetched model its
vision encoder. Full GLM 5.3 Q2 is about 197 GiB. Use a sufficiently large machine or streaming:

```sh
./download_model.sh glm53-full-q2
./ds4 --ssd-streaming
```

The mixed build `glm53-full-q2-q4` is about 257 GiB: the Q2_K base with
Q4_K routed experts on the last six layers. It is too large for one machine
to hold resident; run it as a two-machine pipeline, for example 256 GB + 128 GB:

```sh
# Coordinator (the larger machine).
./ds4 -m gguf/GLM-5.3-Q2K-Q4K.gguf --role coordinator --layers 0:71 --listen <this machine> 9911
# Worker (the smaller machine), started first or second; it retries.
./ds4 -m gguf/GLM-5.3-Q2K-Q4K.gguf --role worker --layers 72:output --coordinator <coordinator> 9911
```

The mixed file is built from the FP8 snapshot with this repo's `gguf-tools`
(`glm53_full_quantize.py --provisional-q2k --q4-layers 72-77` twice, then
`splice_mixed_expert_layers_gguf.py`); `glm53_full_quantize.py --verify`
checks a finished artifact against the plan.

GLM 5.2 is parked, not offered in the app this release; its downloads,
`glm-antirez-iq2xxs`, `glm-antirez-q2`, `glm-antirez-q4` and the 11-shard
`glm-unsloth-q4`, still run by hand. They are much larger
than GLM 5.3 Flash; choose memory capacity before choosing the quantization.

The GLM routed paths include IQ2_XXS, Q2_K, and
Q4_K, with additional mixed layouts supported by the tested GGUFs. Ownership-aware
TP, at any world size, accepts IQ2_XXS, Q2_K, and Q4_K gate/up layouts; this does
not mean every Q4 model fits two 128 GB machines. Use a tested artifact, not
an arbitrary combination of supported tensor types.

GLM uses graph-selected prefill chunks and does not accept `--prefill-chunk`.
GLM-5.3 takes a DFlash 2 drafter as `--mtp-model` with `--dflash` (see
[speculative decoding](SPECULATIVE_DECODING.md)); no other external
`--mtp-model` is accepted. GLM does not support `--power` yet.
Directional steering is supported for GLM 5.3, not GLM 5.2.

## Vision

PNG and JPEG input works in the CLI, native agent, and HTTP server. The
encoder must match the model. V4.1 Flash vision setup is [above](#deepseek-v41-flash).

### DeepSeek Flash Vision Experimental

Vision Experimental is a different language checkpoint from Flash 0731.
The main download includes its encoder:

```sh
./download_model.sh ds4f-vision-q2
./ds4 --vision gguf/DeepSeek-V4-Flash-Vision-Encoder.gguf
```

Larger targets are `ds4f-vision-q2-q4` and `ds4f-vision-mxfp4`.
`ds4f-vision-encoder` downloads just the encoder when the language GGUF is
already present. Vision Experimental has its own [DSpark drafter](SPECULATIVE_DECODING.md).

### GLM 5.3 Flash

The text GGUF stays the same. Download and add the encoder explicitly:

```sh
./download_model.sh glm53-vision
./ds4 -m gguf/GLM-5.3-Flash-Q2.gguf \
  --vision gguf/GLM-5.3-Flash-Vision-Encoder.gguf
```

Use `/read image.png` in `ds4`, or start `ds4-agent` with the same `--vision`
argument to enable `view_image`. Agent sessions containing images cannot yet
be saved with `/save`.

For two-Mac TP, pass the same encoder on both ranks. The coordinator encodes
the image and sends the projected visual tokens to the worker.
For HTTP image formats and limits, see [serving](SERVER.md#images).

### Qwen3.8 Flash Next

The text GGUF stays the same. Download and add the encoder explicitly:

```sh
./download_model.sh qwen38-vision
./ds4 --mtp \
  --vision gguf/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
```

The encoder is llama.cpp's Q8_0 mmproj conversion of the model's Qwen3-VL
tower. Use `/read image.png` in `ds4` or `image_url` parts over HTTP; see
[Qwen setup](QWEN38_FLASH_NEXT.md) for image limits and resize behavior.

## Muse Spark Open

Meta's Muse Spark Open 816B-A42B (`general.architecture = muse-spark`). The
engine runs it on one machine, as a pipeline and as a tensor world
([Distributed](DISTRIBUTED.md#muse-spark-open)). The file is
Unsloth's `UD-IQ2_XXS`, the only published quant whose tensor types the
engine fully supports, six GGUF shards joined into one file by the downloader (the
engine maps one file):

```sh
./download_model.sh muse-spark-iq2xxs
```

About 210 GiB on disk, plus 47 GiB while the shards are joined. A 256 GB
Mac holds it resident with room for its caches (64 KiB a token for the
sixteen global layers, 736 MiB fixed for the sliding ones); a 128 GB Mac
takes it as a pipeline stage, or alone with its experts streamed from the
file and the dense 18 GiB resident (`--ssd-streaming`). This repository's own
2-/4-bit Muse mixes are built by `recipes/muse-spark-q2k-q4k.sh`. The file carries no MTP block; NVIDIA's
DFlash 2 drafter (`./download_model.sh muse-spark-dflash2`, Q8_0, 4.4 GiB)
drafts for it with `--dflash --mtp-model` (`SPECULATIVE_DECODING.md`); a run
that streams its experts takes no drafter yet. Images run
through Unsloth's `mmproj-Q8_0.gguf` (the Perception Encoder) named in the
entry's `vision` setting; a tensor split takes it on every rank and a
pipeline on its coordinator, the stage from layer 0. The app's Downloads do
not offer a Muse encoder in v0.1.0, so a Muse entry from Downloads is
text-only until one is set.

## HY4-Flash

Tencent's HY4-Flash (219B total, 11.6B active; `general.architecture =
hy_v4_flash`). Both files come from `jucee/Hy4-flash-GGUF` as two shards that
the downloader joins into one GGUF:

| Target | Approximate file size | Resident weights | Extra free disk while joining | Use |
| --- | ---: | ---: | ---: | --- |
| `hy4-flash-q4km` | 157 GiB | 97.8 GiB | 98 GiB | One 256 GB Mac; on one 128 GB Mac, check that the model and its caches fit |
| `hy4-flash-q8` | 213.1 GiB | 154.1 GiB | 155 GiB | One 256 GB Mac, or two 128 GB Macs as a pipeline or with tensor parallelism |

```sh
./download_model.sh hy4-flash-q4km
./ds4 -m gguf/Hy4-flash-Q4_K_M.gguf
```

About 59 GiB of each file is Engram tables, which the engine reads from disk
instead of holding them in memory; that is why the resident size is smaller
than the file. `hy4-flash-q4km` is AngelSlim's Q4_K_M: Q4_K gate/up experts,
Q6_K or Q4_K down experts and Q8_0 dense weights. `hy4-flash-q8` uses Q8_0
for the routed experts and dense weights. Both keep a BF16 output head. Both
run on one machine, as a pipeline and with tensor parallelism
([Distributed](DISTRIBUTED.md)).

Vision uses a separate encoder: `./download_model.sh hy4-vision` downloads
`mmproj-Hy4-flash-bf16.gguf` (about 1 GiB); pass it with `--vision`. The DFly2
drafter, `./download_model.sh hy4-dfly2` (about 0.8 GiB, from
`jucee/Hy4-flash-DFly2`), drafts with `--dflash --mtp-model`
([speculative decoding](SPECULATIVE_DECODING.md)); a run that streams its
experts from SSD takes no drafter.

## Amazon Ergo

Amazon's Ergo (1.1T total, 55B active; `general.architecture = ergo`). Both
weights download from `jucee/Amazon-Ergo-GGUF`:

| Target | File size | Resident weights | Extra free disk while joining | Use |
| --- | ---: | ---: | ---: | --- |
| `ergo-q2` | 342.83 GiB | 334.83 GiB | 0 GiB | One 512 GB Mac resident, across Macs as a tensor world or pipeline, or on 64 GB+ Macs with SSD streaming |
| `ergo-mxfp4` | 583.00 GiB | 575.00 GiB | 43 GiB | 768 GB+ across Macs resident, or 128 GB+ Macs with SSD streaming (15 shards joined into one GGUF) |

```sh
./download_model.sh ergo-q2
./ds4 -m gguf/Ergo-IQ2_XXS-Q2_K.gguf --ssd-streaming --ctx 8192
```

About 8 GiB of each file is F32 token embeddings read from disk instead of held
in memory. `ergo-q2` uses IQ2_XXS up and Q2_K down routed experts; `ergo-mxfp4`
preserves the native MXFP4 routed experts losslessly repacked from
`Amazon-FMR/Ergo`. Both keep BF16 attention, shared expert, dense leading layers
and output head, and run on one machine, as a pipeline, with tensor parallelism,
and with Co-Prefill ([Distributed](DISTRIBUTED.md)).

Ergo is text-only (no vision encoder). The DSpark drafter,
`./download_model.sh ergo-dspark` (`Ergo-DSpark-Q8.gguf`, 3.32 GiB, from
`jucee/Amazon-Ergo-DSpark`), drafts with `--dspark --mtp-model`
([speculative decoding](SPECULATIVE_DECODING.md)).
