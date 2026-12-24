# Support matrix

What this repository runs as of 2026-12-06 (v0.2.0; the quoted refusals and RDMA checked 2026-10-27, the load checks of §1.1 2026-10-31): the quants, the models and their
sizes, and the systems. It runs on Apple Silicon only; the CUDA and ROCm
backends were removed. The authorities this is read from: the download catalog
(`engine/download_model.sh --list-tsv`, the same list the console reads),
[`engine/docs/MODELS.md`](engine/docs/MODELS.md), the guides in `engine/docs/`, and the
engine's own gates in `engine/ds4.c`. Where a document and
the engine disagree, the engine is what is written here.

Sizes are GiB. **File** is the catalog's on-disk figure; **Measured** is a copy
of that file on the machine this was written on, and is given only where one
exists. **Resident** is what has to be in memory when the file carries tables
the engine reads straight off the disk (V4.1 Engram rows, HY4-Flash Engram
tables, Qwen3.8 n-grams, Amazon Ergo token embeddings);
for every other model the file is the resident weights. None of these include
the context, KV cache or runtime buffers.

---

## 1. Quants and combinations

### 1.1 Tensor types the engine loads

| Type | What uses it |
| --- | --- |
| `IQ2_XXS` | Routed-expert gate/up in every Q2 release, imatrix-guided |
| `Q2_K` | Routed-expert down in Q2 releases; all routed experts in GLM 5.2 Q2; full GLM 5.3 Q2-Q4 base |
| `Q4_K` | Routed experts in every Q4 release; Qwen3.8 Q4 gate/up; dense-Q4 experiments |
| `Q5_K`, `Q6_K` | Accepted as routed-expert types; no catalog target is built around them |
| `Q8_0` | DeepSeek attention projections, shared experts, output heads and DSpark drafters; GLM 5.3 Flash Q4 KDA projections and output head; GLM and Qwen dense weights; DFlash 2 and DFly2 drafters; Qwen vision mmproj |
| `Q8_K` | Routed-expert kernels exist, but no load check below lists it: a DeepSeek V4 Flash file whose experts `deepseek4-quantize --experts q8_K` built is refused when it loads; not in the catalog |
| `MXFP4` | DeepSeek V4 Flash and V4.1 Flash routed experts as released; Qwen3.8 Q4 down projections |
| `Q4_0` | Qwen3.8 dense and expert weights; DeepSeek and GLM dense weights |
| `F16` | DeepSeek hyper-connections, compressor and indexer (Q4/MXFP4 files); Qwen hyper-connection mixers |
| `BF16` | Qwen3.8 n-gram table; HY4-Flash output head, drafter source layer and vision encoder; GLM 5.3 Flash Q4 upstream before `Q8_0` attention conversion |
| `F32` | Norms, routers and control tensors in every family |
| FP8 | V4.1 Engram rows, original values and scales, read from disk; the GLM 5.3 Flash FP8 package, which the engine does not run yet |

Each family's loader checks a tensor's format against its role, and a format
its role does not list stops the load:

| Role | Formats | Check |
| --- | --- | --- |
| Routed experts, DeepSeek V4 and V4.1, GLM | `IQ2_XXS`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `MXFP4` | `tensor_expect_routed_expert` (`engine/ds4.c`), from `weights_validate_deepseek4_layout` (both DeepSeek families) and `engine/models/glm53/` |
| Routed experts, Qwen3.8 | The same, and `F16`, `F32`, `Q4_0` | `tensor_expect_qwen4_expert_layout` (`engine/ds4.c`) |
| Routed experts, Muse Spark | `IQ2_XXS`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `MXFP4` | `muse_expert_types` (`engine/models/muse/ds4_muse.c`) |
| Routed experts, HY4-Flash | `Q4_K` + `Q6_K`/`Q4_K`, or `Q8_0` | `hy4_expect_expert_types` (`engine/models/hy4/ds4_hy4.c`) |
| Routed experts, Amazon Ergo | `IQ2_XXS`, `Q2_K`, `MXFP4` (`BF16` router/output, `F32` `token_embd`) | `ergo_expert_type_ok` (`engine/models/ergo/ds4_ergo.c`) |
| Routed experts, Mistral 5 Nano | `IQ2_XXS`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `MXFP4` | `mistral5_expect_expert` (`engine/models/mistral5/ds4_mistral5.c`) |
| Dense projections, DeepSeek V4 and V4.1 | `Q8_0`, `Q4_K`, `Q4_0` | `tensor_type_is_dense_quant` (`engine/ds4.c`) |
| Dense projections, GLM | `Q8_0`, `Q4_K`, `Q4_0`, `BF16` | `tensor_type_is_glm_dense_quant` (`engine/ds4.c`) |
| Dense weights, Qwen3.8 | `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`, `BF16`, `F32` | `tensor_type_is_qwen4_dense` (`engine/ds4.c`) |
| Dense weights, Muse Spark | `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`, `BF16` | `muse_dense_types` (`engine/models/muse/ds4_muse.c`) |
| Dense projections, Amazon Ergo (attention, shared expert, leading dense layers) | `BF16`, `Q8_0` | `ergo_expect_dense` (`engine/models/ergo/ds4_ergo.c`) |
| Dense projections, Mistral 5 Nano (GDP, MQA, indexer, shared expert, embedding, output, MTP) | `Q8_0`, `Q4_K`, `Q4_0`, `Q5_K`, `Q6_K`, `F16`, `BF16` | `mistral5_expect_dense` (`engine/models/mistral5/ds4_mistral5.c`) |
| Index tables | `I8`: V4.1's Engram rows (the FP8 row above, 264 bytes a row); `I32`: V4's hash-routing table | `engine/models/dsv41/ds4_dsv41.c`, `engine/models/dsv4/ds4_dsv4.c` |

`Q4_1` is read only by Qwen3.8's reference row reader (`qwen4_ref_row`), and no
role lists it.

### 1.2 Released combinations (download targets)

"Gate/up · down" is the routed-expert split; "imatrix" is said where the
source says the routed experts were quantized against one. "Rest" is
everything else in the file; for GLM 5.2 and the full GLM 5.3 it is read from
the file name (`GLM-5.2-UD-Q2_K_RoutedQ2K.gguf`: an Unsloth UD-Q2_K base with
its routed experts redone). A blank cell is a figure the sources do not give.
DeepSeek V4 Flash (`ds4f-*`) is not in the release: the app's Downloads does
not list it and its targets download by hand; no gate runs it; its files stay
listed because the engine keeps the code DeepSeek V4.1 Flash shares with it.
Release model and companion targets download from Jucee's Hugging Face mirrors
under `jucee/*`.

| Target | Model | Routed experts (gate/up · down) | Rest | File | Measured | Resident |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `ds4f-q2` | DeepSeek V4 Flash 0731 | `IQ2_XXS` · `Q2_K`, imatrix | `Q8_0` attention, shared, output; F16/F32 | 81 | | 81 |
| `ds4f-q2-q4` | DeepSeek V4 Flash 0731 | Layers 37–42 `Q4_K`; others `IQ2_XXS` · `Q2_K`, imatrix | as `ds4f-q2` | 91 | | 91 |
| `ds4f-q4` | DeepSeek V4 Flash 0731 | `Q4_K`, imatrix | `Q8_0` attention, shared, output; F16 HC, compressor, indexer | 153 | | 153 |
| `ds4f-mxfp4` | DeepSeek V4 Flash 0731 | `MXFP4` as released, not requantized | as `ds4f-q4` | 145 | | 145 |
| `ds4f-vision-q2` | DeepSeek V4 Flash Vision Exp | `IQ2_XXS` · `Q2_K` | as `ds4f-q2` | 81 | | 81 |
| `ds4f-vision-q2-q4` | DeepSeek V4 Flash Vision Exp | Layers 37–42 `Q4_K`; others `IQ2_XXS` · `Q2_K` | as `ds4f-q2` | 91 | 90.89 | 91 |
| `ds4f-vision-mxfp4` | DeepSeek V4 Flash Vision Exp | `MXFP4` as released | as `ds4f-q4` | 145 | | 145 |
| `ds41f-q2` | DeepSeek V4.1 Flash 1214 | `IQ2_XXS` · `Q2_K`, imatrix | `Q8_0` attention, shared, output; 189 GiB FP8 Engram rows on disk | 341 | | 152 |
| `ds41f-mxfp4` | DeepSeek V4.1 Flash 1214 | `MXFP4` as released, not requantized | as `ds41f-q2` | 467 | | 278 |
| `pro-q2-imatrix` | DeepSeek V4 PRO 0813 | `IQ2_XXS` · `Q2_K`, imatrix | `Q8_0` attention, shared, output; **parked: not offered in the app this release**, downloads by hand | 433 | | 433 |
| `pro-q4-split` | DeepSeek V4 PRO | `Q4_K`, in two files: layers 0–30 (426) and 31–output (412) | **parked: not offered in the app this release**, downloads by hand | 838 | | 838 |
| `glm-antirez-iq2xxs` | GLM 5.2 | `IQ2_XXS`; block 78 `Q2_K` | Unsloth UD-IQ2_XXS; **parked: not offered in the app this release**, downloads by hand | 197 | | 197 |
| `glm-antirez-q2` | GLM 5.2 | `Q2_K` | Unsloth UD-Q2_K; **parked: not offered in the app this release**, downloads by hand | 244 | | 244 |
| `glm-antirez-q4` | GLM 5.2 | `Q4_K` | Unsloth UD-Q4_K; **parked: not offered in the app this release**, downloads by hand | 404 | | 404 |
| `glm-unsloth-q4` | GLM 5.2 | Unsloth `UD-Q4_K_XL` as published, 11 shards | Unsloth UD-Q4_K_XL; **parked: not offered in the app this release**, downloads by hand | 435 | | 435 |
| `glm53-full-q2` | GLM 5.3 | `IQ2_XXS`; block 78 `Q2_K` | UD-IQ2_XXS layout; **not offered in the app this release** (a fast follow), downloads by hand | 197 | | 197 |
| `glm53-full-q2-q4` | GLM 5.3 | Layers 72–77 `Q4_K`; others `Q2_K` | `Q2_K` base; **not offered in the app this release** (a fast follow) | 257 | 256.70 | 257 |
| `glm53-q2` | GLM 5.3 Flash | `IQ2_XXS` · `Q2_K`, imatrix | Built-in MTP block | 90 | 89.88 | 90 |
| `glm53-q4` | GLM 5.3 Flash | `Q4_K` | `Q8_0` KDA projections and output head (`GLM-5.3-Flash-Q4_K-AttnQ8.gguf`, downloaded directly from `jucee/GLM-5.3-Flash-GGUF`); built-in MTP | 173.2 | 173.23 | 173.2 |
| `glm53-fp8` | GLM 5.3 Flash | Native FP8 | Packaged only: **the engine does not run it yet** | 305 | | |
| `qwen38-q2` | Qwen3.8 Flash Next | `IQ2_XXS` · `Q2_K` (640 inputs padded to 768), imatrix | Higher-precision dense/control; MTP; BF16 n-grams on disk | 137.10 | | 41.73 |
| `qwen38-q4k` | Qwen3.8 Flash Next | `Q4_K` · `MXFP4`, imatrix | MTP; BF16 n-grams on disk | 165.11 | 165.11 | 69.74 |
| `muse-spark-iq2xxs` | Muse Spark Open (816B, 42B active) | `IQ2_XXS` gate/up and down, Unsloth imatrix | `Q8_0` attention gate, K, V and latent projections; `Q6_K` Q, output and head; `Q4_K` embedding; six shards joined into one file by the downloader. Runs on one machine (a 256 GB Mac), as a pipeline and as a tensor world (§3.2) | 210.08 | | 210.08 |
| `muse-spark-mxfp4` | Muse Spark Open (816B, 42B active) | `MXFP4` gate/up and down on layers 1 to 60 (losslessly repacked from `intel-ai/Muse-Spark-Open-816B-A42B-MXFP4`), `Q8_0` on layers 0 and 61 | `Q8_0` attention, latent projections, embedding and output head; F32 norms, residual gates and router; ten shards joined into one file by the downloader from `jucee/Muse-Spark-Open-GGUF` (allow 45 GiB free disk while joining). Fits one 512 GB Mac resident, across 512 GB+ of Macs as a pipeline or tensor world, or on 128 GB+ Macs with SSD streaming (§3.2) | 429.29 | 429.29 | 429.29 |
| `muse-spark-q8-split` | Muse Spark Open (816B, 42B active) | `Q8_0` as published by `ggml-org` | Ten shards kept as a split folder with `imatrix_unsloth.gguf` (0.74 GiB) beside them; source archive for quantization/multi-Mac runs | 814 | | 814 |
| `hy4-flash-q4km` | HY4-Flash (219B, 11.6B active) | `Q4_K` gate/up · `Q6_K` down on 19 layers, `Q4_K` on 22, AngelSlim's Q4_K_M | `Q8_0` attention, shared expert, latent projections and embedding; `BF16` output head and the drafter's source layer; F32 router and control; the Engram tables (59.01) read off the disk; two shards joined into one file by the downloader. Runs on one machine when its memory budget covers the weights and caches, as a pipeline and with tensor parallelism (§3.2). | 157 | 156.79 | 97.78 |
| `hy4-flash-q8` | HY4-Flash (219B, 11.6B active) | `Q8_0` | `Q8_0` attention, shared expert, latent projections and embedding; `BF16` output head and the drafter's source layer; F32 router and control; the Engram tables (59.01) read off the disk; two shards joined into one file by the downloader from `jucee/Hy4-flash-GGUF`. Fits one 256 GB Mac resident or two 128 GB Macs as a pipeline or tensor world (§3.2). | 213.1 | 213.14 | 154.13 |
| `ergo-q2` | Amazon Ergo (1.1T, 55B active) | `IQ2_XXS` up · `Q2_K` down | `Q8_0` attention, shared expert and dense leading layers; `BF16` output head and router; `F32` token embeddings (8.00) read off the disk; eight shards joined into one file by the downloader from `jucee/Amazon-Ergo-GGUF` (allow 43 GiB free disk while joining). Fits one 512 GB Mac resident, across 384 GB+ of Macs as a tensor world or pipeline, or on 64 GB+ Macs with SSD streaming (§3.2). | 326.54 | 326.54 | 318.54 |
| `ergo-iq2-mxfp4` | Amazon Ergo (1.1T, 55B active) | `IQ2_XXS` up · lossless native `MXFP4` down | `Q8_0` attention, shared expert and dense leading layers; `BF16` output head and router; `F32` token embeddings (8.00) read off the disk; ten shards joined into one file by the downloader from `jucee/Amazon-Ergo-GGUF` (allow 45 GiB free disk while joining). Fits one 512 GB Mac resident, across 512 GB+ of Macs as a tensor world or pipeline, or on 128 GB+ Macs with SSD streaming (§3.2). | 428.92 | 428.92 | 420.92 |
| `ergo-mxfp4` | Amazon Ergo (1.1T, 55B active) | `MXFP4` losslessly repacked from `Amazon-FMR/Ergo` | `BF16` attention, shared expert, dense leading layers and output head; `F32` token embeddings (8.00) read off the disk; fifteen shards joined into one file by the downloader from `jucee/Amazon-Ergo-GGUF` (allow 43 GiB free disk while joining). Fits 768 GB+ of Macs resident or 128 GB+ Macs with SSD streaming (§3.2). | 583.00 | 583.00 | 575.00 |
| `mistral5-mxfp4` | Mistral 5 Nano (95B, 7B active) | `MXFP4` losslessly repacked from `mistralai/NemoChonk-Nano-95B-A7B-Preview` | `Q8_0` GDP, MQA, indexer, shared expert, embedding, output head and built-in MTP layer (`blk.40`); `F32` norms, wide residual gates and router. Fits one 96 / 128 GB Mac resident, one 64 GB Mac with SSD streaming, or N >= 2 Macs as a tensor world, pipeline or co-prefill cluster (§3.2). | 51.39 | 51.39 | 51.39 |

`glm53-q4` (`GLM-5.3-Flash-Q4_K-AttnQ8.gguf`) is now downloaded directly from `jucee/GLM-5.3-Flash-GGUF`; the recipe that builds it from an upstream BF16-attention Q4 file stays in the tree:

| Recipe | Starts from | Change | Measured |
| --- | --- | --- | ---: |
| [`recipes/glm53-flash-q4-q8attn.sh`](recipes/glm53-flash-q4-q8attn.sh) | Upstream GLM 5.3 Flash Q4 | KDA q/k/v/output and the output head `BF16` → `Q8_0` (137 tensors) | 173.23 |

### 1.3 Companion files: drafters and vision encoders

These are loaded beside a main model and never update `ds4flash.gguf`.

| Target | For | What it is | File | Measured |
| --- | --- | --- | ---: | ---: |
| `ds4f-dspark` | DeepSeek V4 Flash 0731 | DSpark drafter (`--dspark --mtp-model`) | 5.6 | 5.58 |
| `ds4f-vision-dspark` | DeepSeek V4 Flash Vision Exp | DSpark drafter; not compatible with 0731 | 5.6 | 5.58 |
| `ds4f-vision-encoder` | DeepSeek V4 Flash Vision Exp | Vision encoder | 0.9 | 0.87 |
| `ds41f-dfly2` | DeepSeek V4.1 Flash | DFly2 drafter, `MXFP4` experts + `Q8_0` attention (`DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf`, Apache 2.0, from `jucee/DeepSeek-V4.1-Flash-DFly2` / `AngelSlim/DS-V4.1-Flash-DFly2-B6`) | 7.5 | 7.53 |
| `ds41f-vision` | DeepSeek V4.1 Flash 1214 | Vision encoder (`DeepSeek-V4.1-Flash-1214-Vision.gguf`, from `jucee/DeepSeek-V4.1-Flash-GGUF`); V4 and 1017 encoders do not work with 1214 | 0.9 | 0.90 |
| `glm53-vision` | GLM 5.3 Flash | Vision encoder (from `jucee/GLM-5.3-Flash-GGUF`) | 1.1 | 1.05 |
| `glm53-dfly2` | GLM 5.3 Flash | DFly2 drafter, `Q4_K` experts + `Q8_0` attention, from `AngelSlim/GLM-5.3-Flash-DFly2-B6` (Apache 2.0, `jucee/GLM-5.3-Flash-DFly2`) | 5.5 | 5.47 |
| `glm53full-dflash2` | GLM 5.3 | DFlash 2 drafter, `Q8_0`, converted locally from `incoai/GLM-5.3-DFlash2` (same licence); not offered in the app this release, with its model | 2.3 | 2.50 |
| `hy4-vision` | HY4-Flash | Vision encoder: SigLIP2-So400m with its MLP projector, `BF16` (from `jucee/Hy4-flash-GGUF`) | 1 | 0.97 |
| `hy4-dfly2` | HY4-Flash | DFly2 drafter, `Q8_0` (`Hy4-flash-DFly2-Q8_0.gguf` from `jucee/Hy4-flash-DFly2`, converted from the BF16 tensors in `tencent/Hy4-flash`, Tencent Hy License) | 0.8 | 0.84 |
| `qwen38-vision` | Qwen3.8 Flash Next | llama.cpp's `Q8_0` mmproj (from `jucee/Qwen3.8-Flash-Next-GGUF`) | 0.6 | 0.57 |
| `muse-spark-vision` | Muse Spark Open | Vision encoder (`Q8_0` mmproj, saved as `mmproj-Muse-Spark-Open-Q8_0.gguf`, from `jucee/Muse-Spark-Open-GGUF`) | 2.0 | |
| `muse-spark-dflash2` | Muse Spark Open | DFlash 2 drafter, `Q8_0` (`Muse-Spark-Open-DFlash2-Q8_0.gguf` from `jucee/Muse-Spark-Open-DFlash2`, converted from `nvidia/Muse-Spark-Open-816B-A42B-DFlash2`, NVIDIA Open Model Agreement) | 4.4 | 4.43 |
| `ergo-dspark` | Amazon Ergo | DSpark drafter, `Q8_0`, 5-layer causal sliding-window drafter with Markov logits head (`jucee/Amazon-Ergo-DSpark`, converted from `Amazon-FMR/Ergo-dspark`) | 3.32 | 3.32 |
| `qwen35-08b-draft` | Speculative prefill, any model | Qwen3.5-0.8B `Q4_K_M` prompt scorer | | 0.41 |

The catalog's "about 2.3" for `glm53full-dflash2` is under what the file
measures (2.50). GLM 5.3 Flash and Qwen3.8 carry their own MTP drafters inside
the main GGUF (`--mtp`), so they need no second file for MTP.

### 1.4 Combinations you can build with `engine/gguf-tools`

None of these are released. Each is an experiment until it passes the quality
suite ([`engine/gguf-tools/README.md`](engine/gguf-tools/README.md)).

| Family | Tool | Knobs |
| --- | --- | --- |
| DeepSeek V4 Flash | `deepseek4-quantize` | `--experts iq2_xxs\|q4_k\|q8_K`, `--routed-w2 q2_k`, `--attention-proj`, `--shared`, `--output` (`q8_0` or `q4_k`), `--imatrix` |
| DeepSeek V4.1 Flash | `deepseek41_quantize.py` | `--quant q2\|q4`, `--imatrix` |
| GLM 5.3 Flash | `glm53_quantize.py` | `--artifact q2\|q4\|fp8`; `--dense-q4` over `linear-attention`, `full-attention`, `shared-expert`, `dense-ffn`, `embedding`, `output` or `all` |
| GLM 5.3 | `glm53_full_quantize.py` + `splice_mixed_expert_layers_gguf.py` | `--provisional-q2k`, `--q4-layers` (how `glm53-full-q2-q4` was made) |
| GLM (any) | `gguf_bf16_to_q8_0.py` | Moves chosen `BF16` tensors to `Q8_0` (the recipe above) |
| Qwen3.8 Flash Next | `qwen4_exp_convert.py` | `--outtype q8_0\|f32`; `--experts q8_0\|mxfp4\|q4_k\|f32`; `--experts-down`; `--hc-type f16\|f32\|q8_0`; `--indexer bf16\|f16\|q8_0\|f32`; `--dense-q4` over `linear-attention`, `full-attention`, `shared-expert`, `embedding`, `output`, `ple`, `mtp` or `all` |
| Qwen3.8 Flash Next | `qwen4_iq2.py` | `IQ2_XXS` gate/up; `--projection down` for padded `Q2_K` down |
| Amazon Ergo | `ergo_mxfp4_convert.py`, `ergo_fresh_mux.py`, `gguf_split_file.py`, `dspark_convert.py` | Lossless 15-shard MXFP4 GGUF repacking from `Amazon-FMR/Ergo` (`recipes/ergo-mxfp4/ergo-mxfp4.sh`); 10-shard IQ2_XXS/MXFP4 Fresh tier muxing (`recipes/ergo-iq2-mxfp4/ergo-iq2-mxfp4.sh`); Q8_0 dense projection conversion (`recipes/ergo-q2-dense-q8.sh`) and 8-shard DenseQ8 splitting (`gguf_split_file.py`); Q8_0 DSpark drafter conversion from `Amazon-FMR/Ergo-dspark` (`recipes/ergo-dspark/ergo-dspark-q8.sh`) |
| Muse Spark Open | `muse_spark_mxfp4_convert.py` | 10-shard MXFP4 (layers 1 to 60) + Q8_0 (layers 0, 61 and dense) GGUF repacking from `intel-ai/Muse-Spark-Open-816B-A42B-MXFP4` (`recipes/muse-spark-mxfp4/muse-spark-mxfp4.sh`) |

---

## 2. Models and their sizes

| Model | `general.architecture` | Quants | Smallest | Largest | Vision | Speculative decoding |
| --- | --- | --- | ---: | ---: | --- | --- |
| DeepSeek V4 Flash 0731 (not in the release: kept for the code V4.1 Flash shares) | `deepseek4` | Q2, Q2-Q4 mix, Q4, MXFP4 | 81 | 153 | No | DSpark (`ds4f-dspark`) |
| DeepSeek V4 Flash Vision Experimental (not in the release, as above) | `deepseek4` | Q2, Q2-Q4 mix, MXFP4 | 81 + 0.9 encoder | 145 + 0.9 encoder | Yes | DSpark (`ds4f-vision-dspark`) |
| DeepSeek V4.1 Flash | `deepseek41` | Q2, MXFP4 | 341 (152 resident) | 467 (278 resident) | Yes, separate encoder | DFly2 (`ds41f-dfly2`, 7.5) |
| DeepSeek V4 PRO 0813 (parked: not offered in the app this release) | `deepseek4` | Q2, Q4 (two-file split) | 433 | 838 | No | Not supported |
| GLM 5.2 (parked: not offered in the app this release) | `glm-dsa` | IQ2_XXS, Q2_K, Q4_K, Unsloth UD-Q4_K_XL | 197 | 435 | No | Built-in MTP |
| GLM 5.3 (a fast follow: not offered in the app this release) | `glm-dsa` | IQ2_XXS/Q2_K, Q2_K-Q4_K mix | 197 | 257 | No | Built-in MTP, DFlash 2 (2.50) |
| GLM 5.3 Flash | `glm5-next` | Q2, Q4 (`Q8_0` attention), FP8 (not runnable) | 90 | 173.23 | Yes, separate encoder | Built-in MTP, DFly2 (5.47) |
| Qwen3.8 Flash Next | `qwen4exp` | Q2, Q4 | 137.10 (41.73 resident) | 165.11 (69.74 resident) | Yes, separate encoder | Built-in MTP |
| Muse Spark Open (816B, 42B active) | `muse-spark` | UD-IQ2_XXS, MXFP4, Q8_0 (10-shard split) | 210.08 | 814 | Yes, separate encoder | DFlash 2 (4.43) |
| HY4-Flash (219B, 11.6B active) | `hy_v4_flash` | Q4_K_M, Q8_0 | 157 (97.78 resident) | 213.14 (154.13 resident) | Yes, separate encoder | DFly2 (0.84) |
| Amazon Ergo (1.1T, 55B active) | `ergo` | IQ2_XXS/Q2_K, IQ2_XXS/MXFP4, MXFP4 | 326.54 (318.54 resident) | 583.00 (575.00 resident) | No | DSpark (`ergo-dspark`, 3.32) |
| Mistral 5 Nano (95B, 7B active) | `mistral5` | MXFP4 | 51.39 | 51.39 | No | Built-in MTP (`blk.40`) |

What fits where, from the guides (resident unless noted):

| Machine | Starting point |
| --- | --- |
| 64 GB Mac | Qwen3.8 Q2 at 8K context (chat and short requests; not enough for coding agents); Mistral 5 Nano MXFP4 with SSD streaming |
| 96 GB Mac | Mistral 5 Nano MXFP4 (resident); Qwen3.8 Q2 |
| 128 GB Mac | Mistral 5 Nano MXFP4 (resident); GLM 5.3 Flash Q2 with modest context; Qwen3.8 Q4 (full 262K context); V4.1 Q2 with SSD streaming; HY4-Flash Q4_K_M (check that the model and its caches fit) |
| Two 128 GB Macs (tensor) | GLM 5.3 Flash Q4; V4.1 Q2; HY4-Flash Q8_0 (or as a pipeline) |
| Two 128 GB Macs (pipeline) | Muse Spark Open UD-IQ2_XXS |
| 256 GB Mac | GLM 5.3 Flash Q4; V4.1 Q2; HY4-Flash Q8_0; Muse Spark Open UD-IQ2_XXS |
| 256 GB + 128 GB pair (tensor or pipeline) | V4.1 MXFP4; Amazon Ergo Q2 (tensor, measured over Thunderbolt 5 RDMA up to 128K context) |
| 512 GB Mac | V4.1 MXFP4; Amazon Ergo IQ2_XXS/MXFP4 or Q2; Muse Spark Open MXFP4 |
| 768 GB+ Macs (tensor or pipeline) | Amazon Ergo MXFP4 |

---

## 3. Systems

### 3.1 Backends

| Backend | Hardware | Build | Notes |
| --- | --- | --- | --- |
| **Metal** | Apple Silicon Macs; fast paths for M3 and M5 (including the M5 tensor units) chosen automatically | `make` | The only inference backend. The Jucee app bundles this engine |
| **CPU** | Apple Silicon Macs | `make cpu` | A correctness reference for tests and first-token checks, not an inference backend |

The engine's Makefile stops on any host other than macOS, and the binaries offer
`--metal | --cpu` only. The Jucee app (launcher, supervisor, console) is macOS 15
or later. The `gguf-tools` quantizers are plain C and still build on Linux, so a
large Linux machine can convert weights; it cannot run them.

### 3.2 What each model can do across machines

Tensor mode between Macs uses **asymmetric tensor and expert parallelism**: the
planner caps each Mac's share of routed experts and attention heads to what its
memory holds and balances work by measured speed instead of forcing equal 50/50
splits (so mismatched Macs like a 512 GB Mac Studio and a 128 GB MacBook Pro run
together without OOMing the smaller machine). It runs over Thunderbolt RDMA or
TCP, with two or more ranks (`--tp-workers N`). At three or more every rank links to every
other (the mesh), each link over RDMA where a cable joins its two machines and
over TCP where none does, and the app starts more than one rank on a Mac when
a world has more ranks than machines. Pipeline stages always carry activations
over TCP. RDMA over Thunderbolt needs macOS 26.2 and Thunderbolt 5 on both Macs,
and is switched on once per Mac: on macOS 27 in System Settings > Privacy &
Security > Developer Tools > RDMA over Thunderbolt, on macOS 26 in macOS
Recovery (`rdma_ctl enable` in its Terminal; Apple's TN3205); a Mac without it links over TCP, and the engine's log
says so. The app gives each Thunderbolt port its own address itself
(`docs/APP_BUNDLE.md`, *Thunderbolt for RDMA*).

| Model | SSD streaming | Tensor parallel | Pipeline | Vision |
| --- | --- | --- | --- | --- |
| DeepSeek V4 Flash (not in the release) | Yes | Two or more Macs; DSpark drafts and every rank verifies the block | Yes | Vision Exp checkpoint only |
| DeepSeek V4.1 Flash | Yes | Two or more Macs on Metal: "DeepSeek V4.1 runs tensor parallelism above two machines on Metal only"; DFly2: the leader drafts and every rank verifies | Stages start at layers 1, 2, 8, 14 or 20 and hold their layers resident; DFly2 drafts across stages; the image input rides on the coordinator, the stage from layer 0 | Yes |
| DeepSeek V4 PRO (parked) | Yes (slow on 128 GB) | Not documented | Yes (Q4 split over two Mac Studios) | No |
| GLM 5.2 (parked) | Yes | Two Macs (IQ2_XXS tested) | Yes | No |
| GLM 5.3 | Yes | Two Macs: the `IQ2_XXS`, `Q2_K` and `Q4_K` layouts are accepted, given the memory | Yes; DFlash 2 drafts across stages | No |
| GLM 5.3 Flash | Yes | Two or more Macs; DFly2 (or built-in MTP fallback): the leader drafts the block and every rank verifies it | Yes; DFly2 (or built-in MTP fallback) drafts across stages | Yes |
| Qwen3.8 Flash Next | Yes, one Mac alone; not with Tensor, Pipeline or built-in MTP | Two or more Macs; MTP split across the ranks, the image input and steering on every rank; batched sessions run the native batch, each layer's FFN gate carrying every session's row | Yes; MTP drafts on the head stage and every stage verifies; the image input rides on the coordinator, the stage from layer 0 | Yes |
| Muse Spark Open | Yes | Two or more Macs: whole experts a rank by the planner's shares, one FFN gate a layer; attention, the router and the head whole on every rank; DFlash 2: the leader drafts the block and every rank verifies it | Yes; a stage starts at any layer, one `n_embd` row a token crosses; DFlash 2 drafts across stages | Yes |
| HY4-Flash | Yes | Two or more Macs: by default the leader runs the whole graph and every other rank serves its share of the routed experts; with the attention split every rank runs the whole graph; DFly2 and the image input on every rank | Yes; DFly2 drafts across stages; the image input rides on the stage from layer 0 | Yes |
| Amazon Ergo | Yes | Two or more Macs: asymmetric expert, KV-head, FFN, and vocab splits; DSpark drafts on the leader and every rank verifies through armed RDMA verify windows | Yes; a stage starts at any layer, one `n_embd` row a token crosses; DSpark drafts across stages | No |

All six release families (DeepSeek V4.1 Flash, GLM 5.3 Flash, Qwen3.8 Flash
Next, Muse Spark Open, HY4-Flash, and Amazon Ergo) also support **Co-Prefill**
(a smaller second Mac accelerates prompt prefill with bit-identical output while
the main Mac decodes) and **self-healing failover / live cable recovery**
([`docs/NODE_LOSS.md`](docs/NODE_LOSS.md)).

DFly2 drafts for DeepSeek V4.1 Flash, GLM 5.3 Flash and HY4-Flash; DFlash 2
drafts for Muse Spark Open and full GLM 5.3; built-in MTP drafts for Qwen3.8
Flash Next and GLM 5.3 Flash; DSpark drafts for Amazon Ergo (`ergo-dspark`) and
parked DeepSeek V4 Flash checkpoints (not PRO).

With SSD streaming on, streamed drafters are on by default for Muse Spark Open
(DFlash 2), Amazon Ergo (DSpark) and single-Mac full GLM 5.3 (DFlash 2);
`DS4_STREAMED_DRAFTERS=0` opts out. DeepSeek V4.1 Flash DFly2 remains opt-in
for SSD streaming because its low-residency 128 GB MBP case regressed even with
the larger cache. GLM 5.3 Flash streaming keeps built-in MTP fallback;
Qwen3.8 Flash Next streaming MTP and HY4-Flash streaming drafting are not
supported.
