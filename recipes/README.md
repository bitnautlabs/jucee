# Recipes

A recipe is how a model file this house runs was made, written as a script that
makes it again. Each one starts from a file anybody can get (a download target
of `ds4/download_model.sh`, or another recipe's output) and ends with the file
the engine is given.

A recipe's entry on this page says:

- what it starts from and what it produces, by file name;
- why it exists: what was wrong with the file before it;
- what it measured: speed on the machine it was measured on, and quality
  against the official outputs in `ds4/gguf-tools/quality-testing`, both files
  scored the same way. A recipe whose quality was not measured is not a recipe
  yet.

Run a recipe from the repository root. It reads and writes the models folder,
`~/Models` unless `MODELS` says otherwise, and never touches the file it starts
from.

| Recipe | Produces | Why |
|---|---|---|
| [`glm53-flash-q4-q8attn.sh`](glm53-flash-q4-q8attn.sh) | `GLM-5.3-Flash-Q4_K-AttnQ8.gguf` | The published GLM-5.3 Flash Q4 keeps its KDA projections and output head as BF16 |
| [`glm53-dfly2/glm53-dfly2.sh`](glm53-dfly2/glm53-dfly2.sh) | `GLM-5.3-Flash-DFly2-Q4_K.gguf` | GLM-5.3 Flash's DFly2 drafter is published as a 20.7 GB BF16 checkpoint (Apache 2.0); this recipe writes the 5.47 GiB Q4_K experts + dense projections GGUF (Q8_0 MLA k_b/v_b & eh_proj) |
| [`glm53-dflash2-q8.sh`](glm53-dflash2-q8.sh) | `GLM-5.3-DFlash2-Q8_0.gguf` | The full GLM-5.3's drafter, the same way (the full GLM-5.3 is not offered in the app this release: a fast follow) |
| [`glm53-flash-q2-dense-q4.sh`](glm53-flash-q2-dense-q4.sh) | `GLM-5.3-Flash-Q2-DenseQ4K-<groups>.gguf` | The Q2's dense weights, read whole every token, at Q4_K from the FP8 source |
| [`ds4f-vision-q2q4-dense-q4.sh`](ds4f-vision-q2q4-dense-q4.sh) | `DeepSeek-V4-Flash-Vision-Exp-Q2Q4Mix-<family>Q4K.gguf` | V4's dense families, one at a time, at Q4_K |
| [`ds4f-vision-q8k-experts.sh`](ds4f-vision-q8k-experts.sh) | `DeepSeek-V4-Flash-Vision-Exp-Q8KExperts-AProjQ8-SExpQ8-OutQ8.gguf` | Every routed expert at Q8_K: the pair's file, the score's ceiling |
| [`qwen38-iq2xxs-mxfp4down.sh`](qwen38-iq2xxs-mxfp4down.sh) | `Qwen3.8-Flash-Next-IQ2XXSImatrix-MXFP4Down-MTP.gguf` | Gate/up at 2 bits with the Q4's MXFP4 down kept: between the Q4 and the Q2 |
| [`muse-spark-q2k-q4k.sh`](muse-spark-q2k-q4k.sh) | `Muse-Spark-Open-816B-A42B-<GateUp>GateUp-<Down>Down[-DenseQ4K].gguf` | The published Muse Spark files offer no 2/4-bit mix; from ggml-org's Q8_0 read in place, with Unsloth's imatrix |
| [`muse-spark-dflash2-q8.sh`](muse-spark-dflash2-q8.sh) | `Muse-Spark-Open-DFlash2-Q8_0.gguf` | Muse Spark's DFlash 2 drafter is published as a BF16 checkpoint; this builds the Q8_0 the engine reads, which `download_model.sh muse-spark-dflash2` fetches as published |
| [`hy4-dfly2/hy4-dfly2.sh`](hy4-dfly2/hy4-dfly2.sh) | `Hy4-flash-DFly2-Q8_0.gguf` | HY4-Flash's DFly2 drafter ships as BF16 tensors inside the last shard of tencent/Hy4-flash; this builds the Q8_0 the engine reads, which `download_model.sh hy4-dfly2` fetches as published |
| [`dsv41-dfly2/dsv41-dfly2.sh`](dsv41-dfly2/dsv41-dfly2.sh) | `DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf` | DeepSeek V4.1 Flash's DFly2 drafter (`AngelSlim/DS-V4.1-Flash-DFly2-B6`, Apache 2.0) keeps upstream FP4 experts losslessly repacked as MXFP4 with Q8_0 attention and correction weights, beating DSpark on short and long context |

An entry below with no measurement of its own is a candidate, not a recipe,
and "Quantizations to compare" is what it is measured on.

## Each recipe

### `glm53-flash-q4-q8attn.sh`

Starts from `GLM-5.3-Flash-Q4_K.gguf` (`download_model.sh glm53-q4`). The
published Q4 was built before `glm53_quantize.py` stored the dense weights of a
Q4 as Q8_0 (ds4 commit 10badf6), so its 34 KDA layers keep `kda_q`, `kda_k`,
`kda_v` and `kda_output`, and the output head, as BF16: 11.4 GiB read on every
decoded token, more than all the routed experts. Those tensors are BF16 in the
official checkpoint too, so converting them inside the file gives what a rebuild
with the current recipe would, without the source download: 137 tensors, 4.54
GiB smaller.

Measured on the Studio, 2026-10-08, the same engine build, both files:

| | Q4 | AttnQ8 |
|---|---|---|
| decode, 16k context | 30.0 tok/s | 34.8 tok/s |
| decode, 64k context | 29.5 tok/s | 34.0 tok/s |
| prefill, 16k context | 519 tok/s | 583 tok/s |

Quality, `score_official` against the Z.AI FP8 endpoint (lower NLL is better):
100 cases at 4096 context, NLL 0.30056 -> 0.29965, wins 47/53, first token 90
-> 90, greedy prefix 9.48 -> 9.93; 8 long code cases at 8192 context, rendered,
NLL 0.50915 -> 0.51445, wins 4/4, first token 6 -> 6. The long fixture is eight
cases, and its +1% sits inside their spread (per-case deltas run both ways): it
is the number to watch if this file is rebuilt.

### `glm53-dfly2/glm53-dfly2.sh`

Starts from `AngelSlim/GLM-5.3-Flash-DFly2-B6` (`config.json` and four BF16
safetensors shards, ~20.7 GB, Apache 2.0) and builds
`GLM-5.3-Flash-DFly2-Q4_K.gguf` (5.47 GiB, 93 tensors) with
`ds4/gguf-tools/glm53_dfly2_convert.py`. Three sparse MoE draft layers (128
routed experts, 3 active, 1 shared expert) paired with target DSA layers 35, 39
and 43 (KV sharing + top-2048 index sharing), block size 6, `slot0` hidden
fusion and intra-block hidden/attention correction, with zero drafter KV cache
and zero drafter prefill. Routed experts, shared FFN, attention projections and
`hidden_correction.*` dense matrices are quantized to `Q4_K`, MLA `k_b`/`v_b`
and `eh_proj` to `Q8_0`, HC matrices to `BF16`, and norms / routers / gates
kept `F32`; the converter verifies round-trip integrity and finite bounds. The
app downloads the pre-built GGUF directly via `download_model.sh glm53-dfly2`
(`jucee/GLM-5.3-Flash-DFly2`, verified by byte length and SHA-256) and attaches
it with `--dflash --mtp-model`.

Measured 2026-11-27 (`bf66b3f`) on `GLM-5.3-Flash-Q4_K-AttnQ8.gguf`, 256 greedy
tokens across 4K, 8K, 48K and 110K prose + code prompts (8 prompts each;
`textHash` 100% identical to one-row decode in every run):

| Topology | Plain | Embedded MTP | Old DFlash 2 | DFly2 |
| --- | ---: | ---: | ---: | ---: |
| Studio alone (mean decode, 8 prompts) | 52.8 t/s | 75.4 t/s | 73.4 t/s | **82.9 t/s** (+10.0% vs MTP, +12.9% vs DFlash 2) |
| Studio + MBP tensor pair (mean decode, 8 prompts) | 53.5 t/s | 60.0 t/s | — | **67.8 t/s** (+13.0% vs MTP, won 8/8) |
| Studio + MBP pipeline N=2 (mean decode, 8 prompts) | 39.5 t/s | 57.8 t/s | 56.2 t/s | **63.1 t/s** (+9.2% vs MTP, +12.3% vs DFlash 2) |
| Studio + MBP pipeline N=2 (110K prefill) | 2,167 t/s | 2,152 t/s | 1,320 t/s | **2,074 t/s** (+57% vs DFlash 2) |

Pipeline N=3 (`0:14 | 15:24 | 25:output`, `DS4_GLM53_PREFILL_CHUNK=4096`) also
matched plain decode bit-for-bit across all 4 prompts (47.5–77.7 t/s vs 40.2–40.4
t/s plain).

### `glm53-dflash2-q8.sh`

The same drafter family for the full GLM-5.3, from `incoai/GLM-5.3-DFlash2`
(`download_model.sh glm53full-dflash2`), the same licence and the same
conversion. Six layers at the target's 6144 width, 64 heads over that residual,
reading target layers 5, 19, 33, 47, 61 and 75 of 78, a block of 8; 2.50 GiB as
Q8_0. The engine takes it with `--dflash --mtp-model <file>` beside any glm-dsa
GGUF; the supervisor writes it in by default and the glm53-full packages fetch
it. The file's family prefix `GLM-5.3` also matches Flash's files, so the
supervisor takes the longest matching family when both drafters sit in one
directory.

Measured on the Studio, 2026-10-10, `GLM-5.3-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K`
(197 GiB), 256 greedy tokens, the same text as one-row decode in every run:

| Run | Off | DFlash 2 |
|---|---|---|
| raw continuation, whole block | 27.7 tok/s | 35.9 tok/s |
| raw continuation, confidence cutoff (the default) | 27.6 tok/s | 37.7 tok/s |
| chat with thinking, through the app | 27.3 tok/s | 30.9 tok/s |

A verified row cost this model 12.7 ms in those runs, 6.9 of it the IQ2_XXS
experts, so a block of four needed about 2.3 kept tokens to break even; that is
why the block ends where
the drafter's confidence product falls below 0.5 (`DS4_DFLASH_CONF`).

### `muse-spark-dflash2-q8.sh`

Starts from `nvidia/Muse-Spark-Open-816B-A42B-DFlash2` (`config.json` and
`model.safetensors`, fetched with a resumable `curl` from the copy in
`jucee/Muse-Spark-Open-DFlash2`), a BF16
checkpoint under the NVIDIA Open Model Agreement, converted on the machine that
runs it. Five Qwen3-style layers at the target's 8192 width (128 query heads
and 16 KV heads of 64, a 24,576-wide MLP, a 2,048-token sliding window),
reading target layers 3, 19, 31, 47 and 59 of 62, a block of 8, the selector's
rank 256 and top 16, mask token 201817. Its head carries the target's own
transform (logits times 0.1768, softcapped at 20), which the converter writes
into the file. The engine takes it with `--dflash --mtp-model <file>` beside a
Muse Spark GGUF; the supervisor writes it in when the file sits beside the
model, and the muse-spark-iq2xxs package fetches it.

### `hy4-dfly2/hy4-dfly2.sh`

Starts from tencent/Hy4-flash (`config.json` and the last shard,
`model-00148-of-00148.safetensors`, 1,691,383,434 bytes, fetched with a
resumable `curl` into `$MODELS`), whose `model.dfly_layers.*` tensors are the
DFly2 drafter in BF16, under the Tencent Hy License; `dfly2_convert.py`
converts them on the machine that runs it. Five MLA layers at the target's
3072 width (32 heads, a 9,216-wide MLP) that share the target's KV cache and
indexer picks (top 2,048) of its sparse layers 25, 29, 33, 37 and 41 of 42,
an MTP fusion of the token embedding with the target hidden state (its
per-channel gate folded into the `eh_proj` rows), a hidden-correction MLP, a
confidence head (carried, not read by the engine, as vLLM does not read it)
and a final norm. A block is 7: the bonus token plus six mask
tokens (mask token 120009). Matrices are Q8_0; `--bf16` keeps them BF16 and
writes `Hy4-flash-DFly2-BF16.gguf` (`attn_k_b`/`attn_v_b` stay Q8_0 either way,
the per-head row dot reads Q8_0, and the folded `eh_proj` is quantized from its
float32 product), 0.84 GiB as Q8_0. The converter is
`ds4/gguf-tools/dfly2_convert.py`. `download_model.sh hy4-dfly2`, which the
Models screen's HY4-Flash package runs, fetches the Q8_0 this writes, as
published in `jucee/Hy4-flash-DFly2`. The engine takes it
with `--dflash --mtp-model <file>` beside the HY4-Flash GGUF
(`make test-hy4-dfly2-gguf` checks the file against the engine's binder), and
the supervisor writes it into an HY4-Flash entry with `dflash` on when the file
sits beside the model, by `DFly2` in its name. No measurement yet; measurements
come from the Studio.

### `dsv41-dfly2/dsv41-dfly2.sh`

Starts from `AngelSlim/DS-V4.1-Flash-DFly2-B6` (Apache 2.0, Tencent AngelSpec),
converted with `ds4/gguf-tools/dsv41_dfly2_convert.py` to
`DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf` (`8,089,815,872` bytes / `7.53` GiB,
SHA-256 `f00d475c93a5f1ca9f9e7df647c3c2d01e3d2eb488296f31fa019c908972b499`, `93`
tensors; published at `jucee/DeepSeek-V4.1-Flash-DFly2` and downloaded by
`download_model.sh ds41f-dfly2`). Three sparse MoE draft layers (`128` routed
experts, `3` active, `1` shared expert, mHC-4 residual streams) sharing the
target's sliding-window and sparse top-512 compressed KV at layers `[28, 32, 36]`
(zero drafter KV cache, zero drafter prefill), block size 6, `slot0` MTP fusion
and gated attentive hidden correction. Routed experts are losslessly repacked
from upstream FP4 E2M1 + E8M0 into `MXFP4`, attention / shared-expert /
correction matrices are `Q8_0`, mHC projections are `F16`, and norms / routers /
sinks / biases are `F32`.

Measured on `ds41f-q2` and `ds41f-mxfp4`, 2026-11-28 (build `eaaa72e6c`), 256
greedy tokens across 4K, 8K, 48K and 110K prose + code prompts (standalone
Studio 8/8 bit-exact greedy text match vs DSpark):

| Prompt | Standalone `ds41f-q2` DSpark | Standalone `ds41f-q2` DFly2 | TP Pair `ds41f-q2` DSpark | TP Pair `ds41f-q2` DFly2 | TP Pair `ds41f-mxfp4` DSpark | TP Pair `ds41f-mxfp4` DFly2 |
|---|---:|---:|---:|---:|---:|---:|
| 4K prose / code | 60.6 / 117.3 t/s | **61.1 / 118.1 t/s** | 61.8 / 110.6 t/s | 60.5 / 98.8 t/s | 55.2 / 86.5 t/s | **56.8 / 90.1 t/s** |
| 8K prose / code | 59.1 / **99.0 t/s** | **64.4** / 92.1 t/s | 64.0 / 100.6 t/s | 60.4 / 90.6 t/s | 52.5 / **102.4 t/s** | **59.3** / 97.7 t/s |
| 48K prose / code | 56.1 / 94.3 t/s | **58.4 / 95.5 t/s** | 56.9 / 90.8 t/s | **62.9** / 90.0 t/s | **59.8** / 83.5 t/s | 56.2 / **84.5 t/s** |
| 110K prose / code | 57.8 / 98.5 t/s | **59.8 / 100.1 t/s** | 77.5 / 100.6 t/s | **103.3 / 110.8 t/s** | 49.0 / 75.0 t/s | **86.3 / 83.3 t/s** |
| **8-prompt mean** | 80.34 t/s | **81.19 t/s (+1.1%, 7/8)** | 82.85 t/s | **84.66 t/s (+2.2%)** | 70.49 t/s | **76.78 t/s (+8.9%, 6/8)** |
| **48K + 110K mean** | 76.68 t/s | **78.45 t/s (+2.3%, 4/4)** | 81.45 t/s | **91.75 t/s (+12.6%)** | 66.83 t/s | **77.58 t/s (+16.1%, 3/4)** |

On `ds41f-mxfp4` TP pair, prefill is also faster on 8/8 prompts (`2,324` vs
`2,113 t/s` mean, `+14–23%` at 4K–8K and `+6.9%` at 110K code) because DFly2
requires no drafter prefill and no drafter KV cache.

Mode proofs on `ds41f-q2` and `ds41f-mxfp4` (build `e2ad4ef`, 2026-11-27):
standalone vision 6/6, exact sampling `T=1.0` (`51.7–52.0 t/s`), standalone SSD
streaming + DFly2 (`15.0–15.2 t/s` wall / `30.9–31.7 t/s` decode, `166–177`
accepted/512), TP pair vision 6/6, TP pair SSD streaming + DFly2 (`14.4–14.9
t/s` wall / `32.0–33.8 t/s` decode, `166–201` accepted/512), N=2 pipelines
(`ds41f-q2` `0:19|20:output` `41.0–41.3 t/s`, `ds41f-mxfp4` `0:13|14:output`
`42.5–42.9 t/s`), and N=3 pipeline (`0:13|14:19|20:output`) vision 6/6 + text
(`41.4–43.4 t/s`, `174–175` accepted/512).

### `glm53-flash-q2-dense-q4.sh`

Starts from `GLM-5.3-Flash-Q2.gguf` (`download_model.sh glm53-q2`) and the
official FP8 checkpoint `zai-org/GLM-5.3-Flash` at revision
`84c6a6aa9497188e15a635ba793b0f95a79b1033`, of which only the chosen tensors are
read, streamed; the rest are the Q2 file's own bytes. In the Q2 file the dense
weights are ~7.5 GiB, most of them Q8_0 (the attention 5.14 GiB, the shared
experts 1.07, the output head 0.64, the dense FFN 0.46, the routers 0.19),
against ~2.2 GiB of routed experts a token (8 of 288 in each of 42 layers, 7.08
MB an expert a layer). Q4_K on the attention groups reads 1.74 GiB less a token,
on all six groups 3.05 GiB less (`gguf_tensor_inventory.py` on the Q2 file). The
question is the score: each group is built alone first, as
`ds4/gguf-tools/README.md` asks, and only groups that each hold it are combined.

`GROUPS` picks them, comma-separated: `linear-attention`, `full-attention`,
`shared-expert`, `dense-ffn`, `embedding`, `output`, or `all`. The default is the
two attention groups. The embedding saves disk only: a token reads one row of
it. Before it accepts the file, every tensor the groups do not name must be the
Q2 file's own bytes, and every one they do name the Q4_K of the official FP8
weights.

### `ds4f-vision-q2q4-dense-q4.sh`

Starts from the Vision-Exp Q2/Q4 mix (`download_model.sh ds4f-vision-q2-q4`) as
the template, and the official safetensors `deepseek-ai/DeepSeek-V4-Flash-Vision-Exp`
at revision `e46e16bf6035c6f317eb2ac7458eb0362926d402` (`HF_SRC`), from which
`deepseek4-quantize` regenerates every tensor. A decoded token reads all of V4's
dense weights and 6 of 256 routed experts a layer: ~7.1 GiB of dense weights,
6.2 GiB of them Q8_0 (the attention projections 4.55 GiB, the shared experts
1.07, the output head 0.54), against ~1.7 GiB of experts (6 of 256 in each of 43
layers, 7.08 MB an expert a layer). Q4_K reads 2.14 GiB less a token on the
attention projections, 0.50 on the shared experts, 0.25 on the head
(`gguf_tensor_inventory.py` on the template). `ds4/gguf-tools/README.md` asks for
each family alone before they are combined, and warns that Q8-only fusions fall
back to the generic path, so only a whole run says whether it pays.

`FAMILY` picks one: `attention-proj` (the default), `shared` or `output`.
Because every tensor is regenerated, before the write the experts this file does
not mean to change are regenerated once each -- an IQ2_XXS layer and a Q4_K one
-- and must checksum as the template's. They need the imatrix the template was
made with (`IMATRIX`); without it IQ2_XXS falls back to weight energy and the
comparison would hold two changes.

### `ds4f-vision-q8k-experts.sh`

Starts from the same template and the same official safetensors (`HF_SRC`). The
app runs V4 at 2 bits (IQ2_XXS gate/up, Q2_K down) in 37 of 43 layers so that
one 128 GB Mac holds it. A pair holds more, and this is the file closest to the
official weights a pair can: 277e9 expert weights at Q8_K's 9.125 bits are ~294
GiB, ~302 GiB with the dense weights (computed; the recipe's dry run prints the
exact size), against the pair's 364 GiB a launch can get ("Quantizations to
compare"). Whether the
planner can place it with the MacBook Pro's share is the first thing its launch
says. Its score is the ceiling the 2- and 4-bit files are measured against; its
speed says what reading four times the expert bytes costs a pair. Its dry run
reads the shard headers only and must show all 129 routed expert tensors, and
nothing else, changing type, each to Q8_K.

### `qwen38-iq2xxs-mxfp4down.sh`

Starts from `Qwen3.8-Flash-Next-Q4.gguf` (`download_model.sh qwen38-q4k`), the
template whose every other tensor is copied byte for byte; the official BF16
checkpoint `Qwen/Qwen3.8-Flash-Next` at revision
`de4b8e4d43b917e7706784d8bb445c9af86a3540` (`HF_SRC`); and the imatrix the Q4
pack was calibrated with (`IMATRIX`; `qwen4_iq2.py` checks its SHA-256). The Q4
keeps gate/up at Q4_K (43.1 GiB) and the Q2 takes both projections to 2 bits;
this takes gate/up to IQ2_XXS (~19.7 GiB) and leaves the MXFP4 down projections,
so a score against both says which half of the experts the quality lives in. A
token reads 10 of 512 experts in each of 48 layers (2.71 MB each, ~1.2 GiB a
token at Q4), so the speed to expect is small; the 95.37 GiB of n-grams stay on
disk either way. A run that stops resumes: a second run verifies the tensors
already written and goes on. If the assembly did not copy the disk-only n-gram
table, the native packer appends it from the template, a verified n-gram GGUF of
the same checkpoint.

### `muse-spark-q2k-q4k.sh`

Starts from ggml-org's Q8_0 split (`download_model.sh muse-spark-q8-split`: ten
shards, 813.8 GiB, read in place, never joined) and Unsloth's importance matrix
beside them (`imatrix_unsloth.gguf`, the one its UD files were calibrated with:
per-expert statistics for every routed tensor and a vector for every dense
projection). The published files offer no 2/4-bit mix. Every routed tensor is
4,096 x 4,096 x 256, three a layer, 62 layers: 799G routed weights, so the
experts alone are 191.8 GiB at IQ2_XXS, 244.2 at Q2_K, 418.6 at Q4_K, and the
dense weights 18.25 GiB at the published mix (Q8_0 attention gate, latents, k
and v; Q6_K q, output and head; Q4_K embedding). Against the GPU budgets read
on 2026-10-18 (the Studio 246 GiB, the pair 364, "Quantizations to compare"):

| gate/up + down | Experts (GiB) | File (GiB) | Fits |
|---|---|---|---|
| IQ2_XXS + IQ2_XXS | 191.8 | 210.1 | the Studio alone (35 GiB spare), the pair |
| IQ2_XXS + Q2_K | 209.3 | 227.6 | the Studio alone (18 GiB spare), the pair |
| Q2_K + Q2_K | 244.2 | 262.4 | the pair only |
| IQ2_XXS + Q4_K | 267.4 | 285.7 | the pair only (78 GiB spare) |
| Q2_K + Q4_K | 302.2 | 320.5 | the pair only (43 GiB spare) |
| Q4_K + Q4_K | 418.6 | 436.9 | nowhere: 73 GiB past the pair |

A token reads 8 experts a layer, so the down projection's type is most of the
difference in bytes a token (6.0 GiB of experts at IQ2_XXS, 9.9 at Q2_K/Q4_K,
against ~17.3 GiB of dense); the score says which half of the experts the
quality lives in, the question the Qwen3.8 recipe asks.

`GATEUP` picks the gate/up type: `iq2_xxs` (the default) or `q2_k`. `DOWN` picks
the down type: `q4_k` (the default) or `q2_k`. `DENSE=q4k` also writes the
attention q and output, the attention gate and both latent projections at Q4_K,
weighted by the matrix's dense entries (the first calibrated dense Q4_K this
house can make; k and v stay Q8_0, the head Q6_K); the default keeps the
published mix. Each setting is a file of its own, scored alone before any two
are combined, as the GLM and V4 recipes ask.

The run is CPU work for hours (every expert of every layer through the reference
quantizers; the tool prints each routed tensor's time) and needs the source and
the output on one disk: up to 321 GiB beside the 814. A run that stops resumes
from its `.partial` and the record beside it.

`gguf_requant.py` dequantizes every type it writes (`ds4q_dequantize_row`) and
checks the relative RMS error before a file is accepted, against GGML's
reconstruction grid, not the writer's search grid: a decoder written from the
encoder's side passes its own round trip. The quant library's first IQ2_XXS
decoder read the writer's search levels (1, 3, 5, 7) and decoded every value
eight times too small; the check read 0.886 and caught it (2026-10-18). With
GGML's reconstruction grid (8, 25, 43, 62, as `ds4.c` carries it) the error on
Gaussian data was 0.345.

## Quantizations to compare (2026-10-14)

Each file below is measured three ways, each through the app, the same
conditions on each: the MacBook Pro alone, the Mac Studio alone and the pair.
In each column: decode one token a step and with the family's speculative
decoding (GLM-5.3 DFlash, V4 DSpark, Qwen3.8 MTP), the prefill rate on the
long prompt, and the score of the family's long fixture against the official
continuations. A file a column cannot hold is not run there; the planner's
refusal is the record of it.

What a launch can hold, from each machine's GPU limit (`sysctl
iogpu.wired_limit_mb`, read 2026-10-18) less the 2 GiB the engine keeps
back: the MacBook Pro 118 GiB, the Studio 246 GiB, the pair 364 GiB. Resident
sizes below are a
file's bytes less what stays on disk (Qwen3.8's n-grams, V4.1's Engram rows),
from the file where it is on this machine and computed from bits a weight
where it is not (marked); KV and buffers come on top.

Why the dense weights: a decoded token reads every dense weight but only a
few routed experts, and in every family the dense weights are the larger
read -- GLM-5.3 Flash ~7.5 GiB against ~2.2 GiB of experts (8 of 288 in 42
layers), V4 Flash ~7.1 against ~1.7 (6 of 256 in 43), Qwen3.8 ~5.1 against
~1.2 (10 of 512 in 48), from `gguf_tensor_inventory.py` on each file. Q4_K
in place of Q8_0 on them is the largest cut in bytes a token on offer; the
score decides whether it is kept.

| Family | File | Made by | Resident | Asks |
|---|---|---|---|---|
| GLM-5.3 Flash | `GLM-5.3-Flash-Q2.gguf` | `download_model.sh glm53-q2` | 89.9 GiB | the baseline the app runs |
| GLM-5.3 Flash | `GLM-5.3-Flash-Q2-DenseQ4K-linear-attention+full-attention.gguf` | `glm53-flash-q2-dense-q4.sh` | ~88.1 GiB | the attention's 1.74 GiB a token less |
| GLM-5.3 Flash | `GLM-5.3-Flash-Q2-DenseQ4K-all.gguf` | `glm53-flash-q2-dense-q4.sh` (`GROUPS=all`) | ~86.8 GiB | every dense group, if each holds the score alone |
| GLM-5.3 Flash | `GLM-5.3-Flash-Q4_K-AttnQ8.gguf` | `glm53-flash-q4-q8attn.sh` | 173.2 GiB | 4-bit experts: the Studio and the pair only |
| DeepSeek V4 Flash | the Vision-Exp Q2/Q4 mix | `download_model.sh ds4f-vision-q2-q4` | 90.9 GiB | not in the release; no gate; kept for the code V4.1 Flash shares |
| DeepSeek V4 Flash | `…-Q2Q4Mix-AProjQ4K.gguf` | `ds4f-vision-q2q4-dense-q4.sh` | ~88.8 GiB | the attention projections' 2.14 GiB a token less |
| DeepSeek V4 Flash | the Vision-Exp MXFP4 experts | `download_model.sh ds4f-vision-mxfp4` | ~145 GiB (computed) | 4-bit experts: the Studio and the pair only |
| DeepSeek V4 Flash | `…-Q8KExperts-AProjQ8-SExpQ8-OutQ8.gguf` | `ds4f-vision-q8k-experts.sh` | ~302 GiB | the pair only, if the planner places it |
| DeepSeek V4.1 Flash | `DeepSeek-V4.1-Flash-1017-MXFP4-experts.gguf` | `download_model.sh ds41f-mxfp4` | 278 GiB (189 GiB of Engram rows on disk) | the baseline; the pair only, at two ranks |
| DeepSeek V4.1 Flash | `DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf` | `download_model.sh ds41f-q2` | ~152 GiB (computed) | 2-bit experts: the Studio alone can hold it, but V4.1 splits only into two ranks |
| Qwen3.8 | `Qwen3.8-Flash-Next-Q4.gguf` | `download_model.sh qwen38-q4k` | 69.7 GiB (95.4 GiB of n-grams on disk) | the baseline the app runs |
| Qwen3.8 | `Qwen3.8-Flash-Next-IQ2XXSImatrix-MXFP4Down-MTP.gguf` | `qwen38-iq2xxs-mxfp4down.sh` | ~46 GiB | gate/up at 2 bits, the down kept |
| Qwen3.8 | `Qwen3.8-Flash-Next-Q2.gguf` | `download_model.sh qwen38-q2` | ~41 GiB (computed) | both projections at 2 bits |
| Muse Spark | `Muse-Spark-Open-816B-A42B-UD-IQ2_XXS.gguf` | `download_model.sh muse-spark-iq2xxs` | 210.1 GiB | the baseline: the Studio alone and the pair |
| Muse Spark | `…-IQ2XXSGateUp-Q4KDown.gguf` | `muse-spark-q2k-q4k.sh` | ~286 GiB (computed) | the down at 4 bits: the pair only |
| Muse Spark | `…-Q2KGateUp-Q4KDown.gguf` | `muse-spark-q2k-q4k.sh` (`GATEUP=q2_k`) | ~321 GiB (computed) | the house Q2/Q4 mix: the pair only |
| Muse Spark | `…-IQ2XXSGateUp-Q2KDown.gguf` | `muse-spark-q2k-q4k.sh` (`DOWN=q2_k`) | ~228 GiB (computed) | the down at Q2_K: the Studio alone, 18 GiB spare |
| Muse Spark | `…-IQ2XXSGateUp-Q4KDown-DenseQ4K.gguf` | `muse-spark-q2k-q4k.sh` (`DENSE=q4k`) | ~280 GiB (computed) | the dense projections at a calibrated Q4_K, 6 GiB a token less |

Both published V4.1 files are already calibrated (`deepseek41.calibration =
imatrix` in their metadata). Not written yet, so not listed: V4.1's dense
weights at Q4_K (`deepseek41_quantize.py` takes no dense groups) and the full
GLM-5.3's dense groups (`glm53_full_quantize.py` takes none). Qwen3.8's
hyper-connection mixers at Q8_0 were made and rejected (`qwen38-q4-hcq8.sh`,
under "Rejected experiments").

No conversion runs while the machines run anything else.

## Rejected experiments

A file made for an experiment is deleted when the experiment is rejected, with
its registry entry; its recipe stays, its entry below saying what was measured and why it was not adopted, so it can be made again.

| Recipe | Produced | Why not |
|---|---|---|
| [`qwen38-q4-hcq8.sh`](qwen38-q4-hcq8.sh) | `Qwen3.8-Flash-Next-Q4-HCQ8.gguf` | MTP 4.7% slower, longer answers (the Studio, recorded 2026-10-17) |
| [`qwen38-q4-mixq4kq6k.sh`](qwen38-q4-mixq4kq6k.sh) | `Qwen3.8-Flash-Next-Q4-MixQ4KQ6K.gguf` | no decode gain (the Studio, recorded 2026-10-17) |
| [`qwen38-q4-q6proj.sh`](qwen38-q4-q6proj.sh) | `Qwen3.8-Flash-Next-Q4-Q6Proj.gguf` | slower prefill, worse scores, for 3% of one-token decode (the Studio, recorded 2026-10-17) |

Each starts from `Qwen3.8-Flash-Next-Q4.gguf` (`download_model.sh qwen38-q4k`)
and copies every other tensor byte for byte.

### `qwen38-q4-hcq8.sh`

One token read 6.85 GB of the Q4 file, and 1.28 GB of it was the four
hyper-connection mixes of every layer (`hc_attn_down`/`up`, `hc_ffn_down`/`up`),
stored F16 and read whole each token. As Q8_0 (32 weights a block, one fp16
scale) they read 0.68 GB: 0.60 GB a token less, the file 176.68 GB. The engine's
hyper-connection kernels take Q8_0 (`kernel_qwen4_hc_*_q8`). The inject vectors
stay F16, because the fused one-token mixer reads them as F16.

Measured on the Studio alone, recorded 2026-10-17, against the Q4 file: the official
fixtures equal (alibaba-100 0.29072 against 0.29060, long 0.12504 against
0.12533), one token a step 72.16 against 70.77 t/s, but MTP 94.98 against 99.67,
and eight answers 14,536 tokens against 12,421. Not adopted.

### `qwen38-q4-mixq4kq6k.sh`

The delta-net qkv and the attention q at Q4_K, and the delta-net gate and out and
the attention output at Q6_K. The Q4 file keeps those dense projections at
Q8_0, read whole every token; requantized from their Q8_0 values
(`ds4/gguf-tools/gguf_requant.py`) they read fewer bytes. An earlier run had put
qkv and q alone at Q4_K at +0.4% on the scores, and another had shown gate, out
and o carrying the Q4_K loss, so those went to Q6_K.

Measured on the Studio alone, recorded 2026-10-17, 8K: MTP 89.78 t/s against
the Q4 file's 91.32, prefill 2,097 t/s against 1,788 in that run; an alternation
of the two files measured no decode gain either. Not adopted.

### `qwen38-q4-q6proj.sh`

The delta-net and attention projections at Q6_K. One token read 6.85 GB of the
Q4 file, 2.2 GB of it the delta net's Q8_0 projections; at Q6_K (from their Q8_0
values, `ds4/gguf-tools/gguf_requant.py`) the file is 0.61 GiB smaller, the
requantization's relative RMS error 2-3%.

Measured on the Studio alone, recorded 2026-10-17, 8K, A B A B: one token a step 74.81 /
75.65 t/s against 72.60 / 72.26, prefill 3.64 / 4.06 s against 3.30 / 3.51;
`qwen38-flash-alibaba-100` 0.29288 nats a token against 0.29060, the long
fixture 0.12592 against 0.12533; eight answers 10,811 tokens in 109 s against
12,421 in 122 s. Not adopted: slower prefill and worse scores for 3% of
one-token decode.
