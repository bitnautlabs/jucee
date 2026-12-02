# DS4 GGUF Tools

This directory contains the offline tools used to build and evaluate DeepSeek
V4 Flash GGUF files for `ds4`.

The important pieces are:

- `deepseek4-quantize.c`: C HF-safetensors to GGUF quantizer.
- `quants.[ch]`: the deliberately small local quantization implementation used
  by the quantizer.  It implements the DS4 output formats we actually ship:
  `q8_0`, `q8_K`, `q4_K`, `q2_K`, and `iq2_xxs`.
- `imatrix/`: dataset and instructions for collecting routed-MoE activation
  importance with `ds4`.
- `quality-testing/`: prompts and scripts used to compare local GGUF variants
  against official DeepSeek V4 Flash continuations.

## Inspect tensor storage without loading a model

`gguf_tensor_inventory.py` reads only GGUF metadata and tensor headers. It
reports storage by quant type, execution role, and normalized per-layer tensor
name, plus the theoretical storage reduction for Q8_0 tensors whose dimensions
are already Q4_K-compatible:

```sh
python3 gguf-tools/gguf_tensor_inventory.py --top 30 \
  gguf/GLM-5.3-Flash-Q2.gguf gguf/DeepSeek-V4-Flash.gguf
```

The Q4_K savings are a checkpoint-planning aid, not a quality or speed result.
The tool does not read, map, or modify tensor payloads.

## Read GGUF metadata without the tensors

```sh
./gguf-tools/gguf_metadata_dump.py FILE.gguf [--key SUBSTR]... [--tokens] [--json]
```

It walks the header's key-value pairs, seeks past arrays instead of reading
them and stops before the tensor-info section, so it never reads tensor bytes
and is safe on a 90 GiB file. `--tokens` decodes the token table and reports
special tokens as escaped codepoints and numeric ids, never as literal text,
so its output is safe to paste anywhere. A control token's name is printable
ASCII, so the angle brackets are escaped as well; otherwise the escaped form
would still be live protocol markup in the output and in any transcript of the
run.

## Join a GGUF split into one file

The engine maps one file. A model published as a llama.cpp split
(`NAME-00001-of-0000N.gguf` …) keeps its metadata and tokenizer in the first
shard and its tensors in the rest, each with a header of its own.
`gguf_join_split.py` writes one header without the `split.*` keys and copies
each shard's data block to the next aligned offset, rebasing the tensor
offsets:

```sh
python3 gguf-tools/gguf_join_split.py \
  gguf/Muse-Spark-Open-816B-A42B-UD-IQ2_XXS-00001-of-00006.gguf \
  gguf/Muse-Spark-Open-816B-A42B-UD-IQ2_XXS.gguf --delete-shards
```

The output is `OUT.partial` with `OUT.partial.json` beside it until every
check passes (each block's tensors compared with the shard's bytes at their
start and end, the whole header re-read against the plan, every offset on
the alignment); a rerun carries on from the last complete block. With
`--delete-shards` each shard goes once its block is checked, so the disk
needs the total plus the largest shard. `download_model.sh muse-spark-iq2xxs`
runs it. Standard library only, so it runs on any machine's system Python.
`gguf-tools/tests/test_gguf_join_split.py` runs the join, its refusals, its
resume and the validator on a Muse Spark split at a test's size, with no model
and no network.

## Validate a Muse Spark GGUF

`muse_spark_validate_gguf.py MODEL.gguf` reads the header and the small F32
vectors and refuses, in its own words, a shard of a split, another
architecture, metadata the engine's open needs, a tensor missing or of
another shape than the converter writes for that header, a tensor type the
engine has no kernel for in its role (Q3_K anywhere, IQ1 types, Q2_K on a
dense projection), and values the converter did not fold (a residual
coefficient outside (0, 1], a block norm centred on zero, a QK-norm that is
not one constant). It prints the shape and what one token reads. The
downloader runs it after the join; it is what a registry entry is made from.
`gguf-tools/tests/test_muse_spark_validate.py` runs it on files at a test's
size: what passes, and each refusal in the tool's own words.

## Requantize a GGUF, or a split of one, with an importance matrix

```sh
python3 gguf-tools/gguf_requant.py \
    ~/Models/Muse-Spark-Open-816B-A42B-Q8_0-split/Muse-Spark-Open-816B-A42B-Q8_0-00001-of-00010.gguf \
    ~/Models/Muse-Spark-Open-816B-A42B-IQ2XXSGateUp-Q4KDown.gguf \
    --rule 'iq2_xxs=ffn_(gate|up)_exps' --rule q4_k=ffn_down_exps \
    --rule 'q6_k=attn_q\.|attn_output|^output\.weight' --rule q4_k=token_embd \
    --imatrix ~/Models/Muse-Spark-Open-816B-A42B-Q8_0-split/imatrix_unsloth.gguf --threads 16
```

The source is one GGUF or the first shard of a llama.cpp split, whose shards
are read where they are; the output is one file without the `split.*` keys.
The first rule a tensor's name matches decides its type (`q2_k`, `q4_k`,
`q6_k`, `iq2_xxs`), from Q8_0, F16, BF16 or F32 values, through
`libds4quants.dylib` (`make -C gguf-tools quants-shared`). With `--imatrix`,
llama.cpp's GGUF importance matrix (`gguf_imatrix.py` reads it by the
tensor names it was collected on), the 2- and 4-bit writers weight their
search by the calibration's column importance, each expert of a routed
tensor by its own; `iq2_xxs` refuses to run without one, and a tensor the
matrix has no entry for is written unweighted and said. A run that stops
resumes from `OUT.partial` and the record beside it, and refuses a partial
another plan left. Every converted tensor's rows at its start, middle and
end are read back through the library's own dequantizers and compared with
their source rows; every untouched one is compared byte for byte at the same
places. `recipes/muse-spark-q2k-q4k.sh`
is the recipe that runs it; `gguf-tools/tests/test_gguf_requant.py` runs
it on a split at a test's size.

Qwen3.8's official Q4 file keeps its delta-net and attention projections in
Q8_0; requantizing them from those values is how
`recipes/qwen38-q4-mixq4kq6k.sh` makes its file.

What it checks before it reports success:

- A converted tensor's relative RMS error must be finite and under a bound
  for the type: Q4_K 20%, Q6_K 6%, Q2_K 60%, IQ2_XXS 75%. On Qwen3.8's
  projections Q4_K runs 7-10% and Q6_K about 2%; on Gaussian test data Q2_K
  and IQ2_XXS run 25-45%.
- Rows that are not whole 256-value blocks, or a source type it cannot read,
  stop it before it writes; so does a rule that matches nothing, and a split
  with a shard missing, out of order or from another split.
- The output header is parsed again and compared with the plan, and every
  offset must sit on the file's alignment and on any coarser boundary, up to
  64 KiB, the source gave the tensor (Qwen3.8's n-gram table must start on a
  page).
- A type that needs the matrix (`iq2_xxs`) stops on a tensor the matrix has
  no entry for; a non-finite or negative importance stops it.
- The record beside `OUT.partial` names the input, the rules, the matrix and
  every tensor's offset, and a partial whose record differs is refused.
- The output is written as `OUT.partial` and renamed to `OUT` only after every
  check passes, so a loader never finds a half-written file at `OUT`.

The importance matrix `gguf_imatrix.py` reads holds, for each tensor `NAME` the collector saw, `NAME.in_sum2` (the sum of squared inputs per input column, one row per expert for a routed tensor) and `NAME.counts` (how many rows went into that
sum, one per expert); a column's importance is sum2 / count. An expert the
calibration never routed to (count 0) takes its own weight energy instead, as
`qwen4_pack.py` does for Qwen3.8, and the reader says so once per tensor.

## Experimental GLM-5.3 Flash dense Q4_K checkpoints

The GLM converter can independently move regular Q8_0 tensor groups to Q4_K.
Routed-expert formats remain controlled by `--artifact`, and narrow projections
that are not 256-element aligned remain Q8_0. For the first isolated test:

```sh
make -C gguf-tools quants-shared
python3 gguf-tools/glm53_quantize.py \
  --hf /path/to/official/GLM-5.3-Flash \
  --tokenizer-template gguf/GLM-5.3-Flash-Q2.gguf \
  --artifact q2 --dense-q4 linear-attention \
  --quants-library gguf-tools/libds4quants.dylib \
  --out gguf/GLM-5.3-Flash-Q2-LinearAttentionQ4K.gguf
```

Available groups are `linear-attention`, `full-attention`, `shared-expert`,
`dense-ffn`, `embedding`, and `output`; `all` selects all six. Comma-separated
groups allow staged combinations. Build each experiment from the official
source checkpoint rather than requantizing an existing Q8_0 GGUF. Validate it
with the identical group selection:

```sh
python3 gguf-tools/glm53_validate_gguf.py \
  --hf /path/to/official/GLM-5.3-Flash \
  --gguf gguf/GLM-5.3-Flash-Q2-LinearAttentionQ4K.gguf \
  --artifact q2 --dense-q4 linear-attention
```

When the complete official checkpoint will not fit on local disk, the converter
can stream only the selected tensors from the pinned Hugging Face revision and
copy every unselected tensor payload byte-for-byte from the baseline GGUF. The
sparse header cache stores the safetensors headers, not the complete checkpoint:

```sh
python3 gguf-tools/glm53_quantize.py \
  --hf /path/to/GLM-5.3-Flash-source-metadata \
  --remote-repo zai-org/GLM-5.3-Flash \
  --source-revision 84c6a6aa9497188e15a635ba793b0f95a79b1033 \
  --tokenizer-template gguf/GLM-5.3-Flash-Q2.gguf \
  --baseline gguf/GLM-5.3-Flash-Q2.gguf \
  --artifact q2 --dense-q4 linear-attention \
  --quants-library gguf-tools/libds4quants.dylib --threads 8 \
  --out gguf/GLM-5.3-Flash-Q2-LinearAttentionQ4K.gguf

python3 gguf-tools/glm53_validate_gguf.py \
  --hf /path/to/GLM-5.3-Flash-source-metadata \
  --remote-repo zai-org/GLM-5.3-Flash \
  --source-revision 84c6a6aa9497188e15a635ba793b0f95a79b1033 \
  --gguf gguf/GLM-5.3-Flash-Q2-LinearAttentionQ4K.gguf \
  --baseline gguf/GLM-5.3-Flash-Q2.gguf \
  --artifact q2 --dense-q4 linear-attention
```

The baseline must use the same tensor names and logical shapes as the pinned
source conversion plan. It supplies unchanged bytes only; all selected Q4_K
tensors are regenerated directly from the official FP8 safetensors. Supplying
`--baseline` to the validator compares every tensor whose layout did not change
byte-for-byte against that baseline.

These are experimental model targets. They require matched quality gates and
same-engine Metal benchmarks before any group becomes part of a release recipe.

## Qwen3.8 IQ2_XXS experiment

`qwen4_iq2.py` builds mixed IQ2_XXS/MXFP4 main weights with
embedded MTP. It quantizes the 48 trunk layers' gate/up experts directly from
the official BF16 checkpoint using the same pinned imatrix as the Q4_K pack.
It then copies every other tensor from an existing combined Q4_K `qwen4exp`
GGUF, including MXFP4 down projections, dense/control weights and MTP.
This isolates the gate/up precision change for a quality comparison.

The Python environment needs NumPy and `huggingface_hub`. Build the existing
native quantizer library with `make -C gguf-tools quants-shared`, then run:

```sh
python3 gguf-tools/qwen4_iq2.py quantize \
  --source /path/to/official-bf16-checkpoint \
  --imatrix /path/to/imatrix_unsloth.gguf_file \
  --library gguf-tools/libds4quants.dylib \
  --experts-dir /path/to/iq2-experts --threads 8

python3 gguf-tools/qwen4_iq2.py assemble \
  --template /path/to/combined-q4k-mtp-pleext.gguf \
  --experts-dir /path/to/iq2-experts \
  --out /path/to/Qwen3.8-Flash-Next-IQ2XXSImatrix-MXFP4Down-MTP.gguf
```

The first stage can run beside the source checkpoint on another machine;
transfer the complete experts directory, including `experts.json`, for
assembly. Repeating the first command verifies completed tensors before
resuming. Assembly refuses existing outputs and verifies every written tensor
before publishing the completed GGUF and its JSON manifest.

The intermediate main model is approximately 50.3 GB. Finish it with the
[native n-gram packer](#native-qwen-n-grams) before inference. Quantization
changes model outputs; fitting weights on disk does not establish a 64 GB
runtime fit or acceptable reasoning quality. Compare with the same evaluator
settings using `ds4-eval --suite hard`.
### Experimental padded Q2_K down projections

Use `--projection down` on both stages to quantize the 48 trunk down
projections directly from BF16, with the pinned imatrix. Their 640 logical
inputs are zero-padded to 768 for three Q2_K blocks per row. Assemble against
the existing IQ2_XXS/MXFP4 combined model, using a new experts directory and
output path. All other tensors, including MTP, are copied unchanged:

```sh
uv run --with numpy --with huggingface_hub python gguf-tools/qwen4_iq2.py quantize \
  --projection down --source /path/to/official-bf16-checkpoint \
  --imatrix /path/to/imatrix_unsloth.gguf_file \
  --library gguf-tools/libds4quants.dylib \
  --experts-dir /path/to/q2-down-experts --threads 8
uv run --with numpy --with huggingface_hub python gguf-tools/qwen4_iq2.py assemble \
  --projection down --template /path/to/IQ2XXSImatrix-MXFP4Down-MTP.gguf \
  --experts-dir /path/to/q2-down-experts \
  --out /path/to/IQ2XXSImatrix-Q2KDownPad768-MTP.gguf
```

This layout requires the padded-down Qwen runtime support. The GGUF stores
physical dimensions `[768, 2560, 512]`; the architecture's expert width remains
640. Metal decode and prefill use the padded weight stride while reading only
640 activation columns. The CPU reference supplies zero activation padding.
The shared expert and MTP retain their original dimensions and formats.
Saving 88 bytes per trunk down row reduces the main model by 5.15625 GiB;
quality and speed must be evaluated for this new recipe.

### Native Qwen n-grams

Finish main-only packs with the original BF16 n-gram shards, not the old
quantized sidecar:

```sh
python3 gguf-tools/qwen4_native_ngrams.py \
  --model /path/to/IQ2XXSImatrix-Q2KDownPad768-MTP.gguf \
  --source /path/to/Qwen3.8-Flash-Next \
  --source-revision de4b8e4d43b917e7706784d8bb445c9af86a3540 \
  --output gguf/Qwen3.8-Flash-Next-Q2.gguf
```

The source directory needs its index and the safetensors shards containing
`ple.ple_embedding` tensors. The packer checks the hash constants, copies all
main/MTP tensor bytes unchanged, and appends the original BF16 table at a
page-aligned offset. It verifies every copied payload before publishing the
file and its checksum report. Allow space for the complete new file plus
16 GiB spare. An incomplete output is never a runnable release artifact.
`gguf-tools/tests/test_qwen4_native_ngrams.py` checks that the packaging is
lossless: the source BF16 bytes and the calibrated tensors survive it.

For the Q4 pack, use its main GGUF as `--model`. `--source` can also be a
previously verified native n-gram GGUF from the same pinned checkpoint.
This avoids keeping a second copy of the original safetensors. The final
Q2 and Q4 files include 95.37 GiB of disk-only n-grams; no table precision
is lost, and the main-model quantization is unchanged.

## Build

```sh
make -C gguf-tools
```

The quantizer is plain C and does not link GGML.  GGUF metadata handling,
safetensors loading, FP4/FP8 dequantization, and the quantizers used by our Q2
and Q4 recipes live in this directory.  `quants.c` writes `q4_1`, `q8_0`, `q8_K`,
`q2_K`, `q4_K`, `q6_K` and `iq2_xxs` (`ds4q_quantize_chunk`), each in GGML's block
layout byte for byte, and a change to it keeps that layout first; the other
GGUF type ids `quants.h` names are there for the metadata and cannot be written.

## Generate An Imatrix

First regenerate or inspect the calibration dataset:

```sh
python3 gguf-tools/imatrix/dataset/build_ds4_imatrix_dataset.py
```

Then collect activation statistics with the DS4 runtime:

```sh
./ds4 \
  -m gguf/DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2.gguf \
  --imatrix-dataset gguf-tools/imatrix/dataset/rendered_prompts.txt \
  --imatrix-out gguf/DeepSeek-V4-Flash-chat-v2-routed-moe-ds4.dat \
  --ctx 32768
```

The imatrix file is useful immediately with this DS4 quantizer.  Generic GGUF
tools need DS4-specific tensor-name mapping and per-expert slicing before they
can use it correctly.  The accepted imatrix format is the legacy llama.cpp
binary `.dat` file emitted by `ds4 --imatrix-out`.

Generating this `.dat` file locally is possible, but slow: it runs the DS4
prefill graph over the full calibration corpus and reads routed-MoE activation
statistics back from the GPU.  The latest published imatrix-generated GGUF files
are available in the antirez Hugging Face repository:

```text
https://huggingface.co/antirez/deepseek-v4-gguf/tree/main
```

## Generate Q2 And Q4 GGUFs

The template GGUF supplies metadata, tokenizer, tensor order, and logical
shapes.  Tensor bytes are regenerated from the Hugging Face safetensors.  Full
generation is intentionally offline and heavy: expect roughly 80-90 GB outputs
for the 2-bit template family and roughly 150-170 GB for the 4-bit routed-expert
family, plus enough free disk for the temporary output.  Use `--dry-run` and
`--compare-tensor` before starting a full write, and use `--overwrite` only when
you really mean to replace an existing GGUF.

Q2 routed experts with imatrix:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash \
  --template gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2.gguf \
  --out gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf \
  --imatrix gguf/DeepSeek-V4-Flash-chat-v2-routed-moe-ds4.dat
```

Q4 routed experts with imatrix:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash \
  --template gguf/DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2.gguf \
  --out gguf/DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-imatrix.gguf \
  --imatrix gguf/DeepSeek-V4-Flash-chat-v2-routed-moe-ds4.dat
```

True Q8_K routed experts:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash \
  --template gguf/DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-imatrix.gguf \
  --out gguf/DeepSeek-V4-Flash-Q8KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2.gguf \
  --experts q8_K \
  --threads 8
```

You can override tensor families:

```sh
--experts iq2_xxs
--routed-w2 q2_k
--attention-proj q8_0
--shared q8_0
--output q8_0
```

The same controls support isolated dense-Q4_K experiments. For example,
`--attention-proj q4_k` changes the five main MLA projection families while
leaving shared experts and the output head unchanged; use separate artifacts
for `--shared q4_k` and `--output q4_k` before combining them. The DeepSeek V4
target Metal graph accepts these formats, but Q8-only fusions fall back to the
generic quantized path, so only a whole-model benchmark can establish a win.
The DSpark support graph has a separate, currently Q8-only dense contract.

Useful checks before writing a full model:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash \
  --template MODEL.gguf \
  --compare-tensor blk.0.attn_q_a.weight
```

`--compare-tensor` regenerates a single tensor and byte-compares it against the
template or `--compare-gguf`.  `--threads N` controls routed-expert workers.

## Convert DeepSeek V4.1 Flash

V4.1 uses its own converter; a V4 template is not compatible. Install NumPy,
tokenizers and SymPy, then build the quantizer library:

```sh
make -C gguf-tools libds4quants.dylib
python3 gguf-tools/deepseek41_quantize.py \
  --hf models/DeepSeek-V4.1-Flash \
  --source-revision df42c109f1defefcbfcedbe7d905718a12266e40 \
  --out gguf/DeepSeek-V4.1-Flash-IQ2_XXS-Q2_K-bootstrap.gguf --dry-run
```

Omit `--dry-run` to write the file. Add `--resume` after an interrupted conversion.
Use `libds4quants.so` on Linux. Gate/up experts use IQ2_XXS and down experts use
Q2_K; attention, shared experts and the output head use Q8_0. Engram rows retain
their original FP8 values and scales, packed together at the end of the GGUF for
disk lookups. Vision and DSpark weights are not included.

The first conversion uses weight-energy importance for IQ2_XXS. After runtime
calibration, add `--imatrix FILE` and choose a new output filename to regenerate
from the original safetensors. Do not requantize the first GGUF.

For Q4, add `--quant q4` and use `DeepSeek-V4.1-Flash-Q4.gguf` as the output.
This changes only the routed experts to Q4_K; the other tensor formats and
disk-only Engram layout stay the same. The same imatrix works for both recipes.

`deepseek41_metadata.py` derives the tokenizer and Engram metadata from the
released config. Its normalization, prime allocation and seeded hash
multipliers follow DeepSeek's MIT-licensed `inference/engram.py`, and the
runtime reads the resulting arrays rather than carrying a second
implementation of Unicode normalization or NumPy's random generator. The file is aligned to 16 KiB, Apple Silicon's VM
page, so the disk-only Engram extent can be unmapped without also unmapping
bytes of the resident tensor before it.

Check the finished artifact against the pinned source before running it:

```sh
python3 gguf-tools/deepseek41_validate_gguf.py \
  --hf models/DeepSeek-V4.1-Flash \
  --source-revision df42c109f1defefcbfcedbe7d905718a12266e40 \
  --gguf gguf/DeepSeek-V4.1-Flash-IQ2_XXS-Q2_K-bootstrap.gguf --payload
```

For a calibrated file, pass the same `--imatrix FILE` used during conversion.
Pass `--quant q4` to the audit as well when checking a Q4 file.
The audit checks the complete layout, all non-expert tensors, sampled experts
and native Engram rows. It does not replace [inference quality tests](quality-testing/deepseek-v4.1-flash-20260910/README.md).

## Convert A DSpark Support Checkpoint

The DSpark Flash checkpoint is published as Hugging Face safetensors and stores
the draft module under `mtp.0`, `mtp.1`, and `mtp.2`.  Before writing a support
GGUF, inspect the official index and verify that every DSpark tensor name is
understood by the converter:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash-0731 \
  --dspark-manifest > /tmp/dspark-manifest.tsv
```

The manifest reads only `model.safetensors.index.json`; it does not require the
large shard files to be present.  The final summary should report three DSpark
stages and zero unknown DSpark tensors before attempting a full conversion.

To build the support GGUF used by `ds4 --mtp`, run the DSpark support mode.  This
mode writes standalone DSpark metadata plus the packed `mtp.*` tensor payloads;
it does not require a base-model GGUF template:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash-0731 \
  --dspark-support \
  --out DeepSeek-V4-Flash-DSpark-support-0731.gguf
```

`--dspark-support --dry-run` reads safetensors shard headers to derive exact
GGUF shapes and types, but it does not read tensor payloads.  The DSpark metadata
defaults match the published Flash DSpark config: block size 5, target layers
40,41,42, Markov rank 256, and noise token 128799.  Override them with
`--dspark-block-size`, `--dspark-target-layers`, `--dspark-markov-rank`, and
`--dspark-noise-token-id` if converting a different checkpoint.

Before a full write, regenerate one support tensor and record its checksum:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash-0731 \
  --dspark-support \
  --compare-tensor mtp.0.main_proj.weight
```

This reads only the payloads needed for that tensor.  Add `--compare-gguf
DeepSeek-V4-Flash-DSpark-support-0731.gguf` to byte-compare against an existing
support GGUF.

## Splice routed-expert layers from another GGUF

```sh
python3 gguf-tools/mixed/splice_mixed_expert_layers_gguf.py \
  --base BASE.gguf --donor DONOR.gguf --out MIXED.gguf --q4-layers 37-42 [--dry-run]
```

It builds a mixed DeepSeek V4 Flash GGUF: the base supplies the metadata and
every tensor, except the routed experts of the listed layers, which come from
the donor. It rewrites the tensor directory and streams the payloads without
dequantizing or requantizing.

## When No Imatrix Is Given

`iq2_xxs` requires an importance vector.  If `--imatrix` is not provided and
the target type requires one, `deepseek4-quantize` computes a synthetic fallback
from the dequantized weight itself:

```text
importance[column] = sum(row[column]^2) over all rows
```

This is a weight-energy heuristic.  It is not as good as measuring real DS4
activations, but it gives the quantizer a stable column weighting and was good
enough for the first working 2-bit GGUFs.

## Quality Testing

See `quality-testing/README.md`.  The short version is:

```sh
python3 gguf-tools/quality-testing/collect_official.py
make -C gguf-tools quality-score
gguf-tools/quality-testing/score_official MODEL.gguf gguf-tools/quality-testing/data/manifest.tsv /tmp/model.tsv 4096
python3 gguf-tools/quality-testing/compare_scores.py /tmp/old.tsv /tmp/new.tsv
```

## Qwen3.8 Flash Next

`qwen4_exp_convert.py` wraps llama.cpp's `convert_hf_to_gguf.py` and writes
the `qwen4exp` schema DS4 loads, including the MTP block as `blk.<n>.nextn.*`.
It needs a llama.cpp master checkout (b96806d96 or newer, found through
`--llama-cpp` or `$LLAMA_CPP`) and a Python with torch, safetensors and
transformers, such as llama.cpp's own venv:

```sh
python gguf-tools/qwen4_exp_convert.py --src /path/to/Qwen3.8-Flash-Next \
  --source-revision de4b8e4d43b917e7706784d8bb445c9af86a3540 \
  --out Qwen3.8-Flash-Next-Q8.gguf --outtype q8_0
python gguf-tools/qwen4_exp_convert.py --src /path/to/Qwen3.8-Flash-Next \
  --source-revision de4b8e4d43b917e7706784d8bb445c9af86a3540 \
  --out Qwen3.8-Flash-Next-MXFP4.gguf --outtype q8_0 --experts mxfp4
```

Options: `--outtype q8_0|f32` (dense projections), `--experts
q8_0|mxfp4|q4_k|f32` (routed experts; `--experts-down` picks the 640-wide down
projection type when the gate/up type needs 256-wide rows), `--hc-type f16|f32|q8_0`
(hyper-connection mixers), `--indexer bf16|f16|q8_0|f32` (the QSA indexer
projections, kept at the released BF16 by default), `--no-mtp` and
`--dry-run`. Norms, conv kernels, `ssm_a`, dt biases and the routers stay F32.
N-grams always retain the original BF16 bytes. The converter finishes through
the native packer above; its temporary main-weight file is removed on success.

For dense-Q4 isolation, add `--dense-q4 GROUP[,GROUP...]`. Groups are
`linear-attention`, `full-attention`, `shared-expert`, `embedding`, `output`,
`ple`, and `mtp`; `all` selects all groups. This leaves routed experts,
hyper-connection weights, control tensors, and the unaligned 640-wide shared
down projections unchanged. For example:

```sh
python gguf-tools/qwen4_exp_convert.py --src /path/to/Qwen3.8-Flash-Next \
  --source-revision de4b8e4d43b917e7706784d8bb445c9af86a3540 \
  --out Qwen3.8-Flash-Next-Q8Experts-LinearQ4K.gguf --outtype q8_0 \
  --dense-q4 linear-attention
```

DS4's Qwen CPU reference and Metal graph accept Q4_K for these selected dense
projections. Treat every output as a distinct experimental checkpoint and run
the quality suite before combining groups.

`make test-qwen4-kernels` runs the Metal kernel tests and
`make test-qwen4-vision` checks the vision tower against the HF implementation
(`tests/qwen4_vision_ref.py`).

## Regenerate the pre-tokenizer tables

The engines split text before BPE with hand-written code; these tools make
its tables from the `regex` module. Use a current `regex` release; each
generated header records its version.

- `python3 gguf-tools/gen_qwen4_unicode.py > ds4_qwen4_unicode.inc`: the
  codepoint classes `\p{L}`, `\p{M}`, `\p{N}`, `\s` and `[\p{P}\p{S}]`
  shared by two pre-tokenizer regexes: Qwen3.8 (`qwen35`) and the one regex
  `joyai-llm`, `deepseek-v3` and `hy_v4` name (DeepSeek V4/V4.1, HY4-Flash;
  `bpe_tokenize_text_joyai` in `ds4.c`).
- `python3 gguf-tools/gen_muse_unicode.py > models/muse/ds4_muse_unicode.inc`
  (run from `ds4/`): the classes of the o200k regex
  (`tokenizer.ggml.pre = "gpt-4o"`) Muse Spark uses. The regex names seven:
  `\p{L}`, `\p{M}`, `\p{N}`, `\s`, and the case classes `\p{Lu}`,
  `\p{Lt}` and `\p{Ll}` that tell "HTTPServer" from "hello". The sets the
  regex builds from them are formed in C: `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`
  is a letter that is not Ll, or a mark; `[\p{Ll}\p{Lm}\p{Lo}\p{M}]` is a
  letter that is neither Lu nor Lt, or a mark.
- `python3 gguf-tools/gen_muse_pretokenizer_cases.py >
  tests/muse_pretokenizer_cases.txt`: strings and where the o200k regex cuts
  them, so the engine's splitter is checked against the regex it implements
  without a vocabulary or a model. The regex is llama.cpp's for
  `LLAMA_VOCAB_PRE_TYPE_GPT4O`, which is tiktoken's `o200k_base` pattern. A
  case is one line: the input with C escapes, a tab, and the piece lengths in
  bytes separated by spaces.
- `python3 gguf-tools/gen_joyai_pretokenizer_cases.py TOKENIZER_JSON >
  tests/joyai_pretokenizer_cases.txt`: the same, for the regex `joyai-llm`,
  `deepseek-v3` and `hy_v4` name, cut by the `tokenizers` library from the
  `pre_tokenizer` of tencent/Hy4-flash's `tokenizer.json`; `\xHH` also
  escapes control characters. `make test-joyai-tokenizer` checks
  `bpe_tokenize_text_joyai` against it.

## Qwen3.5 draft variants

```sh
gguf-tools/qwen35_variant_pipeline.sh <2b|4b> [--skip-download]
```

One-shot validation of a Qwen3.5 draft variant, run on the GPU one step after
another: download the official snapshot, check its manifest
(`qwen35_manifest.py`), plan and convert Q4_K_M (`qwen35_convert.py`),
validate the payload byte for byte (`qwen35_validate_gguf.py`), then the
native runtime gates (the quality probe, lifecycle determinism, native
speculative prefill). Files land in `gguf/` and snapshots in `gguf-tools/data/` under the checkout the script's `ROOT` names, which is not this repository; logs go to `/tmp`. It never touches the target model.
