# Where the benchmark's data comes from

Made by `make-data.py` in this directory, which reads each set from the
Hugging Face datasets server, puts it in a fixed order and renders every
row into the prompt the supervisor sends. The rows are the sets' own; only
their order and their wording as a prompt are this project's.

- **MMLU** (`cais/mmlu`, `all`, split `test`): 1140 questions. License: MIT. https://huggingface.co/datasets/cais/mmlu
- **ARC-Challenge** (`allenai/ai2_arc`, `ARC-Challenge`, split `test`): 1172 questions. License: CC-BY-SA-4.0 (https://creativecommons.org/licenses/by-sa/4.0/; `bench/data/arc.jsonl` remains under CC-BY-SA-4.0, formatted and ordered by `make-data.py`). https://huggingface.co/datasets/allenai/ai2_arc
- **HellaSwag** (`Rowan/hellaswag`, `default`, split `validation`): 1000 questions. License: MIT (`github.com/rowanz/hellaswag`). https://huggingface.co/datasets/Rowan/hellaswag
- **TruthfulQA** (`truthfulqa/truthful_qa`, `multiple_choice`, split `validation`): 817 questions. License: Apache-2.0. https://huggingface.co/datasets/truthfulqa/truthful_qa
- **Winogrande** (`allenai/winogrande`, `winogrande_xl`, split `validation`): 1267 questions. License: CC-BY dataset / Apache-2.0 repo (`github.com/allenai/winogrande`). https://huggingface.co/datasets/allenai/winogrande
- **GSM8K** (`openai/gsm8k`, `main`, split `test`): 1319 questions. License: MIT. https://huggingface.co/datasets/openai/gsm8k
- **corpus.txt**: *Moby-Dick; or, The Whale*, by Herman Melville, from
  Project Gutenberg (eBook #2701), with Gutenberg's header and footer
  removed. Public domain in the United States.
- **code.txt**: 39 modules of the Python standard library, from
  CPython v3.13.0 (github.com/python/cpython), each whole and in the order
  `make-data.py` names them, under the Python Software Foundation License
  Version 2, whose text is `code-LICENSE.txt` beside it.

## Score sets

Each family's large official set, read from the repository's own quality fixtures by
`make-data.py` (`--scores-only` writes these alone): every case is a prompt and the
continuation its reference model gave it, as the source fixtures record, written as
one JSON line a case. Muse Spark's cases carry
`reasoning_effort` high and the collection's prompt date, `2026-10-19`.

- **V4.1 Flash official** (`deepseek41`): 256 cases, `engine/gguf-tools/quality-testing/deepseek-v4.1-flash-1214`. Its longest case is 98373 tokens with its continuation, by the collecting endpoint's own count.
- **GLM-5.3 Flash official** (`glm5-next`): 100 cases, `engine/gguf-tools/quality-testing/data/glm53-flash-openrouter-zai-fp8-100`. Its longest case is 164 tokens with its continuation, by the collecting endpoint's own count.
- **Qwen3.8 Flash official** (`qwen4exp`): 100 cases, `engine/gguf-tools/quality-testing/data/qwen38-flash-alibaba-100`. Its longest case is 98 tokens with its continuation, by the collecting endpoint's own count.
- **Muse Spark official** (`muse-spark`): 100 cases, `engine/gguf-tools/quality-testing/data/muse-spark-llamacpp-ud-iq2xxs-100`. Its longest case is 229 tokens with its continuation, by the collecting endpoint's own count.
- **V4 Flash official** (`deepseek4`): 100 cases, `engine/gguf-tools/quality-testing/data/flash-vision-exp-openrouter-novita-100`. Its longest case is 92 tokens with its continuation, by the collecting endpoint's own count.
- **HY4 Flash official** (`hy_v4_flash`): 108 cases, `engine/gguf-tools/quality-testing/data/hy4-flash-llamacpp-q4km-108`. 100 short and 8 long prompts with answers from an independent local HY4 teacher in `no_think` mode. Benchmark sends `thinking: false`.
  The 6421-token context bound covers both the teacher's usage and the canonical scoring lengths.
  Each case has separate SHA-256 digests of the ordered prompt IDs and the canonical continuation IDs (unsigned 32-bit little-endian, no prefix), plus its canonical token count. The 6,184 scored IDs are not the 6,239 sampled IDs in the teacher receipts.
  Offline regeneration uses `collection.json`, `manifest.tsv`, and exactly the prompt, continuation, and response files named by that manifest. No model or network is needed.
  The original teacher used [Little0o0/llama.cpp at `384369199f34299b2a0389ab50c43d2f0b1663b5`](https://github.com/Little0o0/llama.cpp/tree/384369199f34299b2a0389ab50c43d2f0b1663b5) with `llama-hy4-token-probs.patch` from this project's control commit `c18873c3d1ce0fc51f958091f473dc594a3d50d7` under `engine/gguf-tools/quality-testing/` (SHA-256 `62396eb2b09ccca68c640164f4a40a4111e6a07db8da7a823e8163c16c7b2d74`). It served `Hy4-flash-Q4_K_M.gguf` from [AngelSlim's pinned GGUF release](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/tree/b85056a1a1eacae21317df7481d3c0f06912ae02). `collection.json` records the shard and input hashes and collection settings.
- **Amazon Ergo official** (`ergo`): 100 cases, `engine/gguf-tools/quality-testing/data/ergo-q2-jucee-100`. 100 short prompts with greedy 64-token `thinking: false` continuations self-anchored from `ergo-q2` (`Ergo-IQ2_XXS-Q2_K.gguf`) through Jucee build `7f4283177` (`main` `416837b`) on Studio + MBP resident tensor parallelism, because no independent hosted Amazon Ergo teacher endpoint is available. Its longest case is 135 tokens with its continuation.
- **Mistral 5 Nano official** (`mistral5`): 100 cases, `engine/gguf-tools/quality-testing/data/mistral5-nano-llamacpp-mxfp4-100`. 100 short prompts with greedy 64-token `reasoning_effort: low` continuations from an independent local upstream `ggml-org/llama.cpp` server (`5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098`) serving `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` from `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b`). Benchmark sends `thinking: false`. Its longest case is 97 tokens with its continuation.
