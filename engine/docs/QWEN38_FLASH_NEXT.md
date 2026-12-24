# Qwen3.8 Flash Next

Family-specific notes for `engine/models/qwen4/`. Download targets (`qwen38-q2`, `qwen38-q4k`, `qwen38-vision`) live in `engine/download_model.sh`; drafter defaults (built-in MTP) live in `supervisor/defaults.tsv`; validation targets live in `engine/Makefile` (`test-qwen4-*`).

## Family-Specific Caveats

- **YaRN context scaling (`DS4_QWEN4_YARN_FACTOR`):** Extending context beyond native training length trades short-context sharpness for long-context reach — measure on the official score set before enabling.
- **Native n-gram tables:** Build from source weights (`engine/gguf-tools/qwen4_native_ngrams.py`); expanding a quantized table back to BF16 does not restore lost precision. Keep n-gram tables outside runtime GPU residency (`test-qwen4-ngrams`, `test-qwen4-ngram-state`).
- **Vision parity (`test-qwen4-vision`):** Requires cosine `>= 0.99` against reference (`qwen4_vision_ref.py`); `--require-quality` tests end-to-end visual answer quality separately from embedding parity. In pipeline mode, `--vision` is valid only on the layer-0 stage.
- **Prefill schedule rounding:** `test-qwen4-prefill` full logits need not match bit-for-bit across different chunk/schedule shapes due to f32 accumulation order; judge numerical drift via official per-token NLL (`scripts/quality-gate.py`).
