# DS4 GGUF Tools

Offline conversion, inspection, splitting/joining, requantization, and pre-tokenizer table tools (`engine/gguf-tools/`). Run any Python script with `--help` or inspect `engine/gguf-tools/Makefile` for full options.

## Key Invariants & Rules

- **Build from source weights, never re-quantize GGUFs:** Quantizing an already-quantized GGUF compounds error; build new quants from upstream BF16/FP8 HF weights (`deepseek41_quantize.py`, `glm53_quantize.py`, `qwen4_exp_convert.py`, `qwen4_iq2.py`).
- **Header-only inspection:** `gguf_tensor_inventory.py` and `gguf_metadata_dump.py` read GGUF headers only and never map or read tensor bytes (`--tokens` escapes `<`/`>` in control tokens).
- **Single split joiner:** Use `gguf_join_split.py` for multi-shard GGUFs; do not introduce duplicate joiners.
- **Atomic writes & alignment:** `gguf_requant.py` writes `OUT.partial` before atomic rename, enforces RMS bounds per quant, keeps 64 KiB page-aligned n-gram offsets, and V4.1 conversions enforce 16 KiB Engram alignment so `munmap` never unmaps adjacent resident tensors (`deepseek41_validate_gguf.py`).
- **Generated tables:** Regenerate checked-in Unicode/pre-tokenizer tables with `gen_qwen4_unicode.py`, `gen_muse_unicode.py`, `gen_muse_pretokenizer_cases.py`, and `gen_joyai_pretokenizer_cases.py`, and verify with `make -C engine test-muse-tokenizer test-joyai-tokenizer`.
- **Subdirectories:** `imatrix/README.md` (importance matrix pipeline), `mixed/README.md` (layer splicing), `quality-testing/README.md` (official continuation NLL scoring).
