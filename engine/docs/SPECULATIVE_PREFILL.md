# Speculative Prefill in DS4

Prompt-compression prefill using an embedded native C/Metal Qwen3.5 draft scorer (`engine/ds4_spec_prefill.c`, `engine/ds4_qwen_runtime.c`, `engine/models/qwen35/`). Opt-in per model (`supervisor/defaults.tsv`: default off, `keep=0.25`, `chunk=32`, `min_bytes=32768`).

## Active Behavioral Contracts

- **Fail open, never on CPU:** If draft kernels or weights are unavailable, fall back cleanly to normal prefill; never run long production draft scoring on CPU (`test_spec_prefill_no_backend`).
- **Isolated draft runtime:** Keep Qwen3.5 draft KV/state private inside `ds4_qwen_runtime.[ch]` — `ds4_server.c` and `ds4_agent.c` must not touch draft tensor internals. Parser, tokenizer, and span selection operate on UTF-8 byte offsets (`test_qwen_tokenizer`, `test_qwen_scorer_parse`).
- **Draft model constraints:** Supported Qwen3.5 draft models require symmetric GDN heads (`16k/16v`, `head_dim=256`, `gdn_head_dim=128`, `conv_width=4`, e.g. 0.8B/2B; asymmetric 4B is rejected). Note that draft model size is not a proxy for target accuracy (0.8B beat 4B on end-to-end target NLL). Qwen3.5 RMSNorm uses `1 + weight` (matching upstream `transformers 4.57.0.dev0` `modeling_qwen3_5.py`) and causal conv1d tap order (`test-qwen-numerical`).
- **Tokenizer pairing & marker safety:** Validate draft/target tokenizer compatibility before scoring (`test_spec_prefill_tokenizers`). Control/tool/thinking tags inside Markdown fences, tool arguments, or user prose must be escaped/preserved so compression never closes protocol blocks, executes quoted tool calls, or double-compresses already-compressed prompts (`test_spec_prefill_syntax`, `test_hy4_escape`).
- **Coding-context protection:** Lexical protection keeps bounded recent code definitions/imports (up to 8 KiB cap; note non-Python raw functions are not lexically parsed) from being pruned during aggressive compression.
- **Side-generation poisoning & frontier resume:** Retain one previous text-only binding slot so side-generations do not poison the main conversation's compressed KV checkpoint. Track `visible_live_prompt_tokens` separately from `visible_live_key_tokens` so server logs never report backwards ranges (`A > B`) or mask silent row-0 rebuilds inside `TTFT evaluated=`. DeepSeek resumes via reply-tail tier while GLM resumes via visible-prefix match (`ds4_session_resume_pos`).

## Measurement Caveat

Prefill throughput is comparable only within one thermal regime — MacBook Pro thermal throttling can swing prefill and decode latency >50% across back-to-back sweeps, so always measure paired arms under settled thermals (`engine/docs/PERFORMANCE.md`).
