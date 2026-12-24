# Serving Models (`jucee-engine`)

Behavioral contract for `engine/ds4_server.c` and `engine/ds4_kvstore.c`. CLI flags live in `jucee-engine --help`; default KV-cache parameters live in `supervisor/defaults.tsv`.

## HTTP Endpoints & Parity

- Exposes OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/models`), Anthropic (`/v1/messages`), `/v1/tokenize`, `/health`, and scoring helpers (`score_continuation`, `logits_digest`). Verified by `ds4_test --server` and `ds4_server_test`.
- Emits structured lifecycle, request, link, and batch events on `DS4_STATUS_FD` (fd 3); stdout logs are diagnostic only (`docs/ENGINE.md`, `scripts/log-text-guard.sh`).

## Sessions & Native Batching

- Admission checks (`ds4_session_room` in `engine/ds4_distributed.c`) refuse excess slots before OOM; shared prefill workspaces trade single-request VRAM against concurrent session headroom.
- Native batched decode (`decode_batch` / `joined-plain`) must produce outputs equivalent to sequential single-session runs (`test_metal_session_batch`, `test_server_batching.py`) and report actual execution via structured `sessionBatch` / `verifiedMembers` events.

## Prefix Reuse & Disk KV Cache (`ds4_kvstore.c`)

- **Cache isolation:** Cache keys namespace by model, quantization, architecture, and vision attachments (rejecting quant mismatches when configured).
- **Compressed-cache frontier ownership:** A cached prefix is reusable only when the entire stored visible frontier matches the incoming prefix byte-for-byte; the saved visible key includes the emitted reply only on exact match, and any failed compressed generation invalidates both the session and live keys (canonicalized history rewrites safely fall back to rebuild).
- **Persistence bounds:** Respect `interval == 0` (disable periodic writes), `prefill_frontier` truncation, `cold_store_len` caps, and disk-space pruning (`test_session_state`, `test_ssd_cache`). Never hardcode `/tmp/` cache paths in shipped defaults or docs.

## Tool-Call, Reasoning & Stop-Token Sanitization

- **Literal markers are not tool calls:** Tool/reasoning delimiters appearing inside Markdown code fences, quoted arguments, or reasoning prose must never close active blocks or trigger tool execution (`ds4_agent_test`, `ds4-eval --self-test-extractors`).
- **`tool_choice: "none"`:** Suppresses tool-call parsing and emission cleanly.
- **JSON & delimiter recovery:** Handle byte-boundary delimiter splits, non-RFC-8259 JSON escapes, unescaped quotes inside tool JSON strings, repetition stops, and open-block stop-token grace (`DS4_MASKED_STOP_GRACE_TOKENS`) cleanly.
- **Muse Spark channels:** Respect `ds4_muse_reasoning_strength` and `DS4_THINK_NONE` channel formatting (`test_muse_chat.py`).
