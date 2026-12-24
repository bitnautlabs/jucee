# Metal DSpark Correctness & Boundary Rewind ADR

Phased Metal DSpark verification (`metal_graph_verify_rows_phased`, `metal_graph_verify_rows_tp`, `engine/tests/deepseek_dspark_identity.sh`) must match plain decode (`verify oracle: 0 of N rows differed`).

## Why Upstream Response-Boundary Rewind Was Not Imported

Upstream's 2026-10-07 response-boundary KV rewind was intentionally not imported into Jucee. Instead, Jucee caps speculative verify windows ahead of stop tokens, tool boundaries, and `max_tokens` via `ds4_spec_block_rows` / `ds4_spec_block_takes` (`engine/core/ds4_core_spec.c`, `engine/ds4_server.c`), preventing wasted speculative KV writes and avoiding mid-conversation rebuilds without requiring reverse KV rollback across every family and distributed rank.
