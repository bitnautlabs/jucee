# Adding a Model Family

Onboarding contract and optimization parity checklist for adding a new model architecture to `ds4/`. Structural invariants are enforced mechanically by `ds4/tests/test_family_contract.c` and `scripts/repo-lint.py`.

## Registration & Cross-Repo Sync

1. **Model file:** Reuse `ds4-gguf-join` (`ds4/gguf-tools/gguf_join_split.c`, fallback `gguf_join_split.py`) and `ds4/download_model.sh` — never write a second split-GGUF joiner.
2. **Engine files:** Add `ds4/models/<family>/` (`ds4_<family>.c`, `ds4_metal_<family>.m`, `<family>.metal`), register `ds4_family_<family>` in `ds4_families[]` (`ds4/ds4.c`), and include it in `ds4/ds4_unity.c`, `ds4/Makefile` (`FAMILY_OBJS`), and `ds4/ds4_metal.m` shader loading.
3. **Contract checks (enforced by CI):**
   - `make -C ds4 test-family-contract` verifies mandatory `ds4_family_ops` hooks (`validate_config`, `decode`, `prefill`, `release`, `weights.*`), paired `stage`/`session` payload hooks, unique non-zero `stage.payload_shape->tag`, and `tp.coherent_gates = true` on release families.
   - `python3 scripts/repo-lint.py` enforces parity across `ds4_families[]`, `supervisor/gguf.h` (`gguf_arch_supported`), `scripts/gate_reach.py`, `scripts/quality-gate.py` (`RELEASE_FAMILIES` / `NONRELEASE_DIRS`), `supervisor/defaults.tsv`, `scripts/defaults-check.py`, `ds4/ds4_unity.c`, `ds4/Makefile`, `scripts/layer-guard.sh`, `SUPPORT_MATRIX.md`, and `ds4/docs/MODELS.md`.
   - Also wire planner/supervisor support in `supervisor/engine_ds4.c`, `supervisor/planner.c`, `supervisor/tensor.c`, `supervisor/catalog_meta.c`, `supervisor/settings.c`, `console/app.js`, and `ds4/tests/<family>_graph_bytes.c` -> `tests/<family>_graph_bytes.json`.

## Engine Optimization Parity checklist

A new family is not complete at basic bring-up. Audit and implement every optimization shipped on existing release families (any omission requires written architectural justification approved by the operator before landing):
1. **Prefill kernels across all shipped quants:** M5 NAX (`_nax`) and Metal 3 fallback (`DS4_METAL_DISABLE_METAL4=1`) routed through `ds4/core/matmul.metal` / `ds4/core/ds4_core_moe.m` across every quant the family ships.
2. **Distributed `TP_ROWS` prefill:** BF16 big-gate gathers/partials, row split (`tp.prefill_rows_*`), and RDMA/compute overlap.
3. **RDMA verify windows:** `ds4_tp_batch_block_begin`/`end` verify windows tested at `N = 2` and `N >= 3`.
4. **Attention & drafter optimization:** Split-K FlashDecoding and BF16 drafter KV rings; exact sampling support (`ds4_spec_keep_sampled`, `ds4_spec_tp_verdict`) when drafting.
5. **Load balancing & leader decode:** `tp.lockstep_min_rows`, `tpPrefillShares` expert rebalancing, and decode-on-leader where applicable.
6. **Runtime & session paths:** Native batching (`batch.*`), SSD streaming TP `STATE_PUSH`, `F_NOCACHE` packing, live prefix rewind (`can_rewind_to`/`rewind_state`), and `N = 2` + `N = 3` exactness (including pipeline vision).
7. **Server protocol hygiene:** OpenAI Chat/Responses and Anthropic Messages endpoints, `tool_choice: "none"`, and reasoning/tool-JSON sanitization.

## New-family quality baseline

While a new family stays in `NONRELEASE_DIRS` (`scripts/quality-gate.py`), performance-only `jw.py arms` runs (`intelligence: null`) skip `~/.jucee/quality-gate.json`, while release families and intelligence arms stay strictly gated. To promote a family to `RELEASE_FAMILIES`:
1. Collect an independent-teacher official score set (`bench/data/score-<family>-official.jsonl`) and register it in `bench/sets.tsv`.
2. Pin a reviewed pre-optimization control build on `main` with `refs/tags/quality-base/<model>` and record its standalone Studio Benchmark via `python3 scripts/quality-gate.py record MODEL BENCHMARK_ID`.
3. Move the family from `NONRELEASE_DIRS` into `RELEASE_FAMILIES` in `scripts/quality-gate.py`.

## Pre-landing live pair gate for a new family

Before landing a new `ds4/models/<family>/` lacking an entry in `~/.jucee/long-path-gate.json`, register it (`scripts/long-path-gate.py pair-only MODEL --leader <studio>` if pair-only, or `refs MODEL --leader <studio>` if it fits solo) and pass `scripts/long-path-gate.py check MODEL --leader <studio>` on real weights to prove live RDMA verify windows, `gate_waits`, and multi-turn checkpoint restore before `main`.

## Hard-Won Apple Silicon & TP Pitfalls

- **Never rely on `-ffast-math` with `NaN`/`INFINITY`:** `ds4` builds with `-ffast-math` and Metal fast-math by default; `isinf`/`isnan` or `0 * NaN` in sliding-window unwritten KV rings silently corrupt outputs. Explicitly mask valid key counts and test with NaN-poisoned buffers under both NAX and `DS4_METAL_DISABLE_METAL4=1`.
- **NAX vs GEMV crossover:** Small-row NAX or 8-warp dispatches regress against 4-warp GEMV on decode due to occupancy and memory bandwidth; keep compute-bound prefill on NAX and decode on GEMV.
- **TP split switches & ordering:** Register every split-affecting `DS4_*` env var in `tp_split_switches[]` (`ds4/ds4_tp.c`) so ranks agree in HELLO. Gate schedules must fire in strict ascending `(layer, gate_kind)` slot order with `DS4_TP_GATE_SELECT` ahead of any `ATTN` gate reading it, and reserve `DS4_TP_SELECT_FOOTER_BYTES` tail clearance.
- **Cross-rank & cross-GPU determinism:** M5 Max and M5 Ultra rounding differences amplify ~4e-4 over 43+ layers, so pair scores cannot match solo bit-for-bit. Threadgroup execution order is undefined on Metal — synchronize cross-threadgroup buffers with `coherent(device)` / atomics (MSL §4.8).
- **Span & checkpoint completeness:** Every tensor in `ds4_layer_weights` must be accounted for in `model_map_span_vec_include_layer()` (`ds4/ds4.c`). Test disk checkpoints across partial prefix rewind, `cold_store_len`, and wrap-straddling sliding windows.
