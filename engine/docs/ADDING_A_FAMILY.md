# Adding a Model Family

Onboarding contract and optimization parity checklist for adding a new model architecture to `engine/`. Structural invariants are enforced mechanically by `engine/tests/test_family_contract.c` and `scripts/repo-lint.py`.

## Registration & Cross-Repo Sync

1. **Model file:** Reuse `jucee-gguf-join` (`engine/gguf-tools/gguf_join_split.c`, fallback `gguf_join_split.py`) and `engine/download_model.sh` — never write a second split-GGUF joiner.
2. **Engine files:** Add `engine/models/<family>/` (`ds4_<family>.c`, `ds4_metal_<family>.m`, `<family>.metal`, plus any family-specific include such as `engine/models/qwen4/ds4_qwen4_unicode.inc`), register `ds4_family_<family>` in `ds4_families[]` (`engine/ds4.c`), and include it in `engine/ds4_unity.c`, `engine/Makefile` (`FAMILY_OBJS`), and `engine/ds4_metal.m` shader loading.
   - Use optional `ds4_family_ops.load` hooks (`unmap_engram`, `disk_table`, `configure_disk_table`) for disk-backed tables instead of adding family branches to `engine/ds4.c`.
   - Use generic `ds4_batch_paths` capabilities (`native_rows`, `skip_dspark_capture_note`, `decode_gpu_argmax`, `decode_logits`, `prefill_logits`, `tp_exec`, `indexed_rows`) and `ds4_family_ops.batch` hooks so adding a new family requires zero edits to `ds4_batch_paths`.
   - Keep `core/core_moe_routed.metal` lazily loaded in `core/ds4_core_moe.m` (via `DS4_METAL_CORE_MOE_ROUTED_SOURCE`); do not concatenate it into the monolithic `ds4_gpu_full_source()` library. It is still copied into `Jucee.app/Contents/Resources/metal/` by `launcher/Makefile`.
   - Cross-family speculative-prefill prompt scorer files (`ds4_qwen_lifecycle.*`, `ds4_qwen_runtime.*`, `ds4_qwen_scorer.*`, `ds4_qwen_config.h`) stay at top-level `engine/` (they serve DeepSeek, GLM, and Qwen).
   - Auxiliary `qwen35` has no `DS4_VARIANT_*` in `ds4_family_for_shape()` because it is only a speculative-prefill scorer, not a primary `ds4_shape` model.
3. **Contract checks (enforced by CI):**
   - `make -C engine test-family-contract` verifies mandatory `ds4_family_ops` hooks (`validate_config`, `decode`, `prefill`, `release`, `weights.*`), paired `stage`/`session` payload hooks, unique non-zero `stage.payload_shape->tag`, and `tp.coherent_gates = true` on release families.
   - `python3 scripts/repo-lint.py` enforces parity across `ds4_families[]`, `supervisor/gguf.h` (`gguf_arch_supported`), `scripts/gate_reach.py`, `scripts/quality-gate.py` (`RELEASE_FAMILIES` / `NONRELEASE_DIRS`), `supervisor/defaults.tsv`, `scripts/defaults-check.py`, `engine/ds4_unity.c`, `engine/Makefile`, `scripts/layer-guard.sh`, `SUPPORT_MATRIX.md`, and `engine/docs/MODELS.md`.
   - Also wire planner/supervisor support in `supervisor/engine_ds4.c`, `supervisor/planner.c`, `supervisor/tensor.c`, `supervisor/catalog_meta.c`, `supervisor/settings.c`, `console/app.js`, and `engine/tests/<family>_graph_bytes.c` -> `tests/<family>_graph_bytes.json`.
   - **Setup Wizard ranking & Console tiers:** When adding a release family to `package_metadata[]` in `supervisor/catalog_meta.c`, check the **Artificial Analysis Intelligence Index** (`artificialanalysis.ai`) to place its `rank` in intelligence order (lower `rank` = higher intelligence; `planner_setup_pick()` recommends the lowest-ranked fitting model in the Setup Wizard). Register every release target explicitly in `PACKAGE_TIERS` (`console/app.js`: `pure` for native released weights or 8-bit, `fresh` for 4-bit, `squeezed` for 2-bit), wire `planner_catalog_arch_for_id()` (`supervisor/planner.c`) and `g_maker_sampling[]` (`supervisor/engine_ds4.c`), and mirror the new family, icon (`assets/models/`, using `@lobehub/icons-static-svg` when available), docs, benchmarks, and `benchmarks/scrub.mjs` (synced with `jucee-community-bench`) into `~/Projects/jucee-web`.
   - **Repo `README.md`:** Add the new family to the **Models** table (name, total and active parameters, smallest setup), update the family count and model list in **Features**, and add a measured row to **Benchmarks** once the family has a landed `speed-gate` or multi-Mac result.
   - **Download pins test:** Add every new catalog shard (exact bytes and SHA-256 from `engine/download_model.sh`) to `ARTIFACTS` and, for split targets, to `joined_shards` in `engine/tests/test_model_download.py`, so `make -C engine test-download-model` passes in CI.
4. **Hugging Face mirror & model card (`huggingface.co/jucee/<Repo>`):** Before releasing a new family publicly, prepare the upload-ready Hugging Face mirror folder locally (never upload to Hugging Face without explicit operator approval):
   - **`README.md`:** Valid YAML frontmatter (`license`, `license_name`, `license_link: LICENSE.md`, `base_model`, `base_model_relation: quantized`, `pipeline_tag`, `tags`), Jucee install + **Models -> Downloads** block, verified live benchmark table (Solo + multi-Mac + independent quality NLL), Files table with tier icon (`tier-pure.svg` / `tier-fresh.svg` / `tier-squeezed.svg`), recommended sampling/reasoning defaults, `engine/download_model.sh` CLI section, `<details>` shard byte sizes + SHA-256 table, and upstream license/attribution.
   - **`LICENSE.md` and tier icon SVG(s):** Include the verbatim upstream license file and matching `tier-*.svg` icon(s) beside `README.md`.
   - **Sharding & pinned manifest:** Split GGUFs larger than Hugging Face's 50 GB file limit with `engine/gguf-tools/gguf_split_file.py` (join-exact with `jucee-gguf-join`), then after operator-approved HF upload, wire the target, pinned 40-hex HF `revision`, shard SHA-256s, and 1 GiB block hashes into `engine/download_model.sh` and `engine/block_hashes.json` (verified by `engine/gguf-tools/generate_block_hashes.py --verify-manifest` and `make lint`).

## Engine Optimization Parity checklist

A new family is not complete at basic bring-up. Audit and implement every optimization shipped on existing release families (any omission requires written architectural justification approved by the operator before landing):
1. **Extend `engine/core/`, never duplicate shared kernels to avoid gate reach:** Whenever a family needs attention (GQA/MQA/sparse/Split-K FlashDecoding), MoE dispatch, matmul/GEMV, KV store, or indexer top-k, extend the existing shared kernel or relax its dimension/ratio guard in `engine/core/` (`ds4_core_attention.m`, `ds4_core_moe.m`, `ds4_core_matmul.m`, `ds4_core_matvec.m`, `ds4_core_indexer.m`, `ds4_core_elementwise.m`) rather than writing a slower family-private duplicate inside `engine/models/<family>/` to dodge `engine/core/` `jw.py reach` gates. Keep family-local Metal shaders strictly for genuinely family-unique math (such as wide residuals or a new linear-attention recurrence), and relax shared caps cleanly for every planned size in the family (for example, GQA ratio up to 32 when a sibling model uses 32:1).
2. **Prefill kernels across all shipped quants:** M5 NAX (`_nax`) and Metal 3 fallback (`DS4_METAL_DISABLE_METAL4=1`) routed through `engine/core/matmul.metal` / `engine/core/ds4_core_moe.m` across every quant the family ships.
3. **Distributed `TP_ROWS` prefill:** BF16 big-gate gathers/partials, row split (`tp.prefill_rows_*`), and RDMA/compute overlap.
4. **RDMA verify windows:** `ds4_tp_batch_block_begin`/`end` verify windows tested at `N = 2` and `N >= 3`.
5. **Attention & drafter optimization:** Split-K FlashDecoding and BF16 drafter KV rings; exact sampling support (`ds4_spec_keep_sampled`, `ds4_spec_tp_verdict`) when drafting.
6. **Load balancing & leader decode:** `tp.lockstep_min_rows`, `tpPrefillShares` expert rebalancing, and decode-on-leader where applicable.
7. **Runtime & session paths:** Native batching (`batch.*`), SSD streaming TP `STATE_PUSH`, `F_NOCACHE` packing, live prefix rewind (`can_rewind_to`/`rewind_state`), and `N = 2` + `N = 3` exactness (including pipeline vision).
8. **Server protocol hygiene:** OpenAI Chat/Responses and Anthropic Messages endpoints, `tool_choice: "none"`, and reasoning/tool-JSON sanitization.

## Quantization Tier Sizing

Before building or proposing any lower-bit quant for a new family, compute the exact converted byte budget of every quant combination `ds4` supports (`MXFP4`, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q4_0`, `Q2_K`, `IQ2_XXS`; see `SUPPORT_MATRIX.md`) against Jucee's real Mac RAM tiers (starting at the **64 GB minimum floor**, ~48 GiB default Metal wired ceiling before KV/state/scratch, plus 96 / 128 / 256 / 512 GB):

1. **Pick the highest-precision quant that fits the target Mac tier:** Never copy an aggressive quant (such as `IQ2_XXS / Q2_K`) from larger 300B-1T models when a higher-precision layout already fits the 64 GB floor (or when the native quant itself fits via SSD streaming with most experts cached).
2. **Preserve lossless native `MXFP4` tensors whenever they fit:** When upstream routed experts ship natively in `MXFP4`, re-quantizing them compounds quantization error. Keep `w2` (down projections) lossless native `MXFP4` (for example `Q2_K / MXFP4` or `IQ2_XXS / MXFP4`) unless the target RAM tier literally cannot fit without re-quantizing `w2`.
3. **Prove every lower-bit tier with NLL:** Do not adopt a lower-bit quant without a head-to-head NLL comparison against the native quant on the family's official continuation set (below).

## New-family quality baseline

Every new family must prove zero quality loss from the engine itself before kernel optimization or lower-bit quantization begins (see `engine/gguf-tools/quality-testing/README.md` for `collect_official.py`, `score_official`, `compare_scores.py`, and `compare_frontier_logits.py`, and `bench/ATTRIBUTION.md` for teacher precedents):

1. **Bring-up engine-correctness & NLL baseline (required before optimizing or shipping quants):** Immediately after initial CPU/Metal bring-up on native/reference weights, establish `bench/data/score-<family>-official.jsonl` (registered in `bench/sets.tsv`) using the strongest available teacher, in order:
   - **Independent local runtime (no API key required):** score against `llama.cpp` (as done for HY4-Flash and Muse Spark) or check forward-pass logits / continuations against the model's official PyTorch/Python reference code on raw safetensors.
   - **Hosted/OpenRouter endpoint (only if available and keyed):** collect via `collect_official.py` (verifying `api_top_coverage > 0` where API logprobs exist).
   - **Self-anchored pre-optimization native build (when no independent local runtime or hosted API is available):** verify CPU FP32 math against the official modeling code and CPU-vs-Metal parity, then self-anchor the 100-case continuation set from the clean pre-optimization native-quant `ds4` build (as done for Amazon Ergo in `ergo-q2-jucee-100`).
   Score our `ds4` engine on that set (`avg_nll` via teacher-forced logprobs, not just short argmax prompts) before starting optimizations so every later kernel change is guarded against quality regressions.
2. **Quant-vs-native NLL check:** Before adopting or shipping any lower-bit quant (such as `IQ2_XXS`/`Q2_K` vs native `MXFP4`/`Q4_K`), score it head-to-head against the native quant on the same continuation set and verify the NLL delta is acceptable.
3. **Promotion from `NONRELEASE_DIRS` to `RELEASE_FAMILIES`:** While a new family stays in `NONRELEASE_DIRS` (`scripts/quality-gate.py`), performance-only `jw.py arms` runs (`intelligence: null`) skip `~/.jucee/quality-gate.json`, while release families and intelligence arms stay strictly gated. To promote a family to `RELEASE_FAMILIES`:
   - Keep `bench/data/score-<family>-official.jsonl` registered in `bench/sets.tsv`.
   - Pin a reviewed pre-optimization control build on `main` with `refs/tags/quality-base/<model>` and record its standalone Studio Benchmark via `python3 scripts/quality-gate.py record MODEL BENCHMARK_ID`.
   - Move the family from `NONRELEASE_DIRS` into `RELEASE_FAMILIES` in `scripts/quality-gate.py`.

## Benchmarking During Bring-Up & Optimization

Always measure performance through the **installed Jucee app's Benchmark** (`POST /bench` / `clients/jw.py arms` on an installed branch build, per `CONTRIBUTING.md`):

- **Never run `ds4` CLI binaries manually or copy binaries to `/tmp` on another Mac** (even if another session updated the installed build; install your branch build cleanly before benchmarking).
- **Always sweep long context, not just short prompts:** Measure at **4K + 32K/64K** (for example `4096,32768` and `65536` where supported), not `-p "Hello"` or `1K` alone. Short prompts stay below sparse-attention `topk` thresholds (such as `2048`) and hide O(N) indexer, KV-scan, and decode regressions that only surface at real 32K-64K context.

## Pre-landing live pair gate for a new family

Before landing a new `engine/models/<family>/` lacking an entry in `~/.jucee/long-path-gate.json`, register it (`scripts/long-path-gate.py pair-only MODEL --leader <studio>` if pair-only, or `refs MODEL --leader <studio>` if it fits solo) and pass `scripts/long-path-gate.py check MODEL --leader <studio>` on real weights to prove live RDMA verify windows, `gate_waits`, and multi-turn checkpoint restore before `main`.

## Hard-Won Apple Silicon & TP Pitfalls

- **Never rely on `-ffast-math` with `NaN`/`INFINITY`:** `ds4` builds with `-ffast-math` and Metal fast-math by default; `isinf`/`isnan` or `0 * NaN` in sliding-window unwritten KV rings silently corrupt outputs. Explicitly mask valid key counts and test with NaN-poisoned buffers under both NAX and `DS4_METAL_DISABLE_METAL4=1`.
- **NAX vs GEMV crossover:** Small-row NAX or 8-warp dispatches regress against 4-warp GEMV on decode due to occupancy and memory bandwidth; keep compute-bound prefill on NAX and decode on GEMV.
- **TP split switches & ordering:** Register every split-affecting `DS4_*` env var in `tp_split_switches[]` (`engine/ds4_tp.c`) so ranks agree in HELLO. Gate schedules must fire in strict ascending `(layer, gate_kind)` slot order with `DS4_TP_GATE_SELECT` ahead of any `ATTN` gate reading it, and reserve `DS4_TP_SELECT_FOOTER_BYTES` tail clearance.
- **Cross-rank & cross-GPU determinism:** M5 Max and M5 Ultra rounding differences amplify ~4e-4 over 43+ layers, so pair scores cannot match solo bit-for-bit. Threadgroup execution order is undefined on Metal — synchronize cross-threadgroup buffers with `coherent(device)` / atomics (MSL §4.8).
- **Span & checkpoint completeness:** Every tensor in `ds4_layer_weights` must be accounted for in `model_map_span_vec_include_layer()` (`engine/ds4.c`). Test disk checkpoints across partial prefix rewind, `cold_store_len`, and wrap-straddling sliding windows.
