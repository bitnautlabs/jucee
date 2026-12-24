# Shared GPU Layer (`engine/core/`)

Contract separating shared GPU operations (`engine/core/`) from family-specific folders (`engine/models/<family>/`). Enforced by `scripts/layer-guard.sh` and `scripts/layer_guard_defs.py`.

## Ownership Rules

- **Core owns every shared operation:** Any Metal kernel or host GPU dispatch used by more than one family lives in `engine/core/` (matmul, MoE prefill/decode/combine, attention, norms, RoPE, indexer top-k, row/segment/disk helpers, verify window, DFlash/DSpark helpers). If a shared op sits inside a family folder, move it bit-for-bit to `engine/core/` before modifying it.
- **Family folders stay minimal:** `engine/models/<family>/` may hold only family-specific math (`// layer: own: <reason>`) or a fused kernel proven faster than core (`// layer: faster than core: <measurement>`). Cross-family calls and token-for-token duplicates (`>= 40` tokens) are rejected at commit time by `scripts/layer-guard.sh`.
- **Zero cross-family dispatch in shared code:** `engine/ds4.c`, `engine/ds4_metal.m`, and `engine/core/*` must not call `ds4_gpu_<family>_*` directly; dispatch through `ds4_family_ops`.
- **Before modifying a core kernel:** List its callers across families and check each family's timeline share (`jw.py profile`) so an optimization for one family does not regress another.

## Metal Kernel & Scheduling Pitfalls

- **Cross-threadgroup visibility (MSL §4.8):** Any device buffer written by one threadgroup and read by another within a dispatch or across concurrent dispatches requires `coherent(device)` or atomic operations. Threadgroup scheduling order is undocumented on Metal — verify cold and shared-L2 timings on both M5 Max and M5 Ultra.
- **Sliding-window rings (`0 * NaN = NaN`):** Mask unwritten ring slots using actual valid written key counts (`kernel_core_window_mask`) and test `< window`, wrap-around, and chunk-straddling wrap with NaN-poisoned output/KV buffers.
- **Tile & register boundaries:** Q8_0 multi-row verify fusion wins at depths `2..8`, whereas Q4_K multi-token tiling spills registers past `T = 3`. Exact combine and indexer top-k reductions must remain order-independent across 4,096-block straddles.
- **No test-walk flags in production:** `ds4_gpu_test_set_flags()` / `DS4_GPU_TEST_MOE_WALK` is strictly for kernel tests (enforced by `scripts/repo-lint.py`).
- **Bit-exact refactor verification:** Prove core moves bit-for-bit equal against the original kernel on NaN-poisoned buffers across every row count, rank split, and Metal 3 (`DS4_METAL_DISABLE_METAL4=1`) + M5 NAX path.
