# Engine Tests (`engine/tests/`)

Targeted C, Objective-C, and Python tests for `engine/`. Discover all targets directly in `engine/Makefile` (`make test`, `make test-family-contract`, `make test-*`); gate rules live in [`../docs/TESTING.md`](../docs/TESTING.md).

## Running & Safety

- GPU test targets automatically call `scripts/gpu-test-guard.sh` and refuse to run while the local Jucee supervisor has a model loaded (`DS4_TEST_ALLOW_BUSY=1` overrides).
- Model-free structural/unit tests (`make test`, `make test-family-contract`, `test-tp-*`, `test-core-*`, `test-*-kernels`) verify bit-exactness on synthetic NaN-poisoned buffers at real shapes and splits.
- **Synthetic speed caveat:** Synthetic microbenchmarks predict real speed *only* for compute-bound prefill kernels or cold-DRAM decode benchmarks rotating distinct weight buffers larger than SLC. Single-buffer decode loops stay hot in L2/SLC and prove bit-exactness only.

## Test Harness Invariants

- **Header-only model tools (`tests/model_header.h`):** All `*_graph_bytes.c` and `*_dfly2_gguf.c` tools must include `model_header.h` and never call `model_open()` so 300–600 GB GGUFs never map into RAM (enforced by `scripts/repo-lint.py`). Regenerate `../tests/*_graph_bytes.json` whenever engine memory allocations change.
- **`tests/verbs-stub/infiniband/verbs.h`:** Used strictly by `test-tp-rdma-stub` for build-time RDMA mock coverage; never install or reference it from any other target (enforced by `scripts/repo-lint.py`).
- **Reference rounding tie-breaker (`tests/muse_ref.h`):** Where `llama.cpp` and `mlx-lm` f32 rounding differ, `muse_ref.h` intentionally follows `llama.cpp` f32.
- **No silent skips in gates:** Model-dependent tests that print `skipped` when weights are absent do not count as passing gates — run real-model verification through the installed app (`POST /instance`) and `scripts/long-path-gate.py` / `scripts/speed-gate.py` / `scripts/quality-gate.py`.
