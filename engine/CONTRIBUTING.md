# Contributing to the Engine (`engine/`)

Root [`CONTRIBUTING.md`](../CONTRIBUTING.md) owns all project-wide rules (app-first runs, quality budgets, shared GPU layer, comments, citations). Place temporary working files outside the repository, never in `/tmp`.

## Building & Running Engine Tests

```sh
make clean && make
make cpu
make test
make test-family-contract
```

Targeted `ds4_test` sub-suites (`DS4_TEST_MODEL`, `DS4_TEST_VECTOR_FILE`, `DS4_TEST_LONG_PROMPT` override default paths):

```sh
./ds4_test --server
./ds4_test --logprob-vectors
./ds4_test --long-context
./ds4_test --tool-call-quality
./ds4_test --metal-kernels
```

For targeted `make test-*` targets, distributed QA, and gate procedures, see [`docs/TESTING.md`](docs/TESTING.md). Any unavoidable correctness-fix speed penalty requires an explicit maintainer decision rather than an automatic waiver.

## Standalone Offline Tools

For offline GGUF quantization and standalone tracing outside the Jucee app:
- **Official continuation scorer:** `make -C gguf-tools quality-score`, then `gguf-tools/quality-testing/score_official MODEL.gguf gguf-tools/quality-testing/data/<fixture>/manifest.tsv <work-dir>/out.tsv 4096` and `python3 gguf-tools/quality-testing/compare_scores.py` (see [`gguf-tools/quality-testing/README.md`](gguf-tools/quality-testing/README.md)).
- **Standalone sweep:** `./ds4-bench --help` and `python3 speed-bench/plot_speed.py --help` (see [`speed-bench/README.md`](speed-bench/README.md)).
- **Session trace:** `./jucee-engine --trace <work-dir>/ds4-trace.txt ...`.
