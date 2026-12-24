# Scripts

Repository guards, linters, and release gates. Run every static guard with `make lint`, or call any script with `--help` for usage.

## Static Guards & Hooks

- `scripts/repo-lint.py` — cross-repo architecture & optimization parity (`ds4_families[]`, `supervisor/gguf.h`, `scripts/gate_reach.py`, `scripts/quality-gate.py`, `supervisor/defaults.tsv`, `scripts/defaults-check.py`, `engine/ds4_unity.c`, `engine/Makefile`, `scripts/layer-guard.sh`, RDMA verify windows, `*_graph_bytes.json` fixtures, `bench/sets.tsv` official score sets), offline-LAN & uppercase console rules, `engine/` no-C++/no-CUDA/header-only/root-allowlist/core-test-poisoning guards, launcher `Info.plist` & notice version parity, downloader TSV schema parity, and `docs/SOURCES.md` hygiene.
- `scripts/doc-lint.py` — checks rule and spec docs for broken paths, public-doc leaks, `SHAPES_ENGINE` duplication against `scripts/gate_reach.py`, stale `CONTRIBUTING.md` quotes, and `scripts/README.md` coverage.
- `scripts/comment-guard.sh` / `scripts/comment_guard.py` — enforces `CONTRIBUTING.md`, "No code comments." (`check | range BASE HEAD | tree | worktree | install`).
- `scripts/layer-guard.sh` / `scripts/layer_guard_defs.py` — enforces `CONTRIBUTING.md`, "Keep shared GPU operations in `engine/core/`." (cross-family calls, token-for-token duplicates, and `layer: own:` / `layer: faster than core:` tags).
- `scripts/citation-guard.sh` / `scripts/source-quote.py` — enforces `CONTRIBUTING.md`, "Read primary docs, measure, then code platform behavior." against `docs/SOURCES.md`.
- `scripts/personal-guard.sh` — enforces `CONTRIBUTING.md`, "Commit nothing personal." (`pre-commit` hook).
- `scripts/log-text-guard.sh` — enforces `CONTRIBUTING.md`, "Read structured state, never log sentences." against `scripts/log-text-allow.txt`.
- `scripts/branch-drift-check.sh` — `pre-push` check failing when local branches hold commits absent from `main`.
- `scripts/gpu-test-guard.sh` — refuses GPU tests from `engine/Makefile` while the local Jucee supervisor has a model loaded (`DS4_TEST_ALLOW_BUSY=1` overrides).

## Machine Gates & Runtime Checks

- `scripts/gate_reach.py` — executable authority mapping changed files to families and gates (`long-path`, `speed`), pass reuse, and GPU CLTM clock-clamp detection.
- `scripts/long-path-gate.py` — post-install pair/solo ~12K-token path, drafter, TP gate-wait, pipeline, co-prefill, and checkpoint gate (`engine/docs/TESTING.md`).
- `scripts/speed-gate.py` — Studio-alone decode and prefill speed regression gate (`check`, `record`, interactive `approve`).
- `scripts/quality-gate.py` / `scripts/quality_score.py`: official per-token logprob quality budget gate (`baseline`, `record`, interactive operator `reanchor`, `arms`, `check`, `accept`; `exact` vs `budget`, `RELEASE_FAMILIES` vs `NONRELEASE_DIRS`, `refs/tags/quality-base/`).
- `scripts/defaults-check.py` — compares live `/models` entries on one or more hosts against `supervisor/defaults.tsv`.
