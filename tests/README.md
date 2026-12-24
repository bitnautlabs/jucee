# Tests

End-to-end control-plane suites (`tests/`). None of these suites load a real model — engine correctness and speed live in `engine/Makefile` and app gates (`engine/docs/TESTING.md`).

## Suites

- **`make -C supervisor test`** (`tests/supervisor_c_test.sh`, `tests/node_loss_e2e.sh`, `tests/app_update_e2e.sh`): builds `jucee-supervisor` fresh and runs the full C supervisor contract suite. Filter during iteration with `SUP_TEST_ONLY='<section words>'` or rerun failures via `make -C supervisor test RERUN=failed` (`tests/out/supervisor-failed.txt`). Filtered runs skip `node_loss_e2e.sh` and `app_update_e2e.sh`; run them directly if you touch failover or updates. A whole run splits into `SUP_TEST_JOBS` shards (default 4) on port blocks 1000 apart from `SUP_TEST_PORT_BASE` (default 11000), with both E2E scripts alongside (`tests/supervisor_parallel.sh`); `SUP_TEST_JOBS=1` runs it in one process, and `SUP_TEST_ONLY`, `SUP_TEST_SHARD` and `RERUN=failed` always do.
- **`tests/c_supervisor.sh`**: wrapper ensuring `jucee-supervisor` is rebuilt before running a standalone script so stale binaries are never tested.
- **`tests/console_ui_test.sh` / `node tests/console_ui_test.js --fixtures`**: jsdom + live supervisor UI contract tests (`--only <suite>`, `RERUN=failed`). A whole `--fixtures` run splits across `--jobs N` / `CONSOLE_TEST_JOBS` processes (default 4; 1 for every other mode and for `--only`), and `console_ui_test.sh` runs its six modes at once unless `CONSOLE_UI_JOBS=1` or `RERUN=failed`. Keep `DS4_TEST_STEP=0.1` decoupled from `DS4_TEST_SPEED` so live progress assertions observe intermediate states.
- **`tests/fastest_route_e2e.sh`**: multi-interface peer route-selection test (`PEER`, `FILE`).
- **`tests/refresh_fixtures.sh`**: regenerates console mock fixtures and `tests/*_graph_bytes.json` references.

## Test Doubles

Each stand-in isolates one boundary without launching real weights (inspect `--help` or source for flags):
- `tests/fake_model_server.py` — fake OpenAI/Anthropic/fd-3 engine (`tests/status_say.py` helper) for lifecycle, streaming, batching, and failover tests.
- `tests/v1m_server.py` / `tests/legacy_server.py` — simulate older or alternate supervisor APIs for peer compatibility tests.
- `tests/slow_file_server.py` — throttled HTTP transfer server for download progress, pause/resume, and cancel tests.
- `tests/fake_downloader.sh` — mock `download_model.sh` (`--list-tsv` schema parity with `engine/download_model.sh` is checked by `scripts/repo-lint.py`).
- `tests/make_fake_gguf.py` — generates tiny valid GGUF headers (`--set smoke|console|trunk|exps|stages|slots|cache`) for registry and planner tests.
- Always isolate `$HOME` to a temporary work directory in E2E scripts so tests never touch the operator's `~/.jucee`.
