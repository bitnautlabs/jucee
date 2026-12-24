# Testing and Development

Engine testing methodology and gate workflow for `engine/`. Gate-reach mapping lives in `scripts/gate_reach.py` (authoritative; run `python3 clients/jw.py reach FILE...`). Individual gate mechanics live in `scripts/long-path-gate.py --help`, `scripts/speed-gate.py --help`, and `scripts/quality-gate.py --help`.

## Local & Synthetic Checks

- Build and run model-free checks with `make && make cpu && make test && make test-family-contract` (`engine/Makefile` lists all targeted `make test-*` suites).
- Run `make test-*` kernel tests immediately after kernel edits on NaN-poisoned synthetic buffers across all row counts, splits, and Metal 3 (`DS4_METAL_DISABLE_METAL4=1`) + NAX paths.
- Checksum tests must use non-constant payloads (constant `2.0f` words summed to `0 mod 2^32` and masked errors).
- Never launch `ds4` or `jucee-engine` directly for real-model testing; run models through the installed app (`POST /instance`) via `clients/jw.py` and Benchmark/Compare (`CONTRIBUTING.md`).

## Multi-Mac End-to-End Methodology

- **Cross-GPU rounding:** M5 Max and M5 Ultra rounding differences prevent exact 0.00000 match between solo Studio and a Studio+MBP pair; compare pair runs against pinned pair baselines and verify exactness on identical hardware.
- **Pair speed discipline:** Pin `pairSplit`, drop or warm past the cold first launch (page-ins skew prefill >12%), alternate arms, and verify no `GPU_CLTM` clamp (`scripts/gate_reach.py`).
- **Two ranks on one Mac (`N = 3` exactness):** Listing one Mac twice proves 3-rank exactness, not speed; ensure combined `DS4_TP_EXPERT_SHARES` / memory ceilings fit so ranks do not hit `kIOGPUCommandBufferCallbackErrorOutOfMemory`.

## Making the gates' references on your own machines

Before running `scripts/long-path-gate.py check` on a fresh machine or brand-new model family, record machine-local references first:
- Solo-capable models: `python3 scripts/long-path-gate.py refs MODEL... --leader <host>` (records the immutable Studio-alone continuation anchor and pinned pair split).
- Pair-only models (too large for one Mac, e.g. `ds41f-mxfp4`): `python3 scripts/long-path-gate.py pair-only MODEL --leader <host>`.
- Speed gate: `python3 scripts/speed-gate.py record MODEL --leader <host>` (operator-only once history exists; baseline updates require interactive `speed-gate.py approve`).
- Official quality gate: record a standalone Studio Benchmark on the unchanged control build (`refs/tags/quality-base/<model>`) and register it with `python3 scripts/quality-gate.py record MODEL BENCHMARK_ID` (`engine/docs/ADDING_A_FAMILY.md`).

## A gate model that passed before

`scripts/gate_reach.py` records passing `(gate, model, build)` tuples in `~/.jucee/gate-passes.json`. When a subsequent branch or rebase touches no file reaching that family or gate (`scripts/gate_reach.py`), the standing pass stays valid and the gate skips re-running that unchanged family. Late single-family fixes use `scripts/quality-gate.py arms BRANCH OUT_DIR --changed-since PREV_SHA` so unchanged families keep standing exact Benchmarks (`same_kernel_build`).

## Investigating Output & Regression Failures

1. Check both ranks' `/logs` (`clients/jw.py log-since`) to confirm the target code path, drafter line (`supervisor/defaults.tsv`), and native batching actually ran.
2. Trace numerical mismatches layer-by-layer with `--debug-hash` (`DS4_METAL_GRAPH_HASH`) and diagnostic NLL (`clients/nll.py`).
3. Trace batch gate failures on the *same* installed build by disabling one switch at a time with `--env` (traces record nothing).
