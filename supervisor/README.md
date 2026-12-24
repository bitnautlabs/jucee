# The Supervisor

Single-binary C HTTP server (`jucee-supervisor`) owning model registry, engine lifecycle, clustering, planning, benchmarks, telemetry, and serving the static console. Built with `make -C supervisor` and verified end-to-end with `make -C supervisor test` (`SUP_TEST_JOBS=4` shards by default, `SUP_TEST_JOBS=1` for one process; `SUP_TEST_ONLY='<section words>'`, `RERUN=failed`; filtered runs skip `tests/node_loss_e2e.sh` and `tests/app_update_e2e.sh`).

## Ownership & Authority Docs

File-to-gate ownership lives in `scripts/gate_reach.py` (do not duplicate the file list here). Shipped model/drafter defaults live in `supervisor/defaults.tsv`. Component specs:
- [`docs/ENGINE.md`](../docs/ENGINE.md) — `supervisor/engine_ds4.c` adapter seam and fd-3 structured status channel (`DS4_STATUS_FD`).
- [`docs/STATES.md`](../docs/STATES.md) — lifecycle state machines (verified against code by `tests/supervisor_c_test.sh`).
- [`docs/CLUSTER.md`](../docs/CLUSTER.md) — cluster key HMAC signing, C2 API key/cookie auth, LAN CORS/Host checks, setup wizard, and Apple Account trust.
- [`docs/APP_BUNDLE.md`](../docs/APP_BUNDLE.md) — staged updates, `/update/hold`, `/load/hold`, port ownership, and bundle layout.
- [`docs/NODE_LOSS.md`](../docs/NODE_LOSS.md) — peer failure detection and failover.
- [`docs/TOPOLOGY.md`](../docs/TOPOLOGY.md) & [`docs/CONSOLE.md`](../docs/CONSOLE.md) — planner and console contracts.
- [`docs/PROXY.md`](../docs/PROXY.md) — why the control plane stays in C outside the engine.

## Architectural & Design Invariants

- **Why C with minimal frameworks:** Ships as a self-contained binary with no Python runtime dependency; links only `IOKit`/`CoreFoundation` for accelerator counters and loads `IOReport` via `dlopen`/`dlsym` (never statically linked) so thermal/GPU telemetry works without root (`powermetrics`). Missing telemetry is published as `null`, never fabricated as `0`.
- **Engine is the authority:** The supervisor passes capabilities through (`extra_args` validated against `jucee-engine --help --help`, never via `/bin/sh -c`) rather than curating an allowlist of engine flags. Decisions branch only on structured fd-3 status frames (`supervisor/status.c`), never engine stdout log sentences (`scripts/log-text-guard.sh`).
- **State directory separation (`~/.jucee`):** Migrates one-time from legacy `~/.ds4` on read without ever writing back to `~/.ds4`. Binary is gitignored and stamped with `SUP_BUILD` / `SUP_BUILD_EPOCH` so stale binaries are caught at test time.
- **Security boundaries:** Write routes require loopback or cluster-key HMAC; cross-machine reads/chat require the cluster API key (distinct from the cluster key) when keyed; `Origin` is echoed only for LAN origins (never `*`); secrets (`cluster.key`, join payloads) are never logged; directory browsers hide existence outside allowed roots; `DELETE /models/<id>` without `?file=` preserves weights on disk.
- **Memory ceiling & guard policy:** Balanced guard reserves 6 GiB (10 GiB floor) and Aggressive reserves 4 GiB using idle wired memory plus partial app headroom (`recommendedMaxWorkingSetSize`), with a 30 s idle cooldown. Disk transfer checks account for `modelsDiskFreeBytes` plus reclaimable `modelsSliceCacheBytes`, and large downloads (`>= 8 GiB` policy cutoff) wait for unload unless `allowDuringInference` is set.
- **Run identity & reload policy:** `runId` identifies one launch instance (not a model hash); TTL defaults to 1800 s (`0` pins); crashes after `ready` may auto-reload while crashes during initial load do not; `/load/hold` returns `503` with `Retry-After: 240` (under OMP's 5-minute retry cap).
- **Benchmarks & balancing:** Benchmarks execute on a server-side thread with failover disabled, `prompt_cache: false`, fixed prompt prefixes, and SHA-256 `tokenWitness` verification. Tensor expert/row balancing uses a 12% dead band, damped steps, block-of-8 alignment, and skips recording explicit splits or multi-rank-per-Mac shared-GPU runs.
- **Isolated diagnostic restore (`supervisor/restore.c`):** Private Muse disk-restore checks stay strictly fenced from normal instances, reload records, peer discovery, and arbitrary path/env overrides.
