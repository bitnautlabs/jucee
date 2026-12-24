# The Engine Seam

Boundary between the C supervisor (`supervisor/`) and the inference engine (`engine/`). Everything the supervisor knows about `ds4` lives inside `supervisor/engine_ds4.c` (plus header/flag contracts in `supervisor/engine.h` and `supervisor/status.c`).

## Division of Responsibility

- **Adapter (`supervisor/engine_ds4.c`):** Owns engine binary resolution (`jucee-engine`), CLI argument and environment assembly (including role-specific flag stripping, drafter/vision flags, and `DS4_SERVER_BATCH_LOG=2` structured batch logging), and `--print-spans` / `.slice` validation.
- **Structured status channel (`DS4_STATUS_FD` on fd 3):** The engine writes framed JSON events (`engine/ds4_status.c`) parsed by `supervisor/status.c` (`state`, `progress`, `link` including `shape: "cable_lost"`, `request`, `decodeBatch` including `elapsedMs`, `sessionBatch`, `verifiedMembers`, `memory`). The supervisor and clients never parse human-readable stdout log sentences to make control decisions (`scripts/log-text-guard.sh`, `docs/STATES.md`).
- **Supervisor (`supervisor/*.c`):** Owns HTTP routing, cluster auth, registry, downloads, transfers, benchmarks, failover orchestration, and console serving without knowing tensor internals.
- **Deliberately outside the adapter:** Planner memory estimators (`supervisor/planner.c` mirroring `ds41`, `muse`, `hy4`, and `ergo` graph-byte fixtures via `/plan/stage-bytes`), registry storage, and console model-setting forms remain outside `engine_ds4.c` so the supervisor stays simple while passing unknown flags through `extra_args`.

## Semantic Caveats

- `sessionBatch` and `verifiedMembers` report what the engine actually executed on a step (not what was requested in launch settings), so native batching vs taking-turns checks must inspect those structured fields rather than launch arguments.
- `jucee-engine` process names (renamed from `jucee-engine`) and flags remain stable across releases; any new engine event emitted by `engine/ds4_status.c` must have a matching handler in `supervisor/status.c`.
