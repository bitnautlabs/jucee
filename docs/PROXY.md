# Why the Control Plane Lives Outside the Engine

Architecture decision record for separating `jucee-supervisor` (C) from `jucee-engine` (inference engine).

## Why Not Inside the Engine or Python?

- **`jucee-engine --supervise` (legacy, rejected):** Coupling clustering, HTTP UI, downloads, and updates into the inference engine meant every control-plane bug risked crashing loaded weights and every engine swap broke cluster control.
- **`proxy.py` (rejected):** Shipping a Python control plane added interpreter packaging fragility, GIL contention during streaming relays, and cold-start latency. Replacing it with a zero-dependency C binary (`supervisor/`) eliminated runtime dependencies while keeping memory footprint minimal.

## Core Boundary: The Engine Is the Authority

- The supervisor owns cluster state, auth, registry, downloads, transfers, updates, benchmarks, and console serving; the engine owns model loading, inference, KV cache, and inter-rank math (`docs/ENGINE.md`, `engine/docs/DISTRIBUTED.md`).
- The supervisor never curates or blocks engine flags — `extra_args` passes through after validating against `jucee-engine --help --help`.
- Structured status arrives over fd 3 JSON (`DS4_STATUS_FD`); engine stdout is for human diagnostics only (`scripts/log-text-guard.sh`).
- **Tradeoffs accepted:** Two binaries to version together in the app bundle (`docs/APP_BUNDLE.md`), an explicit fd-3 protocol to maintain, and a cluster trust boundary (`docs/CLUSTER.md`).
- **Intermittent bug standard:** Any fix for a flaky/timing bug must pass 3 consecutive clean runs before landing.

## macOS Local Network Access (`socketfilterfw`) Workaround

macOS Sequoia/Tahoe ties Local Network Privacy grants to code signature identity (`CDHash`). Ad-hoc or rebuilt unsigned dev binaries can be silently blocked (`EHOSTUNREACH` / `No route to host`) on LAN sockets even after granting permission in System Settings.
- Always sign local builds with a consistent identity (`make -C launcher app` / Developer ID in release).
- If a dev Mac loses LAN peer connectivity after a rebuild, inspect `socketfilterfw` / System Settings -> Privacy & Security -> Local Network, remove stale duplicate entries, and relaunch the signed `.app` bundle.
- Note: `LaunchContract.swift` still carries a legacy fallback path when `jucee-supervisor` is absent in standalone dev runs; packaged bundles always launch `jucee-supervisor`.
