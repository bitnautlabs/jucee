# The App Bundle & Self-Update Lifecycle

Packaging, launch, update, and Thunderbolt RDMA contracts shared by `launcher/` and `supervisor/`. Mechanical checks live in `launcher/Makefile`, `launcher/scripts/test-*`, `tests/app_update_e2e.sh`, `tests/supervisor_c_test.sh`, and `scripts/repo-lint.py`.

## Bundle Structure & Launch Contract

- **Self-contained bundle:** `Jucee.app` bundles `jucee-supervisor`, `ds4-server`, `ds4-gguf-join` (native C split-GGUF joiner with no Python dependency), `console/`, `metal/*.metal`, `bench/`, optional `gguf-tools/`, `clients/jucee-models.ts`, `installer/*.sh`, `omp/omp`, and `licenses/` so deleting the app removes the product. Never ship Python `.pyc` files inside the sealed bundle (breaks code signature). The inner app is notarized and stapled before archiving into `Resources/app/Jucee.app.zip`, then re-sealed, notarized, and stapled for the DMG.
- **Build-time engine choice:** `make dmg` embeds the in-tree `ds4/` engine (`DS4_ENGINE=<path>` overrides for A/B builds). Release builds compile with `NATIVE_CPU_FLAG=-mcpu=apple-m1` so one universal Apple Silicon DMG runs on M1–M5 Macs.
- **Supervisor launch & port:** Launcher spawns `jucee-supervisor --host 0.0.0.0 --allow-control --chdir <Resources>` (so relative `metal/*.metal` resolves) and adopts a matching already-running instance. Port defaults to `47291` on fresh installs and stays `8000` when legacy `~/.jucee/models.ini` exists (`~/.jucee/port` is the source of truth). Only the first console announcement line counts because child engine processes print their own.
- **Quit & Singleton:** Launcher enforces a single instance (`enforceSingleton`); Quit stops the supervisor cleanly so no orphan server holds the port.

## Staged Updates & Rollback

- **Never overwrite a running bundle in place:** Overwriting `/Applications/Jucee.app` while running breaks macOS code signature validation and active memory mappings.
- **Staging & handoff:** The supervisor stages an incoming build (archive + SHA-256 manifest, verifying cluster signature or GitHub release Developer ID + notarization; release ordering compares commit date, never string version). Tampered or unsigned bundles are refused, never re-signed.
- **Idle-gated install:** A model loading or answering holds the install back (`installHeldBy`, `/update/hold`). Once idle, the app quits itself and a LaunchAgent (`jucee-install-update.sh`) verifies the SHA-256, backs up the previous bundle, installs the new bundle, launches it, waits for `/health`, and rolls back automatically on failure. Relaunches start in the background (`--background`) by default, except when the update was pressed from the open Console window (signaled by a release-matched `~/.jucee/updates/Jucee.app.reopen` marker), which reopens the Console window on install, refusal, or rollback and removes the marker.
- **Local-only developer installs:** `launcher/scripts/install-dmg.sh --local launcher/Jucee.app` strips `Contents/Resources/app/Jucee.app.zip` (`appBundle: false`) so peer Macs never pull an unshipped local build.

## Thunderbolt Setup for RDMA

- **Why Bridge must be removed:** macOS's default Thunderbolt Bridge (`bridge0`) breaks RDMA GID assignment and causes loops in 3+ Mac meshes. `jucee-thunderbolt-setup.sh` assigns point-to-point link addresses directly per interface (never `ifconfig alias`, which fails RDMA binding) and installs a LaunchDaemon that restores `bridge0` if Jucee is uninstalled.
- **`--check` works without cables plugged in:** Detecting bridge configuration must succeed before cables are connected so first-run setup can guide the operator cleanly.
