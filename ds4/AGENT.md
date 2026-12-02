# Engine Rules (`ds4/`)

`ds4` is a focused C and Metal inference engine for Jucee's supported model
families — DeepSeek V4 and V4.1, GLM-5.x, Qwen3.8, Muse Spark, and HY4-Flash —
not a generic GGUF runner. Keep it small, readable, and fast, using Objective-C
only where Metal requires it and placing Metal kernels under `core/` and
`models/*/`.

Repo-wide workflow, git hooks, gates, and app-first testing rules live in the
root [`CONTRIBUTING.md`](../CONTRIBUTING.md). This file covers the invariants
specific to `ds4/`.

## Core Invariants

- **Apple Silicon only:** CUDA and ROCm backends were removed. Any leftover CUDA/ROCm `#ifdef` blocks in `ds4.c` compile out on macOS — never extend them, and delete them when editing surrounding code.
- **Whole-model Metal graph is the production path.** Keep it mmap-backed by default; do not eagerly copy the full GGUF into RAM.
- **Protect SSD streaming and distributed paths:** Fixes elsewhere must not regress SSD streaming, distributed inference, or default Metal inference. In SSD streaming mode, keep routed-expert loading explicit (allocated buffers, fast disk reads) and overlap loading of missing experts with shared/resident expert compute, and next-layer prefill loads with current-layer compute.
- **CPU backend is reference/debug only:** Keep it strictly CPU-only and avoid large CPU inference runs on macOS (very large mappings have triggered macOS kernel VM failures).
- **Correctness before speed:** Never keep a faster kernel or schedule with unexplained attention, KV-cache, or logits drift.
- **Long agent sessions matter:** Preserve live KV reuse and disk KV checkpoints.
- **One huge model process at a time:** The instance lock is intentional; never run multiple huge model processes concurrently.

## Code Quality

- Keep code minimal, clean, and direct. Avoid fragile special-case patches, dead code, or unnecessary complexity.
- **No C++.** Stick to C, minimal Objective-C for Metal wrappers, and Metal shaders.
- **No code comments** (see root [`CONTRIBUTING.md`](../CONTRIBUTING.md)). Express intent through clear names, types, small functions, named constants, and tests; put rationale in commit messages and owning docs.
- **Keep public APIs narrow:** CLI and server layers should not reach into tensor internals.
- **Avoid permanent flag variants:** Diagnostic switches for validating the release path are fine; unproven optimizations stay behind an opt-in switch only until measured or removed.

## Branch Drift

No local branch should silently carry commits missing from `main`. Run
`scripts/branch-drift-check.sh` to audit local branches (`scripts/branch-drift-check.sh install`
adds it as the `pre-push` hook). A maintainer making a deliberate exception uses
`git push --no-verify` with a reason in the commit message; automated agents
never push.

## Codebase Layout

- `ds4.c` — Model loading, tokenizer, CPU reference code, Metal graph scheduling, sessions, and disk-cache serialization.
- `ds4_cli.c` — CLI frontend, linenoise REPL, and interactive transcripts.
- `ds4_server.c` — OpenAI/Anthropic-compatible HTTP server, worker queue, streaming, tool-call mapping, and disk KV cache policy.
- `ds4_metal.m` — Objective-C Metal runtime and core/legacy kernel wrappers.
- `ds4_internal.h` — Shared internal types, macros, declarations, and cross-file globals.
- `ds4_distributed.c`, `ds4_tp.c`, `ds4_coprefill.c`, `ds4_status.c` — Pipeline, tensor-parallel transport/protocol, co-prefill helper, and structured status channel.
- `core/` — Shared GPU layer used across families (`docs/SHARED_GPU_LAYER.md`): dense matmul (`core/matmul.metal`, `core/ds4_core_matmul.m`), attention, MoE, matvec, norms, RoPE, and shared speculative-window runtime (`core/ds4_core_spec.c`).
- `models/` — One folder per model family, each compiled as its own translation unit with family-specific GPU wrappers (`ds4_metal_<family>.m`) and family-only shaders (`*.metal`):
  - `models/dsv4/ds4_dsv4.c` — DeepSeek V4 (DSpark graph, shared GPU graph macros/helpers, Qwen3.5 draft table; wrappers in `ds4_metal.m`).
  - `models/dsv41/ds4_dsv41.c` — DeepSeek V4.1.
  - `models/glm53/ds4_glm53.c` — GLM-5.2 and GLM-5.3 (graph, DFlash, DFly2, MTP).
  - `models/qwen4/ds4_qwen4.c` — Qwen3.8.
  - `models/muse/ds4_muse.c` — Muse Spark.
  - `models/hy4/ds4_hy4.c` — HY4-Flash.
  - `models/qwen35/` — Qwen3.5 speculative-prefill draft scorer (wrappers in `ds4_metal.m`).
- Family dispatch: each family registers a `ds4_family_ops` table under its `general.architecture` in `ds4_families[]` at the end of `ds4.c` (`g_ds4_family`, resolved at config check). See `docs/ADDING_A_FAMILY.md`.
- `ds4_unity.c` — Compiles the seven core/family C files (`ds4.c` plus the six main family translation units) together for CPU-only builds and unit tests that inspect engine statics.
- `tests/` — Synthetic kernel tests, unit tests, and integration tests.
- `misc/` — Ignored scratch notes and old experiments.

## Engine Testing Reminders

- Use `make` to verify builds, `make cpu` to verify the CPU reference target still compiles, and `make test-*` for targeted kernel/unit tests (`ds4/Makefile`).
- Synthetic kernel tests prove bit-exactness and compute-bound prefill speed, **not** single-buffer decode speed (looping one small weight buffer stays hot in L2/SLC). A synthetic decode benchmark only predicts real decode speed if it rotates distinct weight buffers larger than SLC (cold DRAM) at real active-expert and multi-token verify shapes; real-model arms through the installed app decide decode speed.
- Whenever a major change could affect them, verify:
  1. Default Metal inference correctness and throughput.
  2. SSD streaming.
  3. Distributed inference (tensor parallelism and pipeline on both a pair and three ranks) launched through the installed app after confirming machines are free (root [`CONTRIBUTING.md`](../CONTRIBUTING.md)).
