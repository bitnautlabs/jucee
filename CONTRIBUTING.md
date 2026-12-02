# Contributing to Jucee

These rules apply to everyone working on Jucee — whether by hand or with an
agent — across the macOS launcher (`launcher/`), C supervisor (`supervisor/`),
static web console (`console/`), inference engine (`ds4/`), and coding-agent
extensions (`clients/`). Several rules are enforced automatically by the test
suites and git hooks in `scripts/`.

## Submitting a Pull Request

1. **Fork and branch from `main`.** Keep each PR focused on one fix or feature.
   For large features or engine changes, opening an issue first helps align on
   approach before you invest time in measurements.
2. **Build and run the tests for what you touched** (see
   [Building & Testing](#building--testing) below). Supervisor and console
   suites run without real model weights; `ds4/` engine changes require kernel
   tests (`make test-*` in `ds4/`) and real-model measurements through the app.
3. **Run the repo checks** before pushing:
   ```sh
   scripts/comment-guard.sh check
   python3 scripts/doc-lint.py
   ```
   Optionally install the local pre-commit guards once per clone:
   ```sh
   scripts/personal-guard.sh install && scripts/comment-guard.sh install
   ```
4. **Open a PR against `main`** explaining what was wrong (or missing), what
   changed, and the exact tests or measurements you ran.
5. **Bug reports and security issues:** use the repository's **Bug report**
   issue form for bugs; report security issues privately through the
   repository's **Security** tab ([`SECURITY.md`](SECURITY.md)).

## Repository Overview

- `launcher/` — macOS menu bar app (Swift) managing the supervisor lifecycle and app updates (`launcher/README.md`).
- `supervisor/` — Single C HTTP server managing engine processes, model registry, clustering, and serving the console (`supervisor/README.md`).
- `console/` — Static web console (`index.html`, `styles.css`, `app.js`) with no bundler, no runtime dependencies, and no CDN calls (`docs/CONSOLE.md`).
- `ds4/` — Apple Silicon C/Metal inference engine (`ds4/README.md`, `ds4/AGENT.md`, and `ds4/CONTRIBUTING.md` for engine-specific build/test commands).
- `recipes/` — Reproducible model GGUF conversion scripts.
- `clients/` — Provider extensions and shared CLI tools (`clients/README.md`).

## Core Rules

### Testing & Verification
- **End-to-end tests are the arbiter.**
  - Supervisor and console changes are verified by the affected sections of `make -C supervisor test` and `tests/console_ui_test.sh` (these use fake engines in `tests/` and never load a real model).
  - Engine (`ds4/`) changes are verified by real-model runs through the installed app and the `make test-*` targets in `ds4/Makefile`.
  - `make -C launcher test` checks the launcher's side of the contract and is not a replacement for end-to-end tests.
- **Always run models through the installed app.** Launch models via the supervisor API (`POST /instance` with the console payload) and send requests through its chat API, on one Mac or across a cluster. Do not start `ds4` or `ds4-server` directly by hand, via a script, or over SSH, and do not build sidecar test launchers. If an engine switch needs to be tested through the app, expose it as a model setting.
- **Test the real workload first.** Jucee's primary workload is coding-agent tool calls on long contexts. Exercise decode, drafting, and pipeline changes on that workload across every mode they touch, and read throughput directly from engine `/logs` before diagnosing a cause.
- **Kernel tests per change; model runs per batch.**
  - While coding, run `make test-*` in `ds4/` to verify rewritten operations bit-for-bit on synthetic data at real shapes, row counts, and rank splits with poisoned buffers. Do not proceed with a change that fails bit-exactness, or that is slower in a synthetic test that reflects real speed (compute-bound prefill or cold-DRAM decode).
  - Because loading large models is slow, batch completed changes behind per-change switches: run one model-loading test pass, install once with switches enabled for Benchmark arms comparing each switch against off on the same build, then install the decided tree (on, opt-in, or removed) for one gate run. Trace gate failures on that same install using `--env` to disable one switch at a time (traces record nothing).
- **Every landing passes the long-path gate.** Right after installing, each reached model family runs a ~12K-token prompt and compares its continuation score against the stored anchor (`scripts/long-path-gate.py`). It fails scores >25% from anchor (catching broken paths). Generate references on your own machines first (`ds4/docs/TESTING.md`, "Making the gates' references on your own machines").
- **Kernel quality budget:**
  - *Exact changes* (kernels, fusions, layout moves): identical score for the same machines and split, identical texts, and identical per-layer `--debug-hash`.
  - *Output-altering changes* (quantization, new splits or reduction orders): at most **1% worse** per change relative to the model's score on its family's large official set, and at most **3% worse** cumulatively from the immutable anchor. Always report standard error and anchor; shifts within 2 standard errors are noise.
  - Before starting a kernel performance experiment, record a complete official **score** Benchmark baseline from the unchanged build on the reference machine (same model file and scoring config; keep the Benchmark ID and build). Speed runs, long-path scores, multiple-choice accuracy, or partial sets do not count as this baseline, and a candidate cannot serve as its own baseline.
  - Before landing, compare candidate per-token scores against both the previous accepted build and the original anchor. Missing evidence blocks the change. This applies to CPU/GPU kernel implementations, host dispatch/selection, and numerical code (even inside mixed changes). Packaging, supervisor/Benchmark, UI, and non-kernel changes do not require an official quality score.
- **Always compare multi-Mac speed against each Mac alone.** Report pair or cluster speed alongside single-machine numbers measured the same way through the app.
- **Design for any cluster size (`N >= 2`), never just two Macs.** Distributed code must work for two or more machines, and changes to it must run at three ranks as well as on a pair.
- **Treat batched mode as a first-class path.** Batched sessions decode multiple conversations in one step; implement and measure speed changes for batched decode as well as solo decode.

### Architecture, Style & Code Hygiene
- **Keep shared GPU operations in `ds4/core/`.** Any operation used by more than one model family lives in `ds4/core/`. Family folders (`ds4/models/<family>/`) may only hold family-specific math (`layer: own: ...`) or a fused kernel proven faster than core (`layer: faster than core: ...`). Enforced by `scripts/layer-guard.sh` (`ds4/docs/SHARED_GPU_LAYER.md`).
- **Read primary docs, measure, then code platform behavior.** When code depends on macOS, Metal driver, or GPU behavior, read the primary documentation first (Metal Shading Language spec, Apple docs, man pages, XNU source) — or measure directly where docs are silent — and cite it with `Source:` in the commit message (`scripts/source-quote.py`, `docs/SOURCES.md`, `scripts/citation-guard.sh`).
- **No code comments.** Make intent clear through names, types, small functions, and tests; put rationale in commit messages and rules in owning docs. Kept exceptions: shebangs, directives, `layer:` tags, self-printed script help headers, license notices, and generated/vendored code. Enforced by `scripts/comment-guard.sh`.
- **Commit nothing personal.** No home paths, machine names, captured payloads, or personal identities; use `~` or `<this machine>` in docs. Enforced by `scripts/personal-guard.sh`.
- **Read structured state, never log sentences.** Decisions about the engine, supervisor, or peers must read published structured fields (`/instance`, `/instance.engine`, `/requests/<id>`, refusal `code` and fields), not parse human-readable log text (`docs/STATES.md`). Enforced by `scripts/log-text-guard.sh` (the legacy allowlist in `scripts/log-text-allow.txt` only shrinks).
- **No placeholders.** Omit unmeasured values rather than showing dashes, zeros, or empty rows.
- **Explain *why* in commit messages.** State what was wrong, what happened instead, and what the new behavior is.
- **Update docs with code.** If a rule or contract changes, update the document that owns it in the same change.

## Building & Testing

```sh
make -C supervisor test                     # control plane tests (no real model)
make -C launcher test                       # launcher contract tests
node tests/console_ui_test.js --fixtures    # console UI tests in jsdom
tests/console_ui_test.sh                    # console UI against a real supervisor
```

The console suites require Node and jsdom installed once in the main checkout
(`cd tests && npm install`); worktrees reuse that installation.

Build the full macOS app bundle (including the in-tree `ds4/` engine) from the
repository root:

```sh
make dmg
```

Pass `DS4_ENGINE=<path>` to bundle an alternate engine checkout for A/B testing.
For engine-only builds and kernel test targets, see [`ds4/README.md`](ds4/README.md)
and [`ds4/CONTRIBUTING.md`](ds4/CONTRIBUTING.md).

## Safety Around Cluster Machines

Neither this repository nor its tests ever install software onto another Mac by
hand — updates travel only through the documented update path
([`docs/APP_BUNDLE.md`](docs/APP_BUNDLE.md)). Before operating a real multi-Mac
cluster, read [`SECURITY.md`](SECURITY.md) to understand the network trust model.
