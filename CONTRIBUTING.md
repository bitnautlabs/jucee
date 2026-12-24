# Contributing to Jucee

Rules for every contributor (human or agent) across `launcher/`, `supervisor/`, `console/`, `engine/`, `recipes/`, and `clients/`. Run `make lint` before pushing; local hooks live in `scripts/` (`personal-guard.sh`, `comment-guard.sh`, `layer-guard.sh`, `citation-guard.sh`, `branch-drift-check.sh`).

## Submitting a Pull Request

You need the Xcode Command Line Tools (`cc`, `make`, `git`, Swift 5.9 or later), `python3`, and `node` for the console tests. No model weights are needed for the supervisor, console or launcher suites.

```sh
git clone https://github.com/<you>/jucee.git
cd jucee
(cd tests && npm install)
make lint
make -C supervisor && make -C supervisor test
```

1. Branch from `main`, keeping each PR focused on one fix or feature. Open an issue or Discussion first for large features or engine changes.
2. Run `make lint` and the suites for what you touched (`make -C supervisor test`, `make -C launcher test`, `DS4_TEST_SPEED=0.1 node tests/console_ui_test.js --fixtures`, `tests/console_ui_test.sh`, `make -C engine test-family-contract`, `make -C engine test-download-model`, and targeted `engine/` kernel tests / real-model app checks). `make test` at the repository root runs only the launcher suite.
3. Include concrete verification evidence in the PR description: what was wrong or missing, why it changed, your Mac hardware and macOS version, and the exact commands and outputs you ran. For `engine/` performance or kernel changes, include before/after speed and quality numbers on real Apple Silicon hardware when you have it (otherwise see step 4). Report security issues privately via [`SECURITY.md`](SECURITY.md).
4. **Contributors without reference hardware (256 GB Mac Studio or Thunderbolt 5 pair):** Run `make lint`, the supervisor/console/launcher suites for what you touched, and (for `engine/` changes) `make -C engine test-family-contract` plus the relevant synthetic `make -C engine test-*` kernel tests, and paste those results in the PR. Once your PR passes code review, maintainers will add the `needs-hardware-test` label and run the real-model speed, quality, and long-path gates on reference hardware before merging.

## AI-Assisted Contributions

AI-assisted pull requests are welcome when a human has reviewed every line, kept the diff minimal and scoped, and verified the result by running the relevant tests and hardware checks. Unverified drive-by PRs without pasted execution evidence, or PRs that fail `make lint` or invent speculative flags/abstractions, may be closed without review.

## Core Rules

### Testing & Verification
- **End-to-end tests are the arbiter.** Verify supervisor and console changes with `make -C supervisor test` and `tests/console_ui_test.sh` (which use fake engines). Verify `engine/` changes with `make test-*` targets in `engine/Makefile` and real-model runs through the installed app. `make -C launcher test` checks launcher contracts only.
- **Always run models through the installed app.** Launch via `POST /instance` (the console sends the same request; see `launchOnLeader` in `console/app.js` for its fields) and query via the supervisor's chat API. Never launch `ds4` or `jucee-engine` by hand, script, or SSH, and do not build sidecar launchers. Expose needed engine switches as model settings.
- **Test the real workload first.** Primary workload is coding-agent tool calls on long contexts. Verify decode, drafting, and pipeline changes on that workload and read throughput directly from engine `/logs`.
- **Kernel tests per change; model runs per batch.** Verify rewritten ops bit-for-bit on synthetic poisoned buffers at real shapes and splits. Reject any change that fails bit-exactness or regresses compute-bound prefill / cold-DRAM decode. Batch completed changes behind per-change switches for one same-build Benchmark arms run, then install the decided tree for one gate run.
- **Every landing passes the long-path gate.** `scripts/long-path-gate.py` scores each reached family on a ~12K prompt against its anchor (>25% loss fails; see `engine/docs/TESTING.md`, "Making the gates' references on your own machines").
- **Kernel quality budget:**
  - *Exact changes* (kernels, fusions, layout moves): identical score per configuration, identical texts, and identical per-layer `--debug-hash`.
  - *Output-altering changes* (quantization, new splits or reduction orders): at most **1% worse** per change on the family's official score set, and at most **3% worse** cumulatively from the immutable anchor. Report standard error and anchor; shifts within 2 SEs are noise.
  - Record a complete official score Benchmark baseline on the unchanged build before kernel experiments and verify via `scripts/quality-gate.py` before landing. Non-kernel changes (packaging, supervisor, UI) do not require an official quality score.
- **Compare multi-Mac speed against each Mac alone.** Always report cluster speed alongside single-machine measurements on the same prompts and settings.
- **Design for any cluster size (`N >= 2`), never just two Macs.** Verify distributed changes at three ranks as well as a pair.
- **Treat batched mode as a first-class path.** Implement and measure decode changes for batched sessions as well as solo decode.

### Architecture, Style & Code Hygiene
- **Keep shared GPU operations in `engine/core/`.** Family folders (`engine/models/<family>/`) hold only family-specific math (`layer: own: ...`) or fused kernels proven faster than core (`layer: faster than core: ...`). Enforced by `scripts/layer-guard.sh` (`engine/docs/SHARED_GPU_LAYER.md`).
- **Read primary docs, measure, then code platform behavior.** Cite primary sources (`scripts/source-quote.py`, `docs/SOURCES.md`) with `Source: KEY` (or `Source: none - REASON`) in commits. Enforced by `scripts/citation-guard.sh`.
- **No code comments.** Express intent through names, types, small functions, and tests; put rationale in commit messages and contracts in owning docs. Enforced by `scripts/comment-guard.sh`.
- **Commit nothing personal.** No home paths, machine names, captured payloads, or personal identities; use `~` or `<this machine>`. Enforced by `scripts/personal-guard.sh`.
- **Read structured state, never log sentences.** Branch only on published structured fields (`/instance`, `/instance.engine`, `/requests/<id>`, refusal `code`), not human log text (`docs/STATES.md`). Enforced by `scripts/log-text-guard.sh`.
- **No placeholders.** Omit unmeasured values rather than showing dashes, zeros, or empty rows.
- **Explain *why* in commit messages** and update owning docs in the same change when contracts change.

## Building & Cluster Safety

Build the full macOS app bundle with `make dmg` (pass `DS4_ENGINE=<path>` for an alternate engine checkout). Console suites require `cd tests && npm install` once in the main checkout; worktrees reuse it. Never install software onto another Mac by hand; updates travel only through [`docs/APP_BUNDLE.md`](docs/APP_BUNDLE.md). See [`SECURITY.md`](SECURITY.md) for the network trust model.
