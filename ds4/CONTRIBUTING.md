# Contributing to the Engine (`ds4/`)

Start with the top-level [`CONTRIBUTING.md`](../CONTRIBUTING.md) — it owns all
project-wide rules for Jucee (including app-first model runs, kernel quality
budgets, shared GPU layer rules, code comments, and commit citations) and always
takes precedence over standalone commands below.

This addendum covers `ds4/`-specific build targets, `ds4_test` sub-suites, and
quantization/debugging tools inherited from the engine codebase. Always place
temporary working files in a folder outside the repository (`<work-dir>/`),
never in `/tmp` (which macOS clears on reboot).

## Building & Running Engine Tests

Build the default Metal target and confirm the CPU reference target still
compiles:

```sh
make clean && make
make cpu
```

> **Note:** The CPU backend is a reference/debug build only — do not run large
> models on CPU on macOS, as very large mappings can trigger macOS kernel VM
> crashes.

Run the C test runner (`make test`, equivalent to `./ds4_test --all`) or narrow
checks during iteration:

```sh
./ds4_test --server             # HTTP parsing, chat rendering, streaming, tool calls, KV bookkeeping
./ds4_test --logprob-vectors    # token bytes & top-logprob parity against official continuation vectors
./ds4_test --long-context       # long-context fact recall (tests/long_context_story_prompt.txt)
./ds4_test --tool-call-quality  # DSML tool-call emission on fast and exact paths
./ds4_test --metal-kernels      # isolated Metal kernel numeric checks
```

Override default paths (the runner defaults to `ds4flash.gguf`):

```sh
DS4_TEST_MODEL=/path/to/model.gguf ./ds4_test --logprob-vectors
DS4_TEST_VECTOR_FILE=/path/to/official.vec ./ds4_test --logprob-vectors
DS4_TEST_LONG_PROMPT=/path/to/prompt.txt ./ds4_test --long-context
```

For targeted family/kernel targets (`make test-*`), distributed QA, and gate
procedures, see [`docs/TESTING.md`](docs/TESTING.md).

## Quality & Throughput Regression Policy

In Jucee, measure real models through the installed app (`POST /instance` on
`~/.jucee/port`): use Benchmark and `scripts/speed-gate.py` for speed, and
standalone Studio Benchmark + `scripts/quality-gate.py` for official quality
scores (see root [`CONTRIBUTING.md`](../CONTRIBUTING.md)).

A speed regression does not land unattended. If an important correctness fix
carries an unavoidable speed penalty, treat it as an explicit maintainer
decision rather than waiving it automatically.

## Legacy / Standalone Engine Tools

The standalone CLI tools below stay documented for offline GGUF quantization
work and engine-only debugging outside the Jucee app:

### Offline Quantization Scorer (`gguf-tools/quality-testing`)

Compare how much probability two GGUFs assign to official continuation
manifests (lower `avg_nll` is better; see `gguf-tools/quality-testing/README.md`):

```sh
make -C gguf-tools quality-score

gguf-tools/quality-testing/score_official OLD.gguf \
  gguf-tools/quality-testing/data/manifest.tsv <work-dir>/old.tsv 4096

gguf-tools/quality-testing/score_official NEW.gguf \
  gguf-tools/quality-testing/data/manifest.tsv <work-dir>/new.tsv 4096

python3 gguf-tools/quality-testing/compare_scores.py <work-dir>/old.tsv <work-dir>/new.tsv
```

### Standalone Speed Sweep (`ds4-bench`)

Reports instantaneous incremental prefill and greedy generation throughput across
context frontiers:

```sh
./ds4-bench \
  -m ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 \
  --ctx-max 65536 \
  --step-incr 2048 \
  --gen-tokens 128 \
  --csv <work-dir>/ds4-speed.csv

python3 speed-bench/plot_speed.py <work-dir>/ds4-speed.csv --title "Machine t/s"
```

### Session Tracing

When debugging a standalone engine session bug, capture a trace outside the
repository:

```sh
./ds4-server --trace <work-dir>/ds4-trace.txt ...
```
