# Scripts

The guards a commit passes on this machine and the checks a run is read with.
The checks read a launched run through the app and start nothing; HOST is the
address of a machine's supervisor (its port from `~/.jucee/port`), and its key
is the one the long-path gate uses.

## Guards

### `layer-guard.sh`

The shared GPU layer's guard (`CONTRIBUTING.md`, "A shared operation lives in the
shared GPU layer"). A kernel (`kernel_<family>_*`) or GPU call
(`ds4_gpu_<family>_*`) named for one family and called from another family's
folder, or from the engine's shared files (`ds4.c`, `ds4_metal.m`, `ds4/core/`):
it belongs in `ds4/core/` under
a core name. `layer-guard.baseline` lists the crossings allowed to stand; it
only shrinks, and it is empty.

    layer-guard.sh check      the staged tree against the baseline, then the definitions the commit adds
    layer-guard.sh baseline   write the baseline from the staged tree, refusing a line the old one lacks unless it is a crossing renamed in place (a file may gain lines only where it loses as many)
    layer-guard.sh install    put `check` on this machine's pre-commit hook

`check` fails (exit 1) on a crossing not in the baseline, reports a baseline
line that no longer exists (and `baseline` drops it), then runs
`layer_guard_defs.py`.

### `layer_guard_defs.py`

The two checks `layer-guard.sh` runs on the definitions a commit adds. The
shared layer came apart two ways the call check could not see: a family wrote an
operation the core already had under a name of its own, and a family's folder
took code that was any family's. So, for every Metal kernel (`kernel void
NAME(`) and every GPU call defined in a host file (`ds4_gpu_NAME(` with a body)
that the staged tree adds:

1. a duplicate is refused: a body that token for token (comments, spacing and
   its own name aside) matches a kernel or GPU call already in `ds4/core/` or in
   another family's folder;
2. a new one under `ds4/models/<family>/` -- a name the last commit defines
   nowhere -- is refused without a reason tag on one of the four lines above it:
   `layer: own: <the family's own math or format>` (V4's compressor or Engram,
   Qwen3.8's delta net, GLM-5.3's KDA, a family's KV-cache format) or `layer:
   faster than core: <measurement>`.

It prints each refusal and exits 1 if there is any. It reads the staged tree
(the index), as the commit will be.

### `citation-guard.sh`

A platform claim lands only with the page it came from (`CONTRIBUTING.md`, "Platform
behaviour is read, then measured, then coded"; a citation of a page nobody
opened landed on 2026-10-13, 9d8e162, and this check is why it cannot again).

    citation-guard.sh check MSGFILE                  the staged commit (the commit-msg hook)
    citation-guard.sh check-range MSGFILE BASE HEAD  a commit already made, as a landing checks each commit it picks
    citation-guard.sh install                        the commit-msg hook of this clone's git dir

A commit needs a `Source: KEY` line, KEY an entry of `docs/SOURCES.md` that
`source-quote.py` wrote after finding the quote on the fetched page, when it:

1. touches the GPU or transport code (`ds4_metal.m`, `ds4/core/*.metal` and
   `*.m`, `ds4/models/*/*.metal` and `ds4_metal_*.m`, `ds4_gpu*.h`,
   `ds4_tp.[ch]`, `ds4_peer_socket.h`), or
2. adds a call into the OS, the driver or the GPU command stream (sockets,
   routes, interfaces, RDMA verbs, IOKit, Mach, memory locking; the engine's
   copies, command-batch boundaries, gates and tapes), or
3. names a platform source in its message or in added code (the Metal or Apple
   documentation, the shading language specification, a technote, XNU, a man
   page).

A `Source: KEY` whose KEY is not an entry of `docs/SOURCES.md` is refused on any
commit, needed or not: a citation of a page nobody read is the fault this guard
exists for.

Cases 1 and 2 may say instead `Source: none - REASON` when nothing in the change
leans on platform behaviour (REASON four words at least, read by whoever
reviews it); case 3 always needs a KEY.

### `personal-guard.sh`

The pre-commit hook for `CONTRIBUTING.md`, "Nothing personal is committed". It refuses
a commit whose author or committer email (as `git var` reports it, counting
`-c user.email=` and the `GIT_AUTHOR_EMAIL` / `GIT_COMMITTER_EMAIL` variables) is
not `git config --global user.email`: sessions had passed `-c user.email=` with
another address, and 124 commits on main carried it before this check
(2026-10-14). It also refuses a staged file under `reference/`, an added line
carrying an absolute home path, and a staged file whose name carries one.
`install` copies the guard into the hook, so a later guard replaces the one
installed before it, and `layer-guard.sh install` and `comment-guard.sh install`
add their checks to it again after.

### `comment-guard.sh`

The pre-commit check for `CONTRIBUTING.md`, "Code comments". It refuses a commit
whose added or changed lines carry a comment that is none of the kinds that
section keeps: a shebang, a compiler or linter directive, a `layer:` tag, a
header the script prints as its own help, a licence notice or attribution, a
generator's text, vendored code. A changed line counts as added, so a comment
left on a line the commit touches is refused with it.

    comment-guard.sh check             the staged commit (the pre-commit hook)
    comment-guard.sh range BASE HEAD   what HEAD adds over BASE
    comment-guard.sh tree              every comment in the index the rule does not keep
    comment-guard.sh install           put `check` on this machine's pre-commit hook, after personal-guard.sh

`comment_guard.py` reads each language with a scanner of its own, so text that
only looks like a comment passes: Python through its tokenizer (its docstrings
count, but not a module's when the script prints `__doc__`), shell with its
quotes, expansions and heredocs, JavaScript with its template strings and
regular expressions, Swift with its interpolations and raw strings. A heredoc
that writes a script (its body opens with `#!`, or it feeds `python3` or `sh`)
and the code given to `python3 -c` are read as that script, because most of the
tree's test stubs are written that way. On 2026-11-01 it refused the undoing
of 9f9d2e2, the cleanup that removed the tree's comments, with 14,550 of them,
and passed the 30 commits on main after it.

### `doc-lint.py`

    python3 scripts/doc-lint.py

Checks the rule and contributor documents (`CONTRIBUTING.md`,
`ds4/AGENT.md`, `ds4/CONTRIBUTING.md`, `ds4/docs/TESTING.md`, `scripts/README.md`)
for broken backticked repository paths, desk-local or `/tmp/` leaks in public
docs, duplicated `scripts/gate_reach.py` `SHAPES_ENGINE` allowlists, and
`:47291` port parity in `.claude/settings.json`. Exits non-zero on any drift.

### `gpu-test-guard.sh`

Prints why this machine's GPU is not free for a test, or nothing when it is;
`ds4/Makefile` runs it before any test target. A kernel test runs on the GPU
outside the app, so the supervisor never sees it and has nothing to refuse. On
2026-10-20 one ran on the MacBook Pro while the operator's benchmark held a 115
GiB pipeline stage there: the test's 8.8 GB took what the memory guard had left
macOS, the machine went to swap, and the benchmark stalled in its warm-up. A
test now asks this machine's supervisor first and does not start while a model
is loaded. `DS4_TEST_ALLOW_BUSY=1` runs it anyway, for someone who has decided
to share the GPU.

## Checks

### `quality-gate.py`

The quality gate is required for changes to production kernel implementations,
their host dispatch and selection, and shared numerical source. It reads
kernel and dispatch source in `ds4/core/`, family-specific source in
`ds4/models/`, shared engine translation units and headers that also contain
kernel code, `ds4/Makefile`'s production kernel compiler flags and recipes,
and the kernel compiler flags `launcher/Makefile` hands to the engine build,
because those override the engine's own in every app the launcher builds,
local installs and releases alike. A `launcher/Makefile` whose engine build
the gate cannot read counts as a kernel change on every edit.
The gate excludes nonrelease family directories (`dsv4`, `qwen35`, `ergo`) whether
touched directly or found through shared changes. Mixed changes still need
scores for every other affected family, including new families with pinned
controls. A kernel change with no determinable quality family reach is refused.
Packaging, supervisor/Benchmark, test-only, speculative-window controller
(`ds4_core_spec.c`), and drafter-only (`core_dflash.*`, `ds4_core_dflash.*`,
`core_dspark_draft.metal`, `ds4_core_dspark.m`) changes do not alter
`score_continuation` target NLL and do not trigger the gate. Long-path and
speed coverage is decided separately.

The gate reads saved Benchmarks; it does not install a build, start a model,
or run a Benchmark. Before a kernel experiment, use Benchmark on the Studio
alone, on the unchanged build: select the model, one session, the whole
official **score** set for its architecture, and no performance tests. Keep
that run's ID. A multiple-choice score, a speed result and a long-path
reference cannot seed the gate. Benchmark arms and the speed gate preflight
the installed kernel changes for the models they measure. Explicit `DS4_`
environment overrides, extra engine arguments, and tensor kernel split
settings in arms are treated as potential kernel experiments, as are `DS4_`
overrides in `--env` speed traces. Routine non-kernel measurements do not need
a quality baseline.

```
python3 scripts/quality-gate.py record MODEL BENCHMARK_ID
python3 scripts/quality-gate.py baseline MODEL --build BASE_SHA
python3 scripts/quality-gate.py arms BRANCH OUT_DIR [--model ID | --changed-since REF]
python3 scripts/quality-gate.py check BRANCH
```

`arms` writes anchor-matched `jw.py arms` launch JSONs for the affected families
(or only the families with kernel changes since `REF` when `--changed-since REF`
is passed, letting unchanged families keep their standing exact Benchmarks).
`record` verifies the completed reference against its clean Git build and
the case list in that build. It keeps the first accepted score as the anchor;
it is not a way to waive a failed comparison or reset the anchor. For a new
family not yet on main, the operator can pin its reviewed, pre-optimization
build with `refs/tags/quality-base/MODEL`. Unrelated accepted changes after
the pin's first-parent fork do not invalidate that build; an applicable
kernel change does. The control and subsequent candidate must be distinct.
A family without an official set must supply one before it can pass.

Collect the candidate score with the same model, context, settings and
official set. `check` compares the individual token log probabilities; it
does not accept a matching aggregate over different cases. Use `--mode budget`
only for a reviewed change intended to alter output. The comparison reports
the paired change and its uncertainty against both the previous score and
the immutable anchor. A missing or inconclusive result is a refusal.
The landing message defaults to `Quality: exact`; `Quality: budget` needs a
reviewed tip and a score for each output-changing revision. To name a saved
candidate outside the Benchmark history listing, use `Quality-Benchmark: ID`.
Only a successful landing advances the previous score. The original anchor
does not move.

### `defaults-check.py`

    defaults-check.py HOST...

Every registered model on each machine against the shipped defaults
(`supervisor/defaults.tsv`, the authority for every default and drafter row):
the settings whose `entry` column says what an entry holds as shipped -- the
speculative prefill off, no batched sessions, no extra arguments or engine
variables, no streaming or warm weights, no fixed depth, chunk or threads; the
rows an entry must hold set -- its context, and for a family that ships a
vision encoder the encoder's file; and the drafter rows for each family and
launch mode, naming each external drafter file where required (for example
DFly2, DFlash 2 or DSpark). It prints each entry that
disagrees and exits 1; it only reads. A test run's restore step that writes a
value instead of putting back what it read shows here (V4.1's dspark = false,
10-26 to 10-27). No gate runs it: an entry's settings are whoever owns the
machine's to change, so a difference says nothing about the build being landed.
A gate fails only when what it changed itself did not come back.
