# QA Before Releases

This is the release gate for DwarfStar.  Run it before tagging or pushing a
release build.  The goal is not to prove every code path exhaustively; it is to
exercise the paths that have historically regressed: Metal graph inference,
SSD streaming, distributed execution, disk KV cache, server APIs, and the
agent TUI/tool state machine. The engine runs on Apple Silicon only; the CUDA
and ROCm backends and their release gates were removed.

Keep this file procedural: commands, pass/fail criteria, safety constraints and
reproducible reference measurements. Put per-run results, failed experiments,
retries and investigation notes in a separate QA report, not here.

Do not run multiple huge model processes at the same time. Record the commit,
hardware, GGUF checksum, prompt, context size and non-default flags for every
manual run. Report skipped checks and unresolved failures explicitly.

Release test machines: the pair this project runs on, a Mac Studio (M5 Ultra)
and a MacBook Pro (M5 Max), joined by Thunderbolt 5 cables and by the LAN. A
model run for this gate is a launch through the installed app's supervisor
(`POST /instance` on its port, `~/.jucee/port`) and requests through its chat API, on one
machine or across both (the repository's `CONTRIBUTING.md`, "Every model runs
through the app"). Where a step below starts `ds4`, `ds4-server` or
`ds4-bench` with flags, those flags are the model's settings in the app's
registry and the prompt is a chat request; the `make test-*` targets are the
exception those rules allow. The machines are shared: check each one's
`/instance` and free memory right before a launch, and stop only what you
started.

## 1. Repository And Build Sanity

- Start from a clean tree except intentional release notes:
  `git status --short`.
- After fetching a bundle, rewriting commits, or resetting a remote test tree,
  force a clean build. Do not trust incremental `make`: restored source mtimes
  can be older than a stale executable. Record the tested binary's commit or
  verify it was rebuilt from the selected tree before running remote QA.
- Build the normal local target:
  `make clean && make`.
- Build CPU-only binaries as a compile check only:
  `make clean && make cpu`.
- Treat compiler warnings as build failures. Save each release and test build's
  complete output and require no `warning:` lines. Fix the
  source when possible; use a narrow target-specific suppression only when a
  test deliberately compiles a partial translation unit.
- Repeat the warning-free build gate on the release hardware:
  `make clean && make`.
- Run whitespace checks before committing:
  `git diff --check`.
- Confirm `./ds4 --help`, `./ds4-server --help`, and `./ds4-agent --help` render
  cleanly, with readable section colors and no broken wrapping.

## 2. Core Regression Tests

- Run the default suite:
  `make test`.
- Run `tests/test_cli_options.sh` explicitly after changing executable option
  parsing. An `unknown option` response from a binary that advertises the flag
  is a release blocker, and so is a binary that advertises or accepts a
  backend this build does not run.
- Run the vector checks explicitly after any tokenizer, template, KV, kernel,
  quantization, or prompt-rendering change:
  `DS4_TEST_MODEL=/path/to/0731.gguf
  DS4_TEST_VECTOR_FILE=tests/test-vectors/flash-0731/official.vec
  ./ds4_test --logprob-vectors`
  and
  `DS4_TEST_MODEL=/path/to/0731.gguf
  DS4_TEST_LOCAL_GOLDEN_FILE=tests/test-vectors/flash-0731/local-golden.vec
  ./ds4_test --local-golden-vectors`.
- Run server tests when HTTP, SSE, prompt rendering, cache policy, or tool-call
  replay changed:
  `./ds4_test --server`.
- Run `./ds4-eval --self-test-extractors`.
- On Metal, run `make test-metal-command-memory` after command-buffer or copy
  changes. With API validation enabled, repeated compute/copy/flush batches
  must preserve their output and keep the CPU heap bounded after warmup.
  The target also checks row, session, speculative and large-prefill TP gates
  with ordered loopback exchanges; physical RDMA remains a separate test.
  Long model runs must not accumulate temporary driver objects per token;
  fixed KV and expert-cache budgets alone do not rule out this growth.

### Critical Input And Server Regression Pass

Run these checks after changing parsers, server generation, model loading,
distributed snapshots, caches, DSpark, or build rules. Keep the item
numbers in the QA report so omissions are visible.

1. Send malformed OpenAI, Responses, and Anthropic requests with repeated
   owned string or array fields under ASan. Each request must fail cleanly and
   a following valid request must still work. Run `./ds4_test --server` too.
2. Replay at least 4,096 assistant/tool-result pairs through the Responses and
   Anthropic validators. Validation must remain linear-time and preserve the
   same accepted and rejected histories as a short replay.
3. Feed a distributed worker a snapshot header whose declared lengths exceed
   the configured and protocol limits. It must reject the header before a
   large allocation or payload read, without growing RSS materially.
4. Run malformed safetensors and GGUF fixtures through the loader and
   `gguf-tools/deepseek4-quantize` under ASan and UBSan. Truncated files,
   impossible dimensions, and overflowing tensor sizes must be rejected.
5. With a checkpoint-matched DSpark drafter, compare temperature-zero output
   against a no-drafter run for 400 and 800 generated tokens. Record the first
   output difference, acceptance, direct commits, replay fallbacks, and decode
   speed. Byte identity is not required: DSpark commits the batched verifier
   state, whose floating-point operation order differs from one-token decode.
   Verifier errors, invalid text, or a material continuation-quality regression
   remain release blockers. Use `--dspark-strict` for the target-only control.
6. Exercise unterminated and twice-closed reasoning in streaming and
   non-streaming OpenAI, Responses, and Anthropic requests, with and without
   tools. Reasoning must never leak into answer content.
7. Force a conversation past the in-memory KV threshold, restore the same disk
   checkpoint twice, and confirm the checkpoint file remains present after
   both successful loads. Corrupt checkpoints must still be rejected.
8. Run `make dspark-verify-depth` with matching 0731 target and drafter files.
    Strict capture must skip layers without a compressor and compare every
    captured compressor layer. Repeat with the matching Vision Exp pair.
    The test also verifies a six-token seed-plus-draft block and restores each
    retained prefix, comparing compressor and index-cache row counts against
    ordinary decode. Short output comparisons alone can miss stale frontiers.
9. Send the same long GLM 5.2 prompt twice to one server session. The second
    request must report `cache_source: memory-rewind`, reuse through one token
    before the prompt boundary, and produce the same greedy output as a fresh
    session.
10. Run `./ds4_test --think-tool-recovery`, then repeat through all three HTTP
    APIs. A complete tool block inside unclosed reasoning must be recovered
    once, preceding prose must remain reasoning, and no synthetic continuation
    may be generated.
11. Run `./ds4_agent_test` under ASan with agent-cache strings whose declared
    lengths exceed the remaining file. Loading must fail without allocating
    the declared size, and a valid cache must still load.
12. Run the server parser tests under UBSan with `NaN`, positive infinity, and
    negative infinity where integer JSON fields are expected. Conversion must
    be defined and clamped, with no sanitizer report.

## 3. Official Continuation Quality Gates

These tests are release-blocking after tokenizer, template, KV-cache, attention,
MoE routing, quantization, logit, or model-graph changes.  They are
teacher-forced continuation checks against hosted-model output and API
top-logprob slices, so do not replace them with one sampled chat answer.

- Build the scorer:
  `make -C gguf-tools quality-score`.
- Run `make test-quality-api` and
  `python3 tests/test_glm_reference_render.py` after scorer or fixture changes.
- Match every Flash GGUF to the fixture captured from the same checkpoint.
  The current release checkpoint is 0731 and uses
  `tests/test-vectors/flash-0731/`; the older undated GGUF uses the preserved
  `tests/test-vectors/flash-pre-0731/` fixture. Never report a cross-checkpoint
  failure as a quality regression. New checkpoints require a new
  `flash-CHECKPOINT/` directory before release QA; do not replace an older
  fixture. Checkpoint-labelled GGUFs such as `-0731` must use the fixture with
  the same label.
- Run the tracked DeepSeek V4 Flash 0731 smoke vectors:
  `DS4_TEST_MODEL=/path/to/0731.gguf
  DS4_TEST_VECTOR_FILE=tests/test-vectors/flash-0731/official.vec
  ./ds4_test --logprob-vectors`.
  This covers short prompts and long-prompt attention cases. The runner defaults
  to this fixture, but release logs should keep the path explicit.
- Run the 100-case DeepSeek V4 Flash fixture for every released Flash GGUF:
  `gguf-tools/quality-testing/score_official /path/to/deepseek-v4-flash.gguf gguf-tools/quality-testing/data/flash/manifest.tsv /tmp/flash.tsv 4096`.
  This manifest is also for the 0731 checkpoint. A later checkpoint needs a
  separately named 100-case fixture and must not be scored against this one.
- Treat the native MXFP4 Flash GGUF as a separate release artifact. Run the
  same 100-case fixture resident and with SSD streaming, and compare the two.
- Run the 100-case GLM 5.2 OpenRouter fixture for every released GLM GGUF:
  `gguf-tools/quality-testing/score_official models/GLM-5.2-UD-Q4_K_XL.gguf gguf-tools/quality-testing/data/glm52-openrouter-100/manifest.tsv /tmp/glm52-q4.tsv 4096`.
  The Q4 XL reference band, recorded 2026-07-18: first-token match `95/100`,
  API top-1 agreement about `0.942`, and API pair-order agreement about `0.880`.
- Run the 100-case GLM 5.3 Flash fixture separately for both release artifacts:
  `gguf-tools/quality-testing/score_official /path/to/GLM-5.3-Flash-Q2.gguf gguf-tools/quality-testing/data/glm53-flash-openrouter-zai-fp8-100/manifest.tsv /tmp/glm53-q2.tsv 4096`
  and repeat with `GLM-5.3-Flash-Q4_K.gguf`. The Q2 reference, recorded
  2026-08-28, was average NLL `0.458030488`, first-token match `89/100`, and
  average greedy prefix `7.37`; Q4 was `0.299917952`, `90/100`, and `9.66`. The
  fixtures are GLM-5.3 Z.AI FP8 continuations and must not be replaced by GLM 5.2 fixtures.
  For the Q4 layout with Q8 KDA projections, embedding, and output head,
  the M3 Ultra reference, recorded 2026-08-30, was `0.300804038`, `90/100`,
  and `9.48`.
- For GLM 5.3 attention changes, also run the eight long Z.AI FP8 cases.
  First run `python3 gguf-tools/quality-testing/render_glm_references.py
  gguf-tools/quality-testing/data/glm53-flash-openrouter-zai-fp8-long`, then
  score its `manifest-rendered.tsv` at context 8192 with `--rendered-prompt`.
  This preserves the official low-effort template and returned reasoning
  before scoring the answer. Every prompt crosses the 2,051-token boundary.
  Compare the default path against the scalar control on the same fixture.
  Z.AI supplies no output logprobs; do not report zero logprob-error columns
  as API parity. The 100-case reference numbers above use a no-thinking
  prefix and are not directly comparable to rendered-prefix scores.
- Run the GLM 5.2 fixture for reduced-precision GLM 5.2 release files. The Q2
  routed reference (recorded 2026-07-18) is lower quality but should stay near
  first-token match `92/100`, API top-1 agreement about `0.890`, and API pair-order agreement
  about `0.800` unless the quantization changed deliberately.
- Match every PRO GGUF to its checkpoint. The June preview uses
  `gguf-tools/quality-testing/data/pro/manifest.tsv`; the August 0813 release
  uses `gguf-tools/quality-testing/data/pro-0813/manifest.tsv`. Never interpret
  a cross-checkpoint score as a quantization result.
- Run the 100-case DeepSeek V4 PRO 0813 fixture for the new release GGUF:
  `gguf-tools/quality-testing/score_official /path/to/deepseek-v4-pro-0813.gguf gguf-tools/quality-testing/data/pro-0813/manifest.tsv /tmp/pro-0813.tsv 4096 --ssd-streaming`.
- For SSD streaming, run the same official-continuation scorer once with full
  residency and once with `--ssd-streaming` for the release model.  The summary
  and API agreement should stay in the same quality band.
- Compare any candidate against the previous release or last-known-good output:
  `python3 gguf-tools/quality-testing/compare_scores.py /tmp/old.tsv /tmp/new.tsv`.
  Treat a large first-token-match drop, a clear NLL regression, or a material
  API top-1/pair-order regression as a blocker unless the release notes call out
  an intentional quality tradeoff.
- Keep the raw `summary` and `api_summary` lines in the release notes or QA log.
  Do not use stale manifests from `misc/` as release evidence.

## 4. Metal Flash Path

Use the normal Flash GGUF that 128 GB users run.

- One-shot CLI:
  `./ds4 -m ds4flash.gguf --ctx 32768 --nothink -p "Explain C pointers in one paragraph."`
- Thinking and max-thinking prompts:
  run one short coding prompt with default thinking and one with max thinking.
- Long-context recall:
  run the long name/number or archive recall test used for catching attention
  and MoE routing drift.
- Logprob sanity:
  `./ds4 --nothink --temp 0 --dump-logprobs /tmp/ds4-logprobs.json --logprobs-top-k 20 -p "..."`
  and inspect that the continuation is sane.
- Speed sanity:
  run `ds4-bench` with `speed-bench/promessi_sposi.txt` and compare prefill,
  generation speed, and KV bytes with the last known good numbers for the same
  machine.
- For native MXFP4 changes, run `make mxfp4-dot-test test-mxfp4-metal`, then a
  short greedy prompt and the section 3 continuation fixture with the MXFP4
  GGUF. The synthetic fused-MoE test and full-model quality gate must both pass.

### DSpark / DeepSpec Runtime

DSpark is opt-in, but it mutates the verifier, target-hidden capture, support
model loading, and scheduler paths.  Run these whenever DSpark support,
speculative verification, confidence/scheduler policy, target hidden capture,
tiny routed-MoE verifier kernels, or shared `--mtp-model` support-model code changes:

Use the 0731 DSpark support GGUF only with a Flash 0731 target. A support model
from another checkpoint can have plausible acceptance statistics while
producing a different greedy continuation.

Normal DSpark runs commit accepted target-verifier state directly. The batched
verifier and one-token decode use the same graph with different floating-point
operation order, so `output_match=0` against the baseline is diagnostic rather
than a failure. `--dspark-strict` remains the byte-identical target-only mode.

- Default greedy acceptance fixture:
  `DS4_DSPARK_MODEL=gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf DS4_DSPARK_SUPPORT=gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf make dspark-acceptance`.
- 64-token guardrail:
  `DS4_DSPARK_FIXTURE_TOKENS=64 DS4_DSPARK_MODEL=gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf DS4_DSPARK_SUPPORT=gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf make dspark-acceptance`.
- Opportunistic sampled acceptance fixture:
  `DS4_DSPARK_FIXTURE_TEMPERATURE=1 DS4_DSPARK_FIXTURE_TOP_P=0.95 DS4_DSPARK_FIXTURE_MIN_P=0.05 DS4_DSPARK_FIXTURE_SEED=12345 DS4_DSPARK_FIXTURE_TOKENS=32 DS4_DSPARK_MODEL=gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf DS4_DSPARK_SUPPORT=gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf make dspark-acceptance`.
  Require proposals, a direct commit, and zero errors. Output identity with the
  baseline is not expected: normally evaluated boundary tokens are sampled,
  while verified DFlash/target greedy matches are committed without sampling.
- Exact sampled acceptance fixture:
  repeat the command above with `DS4_DSPARK_FIXTURE_EXACT_SAMPLING=1`.
  This mode must preserve the requested target distribution. Seeded output
  identity is not expected because speculative accept/reject decisions consume
  additional random numbers.
- `make test` includes a 100,000-draw distribution check for general `p/q`
  correction and for the point-mass DFlash proposal used at runtime. Both
  histograms must remain within the stated tolerance of the target
  distribution.
- Fixed-block direct partial commit:
  `DS4_DSPARK_FIXTURE_CONFIDENCE=0 DS4_DSPARK_FIXTURE_TOKENS=8 DS4_DSPARK_FIXTURE_REQUIRE_PARTIAL=1 DS4_DSPARK_MODEL=gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf DS4_DSPARK_SUPPORT=gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf make dspark-acceptance`.
- DSpark verifier invariant smoke:
  `DS4_TEST_MODEL=gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf DS4_DSPARK_SUPPORT=gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf make dspark-verify-depth`.
- If shared support-model or verifier structures changed, also run legacy MTP:
  `make mtp-verify-depth` with `DS4_TEST_MTP` set to a one-stage MTP support
  GGUF, or confirm the target skips only because the optional file is missing.
- Record `c_add` `accepted_draft`, `direct_full`, `direct_partial`,
  `replay_fallbacks`, `errors=0`, `verify_layer`, `net_saved`, and
  `output_match` for both 32-token and 64-token runs. At least one direct commit
  must occur. A faster run with lower proposal quality is a regression unless
  it was an intentional scheduler change.
- If verifier MoE kernels changed, run one diagnostic `c_add` profile with
  `DS4_DSPARK_VERIFY_SELECTED_PROFILE=1` or the Metal MoE stage profiler and
  record the selected-expert footprint or stage timing in the DSpark log.
- On Metal, benchmark predictable code and deliberately unpredictable prose at
  temperature 1. Compare ordinary, opportunistic and exact-sampled decoding;
  inspect output quality and acceptance as well as throughput. Low acceptance
  can make speculation slower than ordinary decode.

### Session Microbatching And Metal TP

Run these gates whenever session scheduling, batched decode, mixed
prefill/decode, QKV projection, shared or routed experts, tensor parallelism,
or backend fallback selection changes.

- On a single Metal machine, run the full-vocabulary exact-logit oracle with
  2, 4, 8, and 16 sessions:
  `DS4_TEST_MODEL=/path/to/ds4flash.gguf DS4_TEST_SESSION_COUNT=N make test-metal-session-batch`.
  A resident run whose attention, shared expert and head are Q8_0 must report
  `native_v4_rows=1` (`DS4_METAL_SESSION_BATCH_LOG=1`) at every tested count;
  the 16-session run takes its rows in steps of eight.
- Repeat the four-session oracle with `DS4_METAL_V4_BATCH_ROWS=0`: the
  sessions take turns and must remain bit-exact.
- The oracle must cover reversed row ordering, at least six decode steps, and a
  mixed prefill/decode call. Any nonzero differing-logit count is a blocker
  unless the model-specific section below declares a measured full-logit
  tolerance; argmax-only agreement is insufficient. When
  `DS4_TEST_LIVE_CONTROLS=1` is used, its interleaved serial evaluations are a
  correctness stress and must remain excluded from the reported batch timing.
- Benchmark 1, 2, 4, 8, and 16 simultaneous resident sessions on the same host
  and model. Record model-step latency and aggregate decode tokens/second, not
  only request completion speed. The current Metal path batches QKV and part of
  the shared expert, but still runs attention, routed experts, shared down, and
  the output head per session. Treat flat aggregate scaling as unfinished
  implementation work, not evidence that Metal cannot benefit from batching.
- Before physical Metal TP, check both hosts against the link and memory setup
  in [the distributed guide](docs/DISTRIBUTED.md). Reboots can reset
  member-interface IPv4 aliases and `iogpu.wired_limit_mb`. An active port is not
  enough, and a shard above the effective GPU residency limit may page heavily.
  Preserve OS headroom; do not bypass the memory guard to make a test fit.
  Match explicit `--prefill-chunk` overrides on both ranks. A different chunk
  schedule can fail during prefill synchronization rather than at the handshake.
  The batch oracle needs extra sessions for mixed prefill and serial controls.
  Use an admitted context for its short-prompt checks, then test long contexts
  separately rather than skipping the mixed checks.
- On the pair, run the same oracle in physical TP mode
  over explicit `tcp` and `rdma` transports. Set `DS4_TEST_TP_MODE=leader` on
  the leader and `DS4_TEST_TP_MODE=worker DS4_TEST_TP_LEADER_HOST=HOST` on the
  worker, with a unique `DS4_TEST_TP_PORT`. Run at least 2 and 4 sessions and
  preserve both logs. GLM 5.3 uses native row batching through token 2051 in TP
  too; its model-specific tolerance applies. Other unsupported TP shapes must
  select their established ordered fallback.
- World > 2 TP (W > 2) runs over the mesh ([the distributed guide](docs/DISTRIBUTED.md)):
  every rank links to every other, a gate is one all-to-all exchange and the
  same rank-ordered add on every rank, and the vocab-split logits head uses
  `vocab/world` slices with the remainder on the last rank
  (`ds4_tp_leader_recv_logits_slices` takes a `last_slice` size). The star it
  replaced is gone with its code (protocol 49). Some fusions and fast paths
  still test `tp_world == 2` and take the generic encode at W > 2 (V4's
  `hc_expand` fusion, `metal_graph_hc_expand_fusion_eligible`, among them): a
  gap there costs speed, not correctness. The coordinator's drafting suspends
  expert sharding and restores the world it saved, so DSpark drafts at any
  world size.
- The app finds each link's Thunderbolt route itself, and the link-local
  addresses change when a Mac restarts, so no step pins one. Before testing,
  require `rdma_ctl status` to report `enabled` on every machine and
  `ibv_devinfo -v` to show `PORT_ACTIVE` on each cable's device. A working
  Thunderbolt ping alone is not RDMA evidence; the engine's own line is
  (`connected, transport=rdma`).
- **W > 2 through the app.** Launch the world from the console, or with a
  launch body naming every rank; the supervisors start the workers, and the
  hello refuses a rank whose build or settings differ. Acceptance on each
  rank's log: the bind line (`tensor parallelism bound: rank R of W, ...
  transport`) and the `ds4-tp: mesh:` line counting its links (`N rdma, M
  tcp`), every link between two machines RDMA and every link between two
  ranks on one Mac TCP. Then require (a) the ranks to agree under
  `--debug-hash`, (b) the long-path gate (the repository's
  `scripts/long-path-gate.py`) within its tolerance, (c) decode and prefill
  speeds written beside the pair's and the fastest machine's alone. If a run
  hangs, keep every rank's log: each rank that times out names its link to
  the rank that stopped answering. `DS4_TP_GATE_TIMEOUT_MS` is the diagnostic
  override for narrowing a stall, not a setting for normal inference.
- **Three ranks on two Macs.** A launch body that names a machine twice
  seats a second rank beside the first on it (the console offers one rank a
  machine; this is a way to test a larger world on fewer Macs). The two ranks
  on one Mac link over TCP (`link to rank N: tcp (both ranks on this machine;
  RDMA between two processes on one Mac is unproven)`), share its GPU (event
  gates, no keep-alive), and each links to the other Mac over RDMA. Run the
  W > 2 acceptance above on this world.
- Kill the TP worker during one batch with `DS4_TEST_TP_DISCONNECT=1` on the
  leader. The operation must fail cleanly, invalidate every affected session,
  and return control without hanging. When remote control latency exceeds the
  default one-second marker window, set
  `DS4_TEST_TP_DISCONNECT_DELAY_MS=10000` and signal the worker as soon as
  `TP_DISCONNECT_READY` appears. Repeat over TCP and RDMA by sending `SIGSTOP`
  to the exact worker PID at that marker, then resume it after the leader
  returns. Startup must report the default `gate-timeout=750ms`; both paused
  runs must fail the gate and invalidate all affected sessions without a Metal
  GPU watchdog error. Before accepting that deadline, run one normal
  GLM-5.3 batch over each transport and one GLM-5.2 IQ2 RDMA prompt using the
  larger shard. `DS4_TP_GATE_TIMEOUT_MS` is a diagnostic override, not
  a setting required for normal inference.
- Set `DS4_TEST_TP_IDENTITY_MISMATCH=1` on the test leader once and require both
  ranks to reject the hello before inference. Also reflect a leader hello from
  a test peer without changing its role; the leader must reject two peers that
  both claim the coordinator rank. Separately point a worker at an unused port
  with `DS4_TP_TIMEOUT_SEC=1`; it must return a connection error rather than
  retrying indefinitely.
- Verify unsupported combinations explicitly. GLM 5.2, GLM 5.3 after the
  2,051-token dense-attention limit, DSpark support models, quality/reference modes,
  and CPU-router modes must use their established exact fallback or reject the
  combination before evaluation. GLM 5.3 below the boundary, including
  directional steering, and supported SSD-streaming configurations have native
  batching and must pass their model-specific oracle instead of being forced
  off.

## 5. Metal PRO Path

PRO support is experimental, but release builds must not break it silently.

- If a PRO-capable machine is available, run a short PRO q2 prompt and verify
  the correct template, thinking behavior, and endpoint aliases.
- For PRO Q4 distributed builds, test only on the intended high-memory machines.
- If PRO cannot be run locally, at least build all binaries and review changes
  touching model shape, tensor lookup, routed expert mapping, template logic,
  and KV payload compatibility.

## 6. GLM 5.2 And GLM 5.3

GLM has a different template, model shape, MTP block, attention layout,
tensor-parallel gate width, and streaming policy. Flash or PRO success does not
substitute for this matrix.

- On a 512 GB Metal machine, run short greedy prompts with both the Q4 XL and
  reduced-precision Q2 release GGUFs. Cover thinking and no-thinking templates,
  and verify the server reports the GLM model family rather than a DeepSeek
  alias internally.
- Run the OpenRouter smoke vectors explicitly:
  `DS4_TEST_MODEL=/path/to/glm.gguf
  DS4_TEST_VECTOR_FILE=tests/test-vectors/glm-openrouter/official.vec
  ./ds4_test --logprob-vectors`.
  Preserve the report as a diagnostic. The hosted vectors include very
  low-probability top-20 tails whose membership is not stable after GLM routed
  expert quantization, so an individual `official top token missing locally`
  assertion is not by itself a release blocker. Selected-token mismatches must
  remain consistent with the model's 100-case first-token band, and the
  section 3 scorer is the release gate for aggregate GLM quality.
- Run the 100-case Q4 XL and Q2 official fixtures from section 3 and preserve
  both `summary` and `api_summary` lines. Compare against the documented Q4 and
  Q2 reference bands independently.
- Run `tests/glm_long_context_smoke.sh` with the release-advertised context on
  the 512 GB Metal host. The generated continuation must begin with `>` and
  contain none of the known token-corruption markers.
- Exercise integrated GLM MTP with `--mtp-timing` on a deterministic
  prompt. Compare the greedy text to
  a non-MTP run, require clean speculative cycles, and record acceptance and
  timing. Also run once with MTP disabled to prove ordinary decode remains the
  default.
- Run the Metal session oracle with 2 and 4 GLM 5.2 sessions. It must report
  `family=glm native_v4_rows=0` and remain exact, including mixed
  prefill/decode; the DeepSeek-only row-grid kernels must not activate.
- Run resident and SSD-streaming GLM Q2 prompts with the same greedy input.
  Compare first token and top-logprob sanity, and record the selected full-layer
  prefix and dynamic expert-cache budget.
- Run physical two-machine GLM TP over TCP and RDMA with short and long prompts.
  Record prefill/decode speed, transport, rank residency, and clean shutdown.
  A failed world must refuse every later command, gate and verify window
  without touching its sockets or queues (`tests/test_tp_commands`, which
  covers world 2 and a failed extra link at world 3); recovery is a new
  connection, never a replay on the failed one. Stop one worker mid-decode
  and check the leader's next request fails at once instead of exchanging
  with the dead link.
  The long prompt must cross the 2,048-token indexed-attention boundary. After
  changes to split attention, score at least 100 teacher-forced tokens beyond
  that boundary against the unsplit reference and run the 100-case Q2 fixture
  once through physical TP, preserving its `summary` and `api_summary` lines.
  Repeat one run with `--tensor-parallel-token-prefill` as the exact-arithmetic
  diagnostic. Test both Q2 and Q4 routed-expert files whose types have
  ownership-aware GLM TP kernels. Each rank must map only its owned experts and
  match the accepted single-host graph. A routed type without ownership-aware
  kernels must still reject clearly before evaluation rather than loading a
  partial split or hanging.
  The released GLM 5.2 IQ2_XXS file keeps `indexer.proj.weight` in FP32. Its
  loader and Metal graph must accept that established layout; GLM 5.3 may use
  its quantized or BF16 indexer projection instead.
- Through `ds4-server`, exercise OpenAI chat, Responses, and Anthropic requests
  against GLM, including thinking and SSE. DeepSeek compatibility endpoint
  aliases may resolve to the loaded model, but rendered prompts and generated
  text must use the GLM template.
- Compare a non-tool prompt and a complete assistant tool-call/tool-result
  transition against the model's `chat_template.jinja` byte for byte. Include
  reasoning effort, a client system message, a function description and JSON
  schema, assistant reasoning, and an observation. Token-count agreement alone
  is insufficient. The fixed one-tool fixture is 901 bytes with SHA-256
  `f1718f3ebb1c41532bcd5eedd9ebd5c84ae930b018e31962d8743efdbc5affc3`.
  Run `./ds4_test --server` as the model-free regression for the same exact
  schema instructions and transition delimiters.

### GLM 5.3 Flash

GLM 5.3 adds mHC, recurrent KDA, a pool-4 DSA indexer, and a different MTP
block. A GLM 5.2 pass does not cover these paths.

- Run the section 3 GLM 5.3 Q2 and Q4 100-case fixtures before and after any
  graph, quantization, attention, KDA, mHC, TP, or cache change.
- Decode speed on Metal is gated on greedy identity:
  `tests/glm_decode_identity_bench.sh /path/to/GLM-5.3-Flash-Q2.gguf 256 2`
  runs the default build against every rollback toggle of the decode-speed
  kernels (paired KDA q/k, fused small KDA projections, one-simdgroup small-K
  Q8_0, the spread expert sum, fused HC split+norm and norm+mix, fused DSA
  q_a/kv_a, the concurrent shared/routed FFN), alternating A B B A, and fails
  on any differing output hash. Measured on the M5 Max 128 GB, 2026-10-09, 8192
  context, the C queue prompt in `tests/`, 256 tokens: control 36.2 t/s,
  default 39-40 t/s, identical text on every run. DFlash 2 drafting is gated
  the same way, plain decode as the control:
  `DS4_BENCH_DEFAULT_ARGS="--dflash --mtp-model GLM-5.3-Flash-DFly2-Q4_K.gguf"
  DS4_BENCH_CONTROL=" " tests/glm_decode_identity_bench.sh model.gguf 256 1`
  (measured 2026-10-09: M5 Ultra Q4_K-AttnQ8 52.2 -> 72 t/s, M5 Max Q2
  41.5 -> 46 t/s, hash identical). Run it again with a
  DeepSeek file and `DS4_BENCH_CONTROL="DS4_METAL_DISABLE_Q8_MV_SMALL_K=1
  DS4_METAL_MOE_SUM_ONE_TG=1"`: those two toggles are the shared kernels.
- Build and run the focused primitive test:
  `make tests/test_glm53_kda && ./tests/test_glm53_kda`.
  It covers BF16 projections, pool-4 state construction and expansion, grouped
  scorer arithmetic and causal visibility, and recurrent KDA prefill versus
  sequential decode.
- Run `make test-glm-attention`. Check FP16/FP32 padded selections,
  entirely empty selections, continued causal attention, and normalization
  against the independent numerical references. A bug in shared code or a
  copied kernel must be fixed and tested in every affected path, including
  DeepSeek paths when affected.
- Treat session construction as the attention-memory admission point. Every
  owned DSA cache and indexer pool/tail, every KDA recurrent state, and the
  complete supported prefill workspace must allocate before a request is
  accepted. A first prefill must not grow a per-layer cache. Check both a
  4,096-token session and a long session in the memory report.
- Keep GLM-5.3 in absorbed MLA form. The model selects 2,048 tokens from
  complete four-token pools, plus the incomplete tail (at most three tokens).
  Dense attention is equivalent through 2,051 visible tokens; at 2,052 it
  must use the selector. This boundary must not depend on context allocation,
  SSD streaming, backend, or prefill chunk size. Padding IDs must be masked,
  including in batched prefill. Do not restore the expanded per-head
  K/V cache as a presumed quality fix.
- At 100K on an M5 Max, require the compact Q2 plan to remain near the one
  measured there on 2026-08-29: 94.09 GiB, of it 89.87 GiB model, 1.11 GiB
  compact history, and 3.11 GiB fixed graph buffers.
  Repeat the continuation fixture after changing the
  compact cache type, absorbed projections, FlashAttention staging, or the
  crossover; numerical similarity to the old expanded graph is not the gate.
- On a 128 GB M3 Max, run the resident Q2 through the generic non-NAX Metal
  path. Repeat the 2,048-2,052 and 4,096-4,100 boundaries, official-continuation,
  MTP, snapshot, server-session, and continued-prefill gates used on M5. Record the different
  M3 performance floor rather than borrowing the M5 result. Run Q4 only with a
  bounded SSD-streaming cache; never try to make it fully resident.
- On one M5 Max, run resident Q2 with a prompt whose actionable instruction
  begins after token 4096. The model must recover the tail instruction and
  complete a tool or exact-output task. A short coherent continuation alone
  is not a sparse-selector correctness check.
- Run physical Q4 50/50 TP over the explicit TB5 RDMA devices. Graduate context
  allocation through 10K, 25K, and 50K, checking both ranks before advancing.
  Include mHC/KDA prefill workspace in the memory plan; the 50K plan measured
  about 102.64 GiB per rank (2026-08-28). Keep the plan within each host's admitted budget.
  Swap must not grow
  from idle, SSH must stay responsive, and both roles must exit cleanly.
- The 25K gate must place a read/edit/test task after a long inert archive and
  include one harmless tool failure that the agent must recover from. The 50K
  gate must contain at least 30K live prompt tokens and a real source repair:
  reproduce a failing test, edit the implementation without weakening tests,
  and pass a warning-strict build. Inspect the resulting diff manually.
- Confirm both ranks' logs say `transport=rdma`. A TCP fallback does not
  satisfy this gate.
- Run ordinary greedy decode, opportunistic MTP, and `--mtp-exact-sampling`.
  Check continuation quality, accepted/rejected drafts and measured speed;
  ordinary decode must remain available for low-acceptance prompts.
- After directional-steering changes, verify that a zero `45 x 4096` GLM vector
  is output-identical to the unsteered CLI for both FFN and attention hooks. A
  46-row file must be rejected with the expected 737,280-byte size. Build a
  `/path/to/glm53-direction.f32` test vector with the command in
  `dir-steering/README.md`, then run it through ordinary decode, `--mtp`, and a
  two-session `ds4-server` smoke. Run the native batch oracle with:

  ```sh
  DS4_TEST_MODEL=/path/to/GLM-5.3-Flash-Q2.gguf \
  DS4_TEST_SESSION_COUNT=4 DS4_TEST_LOGIT_TOLERANCE=0.001 \
  DS4_TEST_DIRECTIONAL_STEERING_FILE=/path/to/glm53-direction.f32 \
  DS4_TEST_DIRECTIONAL_STEERING_FFN=1 \
  DS4_TEST_DIRECTIONAL_STEERING_ATTN=0.25 \
  make test-metal-session-batch
  ```

  It must cover native decode and mixed prefill/decode without changing any
  selected token. Repeat a short physical TP run over RDMA with the same file
  and scales on both ranks. Finally rerun a
  held-out target/control sweep; an effective edit that makes control answers
  repetitive or incoherent does not pass.
- Run the two- and four-session GLM 5.3 server oracle below token 2052 on one
  M5 and physical TP. For both native single-M5 and TP paths, set
  `DS4_TEST_LOGIT_TOLERANCE=0.001`: row-batched reductions may differ from the
  serial launch order, but every selected token must match and the maximum
  full-logit delta must remain below that bound. Also run the serial rollback
  with zero tolerance. Past
  2051, require the exact ordered fallback until a sparse native batch oracle
  proves full-vocabulary correctness.
- Exercise every pool remainder at the dense-to-sparse boundary with prompts
  ending at tokens 2048 through 2056, then repeat 4096 through 4100 for the
  prefill-work boundary. The sparse cases must retain the same greedy token,
  contain no nonfinite logits, and pass a multi-token exact-output task. Small
  batched-reduction logit differences are acceptable only when the official
  continuation and long-task gates remain in band. Build each prompt against
  `--dump-tokens`; word counts are not a valid substitute for rendered-token
  counts.
- Run the session snapshot test across the sparse boundary:
  `DS4_TEST_MODEL=/path/to/GLM-5.3-Flash-Q2.gguf
  DS4_TEST_SNAPSHOT_PROMPT=/path/to/a-4k-plus-prompt.txt
  DS4_TEST_SNAPSHOT_CTX=8192 ./ds4_test --session-snapshot`.
  Restored top logits before and after one continued token must match the
  uninterrupted session within the test's `1e-6` tolerance.
- Repeat that command with `DS4_TEST_GLM_MTP=1`. The test must replay 16
  integrated-MTP cycles across the snapshot, including both one- and two-token
  outcomes, and match every committed token plus the final top-eight logits.
  Then sync back to the original long prompt, reproduce its top-eight logits
  within `1e-6`, and complete further MTP cycles on the reused session.
- Measure continued prefill as actual appends to one live session, not only as
  a single cold prompt. On an M5 Max, run:
  `./ds4-bench -m /path/to/GLM-5.3-Flash-Q2.gguf --metal
  --prompt-file /path/to/a-25k-prompt.txt --ctx-start 4096 --ctx-max 12288
  --ctx-alloc 16384 --step-incr 2048 --gen-tokens 0 --csv /tmp/glm53.csv`.
  Compare each append with a matched control. Record
  latency as well as throughput; test small tool-result appends too.
- Run the final Q4 TP coding task with at least 30K live prompt tokens over
  explicit RDMA. Require the tail instruction, read/edit/test task, independent
  code checks and prefix reuse to pass without premature compaction.
### GLM 5.3 Vision

Vision is a separate sidecar and has its own release gate. Text-only GLM success does not exercise image preprocessing,
the vision graph, multimodal prompt spans, or image-aware KV identity.

- Download `glm53-vision` and verify
  `GLM-5.3-Flash-Vision-Encoder.gguf` has SHA-256
  `ae23e14c6979e889051b2e4a39351abcdafb161e18e606fae4d8c40095a4bf3a`.
- Build `tests/test_glm53_vision_engine` and
  `tests/test_glm53_vision_prompt`. Run them with the release Q2 text GGUF, the
  vision sidecar, and a fixed PNG. Set `DS4_TEST_VISION_REPEATS=3` for the
  encoder test to require finite, repeatable embeddings. Run
  `python3 tests/test_compare_glm53_vision_embeddings.py` to check that the
  comparison rejects invalid reference embeddings as well as invalid candidates.
  The prompt test must generate a visual answer, reuse an unchanged image
  without repeated prefill, and rebuild when
  only the image fingerprint changes. It must also hold image-token positions
  fixed, replace the visual embedding with zeros, and observe changed output
  logits. Use a 4,096-token test session so a large screenshot plus the output
  cannot hit the old 2,048-token test ceiling. After explicit session
  invalidation, and again after restoring the zeroed embedding, require the
  complete image-conditioned logits to match the original within `1e-6`.
  This catches a compact-prefill path that processes placeholders but silently
  ignores the image data, as well as incomplete multimodal state rebuilds.
- Keep one accepted Metal embedding from a fixed image and compare a changed
  build's output with `tests/compare_glm53_vision_embeddings.py`. Require finite
  output, cosine similarity at least `0.995`, mean absolute error at most
  `0.001`, and maximum absolute error at most `0.06`. This permits normal BF16
  GEMM ordering differences but rejects a changed vision graph.
- Run a fixed model-level vision fixture containing photographs, screenshots,
  diagrams, readable text, spatial questions, and unrelated-image controls.
  Compare complete answers with the official GLM-5.3-Flash vision service and
  repeat through CLI, server, and `ds4-agent`. A valid decoder, expected image
  token count, or plausible but ungrounded prose does not pass this gate. With
  a local vision-enabled server running, require:

  ```sh
  python3 tests/run_glm53_vision_quality.py
  ```

  to report `6/6 passed`. For agent tests, expose only the raster fixtures;
  source SVGs or expected-answer files beside them let the agent bypass vision
  with text tools.
- Run the decoder over RGB, RGBA, grayscale, and palette PNG, baseline and
  progressive JPEG, EXIF orientation, truncated files, wrong CRCs, huge
  dimensions, and decompression-bomb fixtures under ASan and UBSan. Invalid
  files must fail without a sanitizer report or large allocation.
- In `./ds4`, submit one PNG and one JPEG with `/read`, then continue each chat
  with a text turn. Repeat once with `--mtp`; verification after image prefill
  must complete without a GLM MTP failure.
- In `ds4-agent`, require `view_image` to inspect a real file and use the
  resulting multimodal observation in a later read/edit/test tool loop. Image
  observations must enter as user-role multimodal turns; GLM loses grounding
  when several images are packed into a tool-response role. Run the five-image
  fixture in one turn so the prompt exceeds 4K, and require the same facts as
  the official Z.AI control. Text-only tool observations must remain tool-role.
- Through `ds4-server`, test OpenAI Chat data URIs, Responses `input_image`,
  and Anthropic base64 image blocks. Include two images in one message and an
  image in a later turn. Local paths, `file:` URLs, remote URLs, malformed
  base64, unsupported media, more than 16 images, and bodies over 64 MiB must
  return 4xx without reading local files or making network requests.
- Run Q4 on the pair over RDMA with
  `--vision` on both ranks. The leader must encode once, both ranks must keep
  matching multimodal KV state, and the answer must remain correct. Record
  image encode, prefill, first-token, and decode timing separately.
- Build the Metal and CPU targets warning-free after vision changes.

## 7. SSD Streaming

SSD streaming is a capacity path, so test both correctness and user experience.

- Flash q2/q2-q4 streaming:
  `./ds4 -m ds4flash.gguf --ssd-streaming --ssd-streaming-cache-experts 32GB -p "..."`
- Regression test mixed-quant Flash SSD streaming. Use the mixed q2/q4 GGUF
  with boosted Q4 routed-expert layers and a prompt long enough to exercise the
  selected-address prefill path; it must not fail with "model range is not
  covered by mapped model views":
  `./ds4 -m gguf/DeepSeek-V4-Flash-Layers37-42Q4KExperts-OtherExpertLayersIQ2XXSGateUp-Q2KDown-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-fixed-0731.gguf --ssd-streaming --ssd-streaming-cache-experts 16GB --ctx 4096 --tokens 1 --nothink --prompt-file /tmp/ds4_600tok_prompt.txt`.
- Cold streaming measurement:
  run once with `--ssd-streaming-cold` and verify no deadlock, missing expert,
  or impossible slowdown.
- Confirm startup reports cache budget and that generation does not stall on
  repeated expert misses for a small interactive prompt.
- After changing model-map or memory accounting, test automatic sizing, an
  impossible large target such as `--ssd-streaming-cache-experts 500GB`, and
  `--ssd-streaming-cache-experts 1`. The large target must be reduced below
  the final memory-guard budget instead of failing or pressuring the machine
  into swap. The one-slot run must select direct per-layer reads and complete
  correctly without pretending that the selected-expert cache can hold one
  token's routed set. Preserve the startup lines showing the effective cache,
  global or per-layer decode map, and total planned memory.
- If streaming cache internals changed, test the same prompt twice and compare
  first-token/logprob sanity between runs.
- Cache and I/O optimizations must not change routed expert counts, weight
  precision or activation precision. With the same model and prefill chunks,
  require identical complete logits and deterministic output across cache
  policies. Test numerical-kernel changes separately against a reference.
- Run `MTL_DEBUG_LAYER=1 make test-metal-ssd-experts` on an idle Metal host.
  It exercises all eight routed slots through hits and evictions, requires byte-identical
  outputs with different cache capacities, and replaces more than 4,096
  layer mappings while retaining a separate auxiliary model mapping.
  For cached-batch changes, also run
  `MTL_DEBUG_LAYER=1 ./tests/test_metal_ssd_experts --full-glm-shape`.
  This uses full GLM's 6144/2048 expert dimensions, repeated batch sizes and
  evictions, and checks intermediate activations and output byte-for-byte.
  Include the 255/256/257-token dispatch boundary and an undersized cache.
  Repeat with `DS4_METAL_DISABLE_METAL4=1` to cover the conventional kernels.
- Run `MTL_DEBUG_LAYER=1 make test-glm-attention` and a real server coding
  session with validation enabled. Irregular context lengths must work, not
  just round benchmark sizes. Preserve validation failures and fix their cause;
  disabling validation is not a passing result.
- On Metal, compare the complete prefill logits with the previous executable
  at 2K/3K and 8K/12K frontiers, with generation and continued prefill between
  them. Exercise initial whole-layer reads, later selected-expert reads, cold
  caches and a mixed-size expert layer. Record initial and continued speed
  separately, including the first decode step rather than only steady speed.
  Save the exact commands and prompt files with each comparison. Equal context
  lengths do not imply equal input tokens. For short tool-result appends, test
  16, 43 and 114 tokens as well, followed by generation: a faster append must
  not merely move its I/O cost into the next decode steps.
- Deny the first static-weight `mlock` in a test build or interposer. Startup
  must leave those weights pageable and continue with correct output. Do not
  confuse this with denying every lock: the existing expert cache also needs
  locked buffers. Keep external memory monitoring enabled; do not deliberately
  trigger system OOM or a GPU watchdog reset.
- Run the section 10 coding-client and prefix-replay checks with a model
  larger than RAM and automatic SSD cache sizing, for both DeepSeek and GLM.
  A resident model pass does not exercise cache evictions after tool results.
- On an idle M5 Max, run the full GLM 5.3 Q2 SSD-streaming regression with the
  16 GiB expert budget. Use the release GGUF and verify its checksum before
  comparing results. The current reference file is
  `GLM-5.3-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf`, SHA-256
  `059b36accd4c9acf73099da9f703b574d627869d619b7c4c316aa856e33d472e`.
  Discard one warm-up run, then take the median of three runs of each command:

  ```sh
  GLM_SSD_MODEL=/path/to/GLM-5.3-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf

  ./ds4 -m "$GLM_SSD_MODEL" --ssd-streaming \
    --ssd-streaming-cache-experts 16GB --ctx 1024 --tokens 16 \
    --nothink --temp 0 --seed 1 \
    -p "$(head -c 2500 tests/test-vectors/glm-openrouter/prompts/long_memory_archive.txt)"

  ./ds4 -m "$GLM_SSD_MODEL" --ssd-streaming \
    --ssd-streaming-cache-experts 16GB --ctx 1024 --tokens 64 \
    --nothink --temp 0 --seed 1 \
    -p "Write the word apple exactly 100 times, separated by one space. Do not stop early and output nothing else."
  ```

  The first command must report 463 input tokens and keep median prefill at
  or above 11.3 t/s. It truncates the archive before its final question, so it
  is a timing input, not a sufficient quality test. Repeat with an explicit
  final question asking which component reports anomalies; require gamma. The
  second must emit all 64 requested output tokens and keep median generation at
  or above 5.5 t/s. The M5 Max medians measured 2026-08-31 were 12.59 and 6.14
  t/s. Startup should plan near the 39.63 GiB measured at this context on
  2026-09-06, including 22.55 GiB of static model mapping, and initially restrict the model
  map to the token embedding. GLM must demand-fill its expert cache by default;
  an ordinary run and `--ssd-streaming-cold` should have comparable cache-miss
  counts and speed unless an explicit preload count or diagnostic cap is used.
  A memory guard or static decode map that accounts nearly the full
  GGUF, a Metal OOM, repeated garbage tokens, or a compact-attention result
  that omits the RoPE score is a release blocker.

  Also run `python3 tests/test_glm_rope_prefill.py --model "$GLM_SSD_MODEL"`
  under the external memory guard. This checks all next-token logits against
  the general attention path, then requires a correct answer to a complete
  question. Use the full, non-Flash checkpoint: Flash has no RoPE contribution
  and cannot catch this dispatch regression. `make test-glm-attention` covers
  nonzero RoPE against a double-precision reference with F16/F32 caches,
  initial and continued prefill, and incomplete head groups.

  Also test an 8K prompt followed by a 4K append at a 16K context with the
  automatic cache and an explicit cache target. This crosses compact-indexer
  warmup, which reads weights from earlier layers after prefill releases their
  mappings. Compare full logits and monitor memory throughout, not just startup.
  For `ds4-bench`, use `DS4_BENCH_FORCE_SNAPSHOT=1` when the extra snapshot fits;
  otherwise its large-payload fallback replays the prefix and changes the cache
  state before the append. Record which restoration method was used.

### SSD Performance References

Use these only with the same model, cache budget, prompt and restoration
method. Measure first-decode latency after each append as well as steady speed.
The full-GLM references were measured on the M5 Max, 2026-09-06, with
`GLM-5.3-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf`, a 16K context and a 35.36 GiB
expert cache with snapshot restoration:

| Workload | Prefill | Generation |
| --- | ---: | ---: |
| Initial 8K, 16 output tokens | about 91 t/s | about 3.7 t/s |
| 4K append, 16 output tokens | about 84 t/s | about 4.0 t/s |

The short-append references were measured 2026-09-06 with the code-audit
prompt, 1024 initial tokens, an 8K
allocation, a 66 GB cache hint (61.35 GiB effective), forced snapshot restore
and 64 greedy output tokens at each frontier:

| Added tokens | Append latency | Generation afterward |
| ---: | ---: | ---: |
| 16 | 2.9 s, three-run median | 5.11 t/s |
| 43 | 5.4 s, single run | 5.34 t/s |
| 114 | 8.7 s, single run | 5.39 t/s |

Compare with `DS4_METAL_DISABLE_STREAMING_PREFILL_BATCH_SELECTED_ADDR=1` as
an ablation, requiring identical full logits and generated text. Keep cache
misses/application read bytes separate from measured physical SSD traffic.

A stuck `pread`, unopenable GGUF or filesystem wait surviving cancellation is
not a passing timeout test. Stop inference, check the filesystem independently
and repeat the task only after the host is healthy. Do not increase timeouts
or count a pass on another host as resolving that failure.

## 8. Distributed Inference

Distributed code has regressed around route setup, KV snapshots, request IDs,
and split model loading.  Test it whenever distributed, KV, session, or model
loading code changes.

- Run it on the pair through the app, over the Thunderbolt cables; a run whose
  log says `transport=tcp` between the two Macs says so in its report.
- Test a small prompt and a longer prompt.
- Verify the coordinator waits for a complete route and exits cleanly.
- Verify a stop (the console's Stop, `DELETE /instance`) returns after the
  current distributed token or chunk drains.
- Save and restore a distributed KV snapshot if that code changed.
- Record generation speed, not just "it works".

## 9. Disk KV Cache

Disk KV cache bugs are high impact for server users.

- Start the server with:
  `./ds4-server --ctx 100000 --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192`.
- Run the same request twice and verify the second request hits cache.
- Fill the cache enough to trigger eviction; verify the newly-written entry is
  not evicted and useful anchors are retained.
- Test rejection of incompatible checkpoints when model, quantization, context,
  or raw/compressed KV layout changes.
- Test stripped agent sessions: `/strip <id>` then `/switch <id>` should rebuild
  by prefill and render sane history.

## 10. Server APIs

The server must keep compatibility across OpenAI, Responses, and Anthropic
clients.

- `GET /v1/models/deepseek-v4-flash` and `GET /v1/models/deepseek-v4-pro`
  should both serve whichever GGUF is loaded.
- Test OpenAI chat completion, OpenAI Responses, and Anthropic messages.
- After tool-parser changes, run `make test-frontends` and
  `make test-session-state`. These targets do not load model weights. Repeat
  the frontend suites with ASan/UBSan for parser and buffer changes.
- Test both DeepSeek DSML and GLM tool syntax. Split closing delimiters at
  every byte boundary; sampled argument text must not become greedy syntax
  merely because a token ends in `<`. Literal thinking/tool markers inside
  arguments must not end the call. Check ordinary HTML entities, literal
  closing-wrapper escapes, and repeated escape spellings through rendering,
  parsing, streaming and canonical history replay.
- Truncate a tool argument using a small output budget and an explicit client
  stop, with and without streaming. Preserve `length` versus `stop`, never
  invent a complete action from an unfinished argument, and do not retry after
  a client stop. Model-error recovery must share the original output budget;
  usage includes the failed attempt. Partial SSE arguments may remain partial.
- Run a real Pi or other coding-client read/write/edit/build/test loop with
  GLM MTP and matching DeepSeek DSpark, in default and exact-sampling modes.
  Discard unseen speculative suffixes after tool/stop markers. Exact sampling
  must resample when the parser changes sampling mode; default opportunistic
  decoding should retain already-verified greedy drafts across that change.
  Check tool-result continuation through all three API formats. Responses
  requires full input replay, not an unsupported `previous_response_id`.
- Exercise actual `ds4-server` coding sessions, not only direct ds4-agent or
  isolated HTTP requests. Use Pi, OpenCode or another supported coding client
  for several read/edit/build/test rounds, including a harmless tool failure
  and recovery. Grow the conversation past 4K tokens and continue it.
  Capture `--trace` and check tool IDs, raw tool replay, rendered prompts,
  cache source, matched-prefix length and continued-prefill size after each
  tool result. An unchanged history should retain its reusable prefix;
  investigate repeated full prefills or unexplained canonicalization rebuilds.
  Conversely, editing an earlier message must invalidate the changed suffix.
  Compare a continued request with a fresh replay of the same full history,
  checking tool arguments, coherent output and context isolation. Record any
  necessary rebuild and its latency rather than counting a working tool alone
  as proof that prefix matching works.
- With vision enabled, run `python3 tests/test_server_vision_cache.py --url
  http://127.0.0.1:8000 --output /tmp/vision-cache-qa` against an otherwise idle
  server. Repeat for GLM and DeepSeek, with ordinary and batched sessions.
  Appending an image must retain the matching text/image prefix; replaying old
  images must reuse their encoder output. Changed, removed or reordered old
  images must not reuse incompatible KV. Include visible-history replay that
  omits hidden reasoning, concurrent requests, and a roughly 50K-token prefix
  (`--archive-lines 4200 --append-only`, with a sufficiently large `--ctx`).
- Run `python3 tests/test_server_vision_agent.py --url http://127.0.0.1:8000
  --pi /path/to/pi --output /tmp/vision-agent-qa` for both vision models. Pi must
  actually read the two images, edit the program and pass the independent
  output checks through Chat Completions, Responses and Anthropic. Image tool
  results must arrive as images, not disappear or become literal placeholders.
  Check cached-token accounting after every image-bearing tool continuation.
- Test SSE streaming with thinking enabled and disabled.
- Test keepalive during long prefill and confirm clients do not time out.
- In batched mode, close clients while their requests are queued, prefilling,
  and streaming decode. Repeat across OpenAI chat, Responses, Anthropic, and
  completions. Abandoned work must stop at the next backend-safe boundary, and
  a valid request after each cancellation must complete normally.
- For the repeatable chat-completions cancellation and slot-reuse gate, run
  `python3 tests/test_server_batching.py --url http://127.0.0.1:8000 --pairs 2
  --workers 4 --case short-sampled --max-tokens 12 --cancel-first 4`. Then run
  at least twelve short four-request waves against the same four-slot server.
  Every pair must remain deterministic and the server must answer `/v1/models`
  after malformed JSON and an over-context request.
- Test `--trace` and confirm rendered prompts, cache decisions, generated text,
  and tool-parser events are useful without leaking unrelated state.

For an unterminated tool call, capture raw model output, source revision,
output budget and stop reason before blaming inference, parsing or memory.
Literal-marker copying needs both deterministic parser tests and real-model
checks: the model can change the text before the parser sees it.

## 11. ds4-agent

The agent is the most stateful component.  Test it manually, not only by build.

- Startup banner, status bar, help, `/power`, `/save`, `/list`, `/switch`,
  `/history`, `/compact`, `/new`, `/del`, and `/strip`.
- Ctrl+C during generation, during prefill, during a web fetch, and during a
  long tool call.  After `Stopped by user`, typing a new prompt must work.
- Queue messages while the model is busy.  Queued messages must not skip tool
  execution; after tool results, the queued user text must be provided.
- Force context pressure with `python3 tests/test_agent_compaction.py --binary
  ./ds4-agent --model MODEL.gguf --vision VISION.gguf --ctx 4096
  --output /tmp/agent-compaction-qa` (requires `pyte` and a C compiler; use 8192
  for DeepSeek). Check nearly full input, mid-response compaction, the compiled
  code oracle, output-budget accounting, oversized-input rejection and a real
  tool task afterward. An unfinished assistant response must resume without
  dropping partial words or code lines. An unfinished tool call must never run.
  Repeat with `--think --tokens 3000`, GLM `--mtp`, and DeepSeek
  `--dspark MATCHING_SUPPORT.gguf`. Summaries must record unfinished work,
  not invent its solution; validate the resulting code independently.
- Restore an already full session saved by the previous release and continue a
  coding task. Summary generation must have reserved space or summarize a
  bounded prefix while retaining every unsummarized token. Cancel compaction
  and continue again; do not lose the original conversation on failure. Repeat
  manual compaction, queued input, save/restore and thinking-enabled generation.
  Check task completion and constraints, not just the absence of an error.
- Read/search/edit/write tools:
  create a temp project and ask for edits. By default, verify that exact old/new
  replacements work and the tool prompt does not advertise `[upto]`. In a
  separate `--edit-upto` run, verify anchored edits fail safely on ambiguous
  matches and do not require retyping whole files.
- Real coding edit loop:
  delete `/tmp/mymandel`, ask ds4-agent to create a small C ASCII Mandelbrot
  program there, build and run it, then in a second user turn ask for a small
  modification that should naturally use the edit tool, such as changing the
  ASCII character ramp or output dimensions.  Verify the agent edits the
  existing file instead of rewriting the whole project, and that the final
  program still builds and runs.
- For GLM-5.3 integrated MTP, repeat a long-context edit/build/test task after
  the prompt crosses token 4,096. Require real file and shell tool calls,
  accepted and rejected draft cycles, and no `glm mtp: GLM 5.3 verify failed`
  message. Continue the same session after one harmless tool error and after a
  snapshot restore so a hidden MTP fallback or damaged recurrent state is not
  mistaken for success.
- With a matched DSpark support file and temperature 1, repeat a coding-tool
  turn that crosses sampled prose, greedy DSML structure, parameter text, and
  back to sampled prose. Require the tool to execute, the final answer to be
  valid, and DSpark stats to show zero verifier errors and no unexplained
  replay fallbacks.
  Run the opportunistic default and `--mtp-exact-sampling`.
- After message-format changes, run `make test-session-state`. Text-only
  observations through the multimodal API must equal ordinary message tokens
  for Flash, PRO and GLM, including closing-wrapper escaping. They must not
  require a vision model.
  Rendering/image-observation errors must be reported directly without
  compacting the conversation as though it had run out of context.
- Bash tools:
  test short output, large output truncation, non-zero exit output, long-running
  jobs, `bash_status`, and `bash_stop`.
- Web tools:
  `google_search` and `visit_page` should ask for visible Chrome approval with
  timeout, open pages without stealing focus when possible, extract Markdown,
  close tabs, and handle consent/privacy walls as tool errors the model can see.
- TUI:
  test multiline prompt editing, history navigation, queued prompt display,
  status bar fill to terminal width, syntax highlighting in Markdown/code blocks,
  and SSH/remote terminal flicker.

Check speculative stop-boundary rewinds separately from compaction. Record
any required prefix rebuild and its latency; a successful compaction test
does not establish that speculative cache reuse is efficient.

## 12. Download Script And Model Files

- Test `download_model.sh` in a temporary directory so local weights are not
  overwritten.
- Test one Flash target and one PRO target enough to verify URL, resume, Hugging
  Face CLI/curl behavior, file naming, and symlink policy.
- Verify legacy removed targets fail clearly.
- Verify README model names match the script and Hugging Face repository.

## 13. Performance And Power

- Run `ds4-bench` on the release machine and compare with tracked CSV baselines.
- Test `--power 100` is not throttled.
- Test `--power 50` visibly reduces duty cycle in CLI, server, agent, eval, and
  bench where practical.
- Confirm context buffer size, raw KV rows, compressed KV rows, and mmap behavior
  match expectations for 32k, 100k, and any release-advertised context size.

## 14. Speed Regression

Performance is a release gate. A correct result that is unexpectedly much
slower still needs an explanation before release.

Use the same commit, GGUF checksum, prompt, context frontier, generated-token
count, power setting, and backend flags as the reference run. Let the machine
become idle, discard the first warm-up run, then record the median of three
runs. Do not compare different model checkpoints or quantizations. For batched
tests, record aggregate and per-session decode speed.

- A slowdown over 5% requires a clean rerun and investigation.
- A repeatable slowdown over 10% in prefill, decode, or aggregate batched
  decode is a release blocker unless the change and tradeoff are documented.
- Keep the complete `ds4-bench` CSV. A single short-prompt average is not enough
  to detect a context-dependent regression.
- For speculative decoding, retain the generated text and draft-acceptance
  statistics. Repetition loops can inflate throughput; a faster bad answer is
  not a win. Separate changed continuation/acceptance from kernel cost using
  matched teacher-forced ordinary-decode measurements. Test code and prose.
- Compare startup time and peak memory as well as tokens per second when model
  loading, caches, streaming, or temporary arenas changed.
- Run the backend-specific batch tests in sections 4 and 8. Fast single-session
  decode does not substitute for aggregate multi-session throughput.

### Metal Kernel And Speculation Gates

For M5 dense-kernel changes, run `MTL_DEBUG_LAYER=1 make test-metal-dense-mpp`.
It checks Q8 decode and Q4_0/Q4_K prefill against exactly representable CPU
dots, including repeated calls, partial token tiles and untouched output tails.
Keep host threadgroup allocations in sync with kernel staging: the dense
double-buffered TensorOps kernel needs 8 KiB, not 4 KiB.

For M5 routed-prefill changes, run `make test-metal-moe-prefill`. It compares
gate/up, FP16 intermediate, expert partials and final outputs against the
unpacked path, including empty experts, tile tails and scratch reuse.
Then build `make metal-prefill-variant-bench metal-decode-schedule-bench` and
use a resident Flash Q2 or mixed Q2/Q4 model for interleaved full-logit checks:

```sh
speed-bench/metal_prefill_variant_bench -m "$MODEL" \
  --prompt-file speed-bench/promessi_sposi.txt --prefix-tokens 2048 \
  --warmup-tokens 2048 --candidate-env DS4_METAL_DISABLE_ROUTED_MPP_PACKED
speed-bench/metal_prefill_variant_bench -m "$MODEL" \
  --prompt-file speed-bench/promessi_sposi.txt --prefix-tokens 16384 \
  --initial-tokens 12288 --warmup-tokens 2048 \
  --candidate-env DS4_METAL_DISABLE_ROUTED_MPP_PACKED
speed-bench/metal_decode_schedule_bench -m "$MODEL" \
  --prompt-file speed-bench/promessi_sposi.txt --prefix-tokens 8192 \
  --ctx 9216 --tokens 256 --candidate-env DS4_METAL_DISABLE_ROUTED_MPP_PACKED
```

Here `control` is the default fast path; `candidate` disables packing.
Require exact logits and no decode regression. Packing is an M5
resident-prefill optimization; test streaming and conventional kernels
separately when their dispatch or shared buffers change.

For Metal DSpark changes, test matching 0731 and Vision Exp target/drafter
pairs. Run the acceptance fixture at temperature 0, at temperature 1 with
forced partial acceptance, and with `--mtp-exact-sampling`. Require zero
verifier errors and consistent seed/draft counters. A batched seed is a
normally chosen target token, not a successful draft prediction.

Resident M5 Q2 uses seed batching for longer proposals; short proposals first
decode the seed normally. Poor acceptance windows pause drafting for 32
cycles before trying again. `DS4_DSPARK_SEED_BATCH=0` retains the previous
schedule for diagnostic comparisons. This also applies to two-M5 TP with Q2,
mixed Q2/Q4 and MXFP4 experts. Streaming, exact sampling and other device/weight
combinations retain their existing defaults.

Compare code and prose, not just a high-acceptance copy prompt. Use at least
256 generated tokens at temperatures 0 and 1; also sweep 2K/4K/8K/16K live
frontiers with continued prefill. Record ordinary decode, old DSpark and
default DSpark separately. Seed batching must not make low-acceptance cases
worse than the previous DSpark path. It does not promise to beat ordinary
decode on every prompt. Run the six-session full-logit batch oracle too,
since a six-row verifier shares routed kernels with session batching.

M5 DSpark reference medians, measured 2026-09-04, 256 generated tokens, 4096
allocated context:

| Model and prompt | DSpark |
| --- | ---: |
| 0731 Q2, C hash table, temperature 0 | 62.95 t/s |
| 0731 Q2, C hash table, temperature 1 | 61.58 t/s |
| Vision Exp mixed Q2/Q4, C hash table, temperature 0 | 48.86 t/s |
| Vision Exp mixed Q2/Q4, C hash table, temperature 1 | 47.24 t/s |

Use the matching drafter and `--nothink --top-p 0.95 --min-p 0.05 --seed 12345`.
The C prompt is: "Write a complete C hash table implementation with string keys,
insert, find, delete, and a test main. Output only C code."

For two-M5 TP, test the MXFP4 and mixed Q2/Q4 Vision Exp models with their
matching drafter. Use the same sampling settings and 256-token C prompt above,
plus the prompt "Write an unpredictable surreal scene with constantly changing
imagery and no repeated phrases." Reference means of two reversed-order runs,
explicit RDMA and 50/50 residency, measured 2026-09-05:

| Model and prompt | TP DSpark |
| --- | ---: |
| MXFP4, C hash table, temperature 0 | 50.76 t/s |
| MXFP4, C hash table, temperature 1 | 48.15 t/s |
| MXFP4, prose, temperature 1 | 45.99 t/s |
| Mixed Q2/Q4, C hash table, temperature 0 | 49.52 t/s |
| Mixed Q2/Q4, C hash table, temperature 1 | 46.36 t/s |
| Mixed Q2/Q4, prose, temperature 1 | 44.16 t/s |

Ordinary MXFP4 TP on the C prompt measured 53.19/50.93 t/s at temperature
0/1 the same day. Speculation need not beat ordinary decode on every prompt.

Also compare ordinary MXFP4 TP with and without
`DS4_METAL_DISABLE_ROUTED_MPP_PACKED=1`, using Promessi Sposi at 2K/4K/8K/16K
live frontiers. Repeat in reversed order and compare full frontier logits.
Investigate fresh-process variability with GPU/CPU clocks, temperature and
concurrent activity recorded. Require repeatable controls before attributing
small differences to a kernel. Include the matching official-continuation
fixture, not just a timing prompt.

Require `MTL_DEBUG_LAYER=1 make test-metal-moe-prefill` on both M5s. This covers
packed MXFP4 prefill, both expert-ownership halves, tiny batches and the actual
4096/2048/4096 static shapes. Static two-to-six-row outputs must be exact against
per-row decode.
`DS4_METAL_DISABLE_TP_BATCH_MOE=1` restores per-row verifier experts for diagnosis;
`DS4_METAL_DISABLE_M5_TP_MXFP4_STATIC=1` disables the static specialization.
Neither is needed to enable the fast path.

Build `make tests/test_metal_tp_spec`. With the worker connected as usual,
run the coordinator with:

```sh
DS4_DSPARK_SCHEDULER=0 DS4_DSPARK_SPEC_LOG=1 \
  ./tests/test_metal_tp_spec "$MODEL" "$DSPARK" "$WORKER" 9991 "$RDMA_DEVICE"
```

`$WORKER` is the worker's Thunderbolt address and `$RDMA_DEVICE` the device
on that cable (`ibv_devinfo`). This checks committed tokens against serial target logits at 127- and
4095-token prefixes, then appends to each live speculative cache. Require
six-token commits and exercise partial prefixes, including five of six tokens.
The test uses the verifier oracle's 2.0-logit near-argmax bound. Also run the acceptance checks with
`--mtp-exact-sampling` and with forced low-confidence proposals. Both ranks must
exit cleanly, with no verifier errors or unexplained replay fallbacks.
Exact sampling under TP still intentionally replays partially rejected blocks;
those replays are expected, and seed batching must remain disabled in this mode.
Record transport failures even if retries pass; investigate them rather than
hiding them by increasing timeouts.

Repeat the physical TP session oracle with two, four and six sessions. Do not
set `DS4_TEST_SKIP_MIXED`: ordinary decode and the mixed continued-prefill step
must both match full serial logits exactly. Check that the final TP residual
update is flushed before the output head; argmax agreement alone cannot catch
a stale residual. Test mixed Q2/Q4 on both one host and physical TP.

### Other Hardware References

These are comparison points for the stated model and workload, not portable
throughput promises. Establish a fresh matched baseline where the checkpoint,
prompt or settings are unavailable. Model-specific sections give additional
context sweeps and memory limits.

| System and backend | Model and workload | Prefill | Decode |
| --- | --- | ---: | ---: |
| M3 Ultra 512 GB, Metal, 2026-08-30 | GLM 5.3 Flash Q4 with Q8 KDA/head, 2048-token prompt | 437.62 t/s | 24.74 t/s |
| Two M5 Max, Metal RDMA TP, 2026-08-28 | GLM 5.2 IQ2_XXS, 4096-token prefill, 256 teacher-forced decode tokens | about 214 t/s | about 16.7 t/s |
| M5 Max, Metal, 2026-08-31 | GLM 5.3 full Q2 SSD, 16 GiB expert budget, section 7 commands | 12.59 t/s median | 6.14 t/s median |

## 15. DeepSeek V4.1 Flash

V4.1 is a different architecture and checkpoint, not a replacement filename for
V4 Flash. Use the matching vectors in
`gguf-tools/quality-testing/deepseek-v4.1-flash-20260910/manifest.tsv`.
The dataset README explains the temperature-one API logprobs: compare
teacher-forced probabilities and API top-token agreement, not sampled-prefix
length alone. Never refresh old Flash vectors through an API alias that now
serves V4.1.

Also score the 100 short general prompts in
`gguf-tools/quality-testing/deepseek-v4.1-flash-20260910-general/manifest.tsv`
when comparing quantizations. Keep this broader probability check separate from
the long sparse-boundary tests; neither substitutes for the other.

### Metal

- Audit the completed GGUF against its pinned source with
  `gguf-tools/deepseek41_validate_gguf.py --payload`, including native Engram rows.
  Repeat for calibrated weights using the actual imatrix. Record expert coverage;
  synthetic fixture statistics must never become a release calibration file.
  For Q4, pass `--quant q4` to both converter and validator. Convert from the
  original safetensors with the retained imatrix, not from the Q2 GGUF. A valid
  tensor inventory does not replace real-model quality tests for that recipe.
- Run `make test-engram test-deepseek41-gguf test-quality-api test-frontends`,
  the V4.1 manifest tests and the official RoPE/quantization primitive checks.
  Run `make test-download-model` to check verified downloads, damaged files,
  partial transfers and the default model link. Check the published artifacts
  using `ds41f-q2`, `ds41f-q4` and `ds41f-vision` on a runtime host. Q4 comes
  in two transport parts: check interrupted assembly, insufficient disk space,
  corrupt parts and the final complete-file checksum before opening the model.
- With real weights, run `tests/test_deepseek41_graph MODEL --session-fixture`
  and `tests/test_deepseek41_graph MODEL --partitions` under Metal API validation.
  Check restored continuation logits, compression carry, sliding-window wrap,
  cancellation and malformed snapshots. Zero-weight fixtures are not quality QA.
  On a sufficiently large resident Metal host, run
  `tests/test_deepseek41_prefill --resident MODEL speed-bench/promessi_sposi.txt`.
  This grows two sessions beyond 130K tokens while mixing scalar, layer-major
  and deferred prefills; it checks progress, complete state and restored decode.
  Omit `--resident` for the bounded SSD variant through 113K. Never run the
  resident variant on a 128 GiB Mac.
  Run `tests/test_deepseek41_graph MODEL --long-sessions PROMPT_FILE` with the
  dataset's `prompts/case_016.txt` for incremental prefill and exact restored
  continuation checks through 16385 tokens. This uses two sessions and a shared
  64 GiB expert-cache budget; monitor memory and do not overlap another inference job.
- After prefill scheduling changes, run
  `tests/test_deepseek41_graph MODEL --prefill-parity speed-bench/promessi_sposi.txt`
  under Metal API validation. This compares complete logits and all saved cache
  spans with token-major execution, including large continued chunks, snapshot
  restoration and cancellation. An in-flight partial layer stack must never
  be accepted as a valid snapshot.
  Run `make test-metal-ssd-experts test-metal-moe-prefill` too: seeded cache
  replacement must release physical buffers, not just reset entry counters.
  The SSD test covers IQ2 eight-expert and Q4/MXFP4 six-expert routes, cold/hot
  eviction, batched outputs and repeated physical-cache release. Its
  `--table-admission` mode must reject persistent full-expert tables during
  streaming, even with diagnostic table overrides. A resident one-row batch
  must not silently populate the SSD cache. For new large Q4 artifacts, start
  with a small cache and one continuation before the full scorer. Monitor host
  wired memory and swap independently of the engine's planned allocation;
  retained Metal residency sets can otherwise escape its accounting.
  `tests/test_metal_moe_prefill --ssd-address` checks the IQ2/Q2 address kernel
  across small and large row counts, checking index widths and output bounds.
  Compare short/long, initial/continued prefill with the same cache budget on
  the same host. Include first-token latency and steady decoding after prefill;
  a faster prefill that leaves a cold expert cache can lose overall.
- For the long-prompt resident-encoder schedule, run
  `tests/test_deepseek41_graph MODEL --encoder-parity speed-bench/promessi_sposi.txt`
  and `--encoder-long-parity` with the same prompt file. These need an automatic
  expert cache large enough to hold the encoder; use one inference process per
  128 GiB host. Compare complete logits and every cache span at 16,385 tokens,
  then append and decode, including snapshot restoration. `--encoder-cancel`
  separately checks interruption after pinning the full encoder and rebuilding
  the session; the short test also cancels a partially loaded encoder.
  Confirm the cache budget is restored and no encoder pages remain pinned.
  Memory must replace the expert cache, not sit beside it. A smaller budget or
  failed residency request must retain the two-layer path, with Engram on disk.
  Measure both schedules at 8k and 16k, including loading, first decode latency
  and at least 512 generated tokens. Use
  `DS4_METAL_DISABLE_V41_ENCODER_RESIDENCY=1` for the two-layer control.
- Score both single-host SSD streaming and two-host TP over real RDMA. Cover
  127/128/129, 511/512/513, 1023/1024/1025 and 16383/16384/16385 prompt tokens,
  then continued prefills and a real CLI/agent/server coding task with tool calls.
  Compare bootstrap and calibrated weights on the same held-out cases.
  Also use the `20260911-long` and `20260911-extended` V4.1 manifests for
  8/16/32K and 64/96K prefixes. Compare whole-prompt paired probability scores;
  sampled API output is not a full-logit oracle. Investigate persistent TP
  differences instead of assuming that a different reduction order explains them.
- Exercise native resident and TP batching with unrelated sessions. Run
  `tests/test_metal_session_batch` with `DS4_TEST_BATCH_ISOLATION=1`,
  `DS4_TEST_SESSION_COUNT=2`, `4` and `8`, and `DS4_TEST_DECODE_STEPS=32`.
  Supply `DS4_TEST_MODEL` and an admitted `DS4_TEST_CONTEXT_SIZE`; repeat two
  sessions at 64K using `DS4_TEST_PROMPT_FILE`. This oracle changes companion
  prompts and row order, checks complete target logits exactly, tests invalid
  batches without advancing state, and resumes after a mixed prefill/decode call.
  Isolation does not establish equivalence to serial inference: separately run
  `score_official --session-batch N` on the short and long manifests. Test
  physical Metal TP native batches with at least three rows: two rows use
  ordered execution by design. Confirm dispatch in the log instead of assuming
  that `--session-batch` selects the native path.
  Measure aggregate throughput without Metal validation, including two-session
  cases.
  Require the `native_ds41=1` trace for admitted native shapes, including mixed
  batches with nonzero `prefill_rows`; a passing ordered fallback is not evidence
  for the native path. Image-bearing sessions currently use that fallback.
  Real concurrent server requests must also cover cancellation and prefix reuse;
  a serial prefill followed by batched decode is not a native mixed-layer path.
  Run `tests/test_metal_moe_prefill --v41-decode` for rows 1-9, including both
  TP ownership partitions. Its `--v41-q4-decode` mode checks the Q4 shape at
  rows 1-8 against independent one-row calls, both ownership partitions and
  untouched output tails. Run both: IQ2 success does not cover Q4 dispatch.
  Run `tests/test_deepseek41_graph --batch-admission`
  and `tests/test_deepseek41_graph MODEL --batch-head`; the latter compares
  every output logit with the scalar head and selected rows with double math.
  Use `DS4_TEST_MIXED_SHAPES=1` with `tests/test_metal_session_batch` for 1-7
  appended tokens sharing a batch with independent decoders. Repeat at 73,728
  context on a large resident host, not the 128 GiB RDMA pair: this fixture
  allocates ten sessions. Check causal state and subsequent decode at 64K.
  Keep HTTP identical-output comparisons at a fixed prefill chunk geometry;
  the default idle and concurrent schedules can round differently. Also run
  the default schedule for independent coding correctness and prefix reuse.
- Run `tests/test_metal_tp_cancel` over the physical RDMA pair. Interrupt at
  small and large prefill boundaries, reject a partial snapshot, then rebuild
  and decode on the same connection. Both peers must exit normally. Repeat
  shared transport changes with older Flash and GLM, not just V4.1.
  Run `make test-session-state` and delayed physical `tests/test_metal_tp_bulk`
  exchanges for decode, verify and bulk shapes. Both receive windows must be
  posted before either peer sends. Keep matching protocol versions on both
  hosts; a longer timeout is not a fix for a missing receive window.
- Run `tests/test_tp_tcp` after transport changes.
  Exercise both real loopback TCP and socket pairs with tiny buffers, including
  stalled peers and half-closes. Darwin `sendmsg(MSG_DONTWAIT)` alone can still
  block; the exchange must restore descriptor flags on success and failure.
- For vision, audit the separate encoder GGUF against the pinned source and run
  `tests/test_deepseek41_graph --vision-routing`. Compare
  `--vision-encoder VISION_GGUF IMAGE OUTPUT.f32` with independently evaluated
  official BF16 encoder outputs for OCR, layout, diagram and screenshot images.
  Build `tests/test_glm53_vision_prompt` (the shared vision-prompt oracle) and
  run its `--logit-oracle` check for non-finite values. Test
  `tests/test_glm53_vision_prompt MODEL VISION_GGUF IMAGE` in resident,
  SSD and physical TP modes, including SSD `--quality`. Check image replay,
  changed embeddings and restored logits, not only a plausible description.
  Run the server vision-cache suite with tool-result images, changed/reordered
  images, multiple sessions and thinking replay. An unchanged image must retain
  its prefix; a changed old image must invalidate the affected cache. Exercise
  native agent image tools too. Keep the older Flash encoder regression gates.
  Run `python3 tests/test_agent_vision.py --binary ./ds4-agent --model MODEL
  --vision VISION_GGUF --ssd-streaming --output /tmp/agent-vision-qa`, then
  repeat with `--ctx 73728 --archive-words 50000` and a fresh output directory.
  It must inspect two images separately, edit code from their contents, pass
  an independent output check and retain the prefix at every tool continuation.
  Omit `--ssd-streaming` only on a host admitted for full residency. Allow
  headroom above the 50K input for image tokens, tools and system reminders;
  a task compacted into a short context does not pass the long-context gate.
- Verify that Engram tables remain unmapped and unpinned in every mode, including
  weight warming and TP. On 128 GiB Macs, never try full main-model residency;
  use SSD streaming or one half of a two-Mac TP setup. Increase context gradually
  and monitor memory/swap. Larger-Mac residency requires separate physical QA.
  With both released Q2 and Q4 GGUFs, run `tests/test_deepseek41_graph MODEL --memory-plan`.
  It rejects Q4 residency on 128/256 GiB hosts and a Q4 shard on a 128 GiB rank,
  while admitting larger hosts and fitting the SSD cache to its remaining budget.
  The Q2 variant checks simulated 128/256/512 GiB admission and TP shard sizing.
  Neither variant allocates weights or context buffers; this is not physical-host QA.
  Repeat startup with `--warm-weights`: TP must warm only its owned shard,
  SSD streaming must skip the full-file pass, and inspection must not warm weights.
- Exercise `--think-level 0`, `1`, `25`, `100`, `/think 25`, `/think`, `--think`
  and `--think-max`; reject malformed/out-of-range values. Check changing effort
  in a live conversation invalidates the old prefix without losing its messages.
- Run `tests/test_agent_compaction.py` first at 4K, then at least 64K with
  the appropriate SSD or resident configuration. Check real read/edit/test
  tasks, automatic and mid-generation compaction, interruption, text session
  save/restore, cached-prefix reuse, generation budgets and recovery after an
  oversized message. Compile and independently test the generated code.
  The small-context run must exercise mid-generation compaction. The long run
  must retain at least 75% of its context for the coding turn, not compact
  before it; allow room for the system reminder inserted after 50K tokens.
  Repeat with `--interrupt-only` and a fresh output directory to interrupt
  generation and verify a real tool call in the same conversation afterward.
  For a served V4.1 model, run `tests/test_server_vision_agent.py` with
  `--model deepseek-v4.1-flash` against Chat, Responses and Anthropic. Require
  independently checked image-driven code edits and cached-prefix reuse,
  not just successful HTTP responses.
- Unsupported backends, pipeline and speculative modes must fail explicitly until
  their V4.1 implementation is validated; an older graph/drafter is not a fallback.

#### Metal Reference Checks

Engram remains disk-only in both Q2 and Q4. Validate the release artifacts with
the converter/payload and download checks above, not old bootstrap filenames.

Compare against the corresponding stored fixture and execution schedule
(scores recorded 2026-09-12):

| Model / execution | Fixture | Mean NLL | API top-token agreement |
| --- | --- | ---: | ---: |
| Q2, M5 SSD | General 100 | 0.364576009 | 2697/2994 |
| Q2, M3 Ultra resident batched prefill | General 100 | 0.365680596 | 2705/2994 |
| Q2, Metal TP | General 100 | 0.361471738 | 2699/2994 |
| Q4, M5 SSD | General 100 | 0.246523256 | 2896/2994 |
| Q4, M3 Ultra resident | General 100 | 0.252409161 | 2896/2994 |
| Q4, M5 SSD | Long 9, 8K/16K/32K | 0.335651410 | 542/576 |
| Q4, M3 Ultra resident | Long 9, 8K/16K/32K | 0.328760094 | 538/576 |
| Q2, M3 Ultra resident | Extended 6, 64K/96K | 0.558586149 | 327/384 |
| Q2, Metal TP | Extended 6, 64K/96K | 0.560655370 | 328/384 |
| Q4, M3 Ultra resident | Extended 6, 64K/96K | 0.366465846 | 360/384 |

These are reference scores, not claims of bit-identical cross-backend quality.
Different prefill schedules and hardware can change rounding and expert routes.
Compare paired case scores on the same schedule, including the long fixtures;
unchanged top-token totals alone do not rule out a loss increase. A release
calibration must record coverage and retain the fallback for unobserved experts.

- For Q4 native batches through eight rows, retain the 0.0002 full-logit
  bound against scalar controls. Test the consumed fused outputs rather than
  optional gate/up scratch that a fused kernel need not write. Keep exact
  companion-isolation and cache-state checks separate from scalar parity.
- Keep the warm-SSD matrix-prefill threshold at 1024 tokens when at least
  half the experts fit unless a new threshold passes the nine long and six
  extended official fixtures. A speed win at 512 tokens is not sufficient.
- During Q4 SSD tests, verify that persistent full-expert tables cannot retain
  whole layers outside the cache budget. Start with a guarded 32 GiB cache,
  then increase only after wired memory and swap remain bounded. Planned
  allocation alone is insufficient evidence of safe physical residency.
- Repeat the explicit non-Metal-4 control when investigating M5 versus M3
  scores. Test residency, prefill geometry and kernel arithmetic separately;
  do not infer a transport or SSD error from cross-hardware logits alone.

Q4 resident reference, measured on a 512 GiB M3 Ultra, 2026-09-12: default paths, disk-only Engram,
36,864-token allocation, no Metal validation or speculation. These are medians
of three complete sweeps after a warmup, with 128 output tokens per frontier.
Exclude loading. Only the first row is initial prefill; later rows are appends.

| Context frontier | Added tokens | Prefill t/s | Generation t/s |
| ---: | ---: | ---: | ---: |
| 4,096 | 4,096 | 341.75 | 18.69 |
| 8,192 | 4,096 | 339.10 | 18.67 |
| 16,384 | 8,192 | 641.49 | 18.32 |
| 32,768 | 16,384 | 715.96 | 18.11 |

```sh
./ds4-bench -m gguf/DeepSeek-V4.1-Flash-Q4.gguf \
  --prompt-file speed-bench/promessi_sposi.txt --ctx-start 4096 --ctx-max 32768 \
  --step-mul 2 --ctx-alloc 36864 --gen-tokens 128 --show-output --csv RESULT.csv
```

## 16. Qwen3.8 Flash Next

- Use the self-contained Q2 and Q4 GGUFs with original BF16 n-grams. Old
  main-only files and quantized n-gram sidecars are not the release layout.
  Run `make test-qwen4-ngrams test-deepseek41-gguf` and
  `python3 -m unittest discover -s gguf-tools/tests -p test_qwen4_native_ngrams.py`.
  Repeat the reader with ASan/UBSan. Check exact BF16 values, duplicate and
  reordered rows, parallel reads, truncated files, invalid IDs and cleanup.
  Build `tests/test_qwen4_ngram_state` and run it with each real model under
  Metal validation: prefill, decode and MTP failures must invalidate the live
  frontier; rebuilding and continuing must match an independent session exactly.
- Audit every copied main/MTP tensor against its input and every n-gram shard
  against the pinned BF16 source. Packaging must not requantize the calibrated
  experts. Verify the final checksum and download target before release.
- Confirm the table is outside the runtime mapping and all Metal residency
  views, including weight warming. Measure actual memory during short/long
  prefill and generation; the table on disk must not add its size to RAM.
  Test one model at a time on an M5 Max. Keep space for the complete output
  plus a reserve during conversion; do not fill the system disk.
- Run ordinary and MTP decoding, including exact sampling, at small and large
  initial/continued prefixes. Follow the save/restore, rewind, checkpoint,
  logit-dump, vision and steering tests in `docs/QWEN38_FLASH_NEXT.md`.
  A table read failure must stop inference, not consume stale staging data.
- Exercise native-agent coding and real server tool-result continuations with
  prefix reuse, then an image turn and a text follow-up. Compare quality and
  speed against the old table separately: restoring original BF16 changes
  logits, so byte-identical text is not a quality requirement. Disk-only
  timings must be taken without concurrent downloads or model copies.
- Repeat focused DeepSeek and GLM checks after shared loader changes. Record
  skipped hardware or reference checks explicitly; coherent Qwen replies do
  not establish parity with the original HF model or a hosted API.
- Build `tests/test_qwen4_prefill` and run it with a real prompt through at
  least 8K context. Same-schedule replay must agree;
  record different-schedule probability differences separately. Nearly tied
  experts can amplify normal rounding, so a max-logit difference alone does
  not establish a state bug or a quality regression.
- For Metal native batching, run `tests/test_metal_session_batch` with
  `DS4_TEST_BATCH_ISOLATION=1` at two, four and eight sessions, including a
  sparse prefix. Reordered rows and changed companions must leave the target's
  complete logits identical. Separately score both official manifests with
  `--session-batch 1`, `4` and `8`; compare paired losses and API agreement.
  The scalar and batched reductions need not be bit-identical. Investigate
  greedy mismatches with their logit margins, not by loosening kernel tests.
  Run `tests/test_qwen4_kernels` under Metal validation and the real-model
  `tests/test_qwen4_ngram_state` for mixed ordinary/MTP cycles, failed batch
  reads, exact recovery and the final context slot.
- Start a four-slot Qwen Metal server with and without `--mtp`. Check concurrent
  tool calls, prefix reuse, cancellation, stop strings and one/two-token output
  limits. Repeat with `--mtp-exact-sampling`, mixing temperature-zero and
  sampled requests. Only the former may use greedy speculative acceptance.
  Compare seeded sampled replies in exact mode; default greedy MTP changes
  random draws with draft scheduling, so equal seeds need not give equal text.
  Benchmark ordinary and speculative batches on both prose and code, using
  `speed-bench/session_concurrency_bench`; record aggregate and per-session
  throughput. Keep n-grams on disk and monitor memory during arena growth,
  session destruction/recreation and engine cleanup.
  Run `python3 -m unittest discover -s tests -p test_serve_concurrency_bench.py`
  so truncated/error streams cannot silently enter the throughput results.
- Run `tests/test_server_story.py` with at least 49K server context: all sixteen
  story facts, the correction turn and cached-prefix reuse must pass. Also
  run `tests/test_agent_vision.py` with a long archive and
  `tests/test_server_vision_agent.py` through Pi's three supported APIs.
  Check the code with independent assertions, not the agent's own report.

### Qwen Quality And Speed References

Run both official Alibaba manifests in
`gguf-tools/quality-testing/data/qwen38-flash-alibaba-{100,long}` using the
commands in `docs/QWEN38_FLASH_NEXT.md`. Test default and `--quality` paths,
and repeat the long set with `--continued-prefill 1` and `256`. Check complete
case/token counts, finite results and alignment with the published tokenizer.
The hosted model is based on Flash Next but is not a byte-pinned checkpoint;
two split-emoji cases lack usable API token alignment and remain in NLL scoring.
Do not interpret missing API metadata as perfect agreement.

Reference quality, measured 2026-09-15 on the CUDA default path before that
backend was removed (no Metal run was recorded), short 100 and long 12
(2K-24K prefixes):

| Model / suite | Mean NLL | API top-token matches |
| --- | ---: | ---: |
| Q2 short | 0.353129 | 4950/5568 |
| Q4 short | 0.290299 | 5127/5568 |
| Q2 long | 0.155612 | 721/766 |
| Q4 long | 0.125160 | 745/766 |

Compare paired per-case losses and high-confidence API disagreements, not
only aggregate top-token counts. Fresh and continued schedules can differ
slightly; require exact same-schedule replay and independent task quality.
Do not change kernel tolerances merely to accept a faster implementation.

Use the section 14 procedure for release speed medians. Also measure short
continuations, such as eight 32-token Q4 appends after an 8K prefix, including
the following decode so work is not merely deferred. Check ordinary and MTP
generation on code and prose, retaining text and acceptance statistics as
required by section 14.

M5 Max Metal indicative single-run references, measured 2026-09-14, disk-only
n-grams:

| Model | Initial 16K prefill | 16K append to 32K | Decode at 32K |
| --- | ---: | ---: | ---: |
| Q2 | 1492 t/s | 1438 t/s | 48.7 t/s |
| Q4 | 1458 t/s | 1330 t/s | 48.4 t/s |

At 8K context and a 1024-token chunk, planned memory measured about
42.86/70.87 GiB for Q2/Q4 (2026-09-14), excluding the disk table. Check physical memory and swap,
not only this plan. Repeat conventional Metal with Metal 4 disabled, and test
a physical pre-M5 device before advertising its performance or memory fit.

## 17. Release Sign-off

Do not sign off until:

- macOS Metal Flash passed.
- GLM 5.2 Metal, official-quality, MTP, batching-fallback, and applicable TP
  gates passed.
- Official continuation quality gates passed for every released model family.
- Metal, CPU-only, and test builds completed without compiler warnings.
- Disk KV cache was exercised.
- Server API streaming was exercised.
- Agent interruption and tool loops were exercised manually.
- The speed-regression gate passed, with any skipped baseline or intentional
  slowdown documented.
- Metal 2/4/8/16-session exactness and forced fallback gates passed.
- Physical Metal TP batching passed.
- Any skipped item is written down with the reason.
