## Benchmarking

Here we collect prefill and generation speed obtained with different hardware.

Run `ds4-bench` as:

```
./ds4-bench \
  -m ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 \
  --ctx-max 65536 \
  --step-incr 2048 \
  --gen-tokens 128
```

Provide PR including your numbers if your hardware was not already tested.
Call the benchmark csv file something like `m3_max.csv` or alike, so that
it is clear what hardware was used for the benchmark.

To generate an SVG graph from a CSV file:

```
python3 speed-bench/plot_speed.py speed-bench/m3_max.csv --title "M3 Max t/s"
```

The script uses only the Python standard library. By default it writes a file
next to the CSV using the `_ts.svg` suffix, such as `speed-bench/m3_max_ts.svg`.
The benchmark reports instantaneous throughput at each context frontier, and
the plot draws it as directly: one line for incremental prefill t/s, one for
greedy generation t/s, on separate y axes because the two live on very
different scales.

### Model-free dense quant kernel gate

Before building a dense-Q4 checkpoint, compare the existing Q8_0 and Q4_K
Metal kernels at GLM- and Qwen-sized projections:

```sh
make metal-dense-quant-bench
```

The benchmark uses synthetic finite weights, alternating call order, and the
median of 20 measured calls for T=1/2/3/4. It measures kernel throughput only.
It does not load a language model and provides no evidence about quantization
quality; model promotion still requires a source-built checkpoint plus the
quality and whole-model gates.

### Metal decode schedule A/B

Build the balanced, same-engine Metal decode comparison with:

```
make metal-decode-schedule-bench
./speed-bench/metal_decode_schedule_bench \
  -m ds4flash.gguf \
  --include-selection
```

The harness prefills two sessions and alternates both variant order and
variant-to-session assignment. It aborts unless every full-vocabulary logit
row is bit-identical and, with `--include-selection`, both variants select the
same non-EOS token. Use `--candidate-env NAME` to measure a rollback control,
or `--help` to compare explicit split schedules.

To compare the default pre-M5 ratio-4 compressor pack/transpose fusion with the
legacy decode path, including token selection, use:

```
./speed-bench/metal_decode_schedule_bench \
  --candidate-env DS4_METAL_DISABLE_PRE_M5_COMPRESSOR_RATIO4_DECODE_PACK_FUSION \
  --include-selection \
  --tokens 1024
```

### Metal prefill variant A/B

Build the balanced prefill comparison. To compare the default resident pre-M5
MXFP4 pair tail-SIMDgroup cull against the original pair kernel, make the
rollback path the candidate:

```
make metal-prefill-variant-bench
./speed-bench/metal_prefill_variant_bench \
  --candidate-env DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_MM_ID_PAIR_TAIL_SIMDGROUP_CULL
```

To isolate the default routed-down tail-SIMDgroup cull from the retained pair
default, use its down-specific rollback as the candidate:

```
./speed-bench/metal_prefill_variant_bench \
  --candidate-env DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_MM_ID_DOWN_TAIL_SIMDGROUP_CULL
```

The harness uses one Metal engine and fresh sessions for every run. It warms
both variants with at least 32 tokens, alternates control/candidate order in
ABBA and BAAB blocks, poisons host logit buffers before copying, and aborts
unless every final full-vocabulary logit row is bit-identical. Defaults are an
8192-token prefix, an automatically sized 8193-token context, and two repeats;
use `--help` to override them.

Numeric runtime tuning controls can use `--candidate-value TEXT` (default `1`), and
`--prefill-chunk N` selects the same chunk size for both variants (default
4096). The control unsets the named variable. Use only controls read at
dispatch time: this harness keeps one engine alive and cannot compare settings
cached during initialization.

`DS4_QWEN4_TIMING=2` reports each prefill chunk's position, token count, and
stage times, including the attention mixer separately from GDN/attention.
These measurements include synchronization overhead and are for attribution;
use uninstrumented alternating runs for throughput claims.
`DS4_QWEN4_MOE_PROFILE=1` further splits tiled MoE into routing, expert-list
construction, routed/shared gate-up, routed/shared down, and reduction,
reporting one line per layer. Its synchronization also makes it diagnostic only.

Qwen routed MoE quantization specialization is enabled by default on M3 Ultra.
`DS4_QWEN4_MOE_MM_SPECIALIZE=0` restores the generic kernels; `=1` opts in on
other devices. To compare the final default against rollback, pass
`--candidate-env DS4_QWEN4_MOE_MM_SPECIALIZE --candidate-value 0` to the harness.

### Matched Metal generation A/B

`metal_generation_bench.py` measures single-stream generation through the
OpenAI-compatible server and retains every generated output. Run one server
variant at a time, using the same command for both result files:

```sh
python3 speed-bench/metal_generation_bench.py \
  --label cpu-select --output ~/work/cpu-select.json \
  --contexts 0,2048 --repeats 4 --ignore-eos --no-think
python3 speed-bench/metal_generation_bench.py \
  --label gpu-select --output ~/work/gpu-select.json \
  --contexts 0,2048 --repeats 4 --ignore-eos --no-think
python3 speed-bench/metal_generation_bench.py \
  --compare ~/work/cpu-select.json ~/work/gpu-select.json
```

For a resident DeepSeek/DSpark comparison, first run the target-only server
and collect its result:

```sh
./ds4-server \
  -m /path/to/DeepSeek-V4-Flash-0731.gguf \
  --ctx 8192 --port 8000
python3 speed-bench/metal_generation_bench.py \
  --model deepseek-v4-flash --label deepseek-target \
  --output ~/work/deepseek-target.json \
  --contexts 0,2048 --max-tokens 128 --warmup 1 --repeats 4 \
  --ignore-eos --no-think
```

Stop that server, then run the same main checkpoint with its matching support
file. `DS4_DSPARK_STATS=1` only prints shutdown counters; it does not change
the schedule or generated tokens.

```sh
DS4_DSPARK_STATS=1 ./ds4-server \
  -m /path/to/DeepSeek-V4-Flash-0731.gguf \
  --ctx 8192 --dspark \
  --mtp-model /path/to/DeepSeek-V4-Flash-DSpark-support-0731.gguf \
  --port 8000
python3 speed-bench/metal_generation_bench.py \
  --model deepseek-v4-flash --label deepseek-dspark \
  --output ~/work/deepseek-dspark.json \
  --contexts 0,2048 --max-tokens 128 --warmup 1 --repeats 4 \
  --ignore-eos --no-think
python3 speed-bench/metal_generation_bench.py \
  --compare ~/work/deepseek-target.json ~/work/deepseek-dspark.json
```

Do not add `--mtp-timing` to this external-support command: that option also
requests embedded MTP, which conflicts with `--mtp-model`. Use
`DS4_DSPARK_STATS=1` for DSpark acceptance/timing instrumentation. Unlike a
kernel A/B, target-only and DSpark output bytes need not match because their
serial and batched verifier reductions can select different close logits;
interpret this comparison as throughput evidence and run a separate quality
gate.

For GLM, collect target-only and built-in-MTP runs with the same main GGUF:

```sh
./ds4-server -m /path/to/GLM-5.3-Flash-Q2.gguf --ctx 8192 --port 8000
python3 speed-bench/metal_generation_bench.py \
  --model glm-5.3-flash --label glm-target \
  --output ~/work/glm-target.json --contexts 0,2048 \
  --max-tokens 128 --warmup 1 --repeats 4 --ignore-eos --no-think

DS4_GLM_MTP_STATS=1 ./ds4-server \
  -m /path/to/GLM-5.3-Flash-Q2.gguf --ctx 8192 --mtp --port 8000
python3 speed-bench/metal_generation_bench.py \
  --model glm-5.3-flash --label glm-mtp \
  --output ~/work/glm-mtp.json --contexts 0,2048 \
  --max-tokens 128 --warmup 1 --repeats 4 --ignore-eos --no-think
python3 speed-bench/metal_generation_bench.py \
  --compare ~/work/glm-target.json ~/work/glm-mtp.json
```

The GLM acceptance scheduler and its position-2048 target-decode cutoff are
automatic under `--mtp`. `DS4_GLM_MTP_NO_SCHEDULER=1` restores legacy
always-on MTP for a rollback comparison. `DS4_GLM_MTP_STATS=1` is passive
aggregate instrumentation. Do not benchmark with `--mtp-timing`: it
synchronizes and prints every cycle, substantially perturbing throughput.

For the Qwen verifier-selection comparison, start the baseline server with
`DS4_QWEN4_CPU_VERIFY_SELECT=1`; leave it unset for the GPU path. Enable the
server's MTP timing option to print the number of verifier logit rows read and
the bytes avoided. GLM has the equivalent `DS4_GLM_CPU_VERIFY_SELECT=1`
rollback for its row-0 MTP verifier head. Comparison fails when any matched
generated output differs.
Qwen's Metal greedy path also keeps the selected live verifier row on-device
and consumes its 4-byte argmax without reading the vocabulary row. Set
`DS4_QWEN4_CPU_SAMPLE_SELECT=1` to restore the eager live-row read while
leaving GPU verifier selection enabled. Sampled generation, logprob APIs, and
checkpoint saves transparently materialize the row and retain the existing
CPU sampling semantics.
For explicit top-K sampling, the same deferred row now uses the shared Metal
compact selector and reads back only K `(token, logit)` pairs; host top-p,
min-p, and RNG processing is unchanged. `top_k=0` deliberately retains the
full-row path because probability mass outside a bounded candidate set can
change nucleus sampling. Set `DS4_METAL_CPU_TOPK_SAMPLE=1` for the eager-row
rollback. A sampled A/B can use, for example, `--temperature 0.8 --top-k 40
--top-p 0.9 --min-p 0.05` with the same seed in both runs; omit
`--ignore-eos`, which the server supports only at temperature zero.
Restart the server between variants and record its model, MTP, context, and
thermal settings alongside the JSON files.

On M5, Qwen Q4_K/MXFP4 T=2/T=3 verification defaults to direct routed-expert
reuse for gate/up/SwiGLU only. `DS4_QWEN4_MOE_NO_DIRECT_VERIFY=1` restores the
ordinary small-row Q4_K kernel for A/B. Other Metal devices can opt in with
`DS4_QWEN4_MOE_DIRECT_VERIFY=1`. The direct MXFP4 down prototype is excluded
from the default because it regressed M5 throughput; enable it only for
diagnostics with `DS4_QWEN4_MOE_DIRECT_DOWN_VERIFY=1` alongside the direct
mid path. The byte-exact four-row direct-mid extension is also diagnostic:
`DS4_QWEN4_MOE_DIRECT_T4=1` enables it, but its synchronized M5 profile did
not recover enough target cost to justify a default.

### Same-engine speculative A/B

Use `metal_speculative_variant_bench` for four-row Qwen speculation changes.
Unlike the HTTP harness, it loads the checkpoint once, restores the same raw
token prefix before every run, and alternates control/candidate order and
session assignment. It enables MTP with room for four committed tokens and
fails immediately if generated tokens or the next selected token differ. It
also reports full-logit bit identity separately, so row-width arithmetic drift
remains visible without rejecting a token-identical run.

```sh
make metal-speculative-variant-bench
./speed-bench/metal_speculative_variant_bench \
  -m /path/to/qwen-flash-next.gguf \
  --prompt-file ds4.c --prefix-tokens 2048 --ctx 8192 \
  --gen 256 --repeat 4 \
  --candidate-env DS4_QWEN4_COPY_SPEC
```

Repeat `--candidate-env` to test the combined recipe against the baseline:

```sh
./speed-bench/metal_speculative_variant_bench \
  -m /path/to/qwen-flash-next.gguf \
  --candidate-env DS4_QWEN4_COPY_SPEC \
  --candidate-env DS4_QWEN4_HC_QUAD
```

For the complete checkpoint gate, prefer the one-load matrix. It measures the
production baseline, copy, copy+quad, forced T=4, and forced T=4+quad. Ten
repeats complete two balanced order/session-assignment rotations:

```sh
./speed-bench/metal_speculative_variant_bench \
  -m /path/to/qwen-flash-next.gguf \
  --prompt-file ds4.c --prefix-tokens 2048 --ctx 8192 \
  --gen 256 --warmup 1 --repeat 10 \
  --qwen-copy-quad-matrix
```

To measure the HC rollback inside copy mode on M5, make copy speculation common
and disable the default quad kernel only for the candidate:

```sh
DS4_QWEN4_COPY_SPEC=1 ./speed-bench/metal_speculative_variant_bench \
  -m /path/to/qwen-flash-next.gguf \
  --candidate-env DS4_QWEN4_HC_QUAD=0
```

These raw-continuation runs are the low-drift throughput and state-correctness
gate. They do not replace the server harness's code/prose/JSON/edit workload
coverage.

The same executable also has a three-cell GLM policy matrix. It keeps the GLM
checkpoint resident and alternates plain target decode, legacy always-on MTP,
and the production acceptance scheduler:

```sh
./speed-bench/metal_speculative_variant_bench \
  -m /path/to/GLM-5.3-Flash-Q2.gguf \
  --prompt-file ds4.c --prefix-tokens 512 --ctx 4096 \
  --gen 256 --warmup 1 --repeat 6 --glm-policy-matrix
```

Repeat at `--prefix-tokens 2048` to validate the production long-context
cutoff. The scheduled cell must use only one-token cycles and be bit-identical
to target-only there. At the 512-token checkpoint gate, emitted tokens and the
next selection must match; full logits may differ because GLM's one-row and
two-row target reductions use different arithmetic order.

`DS4_QWEN4_COPY_SPEC=1` enables the first Qwen context-copy experiment. After
the newly sampled target token completes an exact twelve-token suffix match in
the retained text history, it proposes the next three known tokens and checks
them in the existing four-row verifier. `DS4_QWEN4_COPY_MATCH=N` changes the
admission length (4-64) for sweeps. Twelve is the M5 default: the original
eight-token rule admitted too many low-value four-row cycles. The path is
deliberately limited to text,
non-exact-sampling sessions with room for a four-token block, and requires
`--mtp-draft 4`; ordinary MTP remains the fallback. With `--mtp-timing`, the
shutdown summary reports copy cycles, proposed/accepted tokens, and full
three-token acceptances. Benchmark it against the same server command without
`DS4_QWEN4_COPY_SPEC`, retaining output equality as usual.

The first M5 server gate used code, prose, JSON, and copy prompts at short and
roughly 2K-token contexts, with 128 output tokens, one warmup, and four
measured repeats per cell. All 32 outputs matched the adaptive-MTP baseline.
Cell-median decode gains were +2.05% to +13.28%, with an eight-cell geometric
mean of +5.98% (+8.38% short context and +3.63% at 2K). Copy accepted
1,038/1,110 proposals (93.5%) and completed all three drafts in 333/370 copy
cycles. That is encouraging but below the plan's 10%-on-two-workloads gate for
a new speculative default, so copy remains opt-in.

On M5, the four-row verifier now replaces its paired 2+2 F16 HC gate/mix
launches with one native four-row dispatch. It reuses each
up-projection weight across four activations and is byte-exact against 2+2 in
the Metal suite. The checkpoint-free production-shape screen measured a
17.5-48.5% kernel-call improvement across three fresh processes on M5 Max,
and the live checkpoint measured +1.12% inside forced T=4 and +0.79% inside
match-8 copy mode. `DS4_QWEN4_HC_QUAD=0` is the M5 rollback; `=1` opts in on
other Metal devices. This changes only four-row verification, so ordinary
T=2/T=3 remains untouched.
Run that screen without loading a model with:

```sh
DS4_TEST_QWEN4_HC_QUAD_BENCH=1 ./tests/test_qwen4_kernels
```

The same-engine match sweep can be repeated with:

```sh
./speed-bench/metal_speculative_variant_bench \
  -m /path/to/qwen-flash-next.gguf --repeat 10 \
  --qwen-copy-match-sweep
```

### Concurrency: many requests at once

`session_concurrency_bench` measures the engine without HTTP overhead.

```sh
make session-concurrency-bench
./speed-bench/session_concurrency_bench -m ds4flash.gguf \
  --concurrency 1,2,4,8 --ctx 4096 --gen 128 --budget-gib 28 \
  --csv ~/work/concurrency.csv
```

Streams use different corpus offsets to avoid identical expert routing.
The report includes aggregate and per-stream throughput, step latency and
prefill time. Set `--budget-gib` to bound session allocations; monitor actual
memory and swap too. `--mixed` adds a concurrent continued prefill, `--spec`
enables Qwen MTP, and `--verify` fails on a greedy-token mismatch against
serial decoding. Use the official-continuation scorer to assess quality when
different reduction orders change a close token choice.

For an interleaved comparison against a diagnostic rollback:

```sh
./speed-bench/session_concurrency_bench --ctx 4096 --concurrency 8 \
  --candidate-env DS4_QWEN4_SESSION_BATCH --candidate-value 0 --repeat 3
```

The control unsets the variable; the candidate sets it in alternating ABBA
blocks. Use only controls read at dispatch time. Keep prompts, context, memory
pressure and thermal conditions comparable, and retain generated text when
measuring speculation.

`speed-bench/concurrency_sweep.sh CSV [session_concurrency_bench options]`
runs each cell (`CONCURRENCY`, default `1 2 4 8 16`, by `CONTEXTS`, default
`0 4096 16384 32768 65536 131072`) in a process of its own, so session
allocations are released between measurements. It does not reset the OS file
cache or the machine's thermal state.

`serve_concurrency_bench.py` measures the HTTP server, including queueing,
prompt rendering, prefix reuse and streaming:

```sh
python3 speed-bench/serve_concurrency_bench.py \
  --concurrency 8 --prompt-tokens 4096 --max-tokens 128 --requests 32 \
  --ignore-eos --json ~/work/serve-8.json
```

Start the server separately with an appropriate model, context and
`--batched-session 8`. The report includes first-token and inter-token
latency, request latency and throughput. Prompts use fresh nonces;
`--shared-prefix` tests cache reuse instead. The metrics follow the
vocabulary serving benchmarks use, so the numbers compare with figures quoted
elsewhere: TTFT is the wait before the first token, ITL the gap between
consecutive streamed chunks, TPOT
(end-to-end latency - TTFT) / (output tokens - 1) averaged per request, and E2EL the whole request's latency.
`--concurrency N` is N clients each sending the next request when the last
finishes, the closed-loop shape the engine benchmark mirrors and the one for
comparing batching work; `--request-rate R` is Poisson arrivals at R requests
a second with no bound on requests in flight, for finding where latency
degrades.

`speed-bench/spec_prefill_quality_report.py DIR` rechecks the functions a
speculative-prefill quality run retained and reports its cold and follow-up
cells matched.

## Probes

`ds4/probes/` holds speculative-prefill probes. All but `sp_scorer.py` load the large target model, so a person runs them, not a suite.

- `probes/sp_scorer.py --prompt-file P --keep 0.25 --out out.txt` is the
  speculative-prefill scorer the native one is checked against (the Qwen
  parity checks in [TESTING.md](../docs/TESTING.md)). It follows the paper's
  training-free selection: stream the prompt through a small Qwen draft,
  greedily decode lookahead tokens, take each lookahead query's attention to
  the prompt, max over layers and heads, mean over lookahead steps, smooth,
  and keep the top-scoring chunks. `--scores` writes the importance scores as
  JSON. It needs MLX, such as the interpreter bundled with oMLX:

  ```sh
  OMLX_PY=/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3
  OMLX_PP="/Applications/oMLX.app/Contents/Resources:/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages"
  PYTHONPATH="$OMLX_PP" "$OMLX_PY" probes/sp_scorer.py --prompt-file P --keep 0.25 --out out.txt
  ```

- `probes/spec_prefill.sh PROMPT_FILE [KEEP_RATE]` runs speculative prefill
  end to end: the scorer runs Qwen3.5-0.8B-MLX-4bit, keeps the top chunks and
  writes a compressed prompt, which ds4 prefills like any other, so the
  prefill work is the only thing that shrank. Its environment: `MODEL` (the
  target GGUF), `DRAFT_MODEL`, `CTX` (default 32768), `CHUNK` (scorer chunk,
  default 32), `LOOKAHEAD` (draft tokens used for scoring, default 8), `POOL`
  (odd-width smoothing kernel, default 13), `SCORE_BATCH` (scorer streaming batch, default 2048), `TARGET_BATCH` (ds4's prefill chunk; unset lets ds4
  choose), `NATIVE=1` (also time the full-prompt run) and `N` (tokens
  generated after prefill, default 1 for the first token's time).
- `probes/agent_native_accept.sh` drives the production `ds4-agent` with the
  native Qwen3.5-0.8B draft end to end, the path (protected system prompt,
  tool loop, live-prefix KV reuse) that had only been driven with the MLX
  oracle. It loads the 90.9 GiB target, so it refuses unless run as
  `I_CONFIRM_TARGET=1 probes/agent_native_accept.sh`. Turn 1 is the
  31k-token ledger fixture: expect the 16/16 ledger, with the native draft
  pass logged before the target's prefill. Turn 2 is a short follow-up: expect
  live-prefix KV reuse (cached above zero, suffix-only prefetch) and no crash.
  Its output goes to `/tmp/agent_native_accept/`; a FAIL line names the
  criterion that broke.
- `probes/story_answer_probe.sh` is the story-answer gate probe; it loads the
  large target. It never writes the model's raw chat-template control tokens
  into text an agent sees: such patterns are built from `chr()` or `printf`
  fragments. A prompt already compressed must not be sent to a server running
  `--spec-prefill`: being above its 32,768-byte minimum, it is compressed a
  second time without a word, and the gate fails for the wrong reason.

## Records that were removed

Seven dated run directories held captured logs and requests with the paths,
addresses and host names of the machines that ran them, and captures stay on
those machines (the repository's `CONTRIBUTING.md`, "Nothing personal is
committed"). Their conclusions, and git history for the rest:

- `coding-context-20260929`: the coding-context protection policy (`the 2026-09-29 change`)
  passed all 258 executable checks in each of eight responses and kept the
  code ranges on cold requests, but this fixture needed no additional target
  tokens, so no quality gain was shown; its timings were one pass each and
  qualify no speed.
- `dspark-correctness-20260929`: the Metal DSpark correctness fallback of
  2026-09-29 (greedy verification through ordinary target kernels, no stop
  token evaluated), since replaced by the exact verifier
  (`docs/METAL_DSPARK_CORRECTNESS.md`).
- `glm-deepseek-regression-20260929`: an M5 Max baseline against an
  optimization worktree for GLM and DeepSeek, before the work since landed.
- `jucee-regression-20260929`: the Qwen3.8 corrective validation of
  `the 2026-09-29 change`, diagnostic only.
- `prefill-snapshot-reuse-20261001`: Qwen3.8's ring of prefill-frontier
  snapshots passed its correctness gates (a restored frontier is the state
  the prefill left there, bit for bit); it is on by default, and
  `DS4_QWEN4_PREFILL_SNAPS=0` turns it off.
- `spec-prefill-quality-20260929`: the byte-window policy (`the 2026-09-29 change`) was
  stopped: its 103,668-token GLM candidate called `read` again instead of
  submitting the repair. Not deployed.
- The 2026-10-01 drafting branch
  (`the 2026-09-29 change..the 2026-09-29 change`) ran at serial parity with the baseline on Qwen3.8
  Flash, GLM-5.3 Flash and DeepSeek V4 Flash from 32K to 128K tokens.

