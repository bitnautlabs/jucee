# Testing and Development

[README](../README.md)

Read [CONTRIBUTING.md](../CONTRIBUTING.md) before proposing an inference change.
The [release QA guide](../QA_BEFORE_RELEASES.md) defines the hardware matrix,
checkpoint-matched quality tests, long-context agent tasks, and speed checks.
It also records which checks were not completed. A smoke test is not full QA.

## Focused checks

Model-free checks include:

```sh
make ds4_test ds4_agent_test test-session-state
./ds4_test --server
./ds4_agent_test
```

On Metal, small GPU tensor tests are available without loading a full GGUF:

```sh
make tests/test_session_state_gpu tests/test_glm53_kda tests/test_mxfp4_metal
./tests/test_session_state_gpu
./tests/test_glm53_kda
./tests/test_mxfp4_metal
```

`make test` also includes model-backed tests. Select the right GGUF and ensure
that it fits before running it.

## Tensor parallelism and pipelines end to end

A tensor or pipeline run is a launch through the installed app, on one machine
or across several: `POST /instance` on its supervisor (its port, `~/.jucee/port`) with the body
the console sends, and requests through its chat API (CONTRIBUTING.md, "Every model
runs through the app"). The app picks the route, sizes each machine's share,
sends missing files and refuses a world that does not fit, and its model
settings carry the engine's tensor-parallel switches (the KDA, dense,
vocabulary, attention, shared-expert and delta-net splits, V4's reduced merge,
the mesh) to every rank. `--debug-hash` goes through the model's engine
arguments. The engine's own decode lines, which the supervisor keeps, are the
speed. The harness that launched ranks itself (`tests/tp_e2e.py`) is gone: comparing
ranks' hashes, alternating arms, or scoring a fixture uses the app's Benchmark
and Compare screens, `/logs`, and the repository's `clients/` tools
(`clients/jw.py`, `clients/nll.py`) rather than writing one-off scripts.

A pair's score is judged against the spread across the pair's own placements,
not against one machine's run-to-run spread. The Studio alone scores a fixture
to the same bits every run (a spread of 0.00000 in every family), and no pair
can match that once a row or an expert computes on the other GPU: an M5 Max and
an M5 Ultra do not round a matmul alike, and 43 layers amplify a 4e-4
difference at layer 1 into a few percent. On DeepSeek V4's eight-case fixture
on the pair (2026-10-13), moving one expert between the machines (181,75 to
182,74 to 183,73, the whole path) moved the mean NLL by 0.0071 and 0.0033. So a pair is scored at one pinned split (the golden set's), and a change meant to be exact scores identically there, with equal texts and hashes (CONTRIBUTING.md, "The quality budget"); the placement spread is the size of what a different split moves, not a tolerance for an exact change. A
real fault is larger, and it shows whole at its first layer in the dumps (0.28
at layer 0 for the second-tier token ids, 2026-10-12).

A test of a gate's payload checksum uses payloads that vary. The checksum
exists because the CPU sees a gate's flag before every word of the partial is
visible. The first gate benchmark's payload was 2.0f in every element, and
those words sum to 0 mod 2^32 in any multiple of four, so the poll path's
checksum passed a partial with 1,472 words not yet visible and the copy behind
it read zeros (one M5 Max, 2026-10-08). With real partials such a collision is
a 2^-32 chance; a constant payload hides exactly the race the checksum guards.

Two ranks of a tensor world on one machine have to fit together in its wired
memory, so whole-model ranks of a large file cannot share one Mac. On the
128 GB M5 Max (2026-10-07), two whole-model Qwen3.8 Q4 ranks with residency on
failed the second rank's warmup with
`kIOGPUCommandBufferCallbackErrorOutOfMemory` (2 x 69.7 GiB against a 122 GB
wired limit); with `DS4_METAL_NO_RESIDENCY=1` both ran but decoded at 1.12 t/s
against 55.4 for one rank alone, with paging light (22 MiB per 5 s), so the
cost was on the GPU side, not the disk. A local two-rank check therefore uses
expert shares (`DS4_TP_EXPERT_SHARES`) that fit side by side (38.0 GiB each for
Qwen3.8 Q4).

A pair's speed is compared between two builds or two switches at one pinned
split, the arms alternated and the job's first launch dropped. Three things
moved a pair's prefill more than the change under test did (the Studio and the
MacBook Pro, DeepSeek V4.1, 2026-11-09). The planner's split moves with every
run's record: 212,172 to 331,53 prefill experts over six Benchmark launches,
2,301 to 3,053 t/s at 128K. The MacBook Pro's rate follows its last minutes:
its per-row stages read 31-36 ms a layer in an arm after a rest and 42-48 after
a loaded arm, on the same rows. And the first launch after another model pages
the file back in: 8.67 million page-ins and 2,130 t/s, against 2,428 in the
next arm of the same body. Read at one pinned split, six alternated arms gave
3,134-3,137 t/s on one side and 3,119-3,206 on the other, where unpinned arms
in pairs had read from 13% under to 22% over. Benchmark's text hash covers the
answer's content, so a model whose first tokens are reasoning (Muse Spark)
gives none; its exactness is read from a score of a fixed continuation
(`score_continuation`) at the pinned split.

Official-vector tests must use continuations from the same checkpoint as the
GGUF. Flash 0731 and Vision Experimental are not interchangeable fixtures.
See [test vectors](../tests/test-vectors/README.md) and
[quality scoring](../gguf-tools/quality-testing/README.md).

## The long-path gate: what it runs and why

Every landing passes it before anything else runs on its build (CONTRIBUTING.md). What
only a long prompt reaches -- the speculative prefill's draft, several chunks,
the 2,048-row chunks the cache's store point leaves, the halves, the rows split
-- broke unseen four times, each found hours or a day later by a separate long
queue: the halves' wrong rows (2026-10-12), the draft swapping the family table
for HTTP 500 (2026-10-14), the rows split's unsized buffers (2026-10-13), V4's
four-head blocks (2026-10-13). So right after the install each family the change
reaches launches on the pair with one ~12k-token prompt
(`tests/long_path_gate_prompt.txt`):

- **The split is pinned to the golden set's,** one split always, so the pair's
  score moves only when the arithmetic does: an unpinned GLM-5.3 pair scored
  0.330 to 0.370 at identical bits (2026-10-18).
- **Each request opens with a first line of its own that is the same every
  run.** A first line made from the clock kept the prefix cache out but moved a
  pinned pair's score at identical bits (GLM-5.3 0.34035 then 0.34280, the golden
  set matching every file), and the cache lives only as long as one launch
  anyway. A family that writes the clock's date into its prompt has the date
  pinned the same way (`PINNED_ENV`): Muse Spark's "Current date:" read 1.24737
  in every run through 10-25 and 1.25006 in every run after midnight, the same
  build.
- **The stored continuation is scored under four such lines and the four
  averaged,** because its score moves with the first line alone by as much as
  the budget (GLM-5.3 Flash alone 0.33858 under its anchor run's line, 0.37944
  under another).
- **With the speculative prefill off,** the whole prompt goes through the target
  and the engine's own line says so (`prompt raw=N evaluated=N`); a chat request
  answers HTTP 200 with content or reasoning, and the score is read beside the
  Studio alone's, made the same way. It is not a quality budget: 64 tokens of
  one prompt move ~12% with the first line alone, so it fails only a score more
  than 25% from the anchor, a broken path, not a changed one (the halves' wrong
  rows read 1.075 against 0.581). Quality is CONTRIBUTING.md's budget.
- **With the speculative prefill on** (the app ships it off), the draft keeps a
  quarter of the prompt (`keep=0.250`: 12,310 tokens became 3,240), so that
  launch answers for the draft's path only: HTTP 200 with text, and a line saying
  the prompt was compressed. The gate's first version scored with the draft on
  and put ~3k of the 12k tokens through the target -- a long-prompt check that
  ran a short prompt.
- **Which families run** is read from the files a change touches, as the suites
  are; a Qwen3.8-only landing ran GLM's and V4's gates for nothing until the
  operator asked why (2026-10-18).
- `refs` stores the one machine's new score as the previous one, and `check`
  reads the pair against both; the anchor is never refreshed.

## Making the gates' references on your own machines

Neither gate's references are in the repository. They are one machine's scores
and rates for one model file, so each set of machines makes its own: the
long-path gate keeps them in `~/.jucee/long-path-gate.json`, the speed gate its
history in `~/.jucee/speed-gate.json`. On machines that have none yet:

- **The long-path gate.** `python3 scripts/long-path-gate.py refs MODEL...
  --leader HOST` launches each model on HOST alone, the speculative prefill off,
  makes the model's continuation once from its greedy answer to the long prompt,
  and scores it. That first score is the model's anchor and is never replaced.
  From then on `check MODEL...` launches the model on the pair and as a
  pipeline, led from HOST, and reads each score against the anchor and HOST's
  own. `refs` run again stores HOST's new score as the previous one.
- **The speed gate.** `python3 scripts/speed-gate.py record MODEL... --leader
  HOST` stores HOST's decode and prefill figures as the model's first reading
  and its anchor. Each landing's `check` is read against the history that builds
  up, and joins it when it passes.
- **A model no machine holds alone** has no score to compare:
  `python3 scripts/long-path-gate.py pair-only MODEL... --leader HOST` records
  it, and `check` runs its long prompt and follow-up on the pair without one.

Make them on the build the next change starts from, so the first landing is read
against the code it changes.

## A gate model that passed before

Each gate keeps a model's pass in `~/.jucee/gate-passes.json`, with the build
each machine it ran on held (`/supervisor`'s build). A later `check`, and the
long-path gate's `refs`, skips that model when it runs on the same machines and
no file changed between those builds and the ones installed now reaches what
its family runs, and says so on the model's line. A build with uncommitted
changes, or one git does not hold, runs the model. `scripts/gate_reach.py` is the authority on which files reach which gates
(`python3 clients/jw.py reach FILE...` prints it): a family's folder under
`ds4/models/` reaches that family; documents, `tests/`, `console/`, `clients/`,
`scripts/` and `recipes/` reach none, except the files a gate reads (its own
script, its prompt, and for the speed gate `bench/corpus.txt`); `launcher/`
reaches only through its `Makefile` and `Sources/Jucee/Server/`;
`ds4/ds4_coprefill.c` and the planner and launch-plan parser
(`supervisor/planner.[ch]`, `supervisor/plan.[ch]`, `supervisor/json.[ch]`)
reach the long-path gate only; `supervisor/` reaches both gates only for the
engine-shaping files listed in `SHAPES_ENGINE`; every other file reaches every
family. A file reaches nothing
when every commit that touched it among those the newer build has and the older
one lacks (`git log OLD..NEW`) carries a line `Gates: none - REASON` in its
message. When the older build changed the file on a side of its own (a
branch's install stamp), only the commits after the newer build's last one that
leaves the file as the older build had it count (that branch's squashed
landing, say), and a file the newer build never matches is kept; a squashed
landing carrying the line spares all of its files: the
reason says why the engine is given the same arguments and environment and a
chat request reaches it the same way, and the reviewer confirms it before any
install job. Uncommitted work is never spared, and a merge commit's message
spares nothing. `python3 clients/jw.py job-check`
refuses a gate job that names a model the change of its checkout (a branch
since main, or main's last commit, or main since the installed build) does not
reach.

## The long-path gate's own checks

`scripts/long-path-gate.py` (what it scores is in
[PERFORMANCE.md](PERFORMANCE.md)) also reads:

- **The drafter.** `supervisor/defaults.tsv`'s drafter row for the family and
  the launch mode says whether the run drafts, the engine line that shows it,
  and what was measured; the gate reads the run against it.
- **The follow-up's decode**, from the engine's own lines: its generated
  tokens over the time after the first one. A reply that ended inside a
  drafted block once rewound past its stop and rebuilt the whole context
  (~8 s for 32 tokens on GLM-5.3, 3.9 t/s, 2026-10-18), so decoding at its rate is part of
  coming back, not only the prefill.
- **The worker.** A supervisor fresh from an install has not measured a route
  to its peer yet, so the gate waits for one before it gives up.

## Decode identity and drafting checks

These load a model on one machine. Before running one, nothing else may be
loaded there (the supervisor's `/instance` and any running engine), and the
first run after a model load is a warm-up and is not reported. A differing
output hash is a failure, not a note.

- `tests/glm_decode_identity_bench.sh <model.gguf> [tokens] [rounds]` and
  `tests/deepseek_decode_identity_bench.sh` (the same for DeepSeek V4 and
  V4.1 Flash) check a decode change's greedy text and speed on one machine, starting the engine themselves outside the app (so they are not the gate CONTRIBUTING.md's "Every model runs through the app" names): the greedy text of a fixed
  prompt must not move, and tokens per second are read from the engine's own
  `generation:` (and `prefill:`) line, never computed by the script. The
  default build runs against a control with every rollback toggle of the work
  set, alternating A B B A so a drift in the machine lands on both sides.
  `DS4_BENCH_PROMPT` (default `tests/glm_decode_identity_prompt.txt`, or
  `tests/deepseek_decode_identity_prompt.txt`), `DS4_BENCH_CTX` (default
  8192), `DS4_BENCH_CONTROL` (the control's `NAME=VALUE` list),
  `DS4_BENCH_EXTRA_ARGS` (both sides) and `DS4_BENCH_DEFAULT_ARGS` (the
  default side only: `--dflash --mtp-model drafter.gguf` with
  `DS4_BENCH_CONTROL=" "` checks a drafter against plain decode). With
  `--ssd-streaming` for a file larger than memory the speed means little but
  the identity check stands. The DeepSeek script also takes
  `DS4_BENCH_PROMPT_BYTES`, the first N bytes of the prompt file, so
  `speed-bench/promessi_sposi.txt` gives a long-context decode (the indexer
  runs only once the context passes a few thousand tokens), and
  `DS4_BENCH_KEEP`, a directory to keep the outputs in.
- `tests/deepseek_dspark_identity.sh <model.gguf> <dspark-support.gguf>
  [tokens]`: DSpark on DeepSeek V4 and V4.1 Flash must write plain decode's
  bytes. Plain greedy decode runs once per prompt as the reference, then
  DSpark runs at each confidence threshold (`DS4_DSPARK_ID_CONF`, default
  `"default 0.5"`): a threshold sets how long the drafts are, so it moves
  which rows a verify block holds, which it rejects and where rollbacks land.
  `DS4_DSPARK_ID_LONG` is the bytes of `promessi_sposi.txt` for the long
  prompt, where the indexer runs (default 24000; 0 skips it);
  `DS4_DSPARK_ID_ENV` the DSpark runs' engine environment;
  `DS4_DSPARK_ID_KEEP` keeps the outputs.
- `tests/glm_dflash_identity.sh` (models in `DS4_TEST_MODEL`,
  `DS4_DFLASH_SRC`, `DS4_DFLASH_Q8`, `DS4_DFLASH_BF16`; outputs and
  `summary.txt` in `$OUT`, default `./glm_dflash_out`): GLM-5.3 Flash with
  the DFlash 2 drafter, which drafts a block of eight from the target's
  hidden states, verifies it in one pass, keeps the rows the target agreed
  with and rolls the recurrent layers back to the last kept row. Its checks:
  a run with `DS4_DFLASH_FORCE_KEEP=1` keeps only the first row of every
  block and so takes the rollback every cycle, and its text must equal the
  ordinary run's token for token (every kept token is the target's argmax
  either way, so only a rollback that leaves the wrong state behind, a KDA layer's recurrence or an indexer tail from a rejected row, can tell them apart); the stats must show both
  partial and whole blocks; the stats line must count cycles and the mean
  kept per cycle must be at least 2 on code, or the drafter never ran; and
  tokens per second against target-only decode go in the summary, a slower
  DFlash run reported as such. Target-only decode and the batched verify sum
  in different orders, so their texts may part after a few hundred tokens,
  as GLM MTP's do; where they part is reported, not asserted.
- `tests/dflash2_reference.py --draft SRC_DIR --target TARGET.gguf --dump
  DIR` redoes the engine's DFlash 2 drafts (dumped with
  `DS4_DFLASH_DUMP=DIR`: every feature row committed to the drafter's
  context, and the first drafts' outputs) with the published z-lab/dflash
  code (`model_mlx.py`, its cache replaced by explicit positions) in float32,
  weights from the published safetensors and the shared embedding and output
  head from the target GGUF. A feature row is looked up by the position it
  was committed at, from the commit records written before that draft; a
  missing position is an error, not a zero row. The final hidden rows must
  agree to `--tol` (0.02 by default; a BF16 drafter is expected far inside it, Q8_0 weights near 1e-2), the top-16 candidate sets must share at least 14 tokens
  a row, and the engine's selector must pick what the reference selector
  picks from the engine's own candidates every time. A dump with no drafts,
  or a draft with no rows, fails. The DFlash identity script runs it on the
  BF16 drafter so quantisation is not in the way: a drafter that computes
  something other than DFlash 2 keeps the text correct and only drops
  acceptance.
- `tests/dflash2_reference.py --commits-equal DIR_A DIR_B [--tol X]` (numpy
  only, no mlx) compares two `DS4_DFLASH_DUMP` runs' `commit.bin`, joined by
  position (a later record for a position replaces an earlier one): it prints
  the positions in each, in both, and in only one inside the common range, the
  rows bit-equal and not, and the largest absolute and relative difference. It
  fails when a position inside the common range is missing from either run or
  a row differs by more than `--tol` (0, bit-equal, by default). Two builds,
  or the decode overlap on and off, with the same greedy prompt must commit
  the same feature rows at every position both reached.
- `tests/glm_mtp_fused_identity.sh` (`DS4_TEST_MODEL`; outputs in `$OUT`,
  default `./glm_mtp_fused_out`): GLM-5.3 greedy MTP's fused cycle against
  the unfused one. The unfused cycle waited on the GPU seven times (the state
  backup, the two-row verify, the row-1 hidden mix, the row-1 head, the row-0
  head, a draft step per accepted row); the fused one encodes all of it in
  one command batch and the host waits once and reads four integers. A host
  write landing before the GPU used the value it replaces, or the heads
  overwriting each other's `g->logits`, changes the text, so the fused output
  must equal the unfused token for token; a draft step reading the wrong
  hidden row or token slot only changes acceptance, so the verify and
  accepted counts must equal too; the run must hold both accepts and rejects;
  every verify in the fused run must be counted as fused and none in the
  unfused; and the rejection without a saved prefix
  (`DS4_GLM_DISABLE_MTP_SPEC_PREFIX`) must match as well.

## Speculative prefill and compressed sessions

- `tests/e2e_compressed_resume.py --server ./ds4-server --model TARGET.gguf
  --draft DRAFT.gguf --out DIR` starts the server itself and drives what an
  agent sends after speculative prefill has compressed a conversation. Every
  later turn must resume the compressed KV and prefill only what the request
  added. A regression once cut the live transcript back to the previous
  turn's prompt boundary, dropping the model's own reply (so it never saw its
  own tool call); since the engine cannot extend a prompt that is not a
  prefix of its live rows, it rebuilt the whole compressed transcript from
  token zero every turn while logging `resuming compressed live checkpoint`.
  Its cases, judged from the engine's log: `loop` (tool-call turns must
  resume with `kept=` equal to live, never log `cached prefix ... exceeds`,
  and prefill in a small fraction of the compressing turn's time), `side` (a
  title request between two real turns: the next real turn resumes with
  kept below live and still prefills only its suffix), and `cancel` (a
  prefill cut off by the client hanging up, then its retry, which resumes on
  the last binding). It writes `server.log`, `report.json` and `report.md` to the
  output directory and exits 0 only when every check passes.
- `tests/repro_side_generation_poisoning.py [port]`, against a server started
  with `--spec-prefill`, its draft model and a low
  `--spec-prefill-min-bytes`: turn A is a real turn large enough to
  compress; turn B is what a client's title or side generation sends (the
  same conversation plus a tail no later request carries, a tiny
  `max_tokens`), which binds the checkpoint to a key nothing can extend; turn
  C, the next real turn, must log `resuming compressed live checkpoint` at
  turn A's frontier, not `compressed checkpoint not resumed` and a whole
  re-evaluation. Pass or fail is read from the engine log.
- `tests/make_long_multi_fixture.py` writes a multi-turn DeepSeek-syntax
  fixture for draft-cache A/Bs: ~30k tokens of cold prefill with a real
  stable boundary (half the story and one kept assistant turn, then the rest
  as the new user turn), its markers in full-width bars (U+FF5C) like
  `tests/spec_prefill_multiturn_prompt.txt`.
- `tests/generate_long_context_story_prompt.py` writes the long-context
  fact-recall prompt `ds4_test` uses: prose rather than a table, so the model
  retrieves person-to-number assignments scattered through a story, converts
  the spelled-out numbers to digits and emits a parseable list.

## The Qwen draft scorer's parity checks

The speculative-prefill scorer (`probes/sp_scorer.py`, an MLX oracle) has a
native C port, and these hold the two together:

- `tests/qwen_numerical_ref.py GGUF_PATH TOKEN_JSON [--out OUT.json]`: the
  Qwen3.5-0.8B forward pass (24 layers, GDN and full attention, MLP, final
  norm, tied head) in numpy from the BF16 GGUF, following the equations in
  [QWEN_NUMERICAL_GATE.md](QWEN_NUMERICAL_GATE.md); it dumps per-layer GDN
  state, attention scores, hidden states and logits so both sides compare
  float32 arithmetic on the same weights. `tests/qwen_parity.py` reads
  `<work-dir>/py_ref.json` and `<work-dir>/c_ref.json` and compares the GDN states, layer
  scores, final hidden and top-64 logits and indices at a float32 tolerance.
- `tests/qwen_scorer_select_ref.py` is an explicit numpy version of the
  scorer's selection and compression; `tests/test_qwen_scorer_select_parity.py
  [FIXTURE_DIR]` compares `tests/test_qwen_scorer_select` with it byte for
  byte (chunk scores and spans, selected indices, output spans, text).
- `tests/qwen_scorer_parse_ref.py` execs the parser and draft-mapping code
  from `probes/sp_scorer.py`'s own source in a clean namespace, so the C test
  stays anchored to the real scorer without MLX or a copy of its logic;
  `tests/test_qwen_scorer_parse_parity.py [MODEL] [SNAPSHOT]` compares
  `tests/test_qwen_scorer_parse` with it, using the snapshot's HF tokenizer.
- `tests/qwen_scorer_e2e_ref.py GGUF FIXTURE` mirrors the whole scorer on a
  small prompt (greedy lookahead tokens, the lookahead query's softmax over
  the prompt keys, max over heads then layers, mean over steps, then the
  selection); `tests/test_qwen_scorer_e2e_parity.py [MODEL] [SNAPSHOT]`
  compares `tests/test_qwen_scorer_e2e` with it on a fixture rendered through
  the real tokenizer, so ids and byte offsets are real.
- `tests/test_qwen_tokenizer_parity.py [MODEL] [SNAPSHOT]` checks the native
  Qwen tokenizer against the HF fast tokenizer: ids, per-token UTF-8 byte
  offsets, decode round trip and offset contiguity. HF normalizes with NFC
  and returns character offsets, so each fixture is NFC-normalized and the
  offsets converted to bytes first. `tests/test_qwen_template_parity.py`
  checks the explicit-thinking chat-template renderers against
  `apply_chat_template(..., enable_thinking=True)` goldens and that the
  file's template is the snapshot's `chat_template.jinja`.
- `tests/qwen_quality_gate.py` compares the MLX and native scorers' `--scores`
  JSON by overlap in target-prompt byte ranges, not chunk numbers, because
  quantization may move a near-tie across a chunk boundary.
- `tests/qwen_c_review_gate.sh` regenerates the C-review fixture
  (`tests/generate_long_context_c_review_prompt.py`) and requires it
  byte-identical to the committed copy, scores it with both scorers under C2
  (chunk 32, `[...]`) and C3 (chunk 128, `// omitted`), one after the other,
  compares their spans, and asserts the diagnosis sentinels survive in both
  compressed prompts. The target model's diagnosis is an extra step only when
  `DS4_TARGET_CMD` is set. The fixture is a ~71,742-byte synthetic C module
  (seed 42) with a planted wrong-order errno check (`strtod()` called without
  `errno = 0`, `ERANGE` never handled); the original fixture was never
  checked in, so the generator reproduces its case class.
- `tests/paired_backend_bench.sh [PAIRS] [PROMPT_FILE]` times the native and
  MLX scorers on the story fixture under production policy (chunk 32,
  `[...]`, keep 0.25), interleaved pair by pair with the order alternating.
  GPU state was bimodal (cool ~2.7 s against hot ~4.2 s prefill, 2026-09-18)
  and drifted inside one run, so only measurements in the same pair are compared and the
  headline is the median of the per-pair ratios. Every compressed output must
  equal that backend's first, or the timing means nothing. It runs the draft
  only and must not share the GPU with another job.

## Other checks

- `tests/test_muse_chat.py` checks Muse Spark's tokens and chat rendering
  (`tests/test_muse_tokenizer`) against a tokenizers-library BPE built from
  the first shard's vocabulary and against transformers' rendering of its
  template. It needs the split's first shard (no tensors) in
  `DS4_MUSE_SHARD` and skips without it; the date the template reads is
  pinned on both sides (`DS4_MUSE_CURRENT_DATE`).
- `tests/test_server_batching.py` submits each case twice with the same
  non-zero seed in one cold concurrent wave; the pairs must return identical
  output though their prompt sizes and limits differ. A fresh nonce keeps an
  earlier run's checkpoint out.
- `tests/test_jpeg_decode.py` checks the CPU JPEG decoder against
  Pillow/libjpeg: `uv run --with numpy --with pillow python -m unittest
  discover -s tests -p test_jpeg_decode.py`.
  `tests/vision-fixtures/jpeg/generate.sh` recreates the AC-refinement ZRL
  fixtures with libjpeg-turbo's `cjpeg`.
- `tests/compare_glm53_vision_embeddings.py` compares a GPU vision embedding
  with an accepted reference, and its test checks that it rejects corrupt
  references as well as corrupt outputs; `tests/run_glm53_vision_quality.py`
  runs fixed vision facts against an OpenAI-compatible endpoint.
- Model-free: `tests/ds4_agent_terminal_test.py` (terminal regressions; needs
  `pyte` and the agent test binary), `tests/test_cli_options.sh` (CLI option
  smoke tests from `make test`; no tensor-parallel hardware),
  `tests/test_model_download.py` (the downloader, with small genuinely hashed
  fixtures), `tests/test_collect_official.py` (a collector request records
  the distribution actually requested), `tests/test_web_recovery.py` (a local
  CDP fixture: last-tab retention, HTTP recovery, failure reporting),
  `tests/test_deepseek41_conversion.py` and
  `tests/test_deepseek41_vision_conversion.py` (small conversion fixtures and
  malformed-source rejection; Engram optionally against DeepSeek's code), and
  `tests/test_qwen4_vision_ref.py` (the vision metric's contract).
- A scorer parses a rendered chat's markers as special tokens:
  `score_continuation` text is tokenized with `ds4_tokenize_rendered_chat`.
  Muse Spark's first anchor score through the app read 0.98 nats a token
  against llama.cpp's 0.32 on the same file (the Studio, 2026-10-19), because
  the ` to=self<|message|>` opening had been tokenized as four text pieces
  costing 22, 0.7, 8.8 and 5 nats; parsed as the model's special tokens, the
  family scored 0.3215 against llama.cpp's 0.3200 over 6,400 tokens. A score
  far from the reference on its first run is checked for this before the
  graph is suspected.
- When no hosted endpoint returns logprobs for a model, its quality anchor is
  llama.cpp serving the same GGUF, the implementation the file was converted
  against (Muse Spark had no such endpoint, 2026-10-18). That measures our
  kernels against llama.cpp's on identical weights, which is the correctness
  question; how good the quant is against the served model is a separate one.
  The llama.cpp build must contain the architecture's merge: Homebrew's v0.7.0
  was cut two commits before PR 30616 (muse-spark) merged and could not serve
  the file, so master was built (2026-10-19). Every scoring run pins the
  template's date to the collection's (`DS4_MUSE_CURRENT_DATE`) and sends the
  collection's `reasoning_effort` (high). A hosted fixture collected later
  sits beside the anchor and does not replace it.
- A probe of a platform limit (how much memory registers, pins, maps or
  allocates, how many objects a device grants) carries an explicit bound,
  written in the script before it runs, well under the free memory read right
  before the run, that stops it whether or not the limit has been found.
  "Until it refuses" is not a bound. On 2026-10-13 a probe of the RDMA
  provider's registration cap for the multi-cable work ran on the 128 GB
  MacBook Pro, registering 160 MiB pieces and keeping them until the provider
  refused, up to 256 of them. Registration wires memory and the provider never
  refused: the kernel hung, the watchdog panicked the machine ("no checkins
  from watchdogd in 90 seconds"), and the reboot emptied `/tmp` with the
  session's working files. The probe was withdrawn. Such a probe runs on the machine with the most memory,
  never the operator's own, and never while anything else is being measured.

## Investigating output

```sh
./ds4 --dump-tokens -p "..."
./ds4 --dump-logprobs out.json --logprobs-top-k 20 --temp 0 -p "..."
./ds4 --dump-logits logits.json --nothink --prompt-file prompt.txt
./ds4-server --trace ds4-trace.txt
```

Token dumps catch template differences without inference. Logits and
continuations help distinguish sampling changes from graph errors. Server
traces include cache and tool-parser decisions. Keep traces private when they
contain real conversations.

## Tools and source references

- [GGUF conversion and quantization](../gguf-tools/README.md)
- [Imatrix collection](../gguf-tools/imatrix/README.md) and
  [calibration corpus](../gguf-tools/imatrix/dataset/README.md)
- [Steering vectors](../dir-steering/README.md)
- [Benchmark scripts and charts](../speed-bench/README.md)
- [Evaluation data and licenses](../EVAL_DATA.md)
- [Session payload implementation](../ds4.c) and
  [cache header definitions](../ds4_kvstore.h)
- [Pipeline protocol](../ds4_distributed.c) and [TP protocol](../ds4_tp.c)

For changes to state handling, cover rewind/replay, save/load, images, and
multiple sessions as well as a fresh prompt. For distributed changes, exercise
both ranks and failures; a local command-parser test is not physical TP QA.
