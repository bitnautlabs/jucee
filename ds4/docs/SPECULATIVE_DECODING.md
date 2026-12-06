# Speculative Decoding

[README](../README.md)

Speculation proposes future tokens with a smaller draft block, then checks
them with the main model. An accepted prefix advances generation by several
tokens in one verification pass. It does not accelerate prefill.

It is opt-in. Gains depend on the prompt, model, backend, and context length;
poor acceptance can make it slower. Measure your workload rather than assuming
that a draft model always helps.

## SSD-streamed targets

`--ssd-streaming` streams the target's routed experts, not the external
drafter. Select a matching GGUF with the usual `--mtp-model` and `--dflash`
or `--dspark`. Drafting is not enabled just because streaming is selected.
Jucee-managed runs require the model's extra environment to set
`DS4_STREAMED_DRAFTERS=1` in addition to the existing model drafter selection.
This does not change resident defaults or GLM's existing embedded MTP.

| Target | Streamed drafting and verification |
| --- | --- |
| Muse Spark | DFlash 2 on single, co-prefill, tensor and pipeline placements. The leader/coordinator drafts; pipeline workers return only the capture columns for their layers. Streamed tensor workers do not open the drafter. |
| GLM-5.3 Flash | DFly2 (default) or DFlash 2 on single, co-prefill, tensor and pipeline placements. The leader/coordinator drafts; pipeline workers return only the capture columns for their layers. On a whole target, embedded MTP can still propose one token when the checkpoint has NextN weights; only the chain/window requires a resident target. |
| GLM full (`glm-dsa`) | DFlash 2 on the released single placement. Embedded one-step MTP remains available on compatible checkpoints with NextN weights. |
| DeepSeek V4.1 Flash | DFly2 on single, co-prefill (streamed leader with resident helper) and tensor placements. The tensor leader drafts. The product's sliced pipeline requires resident target layers. |
| DeepSeek V4 Flash | DSpark on single, tensor and pipeline placements (parked). The leader or pipeline head drafts. The head's slice must contain the support file's capture layers. |
| HY4-Flash | Resident runs use DFly2 on single, co-prefill, tensor and pipeline placements; SSD-streamed runs run without the drafter. |
| Qwen3.8 Flash | Its MTP weights are embedded; the model's target loader does not support SSD streaming. |

The memory limit is per rank. Before choosing expert-cache slots, the engine
charges the target's resident pages, the drafter's mapped tensor pages on the
rank that drafts, other companions, the target prefill reserve, and target and
drafter state for every planned session. A draft ring or capture slab is
always private; only a compatible prefill workspace can be shared. The
rank refuses startup if its planned sessions and minimum executable expert
cache cannot fit. `--memory-ceiling-bytes` supplies the exact ceiling without
rounding it to MiB. `--batched-session N` reserves that count up front on
workers as well as the server. GLM and Muse pipeline workers open the
companion for its capture layout but do not map its weights for execution.

In V4.1 co-prefill, the helper keeps its layer slice resident and the target
leader streams. The final drafter-window tokens prefill on the leader so it
captures all of the drafter's target layers.

External drafts on a streamed target use the ordinary one-token target
verifier, including when requests take turns in batched serving. This path
does not save target decode work; compare with drafting off before changing
the default.

## DeepSeek Flash: DSpark

DSpark is a separate support GGUF, not a standalone language model. It proposes
up to five future tokens. Match its checkpoint to the main model:

| Main checkpoint | Download | Support file |
| --- | --- | --- |
| Flash 0731 | `ds4f-dspark` | `gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf` |
| Flash Vision Experimental | `ds4f-vision-dspark` | `gguf/DeepSeek-V4-Flash-Vision-Exp-DSpark-support.gguf` |

For the 0731 Q2 model:

```sh
./download_model.sh ds4f-q2
./download_model.sh ds4f-dspark
./ds4 --dspark --mtp-model gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf
```

For Vision Experimental, substitute its matching main model and support file.
Do not mix the two checkpoints. DSpark is not supported for PRO.
The same flags work in `ds4-agent` and non-batched `ds4-server` requests.

The support file adds its own weights plus runtime state. On Metal,
the main model can be resident or SSD-streamed. DSpark replaces the legacy
one-stage MTP drafter for that run; the two are not stacked.

On Metal (one machine, model resident), a DSpark block is verified in one
pass whose rows are bit for bit the rows ordinary one-token decode produces:
each layer is cut into phases, the stages between the cuts run over every row
at once (the weights read once) and the rest run row by row side by side, and a
rejected tail is rewound through the compressor frontiers saved before any
rejected row that pooled. Greedy DSpark therefore writes ordinary decode's
text; `tests/deepseek_dspark_identity.sh` checks that at several confidence
thresholds and on an 8K-token prompt. The seed joins the block, short drafts
are not sent to one-token decode, the scheduler stays off and the confidence
threshold defaults to 0.8 for greedy requests and 0.7 for sampled ones, each
measured best for this verifier. Sampled requests under exact sampling keep
each draft by the shared rule below; without it, the opportunistic path. The drafter attends over the last n_swa (128) rows of its support
cache, as the target's uncompressed layers do (over the whole cache after a
long prompt it drafted nothing), and every committed token's row joins that
cache, a cycle without a verify included. How much it gains follows the
prompt: measured on the M5 Ultra (V4 Flash Vision Experimental, 2026-10-10),
an 8K-token prompt of 19th-century Italian prose was accepted 1.8 tokens a
cycle against 3.0 on code.
`DS4_DSPARK_METAL_EXACT_ROWS=0` restores the old one-token checks, and they
remain the path for multi-tier and SSD-streamed Metal runs. On a tensor world
of two or more ranks the block's rows go through each layer batched on every
rank and the leader judges them with the same exact verifier: the pair's plain
decoding, this verifier and the one-token checks wrote one text, and the
verifier was the faster (measured on the pair, 2026-10-13: 59.9 / 71.7 /
83.4 t/s against 52.7 / 58.1 / 64.6). `DS4_DSPARK_TP_ROWS=0` and `DS4_DSPARK_TP_EXACT=0`
turn the two off.

On a pipeline (`--dspark` on every stage, the support file on the head stage
alone) V4 drafts through the core's pipeline cycle (`ds4_spec_pipeline_cycle`),
as V4.1 and Qwen3.8 do. The head stage holds the drafter and drafts after every
step from the target features its own layers captured: in its one-row step, in
its verify rows and in its prefill chunks, with the drafter's cache seeded from
the last prefill chunk at the first step after it and one row added for every
committed position. So the head must hold every layer the drafter reads (the
file's `dspark.target_layer_ids`, 40, 41 and 42 as the converter writes them by
default); a head that does not hold them drafts nothing and says why (`this
stage answers without drafts: V4 draft: the drafter reads layer 40, outside this
stage's layers 41:42`). The coordinator sends the token in hand
and up to five drafts as rows; every stage verifies its own layers with the
verifier one machine runs (the phased rows, or the per-row exact one where the
phased rows do not fit), each row on the one-row step's kernels and saving its
compressor frontier, and puts its state back to the kept rows
(`spec_frontier_commit_prefix`, over the stage's own layers); the head judges
the rows and drafts again. Its check is that greedy drafted text equals the
same split's drafting-off text.

The scheduler can back off when drafting is unproductive. Defaults select the
fast paths; diagnostic environment variables are not needed for normal use.
Recorded comparisons are in [the QA guide](../QA_BEFORE_RELEASES.md).

`--mtp-draft` controls legacy autoregressive MTP, not the DSpark draft width.

## DeepSeek V4.1 Flash: DFly2

DeepSeek V4.1 Flash's drafter is **DFly2** (`./download_model.sh ds41f-dfly2`,
`DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf`, Apache 2.0, converted from
`AngelSlim/DS-V4.1-Flash-DFly2-B6` via `recipes/dsv41-dfly2/dsv41-dfly2.sh`):

```sh
./ds4 -m gguf/DeepSeek-V4.1-Flash-Q2.gguf --dflash --mtp-model gguf/DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf
```

Three sparse MoE draft layers (`MXFP4` routed experts, `Q8_0` attention, `Q4_K`
dense/AC matrices) share target DSA layers 28, 32 and 36 KV and top-512 indices
across Single, Tensor, Pipeline (N >= 2), Co-Prefill, vision, SSD streaming,
exact sampling, and batched sessions, with a cached `Q4_0` draft head and
GPU-side softmax confidence early-exit (`DS4_V41_DFLY_CONF_KEEP=0.30`,
`DS4_V41_DFLY_CONF=0.55`). It replaced the earlier DSpark drafter on V4.1.

### DeepSeek V4.1 exact verify window (and historical DSpark notes)

V4.1's exact verifier runs the token in hand and up to five drafts as rows of
one session on the one-row step's kernels: the core's verify window
(`ds4_spec_window_cycle`), with V4.1's plain step, forward, rewind and drafter
as hooks. Its rewind has a cost V4's does not. V4.1's window ring is exactly
the window's 128 rows, so a rejected row at p + k overwrites slot p + k - 128,
which the next query at p + j < p + k reads; V4's ring holds the window and a
prefill chunk, padded to 256 rows, so its rejected rows land where nothing
reads them. So V4.1 saves the slots a verify will overwrite before its forward
(up to seven a layer, in two spans) and puts back the rejected ones, with the
pooled pairs of its three ratio-2 caches (an even row's pair as its publish
left it), the Engram history (re-hashed from the kept tokens), the position
and the logits. The compressed and index rows a rejected row appended sit past
the kept frontier's count and are rewritten before anything reads them.

A verify step's rows pick their compressed rows in one indexer pass a layer,
on by default (`DS4_V41_VERIFY_INDEX_ROWS=0` restores the per-row chain):
`ds41_attention_rows` projects every row's index query in one call,
`ds41_index_select_rows` scores all the rows through one scorer
(`ds4_gpu_core_indexer_score_rows_q_tensor`), then takes layer 20's blocks,
the mask and the 512-pick for all rows, each row's scores and picks the
one-row chain's bits (`test_deepseek41_metal --index-verify-rows`). The head
weights run the one-row projection per row into each row's own weights unless
`indexer_proj` is Q8_0; every V4.1 file's `indexer_proj` is F16, so every
file's head weights take the per-row call. On the V4.1 MXFP4 pair it decoded
9.7% faster at 32K code and 8.2% at 128K code, 4.6% at 32K prose and 3.0% at
8K code (Benchmark, temperature 0, four arms off/on/off/on, 2026-11-08),
every text and draft count equal.

The drafter's semantics were read from vLLM's V4.1 DSpark source and NeMo
AutoModel's documentation where V4's code could not say (2026-10-25):

- each target feature is a layer's stream averaged over its four copies and
  rounded to BF16, then `fc` and `enc.output_norm`;
- each draft layer's context KV is its own kv_norm(wkv(main_x)), with no HC
  mix or attention norm before it;
- the block is the anchor token then mask tokens, each query seeing the
  128-row window before its anchor and every row of its block (not causal
  inside it);
- the draft streams are collapsed with the last FFN pre-mix, not averaged;
- the logits are the target's head after the file's `output_norm`, plus the
  Markov bias.

Where the feature is taken is a switch, because the sources disagree: vLLM
takes the stream entering layers 37-39, V4's Metal code the stream leaving the
layer (`DS4_METAL_V41_DSPARK_CAPTURE=after`). Entering is the default: measured
on the Studio alone (Q2, 2026-10-25) it drafted more (2.75 against 2.35 tokens
a cycle on the code prompt), and it is what a pruned prompt sweep keeps for its
last 128 rows. The verifier is exact either way. The cumulative draft rule's
threshold is 0.3 (`DS4_V41_DSPARK_TAU`). No page read says what the noise
token's id is (the file's `tokenizer.ggml.mask_token_id` is V4's) or what
`sample_from_anchor` means.

## GLM: built-in MTP

GLM's draft block is already in its main GGUF:

```sh
./ds4 -m gguf/GLM-5.3-Flash-Q2.gguf --mtp
```

`--mtp-timing` also enables it and prints acceptance and timing counters.
The current GLM cycle commits up to two tokens. No external support file is
needed, and ordinary decode remains the default.

On Metal, GLM MTP automatically backs off after sustained low acceptance and
uses ordinary target decode from position 32768 onward by default
(`DS4_GLM_MTP_LONG_CONTEXT_DEFAULT`). The cut was 2048 when this was written,
where the measured GLM-5.3 Q2 verifier was flat or slower across code, copy,
JSON, and prose.
No environment variable is needed. `DS4_GLM_MTP_NO_SCHEDULER=1` restores the
legacy always-on policy for A/B work, while `DS4_GLM_MTP_STATS=1` prints
aggregate counters without changing decisions. Do not use `--mtp-timing` for
throughput measurements: its per-cycle synchronization and logging are
intentionally diagnostic.

On a GLM-5.3 Flash pipeline (`--mtp` on every stage, N >= 2), the head stage
binds embedded layer 45 and `token_embd.weight` and drafts two tokens a cycle
through `ds4_spec_pipeline_cycle`, while every stage verifies up to three rows
and supports exact sampling and vision. When a GLM-5.3 Flash DFly2 drafter file
is supplied with `--dflash --mtp-model`, DFly2 runs by default across solo,
tensor pair, and pipeline (`DS4_GLM_DFLY2=0` falls back to embedded MTP).

## GLM-5.3 Flash: DFly2

GLM-5.3 Flash's default external drafter is DFly2
(`./download_model.sh glm53-dfly2`, `GLM-5.3-Flash-DFly2-Q4_K.gguf`,
built from `AngelSlim/GLM-5.3-Flash-DFly2-B6` under Apache 2.0 via
`recipes/glm53-dfly2/glm53-dfly2.sh`):

```sh
./ds4 -m gguf/GLM-5.3-Flash-Q4_K-AttnQ8.gguf --dflash --mtp-model gguf/GLM-5.3-Flash-DFly2-Q4_K.gguf
```

Three sparse MoE draft layers (128 routed experts, 3 active, 1 shared expert)
pair with target DSA layers 35, 39 and 43, reading those layers' cached KV and
top-2048 indexer selections with zero drafter KV cache and zero drafter prefill.
Block size is 6 (`slot0` hidden fusion + intra-block hidden and attention
correction), with a full-vocab Q4_0 draft head and cost-adaptive verify window
(`ds4_spec_window_step` on solo and tensor worlds; head-stage adaptive depth
1..5 in `ds4_spec_pipeline_cycle` on pipelines of N >= 2 stages whose tail
holds target layers 35, 39 and 43). Exact greedy verification and exact
rejection sampling hold in every mode, including vision and batched sessions.

## Full GLM-5.3 and Muse Spark: DFlash 2

DFlash 2 drafts a block of rows with a small drafter that reads the target's
own hidden rows, and the target verifies the block in one pass. It is exact:
greedy DFlash writes one-row decode's text, which every measurement in
[PERFORMANCE.md](PERFORMANCE.md) checks. The drafters are published as BF16
checkpoints, and the engine reads a Q8_0 file converted from them:
`./download_model.sh glm53full-dflash2` builds GLM-5.3's here,
`./download_model.sh muse-spark-dflash2` downloads Muse Spark's as published in
`jucee/Muse-Spark-Open-DFlash2`, and the recipes in `recipes/` build either:

```sh
./ds4 -m gguf/GLM-5.3-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K.gguf --dflash --mtp-model gguf/GLM-5.3-DFlash2-Q8_0.gguf
```

The full GLM-5.3 takes `GLM-5.3-DFlash2-Q8_0.gguf` the same way. A block is
four rows (`DS4_DFLASH_BLOCK`). The full GLM-5.3 stops a block where the
running product of the drafter's confidences falls below 0.5, since a
verified row cost it about 15 ms when the cutoff was set (2026-10-09); Flash verifies the whole block
(`DS4_DFLASH_CONF` sets the cutoff, 0 for the whole block).
`DS4_DFLASH_STATS=1` prints the cycle accounting. The app
turns DFlash on for a GLM or Muse Spark entry that names a drafter file.

Across machines: on a tensor world the leader drafts the block and sends it,
and every rank verifies it (`DS4_GLM_TP_LEADER_DRAFTS=0` has every rank draft
it itself); on a pipeline the coordinator drafts and the stages verify the
block as one span, one round trip carrying the verify and the commit.

The drafter itself is shared code (`ds4/core/ds4_core_dflash.c`, its kernels
in `core_dflash.metal`): the captured rows, the drafter's ring of keys and
values, the draft pass and the path selector. A family supplies its target
embedding and head to the draft pass, captures the residual stream after each
of the drafter's target layers, and commits the rows it keeps.

Muse Spark's drafter is DFlash 2 as well (`./download_model.sh
muse-spark-dflash2`, converted from nvidia/Muse-Spark-Open-816B-A42B-DFlash2
under the NVIDIA Open Model Agreement): five layers 8192 wide, reading the
residual stream after target layers 3, 19, 31, 47 and 59. Its head multiplies the target's logits
by 0.1768 and softcaps them at 20, as the target's own head does; the
converter carries both into the file (`dflash2.output_multiplier`,
`dflash2.final_logit_softcapping`) and the draft pass applies them to the
candidates' scores before the selector reads them. The drafter's input is the
target's embedding without Muse's parameter-free norm, as the checkpoint was
trained. Muse drafts through the core's verify window
(`ds4_spec_window_cycle`) on one machine, where the window's depth rule picks
how many of the block's seven drafts a cycle verifies; on a tensor world the
leader drafts and its ranks verify the rows it sends (`ds4_tp_send_verify`),
and when the leader decodes alone the window runs on it as on one machine.
With the row split on (`DS4_MUSE_TP_ROW_SPLIT`) every rank holds the drafter: a
prompt chunk split by rank captures each rank's own rows, which the leader
gathers (`ds4_rows_gather`) before it commits them; without it a worker holds
none. With a drafter, a co-prefill helper stops one drafter ring (the drafter's
window, or 4096 rows without one) short of the prompt's end and carries
nothing, so the rows the drafter attends to run on every layer on the decoding
machine, where all its target layers are captured and committed; the rows of
chunks the helper ran fall outside the drafter's ring. On a pipeline the
coordinator drafts and every stage verifies the span
(`spec_dflash_pipeline_cycle`), each stage holding the drafter's state to
capture its own target layers. When all target layers are on the coordinator
(for example, Muse Spark split at `0:59 | 60:output`), the result carries no
remote capture bytes. The coordinator still validates the logits result
before committing the span's rows, or holding a single row when the family
moves capture rows. A verify's verdict still commits only the kept prefix,
with or without remote captures.

`DS4_MUSE_VERIFY_HEAD_SUBMIT=1` in the model's `extra_env` opts into submitting
the resident final pipeline worker's multi-row verify layers without a CPU wait
before encoding the GPU-only head. The worker must have the output head and
receive hidden rows without returning any. The head reads the same directly
bound, tracked Metal buffer the layers write. Both command buffers use the
same `MTLCommandQueue` and retain their encoded resources. Metal's
[resource hazard tracking](https://developer.apple.com/documentation/metal/mtlhazardtrackingmode)
orders the write and read; queue start order alone is not a completion fence
(`mtl-hazard-tracking-default`, `mtl-hazard-tracking-mode`,
`mtl-cb-commit-start-order`, `mtl-cb-strong-references` in `docs/SOURCES.md`).
The head still waits for both buffers and checks their status before reading
logits. Hidden handoffs, TP gates, and debug readbacks still wait at their
existing boundaries. The setting is ignored with SSD streaming, TP, untracked
model buffers, or unretained command buffers. It is off by default; the
existing timed Benchmark rows reached the path but did not measure the
recoverable submission gap.

Muse Spark's checkpoint saves target KV, not DFlash captures or the drafter's
ring. Installing a checkpoint alone, on a tensor rank or on a pipeline stage
discards the old ring, held captures, and pending proposals even at the same
token position. A lookup that changes no state keeps them. After restore, the
drafter can use only the new rows captured from the appended suffix and decode;
the target can still attend to the entire restored prefix.

The tensor leader's private handoff to leader-only decode is not a checkpoint
replacement: it reloads its own snapshot to gather the other ranks' target
KV heads. A successful handoff keeps the draft context it already has; a
failed handoff after a partial load invalidates the target and draft context.

Sessions decoded together capture each row for its own session and commit it,
on Muse and on GLM, so a session's drafter keeps its context through a batched
step. A verify keeps decode's kernels (the row-exact cap), so the kept rows
are the bytes one-row decode makes. On Muse a verify block of up to eight rows runs each step with
the arithmetic one-token decode gives each row: the decode-rows-exact Q8_0/Q6_K
projections at the rank's own head widths; the rows' rope, K/V store and one
mask (the window on a sliding layer, the causal mask on a global one), then
decode's own vec attention kernel over all the rows in one dispatch
(`ds4_gpu_core_attention_decode_rows_tensor`, a threadgroup a row and head);
the narrowed router's rows; Q4_K experts' gate/up a row at a time; and a tensor
rank's output k-slice a row at a time. The prefill forms (an f32 router of T
rows, the tiled flash-attention kernel, T-row matmul reductions) round
differently and pick a different argmax at some rows. A Muse file whose dense
weights are not Q8_0 or Q6_K on whole 256-blocks decodes without the drafter,
since only those have the exact rows.

Muse's window asks the drafter for the depth it will offer and nothing more
(`block_drafts`): a pass runs 2, 3, 4, 5, 6, 7 and 8 rows at offered depths 1
to 7 (the parent's row plus the drafts; the head reads them in Q6_K chunks of
at most four rows); a shadow pass at a pipeline asks for the whole block and
offers nothing. With `DS4_SPEC_WINDOW_SPARE=1` the pass also asks for one
draft for the check on the verify's next token and one spare, at most the
block's seven (4, 5, 6, 7, 8, 8 and 8 rows); when the verify keeps every
offered draft and its next token is the stored next draft, the next cycle
offers the stored spare without a pass, and that cycle enters the cost table
with the time of the pass it reused, so every depth's cost holds one whole
pass and reuse never makes a depth look cheaper than drafting it costs. The
spare is off because the wider pass cost more than the passes it saved (the
Studio alone, 2026-11-15, 8K prompts, three trials each: 30.77 and 30.10 t/s
without it against 30.07 and 29.43 with it).
Alone, on tensor ranks and at a pipeline coordinator, Muse takes the cost rule
(`by_cost`; `DS4_SPEC_WINDOW_DEPTH=rate` or `=N` overrides it), whose search measures depth 1
first and climbs one depth at a time while each measures more expected tokens
a millisecond than the one below; a depth past the stop is measured only by
the probe one deeper than the best every eighth cycle. Like every window it
leaves its first verified cycle untimed (its keeps still count), so one slow
first cycle, cold pages after an install, cannot price a depth out of drafting
until a forced draft measures it again. Each draft's chance of
being kept is a count that fades by 0.95 for every token the window passes,
with the shallower draft's chance as its prior, so a fall in the keep rate shows
within a few cycles and a depth the rule stops offering does not keep the
unlucky samples that stopped it. In every mode a guard measures what drafting
realises: each drafted cycle's wall time, with what the plain step after it
took over the plain average, against the tokens its depth was expected to
give. Once 16 cycles cost no less a token than a plain step, the window steps
alone and drafts only in trials of 8 cycles, after 64 and then every 128 plain
steps, each trial waiting for the first step on which the rule would draft; a
trial 2% cheaper a token than a plain step reopens the rule. At a pipeline the
guard also closes when the cycles cost 5% more for each token kept than a
plain step. A guarded window pauses every 32nd drafting step whatever drafting
gains (two plain steps at a pipeline, the second feeding the plain average;
off a pipeline the step after a verify feeds it), one step's sample and the
after-step excess are capped at twice the average so a replayed stage failure
timed as a step cannot set the price, and a new request, restore, rewind or
invalidation clears the pending after-step and brings a back-off of 128 down
to 64. Alone, on a tensor pair, under Co-Prefill and in batched launches the
window otherwise runs the shared rule (except that a window drafting more than
1.5 times faster than plain also pauses one step in 32): it steps
alone when no depth beats a plain step and forces a draft of the rule's depth
(no deeper than the best measured) once the plain steps since the last are
worth 333 times the least loss it expects, after eight to 64 plain steps,
its outcome counting twice. Only a pipeline coordinator prices the plain step
by a slow average (so a decode overlap's kept guesses count, and the unguessed
step after a verify does not set it), an unmeasured depth by the marginal row
it has measured with the pass counted, asks a depth it climbs to only when
that depth itself beats a plain step, and resumes drafting only at 3% over a
plain step. It does not force drafts: it probes with shadows, a draft pass run
right after a plain step's row is sent in place of the decode overlap's guess,
nothing verified, its drafts scored against the tokens the next plain steps
produce. Every count fades by 0.9 before a shadow is scored, so old evidence
cannot hold a session alone for good; the gap is the smaller of 1000 times a
shadow's measured price and 333 times the least expected loss, halved for each
shadow in a row whose first draft matched, down to eight plain steps (128 at
most). The reasons (the Studio with the MacBook Pro as second stage,
2026-11-15): drafting nearly every step, two stages' cycles realised 44.6 ms a
token against 43.5 plain while the rule believed they paid, and the
pipeline's prices made Muse alone and the tensor pair slower when they applied
there. At two stages' measured prices a session kept 0.3 or 0.7 makes at least
0.995 and 0.992 of plain stepping's tokens a millisecond, drafting resumes
within 400 plain steps of a rise in the keep rate and stops within 12 verified
cycles of a fall, 150 and 24 at Muse alone's (the `SHARED_GPU_LAYER.md` window
rule). Muse drafts in every mode. At a pipeline
coordinator a plain step captures into feature row p modulo the buffer's rows
and adds it to a backlog of held rows without a ring commit; the next draft
pass, a verify's ring commit, an eval about to write a held row, or the room
made after a send when the next row is held commits the backlog in one
multi-row commit, so the step keeps its decode overlap and waits on no drafter
work of its own; pipeline sessions stepped together
(`DS4_DIST_SESSION_OVERLAP=1`) make the same room right after each session's
row is sent, and three stages take the same path. A verify of T rows, and a session batch of
several sessions' rows on one machine, ask the router once
(`ds4_gpu_matmul_f32_rows_exact_tensor` when the file's router has no
narrowed copy) instead of once a row. Each plain step the window
takes on one machine (stepping alone above all) captures the drafter's five
target layers into the feature buffer and leaves the ring's commit to the next pass, any other
forward or a batched step, which commits the whole backlog in one multi-row
commit before its own rows: the drafter then attends to the ring that
committing every step gives. A backlog that would pass the buffer's rows (the
prefill chunk, 2048) is committed by the plain step that meets it, once per
2048 plain steps.

## GLM: putting a verify block's state back

A verify block runs the target over the token in hand and its drafts as rows,
and the drafter's next step needs the target's state after only the rows that
were kept. What a block of T rows at position p changes, and what keeping k of
them must leave:

- Each KDA layer's convolution window (the last three q, k and v inputs, 288
  KiB) and recurrent state (64 heads of 128 x 128 floats, 4 MiB), 34 of GLM-5.3
  Flash's 45 layers. After k kept rows they must be, word for word, what k
  one-row steps leave.
- Each indexer layer's tails (the raw keys and gates of the pool of four not
  yet complete, 4 KiB). A block writes them only for its last, incomplete pool,
  where one-row steps write every incomplete position; the slots that differ
  are never read (a pool is read once its four rows are in), and what must
  hold is the tails today's put-back leaves.
- The KV cache rows and the pooled indexer keys at p to p + T - 1. Those past
  p + k are rewritten by the next block before anything reads them (attention
  reads its own row and the ones before it, the indexer only complete pools),
  so nothing puts them back.
- The rows' hyper-connection streams, head logits and picks are the block's,
  not state. The MTP layer's cache (`glm_graph_mtp_chain_cache_rows`), the
  DFlash rings (`ds4_dflash_draft_commit`) and the session's tokens and position
  take the kept rows after the keep.

The KDA states are put back by swapping. Each KDA layer gets a spare
convolution window and recurrent state. A block of up to eight rows reads the
layer's states and writes the states after its rows to the spares
(`ds4_gpu_glm53_kda_window`), leaving the entry states as they were, and its
preparation keeps the rows' raw inputs in the stash's buffer as it reads them:
no backup of the KDA states, no stash copy. Keeping every row swaps the spares
in, with no GPU work. Keeping k < T rows runs the same two kernels over the
first k rows from the entry states into the spares
(`ds4_gpu_glm53_kda_window_keep`; no weight read but the convolution taps,
A_log and the dt bias), then swaps; keeping none leaves the entry states. Only
the layers the block ran swap, so a stage's slice of the layers swaps its own.
A verify that follows a verify with no keep between, as the speculative
window's later forwards do, swaps the earlier block's spares in first, since
that block kept every row. A session rebuilt after a failed cycle (a reset,
a restore, a stage's reset or seat) forgets an unkept block without swapping,
and so does a tensor leader taking or leaving the whole state. The indexer
tails stay as before, since a rejected row in the next pool overwrites a kept
row's slot: copied before the block (4 KiB a layer), the keys and gates
stashed, and on a rejection copied back and the pool update run again.

Before the swap, the KDA states were copied to a backup before every block
(146 MiB), each layer's raw q, k, v, gates and beta stashed, and on a rejection
the backup copied back and the KDA prefill run again over the kept rows from
the stash. `DS4_GLM53_ROLLBACK_SWAP=0` runs that way again. The swap measured
faster through the app (GLM-5.3 Flash, the Studio alone, 8K prompts, three
trials, texts equal: prose 88.7, 62.4, 58.8 against 89.3, 63.4, 59.8 t/s, code
77.0, 75.8, 75.9 against 77.8, 76.7, 76.8, every trial up, +1.2%), and the
kernel test read 0.26 ms a block that keeps every row and 0.7 ms one that
rejects, at three rows.

It runs on every path that takes a verify block:

- One machine: the MTP chain, the speculative window and DFlash.
- A tensor rank, at any count (the MTP chain and the window): each rank swaps
  its own states, whole heads or its slice of them (the spares are the size of
  the live states). A keep's re-run has no gate, and every rank keeps the same
  rows. A leader decoding alone (`DS4_TP_DECODE_LEADER`) parks its slices and
  takes the whole states; the spares of the slices park with them and the whole
  states get spares of their own, and the parked and whole pointers follow every
  swap.
- A pipeline of two stages with DFlash: the stage's verify
  (`glm_dflash_verify_begin`) writes its slice's states to its spares and its
  commit keeps them. GLM's DFlash verifies on a pipeline only at two stages (the
  coordinator captures for the drafter only when the route has one remote stage,
  `dist_span_wants_captures`, GLM not drafting at every stage), so a deeper
  pipeline decodes a row at a time and never reaches the swap.
- Batched sessions: each session's graph has its own spares and kept rows; the
  sessions take turns on the shared row buffers, a verify and its keep never
  split by another session.

Layers placed on more than one tier do not take a GLM verify block. A
streamed GLM-5.3 Flash target uses ordinary one-token checks with external
DFlash; it does not allocate the batched verifier's spares or rollback state.

A block of more than eight rows (DFlash's sixteen at most, four by default)
takes the backup: the window kernels are the eight-row walk's, and past eight
the prefill runs other kernels. A session whose spares cannot be allocated
backs up for the rest of its life and says so once.

The spares are counted beside the backup in the memory estimates
(`glm53_verify_state_estimate_bytes`: the MTP chain's and DFlash's session
bytes; `glm_kda_spares_range` in the supervisor's planner, byte for byte the
same). What they do not count as allocated:

- A rank whose KDA heads are split is charged the whole heads, 145.6 MiB of
  spares, where it allocates its share (72.8 MiB at two ranks; 50.0, 47.8 and
  47.8 at three), and its backup likewise. Whether the heads split and how many
  each rank takes is decided when the world binds (over RDMA at two ranks,
  `DS4_GLM_TP_KDA_SPLIT`, the measured dense shares), which the planner cannot
  see, so charging the share would part the engine's figure from the planner's.
- A tensor world's DFlash session is not counted (`glm_engine_dflash_on` takes
  a planned world below two).
- The planner charges the spares under `DS4_GLM53_ROLLBACK_SWAP=0` too, where
  the engine neither allocates nor counts them.
- The whole states and spares of a leader decoding alone are not counted, as
  the whole states never were.

`make test-glm53-kda` holds the swap to the backup and re-run and to k one-row
decode steps, word for word in the convolution window and the recurrent state,
at 64 heads with two sessions taking turns on one set of row buffers and at a
tensor rank's slices (32 heads from 32, 22 from 0, 21 from 22, 21 from 43),
2 to 8 rows and every kept count from 0 to T, three blocks a case so the slots
alternate, the spares, the kept rows and the outputs poisoned and their guards
checked; the block's outputs, float and half, equal the backup path's. With
`GLM53_ROLLBACK_TIME=1` it prints, for 2 to 8 rows and each kept count from 1,
the time of a block and its put-back over 34 layers: the backup and rollback,
the swap, and the block alone.

## Qwen3.8: built-in MTP

Both Qwen downloads include MTP and native BF16 n-grams in the main GGUF:

```sh
./download_model.sh qwen38-q4k
./ds4 --mtp
```

Ordinary decode uses the same file with `--mtp` omitted. For non-zero
temperature, add `--mtp-exact-sampling` to preserve the target sampling
distribution. See [Qwen setup](QWEN38_FLASH_NEXT.md).

The cycle drafts one token ahead by default and engages a **second, chained
draft** (one extra nextn-layer step conditioned on the predictor's own
stream, verified in a 3-row pass) while recent first-draft acceptance is
perfect, disengaging after repeated second-draft rejections.
`DS4_QWEN4_MTP_DEPTH=2`, `=3` or `=4` fixes the depth;
`0` (default) is the adaptive policy.

The adaptive policy is the default on a pair as well as on one machine. A
pair's verify block pays its fixed work once whatever its row count, so a
third draft pays more there than alone. One queue on the pair (2026-10-14,
3 x 128 tokens) read depth 3 at +5.8% over the default policy and the Studio
alone at +0.9%; the A B B A that followed read the pair at +1.3% and the
Studio alone at +0.3%, every text equal. The A B B A did not reproduce the +5.8%, so the
default did not change. Depth 4 was slower on the pair (67.4 / 92.0 / 118.6
against 84.8 / 102.0 / 106.2), and so was depth 2.

## Sampling and reproducibility

At temperature zero, accepted drafts must match the target's greedy
continuation. At non-zero temperature the engine's own default is
opportunistic: ordinary tokens use the requested sampling settings, but
matching greedy drafts are accepted directly, which is more deterministic than
ordinary sampling (6-14% lower NLL than drafting off on each family's official
set, 2026-10-27). The app passes `--mtp-exact-sampling` with every drafter, so
a sampled request through the app is the model's own sampling.

Exact mode is speculative sampling's rule. Every drafter here drafts its own
argmax, so a draft is kept with the target's probability of it and the first
one not kept is replaced by a draw from the target's distribution without it
(the residual), as one token at a time would draw. The rule is one function in
the shared layer (`ds4/core/ds4_core_spec.c`, `ds4_spec_keep_sampled`) over
uniforms drawn where the generator is, and p is the request's filtered
distribution (temperature, top-k, top-p, min-p) from rows that are the
one-token decode's own logits. Where it runs: V4's exact verifier on one
machine and on a tensor world's leader; V4.1's verify window on one machine,
on a tensor world's leader and on its pipeline; Muse Spark's DFlash window on
one machine and on a tensor world's leader; GLM-5.3 Flash's and Qwen3.8's
MTP cycles on one machine (their own point rule) and on a tensor world, where
every rank runs the cycle and the leader judges it by the shared rule and
tells the workers its verdict (`ds4_spec_tp_verdict`); and the
pipelines (Qwen3.8, V4 and V4.1 through the core's cycle,
`ds4_spec_pipeline_cycle`, GLM-5.3 Flash's DFlash cycle on its coordinator,
Muse Spark's through `ds4_spec_dflash_pipeline_cycle`),
where the coordinator's draws cross with the verify and the head stage judges
(`ds4_session_stage_judge_sampled`). GLM-5.3 Flash's sampled request drafts
its MTP chain and judges every row in order (`ds4_spec_judge_rows`, the rule
`ds4_spec_tp_verdict` runs on a tensor world's leader), on one machine and on a
tensor world; `DS4_GLM_SAMPLED_CHAIN=0` drafts one token a cycle on one machine
instead and none on a tensor world. Its DFlash cycle on one machine judges its
block the same way, row by row in order, under `DS4_GLM_DFLASH_SAMPLED=1` until
its rate and distribution are measured; without it, and on a tensor world,
DFlash samples one token at a time, and the full GLM-5.3 drafts nothing on a
tensor world or a pipeline until its verify there is exact.
`DS4_SPEC_EXACT_LOG=1` prints the drafts kept against the mean target
probability of them, which agree within the binomial error when the rule runs
as written; that the output is the model's own is the distribution test's and
the seeded NLL's to show.

A rejected draft's replacement is the next token, and no cycle steps it: the
cycle hands it to the caller's next draw (`ds4_spec_hold_next`;
`ds4_session_sample` takes it at the position it was drawn for, and every
eval, sync, rewind and invalidate drops it), and the next drafts come from the
last kept row and the replacement, as a greedy cycle's come from that row's
argmax. The replacement is the next cycle's first row, evaluated in its
verify. GLM-5.3 Flash's chain, its DFlash cycle (one machine and the
pipeline), Qwen3.8's cycle (one machine and a tensor world), V4.1's DSpark
window on one machine, the core's pipeline cycle (whose head stage drafts
from the verdict's replacement) and Muse Spark's pipeline cycle hold it. Muse
Spark's window on one machine and on a tensor world steps its replacement as
a plain row, as the window does for a family without a held cycle. V4's exact verifier
still steps its replacement: it evaluates its drafts one at a time, and its
next draft needs the replacement's own features. When every draft was kept,
the caller draws the bonus from the last row; a chain drafted from that row's
argmax and missed by the draw is drafted again from the same row and the
drawn token on one machine (GLM-5.3 Flash's chain), one predictor step
instead of a plain target step. A tensor world takes the plain step: the
server's block rule cuts a cycle's rows on the leader alone, so a cut over
drafts made inside the cycle would part the ranks' row counts.

The core's verify window (`ds4_spec_window_cycle`) holds for a family that
says so (`ds4_spec_window_ops.holds`; V4.1 on one machine,
`DS4_V41_SAMPLED_HOLD=0` steps the replacement as before) and, on a sampled
request, drafts nothing at a cycle's end: whatever the caller draws next -- the
held replacement, the bonus after every draft was kept, the token after a
plain step -- the next cycle drafts from it at its start
(`ds4_spec_window.draw_drafts`), so no block is drafted from an argmax the draw
then misses. The rows the drafter conditions on are the same as before (the
kept rows' features and the drawn token at the next position), and a draft is
a function of the context alone, so the rule's output is unchanged. On the
10-31 Studio timeline (1K prompt, 256 tokens) 48 of 77 sampled verifies were
followed by the replacement's plain step (17.5 ms each under the timeline)
and 38 of 115 drafts were made from an argmax the draw missed (4.3 ms each);
the hold and the drawn-token drafts remove both. `make
test-spec-window-held` runs the window on a synthetic target with rejections
forced, every draft kept, and i.i.d. targets: each position evaluated once,
the held token the next verify's first row, every draft from the drawn token,
and the drawn tokens' frequencies and adjacent pairs against the target
(chi-square); dropping the hold fails it.

The server stops taking a block's tokens at a stop token, after the token
that leaves a tool call and, under exact sampling, after the token where the
call's greedy syntax and its sampled payload change places (entering the
call, each string argument's start and end), and rewinds the session to the
kept end. Where a rewind is in place (GLM-5.x and Qwen3.8 on one machine and
on a tensor world: their families' `rewind_state`) that costs the discarded
rows. Where it is not -- DeepSeek V4 and V4.1, whose compressors do not roll
back, and every pipeline, whose stages do not follow their leader's rewind --
the session was rebuilt from position 0: V4.1's pipeline re-prefilled its 32K
context at each boundary of a tool call and at a stop token inside a block,
decoding its tool calls at 0.2-0.8 t/s (2026-10-28). There the server sets a
block rule on the session around each speculative step
(`ds4_session_set_block_limit`, where `ds4_session_rewinds_in_place` is
false): it runs the generation loop's own thinking and DSML trackers on copies
over the block and answers how many of its tokens may be evaluated. Every
drafting cycle verifies only those rows (`ds4_spec_block_rows`) and does not
run a residual's token past them (`ds4_spec_block_takes`), so the rewind lands
on the live end and returns. Nothing about the kept tokens changes: a greedy
block loses only rows past a stop or a call's end, and a sampled block's
drafts are judged by the same rule over the drafts actually sent. Where the
rule misses, the rewind still runs and the server says so (`rewinding a
speculative block ... rebuilds`); a pipeline coordinator's prefill from
position 0 always names why (`prefilling N tokens from position 0`).
The check is an agent's real work through the app: a long request with tools,
sampled and greedy, and an answer without tools, with the engine's decode lines
read for each (CONTRIBUTING.md, "Test the real workload first").

Greedy speculation writes, byte for byte, the text its configuration writes
one token a step. One machine, the pair and three ranks each have their own
one-token text, because their partial sums meet in their own order;
speculation does not change it. A verify row computes what one-row decode
computes for its token, kernel for kernel: equal text is the test of that,
and a stage dump (`DS4_METAL_GRAPH_DUMP_*`, with `DS4_METAL_GRAPH_FORCE_*` to
give each block decode's own input) is the proof. Accepted tokens keep the
verifier's state, so a verify that rounds otherwise carries the difference
on. On 2026-10-15 every GLM-5.3 verify row sat about 1e-6 relative off
decode's, on one machine and on the pair, while the texts still agreed,
until the pair's parted at the 927th character of 256 tokens; the first
inexact kernel had an exact sibling already in the code.

The one exception is rounding that only a slower kernel could remove. A
path may keep it when a stage dump shows the difference is rounding-sized
(about 1e-6 relative, spread across a kernel's outputs, not O(1) in a few of
them) and located in a named kernel, and the long-fixture score sits within
its spread. The exception, its evidence and the speed the exact kernel would
cost are written in the plan and in the commit that takes it. For DeepSeek
comparisons against the ordinary target-only path, `--quality` or
`--dspark-strict` disable the speculative acceptance path. No promise of
identical output is made across different hardware or execution
configurations.

Session-batched serving uses ordinary target decoding instead of combining
DSpark/MTP with the session batch. See [serving](SERVER.md#multiple-sessions).
