# The engine seam

The supervisor runs one engine: DS4. Everything it knows about that engine — the
programs, the command line, the sentences it prints — used to be written inline
in the server's one C file, next to code that has nothing to do with DS4. It is
one file now, `supervisor/engine_ds4.c`. This
document is the line between the two: what the supervisor owns, what the engine
adapter owns, and what is deliberately left out.

There is one adapter, `supervisor/engine_ds4.c`. The seam exists so that the
contract with DS4 is written down in one file and checked by the E2E suite — not
to make engines pluggable at runtime. An engine is chosen at build time.

## What the adapter owns

**1. Its programs.** Where the server lives (`ds4-server`, beside the supervisor
or a directory up), where the tensor-parallel worker lives (`ds4`, the engine's
other program — its server refuses `--role worker` on a tensor launch), the
working directory the engine must run in (it loads `metal/*.metal` relative to
it), and the environment it is started with (`DS4_QWEN35_KV_REUSE`,
`DS4_DSPARK_STATS`; a variable already set wins). A launch that asks for its
batch lines (`batchLog`, a benchmark of requests at once) gets
`DS4_SERVER_BATCH_LOG=1` and `DS4_METAL_SESSION_BATCH_LOG=1` on the machine that
serves, never on a worker program; where the model's own `extraEnv` names
either, the adapter says the lines are the model's, and the supervisor keeps
writing them to its log.

**2. Its command line.** Given the model path, the context, the port, this
machine's placement and the registry entry, the adapter writes the argv:

- the flag for each registry setting (`spec_prefill` → `--spec-prefill`). The
  registry key and the console's name for a setting stay the supervisor's; the
  flag column moves to the adapter.
- a switch's own settings go only with the switch. The engine turns speculative
  prefill on for any `--spec-prefill-*` option, not only `--spec-prefill`, so an
  entry whose `spec_prefill` is off passes none of its draft settings, even when
  a hand edit or a synced copy left them in it.
- the placement flags (`--role`, `--layers`, `--listen`, `--coordinator`,
  `--transport`, `--tensor-parallel`, `--tp-workers`, `--ssd-streaming`,
  `--co-prefill`, `--co-prefill-serve`).
- the memory guard's ceiling (`--memory-ceiling-mb`), which the supervisor
  computes for the machine and every program the app runs takes. The engine
  compares its planned memory — the sum its `memory: … GiB planned` line
  prints — with it before the model is mapped and refuses with `ds4: memory
  guard: this launch needs N GiB (KV … + buffers … + model …); this machine
  allows M GiB`. A streamed launch keeps its own guard. With batched sessions
  the planned sum counts each session past the first, its cache and its
  buffers (`+ N more sessions X GiB`), and a count that does not fit refuses
  nothing: the guard admits as many as fit beside the first and says so
  (`memory guard: 5 batched sessions asked, 1 fit: each past the first needs
  X GiB beside the first's Y GiB, and this machine allows M GiB`), the plan
  line then counts those, and the server makes that many (`batched sessions:
  5 asked, 1 fit on this machine`). Only the first session, the model and its
  companions refuse a launch. DeepSeek V4.1 holds its sessions to its own law
  the same way, at load and again once its drafter is loaded: a count the law
  does not admit is fitted to the most it admits (`memory guard: N batched
  sessions asked, K fit: V4.1 needs X GiB a session beside Y GiB, and its
  budget is B GiB`), and only one session that does not fit refuses the
  launch, so a launch body that names no `sessionsFit` still serves. Qwen3.8's
  model includes the n-gram table where
  its GPU round keeps it resident (`resident model N GiB (T GiB of it the
  n-gram table the GPU round keeps resident)`) only when every session the
  launch asks for fits beside it; otherwise the table is left out (`memory
  guard: the n-gram table ... does not fit beside the launch's N sessions
  ...`), the sessions are fitted as without it and the round declines, so the
  table refuses no launch and costs no session. The server admits each session before it is
  made at the size the first ones measured, and one that does not fit, or
  that a tensor worker refuses, ends the batch at the sessions made (`session
  K/N: another session needs X GiB on this machine, which holds K-1 and has U
  GiB of its L GiB in use; the batch is the sessions made`). A pipeline's
  stage and a tensor world's worker, which make a session for every one their
  coordinator names, admit each past the first the same way (`... on this
  stage`, `... on this rank`), and a stage makes its session only when that
  session's first request reaches it, so the supervisor gives a pipeline's
  coordinator no more sessions than its plan fits on every machine
  (`sessionsFit`, supervisor/README.md). This is the check a
  launch body built by hand meets: the supervisor sizes only the splits its
  planner makes, and a body that names its own shares reaches the engine as
  written. Two or more ranks of a run on one machine are each held to the
  machine's ceiling divided by how many there are: the leader counts the ranks
  each machine holds from its plan and tells every machine (`ranksHere` in the
  launch body), the share the tensor planner budgets a rank on a shared
  machine. A launch body may pin a rank's share instead (`ceilingPermille`,
  thousandths of that machine's ceiling, the pins of one machine adding to at
  most 1000), as it pins a tensor split. The RAM KV cache (`--kv-mem-cache`)
  lives in the same memory and takes only what the ceiling leaves beside the
  planned sum, the speculative-prefill draft included: a cache asked larger is
  cut to that room and the server says so (`KV memory cache: 20.00 GiB asked,
  6.30 GiB fit beside the 232.70 GiB this launch plans under its 239.00 GiB
  memory ceiling; the RAM KV cache keeps what fits`). Where a disk KV cache is
  configured, the disk keeps the checkpoints instead of a cut RAM cache, and a
  launch planned to the ceiling with no disk cache runs with none.
- which settings travel to which role, and the sentence logged when one stays
  home: speculative prefill stays on the coordinator; MTP and DSpark go to both
  tensor ranks; MTP goes to every stage of a Qwen3.8 pipeline and to no other
  pipeline stage, DFly2 (`--dflash`) to every stage of a DeepSeek V4.1 pipeline
  (its file to the head stage alone) and to both DeepSeek V4.1 tensor ranks
  (its file to the leader alone), and DSpark to
  every DeepSeek V4 stage that does not stream from SSD (a streaming stage
  takes no drafter), its file to the head stage alone (the head drafts and
  judges, every stage verifies the block on its layers); DFlash and
  the file it names go to
  both tensor ranks and to every pipeline stage (the coordinator drafts, every
  stage captures the drafter's rows and verifies the block as a span, and a
  stage that cannot hold the drafter says so itself and decodes without it);
  on `qwen4exp` a tensor split hands `--mtp`, `--vision` and
  `--batched-session` to every rank as it does for the other families, while a
  pipeline hands `--vision` to its coordinator (the stage from layer 0, which
  embeds; a later stage never does); a V4.1, Muse Spark, DeepSeek V4 or
  GLM-5.3 Flash pipeline does the same with `--vision`, and a V4.1 stage leaves
  streaming home as well. HY4-Flash hands `--vision` to every tensor rank
  and to the pipeline stage from layer 0. Its Co-Prefill helper receives
  image embeddings instead and does not take the flag. V4.1's Co-Prefill
  runs the main's own prefill pass in 8,192-row pieces: the helper runs
  layers 0..K-1 of a piece while the main runs K..19, and the decoder suffix
  runs after the last piece.
  The coordinator's stage eval seeds the image rows from the session's spans in
  every family: V4.1 substitutes them at embed time, Muse Spark and Qwen3.8 set
  the graph's spans, DeepSeek V4 takes its own visual embed (its image block's
  typed synthetic token ids are past the vocabulary table, so the plain embed
  dies on them) and GLM-5.3 Flash hands the spans to its forward;
  a tensor worker takes no `--port` and none of the machine's KV-cache flags.
- the machine's engine settings (the KV-cache flags).

The supervisor still owns everything around the argv: the reservation, the
port, the fork, the pid file, the watchers, and the `launch: the engine is
given: …` line.

The same argv with `--print-spans` added is the engine's answer to what that
launch reads of its file: one JSON line on stdout
(`{"spans":1,"size","tensor_data","map","bytes","ranges":[[off,end,"layer"],...]}`)
and nothing opened on the GPU, from a copy that may hold only the header. The
ranges are the union of what the GPU maps (a tensor rank's experts cut to its
window, decode's and prefill's together) and every tensor the engine bound,
whole -- a tensor read on the CPU through the file's mapping, like the token
embedding a later pipeline stage binds, is in it -- plus the header and the
tables read with `pread` at run time (Qwen3.8's n-grams, V4.1's Engram rows),
labelled by layer (`header`, `token`, `0`.., `output`, `disk`, `global`). It
refuses what the launch would refuse, in the engine's own sentence, and SSD
streaming outright. A worker keeps only those ranges (`supervisor/README.md`,
"A worker keeps only what it maps"), and the engine started on such a copy
checks `<model>.slice` beside it: a range it reads that the list lacks ends the
start with `this copy of … is a slice without N bytes this engine reads
(layers …)`.

**3. Its events.** The adapter reads the engine's own JSON frames on the status
channel the supervisor hands it at fd 3 (`DS4_STATUS_FD`), each framed by a
four-byte length, and says what each means. No line of the engine's output is
read for a decision: its sentences are for a person at a terminal, and the
supervisor forwards them to `/logs` unchanged.

| Event | Fields |
|---|---|
| the run's memory plan, its context, and the memory held resident | `memory`: `kvGiB`, `buffersGiB`, `residentGiB`, `ctx` |
| a table the engine reads, and how | `table`: `what`, `read` (`memory`, `ssd`, `ssd uncached`, `leader`), `gib` |
| a pipeline's time a layer, per stage | `stageRates`: `count`, `s0`…`s15`, each `[first, last, ms]` |
| a Co-Prefill prompt's chunks and what each side spent | `coprefill`: `chunks`, `rows`, `totalMs`, `helperMs`, `helperLayers`, `leaderMs`, `leaderLayers` |
| tensor link transport | `link`, `shape: "up"`: `rank`, `world`, `transport` (`rdma` or `tcp`), `gateTimeoutMs` |
| tensor link device | `link`, `shape: "device"`: `device` |
| tensor link layer and rate, one per cable's device | `link`, `shape: "device"`: `device`, `layer`, `lanes`, `gbps` |
| a cable a link opened, and both its ends | `link`, `shape: "cable"`: `rank`, `peerRank`, `cable`, `device`, `mine`, `peer` |
| a cable a link found and left, and why | `link`, `shape: "unused"`: `rank`, `peerRank`, `cable`, `found`, and `mine` for a port with nothing connected (`found` 0) |
| tensor link fell back, and why | `link`, `shape: "fallback"`: `why` |
| a rank's waits at the gates for one prompt | `link`, `shape: "gates"`: `tokens`, `rank`, `world`, `gates`, `longestMs`, `longestLayer`, `longestGate`, `sumMs`, `spanMs`, `boundMs` |
| tensor balance feed, the bind (the planner's expert cost) | `balance`, `shape: "holds"`: `rank`, `world`, `first`+`count` of `n` experts, `topk`, `layers`, `bytes` an expert a layer, `gbps`; a prompt's own table as `pfFirst`+`pfCount`, its attention as `attnFirst`+`attnHeads` of `attnTotal` in blocks of `attnBlock`, a prompt's prefill attention as `pfAttnFirst`+`pfAttnHeads`, the rows switch as `rowsSwitch` and `rowsDefault`, and a mapped table as `mapFirst`+`mapCount` |
| tensor balance feed, decode (the planner's decode split; points of different pass sizes are not one event) | `balance`, `shape: "compute"`: `us`, `tokens`, `attnUs`, `ffnUs`, `rowsPass` |
| tensor balance feed, prefill (the planner's prefill split) | `balance`, `shape: "prefill"`: `us` a row a layer, `rows`, `attnUs`, `ffnUs` |
| tensor balance feed, prefill by rows (the planner's rows table and prefill experts of a run that cuts its chunks by rows; once a prompt, over the layers each rank had part of the rows) | `balance`, `shape: "prefillRows"`: `own` of `total` rows, `tailMin`, `rankMin`, `handoffMs`, `stageMs`, `expertMs`, `mixWaitMs`, `partWaitMs`, `layers`, and the plan it ran under as `planEpoch` with `planWeights`+`planExperts` (the hand-offs are the gates before the mix gate: a recurrent state's chain, a cache rows exchange) |
| tensor balance, the plan a chunk of a prompt ran under | `balance`, `shape: "plan"`: `rank`, `world`, `epoch`, `chunk`, `weights` of `weightsOf`, `experts`, `layers`, `rows` |
| tensor balance, a window of passes | `balance`, `shape: "window"`: `us`, `passes`, `attnUs`, `ffnUs`, `rowsPass`, `epoch`, `experts`, `heads` |
| tensor balance, a move between passes | `balance`, `shape: "move"`: `epoch`, `pass`, `experts`, `heads` |
| a completed scheduler decode step | `decodeBatch`: `count`, `rows`, `nativeRows`, `tokens`, `ok`; optional `verifiedMembers` |
| a logical batch submission completed | `sessionBatch`: `backend`, `rows`, `nativeRows`, `prefillRows`, `family`, `groups`, `firstGroupRows`, `secondGroupRows` |
| a session batch took turns, and why | `sessionTurns`: `why`, once per reason that changes |
| a refusal, and why | `failed`: `code` (`memory` for the memory guard), and for a memory refusal `needsGiB` and `allowsGiB` |
| a request's life, as data | `request`, `phase: "open"` or `"close"`, with the record below |

`sessionBatch` is emitted once by the leader (or local engine) after the
whole batch succeeds. A single submission reports `groups: 1`, with
`firstGroupRows` equal to `rows` and `secondGroupRows: 0`. Staging reports
`groups: 2` with the decode widths in submission order, such as `5` and `4`
for nine rows or `8` and `8` for sixteen. Failed batches emit no success event.
`nativeRows` counts decode members that used a family's native plain-decode
row path, not members run one at a time or through a separate speculative path.
`verifiedMembers` counts sessions completed by grouped greedy verification in
a successful step, regardless of how many proposals each session kept. It is
absent on older frames and when no such session completed. It is not a count
of plain rows, target forwards, or emitted tokens. `DS4_SERVER_BATCH_LOG=2`
prints it as `verified_members` in the engine log; `/requests` does not sum it.
The supervisor counts `Steps as rows` from successful `decodeBatch` events
with `nativeRows == count`. A successful native submission does not count on
its own when other requests in the scheduler step ran separately or failed.
For older `sessionBatch` events without `nativeRows`, the supervisor keeps
the legacy count. The group fields describe host submissions, not physical
graph or kernel widths: a family can tile internally even when `groups: 1`.

An event of a type the supervisor does not know is dropped. The supervisor
keeps the metrics state machine — sessions, requests, samples, peaks, the
request records — and drives it from these events only.

The E2E suite is where a mismatch shows: the fake engine sends each of these
events, and the suite asserts the number each one feeds.

**Its records.** A request is also handed over as data: one `request` event when
the engine takes it (`phase: open`, its id and kind) and one when it ends
(`phase: close`), carrying what the engine measured — the prompt's raw,
evaluated and cached tokens, the prefill's rate, the decode's tokens, seconds
and rate, the drafts' steps and accepted count, the Co-Prefill helper's share,
the speculative prefill's scope and rate, the TTFT and the disk rows' wait. The
supervisor stores that record and serves it on `/requests` and
`/requests/<id>`; a Benchmark row is the record of the request its arm sent, by
that id, so another client's request cannot land in it. The run's own inputs
arrive the same way: `memory` and `table` for the plan the launch sized,
`stageRates` for a pipeline's layers, `coprefill` for a helper's chunks and
`balance` for a tensor rank's share, which is what `tp-balance.ini` and the
planner read.

**Its states.** An engine also says what it is, in its own words and without
being parsed: one framed JSON event per move on the private channel the
supervisor hands it at fd 3 (`DS4_STATUS_FD`), and the same moves as its own
state table (`docs/STATES.md`, "An engine process"). `/instance.engine` carries
what it last said — its kind, its state, its progress, and a failure's code and
the engine's sentence about it — and the supervisor logs each move as
`engine status: <kind> says <state>`. The channel is open for every engine the
supervisor starts; `DS4_ENGINE_STATUS=0` turns it off.

Those states decide. Whether an engine is loading or serving, whether a stop is
being waited for, the two-poll rule that keeps a run ready while a rank
reconnects, and the tensor latches (a leader carrying on alone, a world that
failed) follow the engine's reported state. A child that speaks no channel stays
where it is: nothing decides from its lines. `DS4_ENGINE_STATUS=0` starts an
engine without a channel, for a run whose lines alone are being read by a
person. The
run's readiness is the engine saying it serves, which is also when
`/v1/models` answers.

**Its requests.** A request's figures come from the engine too: on the same
channel it sends one `request` event when a request opens and one when it
closes, and the closing one carries the record — the id the request was asked
with (`X-Request-Id`, minted by the supervisor when a client sends none), the
prompt's raw, cached and evaluated tokens, the time to the first token, the
prefill and decode rates, drafts, the batch path, the helper's share, the
speculative prefill and the disk rows waited. The supervisor keeps that record
in `/requests` and serves it at `/requests/<id>`, and the parsed lines only
supply what the engine does not know: which client asked, and which agent.
Where the two disagree by more than 2% in decode rate or by a token, the
supervisor logs `requests: the engine's record for <id> says …`. A client that
sets `X-Jucee-Timings: 1` gets the same record back as `timings` in the chat
answer, so the console's Benchmark reads figures by id instead of finding the
last record after the fact.

## What the supervisor owns

The registry and its keys, the GGUF reader, the catalogue, the planner, the
cluster, the relay, `/state`, `/requests`, the console it serves. The engine is
reached over its OpenAI-compatible `/v1` routes and its readiness is the
`/v1/models` answer — neither is engine-specific, so neither is in the adapter.

## Left out on purpose

- **The planner.** How a model is split for Pipeline and Tensor, what each
  machine must hold, and the refusals it quotes are DS4's behaviour
  (supervisor/planner.c). With one engine there is nothing to generalise them
  against, and a shape guessed now would be the wrong one. They move when a
  second engine runs across machines. Where a family's engine admits a stage by
  its own arithmetic (V4.1's `ds41_memory_admit`, Muse Spark's
  `muse_memory_admit`) the planner carries a copy of it, because the engine's
  function builds only inside the engine; the console's suite holds the copy to
  the grid the engine prints for itself (`/plan/stage-bytes`).
- **The model registry and catalogue.** GGUF, `general.architecture`,
  `ds4Family` and the `ds4f-*` targets stay as they are.
- **The console's DS4 settings.** Speculative prefill, MTP, DSpark, DFlash and the
  KV-cache fields are DS4's, and the page shows them because DS4 has them.
- **The launcher.** `ds4-server`, the `ds4-server: console …` line and
  `DS4_SERVER` are a contract between the app and the supervisor it ships
  with; they are renamed separately.

## `state.engine`

`/state` called its engine block `ds4`. It is `engine` now, and carries the
engine's name: `{"engine": {"name": "ds4", "server": …, "metrics": …}}`.
