# Inference Across Machines

[README](../README.md)

## Single, pipeline or tensor

The console's `Single | Pipeline | Tensor` control picks one of three ways to
run a model (`docs/TOPOLOGY.md`, "The strategy, and where it runs"). With one
machine only Single is offered.

| | Single | Pipeline | Tensor |
| --- | --- | --- | --- |
| How the model is split | Not split: one machine holds and runs all of it | By layers: each machine holds a range of layers (`0:20`, `21:output`) and only that range's cache | Inside every layer: each machine holds a share of every layer's routed experts and, where its family splits them, of the attention heads and dense rows; the rest of each layer is held and run whole on every machine |
| How a token runs | On one GPU | Through the stages one after another: the first machine's layers, then the next machine's | On every GPU at once, the machines exchanging partial results at gates inside every layer |
| What crosses the link | Nothing | Activations at each stage boundary: one row a token over TCP, and a prompt's chunks of rows over RDMA where a Thunderbolt cable joins the two stages, over TCP where none does | Partial results at every gate, several a layer: over RDMA where a Thunderbolt cable joins two machines, over TCP where none does |
| What it gives | Every feature, and no link to wait on | The most model for the memory: each layer and its cache live on one machine only | Speed: every machine does part of each token's work |
| What it costs | The model and its context must fit one machine | A token takes about as long as all the stages together plus the hand-offs (less what the decode overlap hides, below), so decode runs near one machine's pace and the slower machine's layers weigh most | Every machine holds the parts that are not split, so the model takes more memory in all; the gates want a fast link; work that is not split runs at the slower machine's pace |

Tensor's shares are balanced, not equal: the supervisor sizes each machine's
share of the experts and of the attention from that machine's own measured
time a token, so unequal machines finish each token together, and caps each
share at what the machine's memory holds (`supervisor/README.md`, the
`tp-balance` record and the rows table). A machine that has not run the
model yet gets an even share, or as even as its memory allows, and that run is
its measurement.

**Which to run.**

- **Single** when the model and the context you need fit one machine and there
  is only one, or when the other machines are wanted for another model at the
  same time.
- **Tensor** for speed when two or more machines are joined by Thunderbolt and
  the model fits with every machine holding its share plus the parts that are
  not split. A pair slower than its fastest machine alone is a cost to remove
  ("Why a pair can lose to one machine", below), not a reason to run Single.
- **Pipeline** when tensor cannot hold the run, not for speed:
  - the model is too large for tensor: each layer lives on one machine only,
    so the same machines can hold a larger file than a tensor world, which
    keeps whole on every rank what its family does not split;
  - the context is too long for tensor: a stage keeps only its own layers'
    cache, where a tensor rank keeps the whole of what its family does not
    split (V4.1's KV on every rank);
  - the machines have no Thunderbolt cable between them: a pipeline sends one
    row a token, where tensor would wait on the network at every gate.

**What a mode leaves out.** Some features run in one mode and not another, by
family, and the engine refuses them in its own words. An image prompt is read
in every mode, on a pipeline by its coordinator, the stage from layer 0 that
embeds; a later stage takes no encoder ("V4.1 image input rides on the
pipeline's coordinator (the stage from layer 0); a later stage never embeds and
takes no vision encoder", and the same sentence for Qwen3.8). A later stage
still gets the prompt's image spans when its family reads them past the embed
(`stage.image_spans`: Qwen3.8's M-RoPE positions, V4.1's image router bias and
Engram text mask, HY4-Flash's M-RoPE positions). Each prefill chunk's WORK
frame then carries the span table (`DS4_DIST_WORK_F_IMAGES`: a count word, then
token start, token count, layout, grid width and grid height per span), never
the rows, and the stage binds it through `session.sync_images` for that chunk.
Pipeline spans must be ordered and inside the context; tensor spans must be
inside the sent prompt. In each mode neither grid dimension may exceed its
image's token count. A replayed image turn is kept only when the rebuilt
checkpoint also retains its image identities.
For pipeline replay, the CLI and `ds4-agent` recover rows from live conversation
history by matching token position, token count, and fingerprint, without
encoding the image again.
GLM-5.3 and Muse Spark read spans only at the embed, so their frames carry
none, and a frame without images is the same bytes as before. A V4.1 stage
holds its layers resident ("V4.1 pipeline stages hold their layers resident;
SSD streaming is single-host"). Qwen3.8's batched sessions run its native
batch under tensor parallelism, each layer's FFN gate carrying every
session's row; with the attention or delta split on they take turns ("session
batch takes turns: qwen3.8: the attention split"). `SUPPORT_MATRIX.md` has the
table by model.

**How many machines.** Tensor runs any world from two up; at three or more
every pair of machines needs its own cable for every link to ride RDMA (the
mesh, below). A pipeline takes any number of stages, and more than one stage
can share a Mac.

When Jucee launches a run in a cluster, every engine link authenticates both
ends with a per-run HMAC token (`DS4_TP_TOKEN`, derived from the cluster key;
see `SECURITY.md` and `docs/CLUSTER.md`). Links are never encrypted. A manual
`ds4` launch without `DS4_TP_TOKEN` (64 hex digits, the same on every rank) is
also unauthenticated, so keep it on trusted machines and a trusted network.
Model paths and artifacts must
agree. Update all tensor peers together when changing versions. Pipeline peers
can roll through the checkpoint request-ID change described below without
upgrading together.

Measurements below name their date. "The pair" is the MacBook Pro (M5 Max)
and the Mac Studio (M5 Ultra) joined by Thunderbolt; "the Studio" and "the
MacBook Pro" are each of them alone.

## Tensor parallelism between Macs

This is a world of `N` ranks (`--tp-workers N`, default 2). Each rank keeps
full layers and shards the routed experts: rank `r` owns
`floor(experts/N)` experts and the last rank keeps the remainder, so the split
is exact for uneven counts too. Do not pass `--layers`.
Attention partitioning depends on the model. All GPUs work on the same token
and exchange partial results. This can reduce generation latency, but the gain
depends on the model, link, and comparison setup.

Transport at `N > 2` is the mesh (below): every rank linked to every other,
each link over RDMA on the Thunderbolt cables between its two machines and
over TCP where there are none. For every link to ride RDMA, every pair of
machines needs a cable between them. Mixed builds across ranks are not
supported — run the same commit everywhere.

Two 128 GB Macs are useful for V4 Flash Q4/MXFP4 or GLM 5.3 Flash Q4.
GLM 5.2 IQ2_XXS was another tested capacity setup (parked this release: the app
does not offer it). V4.1 Flash Q2 also runs
on two 128 GB Macs, with disk-only Engram tables.
A larger quant may need larger machines even though its tensor layout is supported.

### Link setup

Use a Thunderbolt cable. RDMA requires an active verbs device with an
IPv4-mapped GID; a working ping alone does not establish that.

```sh
rdma_ctl status
ibv_devinfo -v
```

Addresses must be on the cabled member interfaces, not only the Thunderbolt
bridge. For example, after checking which interfaces are active:

```sh
# Machine A, example member interface en1.
sudo ifconfig en1 inet 10.99.0.2/30 alias
# Machine B, example member interface en6.
sudo ifconfig en6 inet 10.99.0.1/30 alias
```

For the large tested shards on otherwise idle 128 GB Macs, the setup raised
the per-boot GPU wired-memory limit on both machines:

```sh
sudo sysctl iogpu.wired_limit_mb=120000
```

This is specific to that memory configuration. It grants a larger GPU budget;
it does not create more RAM. Check model, context, and system headroom before
raising a limit on your machine.

### Start the pair

Download the same model on both machines. For GLM 5.3 Flash Q4:

```sh
./download_model.sh glm53-q4
```

Start the worker first; it retries while the coordinator loads:

```sh
# Machine B.
./ds4 --tensor-parallel --role worker \
  --coordinator 10.99.0.2 9911 --transport rdma --ctx 8192

# Machine A.
./ds4 --tensor-parallel --role coordinator \
  --listen 10.99.0.2 9911 --transport rdma --ctx 8192
```

The verbs device and GID are selected automatically. If ambiguous, specify
`--rdma-device` and `--rdma-gid-index` from `ibv_devinfo`. Use `--transport tcp`
on both peers when RDMA is unavailable. Do not probe the waiting coordinator
with `curl` or `nc`: it may treat the connection as a worker handshake.

The control channel (below) is TCP to the worker's `--coordinator`, so that
address is on every token's path. On the pair (2026-10-08) a coordinator given
as the leader's Wi-Fi address cost a 6 ms round trip a token (Qwen3.8 decoded
37.9 t/s against 50 t/s over the Thunderbolt bridge). `--coordinator` takes a
comma list tried in order, `--coordinator <cable address>,<leader>.local 9911`:
the direct link's address first, the name last so a pulled cable still
reconnects. Within each name the worker tries IPv4 addresses before IPv6 — the
leader listens on `0.0.0.0`, and a Mac's `.local` name lists IPv6 link-local
addresses first, each of which took the 3 s per-address timeout to fail.

Keep workers running in a terminal or managed session and retain both logs.
Do not treat repeated handshake or RDMA timeouts as successful QA merely
because a retry works.

The coordinator can be `ds4`, `ds4-agent`, `ds4-server`, or `ds4-bench`;
workers run `ds4`. An image prompt's encoder rides on the coordinator, the rank
that embeds: a pipeline hands `--vision FILE` to the stage from layer 0 alone,
because a later stage never embeds and the engine refuses it there; a tensor
world hands it to every rank, each of which embeds the same prompt. Speculative decoding on a
tensor world (GLM and Qwen 3.8 MTP, DeepSeek DSpark) has its own section below.

The app passes every switch below as a model setting (the Models screen's
Runtime card: `on`, `off` or the engine's default), set on every rank's engine
by that machine's supervisor.

### The dense splits

`--tp-dense-shares a,b,...` (or `DS4_TP_DENSE_SHARES`) gives every rank, in
rank order, a weight from which the dense splits cut their heads and rows, the
way `--tp-expert-shares` gives each rank its routed experts. Every cut but the
last falls on a whole unit -- a head, a quant block along K, a mat-vec's rows
per threadgroup -- so no kernel reads half of one; without a table each rank
takes an even share and the last keeps the rest. Every cut of a tensor world
comes from that table on aligned blocks (`ds4_tp_dense_range`), never from
width / world: V4 had never run above two ranks, and at three ranks on the
Studio (2026-10-11) every first decoded token failed on every rank with
`TP shared expert width 2048 is not sliceable`, because the shared expert's
lanes were shared_dim / world (682 at three) and its down K-slice took halves
at any world. Cut from the table on 32-row blocks they are 704 / 672 / 672,
and the same halves at two. The vocabulary slices, once vocab / world rows and
misaligned at three, are cut from the same table for every family.
When there are enough aligned blocks, even a low-weight interior rank keeps
at least one block; the last rank still receives any unaligned remainder.

Both tables travel in the hello and a world whose ranks were given different
tables is refused before the first token, naming both. So do the dense-split
switches (`DS4_GLM_TP_KDA_SPLIT`, `DS4_QWEN4_TP_ATTN_SPLIT`,
`DS4_QWEN4_TP_SHARED_SPLIT`, `DS4_QWEN4_TP_DELTA_SPLIT`; protocol 20): a
split that adds no gate would otherwise run on one rank only, its work counted
twice or never while both ranks agree on the wrong sum.

A split whose default depends on the transport is derived on every rank from
facts the ranks share, never from a rank's own device list. RDMA is active
only when both sides' `rdma_ok` agree (`rdma_active`); a rank that keyed on its
own `rdma_ok` could split while its peer ran whole, and both would agree on a
wrong sum in silence. The intent (`auto`, `0`, `1`) travels in the hello, and
each rank turns it into the split once the transport is settled, after any
fall from RDMA to TCP. The gate schedule the split changes is replaced before
the slab attaches: `ds4_tp_set_gate_schedule` is refused once the slab is
attached, because RDMA receives placed under the old mask would land in the
wrong slot.

Which kernels round a rank's arithmetic travels in the hello too (protocol 58):
each rank sends the classes its GPU layer chose (tensor units on or off, the
HC projection fold on or off, `ds4_gpu_kernel_class`), and every rank prints
both (`ds4-tp: arithmetic: rank 0 tensor units on, hc fold off; rank 1 ...`)
and, when they differ, that the world's output combines both roundings. A
mixed world is announced, never refused or lowered to the slower set: ranks
on different chips already round a matmul differently (an M5 Max and an M5
Ultra, `TESTING.md`), and that sits inside the quality budget, while lowering
a machine with tensor units to its peer's kernels would cost it the speed it
joined the world for. A rank runs the tensor units when its GPU is in the
Apple10 family (`MTLGPUFamilyApple10`, the M5 and A19 series) and the Metal 4
tensor probe compiles there, never by the GPU's name.

**Why a pair can lose to one machine.** A pair slower than its fastest
machine is losing its gain to a cost that does not scale with machines: the
fixed cost each layer pays in gate round trips and the dispatch chain. That
cost is ours to remove, so "single wins" is never a conclusion. Work outside
the routed experts runs whole on every rank, so the slower machine sets the
pace and the faster one waits at every gate. Measured on the pair by
2026-10-12: the M5 Ultra waited about 123 us a gate for the M5 Max; Qwen3.8 on
the M5 Max took about 330 us a layer, of which only about 60 us was routed
experts, so moving experts alone could not bring that machine much under
270 us a layer; and a gate exchange over RDMA with no GPU work took 4-6 us at
the median and 7-9 us at p99, so the wire was not the cause. Splitting the
repeated work (attention, the dense FFN, the shared expert, the head) is what
can close the gap. Each such split adds gates, so it pays only where the bytes
it takes off the slower rank outweigh the gates it adds, and each one is
measured, not assumed.

**DeepSeek V4's heads.** V4's query heads are cut by the dense table on whole
output groups of eight by default, so the table moves a rank's attention an
eighth at a time: on the pair (2026-10-14) 44,20 ran the Studio 40 heads and
45,19 ran it 48, and the balance lay between (each attention gate held one
rank ~20 us either way). `DS4_V4_TP_HEAD_BLOCK=1`, `2` or `4` on every rank
cuts on blocks of that many heads instead, where both attention output
projections are Q8_0 (a group cut between ranks takes its low projection's
K-slice on each, and the expand projection sums the parts at the gate); the
hello compares the value (protocol 50). The ratio-4 layers' indexed attention
had run a rank's heads past the last whole eight outside its threadgroup's
barriers, which is why the four-head blocks (`DS4_V4_TP_PART_GROUP_HEADS`)
were parked; with the kernels fixed, the pair cut at 44 heads scored the long
V4 fixture 0.32712 against the Studio's 0.32777 (2026-10-14).

**DeepSeek V4's indexer in a split prefill.** A V4 prefill chunk on a tensor
world cuts its attention by rows (`TP prefill chunk at P of N rows on rank R,
layer L: attention rows A..B`, with the gate profile on): each rank attends its
own rows, and the gate after the attention output gathers them. The indexer
that picks each row's 512 compressed rows ran on the whole chunk on every rank,
so a rank scored every row of the chunk against every compressed row and used
only its own rows' picks, work that grows with the context. Measured on the
pair (2026-11-03, 8,805 tokens, the MacBook Pro attending rows 0..288 of each
2,048, the encoder timeline with the gates released): the MacBook Pro rank
spent 455 ms of its prefill in the scores and 180 ms in the top-k, the
Studio rank 119 and 45, and the Studio alone 117 and 44 for the whole prompt.
A rank now scores and picks for its own rows only, widened to the scores
kernel's 16-row tile, so every tile it computes is the whole chunk's tile and
every row's scores and picks are the same bits (`make test-dsv4-indexer-rows`;
on the pinned pair every layer's hash and the long-path score were equal with
and without it, 2026-11-03); the ranks need not agree on it, and
`DS4_V4_TP_INDEX_ROWS=0` on a rank scores the whole chunk again. A range of
one tile or less, or the whole chunk, runs the whole chunk. On the pair pinned
at 163,93 / 48,16 / prefill 229,27 (2026-11-03, B A A B) the prefill ran 1,691
against 1,587 t/s at 8,805 tokens and 1,739 against 1,398 at 34,626, and the
late rank at the attention gate became the Studio. The indexer's query and
weight projections still run every row. V4.1 has no such waste to
cut: its heads form needs every row's picks on every rank, and its rows form
runs each rank's rows through its own indexer.

**DeepSeek V4.1's heads** take the same cut on whole groups of eight
(`ds41_tp_heads`), and only whole groups: its low-rank output rounds each
group's sum to bfloat before the second projection, so a group split between
ranks would round two partial sums. Each rank says its heads on its balance
line (`its attention takes heads 0+40 of 64 in blocks of 8`), which is what
lets the planner hand out blocks. Until 2026-10-24 V4.1 cut its heads in
halves whatever the table said. Measured on the pair that day (Q2, experts
222,162, coherent gates, the 1K prompt, 256 greedy tokens, A B B A): heads
32,32 decoded 39.79 / 39.83 and 39.80 / 39.78 t/s and 40,24 decoded 41.08 /
40.99 and 41.09 / 41.03 (+3.1%; at 8K 39.0 against 40.5), the Studio's wait at
the attention gate falling from ~60 to 18 us. The 8K prefill was 1.8% slower
at 40,24 (553 against 563-566 t/s). The long V4 fixture scored 0.88576 at
40,24 and 0.90897 at 32,32, against the Studio's 0.90986. Left to itself, the
planner chose 40,24 on the blocks and decoded 41.22.

**Qwen 3.8's shared expert.** `DS4_QWEN4_TP_SHARED_SPLIT=1` on every rank
splits it: each rank computes its rows of the shared gate and up and its
columns of the shared down (cut by `--tp-dense-shares` on Q8_0 blocks) as
dense projections, and the reduce scales its partial by the shared gate
before the FFN gate sums the ranks'. No gate is added. It needs Q8_0 shared
experts. It is off by default because it was measured on the pair (by
2026-10-11) and did not pay: correct, and 4.5% slower (95.59 t/s off against
91.27 on). Turning it on as a default needs a new measurement.

**Qwen 3.8's prompt rows.** A Qwen 3.8 prefill chunk of two floors or more runs
its per-row stages (the PLE, the mixes, the delta net or attention with their
projections, the steering) on each rank's own rows by default
(`qwen4_graph_layer_rows`), the experts over every row: the FFN-side mix's rows
cross as an all-gather, the partials come back to their rows' owner, the delta
state and conv history go down the ranks and back from the last, an attention
layer's cache rows and block keys go to every rank. The hand-offs are one-peer
gates (`DS4_TP_BIG_SHAPE_PEER`): a hand-off's receiver publishes the gate with
no bytes of its own, and every rank publishes the same gates in the same
order. A gate's kind is carried, never inferred from its size: the gate thread
once told a big gate from a decode gate by its byte count, so a receiver with
nothing to send ran as a decode gate and ended the run at layer 0
(2026-10-13). The rows are cut on 32 by the prefill rows table when the launch
gives one (`tpPrefillRowsShares`, `--tp-prefill-rows-shares`), else by the
dense table — the table the supervisor's planner makes from each machine's own
prefill cost a row — and evenly without either. `DS4_QWEN4_TP_ROW_SPLIT=0` on every rank runs the halves
instead; every rank must be given it alike (the hello compares it). Scored on
the pair (2026-10-13) at 0.12581 nats a token on the Qwen long fixture (the
whole path 0.12575, the Studio 0.12533). The rows prefilled 4,532-4,694 t/s
against the halves' 1,951-2,786 at 8K and 32K (2026-11-09, pinned 476,36 /
46,18 / 512,0).

**Qwen 3.8's prefill experts.** The prompt rows run their experts by the
prefill expert table when the launch gives one (`--tp-prefill-expert-shares`,
`tpPrefillShares` in a launch body) and by decode's table when it does not; the
planner gives one, every expert on rank 0, when rank 0 holds three quarters of
decode's (`supervisor/README.md`).
Qwen's table may give a rank no experts (`512,0`): that rank's FFN-side rows
still go to every rank that holds experts and its rows' partials come back from
them, but no other rank's rows go to it and it returns no partials, so neither
crosses the link. Rank 0 runs the experts over every row whatever its count,
because it also computes the shared expert. The skewed form
(`DS4_QWEN4_TP_ROWS_SKEW`) needs every rank to run experts and is not taken
otherwise. Another family given a zero is refused at load (`none zero`). Why:
at decode's 501,11 every layer of an 8K prompt moved two 52 MB transfers for the
MacBook Pro's 11 experts, the Studio's rows to it and its partials back, most
of the partials zero at top-10 of 512, and the Studio waited 8.3-8.4 ms a layer
at the partial gate for them (2026-11-03).

**V4.1's prompt rows.** A DeepSeek V4.1 tensor prefill runs by rank unless
`DS4_V41_TP_ROWS=0` is set on every rank
(`ds41_graph_prefill_sweep_rows_io`): each rank holds a contiguous run of the
prompt's rows and runs a layer's per-row stages on them, the experts over
every row. The experts' input rows cross as their bf16 high halves (the rows are bf16-rounded, so the
copy is exact; `DS4_V41_TP_ROWS_F32_GATHER=1` sends f32), and the partials
come back to their rows' owner in rank order, through the core's exchange (`ds4_rows_ffn`,
`SHARED_GPU_LAYER.md`): a rank's own rows run through the shared expert while the gathers travel, then
the router and the routed experts run on each peer's rows as they arrive, peers first, and their partials
leave at once, so a peer's partials cross while the rank's own rows still run, rounded to bf16 and sent as
their high halves (`DS4_V41_TP_ROWS_BF16_PARTIALS=0` sends f32); `DS4_V41_TP_ROWS_SPLIT_EXPERTS=0`
runs the router and the experts once over every rank's rows and sends the partials after. Both give the same
bits at every layer on both ranks of the pair and on three ranks (2026-11-04): the peer's partials land in a
buffer of their own (`rows_partial_in`), since the experts' scratch is an alias of `batch.q`. A rank projects its
rows' keys before their queries and hands the last ones its right neighbour's attention reads over the raw
hand-off at once, committing so they leave while it projects the queries; it waits for its left neighbour's only
where its own attention reads them (`ds41_attention_project_rows`). Each rank reads its own rows' Engram rows on a thread from the prefill's start
(layer 14's table from layer 2), as one machine's sweep does; `DS4_METAL_DISABLE_V41_ENGRAM_PREFETCH=1`
reads them between layers. From layer 20 the decoder suffix
keeps only the rows the later layers read (layer `il` the last `1 + (39 − il)·127`). With
`DS4_V41_TP_ROWS_SPLIT_SUFFIX=0` on every rank layers 20-39 run on the tail rank alone: the rank with the largest
share takes the prompt's last rows. By default that pyramid runs across the ranks instead: each rank runs
the suffix rows that are its own, rebuilds the keys of the 127 rows before its first from the previous layer's
residual (`ds41_rows_warm_rows`), and takes those its left neighbour holds over the raw hand-off layers 0-19 use
(`ds41_rows_raw_rows`), so no residual row moves and any cut with 128 rows a rank runs by rank. Layer 20's
compressed and index rows are published once, by `ds41_rows_publish_all` over each rank's own rows, so every rank
holds the same copy whatever row counts its attention runs. A pass then defers
its suffix only when the last pass, cut at its own position, holds layer 20's rows and the 127 before them
(2,541 rows, `ds41_rows_suffix_floor`), and under DSpark rank 0 takes the prompt's last rows; DSpark's features
are captured on rank 0 alone, so rows of its window that sit on another rank go uncaptured (the drafter reads a
shorter context; a line says how many). The
rows are cut on 32 by the prefill rows table (`tpPrefillRowsShares`, which the
planner sizes from each rank's per-row stages), or without one by the prefill
dense table; the heads cut of a chunk that runs by heads keeps the prefill dense
table whatever the rows take. A prompt longer than
one prefill chunk (`DS41_PREFILL_CAP`, 8,192 rows) goes in the fewest equal passes
that fit one, each by rank from where the last stopped (`ds41_rows_pass`); a pass
with more of the prompt after it stops after layer 20's publish and leaves the
decoder suffix to the last, as one machine's encoder-only pass does, and defers only
when the form takes it and the last pass, so a fallback by heads never owes a suffix
(`DS4_METAL_DISABLE_V41_DEFER_DECODER=1` runs every pass's suffix). The rows
passes run in the prefill expert phase, so a rank owns the experts the prefill table
gives it. The form refuses,
and the prompt runs by heads with a `not by rank:` line saying why, when a
pass is past the agreed prefill cap, when a rank would hold under 128 rows,
and, with `DS4_V41_TP_ROWS_SPLIT_SUFFIX=0`, when the tail rank cannot hold the suffix plus 1,024 rows (about 5.3K
tokens on the pair) or under DSpark when the tail is not rank 0, which captures the drafter's features. The split
suffix is the default because the pair's appends ran by heads below that, and by rank they prefilled 22-51%
faster at 1,923 and 3,522 rows on a 32K or 128K context (Q2, 2026-11-08: 1,287 / 1,732 t/s against 1,054 /
1,203 at 32K, 1,118 / 1,534 against 781 / 1,013 at 128K; the Studio alone 1,391 / 1,733 and 1,173 / 1,513), with
the V4.1 official set 0.64% better (paired standard error 0.27%) than its stored previous.

A cold prompt's prefix is stored where both sides of the cut run by rank. The
disk cache stores a cold prompt's prefix and finishes the rest as a second
sync, so the store point decides the passes of both halves. V4.1's answer, on
a tensor world with its rows form on, is the largest 2,048-aligned length at
or under the store length that ends a pass owing no decoder suffix and whose
passes, and the remainder's, all pass `ds41_rows_take` at their position and
rows, on the graph's shares; it answers 0 everywhere else. A 12,305-token
prompt asked to store 10,240 rows stores them: two 5,120-row passes, the first owing its suffix to the second, and
a 2,065-row remainder, all by rank. Before the split suffix, the remainder had to hold the 5.3K rows the tail rank needed:
stored at the 8,192-row chunk it left 4,113 rows, which ran by heads and then in 17 one-row steps (6.46 s against
the Studio alone's 5.35 s), so the store point fell back to 6,144 (a 6,144-row pass and a 6,161-row remainder,
both by rank). A remaining prompt of at most one chunk that the form takes runs
whole, with no 2,048 tail cut (`ds41_prefill_count`), which also leaves a
score request's last pass whole. When no such length exists, or the world is
one machine, the store point is the store length rounded down to the prefill
chunk.

**A chunk is the same on every rank.** The encoder chunk
(`ds41_encoder_chunk_cap`) is the rows one big gate exchanges, and both ranks
run that count. The prefill gate does not wait on the encode thread: it commits
the work up to the kick and the host keeps encoding, so the chunk is the
encoder's own cap. A per-rank timer (a gate budget in milliseconds, since removed) shrank a
long piece from 4,096 rows toward 2,048, and the ranks finished a piece at
different times, so the two caps diverged. Before the sweep the ranks exchange
the cap and both run the smaller one. The by-rank form decides by a cap of its
own, the graph's prefill cap (8,192 rows at a long context, `DS41_PREFILL_CAP`),
agreed the same way, and the heads form keeps the agreed chunk. Every rank is
handed the same pass, so the cap's agreement is what keeps the ranks deciding
alike when a rank's context or switches give it a smaller cap: a rank that ran
by rank alone would leave its peer waiting at a gate. The rows form commits each
layer's gate set as the layer ends, so a pass of up to the cap waits on nothing
GPU-side; a pass past the agreed cap runs by heads in chunks of the agreed
chunk. At 512 rows, the figure an earlier budget answered before a piece had
been measured, a pair hung in the first batch of a run on 2026-11-05 (7 and 3
ms of GPU work, then 5,012 and 5,024 ms on the peer's gate, both killed at
layer 0), and 4,096-row chunks of the same path ran.

Both ranks print `V4.1 TP prefill of N rows at position P by rank:` with each rank's rows and the ranks layers 20-39 run on, eight times a launch,
and the refusals four times, counted apart. It is the default because on the pinned pair (2026-11-03) it
prefilled a 32K prompt at about 2,520 t/s where the heads form read ~1,800 and the Studio alone 2,830, an 8K prompt
at 0.88x of the Studio alone where heads read 0.71x, and scored the same as the heads form on prompts cut from the
repository's documents: -0.07% (standard error 0.32%) on 78 prompts of 5.9-7.2K tokens and +0.16% (0.77%) on 16 of
~30K. Both ranks held byte-identical caches after its prefill.

**A prompt's prefill follows the ranks.** With `DS4_TP_PREFILL_FOLLOW=1` on every rank (off by default; the hello
compares it, protocol 61) a V4.1 prompt's prefill moves its split between the ranks chunk by chunk. The split had
been a launch constant, and a machine's rate is not: on the ds41f-q2 pair (2026-11-09) a pinned pair prefilled
2,868 t/s at 8K at 17:54 and, on the same launch body at 17:55, 1,940 t/s, and 1,743 at 128K, against 2,480-2,680
for the Studio alone; the MacBook Pro's lines read `before the hand-offs 37.036 ms, per-row stages 61.136 ms,
experts 61.803 ms a layer` where they had read 30.4 / 30.7 / 31.0 half an hour earlier, and the Studio's `waits
4.110 ms at the hand-offs, 26.840 ms at the mix gate, 45.595 ms at the partial gate`. Each rank had every figure
and nothing carried them to the other. With the switch off every dispatch, frame and bit is as before.

*The figures.* At the top of every sweep each rank takes and resets its rows window
(`ds4_gpu_tp_rows_chunk_take`, beside the per-prompt report), integers only: its position among the prompt's
chunks, the layers counted, its rows and the chunk's, the rows it and every rank ran summed over those layers, and
per layer the microseconds before the hand-offs, in the per-row stages, in the experts, and waited at the hand-offs,
the mix gate and the partial gate. The per-prompt `balance prefill by rows:` line is the sum of the chunks taken.

*The carry.* A sweep already crosses the 0xC1 barrier three times at its top (the encoder chunk, the carry rows,
the pass cap). The pass cap's crossing carries 84 bytes after the cap (`ds4_tp_agree_min_u32_carry`, the barrier's
payload cap raised from 20 bytes to 88): the rank's figures for the chunk just finished, with the prefill experts
it ran them on, a word made of its limits, and the plan it holds for the chunk about to run, every rank to every
rank over the mesh's links.
A plan is an epoch, each rank's prefill expert count and each rank's rows weight in 64ths. A rank whose peer holds
another plan, or stands at another chunk of the prompt, prints both (`the ranks hold different prefill plans: rank
0 at chunk 2 of its prompt holds epoch 3 (...), rank 1 at chunk 2 of its prompt holds epoch 4 (...)`) and fails
the world there, before a table is cut or a gate sized from either: the hello sees the launch's tables once, and
a plan made after it has no other witness.

*The limits.* The rule's limits are each rank's rows floor and each rank's expert window. The launch's share
tables behind them are the hello's, but two of their inputs are not: `DS4_V41_TP_ROWS_SPLIT_SUFFIX` (the tail is
rank 0 with a 160-row floor with the split suffix, and the largest-share rank with a 3,470-row floor without) and
`DS4_TP_EXPERT_WINDOWS`. An engine inherits its supervisor's own environment under the entry's, and a machine
that does not take the leader's entry launches from its own, so one rank of a world can be given another value.
Ranks with different limits would make different plans from the same figures, so each rank carries a word hashed
from its limits (`ds4_rows_limits_word`) and the plan moves only at a barrier where every rank's word is the
same; otherwise every rank keeps the split it holds, which is the launch's, and says so once a world
(`balance prefill plan: rank 1 of 2 keeps the split it holds: rank 0's limits are not this rank's, whose ranks
keep rows 3470,160 at least and run experts inside 0+297,281+103`). A rank that streams its experts from SSD
never runs by rank, counts no layer, and so moves nothing either.

*When a plan runs.* The Engram read-ahead for chunk c+1 starts at layer 15 of chunk c from chunk c+1's table, so
the plan a chunk runs with is known at the top of the chunk before it: the figures of chunk c-1, exchanged at the
top of chunk c, make the plan of chunk c+1. A prompt starts from the plan the last prompt ended with, since the
machine's state outlives a prompt, and the launch's tables are the plan before any figure (epoch 0, cut by the
launch's table itself). So a prompt of one or two chunks moves nothing, and a third chunk's barrier is the first
that can.

*The rule* (`ds4_rows_plan_next` in `core/ds4_core_rows_follow.c`, its constants in the header beside it), in
integers and in rank order on every rank, from the same exchanged figures:

- A rank's attention-side cost a row is its time before the hand-offs plus its per-row stages over the rows it
  ran; its target is the 64ths of the chunk in proportion to 1 / cost. The cut between two neighbouring ranks
  moves toward its target by at most 4/64 a plan and not at all when the target is within 2/64, no rank's weight
  moves by more than 4/64, and no rank goes under the weight that keeps the family's floor of rows in a chunk of
  the size measured (V4.1: 128 rows and the 32-row cut, and the tail's suffix when
  `DS4_V41_TP_ROWS_SPLIT_SUFFIX=0`).
- A rank's cost an expert is its experts time over its prefill experts; its target is the experts in proportion
  to 1 / cost. A cut moves by at most 1/32 of the experts a plan, not at all within 1/64, and never out of the
  window either neighbour mapped at launch, the union of its decode and prefill ranges: on a launch of 281,103 to
  decode and 297,87 to prefill the cut moves inside 281..297 and stops at either edge. A launch that gives a rank
  no prefill experts keeps its expert table.
- The first chunk of a prompt, a chunk with fewer than 8 counted layers on any rank, and ranks whose chunks
  differ change nothing.

*The window a rank bound.* A rank's expert kernels bind the union of its launch decode and prefill ranges
(`ds4_gpu_tp_expert_range`), which reads the launch's tables only; the plan lives in a table of its own that
only the owned range reads (`ds4_gpu_tp_own_fill`), set at each chunk's top
(`ds4_gpu_tp_set_prefill_expert_plan`). A range outside the bound window is refused there (`a prefill expert plan
is refused: rank 1 of 2 would run experts 84+172 of 256, outside the 85+171 it bound at launch`) and the world
fails, because a kernel indexes an expert from the window's base without a bound. A launch can name every rank's
window instead (`--tp-expert-windows 0+384,257+127`, first+count in rank order, the same list on every rank,
`DS4_TP_EXPERT_WINDOWS`): each must hold its rank's two launch ranges and lie inside the experts, or the engine
refuses to open; the rank then maps, warms and binds that window (`ds4_tp_expert_map_range`,
`ds4_gpu_tp_expert_range`) and its bind line ends `; it maps experts 0+384`. Without the argument the window is
the union, as above. The hello does not compare the list: the supervisor gives every rank the same one, and ranks
that were given different lists are caught only where a plan they compute differs, at the carry's compare.

*What reads the table.* Whether a chunk runs by rank is the launch's table's answer, as before; the plan moves
only the cut. `ds41_rows_table` cuts the chunk being run by the plan in force and the read-ahead's next chunk by
the next plan; the tail stays the launch's, and the parity nudge, the 128-row floor, the drafter's tail rule and
the suffix rule are unchanged. The helpers that weigh later chunks (`ds41_prefill_count`, `ds41_rows_take`,
`ds41_prefill_pass_at`, the cold-store walk, the frontier) keep the launch's table, and a chunk the plan's cut
would refuse is cut by the launch's table on every rank (`balance prefill plan: a chunk of N rows is cut by the
launch's table`), so a plan takes exactly the passes they accepted.

*The lines.* A change prints on each rank, eight a prompt at most: `ds4-tp: balance prefill plan: rank 0 of 2,
epoch 4 from chunk 3 of the prompt: rows weights 44,20 of 64 (were 40,24), prefill experts 0+297,297+87 (were
0+297,297+87); by rank a row cost 12500,31250 ns and an expert 101010,701149 ns a layer, over 20 layers of 8192
rows`. The per-prompt `balance prefill by rows:` line ends with the plan the prompt ended on (`; the plan is epoch
4: rows weights 44,20 of 64, prefill experts 0+297,297+87`).

A changing cut changes which machine computes a row and which partial holds an expert, so bits move within a
prompt and from one run to the next: the switch is opt-in until its scores are in, and a gate that compares texts
or hashes runs with it off. A restored or reused session state is valid under any plan. GLM-5.3 Flash's rows form
(`DS4_GLM_TP_ROW_SPLIT`) crosses the barrier at the top of every prefill chunk of 64 tokens or more outside a verify
block (`glm_graph_forward_indexed_tokens`) and cuts its rows by the plan in rank order (`glm_tp_rows_table`), falling
back to the launch's cut when the plan's does not fit its floor or its index pool's grid; its prefill experts already
read the plan through the shared expert table. A rank's pass over another rank's rows needs the shared expert cut
among the ranks in its gates: Q8_0 shared tensors, columns that divide by 32 a rank, the replicated-shared switch
and the shared ablation off (`glm_tp_shared_in_gate`), and a part of those columns for every rank under the prefill
table. The rows form is taken only where all of that holds (`glm_tp_rows_shared_slices`); anywhere else, three
ranks of GLM-5.3 Flash's 2,048 columns among them, a chunk that would have gone by rows runs by heads, the log
says so once, the barrier is still crossed and no plan is made. Qwen3.8's rows form crosses it in its session's
prefill loop before a
chunk of 64 tokens or more (`qwen4_family_prefill`) and cuts by the plan in `qwen4_graph_tp_rows_table`. It masks
a rank's experts itself, so its rows form takes the planned range from `ds4_rows_follow_experts`, the launch's
prefill range when no plan is in force; a rank the launch gave no prefill experts keeps none, and its skewed
form gives no figures, so no plan is made under it. Muse Spark's rows form (`DS4_MUSE_TP_ROW_SPLIT`) crosses no
barrier at a chunk's top and has not adopted it: a world of three could not be shown, because two of its ranks
on one GPU, 90 GiB each on an M5 Ultra, took 3 to 5.5 minutes a 2,048-row chunk by rank and lost their link at
its 750 ms gate bound on the chunk after (2026-11-10). The figures, the carry, the plan and the rule are the
core's (`ds4_rows_follow_chunk`, `ds4_rows_follow_plan`). `make
test-rows-follow` holds
the rule; `make test-session-state` and `make test-tp-carry-loopback` the carry at two and three ranks and the
refusal of another plan; `make test-tp-expert-shares` a plan inside a rank's window and the refusal outside it.

**The leader finishes a prompt alone.** With `DS4_TP_PREFILL_DROP=1` on every rank (off by default; the hello
compares it) the leader measures its own prefill against the pair's. Before a prompt's prefill by rank it runs the
first chunk alone as a reference, when decode on the leader alone is on (`DS4_TP_DECODE_LEADER=1`), the family's
leader-alone hook accepts, at least `lockstep_min_rows` plus one chunk remain, and that chunk holds no image rows.
The reference is that chunk's wall time a token (`alone_row_ns`), and it stays for later prompts until a drop. At
every `prefill_chunk` checkpoint, the one sync checkpoint every
family passes, the leader compares the chunk it just ran by rank with the reference: `ds4_tp_drop_due` in
`core/ds4_core_rows_follow.c` takes the chunk's wall time and rows, the reference's time a token and rows, and a line,
and returns the permille ratio. A chunk of a smaller size class than the reference is not judged, and neither is a
chunk that holds image rows: every rank that embeds builds an image's rows from host memory, on a pair or alone, so
its time says nothing against a reference of text rows. An image conversation is judged by its text chunks. The line
is `DS4_TP_PREFILL_DROP_AT` (1..100000; unset or invalid is 2000), twice the leader's own time a token; a chunk at or
above it drops at once, one strike and no counters. A strike on a prompt's last chunk has no rest of the prompt to
hand over: it starts the ten minutes below, and the line it prints says so.

When it drops, the leader requests the drop in the checkpoint's mask (bit 1 beside cancellation's bit 0) and every
family's existing cancel check leaves its prefill loop; the leader keeps the identities of the images that lie inside
what was prefilled and finishes the rest of the prompt alone from there. The worker's
state follows by copy before the next prefill by rank (`ds4_session_tp_sync_alone`); the copy is the session payload,
which carries the images' identities, so an image conversation is copied as a text one is. The switch needs decode on
the leader alone and a family's leader-alone hook; it acts at a chunk boundary, and in a world above two ranks the whole
rest of the prompt goes to the leader. For the next ten minutes (`DS4_ROWS_DROP_REST_MS`, 600000) every prefill takes
the leader-alone path, and one line says when the pair is tried again. A pair losing by less than the line is the
planner's to avoid, not this rule's.

**A stalled machine on demand.** `DS4_TP_TEST_STALL=RANK:CHUNK` (a rank below 8, a chunk from 1; anything else is
refused with a line) makes only that rank stop itself with `SIGSTOP` at that prefill chunk of every prompt synced by
rank, after a line naming it: the process answers nothing while its kernel still answers TCP keepalive, which is what
a machine stuck in a driver or a hung GPU looks like from its peers. It is read on every rank but acts on one, so it
can sit in a model's shared engine variables; the hello does not compare it. It is for proving what the leader does
when a worker stalls inside a chunk, through the app, and never set in a product launch.

**Qwen3.8's leader holds the workers' rank state.** With the attention, delta or shared-expert split on, Qwen3.8's
leader-alone hook accepts: the splits cut each rank's heads, delta-net rows or shared rows, and parking the
sharding makes the leader's graph the one-machine graph. With the delta split on a worker holds rank-local
delta-net state, so before the leader decodes or prefills alone it takes the session payload
(`session.tp_local_state` on every rank; `DS4_TP_SHARE_SLOTS` holds a world above two) and loads it parked
(`ds4_session_tp_alone_begin`): the payload's whole delta-net state is materialized in the leader's graph. Before a
prompt's prefill by rank the leader pushes that payload to the workers (`ds4_session_tp_catch_up`), each keeping
its slice, and only then writes its own slice back into the rank layout (`tp.rank_slice`). The state is taken only
when a split holds some on the workers (`session.tp_state_split`: the delta split), only while the ranks are level
with the leader, and only after the family has no reason to refuse it (`tp.leader_alone_refused`, which the driver
says once in `ds4_session_tp_alone_allowed`), so a leader that cannot pays no copy; a session with no such split goes
alone with no copy, as before, and a leader found holding part of a session whose ranks are behind starts that
session at token 0. While the leader holds the whole session
(`tp_alone_whole`) every save of it is taken with the graph parked and no pull, because the workers' slices are
stale then, and a rewind is applied to the whole tensors. A restore that reaches every rank ends both states. A
pull or load that fails invalidates the session, and the prompt is prefilled from 0 rather than continued from
half a state. The lines are the leader taking the workers' rank state (tokens, MiB, ms), the state reaching every
rank before the prefill by rank, and the session starting at token 0 when either fails.

**GLM-5.3 Flash's leader holds the workers' KDA state.** The hook refuses a world of one and a leader whose expert
window does not cover every expert (`ds4_tp_expert_map_range(0, world, n)` not `0+n`); images, SSD streaming, a
batch and every split are accepted. On, it parks the graph to its one-machine values: `tp_world` 1 and `tp_rank` 0
(so the head cut is the whole head set), the tensor gate views (`tp_out`, `tp_in`, `tp_in_peer`, `tp_batch_out`,
`tp_batch_in`), `kda_h0` 0 and `kda_nh` the whole KDA head count, and the vocabulary fields (`tp_vocab_v0`,
`tp_vocab_nv`, `tp_vocab_slice`, `tp_logits_slice`); with those the KDA, dense-FFN and vocabulary splits all read
as off (`glm53_kda_split`, `glm53_dense_split`, `glm_family_tp_vocab_split_now`).
With the KDA split on, the per-layer conv and recurrent pointers are swapped to whole-size tensors
(`glm53_tp_kda_whole_park`): the parked `load_payload` fills every KDA head from one payload and the parked
`save_payload` writes the whole state from those tensors, which is how the leader's state is saved while it is
alone (`ds4_session_tp_leader` is false there). A worker's load keeps only its own heads
(`glm53_payload_read_kda_slice`). Off, the fields return; after the catch-up has pushed the whole payload the
leader's own heads are copied back from the whole tensors into the rank layout (`glm53_tp_kda_slice_sync`, the
family's `tp.rank_slice`), and a failed copy invalidates the session. The state is pulled only when the KDA split
holds rank-local state on the workers (`session.tp_state_split`); the dense and vocabulary splits hold none.
The lockstep minimum is 2,048 rows, twice `glm_graph_tp_prefill_half_min`'s 1,024 (`DS4_TP_PREFILL_HALF_MIN`),
the smallest prefill this family runs by rank or in halves.

**Muse Spark's leader keeps every KV head.** Its attention split leaves each rank a cache of its own KV heads. With
decode on the leader alone on, the leader's cache is made for every KV head at session create (the graph's
admission already counts every head, so it costs nothing the admission did not charge) and its own heads are written
at their place in it (`cache_whole`, the same layout the rows cache uses). The hook refuses a world of one, a leader
whose cache holds only its own heads, and a leader whose expert window does not cover every expert unless the experts
are streamed from disk (the owner mask is skipped alone, so every chosen expert is streamed). Before it goes alone
the leader takes the workers' heads through the state pull (`session.tp_state_split` is the attention split), and on
it sets `tp_world` 0, the attention cut, the rows cache and the vocabulary slice off, so the layer runs every head
over the whole cache; off, they return. The catch-up pushes the whole state and each worker reads its own heads; the
leader's own heads are already in place, so the family has no `tp.rank_slice`. The bind sets the expert window to
what the rank maps (`ds4_tp_expert_map_range`), so a leader given `0+N` runs every expert. A cancelled prefill keeps
the chunks already prefilled (the checkpoint stays valid at the graph's position), which is what a drop resumes from;
its logits are an earlier chunk's then, so a prompt that ends exactly at that checkpoint is prefilled from 0, and a
payload saved in that state writes every logit as `-FLT_MAX`, which a load reads back as logits still owed. The
lockstep minimum is 1,088 rows, twice the rows split's 544-row floor.

**DeepSeek V4's leader holds the whole session already.** Every rank keeps the whole raw KV, compressor and indexer
rows (the head cut splits query heads and output groups, and each rank's heads attend over every row of the context),
so there is no
state to pull and no `session.tp_state_split`. The hook refuses a world of one and a leader whose expert window does
not cover every expert unless the experts are streamed from disk; on, it sets `tp_world` and `tp_batch_rows` to 0,
the values V4's own one-machine brackets use (`metal_graph_eval_dspark_stage_chain`, the MTP draft), and those
brackets suspend expert sharding only when `tp_world` is above one, so inside the leader-alone bracket they leave
the shared suspension alone. The half-logits view and every gate read only above a world of one. A batch of
sessions alone takes turns, as on one machine. A cancelled prefill keeps every chunk already prefilled with that
chunk's logits. The lockstep minimum is 2,048 rows, twice `metal_graph_tp_prefill_half_min`'s 1,024.

**HY4-Flash's leader holds the whole session, and its workers hold none.** By default the workers are expert servers:
rank 0 runs the whole graph, each MoE layer's latent, ids and weights reach every rank on the SELECT gate before it
(rank 0 sends, the workers receive), and the FFN gate sums the ranks' int64 expert partials; a worker keeps no KV.
With the model setting `tp_attn_split` (console "Attention split"), which alone sets `DS4_HY4_TP_ATTN_SPLIT` (the
supervisor passes `0` when it is off or unset and drops the name from `extra_env`), every rank runs the whole graph and
keeps the whole KV (the head cut splits heads over one shared latent row). Every rank, expert server or not, is given
the model's vision encoder and DFly2 drafter files and charges the drafter's scratch to each session, and the planner
prices them there. In both arms, expert servers or the attention split, there is no state to pull and no
`session.tp_state_split`, `session.tp_local_state` or `tp.rank_slice`. The hook refuses a world of one and a leader
whose expert window does not
cover every expert; on, it sets `tp_world` 0 and the head cut off, so the graph runs one machine's path; off, they
return. The catch-up pushes the whole payload: an attention-split worker loads it, an expert server keeps the tokens
and the position and reads past the rows. A session made while the world is lost binds no world. The lockstep minimum
is twice HY4's configured prefill chunk (4,096 rows by default). Every rank must agree the effective
`--prefill-chunk` in the TP HELLO: an omitted option and an explicit `2048` agree. The worker uses the
leader's context for each new session, so the HELLO compares caps before reducing them for a short context.
TP protocol 65 packs HY4's exact FFN payload into 13,824 bytes per token:
1,536 low 64-bit words followed by 1,536 high bytes. Slab-backed attention
and SELECT rows remain 12,288 bytes; bulk SELECT keeps its existing layout.
Mixed batch slots and RDMA windows use each gate's width.
HY4 tensor launches now require TP protocol 66 on every rank. HY4 Pipeline
requires its versioned HELLO on every stage. Both refuse a different effective
`DS4_HY4_KV_F32` setting before serving: the cache widths and checkpoint tags
differ, and a checkpoint with images cannot generically be replaced by replay
of its tokens. Other families keep their existing wire formats.

HY4 Tensor agrees the routed-expert arithmetic once at bind, after GPU kernel
selection and expert-window registration. For each routed layer, from 96
prefill rows it uses the tensor-unit expert kernels if every rank can run them,
otherwise grouped kernels if every rank can run those, otherwise per-slot
pairs. Exact verify and native decode batches and prefill tails below 96 rows
use pairs. The collective sums only the same arithmetic for a layer, whether
rank 0 supplies the routes or the ranks also split attention heads. The
pre-launch estimate reserves each reachable tile workspace once per process:
the two tile families retain different buffers and may be used on different
layers. No expert tile scratch is reserved for SSD streaming, and
`--ssd-streaming` with Tensor remains unsupported.

For identical latents, expert IDs, and router weights, a mixed tensor-unit and
non-tensor-unit world with all expert windows registered matches the routed
sum on one resident device with `DS4_HY4_MOE_NAX=0` when all ranks can group.
A layer that falls back to pairs instead matches the resident per-slot
reference (`DS4_HY4_MOE_TILES=0`), not grouped or NAX sums. This is a claim
about the expert operation, not the whole model's logits: dense and attention
arithmetic, the attention split's float reduction, and the rows or routes
entering the operation need not match a separate single-device run.
The tensor agreement does not change the leader's path when it runs alone.

DeepSeek V4.1's hook refuses a world of one, and a leader whose expert window does not cover every expert
(`DS4_TP_EXPERT_WINDOWS` `0+N` on the leader, which the supervisor plans for a model that asks for decode on the
leader) unless the experts are streamed from disk: the stream cache is keyed by layer and expert and reads the file
by offset, so with the sharding parked it serves every expert. Its head, half-vocabulary and unread-head
fields go to the one-machine values, because its KV windows, compressed rows and index rows are whole on every rank,
so the leader holds no worker-only state. A long V4.1 prompt runs each pass's encoder half and leaves the decoder
half to the next pass, so most chunk boundaries are not checkpoints; a drop there keeps the rows already encoded
(`decoder_owed`) and the leader's alone pass goes on from them with the decoder still owed, as the next pass by
rank would have. A cancellation at such a boundary still starts the next prompt at 0. A batch whose sessions are not
all on the same side of the split takes turns.

**Decode follows the ranks.** With `DS4_TP_DECODE_FOLLOW=1` on every rank (off by default; the hello compares it,
protocol 62) a tensor run moves its decode split between passes: which experts and which attention heads each
rank computes. On the ds41f-q2 pair pinned at 281,103 experts and 40,24 heads (2026-11-09) the same settings read
27.22 ms a decode step at 17:36 and 30.03 at 17:43, once the MacBook Pro had slowed, against 28.17 for the Studio
alone. Each rank had measured its own compute between gates by phase, but as a mean over the process's life, and
the leader never saw the worker's. With the switch off every dispatch, control frame and bit is as before; the
window line and the barriers' epoch below are there either way.

*The figure.* The gate thread closes a pass where the gate order wraps, as the `balance:` line always has, and
keeps the last 32 passes in a ring (`ds4_gpu_tp_decode_window_note`): the microseconds this rank computed between
gates in the pass, in its attention phase and in its FFN phase, and the pass's rows. The figure is the integer
mean over the ring. A ring holds one epoch's passes: the pass measured under the tables before a move is dropped
and the ring starts again, so a figure never mixes two splits. Every 32nd pass the figure is latched with the
rank's pass count, and the session thread reads the latch under a lock the gate thread takes once a pass
(`ds4_gpu_tp_decode_figure`). The lifetime `balance:` line is unchanged. Beside it, at its cadence, each rank
prints the window with the epoch and the tables its passes ran at, epoch 0 being the launch's: `ds4-tp: balance
window: rank 1 of 2 computes 30030 us a token between gates over 32 passes; attention 9100 us, ffn 19800 us; rows
a pass 1.2; at epoch 3: experts 0+287,287+97, heads 0+40,40+24`. A family with no head cut in blocks prints `-`
for its heads.

*The worker's figure.* After a command, a worker whose latch has moved sends it to the leader
(`DS4_TP_FRAME_DECODE_FIGURE`, 40 bytes on the control socket, once every 32 passes, only with the switch on).
Nothing answers it and nobody waits for it. The leader takes what has arrived at the top of its next eval,
verify, cycle or batch with a peek that never blocks (`ds4_tp_leader_decode_figures`), and every reader of a
control frame stashes a figure it meets ahead of the frame it came for (`tp_read_frame_header`), as the
checkpoint's reader stashes a frame that came early: the figure may land between any two answers. Every worker
sends its own at any world size and the leader keeps each rank's last.

*The move* (`ds4_decode_follow_next` in `core/ds4_core_decode_follow.c`, its constants in the header beside it).
The leader alone decides, in integers, and only when every rank's latched figure is for the same 32 passes, is a
whole window, and was measured at the epoch in force, at least 64 passes after the last move. The launch's first
window, the cold one, therefore moves nothing.

- Experts. Between two neighbouring ranks, when their FFN figures differ by more than 12% of their mean, the
  boundary moves 1/64 of the experts toward the faster rank. It never leaves the window either rank mapped at
  launch, the union of its decode and prefill ranges, and stops at the edge: a rank never owns an expert it did
  not map. The step and the band are the supervisor's launch planner's.
- Heads. When the slowest rank's attention figure is above the fastest's by more than half of what a block of
  heads is worth, one block (8 for V4.1) goes from the slowest to the fastest; a rank on its last block keeps it.
  A block's worth is what the slower rank sheds plus what the faster takes on, each estimated from the figures as
  the rank's attention figure over its heads, times the block. Half is the band because a block that moves
  changes the difference by the whole. The attention figure stands in for its split part: the phase also holds
  work no head splits, so the estimate is high and the band wide, never narrow.

*Agreement.* The leader sets its own tables, then sends `DS4_TP_FRAME_SPLIT` to every worker in command order,
ahead of the EVAL, VERIFY, cycle or batch frame it first applies to (`ds4_tp_send_eval` and its siblings run the
leader's hook before they send), so never inside a verify block. The frame is 104 bytes: the epoch, each rank's
decode expert count and head count in rank order, a rank's range beginning where the ranks before it end, and the
figures that made the move. A worker applies it between two commands and answers `DS4_TP_FRAME_SPLIT_ECHO`, the
epoch it now holds and whether it refused; the leader reads every echo before it sends the pass. A worker takes
only the epoch after its own, so a missed or doubled move is seen. A rank that refuses, or answers another epoch,
fails the world with a line (`the ranks hold different decode splits: the leader moved to epoch 4 and rank 1
answered epoch 3: the world stops`). On RDMA the epoch then rides the gate window barriers, the decode window's
re-arm (0xD1) and every verify window (0xB5), and a rank whose peer is at another epoch fails the world there. A
head partition that differs between ranks has no other witness: both ranks sum the same partials, a gate carries
whole vectors, and `--debug-hash` sees equal wrong values.

*Where a table is set.* `ds4_decode_tables_fit` refuses heads that do not tile the model's heads in whole blocks
with a block on every rank (`balance move refused on rank 1 of 2 at epoch 4: heads 0+36,36+28 do not tile 0..63
in blocks of 8 with a block on every rank`) and an expert range outside the window that rank mapped at launch;
the GPU layer checks its own range against the window it bound (`ds4_gpu_tp_set_decode_expert_plan`). The
launch's tables are not rewritten: the bind window, the map, the rows form's launch weights, the vocabulary rows
and every other dense cut still read them. The decode experts are a table of their own that only the owned range
of a decode dispatch reads (`ds4_gpu_tp_own_fill`), and the heads one that only a family's head cut reads, in
the decode phase (`ds4_tp_decode_heads`).

*What a move reaches.* Kernel arguments are read at each dispatch and the gate prefetch plan is rebuilt each
layer, so both follow by themselves. A V4.1 session graph holds its heads (`tp_head0 / tp_heads`): the engine
keeps a rank's tensor sessions in a list and rewrites every one on both ranks (`tp.decode_heads_moved`), a
session created later reads the table in force, and the heads form of prefill, which runs on the prefill table,
puts back the table in force at its end. Prefill keeps its own expert table or plan. A verify window, the drafter
(the leader's alone, on all heads with sharding suspended), a checkpoint and a restored session hold no table:
state saved under one split restores under another.

*The lines.* At bind, `ds4-tp: balance follow: rank 0 of 2 moves its decode split between passes
(DS4_TP_DECODE_FOLLOW): experts by 6 inside the windows 0+297,281+103, heads by blocks of 8; a move at most every
64 passes, on the last 32 passes' figures`, or why it keeps the launch's split. A move, on each rank, with the
same figures: `ds4-tp: balance move: rank 0 of 2, epoch 4 at pass 448: experts 0+287,287+97, heads 0+48,48+16
(were experts 0+281,281+103, heads 0+40,40+24); by rank attention 9000,14000 us and ffn 18000,22000 us a pass
over the 32 passes before it, a block of 8 heads worth 6466 us`. The window line above carries a run's end state.

*The families.* V4.1 moves both. GLM-5.3 moves its experts, which its decode reads at each dispatch through the
core; its heads stay, because its head cut reads the dense table directly, the table that also cuts its dense
FFN rows, its KDA heads and its vocabulary rows, and its attention figure holds KDA layers no head block
measures. Qwen3.8 moves its experts: it masks a rank's experts itself and asks the table in force at each
dispatch (`ds4_tp_decode_experts`), the range its graph holds when none is; a chunk of a prompt's prefill past
the one-row and flag gates does not ask and keeps the launch's range, or the plan under the rows form
(`tp_prefill_chunk`), and a smaller chunk is a pass the decode window counts, on the table in force. Its heads
stay: it cuts them evenly by rank, not in blocks. It maps no expert outside the window it bound, so a launch
whose windows are its ranges leaves a rank room only inside the other range it holds. Muse Spark keeps the
launch's split: it holds its expert range in its session graph from the session's creation and cuts its heads
by KV head, and the positions it decodes under that cut hold a rank's own KV heads alone. DeepSeek V4 moves its
experts, which its decode
reads at each dispatch through the core as V4.1's does; its heads stay, because its head cut is a layer's own
(`metal_graph_v4_tp_heads`: a layer with a Q8 output projection can cut in smaller blocks than another layer's
groups) and does not ask the table. A run that streams its experts from disk keeps the launch's split.

A move changes which rank sums which partial, so bits move from the pass it applies to and from one run to the
next; texts stay valid. The switch is opt-in until its scores are in, and a gate that compares texts or hashes
runs with it off. `make test-decode-follow` holds the rule and the refusals; `make test-session-state` the
frames, the stash, the echo and the barriers' epoch at two and three ranks (`tests/test_tp_tcp`,
`tests/test_tp_rdma`); `make test-tp-split-loopback` the frames between processes at two and three ranks, a rank
at another epoch, heads off the blocks, and the switch set on one rank only.

**Qwen 3.8's delta net.** `DS4_QWEN4_TP_DELTA_SPLIT=1` on every rank splits it
by v head: q and k stay whole on every rank, each rank computes its own v
heads' projection rows, gate, alpha and beta, conv, recurrence and state, and
the column slice of the out projection, and an ATTN gate on every linear layer
sums the slices. v head j reads k head j % 16, so a rank's v heads start on a
multiple of 16: the dense table cuts the 48 heads in groups of 16, and a world
where a rank would get none is refused at open. Verify rows and prefill split
the same way (the MTP history snapshots are taken between conv passes), the
multi-session batch stays off and a session's delta-net state cannot be saved
to the disk cache under it. It is off by default: measured on the pair (by
2026-10-11) it was correct and not faster.

**Qwen 3.8's full attention.** `DS4_QWEN4_TP_ATTN_SPLIT=1` on every rank
splits it by head. `qwen4_tp_attn_split_ok` refuses the split unless the world
divides the head count, each rank's head count divides the group size (heads /
KV heads), so every rank's query heads fall inside one KV group, and
`attn_q` and `attn_output` are Q8_0; a world that divides the head count is
not enough. Each rank keeps the whole KV cache's stride but reads only its own
KV heads (`ds4_gpu_qwen4_set_attn_kv_window`), the output projection is a
column slice of the full matrix (`ds4_gpu_qwen4_matmul_q8_0_cols_tensor`), and
an ATTN gate sums the slices. It is opt-in because on the pair over RDMA
(2026-10-08) its 12 extra ATTN gates a token cost more than the halved
attention reads saved at the prompts measured: 48.7 t/s against 51.4 without
it, the residual hashes agreeing on every token. It is meant to pay only once
gates are cheaper or contexts are long.

**GLM-5.3's KDA attention.** A gate profile of GLM-5.3 Q2 on the pair
(2026-10-09) counted about 50 gates a token: 42 FFN gates and about 11 for DSA
attention. Only 3.4 GiB was split across the ranks (the experts and DSA
attention), while 6.2 GiB ran whole on both: KDA attention 3.5 GiB, the shared
expert 1.1, the dense FFN 0.45 and the output head 0.64. KDA attention was the
largest piece every rank repeated, the leader waiting about 185 us at each
gate; splitting it adds about 34 gates a token, so it pays only with a cheap
gate under it. A GLM-5.3 pair therefore splits its KDA attention by head by
default wherever its gates ride RDMA: on the pair (2026-10-11) it measured
12.6% faster one row, 16% with MTP and 14% with DFlash, with drafted text equal
to one-row text. Over TCP attention stays whole, and above two ranks it stays
whole by default too, by measurement: three ranks on two Macs through the app
(2026-10-14), the split decoded 8 to 20% and prefilled 39% faster with the
MacBook Pro seating two of them, and decoded 7 to 18% and prefilled 2% slower
with the Studio seating two, the long fixture's score within its spread either
way; no world of three machines had been measured. The engine decides after
the hello has chosen the transport, and logs which: `KDA heads 0..31 of 64 on
rank 0 (gates over RDMA)`, `KDA attention whole: gates over TCP`, or `KDA
attention whole: the default above two ranks (DS4_GLM_TP_KDA_SPLIT=1 splits
it)`. `DS4_GLM_TP_KDA_SPLIT=0` on every rank keeps attention whole; `=1` asks
for the split on any transport and refuses a run that cannot take it (the
hello refuses ranks whose settings differ). Each rank runs its own heads' q, k
and v rows, gates and beta, its heads' recurrence and conv and recurrent
state, and the K-slice of the output projection; an ATTN gate sums the slices,
on the KDA layers as well as the DSA ones, the leading dense layers included.
Verify rows and prefill split their heads the same way, so drafted text is the
one-row text of the same split. The heads are cut by `--tp-dense-shares`.
Under the split a session's KDA state is per rank, so its disk-cache payload is
refused and the multi-session native batch stays off. It needs a resident
Metal run whose KDA output projections are Q8_0 (the Q2 file).

**GLM-5.3's shared expert.** Each rank computes a slice of it
(`glm_tp_shared_slice_one`, `glm_tp_shared_slice_rows`) instead of a full
replicated copy. Replicated, one-row decode and DFlash gave different texts on
the same split; sliced, they agree (by 2026-10-10).

**The output head.** `DS4_GLM_TP_VOCAB_SPLIT` (GLM) and
`DS4_QWEN4_TP_VOCAB_SPLIT` (Qwen 3.8) split the output head by rows in a plain
one-row eval by default wherever the head's type allows it; `=0` on every rank
keeps it whole, and the hello refuses ranks whose settings differ (protocol
25). Each rank computes and keeps its rows (cut by `--tp-dense-shares` on
32-row blocks), and the slices do not cross. Each worker sends the leader one
frame with its slice's argmax and its 64 best logits; the leader takes a greedy
token, a greedy token past the stop tokens, and a top-k token (k up to 64 less
the excluded stop tokens) from them, exactly the token the whole row would
give. A sampler that reads every logit -- top_k 0, the chat default; logprobs;
the scorer -- has the workers send their slices first, and from then on the
leader's eval frame tells every rank to keep the head whole: the leader notes
at each sample whether the candidates can serve it, so a request that reads
every logit pays one fetch and then runs as if the split were off (cut, it ran
3 to 5% slower on the pair by 2026-10-11, the leader waiting for the tops and
then for every slice). GLM's and Qwen 3.8's speculative cycles and verify rows
keep the head whole on every rank, because each rank drafts from its own row
and a greedy cycle judges by its own argmax; prefill's last row keeps it too.

A worker computes its output head only where something reads it. The readers
are a vocabulary split (the leader takes the worker's rows or its best
logits), a worker that drafts or judges from its own row (GLM-5.3's and Qwen
3.8's cycles), and a cycle's `--debug-hash` over the logits row. A family
whose worker has none of them says so with `tp.worker_head_unread`, and
`ds4_engine_tp_head_read` is the one place that answers for a rank. V4.1 on
Metal is that family: the leader samples from its own head, a verify block's
kept count arrives in the leader's commit frame, and its hash covers the
residual. Its worker ends a one-row decode after the last layer and the
drafter's capture, runs a verify block's rows without the head or the argmax,
and copies no logits row at the commit; its log says so once (`ds4: tp: rank
R computes no output head in decode or verify`). `DS4_TP_WORKER_HEAD=1` on a
worker computes the head again. What a later step reads (position, history,
the window's saves and restores, the residual) is advanced as before. The
reason (2026-11-09, a Metal shader census of V4.1 decode on the pair): the
vocabulary projection was 12% of the worker's decode GPU work and nothing
read its result. Muse Spark and DeepSeek V4 send the leader their rows of the
head, or those rows' best logits, at every eval, so their workers keep it.

### The control channel

Session setup, every decode token's eval frame, a cycle's ack and a verify
commit cross a TCP control socket, and the window barriers the TCP data
socket; only the gates ride RDMA. A control frame cannot ride a link's gate queue pair: an
unreliable-connection (UC) queue pair hands each incoming message to the next
posted receive, in order, and the gate queue pair keeps its receives posted
`DS4_TP_RDMA_RECV_WINDOW` (16) gates ahead (`tp_rdma_post_gate_recv`), so a
frame sent outside the gate sequence would land in some gate's receive
buffer. Frames that are not gates stay on TCP, or would need a queue pair of
their own on each link.

Messages map to receives by order alone, so both ends of a link cut every gate
at the same bytes: a one-row gate is one message into one receive when its
partial fits the link's gate message size, and a verify window posts one
receive for a slot's whole rows (the rule is under The gates, below). A UC
queue pair drops a message that finds no receive, without a signal, so a
receive is always posted before the peer can send into it: the decode window
sits 16 gates ahead, a verify window posts the receive for slot k+1 before it
sends slot k, and a window's barrier crosses only after its first receives
are posted.

The control socket is also how a rank finds out its peer has died. UC queue
pairs give no signal when the far end goes away, so every RDMA wait loop peeks
the control socket every 16,384 polls (`tp_peer_closed`: a zero-byte
`MSG_PEEK` read means the peer closed). Moving the control frames onto RDMA
would therefore not remove the TCP socket: either it stays for liveness, or
something else takes that job.

Each RDMA window opens with a TCP round trip on the data socket
(`tp_rdma_window_barrier`): when the decode window is re-armed after a prefill
or a verify block (tag 0xD1 and the decode split's epoch, 5 bytes), once for
every verify block (0xB5, the window's shape and the epoch, 25 bytes, so once in
every MTP, DFlash or DSpark cycle), and one byte for each prefill window. A V4.1 sweep's
three agreements cross the same way (0xC1 and a value, 5 bytes; the third
carries 84 more under `DS4_TP_PREFILL_FOLLOW`). A drafted
cycle pays that round trip on top of its control frame and ack, even though its
payloads cross over RDMA.

The idle pings (`DS4_TP_FRAME_PING`, which `ds4_tp_leader_ping` sends before
each session's create frame under `DS4_TP_GATE_PROFILE=1`,
`ds4_tp_send_session_create`) go out only between requests, when no reply is outstanding, and the worker answers them in its
command loop: a ping that landed between a command and its ack would break the
stream's framing.

The control channel stays on TCP by measurement, not by omission. On the pair
over RDMA with the Studio leading (2026-10-11, 6 prompts x 128 tokens, the
profile below off and then on), the counters cost nothing measurable and a
control ping took about 0.15 ms each way round. The leader's verify-block
barrier took 0.28 ms under GLM MTP and 1.81 ms under DFlash, but the worker's
side of the same barrier took 10-20 us: the leader was waiting for the MacBook
Pro still finishing its part, which no transport shortens. Moving control to
RDMA could save the wire's share, about two round trips a speculative cycle,
roughly 0.25 ms of a DFlash cycle, about 1%, while launches through the app
spread about 5%; a path moves to RDMA only where it is measured above the
spread.

`DS4_TP_GATE_PROFILE=1` on every rank prints, every 860 gates, each gate
kind's GPU wait and exchange, a token's first gate apart from the rest (the
time before it is the host's), and under coherent gates the wait kernel's spin
count per kind. It also times the control channel, one line per kind every 256
notes (`ds4-tp: tcp profile:`): on the leader the interval from the last gate
release to the EVAL or cycle frame and the wait for a cycle's ack; on the
worker the interval from its last gate release to reading that frame, and the
time blocked for it and for a DSpark commit; every RDMA window barrier by tag
(decode re-arm, verify block, prefill window); the leader's logits merge; and
16 idle round trips on each control socket before every session. The worker's
interval less the leader's is the frame's one-way latency: both start at a
gate release, which the ranks pass together, so no shared clock is needed.
RDMA setup prints one line per link: the ranks it joins, its verbs device and
its GID's address.

### The gates

What the gate kernels lean on, read against the Metal Shading Language
specification (sections 4.8, 6.10.1, 6.16; read 2026-10-12): device memory is
coherent only within a threadgroup by default, and relaxed atomics give
atomicity and modification order but do not order memory.
`kernel_core_tp_flag_set_checked` therefore stores the payload's checksum and
the flag with relaxed stores, and the flag may land before the payload's
lines; the CPU service thread verifies the checksum over the payload before it
posts the send. `kernel_core_tp_poll_release` spins on plain loads of lines
this command buffer has not read before, because a kernel is not promised to
see an external write to a line it already holds; that design sits outside
what the specification promises for an external writer, chosen for latency
and measured. The specification says nothing about a write made by the CPU or
another machine while a kernel runs; that belongs to the Metal framework
(shared storage and events). A device-scope release fence or a release store
between payload and flag would order them for device-side readers, but it
would not replace the checksum, whose reader is the CPU.

A big gate's ordering contract: the gate thread reads or writes a pack only
after the GPU has signalled the gate's publish point
(`ds4_gpu_tp_big_gate_kick`, `encodeSignalEvent` on the batch command buffer),
and the commands that read a received pack are committed only after the host
has observed the peer's release: the commit that carries the gate records its
sequence as pending, and the next commit of a buffer holding work encoded after
the gate blocks on it (`ds4_gpu_tp_pending_block`). The buffer encodes no wait
on the exchange, so a slow peer cannot put a command buffer past the driver's
five seconds. Shared-storage buffers are coherent after that host block, so a
CPU write to the pack is visible to those commands (Apple's Metal
documentation: MTLSharedEvent, Synchronizing Events Across Multiple Devices,
Choosing a Resource Storage Mode for Apple GPUs).

The big gate's staging copies are not worth a registered region. On the pair
(V4, 9k prompts, the halves on, 2026-10-12), with the copies skipped
(`DS4_TP_BIG_GATE_NO_COPY=1`, garbage output) prefill ran 1,118 and 1,105 t/s
against 1,104 and 1,095 with them, 1%. The reduce gate's 29 MB crossed in
6.1 ms on the rank that arrived last, at the link's rate; the rank that
arrived first reported 13-14 ms, 7 of them its wait for the peer, and the
copies cost 0.6-0.8 ms a gate. What the early rank pays at a gate is the
peer's lateness, which the shares and the replicated per-row work decide and
the halves hide. Exchanging the partials straight from the slab was therefore
not built, and the switch stays as the probe.

The copies overlap the wire instead (`tp_rdma_big_gate_exchange_sizes` and its striped twin): a window still posts
every receive and crosses its barrier first, then posts its sends four chunks at a time
(`TP_BIG_GATE_COPY_CHUNKS`) and copies each batch into the stage just before posting it, so the next batch's copy
runs while the link sends the last; between posts it copies the chunks that have arrived out of the stage, in
order and at most four a pass, so the copy out runs while the rest of the window is still crossing and never
holds the next post back for long. The bytes and the buffers are the same, so the change is exact. Before,
each window copied all its outgoing chunks, crossed the barrier, sent, and copied all its incoming chunks out, in
series: on the pair (GLM-5.3 Flash, 32K, 720 gates, 2026-11-04) the Studio's copy in took 1.1 s and its copy out
0.9 s beside 2.7 s on the wire. `DS4_TP_BIG_GATE_DEBUG=2` times both copies where they run and reports the wire as
the window's time after its barrier less those copies, on one cable as on several.

A tensor pair's prefill chunk is the encoder's own cap, and both ranks run
that same count. Sizing it from each rank's own piece time
(a gate budget of 2,500 ms, since removed) made the two caps diverge, because one rank
holds most of the heads and finishes a piece sooner. On 2026-11-06 a V4.1
pair at position 55398 ran 3072-row chunks on the rank with 8 heads and
2816-row chunks on the rank with 56. The hidden size is 5120, so those chunks
are 240 and 220 messages of 256 KiB; across two cables the last window is 20
messages against 10, and the striped exchange stopped at 10 of 20 on both
cables and in both directions. The rank that finished moved on to the next
gate's header while the other was still in the window, so the two waits named
sequences one apart. The prefill gate commits the work up to the kick and
returns; the host keeps encoding the next segment while the exchange runs, and
blocks on the peer's release only before it commits a command buffer holding
work encoded after that gate, and before it waits for GPU completion or reads a
result on the CPU. The block is the same 60 s bound, ended at once when the
world has failed or is shutting down, and it is skipped when the event has
already reached the sequence. The reason is the GPU's idle time at every gate:
waiting on the encode thread cost the exchange plus the host's wake plus the
next segment's encode and commit, and the host encoded nothing in that
interval. No committed buffer waits on the exchange GPU-side, so the chunk
does not have to shrink to stay under the driver's five seconds, and the
five-second kill cannot return.
Before the sweep the ranks exchange the cap and both run the smaller
one, which is the encoder's cap when both machines size it the same.

The header of that gate is a few bytes on the data socket. Its receive timeout
was the decode gate's 750 ms plus an 8 s grace, and that fired while the other
rank was still inside its command buffer. On 2026-11-06 both ranks of a V4.1
pair logged the same 4096-row chunk at position 144026, and 16 s later the
rank that had reached layer 3 gate 1 read nothing (`Resource temporarily
unavailable`). The rank holding 8 of the 64 heads logged nothing in that
interval, because its command buffer had not finished. The socket wait is the
same 60 s bound as the host's wait for the peer's release before a commit, and
no committed buffer waits on the exchange GPU-side, so a rank's own CPU work
between two gates -- an Engram table's read faulting pages, say -- delays the
other rank in the header by that work's time and fails the world only past the
60 s bound. The Engram read is each rank's own work and changes no gate, so
a tensor pair keeps one machine's overlap: each table is waited at the layer
that reads it (layer 1 reads table 0, layer 14 table 1) and the read runs under
the GPU's work. A join before the layer that uses the table does not shorten
the other rank's wait; the same delay lands at the next gate.

The RDMA decode gate, the verify-block gate and the receive-window drain kept the 750 ms decode bound after that. On 2026-11-18 a V4.1 pair's leader timed out decode gate sequence 16321 at that bound, its send already complete, while the other rank's command buffer had not started. The world was marked failed, and the request's client was cut off after that. Those waits use the same 60 s bound. A peer that has disconnected still ends the wait in the poll, without sitting out the bound.

A fixed 4096-row chunk crossed the wait on 2026-11-05: V4.1 on the pair
measured 951 us a row a layer at 394k context, the other rank's command batch
waited 5221.7 ms, the driver killed it
(`kIOGPUCommandBufferCallbackErrorTimeout`) and took the world with it; the
same shape failed at position 0, 8063 and 89975 as well as at 394k. ds41f-q2
on the pair idled its coordinator's GPU after 15 ms and then waited 5016 ms on
a 1024-row chunk, which is why the first chunk is smaller. What follows a dead
world is the peer's RDMA completion (`wc status 4`, local protection error):
the memory region went with the process.

The transport test (`ds4/tests/test_tp_link`) times only the transfer; a bulk
rate that also counts the test's own buffer clearing and checking is not the
link's rate. Before 2026-10-13 about 40% of the test's bulk figure was that
bookkeeping, which made the slab staging copies look like half the transfer,
and a direct-registration path was written to remove them. Measured properly
(2026-10-13, one cable) the link moved 9.9 GiB/s both ways, and the staging
copies cost 8-10% of a transfer (9.2 GiB/s against 10.0-10.3 at 40 MiB). The direct path was dropped, because the
RDMA provider refuses a registration the size of a real chunk.

A gate's bytes are the same bytes in the same slab positions whatever messages
carry them; only the boundaries are a choice, and both ends of a link make it
from values they hold alike before either sends. Each link agrees a gate
message size in the hello, the smaller of its two ranks'
(`DS4_TP_RDMA_GATE_MSG`, 256 KiB by default, carried beside the bulk size in
the pair's hello and in each mesh link's; protocol 60). A rank that names none
(`DS4_TP_RDMA_GATE_MSG=0`) and a link no hello sized take 16,384, the chunks
every gate rode before 2026-11-09. A one-row gate's partial that fits the size
is one message (`tp_rdma_post_gate_recv`, `tp_rdma_gate_exchange`, the mesh's
`tp_rdma_link_send_vec`), and the decode window's posted receives, its drain
(`tp_rdma_drain_decode_window`) and its re-arm are cut the same way; a partial
above the size keeps chunks of that size. A verify window is told its form
where it begins (`ds4_tp_batch_block_begin`). `DS4_TP_BLOCK_WHOLE_ROWS` says
every gate carries a slot's whole rows -- V4.1, GLM-5.3 Flash, Qwen3.8 and
DeepSeek V4's batched verify -- and a slot is then one message into one posted
receive when rows x vector bytes fits the size. `DS4_TP_BLOCK_ROW_RANGES` says
a slot crosses in row ranges (DeepSeek V4's verify rows in halves) and keeps a
message a row cut at 16,384, as does a whole-rows window whose rows do not
fit; a range gate in a window armed for whole rows is refused by name. The
form is the caller's statement, never a guess at the first gate, because a
slot's receive is posted before any gate of it is seen: a rank posts the
receive for slot k+1 before it sends slot k. The window's barrier carries the
messages a gate rides in beside its shape, so ranks that would cut a slot
differently refuse to arm. Completions are counted by message
(`block_recv_done`, `send_outstanding`, the timeouts' counts), and a message
takes ceil(bytes / 4096) of a queue's frames (TN3205 sizes queues in 4 KiB
frames), which the window's depth checks count; 256 KiB is 64 frames, the
smallest queue the engine asks for. The reason is the number of messages:
each is a signaled work request with its own completion, and on the V4.1 pair
(2026-11-09) both ranks waited 32-40 us after posting a verify gate's rows,
two messages a row, though neither was late on average (the history in
`ADDING_A_FAMILY.md`). A link says its form once: `ds4-tp: rdma link rank 0 ->
rank 1: a gate's rows ride as one message up to 256 KiB (a peer's limit or
DS4_TP_RDMA_GATE_MSG); a block sent in row ranges keeps 16 KiB chunks, 2 a
row`. `DS4_TP_RDMA_GATE_MSG=16384` on either rank restores the chunks on its
links. TCP gates and the big gates are not changed.

A verify block's batch slot is `ds4_tp_batch_slot(layer, gate)`, layer x
gates-per-layer + gate: both the slab's row region and the Metal flag slot.
The window is armed with the block's slots in firing order, and every rank
builds that list with `ds4_tp_window_slots` from the same predicate the graph
fires by. A gate that arrives out of that order fails loudly (`verify-block
gate out of order`), never silently: with one region per layer, a receive
posted one gate ahead lands the FFN rows in the same layer's ATTN region, and
when both ranks do it alike both add the wrong partials and the hash still
agrees. Separate regions also keep a layer's second gate from overwriting rows
the GPU is still reading for its first, so a layer whose block fires two gates
-- Qwen 3.8's attention split, the dense splits -- keeps its RDMA verify
window.

The third gate kind is SELECT: one rank's rows for every other rank, not a
sum. It rides the same slot, publish, arrival wait and release, with a role on
each side. The rank that selects publishes its out slot and flushes at once:
it encodes no wait kernel, so its command buffer never blocks on a peer, and
it keeps the arrival spin and the checksum because its send must carry
published bytes. Every other rank publishes nothing and encodes only the
arrival wait, and its own out slot is the dummy half of the exchange; the
service thread skips the arrival spin there, because the peer's flag says
nothing about when this rank's own commands ran. SELECT fires in the same
ascending slot order as the other gates, so a family that needs a layer's
selection names it at (il-1, SELECT), the slot before the attention gate that
reads it. The gate carries a 16-byte footer in the last 16 bytes of its slot:
the magic and the layer, the sequence, and the caller's tag. The leader writes
it after the checksum and before the send; the receiver checks the magic,
layer and sequence after the exchange and before its release, because those
are the parts it can know -- rows and position belong to the sender. On a
mismatch the receiver fills its own in slot with 0xFF and fails the world, and
the transport makes the same fill on a failed SELECT return: a selection that
did not arrive must never be read as a selection of zeros, and an all-ones
index is not one. The footer lies inside the payload, so the checksum cannot
cover it: the leader writes it after the checksum and the receiver reads it
after the exchange.

The verify window's barrier (0xB5) carries the window's shape as well as its
tag: its rows, its gate count and its first and last slot (protocol 55),
the messages a gate rides in (protocol 60), and after them the decode split's
epoch (protocol 62, "Decode follows the ranks" above). Each
rank derives its block's rows on its own, from the frame its leader sent and
from whatever cut its own cycle takes, and before protocol 55 nothing compared
them: a rank that verified fewer rows than its peer (a block rule only the
leader has, a redraft on one rank) went on through gates its peer counted as
short, and its peer timed out mid-block on a gate whose rows never came
(`timeout waiting verify-block gate layer 60 rows 0..3 (180/183 rows)`,
GLM-5.3 Flash's pair on 2026-10-31: the worker waited on 3-row gates while its
leader's batch gates ran 30 ahead). Now the window refuses to arm and names
both shapes (`the ranks disagree on
a verify window: this rank 3 rows x 2 gates ..., the peer 2 rows x 2 gates`).

A tensor verify block closes its RDMA verify window only after the head and
after the GPU has run to its end, in GLM's order (`metal_graph_verify_rows_tp`);
on a rank, a block end returns once every peer row has arrived. Each verify-block
gate wait, and each decode gate wait (`tp_rdma_gate_exchange`,
`tp_rdma_link_wait_gate`), also returns only after this rank's sends for that
slot have completed: counting only receives let a rank enter the next slot after
it had the peer's packet and before its own send had finished, so the peer timed
out on that slot (V4.1 Flash tensor pair, 3-row window, 2026-11-18: rank 0 `0/1`
on layer 0, rank 1 `1/2` on layer 1). The same hole on a decode token at
context 203700, 2026-11-18 15:58, was rank 1 `timeout waiting gate seq 1407042
(recv_done 1407041)` then `tp worker eval: V4.1 decode failed at position 203700`
and the world failed. The window's close already waited for outstanding
sends; the per-slot wait and the decode gate wait did not. The first run
of V4's batched verify through the app (2026-10-12) closed the window right
after encoding. On the worker that was the moment the leader's last rows
landed while its own GPU was still on layer 42, so its last slot went out
against a closed window: the leader counted 425 of 430 rows, timed out at the
last slot, and the world failed on the first prompt. Muse Spark's batched
verify gates (2026-11-15) made the same close after a flush that does not
wait: the worker ran ahead, so the leader's block end saw all 124 peer
messages and its 123 sends complete, closed, and its last FFN gate (layer 61)
fell off the window; the worker counted 123/124 at its first 4-row block.
Muse now ends its command batch before the block end, and a block end
refuses a window this rank has not sent every gate of (`a verify window was
closed with 123 of its 124 gates sent by this rank`), so a close that comes
too early fails at once by name instead of when the peer happens to be ahead.

### The mesh and its cables

At three ranks or more every rank links to every other (the mesh): after the
hello each worker listens on an ephemeral port at the address its control
socket reached the leader from, the leader sends the roster, and of each pair
of workers the higher rank dials, the link opening with a handshake that
carries the identity the leader checked. Each link takes RDMA over the
Thunderbolt cables between its two machines, every cable of it, and TCP where
there is none -- two ranks on one Mac, a machine without Thunderbolt 5 -- and
the bind line says which (`rdma mesh`, or `mesh, some links tcp`). Every rank
takes its links in peer-rank order (`tp_mesh_links_exchange`), so no two
ranks wait on each other out of turn. A gate is one all-to-all exchange and
the same rank-ordered add on every rank, rank 0's partial first, so every rank
holds the same sum in the slot its graph reads (rank 0's out slot, a worker's
in slot). Decode gates, verify blocks and prefill gates ride it; a prefill
gate that assembles row ranges sends each rank's rows to every other. A rank
that dies fails the others within the gate timeout, each naming its link to
it.

A SELECT gate is not an all-to-all exchange: rank 0's slot goes to every
other rank and nothing comes back that anyone reads. It rides only the links
that touch rank 0 -- all of rank 0's links, and each worker's link to rank 0
-- and a link between two workers carries nothing for it: both ends skip the
gate without a byte. The schedules are bypassed on those links, because the
gate is not in their step list; a worker reads the selection in its rank-0
region of the same slot. A link's decode receive window is posted over the
gates it carries, so a skipped sequence leaves no receive behind and the
window keeps its depth rather than its sequence span. A verify window filters
its slot list per link by the same rule, so both ends of a link arm the same
slots.

Every batch header a link carries (a big gate's or a verify gate's, over RDMA
or TCP) holds that link's own count (`link_seq`), and the two ends keep the
same count because a gate on a link is one header each way. Only a decode gate
(`TP_MESH_DECODE`) keeps the engine's sequence number, because every rank
publishes decode gates alike. A count kept per rank cannot work: under Qwen
3.8's prompt rows split a middle rank publishes one more one-peer gate per
layer than the end ranks, so the ranks' counts part inside the first chunk.
Measured through the app at three ranks on two Macs (2026-10-13): a per-rank
count failed at the first hand-off, and a per-link count of one-peer gates
alone failed at the first all-rank gate after the split (`big gate desync:
got l=0 tag=b16 seq=657, want l=0 seq=583`).

The star it replaced -- workers sending their partials to the leader, which
added them and sent the sum back, two hops a gate -- is retired, and its code
went with protocol 49. Apple's TN3205 recommends a fully connected topology
for minimal latency, and the transport test (2026-10-13; three ranks, rank 0
on the Studio and ranks 1 and 2 on the MacBook Pro, each cross-machine link on
its own cable) agreed: the mesh's decode exchange had a p50 of 29 us on rank 0
against the star's 55 (p99 142), and its bulk moved 2.37 GiB/s against 1.54,
because the star gathers to the leader and broadcasts back while the mesh
exchanges once.

TN3205's constraints on the mesh: RDMA over Thunderbolt is point to point and
does not route, so a mesh of N machines needs N-1 links on every machine
(three Thunderbolt 5 ports at four machines). The Thunderbolt Bridge must be
off when cables form loops, or frames travel indefinitely, which is why the
control channel cannot rely on the bridge address. A Mac takes at most 10 UC
queue pairs (`IBV_QPT_UC`), and the engine uses one per link. RDMA needs
Thunderbolt 5 and macOS 26.2.

Several cables per link: the hello lists each side's usable ports, and both
ends pair the cables sorted by their two addresses, so both agree on the order
(`tp_rdma_cables_agree`); two ends that disagree refuse. Each cable opens its
own context, queues and registration. A bulk transfer of 40 KiB or more
(`DS4_TP_STRIPE_MIN_BYTES`) is cut into one contiguous part a cable, even by
chunk count (`tp_rdma_big_gate_exchange_striped`): every cable's receives are
posted, there is one barrier, every cable is driven together, and the gate is
done when every cable's receives have completed. Decode gates and verify
blocks stay on cable 0. `DS4_TP_CABLES` caps the count. The interfaces' byte
counters do not see RDMA -- one port's counter rose by 342 bytes while its
cable carried gigabytes (2026-10-13) -- so the evidence that a cable carried
bytes is the engine's own line at close (`tp_rdma_close`): `rdma link rank a ->
rank b carried, bulk, both ways: cable 0 ... MiB, cable 1 ... MiB`. Through the
app on 2026-10-13 (the pair, 9k prompts, the planner's shares, A B B A) the
second cable bought about 1% of prefill on GLM-5.3 and DeepSeek V4 and 4-5% on
Qwen3.8, the pair's prefill bound by the late rank's compute, not the wire.
Striping changed no bit of any family's score: GLM, Qwen3.8 and V4 scored the
same on one cable and on every cable.

Two ranks may share one Mac: a world larger than the cluster, which the app
seats by naming a machine twice in the launch. Their link is TCP, and each
waits on a gate with shared events rather than a kernel spinning on the GPU
(`ds4_tp_shares_machine`): the flag, poll and coherent gates spin until the
gate thread releases them, and a spinning kernel holds the GPU the other rank
needs to reach the gate both wait at. Neither runs the keep-alive, the side
queue that holds the clocks up while a rank's gates leave the GPU idle, for
the same reason; the log says `TP keep-alive: off, another rank of this world
shares this machine's GPU`, and `DS4_TP_KEEPALIVE=1` runs it anyway. Measured
through the app (2026-10-14), two ranks on the Studio and the third on the
MacBook Pro, each family in its app mode, the texts equal: V4 81.30 t/s
without it against 23.64 with it, GLM-5.3 40.36 against 13.64, Qwen3.8 56.08
against 16.52. The pair's coherent gates spin on the GPU through every wait,
so the pair runs no keep-alive inside a block either. Between blocks a
worker's GPU would sit idle through the leader's propose and start the next
block late, so a worker keeps it up while it waits for the leader's next frame
-- the command, a cycle's drafts or keep count, a verify commit -- with a
kernel that stops when the frame is read (`TP keep-alive: while this worker
waits for the leader's next command, for at most 5000 ms of a wait`;
`DS4_TP_KEEPALIVE_IDLE=0` leaves it out). On the pair (2026-10-14) it took
the Studio's wait at a block's first gate from ~460 us to ~15 and decoded V4
1.8%, GLM-5.3 1.3% and Qwen3.8 0.8% faster, the texts unchanged; a rank that
shares its GPU runs none. The kernel spins only through the first five
seconds of a wait (`DS4_TP_KEEPALIVE_IDLE_MS`; 0 leaves it unbounded),
counted from the moment the worker starts to wait: past that the running
kernel is stopped and none is committed until the next wait begins. The
worker waits the same way between requests, so unbounded it spun for as long
as a loaded pair had no request: in a Metal System Trace of the MacBook Pro
as the ds41f-q2 pair's worker (2026-11-09) the engine's GPU intervals filled
980-1,020 ms of every second before and after a request, and with the pair
loaded and idle the machine drew 30.0-32.8 W against 9.0-11.3 W with the
idle keep-alive off (`ioreg`'s system load, a reading a minute). The bound
is longer than the gaps inside a request and between an agent's back-to-back
requests, and shorter than a pause.

A rank that shares its GPU keeps its residency sets off its command queues, and
the queue's keep-warm tick requests them again. A set on a queue is applied to
every command buffer the queue commits (mtl-residency-queue-commit), and with
two processes on one GPU the commits of one unwired the memory of the other.
Measured with two ranks on the Studio and the third on the MacBook Pro
(2026-11-12): in a Metal System Trace of V4.1 every unwire request of 100 MiB
or more for the worker's model views and session tensors ran on a thread of
the leader, and the worker wired up to 30 GiB again at each of its own
submits, so its batches started 0.1-0.4 s late (`waited 397.1 ms on
'unlabelled' (command batch): ... before it this process ran nothing`) and the
launch decoded at 2-3 t/s, the texts equal: 36 launches of 116 at 249,68,67.
With the Studio's low-water mark fixed (`iogpu.dynamic_lwm=0`,
`iogpu.wired_lwm_mb=243712`) it took the planned bytes of the machine's ranks,
the committing rank's counted again, to pass the GPU's wired limit, 248 GiB
there: V4.1 splits at 262-281 GiB stalled in 8 of 34 launches, the leader the
late rank where the worker was the larger, and splits at 208-245 GiB in none
of 35; GLM-5.3 Flash at 265 GiB lost a quarter of its decode or more in 5 of 8
launches with no batch late enough to be logged, its Studio ranks computing
49-59 ms a token for 36-37.

Off the queue a set is a request and no more: Metal does "as much preparatory
work as it can, with the system's current conditions" and may postpone it
"where other apps concurrently need resources in residency"
(mtl-request-residency-current-conditions, mtl-request-residency-postpone).
With nothing renewing the request a rank's memory did not stay resident on the
kernel's default settings: 5 of 5 launches at 249,68,67 decoded at 1.1-1.3
t/s, the leader starting batches late 56 times and the worker 28, by 150 ms to
2.26 s (2026-11-13). It had stayed through 48 launches only while the
low-water mark was fixed as above. What renewed a set on the queue was the
tick that keeps the queue warm (PERFORMANCE.md), whose commit carried it; so
when the sets are off the queue that tick requests the three of them again
after its commit, each under its own lock, a set's methods not being
thread-safe (mtl-residency-not-thread-safe). On the default settings, the same
day and machines, the four V4.1 splits that had stalled ran 24 launches of 24
with no batch late and the texts they gave before (988-1,003 t/s prefill and
59.4-64.1 t/s decode in 18 of 18 at 249,68,67, none 5 ms late in the two that
logged from 5 ms), and the same build with the tick off
(`DS4_METAL_DISABLE_QUEUE_KEEPALIVE=1`), run between them, stalled 2 of 2 at
1.3 t/s. A rank logs `Metal residency sets: off the queue, another rank of
this world shares this machine's GPU`, and its tick, at the first request,
`Metal residency sets: requested again every 200 ms by the queue's keep-warm
tick`. What the request costs a large prompt is not settled: V4.1's
8,192-token prompts at 192,96,96 prefilled at 1,747 and 2,507 t/s in two
launches on the default settings, and under the fixed low-water mark the sets
on the queue had given 2,291-2,421 in two and off it, requested once,
1,469-2,154 in four.

A pipeline's stages on one machine keep their sets on the queue. Two V4.1
stages on the Studio (0:13 and 20:output, 74.41 and 93.24 GiB planned, 261 GiB
by the sum above) ran 8 launches on the default settings with no batch late,
512 tokens decoded at 47.1-48.9 t/s in each (2026-11-13), and 14 under the
fixed low-water mark the day before.

Past four machines no Mac has a cable to every other, so the mesh can run a
schedule instead of the all-to-all step: `DS4_TP_SCHEDULE_HEADS` (two meshes
of up to four joined by their heads: each group sums, the heads swap sums and
send the total home, three hops, five to eight ranks), `DS4_TP_SCHEDULE_CUBE`
(recursive doubling, three hops at eight) or `DS4_TP_SCHEDULE_RING` (both ways
round a ring with whole partials forwarded, four hops at eight), set on every
rank alike; the hello refuses a world where they differ. Each
schedule is proved for the whole world before the first gate: every transfer
has its partner in the same step and every rank's sum is the same tree with
every partial in it once, or the world refuses to start. The mesh and the
ring sum in rank order; the heads and the cube in their own, the same on
every rank. Every rank still links to every other, whichever pairs the
schedule uses, so a world still opens a link between every two ranks, not
only the ones its schedule uses.

The heads schedule's cabling: each head needs four or more Thunderbolt 5
ports, every other machine three. Ports per machine: Mac Studio M5 Ultra 6 (2
front, 4 more) and Mac Studio M5 Max 4, its front ports being USB-C 10 Gb/s
(Apple Support tech specs 128107); Mac Studio M3 Ultra 6 (retailer listings);
MacBook Pro M5 Max 3 (`system_profiler SPThunderboltDataType` on one). So a
MacBook Pro can never be a head. A star of eight was rejected because no Mac
has seven Thunderbolt 5 ports. Where no machine has four or more ports, a
ring (TN3205's own layout beyond the port count) is the fallback: slow for
decode and fine for prefill bulk.

### Speculative decoding on a tensor world

For GLM MTP and for Qwen 3.8's native MTP, enable `--mtp` on every rank: each
rank runs the predictor on its share of the experts and the whole cycle in
step with the leader (the worker is told the token and the cap, keeps the
same prefix, and its ack carries the count it kept, which the leader checks).

A sampled request's cycle is the leader's to judge, because only the leader
holds the request's draws. The MTP frame carries flags beside the cap
(`DS4_TP_SPEC_LEADER_JUDGES`, `DS4_TP_SPEC_START_SNAPSHOT`, protocol 54).
Under the first, every rank runs the cycle its one-machine exact path runs
(one draft), and after the verify rows the leader keeps the draft by
speculative sampling's rule over its own whole row and sends the kept count
and the residual's token (`DS4_TP_FRAME_SPEC_VERDICT`, `ds4_spec_tp_verdict`
in `ds4/core/ds4_core_spec.c`); each worker takes them where its own argmax
would decide, and its ack is checked as before. A draft that is a stop token
is never kept, so the next token is the server's own draw from the row before
it. Under the second, a worker takes the start-of-cycle snapshot the leader
takes: a sampled request's server rewinds a block to its start where a tool
call's greedy syntax and its sampled payload change places, and a rank
without the snapshot falls behind its leader's state. A leader fetches its
vocabulary slices before it sends a cycle that snapshots, never inside one: a
fetch reaches a worker that is waiting for the cycle's verdict or its gates.
GLM-5.3 Flash's tensor world drafts a sampled request with the greedy chain's
cycle, judged row by row: a worker takes the leader's verdict into the same
chain cycle (the MTP frame's `DS4_TP_SPEC_LEADER_JUDGES`), and
`DS4_GLM_SAMPLED_CHAIN=0`, read on every rank, decodes a sampled request one
token at a time instead. Its one-draft cycle had decoded sampled prose slower
than one token at a time (50.69 against 53.84 t/s, the planner's pair,
2026-10-31), where Qwen3.8's ran faster (74.97 against 54.28); the chain, with
the replacement held for the leader's next draw (SPECULATIVE_DECODING.md),
decoded it at 58.48 against 45.68 t/s with the drafter off on the same pair
(4 x 300 tokens, 2026-10-31), the leader's kept drafts at the target's mean
probability (0.5555 of 1,280 against 0.5473).

Qwen 3.8's cycle is mirrored whole, not commit by commit
(`ds4_session_qwen4_tp_leader_cycle` on the leader). Each rank holds the whole
head and the predictor's dense weights, and the residual is the same on every
rank after every gate, so the drafts, verify rows, kept prefix and snapshot
restores come out the same. The predictor's gates are not in the hello's
decode schedule: that schedule maps a gate's sequence number to its slab slot
within one token, and a draft step fires between tokens, as many times as the
cycle needs. So the predictor's partial stays in `blk` and crosses at the
verify block's batch gate, whatever the row count (`qwen4_graph_tp_exchange`).
The hello's layer count is `DS4_N_LAYER` (`ds4_engine_tp_layer_count`),
predictor included, so the slab has slots for it; a schedule that counted only
the trunk would put a gate at the predictor layer past the `out` region and
into the `in` region.

Session mirroring sits at the `ds4_session_*` boundary (`ds4_session_sync`),
but a family can have session paths below it that decide on their own. For
Qwen 3.8 these are `qwen4_session_replay_if_stale`, which replays a prefix on
the rank that noticed it was stale; the prefill-snapshot restore, which skips
work on a rank that holds a snapshot; and the rewound state, which changes
what the next eval does. If one of these runs on one rank only, the ranks'
positions part, which shows as a gate deadlock or a hash mismatch. So each
such entry point is either reached on every rank through a mirrored call with
identical inputs, so every rank makes the same decision, or it is refused
under tensor parallelism. The check is a multi-turn chat with an edit, a
regenerate, a second session and a server restart.

For DeepSeek DSpark, every rank needs the matching support model and DSpark
options; the leader alone drafts and judges every block and sends it
(`DS4_TP_FRAME_VERIFY`), so a worker binds the drafter's metadata and leaves
its weights off its GPU: two V4 ranks on the MacBook Pro that mapped V4's drafter
beside their shares had left the GPU idle 97.8% of a run (2026-10-14), and a drafter on every rank would
have to give each rank the same drafts on two chips. Every rank runs the
block's rows in step, and keep tells each rank the rows kept. A worker takes
no rollback snapshot before a block of rows: the commit reads the frontiers
the verify captures as it goes, and on the pair (2026-10-14) the snapshot's
copies and their wait had held the leader at the block's window barrier for
about a millisecond a block (`DS4_DSPARK_TP_WORKER_SNAPSHOT=1` takes it).

V4.1 on a tensor world runs DSpark exact
(`ds41_family_worker_verify` on a worker); a sampled block is kept by the
leader's draws over the verify window's rows, as on one machine. Two faults the first queue found
(2026-10-26) are the contract: the engine's option check, made before the
model is open, had allowed `--dspark` without the drafter's file only to a
pipeline stage, so no V4.1 tensor worker started; and the leader's drafts
were encoded under the routed step's expert split and every one failed
(`tensor-parallel routed MoE requires the fused pair+sum6 decode path`), so
the leader drafts with its rows one machine's and the split suspended. A
block's few rows sum their partials through the batched gate inside one verify
window (`ds4_tp_batch_block_begin`), as V4's, GLM-5.3's and Qwen 3.8's do, and
the window closes only after the host has ended the block's commands, so every
gate has crossed before the close drains the link. The leader's output head
and its rows' argmax fire no gate, so they ride in the same command buffer as
the layers (the layers committed first, so their last gates leave at once) and
the window drains after that one wait; a worker computes neither (the output
head, above). Until 2026-11-02 the rows
went through the big gate, a host-side exchange of milliseconds a gate, and
drafted decode stayed below plain (33.8-45.1 against 50.3-54.9 t/s on the
Studio and MacBook Pro pair, 2026-10-26), so V4.1's tensor runs were given no
DSpark; through the batched gate the same pair decoded 67.84 against 54.45
plain, the text plain's (2026-11-02). `DS4_TP_BIG_GATE_ROWS=1` takes the big
gate. V4.1 supports vision.

A verify block's rows pick their compressed rows in one indexer pass a layer
on every rank, the default (`DS4_V41_VERIFY_INDEX_ROWS=0` restores the
per-row chain).

### What the ranks agree on

`--debug-hash N` on the coordinator (workers adopt it in the hello) checks
that the ranks still agree, every N positions, for every family. Each rank
hashes what it carries and the leader compares (`ds4_tp_hash_check`); the
first position where they part stops the run with `LOCKSTEP DIVERGENCE`,
naming the worker. After one decoded token the hash covers the residual the
token leaves after its last layer (Qwen 3.8's `R`, GLM-5.3's four mHC streams,
DeepSeek V4's `cur_hc`, V4.1's residual). After a GLM or Qwen 3.8 MTP or
DFlash cycle it covers the target's logits row after the last kept token, the
row every rank scores the next drafts against. After a DSpark verify block
committed whole or by prefix it covers the block's verified rows. The
hash proves the ranks agree, not that they are right: a split that computes
the wrong heads on both ranks passes it. Speed runs pass `--debug-hash 0`; the
check reads the residual back every N positions.

`DS4_TEST_TP_DIVERGE_POS=<n>` on a worker makes it decode a different token at
position n, to see the check fire. A deliberate divergence must change a value
a rank computes whole: `DS4_METAL_Q8_MV_NSG=4` on one worker parts the ranks of
GLM-5.3 and Qwen3.8 at the first decoded token, but on DeepSeek V4 that kernel
runs only split work, the gate sums its partials, and both ranks' hashes
changed together (two ranks on the Studio, 2026-10-11).

A tensor world does not promise the single host's exact bits. One machine adds
a token's weighted routed experts in slot order and then the shared expert,
all in one kernel (`kernel_core_moe_reduce`); a split world adds each rank's
owned slots first and then the ranks' partials, so the additions are grouped
differently and the last bits differ. What a split promises is that its ranks
agree with each other, which `--debug-hash` checks token by token. An exact
mode was considered and rejected for its prefill cost: every rank would ship
its per-slot rows and every rank would replay the single-host reduce, 11
vectors per gate at decode and 11 x T at prefill.

So a tensor world is judged by its quality score against one machine's on the
same GGUF, not by whether long greedy answers match token for token: a near
tie somewhere in a thousand tokens can
pick a different word. What must not move is the probability the model gives
the right continuation: the official-continuation negative log likelihood of
the tracked fixtures, with the pair inside its noise of the single machine.
Short texts stay the smoke check beside every number (the first tokens of a
few answers equal, or the point where they part), not the proof. Speed bought
with lower precision, a looser verify or a dropped check does not count, and a
pair whose score drops has not won.

### Host threads

The engine's main and request threads run at user-interactive QoS
(`ds4_thread_interactive`), the TP gate service thread
(`ds4_gpu_tp_service_thread` in `ds4/core/ds4_core_tp.m`) is created with
`QOS_CLASS_USER_INTERACTIVE`, and the app starts the supervisor with
`qualityOfService = .userInteractive`
(`launcher/Sources/Jucee/Server/ServerLauncher.swift`). Without that, macOS
treats a child of a menu-bar app as background work. Measured on the pair
before it (by 2026-10-12): one build with one split decoded 29.3 t/s in some
launches and 58.6 in others, the gated work the same in both; the difference
was the time between passes, 18.0 ms against 2.2, and a worker's reply came
9 ms late on every block. The prefill stage profile showed the same host
stalls coming and going by launch: in one launch the MacBook Pro's cheap
replicated kernels (the KV projection, the inverse RoPE, the shared gate-up)
took 10-30 times the Studio's, in the next not.

The service thread's small-gate waits also yield (`sched_yield`) more often. The service
thread spins for the next gate from the moment it is queued, a block ahead of
the GPU, which covers every gap between blocks at the same QoS as the main
thread that answers the control frames in those gaps; so a wait yields every
64 turns past its first 4,096, and the RDMA completion poll yields every 256
empty polls. Neither change cured the slow launch seen about one launch in
four on the pair (2026-10-12): its blocks matched a healthy launch's to the
millisecond on both ranks, and the loss sat on whichever host was slow between
blocks. If a pair's speed swings between launches of the same build, look at
thread QoS before the kernels.

TP disk-cache restore rebuilds the exact saved token prefix on every rank
rather than restoring the coordinator alone. Expect prefill on restore.
See [speculation](SPECULATIVE_DECODING.md) and [serving](SERVER.md).

## Pipeline parallelism

Each process maps only its assigned layers, retaining that slice of the KV
state. Layer ranges are inclusive. `N:output` includes the final layer and
output head.

Activations travel from one stage to the next. A stage's connection to the
next is a TCP socket, and everything small stays on it: the hello, every
WORK frame's header, tokens, route and image span table, every result, and the one row of a
decode, verify or draft step. A prompt's chunk of rows (8 MiB or more) goes
over RDMA when the hop has a path. The link is the tensor transport's own
(`ds4_tp_create`, the same hello, cables, striping and window barrier), opened
beside the socket as a world of two with a small staging slab: the stage
that sends asks (`BULK_ASK`), the stage that receives listens on a port of its
own on the address the socket already uses, offers it (`BULK_OFFER`) and hands
that listening socket to the link, so no other process can take the port
between the offer and the dial; the link's accepts wait twenty seconds
(`DS4_DIST_BULK_CONNECT_SEC`) and a stage that is never dialed falls back as
below instead of waiting for good. Both open the
link and tell each other whether it came up over RDMA (`BULK_STATE`), and a
hop uses the link only when both say so. The WORK frame of such a chunk
carries a flag instead of the rows, which follow as one transfer on the link;
the receiving stage puts them where the frame would have held them, so nothing
past the read sees a difference. Each stage prints the choice once a hop:
`ds4: pipeline link from layers A:B to layers C:D: rdma, N cable(s)`, or
`... tcp (reason)`: two stages on one machine, no RDMA device on one side,
`--transport tcp`, or a link that did not come up. `--transport` means for
a pipeline what it means for a tensor world: `auto` takes RDMA wherever a
hop has it, `rdma` refuses a hop that does not, `tcp` never asks. A transfer
that fails on the link is the hop's failure, as a failed write on its socket
is; nothing falls back in the middle of a run. A prefill prints what it
handed on, how long the sends took and over which transport
(`handed N tokens in C chunks ... MiB/s, rdma`).

For Flash Q4 on two machines, download `ds4f-q4` on both, then start each side.
Replace the example address with your coordinator's reachable address:

```sh
# Machine A.
./ds4 --role coordinator --layers 0:19 --listen 10.99.0.2 9911

# Machine B.
./ds4 --role worker --layers 20:output --coordinator 10.99.0.2 9911
```

Normally give the output head to the final worker. With several workers,
choose non-overlapping ranges covering the entire model. Workers register
their ranges with the coordinator; intermediate workers forward activations
directly to the next stage.

### Prompt prefill

On a route that does not collect DFlash captures, successive prompt chunks
overlap by default: the coordinator can send the next chunk while later
stages finish the previous one. `DS4_DIST_DISABLE_PREFILL_PIPELINE` disables
all prefill overlap when present, even with an empty value or `=0`.

Routes that collect DFlash captures still run span by span by default. With
`DS4_DIST_ENABLE_CAPTURE_PREFILL_PIPELINE=1` on the coordinator (exactly `1`,
and with the disable switch unset), they can overlap a prefix of whole text
chunks outside the drafter's final ring window. At least two such chunks must
fit; a chunk that touches bound image rows ends the eligible prefix before
that chunk. Resumed prefill counts only new rows and keeps the same chunk
boundaries as serial prefill. The remaining spans use the normal capture path,
which collects the captures needed by the coordinator's drafter. The target
still evaluates every row; the optimization does not change the image or
capture path of the serial tail. `N tokens pipelined; the last M run span by
span, carrying the drafter's captures` reports that the prefix took this path.
The capture route covers Muse Spark with two or more stages and GLM DFlash
with two stages; routes outside the capture predicate keep their existing
schedule. Capture-prefix overlap is opt-in pending paired equivalence and
performance measurements.

If a submitted chunk ends at an eligible continued-cache checkpoint, the
coordinator waits for the result before reporting that checkpoint or computing
the next chunk. The save callback sees the matching live coordinator state.
An ACK without logits never makes the previous decode logits valid for that
checkpoint, including during a prefill replay started by decode.
Workers retain their own shard before acknowledging the chunk. A reset or a
restore that replaces the worker's state discards its old retained shards,
even if the live state was already invalid or the image placeholders have
the same token IDs. A restore rejected before changing state leaves the old
checkpoint usable; a partially applied distributed restore is not usable.
The coordinator publishes the restored checkpoint only after all shards
have acknowledged.

Pipeline `WORK` and ordered `LOAD` share the nonzero low-half request IDs.
The prior coordinator uses high-bit IDs for `LOAD` and waits for each shard
before continuing. An updated worker accepts those restores before ordered
traffic for the session, tracking legacy IDs separately so the following
low-ID `WORK` can continue. Once the worker has accepted ordered traffic,
it cannot tell whether an arriving legacy restore predates that work. It
refuses the restore before changing the session. If any shard refuses, the
prior coordinator treats the record as a cache miss without removing it and
replays from position zero, including the original image rows if present.
The reset also replaces the state of any worker that already restored its
shard.

An updated coordinator probes every producing worker before touching the
checkpoint. Every worker must acknowledge ordered `LOAD` for the same
registration and socket that will receive its shard. An old worker cannot
acknowledge the probe, and a missing reply is not permission to load: the
coordinator replays from position zero and leaves the disk record intact.
Once every probe has succeeded, a delayed shard cannot overwrite a newer
reset, even if the coordinator did not receive the load completion.
`WORK` and snapshot `SAVE` have the same framing in both builds.

A live checkpoint stays on the route that made it. A deferred save must
still belong to that timeline and to those rank registrations. A change
elsewhere in the worker registry does not invalidate it. If a producing
rank changes, sync must rebuild the checkpoint instead of treating identical
token IDs as proof of matching state; replay of an image prefix needs the
original image rows. Ordinary chunks need no checkpoint drain.

Response usage counts the prompt rows the successful prefill actually
reused. A replay from position zero reports no cached tokens, even if the
previous request had identical tokens or the coordinator loaded a disk
checkpoint before replaying.

If the prefill pipe shuts down its first-hop socket, even after a worker
reports an application error, replay does not reuse the socket. It retires
only that registration and waits up to five seconds for a complete route
before replaying from position zero. An abort before any chunk is submitted
leaves the shared socket open. Cancellation leaves an untouched checkpoint
usable but does not keep or replay a partially applied prefill.

### Qwen 3.8 Flash Next

Qwen 3.8 joins a pipeline run the same way: each stage maps its assigned
layers and the final stage takes `N:output` with the output head. A Qwen
stage does not keep a KV slice — its hidden-state rows travel between
stages — so the wire cost per token follows the hidden bundle, not a cache.
Native MTP runs on a pipeline of two stages with `--mtp` on both: the stage
with the head holds the predictor and drafts after every span, the
coordinator verifies the drafts as a span of rows, every stage saves its
state after each row and the head stage keeps the matched prefix, puts its
state back and drafts again, all in one round trip. An image prompt runs on a
pipeline: the coordinator embeds it, and every later stage takes the span
table for its M-RoPE positions. The distributed session payload format is not
available for Qwen stages yet.

The head stage sends its verdict first and its drafts after, in a frame of
their own (`DS4_DIST_RESULT_DRAFTS`, read by `ds4_dist_session_recv_drafts`
once the coordinator's slice has committed). A commit that fails still reads
that frame before the cycle gives up: left on the socket, it was the next span's
first frame, read as another request's and taken for a lost route, so every
stage was forgotten and the context replayed from position 0. It had sent the verdict only
after drafting, so the kept row's megabyte of logits, and the coordinator's
commit behind it, waited out 3.3 ms of drafting; on the pair at the even cut
(2026-10-10) the split frame took MTP from 71.9-72.7 t/s to 73.6-76.5 across
five runs, every reply identical. The head stage judges from the GPU's argmax
of each row plus the kept row's logits (`ds4_session_qwen4_verify_judge`)
rather than reading four rows of logits back and scanning them on the host,
which had cost about 2 ms a cycle. A sampled request's verify is the
exception: its rows are judged by the coordinator's draws, so a stage marked
sampled (`ds4_session_set_dist_verify_sampled`) reads every row back for
`ds4_session_stage_judge_sampled`, and drafts after the verdict from the kept
rows and the verdict's replacement. The coordinator keeps those drafts and
holds the replacement for its next draw (`ds4_spec_pipeline_cycle`); it had
thrown them away and stepped the replacement through every stage with
drafting, one more pipeline step for each rejected draft. On the same pair the MTP rate held at 71-74
t/s whether the coordinator's last layer was 23, 11 or 7, while one-row decode
was best with the layers shared evenly, so the planner's memory-based cut
stands. Two stages take turns, each idle while the other computes, so one
stream on a pipeline cannot pass the faster machine alone; what the drafter
buys is its gain over the same pipeline's one-row decode.

```sh
# Machine A.
./ds4 -m gguf/Qwen3.8-Flash-Next-Q4.gguf \
  --role coordinator --layers 0:23 --listen 10.99.0.2 9911

# Machine B.
./ds4 -m gguf/Qwen3.8-Flash-Next-Q4.gguf \
  --role worker --layers 24:output --coordinator 10.99.0.2 9911
```

Two ranks on one machine need distinct lock files, since the engine is a
singleton per host: give each rank its own `DS4_LOCK_FILE`.

### GLM-5.3 and GLM-5.2 (glm-dsa)

The full GLM-5.3 chooses its attention index on layers 0-2 and every fourth
layer from 6; each layer between reuses the last one's selection. A stage
must begin on one of those layers, since a stage that began between them
would need a selection the machine before it made. The engine refuses such a
slice at open: `a GLM stage cannot start at layer 60: it reuses the attention
index chosen at layer 58, on the stage before; start it at layer 58 or 62`.
GLM-5.3 Flash has no such rule.

A full GLM-5.3 stage decodes one row with the engine's own decode step, the
input and output being the hidden states that cross the stages; through the
indexed prefill pass with one row its kernels round differently, and a
two-stage run drifted from one machine's text. With the decode step a
two-stage run gives one machine's text, plain and with DFlash.

### DeepSeek V4 Flash

V4 joins a pipeline with no cut rule of its own. DSpark drafts on it as on
V4.1 and Qwen3.8, through the core's cycle (`ds4_spec_pipeline_cycle`): give
every stage `--dspark` and the head stage alone `--mtp-model` with the support
file. The head drafts from the target features its own layers captured, so it
must hold the layers the drafter reads (`dspark.target_layer_ids`, 40-42 as the
converter writes them); a head that does not answers without drafts and says
which layer it lacks. Every stage runs a block's rows through its layers on the
one-row step's kernels (the one-machine verifier, cut to the stage's layers),
saves each row's compressor frontier, and on the verdict puts its state back to
the kept rows; nothing beyond the rows' activations crosses the wire. A sampled
request under `--mtp-exact-sampling` is judged on the head
(`ds4_session_stage_judge_sampled`) over every row's logits.

```sh
# Machine A: layers 0-20 and the embedding.
./ds4 --role coordinator --layers 0:20 --dspark --listen 10.99.0.2 9911

# Machine B: layers 21-42, the head and the drafter.
./ds4 --role worker --layers 21:output --dspark \
  --mtp-model gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf \
  --coordinator 10.99.0.2 9911
```

### DeepSeek V4.1 Flash

V4.1 joins a pipeline run on Metal, with one rule of its own: a stage begins
and ends at layer 1, 2, 8, 14 or 20 (`ds41_stage_boundary`). V4.1's attention
layers share compressed caches — layer 2 writes the one layers 2-7 read, 8 the
one for 8-13, 14 for 14-19 and 20 for 20-39, and layer 20 builds the block
mask layers 24-36 filter with — so a stage that began anywhere else would read
a cache another machine holds. The engine refuses such a slice at open. Each
activation that crosses a stage carries the residual streams and the mixer the
next layer reads them with: V4.1 consumes the preceding sublayer's mixer, so a
row is `n_hc * n_embd + n_hc` floats. Stages hold their layers resident: SSD
streaming is refused on a stage, as is tensor parallelism, and a stage after
the first takes no `--vision` -- it never embeds, so the run's coordinator,
the stage from layer 0, carries the encoder. A later stage takes the spans'
geometry with each prefill chunk, so its image rows take the image router bias
(`ffn_exp_probs_vl`) and layer 14's Engram skips them, as on one machine.

A stage saves and restores its share of a session for the server's KV cache:
every layer's sliding window, and for each cache owner its compressed rows,
its indexer rows and the pair it is still pooling. Restore rebuilds the
Engram hash history from the restored tokens.

The MXFP4 pipeline on the pair is cut at 0:13 | 14:output. Measured at 8K
(2026-10-26), the MacBook Pro's 0:13 ran 0.77 ms a layer and the Studio's
14:39 0.58, so each layer moved to the Studio would have saved ~0.19 ms; but of
the cuts the engine allows, 8:output was the Studio stage that took the Studio
down on 2026-10-19, and 20:output puts ~148 GB of layers on the 120 GiB
MacBook Pro. 0:13 | 14:output is the one split both machines hold.

```sh
# Machine A: layers 0-13 and the embedding.
./ds4 -m gguf/DeepSeek-V4.1-Flash-1017-MXFP4-experts.gguf \
  --role coordinator --layers 0:13 --listen 10.99.0.2 9911

# Machine B: layers 14-39 and the head.
./ds4 -m gguf/DeepSeek-V4.1-Flash-1017-MXFP4-experts.gguf \
  --role worker --layers 14:output --coordinator 10.99.0.2 9911
```

`tests/test_deepseek41_pipeline MODEL START CUT END` runs layers START..END as
one stage and as START..CUT-1 then CUT..END, over a narrow prefill, a wide
prefill and decode, and requires the rows to match bit for bit; the engine
gives no hidden rows from a slice that ends at the model's last layer, so
there the last row's logits are compared instead. Decode runs from stages restored out of the shards the live stages
saved at an odd position, so a window, an owner's rows, a half-pooled pair or
the Engram history restored wrongly shows on the first token.

### Muse Spark Open

Muse Spark joins a pipeline run on Metal with no cut rule: no layer reuses
another's attention index and no cache is owned across layers, so a stage
begins at any layer. Each activation that crosses a stage is one `n_embd`
f32 row a token (`stage.one_residual`); the last stage applies the output
norm, the head, the logit scale and the softcap. Sixteen global layers keep
the whole context; the forty-six sliding layers keep a ring of twice their
2,048-key window, whatever the context, so a stage's caches cost 64 KiB a
token for its global layers and 16 MiB a sliding layer, and the console
prices a stage with the engine's own arithmetic (`museGraphBytes`, checked
on a grid against `tests/muse_graph_bytes`). Alone on a machine the file
does not fit, the family streams its experts from the file through the
engine's cache (`--ssd-streaming`, `SSD_STREAMING.md`) with the dense
tensors resident.

The run-owned Muse disk-restore check records the actual disk publication
key and successful shard transfers. It correlates the coordinator's route
and each worker's restore ACK with that process's registration and PID; it
does not log the registration challenge or raw prompts. Committed DFlash
capture hashes are taken after the stage has kept the rows, including the
parent and last kept row of a verify block. The proof records ordered picks
even for a shadow pass or a proposal discarded after the sampled parent
changes. Only verification that actually consumes the proposal can count.
Workers seal their own shard receipts (or their first kept-child verdict
on a fresh control) before the result goes back upstream; the coordinator
seals after writing the final successful response. KV-only restore does
not reconstruct pre-checkpoint draft captures, so the equivalence comparison
starts at the first row after the saved prefix.

For the owned restore only, `payloadSha256` covers exactly the serialized
bytes of each stage shard: its Muse stage header, including layer range,
followed by the K/V bytes for those layers. It excludes the wire frame and
the separately carried token IDs. The coordinator hashes each worker shard
as it sends it and records that digest on the matching successful ACK.
Workers and the coordinator hash the bytes read by their actual KV loaders
and record a digest only after a complete, successful load. The client
requires the worker digest to match the sender digest for that transfer and
requires each rank's restored digest to match across dirty and clean
controls. A mismatch retains the failed evidence. No wire fields or
ordinary restore paths change.

For readiness, the private supervisor asks the coordinator for its current
route on the existing loopback models request using one unambiguous,
launch-bound request ID. An idle slot reports the route that inference
would keep for its checkpoint, or uses the same worker selection as a fresh
inference route. The probe does not open, duplicate, or configure worker
connections. A busy slot reports no topology; only the next serial admission
may retry. The supervisor compares the selected workers with their
authenticated registration receipts. Ordinary models responses remain unchanged.

Workers stage transferred shards anonymously. In an owned launch, both
coordinator and worker stage from the validated generation directory on the
admitted filesystem, including when shutdown saves the resident checkpoint
after evidence is sealed. On-disk cache publication still uses the regular
cache writer and atomic rename.

As a tensor world every rank owns whole routed experts by the planner's
shares and maps only them (`ds4_tp_expert_range`), and the attention is cut
by KV head: a rank runs its heads' rows of the projections, keeps caches of
its heads only, and sums its K-slice of the output projection as floats at
an ATTN gate, so a token fires two gates a layer, the FFN's after
`ffn_latent_up` and the ATTN's after the output projection, 124 a token, and
a prefill chunk crosses each at a big gate. The router, the latent
projections and the head run whole on every rank. The FFN gate sits before
`ffn_latent_up`, in the latent space, and carries the combine's 64-bit
integer partials, so every rank's sum is the single machine's bits; the ATTN
gate's float sum is not (2e-5 relative on the wide shape), so the cut flips
on its score and `DS4_MUSE_TP_ATTN_SPLIT=0` keeps the attention whole on
every rank, the single machine's bits. Any world from two up works, two
ranks on one Mac included; the cut holds while the world is sixteen or
fewer, since a rank above that would own no KV head and the attention stays
whole. The vocabulary split stays opt-in (`DS4_MUSE_TP_VOCAB_SPLIT=1`: the
engine's 32-row blocks of the head). Without it every rank computes the whole
head on every eval, a worker sends its blocks and rank 0 writes them over its
own, so each rank computes rows nobody reads. With it a plain eval's rank
computes its own blocks only (the same one-row kernel from a row offset, the
whole head's bits for those rows on that GPU), a worker sends its top
candidates, and rank 0 samples from every rank's or fetches the workers'
blocks when a request needs the whole row (`tp.vocab_reduced`, the path
GLM-5.3 and Qwen3.8 run); an eval that is not plain, and a prompt's last row,
keep the whole head and the whole merge. The switch could not take effect
before 2026-11-09 (the family's bind never set `tp.vocab_reduced`) and has
not been run on a pair or at three ranks since; the default waits on that
run.

Why the split is shaped so. mlx-lm shards every expert's hidden dimension
across the ranks, which forces equal ranks (`n_kv_heads % N == 0`); whole
experts by range allow uneven shares, so a smaller machine can join a larger
one, and the per-expert norm needs nothing from another rank. Read from the
file (2026-10-18), about three quarters of a decoded token's bytes are dense,
15.6 of about 23.3 GiB, the reverse of GLM-5.3 Flash, so expert ownership alone
saves only a quarter of the bytes a rank reads, and the attention is most of
what is left: 11.5 of the 16.1 GiB a token's dense tensors read (2026-11-04,
Muse Spark's UD file). The attention cut's unit is one
KV head (512 columns of `attn_output`), a whole number of Q8_0 and Q6_K blocks,
so any world from 2 to 16 cuts on block edges and N = 3 gets 6/5/5 heads.
Measured on the pair and at three ranks through the app (2026-10-19), the cut
decoded 18.64 / 16.59
t/s at 8K / 32K against 14.8 on the pair, but the 32K text parted from the
single machine's, because a float sum of two K-slices is not the whole
projection's bits (2e-5); at three ranks it was slower, 11.99 / 11.72 against
14.87 / 12.77, the second gate a layer costing more than the cut saved. It
stayed opt-in until its score held on the pair (2026-11-04). The
vocabulary split was exact but slower, 12.92 / 11.19 against 14.45 / 13.44
with the hash hooks on: merging the ranks' rows cost more than halving the
read of a 202,048-row Q6_K head. A row split of `ffn_latent_down` was not
written: at the pair's measured gate cost, a third gate a layer cost about ten
times the 17 MB a layer a rank it would save at N = 2.

**Muse Spark's prompt rows.** With `DS4_MUSE_TP_ROW_SPLIT=1` on every rank (the
hello compares it) a prefill chunk runs by rank on the core rows runtime when
the rows table gives every rank 544 rows or more: each rank embeds and runs its
own rows through every dense step with every head, `ds4_rows_table` cutting the
chunk on 32 rows. Its rows' K and
V (f32, before the cache store, 8 KiB a row a layer) go to every other rank,
which stores the rows of the ranks before it ahead of its attention and the
rest after, so every rank's cache holds every row of every head with the bits
the store gives the same f32. The routing runs once on the rows' owner, which
sends each expert-holding rank the pre-expert norm's output, the eight
selections and their weights (16,448 B a row); each rank runs its experts over
every rank's rows and returns its int64 partials, summed exactly
(`ds4_rows_ffn` with Muse's add), so the FFN is the single machine's combine
whatever the split. The last rank's last row goes to every rank for the head.
Every rank allocates all 16 KV heads for it; decode keeps the attention cut,
storing and reading its own heads in that cache. Positions written only by
the cut (decoded tokens, a chunk run whole, a restored record, which holds
a rank's own heads) are exchanged head by head before the next chunk by rows
(`full_pos`, the frontier below which every rank holds every head): every
global layer's from the frontier, a sliding layer's last window. A stage of a
pipeline, experts streamed from disk and a chunk with image rows run whole.
Every chunk run by rank gives the whole chunk's bits. The core matmul splits
its sum over K for a small row count (`ds4_core_mm_k_partitions`: tiles of 64
outputs by 64 rows, split while the tiles times twice the split stay within
256), which takes the K and V projections' 1,024 outputs at 512 rows or fewer,
the latent projections' 4,096 at 128 and the 8,192-wide ones at 64; above 512
rows every one is summed in one pass, the same for a part and for the whole
chunk. So a part has 544 rows or more (the 32-row cut above 512), the table's
floor for every rank (`rank_min_rows`, which the planner holds every rank to),
and a chunk that cannot give it runs whole. A part of 96 rows beside the
whole's 256 parted at the latent projection, 370,213 of 1,048,576 values; a
chunk of 2,048 rows cut 1,184 + 864 or 704 + 704 + 640, and 1,088 cut 544 +
544, give every stage of a layer bit for bit (`test-muse-kernels`).

An image prompt rides on a pipeline's coordinator, the stage from layer 0 that
embeds: measured on the pair, the coordinator read the test image with the
worker holding layers 12 and up. A tensor split takes the encoder on every
rank: the coordinator's spans cross on the tensor wire
(`DS4_TP_FRAME_SYNC_MULTIMODAL`), each span with its rows, layout and grid
(protocol 63, which also widened the hello's split switches to 64 bits), so
every rank computes the leader's M-RoPE positions, and each rank places them
at its embed. A tensor run's image prefill
holds a longer gate wait (`DS4_TP_IMAGE_GATE_TIMEOUT_MS`, 60 s) for the length
of the multimodal sync: the ranks that embed build the image's rows from host
memory into the stage's own input before their graph's first gate, gigabytes
of copies for a 2K-token image, and the run's 750 ms gate wait expired at layer
0 gate 1 on the pair while the leader was still embedding (2026-10-24, V4
Flash: "TP gate exchange failed (layer 0 gate 1 seq 1078)"). The run's own
value comes back after the sync.

A stage saves and restores its share of a session for the server's KV
cache: every global layer's rows up to the position and every sliding
layer's last ring of rows in position order, written back on restore to the
slots their positions map to.

### Decode on a pipeline

Long prefill chunks occupy different stages at once
(`dist_coordinator_prefill_prompt_pipelined`). A generation stream decodes
one token through the stages one after the other: the next token cannot
start before this one is sampled, so each machine idles while the other
works. The hand-off is not the cost: measured on the pair with the engine's
own decode profile (`DS4_DIST_DECODE_PROFILE=1`, 2026-10-19), the hidden row
out and the logits row back (0.5-0.8 MiB over TCP on Thunderbolt) took 0.3-0.6
ms of a 37-61 ms token, under 1%, so a faster transport or a smaller result
would buy a decode step nothing measurable, and a decode step's row stays on
TCP. The stages' compute in series was the
token, measured the same way:

| model | split | first stage | second stage | token |
|---|---|---|---|---|
| DeepSeek V4.1 MXFP4 | MacBook Pro 0:13, Studio 14:output | 14.3 ms | 22.7 ms | 37.3 ms |
| Muse Spark | Studio 0:40, MacBook Pro 41:output | 32.4 ms | 27.7 ms | 60.8 ms |

**The decode overlap.** Once the row at a position is on the wire, the
coordinator runs its own stage for the next position on a guessed token: the
token that followed the longest recent n-gram's latest earlier occurrence in
the context (prompt lookup; no weights). When the sampled token is the guess,
its first-stage row is already in the caches and its hidden state goes out at
once, so that token costs the longer stage instead of both; when it is not,
the row is computed as before and overwrites the guess's. Every row kept is
the one-row decode path's own row for that token at that position, so the
output is the same bits with the overlap on or off. A guess that misses costs
only the part of the first stage that outlasts the next stage's work. It needs
a first stage whose family can move its position without computing
(`stage.set_position`: Muse Spark, V4.1 and HY4-Flash; a family's state at a position must
be its cache rows, addressed by position, plus whatever per-step history it
keeps beside them), and the head on the last stage; DFlash's verify spans and
Qwen3.8's drafted spans take their own path. A plain step that carries DFlash
captures keeps the overlap when its family moves capture rows (Muse Spark): the
step's row joins the drafter's backlog uncommitted (the next draft pass or ring
commit commits it), and the guess captures into the next feature row, which the
room check after the send has freed (`SHARED_GPU_LAYER.md`). When the window has
marked a step for a shadow (Muse Spark, `spec.shadow_draft`), the coordinator
runs the drafter's pass from the step's token in that slot instead of the
guess; nothing is verified, and its drafts are scored against the next plain
tokens, so the window learns whether drafting pays again at the price of one
pass in the guess's place rather than a two-stage verify. `DS4_DIST_DECODE_OVERLAP=0` turns
it off; the engine counts tokens, guesses and kept guesses every 32 tokens
(`distributed decode overlap: 256 tokens, 215 guessed, 100 kept`).

The guess rule is the latest match of up to four tokens. On the golden prompt
(2026-10-19) prompt lookup kept about 40% of tokens (Muse 0.39, V4.1 0.33 kept
a generated token); the rules tried offline on the sessions' real token ids
(`DS4_DIST_OVERLAP_DUMP=<file>`) topped out at 0.43 -- the longest match, the
most frequent continuation, matches inside the answer first, a two-token
minimum. On the sessions' own ids (2026-10-20) the most frequent continuation
kept 55 of 127 on Muse against 50 but 40 of 128 on V4.1 against 42, and the
latest of up to eight 44 on V4.1 and 50 on Muse, differences of a few tokens
either way. The output head on the first stage's own output (a logit lens from
the middle of the depth) kept none of its 96 guesses on either model and was
taken out.

**Sessions overlap across the stages.** One stream leaves each machine idle
while the other works; several streams need not. With batched sessions and
`DS4_DIST_SESSION_OVERLAP=1`, a decode step of two or more sessions on one
route runs each session's first stage and puts its row on the wire while the
later stages still work on the rows before it, at most four rows on the wire
unanswered (`DIST_SESSION_STEP_IN_FLIGHT`), so the socket buffers never hold
more than that many results. Each result is matched to its row by its
request id, not by the order sent: on a route of three or more stages a
middle stage answers a row it refuses directly, ahead of the results still
coming back through it (`ds4_dist_sessions_eval`). Every row is the one-row step's own row for its
session: the same frame, the same hashes checked, the same stage code, so the
bits are the turn loop's. With stage times a and b a token, N tokens cost
about N times the longer stage where turns cost N times their sum. The
guess-ahead above stays out of such a step (its state is one per route), and
a drafted cycle is not overlapped: it runs in turn as before. A session whose
drafter holds its features (Muse Spark's DFlash) adds each row's features to
its backlog when the result comes back and, right after its row is sent,
commits the backlog only when the next row would land on a held one
(`ds4_session_dflash_room`, `SHARED_GPU_LAYER.md`); if that commit fails the
row's result is still read and the row is replayed. A row whose
result fails is replayed from its session's transcript as a failed one-row
step is, once the rows on the wire have been answered or the wire has gone.
The rows whose failure loses the route are replayed first, so the route is
made again before any other row is replayed on it; a row not yet started
when one failed takes its turn the one-row way. The engine says so
once (`ds4: pipeline sessions overlap across the stages: ...`), and
`DS4_DIST_DECODE_PROFILE=1` prints each step (`overlapped step sessions=N
local= wait= total= replayed= failed=`). Off by default until it is shown
faster and equal through the app.

A replay after a failed hop carries the tokens before the failed step and
that step's token once. The first stage commits a token to its session as it
evaluates it, before the hop, so a transcript read after the failure already
holds it: the replay is built from the position the step began at
(`dist_step_transcript`).

**The keep-alive.** Between a stage's own batches the GPU idles while the
other stage works, and the power manager drops its clocks within a second; a
keep-alive kernel holds them up. On the MacBook Pro (2026-10-19) a keep-alive
on a command queue of its own made the GPU start the stage's batch about a
second late, the engine's own line `waited 1024 ms ... GPU +1023 ms from the
wait's start` for a batch of 1 ms of work, on up to one token in ten, which
held V4.1's answers to 9-17 t/s against 31.8 t/s between the stalls. With no
keep-alive there were no stalls and the steady rate fell to 18.0 t/s. The
stalls grew with the kernels sent, not their length (a 128-token answer:
4M-iteration stoppable kernel 16, 7 and 8 stalls; 200k iterations two in
flight 21; 60k 37; 20k 45; none without) -- the cost is the switch between
queues. So the keep-alive runs only while the stage waits on another (the
coordinator from the moment its work is on the wire until the result is
read, a worker between work items), on the engine's own queue, one
30k-iteration kernel at a time (`DS4_PIPELINE_KEEPALIVE_ITERS`); a stage's
own batch runs after at most that one kernel. `DS4_PIPELINE_KEEPALIVE=0`
turns it off, `DS4_PIPELINE_KEEPALIVE_IDLE=0` restores the old always-on
cadence on its own queue. Every family's stage waits this way. The full
GLM-5.3 kept the old cadence for a time, because its pipeline (DFlash, which
the overlap does not reach) measured 27.55 / 27.54 t/s waiting against 27.99 /
27.97 with the cadence (2026-10-19, any kernel length: 10k iterations 27.50 /
27.41). The cadence brought the second-long starts back on GLM-5.3 Flash's
pipeline: the MacBook Pro's stage started batches 0.8 to 3.1 s late, `waited
1433.1 ms ... before it this process ran pipeline keep-alive cadence`, eight to
twelve times a run, through every run of the long-path gate (2026-11-11 and
11-12), and a follow-up answer that met two of them decoded at 13.2 t/s where
one that met none ran at 37.7, which failed the gate on whichever run it landed
in. With the stage waiting, the same gate's GLM-5.3 Flash pipeline started no
batch late past its first (249 ms), its follow-up decoded at 39.6 t/s and its
score did not move (0.32432); Qwen3.8's follow-up read 59.4 t/s against 59.7
(2026-11-12). The thread
polls between waits; asleep on a condition variable instead, V4.1 answered at
22.99 t/s against 29.66 -- the polling is part of what keeps the machine
ready for the next batch. The waiting keep-alive spins only through the
first five seconds of a wait, the tensor worker's bound and switch
(`DS4_TP_KEEPALIVE_IDLE_MS`; 0 leaves it unbounded; the log says `pipeline
keep-alive: on, while this stage waits, for at most 5000 ms of a wait`): a
worker between work items is also a worker between requests, the shape that
kept the tensor worker's GPU busy 980-1,020 ms of every idle second on the
MacBook Pro (2026-11-09), so past the bound the kernel is stopped and none
is sent until the next wait begins.

Measured through the app on the pair (2026-10-19), each run warm (one request
first), a 1,173-1,235-token prompt and 128 greedy tokens, before = the old
keep-alive and no overlap, after = the defaults, twice each, alternating;
every text equal to the baseline's:

| model | before, whole answer | after, whole answer | before, last 28 tokens | after, last 28 tokens |
|---|---|---|---|---|
| V4.1 MXFP4 | 22.46 / 23.34 t/s | 29.27 / 29.57 t/s | 25.69 / 26.10 | 30.88 / 31.38 |
| Muse Spark | 16.39 / 16.39 t/s | 20.85 / 20.82 t/s | 16.37 / 16.38 | 23.33 / 23.37 |

**The stages' own work.** With the hand-off under 1%, a stage's compute is
the token, so exact kernel-side changes count as pipeline speed, each the same
bits as before (their kernel tests compare them bit for bit, and every run's
text was the baseline's). Measured through the app on the pair, 2026-10-19:

- V4.1's one-row step had committed and waited after every layer outside a
  two-rank tensor world, so its Studio stage (14:39) made 26 round trips a
  token with the GPU idle while the host encoded the next layer. It runs the
  layers as one batch, drained only before layer 14 overwrites the Engram
  rows and at the end: 36.16 / 35.95 t/s against 29.71 / 29.68
  (`DS4_METAL_DISABLE_V41_TP_DECODE_QUEUE=1` the old cadence).
- Muse Spark's expert combine had run a decode row's eight slots one after
  another on one threadgroup (80 us a layer); it runs as a threadgroup a
  slot and then a thread an element: 22.71 / 22.71 t/s against 20.84 /
  20.76 (`DS4_CORE_MOE_REDUCE_ONE_PASS=1` the old kernel).
- Muse Spark's norm-preserving residual likewise for a decode row: 23.38 /
  23.27 against 22.72 / 22.71 (`DS4_CORE_NORM_RESIDUAL_ONE_PASS=1`).
- Muse Spark's IQ2_XXS expert rows had read at about half each machine's
  bandwidth (the Studio's gate and up 69 MB in 131 us, 528 GB/s, beside
  dense Q8_0 at about 1 TB/s; the MacBook Pro's at 259 GB/s): the generic
  expert kernel branched on the weight type per element. The routed-expert
  matvec specialized for its type and width, one row a SIMD group, the same
  lane walk and sums, is M5's default for IQ2_XXS as it is for MXFP4:
  24.30 / 24.36 t/s against 23.34 / 23.38 (`DS4_QWEN4_MOE_MV_SPECIALIZE=0`
  the generic kernel). Two rows a SIMD group lost (23.76 / 23.79). The full
  GLM-5.3's experts do not run this kernel (27.45 / 27.45 against 27.46 /
  27.42).
- Specialized, those rows still read at about half the bandwidth (the
  Studio's gate and up in 120 us, 578 GB/s). The generic dot reads the
  IQ2_XXS codebook and sign table from the constant address space at the
  data's own indices and walks gate, then up. Kernels that copy both tables
  into threadgroup memory and walk gate and up in one loop, each lane's walk
  and sums unchanged, are M5's default for IQ2_XXS: 25.36 / 25.30 t/s
  against 24.32 / 24.30 (`DS4_CORE_MOE_IQ2_TG=0` the generic rows). Two down
  rows a SIMD group, each with its own sums, measured within noise (25.53 /
  25.45 against 25.39 / 25.36) and are kept because the bits are the same;
  two mid rows lost (25.29 / 25.23).

What did not pay on Muse's stages (2026-10-20), each bit for bit the kernel it
would replace (the Muse kernel test), each alternating on the pair against the
defaults with the baseline's text: the sigmoid router choosing its top experts
by rank with one threadgroup barrier instead of eight rounds of two (25.27 /
25.25 t/s against 25.43 / 25.39), and the one-row attention reading its last
partial block in place instead of a pad copy (25.27 / 25.26 against 25.51 /
25.43). The encoder timeline charged those dispatches 26.6 and 35 us a layer;
it inflates small dispatches, and both replacements cost more than they saved.

What did not pay for the full GLM-5.3's DFlash on the pair (0:65, measured
through the app 2026-10-19; 206 cycles traced, 2.49 tokens kept a cycle, a
7.8 ms draft and a 79.4 ms verify). Starting the next block's first stage while
this block verifies cannot pay, for three reasons. The drafter reads target
layer 75, which is always on the last stage, so an early block drafts from
stale rows and counts only when the whole block and the bonus token were right
(about one cycle in five). The first stage's idle window is the second stage
plus the draft (about 30 ms), so at most about 22 ms of its 61 can run early,
a ceiling near 5%. And a failed guess either leaves a committed batch in
flight or forces the stage into stoppable chunks (a per-layer drain cost V4.1
20%). Turning confidence trimming off (`DS4_DFLASH_CONF=0`) kept 0.18 more
tokens a cycle for 17 ms more verify: 25.82 / 25.74 t/s against 27.42 /
27.45, one text. What shortens the window is the split by measured time.

**The split, by each stage's measured time.** Where the overlap does not
run, a token is the stages' times summed, so the split that fits with the
least of that sum is the fastest, and an even share of memory is not it when
one machine is faster: on the pair (2026-10-19, one build, 128 greedy tokens,
the same text) the full GLM-5.3 ran 28.74 t/s at 0:65 on the Studio against
27.48 at the memory-balanced 0:53, and on an 11,274-token prompt 0:65
prefilled in 50.18 s against 55.08 s and decoded 24.14 against 22.49 t/s.
Every 64 one-row decode or verify spans (a prefill chunk is not counted: one
1,200-row chunk among them nearly doubled every figure) the coordinator
prints each stage's own eval a layer -- its own on its clock, each worker's
from the telemetry hop every worker puts on its result, the hand-offs left
out because a split does not change them:

```
ds4: pipeline stages: layers 0:53 0.6120 ms a layer, layers 54:output 1.1830 ms a layer, 64 spans of 3.1 rows
```

one figure a stage, however many stages the route has. The leader's
supervisor keeps the last of them by model and machine (`stage-rates.ini`
beside the registry) and serves them on the model's entry as `stageRates`;
the console's split, for a family whose stages cut only at fixed layers,
takes among the splits that fit the one with the least time summed
(`docs/CONSOLE.md`). Muse Spark and V4.1 keep the balanced split, which
measured best once the overlap ran (Muse on the pair, 2026-10-19: 20.79 t/s
at 0:40 against 19.28 at 0:36 and 17.89 at 0:48): there a kept guess costs
the longer stage, not the sum.

Splitting a prompt shorter than one chunk into smaller chunks, so the stages
overlap its prefill, did not pay on a 1.2k-token prompt (the pair,
2026-10-19: V4.1's first token 2.58-2.73 s in one chunk, 2.71-2.89 in chunks
of 512 or 256; Muse 2.87 and 2.76-3.01) and changed V4.1's text.

### Full PRO Q4

For two 512 GB Mac Studios, use the split artifacts:

```sh
# Machine A.
./download_model.sh pro-q4-layers00-30
./ds4 -m gguf/DeepSeek-V4-Pro-Q4K-Layers00-30.gguf \
  --role coordinator --layers 0:30 --listen 10.99.0.2 9911

# Machine B.
./download_model.sh pro-q4-layers31-output
./ds4 -m gguf/DeepSeek-V4-Pro-Q4K-Layers-31-output.gguf \
  --role worker --layers 31:output --coordinator 10.99.0.2 9911
```

These downloads do not change `ds4flash.gguf`. Startup is expensive because
each side must make its model slice resident.

### Tuning and recovery

Keep default chunk sizes first. `--dist-prefill-window N` controls the number
of chunks in flight; `--dist-prefill-chunk N` overrides the session-derived
chunk size. `--debug` shows route and per-hop timings.

Activations use 32-bit transport by default. `--dist-activation-bits 16` halves
the payload; `8` is more aggressive. These change numerical precision on the
wire, not weights or KV storage. Validate output when changing them.

A disconnected worker invalidates the route. In-flight work can fail; later
requests need a complete route before proceeding, and the coordinator can
replay the saved token prefix to rebuild worker state. Pipeline snapshots
serialize all layer slices into one payload and redistribute them when loaded.

A family whose stage slices follow one layout names it in `stage.payload_shape`
(`ds4_stage_payload_shape`, `ds4_internal.h`): the slice tag, `layers_bytes`
(a slice's size from its layer range and rows), the single-machine header
builder and checker, and `state_bytes`, a block of session state every slice
carries ahead of its layers. Each slice starts with the same nine little-endian
words: magic, version, family tag, session context, prefill capacity, graph
context, token count, and the inclusive first and last layer. The family
writes `layers_bytes` bytes after that header. On save (`dist_stage_save_parts`) the coordinator writes
the single-machine header, the tokens and the logits, copies the state block
once from the first stage's slice, and then appends each slice's layers
without the block. On load (`dist_stage_load_payload`) it reads the block
once and writes it into every slice right after its header, ahead of that
stage's layers. The pipeline payload is thus byte for byte the single-machine
payload at any split: a snapshot saved on one machine loads into a pipeline,
and one saved under one split loads under another. HY4-Flash's block is its
ten state words (40 bytes); Muse Spark's is empty (`state_bytes` 0), so its
bytes are unchanged. Families without the hook keep their own paths.
A payload left with trailing bytes after the last slice is refused before
any stage loads. A completed KV frontier can be reused even if the output
head did not produce logits for it. This can happen during pipeline prefill
or when a single machine finishes a Co-Prefill slice without its head. Both
save paths write a quiet NaN in every logit slot when those scores are missing;
both load paths also recognize older records filled with `-FLT_MAX`. Ordinary
scores retain their original bytes. For a longer prompt, the KV store reuses
the frontier and the suffix supplies fresh logits. For an exact prompt it
reports no hit, and directly synchronizing an already loaded exact frontier
replays the prompt before sampling. `test_multi_machine` joins slices from
one, two and three stages, splits the result at another cut, refuses trailing
bytes and checks the mid-prefill marker, through test hooks over `dist_stage_write_layers`,
`dist_stage_split_layers` and `dist_save_parts_settle_logits`.

The route names each stage by the address the coordinator sees it from, and a
stage on the coordinator's own machine connects over loopback, so it is seen
at `127.0.0.1`. The stage before it, on another machine, is handed the
coordinator's own address on that machine's link instead (the local address
of that stage's connection to the coordinator), since its `127.0.0.1` is its
own machine: three stages on two Macs with the last one beside the
coordinator once sent the middle stage's activations to itself.

A KV checkpoint taken during a pipelined prefill names the prefix the
coordinator has evaluated, and the workers are up to a flow window of chunks
behind it. A worker asked for its shard finishes the chunks it was given first
and then answers; it refuses only a timeline that passes the count or never
reaches it. Each checkpoint boundary is tried once: the coordinator checks for
one after every chunk it evaluates, and a store that fails waits for the next
boundary rather than being retried with prefill held. A worker announces its
shard's size before sending it, so a payload the cache budget cannot hold is
refused before the shard crosses the network.

A worker's `--coordinator` — pipeline or tensor — takes `HOST,HOST... PORT` and tries the
hosts in order on every connect. The supervisor names the coordinator's end of
the fastest cable between the two machines first and the coordinator's name
last, so the worker runs over the cable and still finds its coordinator when
the cable is gone.

For protocol details, see [ds4_distributed.c](../ds4_distributed.c)
and [ds4_tp.c](../ds4_tp.c).

## Co-Prefill

Co-Prefill runs a model on one machine while a second machine, the helper, maps
only the model's first K layers and
runs them for each chunk of a prompt, while the main machine, which maps the
whole model, runs the rest and decodes alone. Decode never crosses the network,
and the helper needs memory for K layers only, so a machine too small for a
tensor rank or a pipeline stage can still take part of a long prompt.

One main has one helper; N = 3 is not applicable to Co-Prefill, which is a
two-machine design by construction.

```sh
# Helper: layers 0..K-1, no head, listening.
./ds4-server -m MODEL.gguf --co-prefill-serve 0.0.0.0:9920:18
# Main machine: the whole model; the helper at HOST:9920 runs layers 0..17.
./ds4-server -m MODEL.gguf --co-prefill HELPER_HOST:9920:18
```

The main machine connects when it starts; a helper that does not answer leaves
it running every layer (`no co-prefill helper (...); this machine runs every
layer`). For a prompt of at least two chunks, the main machine sends each
chunk's tokens up to two chunks ahead, and each chunk's frame also carries the
next chunk's tokens so that the helper reads that chunk's n-gram rows from its
disk while its GPU runs the current one. The helper runs layers 0..K-1 on the
chunk and hands back the chunk's rows at layer K's input together with the
lower layers' state for those rows: each layer's cache rows and, for Qwen3.8,
the delta net's recurrent state whole and the n-gram layer history. The rows
cross as the helper's stream holds them: bfloat when its prefill stream ran as
bfloat, float32 otherwise. The main machine writes that state into its own
session and runs layers K and up on the rows, so after every chunk its session
is whole: decode, a cache store and the next prompt run on it with no helper in
the way. A main machine whose own layers start past the n-gram layer neither
reads nor uploads n-gram rows.

The chunk grid is the main machine's own (`min(chunk, rest)` from its
position), so a helped prompt computes the same bits as the main machine alone.
When the family can carry it, the prompt's last chunk is helped too: its rows
and lower state wait in the session and the prefill runs that chunk from layer
K, so its logits, drafter priming and cache snapshot come from the ordinary
prefill. A family that works chunk by chunk runs a last chunk under 256 rows, and
every last chunk of a family that cannot carry, on the main machine alone; V4.1,
which works piece by piece, carries its last piece at any size. The carried
piece waits in the session (`ds4_session_helper_carry`), and each family's
prefill takes it with `ds4_session_helper_take_carried`, which hands the chunk at
that position its first layer, rows and lower state. A session with a DFlash drafter
keeps the prompt's last drafter ring of rows (the drafter's window) for the
main machine and carries nothing: the drafter captures target layers below K,
which only the main machine's own run of those rows makes; the grid is the
same, so the bits are too (`co-prefill: the helper takes tokens up to N; the
drafter's last R run here on every layer`). The helper reports its own time
for each chunk, and the main machine prints both sides of a helped prompt
(`co-prefill: N chunks of up to R rows in T ms: the helper H ms a chunk on
layers 0:A, this machine U ms a chunk on layers B:C; W ms waiting for the
helper, I ms taking its state; M MiB a chunk`), so one helped run measures both
machines' time a layer for that model.

K is chosen so that the helper's K layers take as long as the main machine's
other layers: the two machines then pace each other and a prompt of N chunks
costs about N + 1 chunk times of either side. Too large a K leaves the main
machine waiting (the line's waiting time grows); too small a K leaves the helper
idle. On an M5 Ultra main machine with an M5 Max helper (2026-11-11, Qwen3.8
Q4_K, 8,192-row chunks), K = 18 waited 9.2 s for the helper over a 128K prompt
and ran no faster than the M5 Ultra alone; with the read-ahead, bfloat rows and
the carried last chunk, K = 13 and K = 14 read 1.11-1.16x of it at 32K and
1.26-1.31x at 128K, and K = 12 left the M5 Ultra pacing.

Before a prompt's first helped chunk the main machine seats the helper at its
own position: the helper keeps the prefix both hold, resets when they share
nothing, and is handed the lower layers' rows from where its prefix stops
matching up to the main machine's position, at least the last row, which
carries the delta net's state (`co-prefill helper seated at token N (M from this
machine, X MiB)`). A helper ahead of the main machine is seated back the same
way. A family whose lower layers keep a ring of recent rows (a sliding window)
names its length; a helper that holds rows past the prefix both share, ahead of
the main machine or diverged from it, may have overwritten those ring slots, so
it is handed at least a ring's length of rows behind the main machine's
position.

Any failed send, receive or helper chunk drops the helper for the engine's life
(`co-prefill helper dropped: WHY; this machine runs every layer from here`). Only
whole chunks are ever written into the main session, and a carried last chunk
is written only when the prefill runs it; the carried rows are dropped when the
sync ends on any path (done, failed, cancelled) and when the session's graph is
reset or rewound, so they never outlive the prompt they were handed for. The
prompt goes on from its last whole chunk on the main machine. A helper whose
main machine leaves waits for the next one.

The hand-back crosses the pipeline's bulk link (RDMA where a path exists, TCP
otherwise); the control frames cross the socket. Only HY4-Flash hands image
prompts to the helper (its family descriptor sets `stage.helps_images`); every
other family runs a prompt with images on the main machine alone, as it did
before HY4-Flash. For HY4-Flash, before its chunks the main machine sends the
helper an IMAGES frame with every image span that ends past its position, each
with its embedding rows, and the helper binds them to its session so its layer
0 places the image rows and its positions take the image layout; HY4-Flash
places the rows, takes their positions and seats its image offset and base. The
frame goes again only when that set of spans changes (by position, size and
fingerprint); a set that empties clears the helper's. The helper refuses a table
of more images than its context has positions, or more bytes than a context's
worth of image rows and their span records, before it allocates. A tensor world
runs without the helper. Each family hands back what its lower layers keep:

- **Qwen3.8**: the delta net's recurrent state whole, the attention rows, the
  n-gram layer history; the next chunk's n-gram rows are read ahead, the rows
  cross as bfloat, and the last chunk is carried.
- **GLM-5.3 Flash**: the KDA conv and recurrent states whole, the compressed
  KV rows, the indexer keys pooled by four and the indexer tails whole; rows
  cross as float32 and the last chunk is carried.
- **Muse Spark**: every lower layer's K and V rows by head, a sliding layer's
  only within its ring (`seat_ring` is the ring); the last chunk is carried.
- **DeepSeek V4.1 Flash**: the helper runs layers 0..K-1 of each 8,192-row encoder piece of the main's own
  prefill pass and hands back the piece's hidden rows at layer K, the last index source's selection rows, the
  owner's compressed and indexer rows and the window rings; the main imports them and runs layers K..19, and
  after the pass's last piece layer 20's publish and the decoder suffix run exactly as alone. K may be any
  layer 2..20. Alone, V4.1 already trims its decoder layers to a suffix, so only its 20 encoder layers split,
  and at the MacBook Pro's time a layer against the Mac Studio's (r 0.40-0.46, read from the 2026-11-11
  Co-Prefill line) they balance near K = 6, between two stage boundaries. Helping whole passes at the stage
  boundaries came to 0.93-1.02x of the Studio alone at 128K in a cost model on those times; overlapping
  each piece with cuts anywhere came to about 1.16x at 128K, 1.12x at 64K and a loss at 8K, which is why
  the helper works a piece at a time and cuts anywhere.
- **DeepSeek V4**: none: the first helped chunk fails with `this model has no co-prefill hand-back` and the
  helper drops.
- **HY4-Flash**: every lower layer's latent and rope key rows, a sliding layer's only its last window
  (512 rows), and each sparse layer's key pools the rows close plus its open pool group; the chunk grid is the
  main's own (the graph's step), the next chunk's Engram rows are read ahead through the core's two-slot
  read-ahead (`ds4_rows_ahead_pair_*`; a read-ahead that misses or fails leaves the step to read its own),
  rows cross as float32, and the last chunk is carried. A seat hands over the ten state words (Engram
  history, image position offset and base, the open pool group's positions, the mrope flag), and a re-seat a
  window's length of rows behind the main's position.
