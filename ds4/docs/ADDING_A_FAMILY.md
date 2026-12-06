# Adding a model family

A model family is an architecture the engine runs: the `general.architecture`
its GGUFs carry, the graph that computes it, its kernels, and a table of
functions, `ds4_family_ops`, that the shared core reaches it through. The core
holds no check of which family is loaded; everything a family does differently
is an entry or a property of its table. The families today are DeepSeek V4
(any architecture not registered, and Qwen3.5's draft files, take its table),
DeepSeek V4.1 (`deepseek41`), GLM-5.2 (`glm-dsa`), GLM-5.3 (`glm5-next`),
Qwen3.8 (`qwen4exp`), Muse Spark Open (`muse-spark`), HY4-Flash (`hy_v4_flash`),
and Amazon Ergo (`ergo`).

This document is the authority on what a new family has to provide. The
engine's other rules hold for every change here (`ds4/AGENT.md`): Apple
Silicon only, correctness before speed, no C++, one huge model process at a
time.

## The model file

The file a family is proven on is one GGUF the engine maps. Hugging Face splits
releases above about 50 GB into shards, so the first step is the join, and the
repository already has it: `ds4/gguf-tools/gguf_join_split.py FIRST-00001-of-0000N.gguf
OUT.gguf --delete-shards`. The downloader does it for every joined target
(`./download_model.sh <target>` reaches `download_joined_split`, which fetches
the shards and runs that tool), so a family whose release is split needs only a
target there, never a joiner of its own. With `--delete-shards` the tool copies
one shard's block at a time and deletes that shard after checking it, so the
free space it needs is the largest shard plus 1 GiB, not the file twice; it
refuses a missing or out-of-order shard, a wrong `split.tensors.count`, and a
short disk before it writes a byte, and it resumes from `OUT.partial.json`.
A second joiner written beside it is a defect: it will disagree with this one
about offsets, alignment and the `split.*` keys, and nobody will know which
produced a file that loads.

## Files

A family is one folder, `ds4/models/<family>/` (as mlx-lm keeps one file per
architecture in `mlx_lm/models/`): `glm53`, `qwen4`, `dsv4`, `dsv41` today.

- `models/<family>/ds4_<family>.c`: the family's graph, its engine and session
  code, its entries and its table, `ds4_family_<family>`: a translation unit of
  its own. What it shares with the rest of the engine (the types, the macros,
  the core's functions it calls) is declared in `ds4_internal.h`; the core
  needs of it only its table, declared there `extern`.
- `models/<family>/ds4_metal_<family>.m`: the family's GPU wrappers, the
  Objective-C that encodes its kernels, included by `ds4_metal.m` after the
  shared layer's host files it calls (`core/ds4_core_<operation>.m`).
- `models/<family>/ds4_metal_<family>_pipelines.m`: the pipelines of its
  kernels, declared there and created by `ds4_metal_<family>_pipelines_init`
  (which also refuses when a required one is missing) and released by
  `ds4_metal_<family>_pipelines_cleanup`; `ds4_gpu_init` and `ds4_gpu_cleanup`
  call the two, and `ds4_metal.m` includes the file with the other pipelines
  files just before `ds4_gpu_init`. Nothing of a family's is created in
  `ds4_gpu_init` itself.
- `models/<family>/*.metal`: the kernels only this family runs. A kernel or a
  wrapper another family runs too, or that a shared wrapper can reach by
  shape or setting, is the shared layer's in `core/` under a core name
  (`ds4/docs/SHARED_GPU_LAYER.md`); `scripts/layer-guard.sh` refuses a commit
  where a name of one family is reached from another family's folder or from
  the shared files. A family does not write its own
  prefill projection: a dense matrix of any format it has (Q8_0, Q4_0, Q4_K,
  Q5_K, Q6_K, F16, BF16) goes through `ds4_gpu_matmul_q8_0_tensor`,
  `ds4_gpu_matmul_quant_tensor` or `ds4_gpu_matmul_f16_tensor`, which encode
  it with `ds4_core_mm_encode` (`core/ds4_core_matmul.m`); a batch of
  matrices against strided activations (heads, groups) calls
  `ds4_core_mm_encode` itself with the batch and the output strides, as
  GLM's query low rank and V4's grouped attention output do. A new file joins the
  source list in `ds4_metal.m` (`ds4_gpu_full_source`) under its
  `models/<family>/` path; the app bundle keeps every kernel in one
  `Resources/metal/` folder (the launcher's Makefile copies `models/*/*.metal`
  there, and `core/*.metal` too), where the engine looks second.
- The registration: one line in `ds4_families[]` at the end of `ds4.c`,
  `{ "<general.architecture>", &ds4_family_<family> }`; the file joins
  `FAMILY_OBJS` and its rule in the Makefile and `ds4_unity.c`, which compiles
  the engine as one unit for the builds without a GPU and the tests that read
  its statics.

## The table

`ds4_family_ops` (in `ds4_internal.h`) is grouped by what
the engine is doing. Designated initializers name what a family has; an entry
left out is NULL, and a property left out is false. The groups:

- `load`: the open's stations. `validate_config` reads the GGUF's metadata and
  sets the process's shape (required). `check` refuses what the family cannot
  run, in its own sentence, once the configuration is known. `vision_supported`
  and `vision_bind` take a vision model. `check_weights` runs once the tensors
  are bound. `prepare` runs once the file is mapped (its admission, an
  inspection or a first-token test that ends the open). `gpu_admit` runs once
  the GPU is up. Properties: the warm after admission,
  embedded MTP weights, the GPU's GLM mode, and so on.
- `weights`: the file's tensors by the family's names. `bind_output`,
  `bind_layer`, `layer_has_required`, `validate_layout`, `output_head`,
  `partial_output_head` are all required; the predictor layers behind the
  trunk (`nextn_apart`) and attention compression ratios are properties.
- `chat`: the tokenizer and the chat template. `tokenize`, `markers`,
  `think_prefix`, `encode_prompt`, `append_message` and
  `append_assistant_prefix` are required; `vision_turn_open`,
  `vision_turn_text` and `vision_turn_close` are for a family whose image
  messages open and close a turn of its own.
- `prefill`, `decode`, `verify`, `release`: a prompt from the checkpoint, one
  token, a drafted block, the session's GPU state freed. All four are
  required.
- `tp`: the tensor splits (next section).
- `stage`: a pipeline stage (what it hands on, its reset, eval, output head and
  payloads). `image_spans` is true for a family whose stages past layer 0 read
  the prompt's image spans (M-RoPE positions, an image router bias, a text
  mask): the coordinator then sends each prefill chunk the span table, and the
  stage binds it for that chunk as `s->sync_images` (and through
  `session.sync_images`, where the family has that hook), with
  `embedding.data` NULL. A missing `reset` or `output_head` is a refusal.
- `session`: creation, `--power`, live steering, warmup, rewind and the disk
  cache's payloads. A family whose prefill marks its checkpoint only at the
  end of a sync answers `prefill_frontier`, the last pass end its prefill of
  a prompt reaches short of the end, and `cold_store_len`, where a cold
  prompt's prefix is stored ("Checkpoints" under the lessons below). Without
  all three of `payload_bytes`, `save_payload` and `load_payload` the session
  has no snapshot: a save or load is refused ("this model has no session
  snapshot") and the server's KV cache logs the skip.
- `spec`: what a speculative cycle drafts, and a greedy cycle where the family
  has its own drafter.
- `batch`: one decode step for several sessions.
- `memory`, `streaming`: what a context costs, for admission and placement;
  how the experts stream from disk.
- `tools`: the command line's first-token test, graph test, imatrix
  collection and one-prompt generation.

Where a NULL entry has a meaning, it is this, by group:

- `load`
  - `vision_supported`: whether this file takes a vision model, its weights
    bound once it is open by `vision_bind`. NULL: none.
  - `vision_encode`: the GPU encoder of a vision model that is not
    DeepSeek's, `grid_h` x `grid_w` patch rows into the model's embedding
    rows. NULL: none; the engine runs DeepSeek's tower, which V4 and V4.1
    share, from `ds4/core/`.
  - `vision_encode_image`: a family that takes the image itself, with its own
    preprocessing and encoder, returning the rows (malloc'd), how many, the
    content's size and the merged grid. NULL: one of the two paths above.
  - `display_name`: the name the engine reports, where the file's metadata
    decides it. NULL: the shape's.
  - `narrow_each`: each weight of the bound layers that the file widened from
    the checkpoint's precision and decode reads narrow
    (`ds4_gpu_narrow_build`); the memory guard counts their copies beside the
    model, and the engine builds them once the family's admission has passed.
    NULL: none (V4.1 builds and counts its own).
- `chat`
  - `vision_turn_open`, `vision_turn_close`: the family's turn markers around
    a user or tool message with images; the engine's one image-turn builder
    (`ds4_chat_append_vision_turn` in `ds4.c`) writes the text and the images
    between them. NULL: the shared DeepSeek and GLM wrapper.
  - `vision_turn_text`: how that builder tokenizes the message's text between
    images (HY4-Flash escapes its markers). NULL: plain BPE, with a tool
    response's close tag escaped.
- `streaming`
  - `decode_experts_streamed`: whether a layer's decode experts stream. NULL:
    every layer's do.
  - `static_map_supported`: whether decode's static map can be used. NULL:
    the experts' layout decides.
- `memory`
  - `placement_caches`: the caches placed beside the weights, where the
    family reserves its own. NULL: each layer's KV cache.
  - `layer_kv_bytes`: a layer's KV cache (with `caches_per_session`, whether
    it is reserved for every session). NULL: DeepSeek's.
  - `shares_workspace`: whether this engine's sessions share one prefill
    workspace, the part of `scratch_bytes` the context estimate names
    `shared_scratch_bytes`; a further session is then counted as its caches
    and the rest of its scratch. NULL: every session counts its own workspace.
    `process_scratch_bytes` is a separate part of `scratch_bytes`: process-wide
    buffers are counted once even when the sessions do not lend a workspace.
  - `session_context`: adds to the context estimate what this engine's
    sessions allocate beyond it (GLM: a tensor world's exchange rows, the
    prefill rows' hidden state once for each rank, and the drafter's
    buffers, its prime rows in `shared_scratch_bytes`), so the first session
    and every further one are counted at what they allocate. NULL: nothing.
  - `slice_context`: what a pipeline stage's context costs, over the layers
    it holds. NULL: the launch guard counts every layer's cache on every
    stage, which refused Muse Spark's `31:output` stage on a 128 GB Mac at a
    262,144-token context for KV it would have held half of (GLM-5.3 and
    Muse Spark answer it).
- `stage` (the pipeline's speculation, where the head stage drafts)
  - `spec_ready`, `spec_drafts`, `spec_judge`, `spec_commit`, `spec_draft`:
    `spec_ready`, the session verifies its slice of a block's rows with its
    state saved and puts back what the verdict does not keep; `spec_drafts`,
    the session holds the predictor (the head stage); `spec_judge`, the kept
    rows from the family's own argmax of the rows; `spec_commit`, a verify's
    kept rows committed and the rest put back; `spec_draft`, the drafts that
    follow the kept rows, at most `DS4_SPEC_PIPE_MAX_DRAFTS`. NULL: the
    family's pipeline does not take part; `spec_judge` NULL alone: the kept
    rows come from the rows' logits.
- `session`
  - `cpu_refusal`: the sentence a CPU session is refused in. NULL: it runs.
  - `steering_ffn`, `steering_loaded`, `set_steering_ffn`: live FFN steering,
    the scale, whether a vector is loaded, a new scale. `steering_ffn` NULL:
    the DeepSeek graph's scale; the other two are called on every GPU session
    without a check, so a family that serves live steering sets both. A
    family steers by loading the file when its session is created
    (`directional_steering_dirs_load`, `ds4.c`: one `n_embd` row a target
    layer, and a file of another size refuses the session) and projecting
    each layer's attention and FFN outputs with
    `ds4_gpu_directional_steering_project_tensor` on the whole row, after any
    tensor gate's sum and before the residual, in every path that runs a
    target layer: decode, prefill, the session batch, a verify window, a
    stage and a rank. HY4-Flash batches its projections, but steers each
    row with that session's vector and scale, not the scratch owner's.
    A fused kernel that never writes that row stands aside while steering
    is on. A family that does not steer refuses
    `--dir-steering-file` at open; Muse Spark took it and served unsteered
    text without a word until 2026-11-01.
  - `checkpoint_current`: whether the graph's position is the checkpoint's.
    NULL: always.
  - `draft_counts`: the drafter's own counts for the session so far, the
    cycles it ran and the drafts it proposed, `UINT64_MAX` where it keeps no
    such count. NULL: the family drafts nothing.
  - `sync_images`: the images of a multimodal sync handed to the family's
    graph; it is called with NULL images when the sync ends.
  - `can_rewind_to`: whether `rewind_state` can roll this session back to
    `pos` without rebuilding from 0. NULL: never.
  - `rewind_state`: the state at a position restored by a rewind (true), with
    the checkpoint valid. NULL: never.
  - `drafts_rewind_in_place`: whether this session's drafted blocks rewind in
    place. NULL: `rewind_state`'s presence answers. A family whose state goes
    back only after some of its drafting loops answers false while another
    drafts, so the server hands the session its block rule
    (`ds4_session_set_block_limit`) and no rewind rebuilds the prefix.
  - `prefill_frontier` (the `session` group above, `ds4_session_prefill_frontier`). NULL: the prefill keeps its checkpoint at every chunk it reports.
  - `cold_store_len` (`ds4_session_cold_store_len`): where a cold prompt's
    prefix is stored, given the prompt's length and the store length the
    boundary rules give it. It answers a length at or under the store length
    that the family's own prefill can hold as a checkpoint, or 0 for the
    server's cut. NULL, and 0, keep the store point rounded down to the
    prefill chunk.
  - `tp_local_state`: under tensor parallelism, the state this rank holds and
    no other does (GLM-5.3's KDA heads, Muse Spark's KV heads under its
    attention cut), for the leader to write the whole
    checkpoint from every rank's part; `save_payload` on the leader then reads
    the workers' parts from `tp_peer_state`, and `load_payload` takes this
    rank's. NULL: every rank holds the same state.
- `spec`
  - `draft_tokens`: the tokens a cycle drafts. NULL: the support model's
    (`ds4_engine_support_draft_tokens`, which a family's own hook returns
    where its drafter is the support model, as V4's does off a pipeline).
  - `argmax_cycle`: a greedy speculative cycle, where the family has its own
    drafter or a pipeline of its own. NULL: the support model's, DSpark or MTP
    (`ds4_session_eval_speculative_argmax_support`, which V4's hook runs
    everywhere but on a pipeline whose stages verify).
- `batch`
  - `supported`: whether the family batches these sessions. NULL: each
    session's own check, `session_ok`.
  - `support_ok`: whether the family's batch keeps the loaded support model's
    state for each session as a plain step does. NULL: a support model takes
    every batch to turns.
  - `dense_update`, `committed`: before and after a session takes its token
    at a position, whether the step updates its dense cache, and what the
    family notes then. NULL: never.
  - `log_family`: the family's name in the batch's log line. NULL: deepseek.
- `tools`
  - `collect_imatrix`, `generate`: imatrix collection and the graph
    generation of one prompt, where the family runs its own. NULL: the
    DeepSeek graph's.
- `tp`
  - `open`, `prepare`, `bind`, `unbind`: at open, the splits this run can
    take, settled from its switches and the file before anything binds (false
    refuses, the reason printed); `prepare` before the slab is attached (the
    schedule a gate it adds needs); `bind` after the shared views and the
    vocabulary's shares (its own splits, refusals and lines, and the names of
    the splits it runs appended to the bind's one line); `unbind` when the
    world goes. NULL: nothing beyond the experts.
  - `disk_tables`: the leader's disk-only tables a worker reads from it when
    `DS4_TP_TABLES_FROM_LEADER` is set (`core/ds4_core_disk_rows.c`), opened
    for its server; their index is the worker's table index. NULL: a family
    with none.
  - `gate_schedule`: the gate slots one token fires, in firing order. NULL:
    ATTN and FFN of every layer.
  - `vocab_split_now`: whether this plain one-row eval takes this rank's rows
    of the output head. NULL: never.
  - `worker_head_unread`: nothing reads a worker's output head in decode or
    verify (it drafts nothing, judges nothing, sends the leader no rows, and
    its hash covers the residual), so a worker computes none
    (`ds4_engine_tp_head_read`, the one answer for a rank, which also holds
    the vocabulary splits and `DS4_TP_WORKER_HEAD`). False: every rank
    computes its head.
  - `prefill_expert_shares_unused`, `prefill_dense_shares_unused`,
    `prefill_rows_shares_unused`: prefill's own expert, dense and rows shares.
    NULL: the family takes them; else the sentence saying why they are not
    used. `prefill_dense_shares_note` is what the dense shares' line adds.
  - `expert_slots_unused`: a row's routed experts by slot
    (`DS4_TP_EXPERT_SLOTS`). NULL: the family's MoE takes the shared routed
    kernels; else why not.
  - `attention_cut`: this rank's attention heads as the dense table cuts
    them (the first, the count, of how many, in blocks of how many); the
    planner fits its attention against this fraction rather than the
    table's. NULL: the family's attention runs the table's fraction as it is.

A family that has no graph of its own for something says so the way the
others do: an entry that refuses in the engine's words, or a property, never a
silent fall-through to another family's arm.

## Tensor splits

Under tensor parallelism every rank holds the whole model's shape and computes
its part. Two things are cut, and every cut takes its range from one place:

- **The routed experts**, by `ds4_tp_expert_range`: the share table
  `DS4_TP_EXPERT_SHARES` (one count per rank, for the world it was given for,
  summing to the expert count) or `floor(experts / world)` each with the rest
  on the last rank. A prompt's prefill can own its experts by its own table
  (`DS4_TP_PREFILL_EXPERT_SHARES`); every rank then maps the union of its two
  ranges. A family that maps only its own share at open says so with
  `tp.own_shard`.
- **Dense dimensions** (heads, rows, vocabulary), by `ds4_tp_dense_split`:
  `units` cut on multiples of `align`, by the dense table
  (`DS4_TP_DENSE_SHARES`, one weight per rank) in the world it was given for,
  else evenly. A prompt's prefill may take its own dense table
  (`DS4_TP_PREFILL_DENSE_SHARES`), and only the splits that carry nothing from
  one token to the next can: a recurrent head's state lives on the rank that
  owns it, so those heads keep decode's table.

What a split needs of the file is checked at open (`tp.open`), and a split the
run asked for that the file cannot take is refused there, in the engine's
words. A row cut or a K-slice of a quantized matrix is cut on its blocks: Q8_0
rows by 32 (the vocabulary's rows by 32-row blocks too), the K-slice of an
output projection on Q8_0 blocks, which is why the GLM and Qwen3.8 splits
require Q8_0 projections.

Every split adds gates, an ATTN or an FFN gate per layer
(`DS4_TP_GATE_ATTN`, `DS4_TP_GATE_FFN`), where the ranks' partial sums are
added. A third kind, `DS4_TP_GATE_SELECT`, is one rank's rows for every other
rank rather than a sum, and its firing order is the rule that shapes a
schedule: gates fire in ascending slot order, so a family that needs a layer's
selection names it at (il-1, SELECT), the slot before the attention gate that
reads it. `tp.layer_gates` may return SELECT for a layer; the default schedule
is ATTN and FFN of every layer, so a family that fires no SELECT keeps exactly
the gates it had. `tp.gate_schedule` names exactly the gates the graph fires,
in firing order (`ds4_tp_gate_mask` builds it from the family's per-layer
gates); a schedule naming a gate the graph never fires breaks the
gate order at the first token. SELECT runs on every schedule: rank 0 encodes
the send role and the others the receive role, on the mesh it rides the links
to rank 0, on the heads, cube and ring schedules it goes one way from rank 0
over the schedule's own sockets (`tp_select_one_way`), and a prefill chunk
takes `ds4_tp_big_gate_select` (`DS4_TP_BIG_SHAPE_SELECT`). The sender writes
a footer of `DS4_TP_SELECT_FOOTER_BYTES` at the end of the slot's first row,
so a payload leaves those bytes clear. A split pays only where the bytes it takes off
the slower rank outweigh the gates it adds, so each one is measured, and each
starts opt-in.
Every switch a split adds is one every rank must be given alike: it
goes in `tp_split_switches` in `ds4_tp.c`, which the hello compares, and a
world whose ranks differ is refused. `tp.bind` prints the family's own lines
and adds its splits' names to the bind's one line of splits, so a run's log
proves its setup.

Every split works at any world from two up: no split, schedule or verify path
may assume a pair, and one that cannot take a world refuses it at open in its
own sentence. V4.1 was the last exception: its gates returned without
exchanging at any world but two, so it refused a third rank until
2026-10-24, when its sums went through the mesh's rank-ordered reduce and its
shared expert's turns from parity to `il % world` (under the lessons'
"Decode and verify", "The routed step's leftovers").

## Prefill

A prompt's prefill can be cut two ways on a tensor world: in halves (each
rank takes a share of the chunk's rows through the whole layer,
`DS4_TP_PREFILL_HALVES`, `DS4_GLM_TP_PREFILL_HALVES`,
`DS4_QWEN4_TP_PREFILL_HALVES`) or by rows of the dense work
(`DS4_GLM_TP_ROW_SPLIT`, `DS4_QWEN4_TP_ROW_SPLIT`, and V4.1's default form).
The rows table is the prefill rows table when the launch gives one
(`--tp-prefill-rows-shares`, compared at the hello) and otherwise the dense
table, in `ds4_rows_table` and `ds4_rows_table_tail`. A measurement is believed
only with the engine's own line that the path ran (`in halves`, `by rows`) on
both ranks. Under `DS4_TP_PREFILL_FOLLOW=1` V4.1's table is cut by a plan the
ranks make chunk by chunk (`DISTRIBUTED.md`, "A prompt's prefill follows the
ranks"); a family adopts it by crossing `ds4_rows_follow_chunk` where a
prefill chunk begins on every rank, and only there, and passing
`ds4_rows_follow_plan` to its table. GLM-5.3 Flash's rows form has
(`glm_graph_forward_indexed_tokens`, outside a verify block, and
`glm_tp_rows_table`) and Qwen3.8's (`qwen4_family_prefill`,
`qwen4_graph_tp_rows_table`); Muse Spark's has not. A family that masks a
rank's experts itself takes its rows form's range from
`ds4_rows_follow_experts`, which answers with the launch's prefill range when
no plan is in force (Qwen3.8). Under
`DS4_TP_DECODE_FOLLOW=1` the decode split moves between passes
(`DISTRIBUTED.md`, "Decode follows the ranks"). A family whose decode reads
its expert range at each dispatch through the core, and holds it nowhere
else, sets `tp.decode_follow_experts` (V4.1, GLM-5.3, DeepSeek V4). A family that masks a
rank's experts itself sets it too and asks `ds4_tp_decode_experts` at each
dispatch before the range its graph holds, except inside a chunk of a prompt's
prefill past the one-row and flag gates, which keeps the launch's range, or
the plan under the rows form (Qwen3.8: `tp_prefill_chunk`). A family
whose heads are cut in blocks sets `tp.decode_follow_heads`, has its head cut
ask `ds4_tp_decode_heads` before the dense table, and names in
`tp.decode_heads_moved` whatever a session graph holds of the cut (V4.1:
`tp_head0 / tp_heads`). A family that keeps an expert range in its graph from
the session's creation and does not ask (Muse Spark) sets neither.

The core rows runtime (`ds4_rows_ffn`) tags its two FFN gates, the all-gather
of the experts' input rows and the partials' return, marking each with this
rank's rows, the chunk's and the family's floors for the tail rank and for
every rank (`tail_min_rows`, `rank_min_rows` in the ops), and tags every other gate a family sends through
`ds4_rows_peer_gate` as a hand-off. The gate thread times each rank's work
from its release at one gate to the GPU's arrival at the next, in three
buckets: before the hand-offs (its own experts of the layer before and what
precedes its raw and cache hand-offs), the per-row stages up to the input
gate, and its experts over the other ranks' rows up to the partial gate. Only
layers where the rank holds part of the rows count, so a layer the tail rank
runs alone (V4.1's suffix with the split suffix off) does not dilute either.
At the prompt's end, beside the gate-wait line, it prints them with the waits
at the hand-offs and at the two gates (`ds4-tp: balance prefill by rows: ...`), and the
supervisor's planner sizes the rows table from the first two buckets and the
prefill expert table from the third: each gate is a barrier, so a layer costs
the slower rank's per-row stages plus the slower rank's experts, and the two
tables move the two terms apart. A family on the core rows runtime prints the
line without code of its own beyond its floor.

A layer that carries a recurrent state across rows (GLM-5.3's KDA, Qwen3.8's
delta net) passes it rank to rank through `ds4_rows_chain_receive` and
`ds4_rows_chain_send` (`core/ds4_core_rows.c`): each rank after the first waits
for the state the rank before it ends on, and the last rank's final state goes
back to every other rank through the family's trail. The chain runs rank after
rank; only the work around it runs side by side. So a rank posts its receive
before its projections, waits at the recurrence, and sends right after the
recurrence, before its output projection, which reads neither state.

A family that reads a disk table's rows for its prompt (V4.1's Engram, Qwen3.8's n-grams, HY4-Flash's Engram)
reads them on `ds4_rows_ahead` (`core/ds4_core_disk_rows.c`), ahead of the chunk that uses them, the next
chunk's during the current one: the core owns the thread, the ready count its layers wait on, the cancel and
the join; the family supplies only its read, which publishes how many tokens' rows are in. Two reads in
flight keyed by position are `ds4_rows_ahead_pair`.

A table the file itself carries is not mapped when the disk-table mode does not warm it: the model's map
stops at the table's offset. The family reads its own rows with `pread` then, and asks the leader only
when it has no file of its own. `disk_tables` names the table's offset and its block width, so the block a
worker asks for is the block its kernel reads.

## Speculation

A family's drafter plugs in where the family's own cycle runs: `verify` for a
sampled block, `spec.argmax_cycle` for a greedy one, `tp.worker_cycle` or
`tp.worker_verify` for a tensor worker following the leader, `batch.spec_argmax`
for a batch. The drafters today are DFlash 2 (GLM and Muse Spark), DSpark
(DeepSeek V4), and the MTP layers a file carries (GLM, Qwen3.8). DFlash 2's
drafter is shared (`ds4/core/ds4_core_dflash.c`): a family that takes it
names its target layer count (`spec.dflash_layers`), captures the residual
stream after each target layer into the drafter's rows, commits the rows it
keeps, hands the draft pass its embedding and head, and on a pipeline returns
its drafter state and its verify commit (`stage.dflash`, `stage.dflash_commit`).
A verifier is exact: the rows it keeps are the
tokens a one-token decode would have produced, on one machine and on any
tensor world, and the identity gate that checks it reads each answer's
reasoning as well as its content.

Exact is a word about greedy requests, and about sampled ones. A sampled request
kept a cycle's drafts while they were the target's greedy tokens unless the
engine ran with `--mtp-exact-sampling`, which the app passes with every drafter
since 2026-10-27; a new family's verify keeps a sampled request's drafts by the
shared rule (`ds4_spec_keep_sampled`, `ds4/core/ds4_core_spec.c`): set
`s->spec_sampling` for the cycle, give the verify window its `logits` read,
on a pipeline let the head stage judge (`ds4_session_stage_judge_sampled`),
and on a tensor world whose ranks run the cycle in step take
`ds4_spec_tp_verdict` where the argmax decides: the leader judges and every
worker takes its kept count and residual token, under the cycle flags the
leader sent (`tp_leader_judges`, `tp_start_snapshot`). Every drafter's checks were greedy until
2026-10-27, so nobody saw what the shipped path does to sampled output: on each
family's 100-prompt official set, one seeded sample a case scored by the same
run, the sampled texts as shipped read greedier than with the drafter off (V4
-13.39% NLL, standard error 3.31%; Qwen3.8 -8.87%, 5.08%; GLM-5.3 Flash
-6.35%, 3.00%; 2026-10-27), and exact sampling kept the distribution (V4 identical, Qwen3.8
+4.18%, GLM-5.3 Flash +6.21%, each within two standard errors) at less of the
speed (over drafter off: V4 +0%, Qwen3.8 +22%, GLM-5.3 Flash +8%, against +32%,
+37%, +16% as shipped). A family's drafter is measured three ways on sampled
requests -- off, as shipped, exact -- beside its greedy texts, and whether it
drafts as the app ships it is a row of `supervisor/defaults.tsv` that the
long-path gate holds every launch to (V4.1's drafter sat off every entry for a
day with every gate passing).

A family that runs on the core's verify window (`ds4_spec_window_ops`,
`ds4/core/ds4_core_spec.c`) plugs in only what touches its own state:

- `chunk`: the rows its forward takes at once on its row-exact path, at most
  `DS4_SPEC_WINDOW_CHUNK`; below 2, every cycle is a plain step.
- `plain`: one step of the token at a position, which commits it, and the
  target's next token.
- `begin` (optional): before the window's first forward, for a family whose
  rejected rows leave state a later row cannot overwrite.
- `forward`: a range of the window's rows and the target's argmax after each.
- `keep`: the forwards ran some rows; leave the state after the first `kept`,
  with `next` the target's token after the last of them.
- `draft` (optional): drafts after the kept rows, given the token after each
  kept row; asked for one when the window takes copies, so its own state
  follows the kept rows.
- `pair`: the family runs this window on two machines, where the depth rule
  keeps every window even (3 or 7 drafts), a choice still to be measured on
  ours.
- `logits` (optional): a row of this cycle's forwards; a family that has it
  verifies a sampled request under exact sampling by the shared rule.

## Before a default flips

1. The family's `make test-*` targets pass.
2. The golden runs through the app match exactly: recorded before the
   change and run again after it, the family on one machine alone and on the
   pair, every decoding and prefill path, texts with their reasoning and
   per-token scores.
3. The quality score stays inside the machine's own spread: the long
   fixture's per-token NLL for GLM and Qwen3.8, the long-prompt consistency
   score for DeepSeek V4.
4. The rates stand beside the score: the pair against each machine alone,
   under the same conditions, through the app.

A new path ships opt-in; its default flips in a landing of its own that
carries the score.

## New-family quality baseline

While a new family is being ported and brought up, map its `general.architecture`
in `scripts/gate_reach.py` (`FAMILY_OF_ARCH`) and keep the family in
`NONRELEASE_DIRS` in `scripts/quality-gate.py`. In that pre-release state,
performance-only `clients/jw.py` `arms` runs (where `intelligence` is `null` and
`performance` is set) skip the `~/.jucee/quality-gate.json` baseline requirement,
while release families and any intelligence/score arms stay strictly gated.

Before promoting the family to a release family and gating kernel optimizations:

1. **Build and register an independent-teacher official score set.** Collect
   prompts and reference continuations from an independent teacher or reference
   runtime into `bench/data/score-<family>-official.jsonl`, wire it into
   `bench/make-data.py`, and register a `score` row (`<family>-official`,
   `kind = score`, `file = data/score-<family>-official.jsonl`, `arch`, and
   `context`) in `bench/sets.tsv`.
2. **Pin a pre-optimization control build and record its anchor.** On a
   reviewed, pre-optimization commit built on top of `main` (before kernel
   optimizations land), create the control tag `refs/tags/quality-base/<model>`.
   Run a standalone Benchmark of that build on the leader (single session, full
   `<family>-official` score set, no performance tests), then register the
   completed run as the immutable anchor:
   `python3 scripts/quality-gate.py record MODEL BENCHMARK_ID`.
3. **Promote the family into `RELEASE_FAMILIES`.** Once both the official score
   set and the recorded anchor exist, move the family from `NONRELEASE_DIRS`
   into `RELEASE_FAMILIES` in `scripts/quality-gate.py` (see `scripts/README.md`
   for `quality-gate.py check` and `arms` usage).

## Pre-landing live pair gate for a new family

Synthetic loopback tests (`rdma_active == 0`) and Benchmarks (`prompt_cache: false`)
do not exercise real RDMA verify windows (`ds4_tp_batch_block_begin`), live gate
waits, or multi-turn TP checkpoint eviction and restore (`DS4_TP_FRAME_STATE_PUSH`).
Because a newly added family has no standing entry in `~/.jucee/long-path-gate.json`
yet, run `scripts/long-path-gate.py` once on real weights before landing the new
family onto `main`:

- If a single Mac holds the model alone, seed it with `python3 scripts/long-path-gate.py refs MODEL --leader <studio>` and then run `python3 scripts/long-path-gate.py check MODEL --leader <studio>`.
- If the model only fits across the pair, register it with `python3 scripts/long-path-gate.py pair-only MODEL --leader <studio>` and then run `python3 scripts/long-path-gate.py check MODEL --leader <studio>`.

The pair check automatically inspects both ranks' new logs for unblocked multi-row
RDMA verify fallbacks (`without an armed verify window`), TP barrier or gate
exchange failures, multi-second GPU command-batch stalls (`> 5000 ms`), and slow
multi-turn TP checkpoint restores (`> 10000 ms` total `sent + loaded`) at zero
extra runtime cost on normal kernel changes.

## Engine Optimization Parity checklist

A new architecture is **not** ready to ship once it merely loads, passes exactness,
and has basic single-GPU kernels. Before declaring a new family done, audit and
implement **every optimization already shipped on existing release families**
below (for **every** quant the family ships — e.g. both `IQ2_XXS`/`Q2_K` and
`MXFP4`, `Q4_K`, or `BF16`). Do not silently skip an item because bring-up speed
already jumped; an item may be omitted only when the architecture's math genuinely
cannot run that path, with a written justification approved by the operator before
landing (see `AGENTS.md`):

1. **M5 NAX & Metal 3 prefill across all shipped quants (`ds4/core/`):**
   Wire dense projections, grouped MoE / FFN, and FlashAttention onto the shared
   `ds4/core/` M5 NAX (`_nax` / `naxsg_db`) kernels and Metal 3
   `simdgroup_float8x8` fallbacks for non-M5 Macs (`DS4_METAL_DISABLE_METAL4=1`),
   verified on every quant format the family ships (not just one quant).
2. **Distributed `TP_ROWS` prefill (`ds4/core/ds4_core_tp.m`, `supervisor/tensor.c`):**
   Wire row-split prefill (`tpPrefillRowsShares` / `DS4_*_TP_ROWS`) with BF16
   gathers/partials and RDMA/compute overlap (as in DeepSeek V4.1, GLM-5.3, and
   Qwen3.8; see [DISTRIBUTED.md](DISTRIBUTED.md)) plus BF16 big-gate compression
   on any head-split fallback path, and prove prefill gate-wait share with
   `DS4_TP_BIG_GATE_DEBUG=1` + `jw.py profile`. Never stop at synchronous FP32
   big gates if they burn a large fraction of pair prefill wall time.
3. **RDMA verify windows & TP lockstep safety (`ds4/ds4_tp.c`):**
   Arm `ds4_tp_batch_block_begin` / `end` (or `ds4_tp_batch_block_begin_slot_rows`
   for per-slot schedules) for all multi-row verify/batched decode passes on both
   `N = 2` and `N >= 3` meshes, guard mid-layer cancellation so rank 0 never breaks
   lockstep, and fail fences immediately on dead TP.
4. **Long-context decode & drafter attention (`ds4/core/`):**
   Use fused GQA/MLA Split-K FlashDecoding (`b=1` decode and `b=2..8` NAX verify)
   and BF16 head-major drafter KV rings so long-context decode (32K–128K+) does
   not amplify KV bandwidth or overflow VRAM ceilings.
5. **Decode-on-leader & dynamic expert rebalancing (`supervisor/tensor.c`, `ds4/`):**
   Implement `.tp.lockstep_min_rows` (`DS4_TP_DECODE_LEADER` /
   `tp_arch_decodes_on_leader()`) and dynamic prefill/decode expert balancing
   (`tp_arch_moves_experts()` / `tpPrefillShares`) unless the architecture cannot
   support them and the operator has approved omitting them.
6. **Multi-turn session resilience & batching (`ds4/`):**
   Support native concurrent batching, streaming worker `DS4_TP_FRAME_STATE_PUSH`
   (bounded buffer, no multi-GB worker `malloc` spikes), `F_NOCACHE` weight
   packing, partial live prefix rewind (`thinking_live` / ring window bounds),
   and clean `N = 2` + `N = 3` exactness tests.
7. **Server protocol, tool-call, and reasoning parity (`ds4/ds4_server.c`):**
   Cover OpenAI Chat, OpenAI Responses, and Anthropic Messages endpoints,
   enforced `tool_choice: "none"` suppression, unclosed-thinking tool-call
   recovery, prose/sentinel tracking, and non-RFC-8259 JSON escape/control-char
   sanitization with unit tests covering every failure mode.

## App, Wizard, Downloads, Gates & Docs checklist

Adding the engine under `ds4/models/<family>/` is only half the integration.
Before declaring a new architecture shipped, check every cross-component table
below (skip a bullet only if the architecture genuinely does not use that path):

1. **GGUF allowlist & header parsing (`supervisor/gguf.h`, `supervisor/gguf.c`):**
   Add the `general.architecture` string to `gguf_arch_supported()` (otherwise
   Add model and `POST /models` reject it with `400 unsupported_model`), and
   read every shape key the planner needs.
2. **Engine argv, sampling, and drafter detection (`supervisor/engine_ds4.c`):**
   Add maker sampling defaults in `g_maker_sampling[]`, drafter filename/tag
   matching (`engine_names_dspark_file` / `engine_names_dflash_file` /
   `engine_dflash_tag`), and streamed-drafter / worker-split rules.
3. **Planner, memory fixtures, and tensor options (`supervisor/planner.c`, `supervisor/tensor.c`, `tests/<family>_graph_bytes.json`):**
   Add shape/context/graph memory formulas, Co-Prefill eligibility, SSD
   streaming support, `tpPrefillRowsShares` / `tp_arch_decodes_on_leader()` /
   `tp_arch_moves_experts()` (per the Engine Optimization Parity checklist above
   — only omit a tensor mode with operator approval if the engine cannot support
   it), and `tests/<family>_graph_bytes.json`.
4. **Shipped defaults & defaults audit (`supervisor/defaults.tsv`, `scripts/defaults-check.py`):**
   Record the shipped drafter rows (`alone`, `tensor`, `pipeline`) in
   `supervisor/defaults.tsv` AND add the arch's drafter switch to `SWITCH`
   (and `VISION`, if applicable) in `scripts/defaults-check.py`.
5. **Downloads catalog & Setup Wizard (`ds4/download_model.sh`, `supervisor/settings.c`, `ds4/tests/test_model_download.py`, `tests/supervisor_c_test.sh`):**
   - Add runnable main target(s) and companion/drafter target(s) to
     `ds4/download_model.sh` (`--list-tsv`, `--help`, exact `expected_bytes`
     and `expected_sha`, using `download_joined_split` for multi-shard GGUFs).
   - Add each package to `package_metadata[]` in `supervisor/settings.c` with
     its per-package Setup Wizard `rank` (ranked by effective intelligence per
     quant variant, e.g. lossless Pure ahead of Squeezed), `resident_gib`,
     `file_gib`, `join_gib`, `support` / `companion`, `dspark` / `mtp`, and
     exact `"<N> GB + SSD streaming"` wording in `memory` so
     `catalog_stream_gb()` parses it. Wire `dspark_beside()` / `dflash_beside()`
     if the drafter uses a non-default filename tag.
   - Add download/join/checksum tests in `ds4/tests/test_model_download.py` and
     `/setup/pick` ranking + SSD-streaming coverage in
     `tests/supervisor_c_test.sh`.
6. **Console UI (`console/app.js`, `tests/console_ui_test.js`):**
   Add every runnable catalog ID to `PACKAGE_TIERS` (`pure` / `fresh` /
   `squeezed`), map the arch in `modelArchFamily()` / `tpSwitchFamily()` /
   `TP_SWITCHES`, verify `dflashFamilyFor()` / `dsparkDraftFor()` and
   `componentArchKind()` for any new drafter/vision arch, and add assertions
   in `tests/console_ui_test.js`.
7. **Gates & benchmarks (`scripts/gate_reach.py`, `scripts/long-path-gate.py`, `scripts/quality-gate.py`, `bench/sets.tsv`):**
   Add the arch to `FAMILY_OF_ARCH` in `scripts/gate_reach.py`, add it to
   `COPREFILL_ARCHES` in `scripts/long-path-gate.py` if Co-Prefill is
   supported, and keep it in `NONRELEASE_DIRS` in `scripts/quality-gate.py`
   until its official score set (`bench/sets.tsv`) and anchor exist.
8. **Recipes & public docs (`recipes/`, `SUPPORT_MATRIX.md`, `AGENTS.md`):**
   Add reproducible conversion recipes under `recipes/` (no broken index URLs
   for single-file checkpoints), update every table in `SUPPORT_MATRIX.md`
   (tensor types, release targets, companions, tools, sizes, machine starting
   points, and distributed/Co-Prefill/drafter notes), and update the active
   release families list in `AGENTS.md`. Run `python3 scripts/doc-lint.py`.

## What the last families got wrong

Between 2026-10-13 and 10-18 the families went through a refactor onto the table, the shared matmul, tensor worlds of two and three ranks, pipelines and the prompt cache on all of them; the faults below run from 2026-10-07 on. Each item below is a fault one of them
shipped or nearly shipped: what it was, how it showed, what fixed it, and the
check that catches it now. A new family meets them in this order,
the table's own. Where and how to measure is in
[PERFORMANCE.md](PERFORMANCE.md) ("Where and how to profile").

### Load and the table

- **Streamed experts take the shared kernels by address.** The engine's
  expert cache holds each streamed expert in a buffer of its own, so the
  rows cannot be reached as base + id * expert_bytes. Rather than a copy of
  the routed kernels beside the cache (the first families' way, in
  `ds4_gpu_routed_moe_*`), the core's one-row pair has an address form: the
  host writes each selected expert's GPU address into a table a layer and the
  kernel reads the rows there, a zero address leaving the row untouched. Muse
  Spark (2026-10-19) seeds the cache with a chunk's distinct experts after
  its router, runs the address kernels, and refuses -- with the expert's id
  -- rather than compute with a hole. A new family that streams does the
  same three calls; its dense tensors it keeps resident through
  `load.ssd_static_decode_spans`, and its admission counts the file less its
  experts plus the cache's budget, not the file.
- **A vision encoder is the core's ViT with the family's tables.** Muse
  Spark's Perception Encoder (2026-10-19) is the fourth encoder, and the
  first on the shared ViT (`ds4_gpu_core_vit_encode`): the family binds the
  file's offsets and hands over the window order, the positions and the
  resized position table; the window attention runs as segments of the
  shared vision attention, so no family kernel exists for it. The reference
  (llama.cpp's clip graph, mlx-vlm's vision model) is read for four things a
  ViT can hide: which quarter of a head turns by which axis, the channel
  order of the pixel shuffle, whether the GELU is exact, and how the
  position table is resized at the border. Each is a named failure mode in
  `test_vit_encoder`. A reading is not enough for the rope's pairing: the
  HF model pairs dim i with dim i + D/2 (rotate_half over [w, h, w, h]
  frequencies) and the encoder was written that way, the kernel test
  passing against a reference written from the same reading; the model
  then called a red disc and a blue square "small dark shapes". The GGUF's
  q and k rows are laid out for llama.cpp's pairing (adjacent dims of each
  half, the first half by width, the second by height), so the encoder's
  rows had a cosine of 0.16 to llama.cpp's on the same file paired the HF
  way and 0.995 and above paired llama.cpp's way. An encoder's rows are
  compared with llama.cpp's on the same image before its first landing:
  llama-server with `--mmproj` and `MTMD_DEBUG_EMBEDDINGS=<file>` writes
  them, the family's `DS4_MUSE_VISION_DUMP=<file>` (through the app, in the
  entry's environment) writes ours in the same format, and a row-for-row
  cosine says which stage to read next. Rows computed are not rows
  placed: with the rope fixed the model gave the same words, because the
  family's graph had no reader of the session's image spans (Qwen keeps
  them on its graph and overlays the rows at its embedding step; Muse ends
  the chunk's batch after the embedding norm and writes them over the
  placeholder rows). The engine's line saying which rows went to which
  positions, and the model's own answer to an image whose content is
  known, are the check; a line saying the image was encoded is not.
- **Check the routed-expert rows against bandwidth, by weight type and by
  machine.** Muse Spark's IQ2_XXS expert matvecs ran at about half of what
  each machine reads (bytes of eight experts' rows over the encoder
  timeline's time a call), while its dense Q8_0 rows ran near the peak. The
  shared expert kernel's generic form branches on the weight type for every
  element; its specialized form (function constants for type and width,
  the same lane walk and sums) had been chosen per device for MXFP4 and the
  M3 Ultra only. Specialized on M5 for IQ2_XXS (2026-10-19), the pipeline gained 4.1%
  with the same text. A new family with a new expert type measures its
  rows the same way before it writes a kernel of its own; one row a SIMD
  group beat two here. Specialized, they still read at half the bandwidth:
  a codebook read from the constant address space at the data's own
  indices is the cost, and copying the codebook and sign table into
  threadgroup memory, gate and up walked together with each lane's sums
  unchanged, gained another 4.2% at the same bits. A family whose weights
  decode through a lookup table checks where that table is read from.
  What did not pay after it: two mid rows a SIMD group (two down rows were
  within noise), a router choosing by rank with one barrier, and the
  attention reading its last partial block in place of a pad copy. The
  timeline had charged the router and the pad 26.6 and 35 us a layer, but
  it inflates small dispatches: each replacement measured slower on the
  pair, so a small kernel's figure there is a reason to measure, not to
  rewrite. Split into its parts (`MUSE_ROUTED_BW=1 ./tests/test_muse_kernels`,
  2026-11-01, eight fresh experts a call from a 64-expert pool), the gate/up
  ran 190.4 us on the M5 Max and 102.9 on the M5 Ultra for 69.2 MB, and a stub
  with the kernel's grid, lane map and tables that only loads the weight
  bytes ran 176.0 and 98.7 (393 and 701 GB/s), against a fresh Q8_0 matvec of
  the same bytes at 512 and 982; the down's weight-only stub 99.6 and 55.6 us
  for 34.6 MB against the kernel's 117.3 and 69.4. The activations as the
  lanes read them added 2-5%, the codebook gathers 9-14% of the down, and
  cached weights saved 0.5-8%, so neither the activations, the arithmetic nor
  the bandwidth sets the time: the weight-only stub does, and it differs from
  the Q8_0 matvec in three ways not yet taken apart -- its loads (five two-byte
  loads a lane a block, four lanes asking for the same eight bytes), the 2 KB
  grid and sign tables each threadgroup copies and waits for (4,096 a gate/up
  call), and its grid of 512 x 8 threadgroups. No row count a simdgroup (1, 2,
  4) or threadgroup size (128-1,024) beat the shipped tiling by more than 1.2
  us, and one two-byte load a lane with the words handed over by simd_shuffle
  (the same bits) ran 1.8x slower on both chips (gate/up 336.8 and 185.5 us).
  The next step is a stub without the table copy, then one with wider requests
  a lane, before any kernel is rewritten.
- **Split a kernel's time into its parts before writing a new one.** V4.1's
  routed experts read 610 GB/s on the M5 Ultra against the 1,168 its 703 MB
  head matvec reached (2026-10-25), which looked like bandwidth left unread. A
  reference and a stub said otherwise within the hour: a Q8_0 matvec of the
  same 36 MB on fresh weights read 847 (a 30-40 us dispatch's rate, not a long one's),
  and the routed kernels with their decode replaced by one fma a group
  (`DS4_METAL_*_SOURCE`, every load kept) land on it. What is left is
  arithmetic, the IQ2_XXS grid lookup (~20 us a layer) and the Q2_K products
  (~11), and on the Ultra it does not overlap the loads (one cached expert
  costs it the same). A family whose expert kernel reads short of the
  bandwidth times a same-size Q8_0 matvec on fresh weights and a load-only
  stub of its own kernel before writing anything (`--routed-bw`). What paid:
  the shared expert's down in the pair's own dispatch, as extra threadgroups
  in z slices past the pair's (exact, a layer 114.0 -> 100.5 us on the Ultra,
  171.6 -> 168.1 on the Max). An arithmetic-bound dispatch leaves memory idle,
  and a stub of the pair reading 12.2 MB more took 6 us longer on the Ultra
  where the bytes alone take ~15; a family tells whether its pair has that
  room with the same stub before moving anything in. What did not pay: the
  pair's passes unrolled (exact, no faster), and the same shared down beside
  the pair in a concurrent encoder instead (exact, 12-15 us a layer slower on
  both chips): two kernels sharing the GPU cost more than one after the
  other, where one dispatch's extra threadgroups did not. Fetching each
  group of eight weights another way did not pay either (2026-10-27, the
  pair alone on fresh weights at V4's, GLM-5.3 Flash's and V4.1's shapes):
  the grid's eight halves as two half4 loads, with the sign byte made from
  its seven bits rather than read from the table (the entry is those bits
  and their parity), ran 3.9-4.8% faster on the M5 Max but 1.0-1.5% faster
  at two shapes and 4.4% slower at V4's on the M5 Ultra, and it parts 1-7%
  of the values from the shipped kernel though every product is the same
  number: fast math contracts the new shape's sums otherwise. The sign put
  on the input instead of a multiply by -1 parts ~40% and is no faster. A
  fetch rewrite is checked bit for bit before it is timed. The shipped pair
  with its down read V4's six experts at 698 GB/s on the Ultra and 447 on
  the Max on fresh weights (60.87 and 95.03 us a token, 2026-10-27) -- not the ~490 the
  encoder timeline's class times had suggested, so a kernel's rate is read
  from a bench of it, the timeline only saying where to look.
- **Split a pipeline by each machine's time a layer, not its memory.** The
  console split the full GLM-5.3 by what each machine can hold (0:53 on the
  Studio), though the Studio's layers cost about half the MacBook Pro's (1.01
  against 1.78-1.97 ms a layer for a 3.1-row verify span, 2026-10-19). Where a
  token is the stages' times summed (no decode overlap), the split that fits
  with the least of that sum is the fastest: 0:65 decoded 28.74 t/s against
  27.48 on a short prompt, and on an 11k prompt prefilled in 50.18 s against
  55.08 and decoded 24.14 against 22.49, the text the same. The engine prints
  each stage's own eval a layer (`ds4: pipeline stages:`), the supervisor
  keeps it per machine as the entry's `stageRates`, and the console takes
  the fitting split with the least time. A new family gets it for free once
  it runs as a pipeline; it only has to say whether it takes part in the
  overlap, because there a kept guess costs the longer stage and the
  balanced split measured best (Muse Spark 20.79 t/s at 0:40 against 19.28
  and 17.89 at 0:36 and 0:48). Count only one-row decode and verify spans
  in that figure: a prefill chunk through the same span nearly doubled it.
  The split chosen for speed must fit with room for the leader's KV cache
  in RAM, which the plan's row counts: without it the full GLM-5.3 took
  0:73 on the Studio, 248 GiB of stage and 268 with the cache against 256
  GiB of memory. And the keep-alive matters to a family without the overlap
  too: GLM's pipeline without it ran 25.0 t/s against 27.4.
  What did not pay: a bigger DFlash block on the pipeline, where a cycle's
  fixed cost is larger than one machine's (block 4 27.49 t/s, 6 26.68, 8
  26.06 at 0:65, one text).
- **A pipeline token is its stages one after the other; give the first stage
  `stage.set_position` so the next token's row can start early.** The pair's
  hand-off was under 1% of a pipeline token (2026-10-19, DISTRIBUTED.md
  "Decode on a pipeline"); the rest was each machine waiting for the other. The decode
  overlap runs the first stage on a guessed next token while the last stage
  works and keeps the row when the guess was the sampled token -- the same
  bits either way, so no score moves. A family takes part by setting
  `stage.set_position(s, pos)`: move the stage back one row (the row stays
  in the caches for the next eval to overwrite) or forward one row over a row
  an earlier eval wrote with the same token. That is sound only when the
  stage's state at a position is cache rows addressed by position plus any
  per-step history the family restores with it (V4.1's Engram history, kept
  before and after each one-row step; its pooled pair's first row, which the
  second only reads). Muse Spark (Studio first) went from 60.9 to 46.2 ms a
  token and V4.1 (MacBook Pro first) from 38.7 to 34.6, the texts the
  baseline's (2026-10-19). What did not pay: an output-head guess from the first stage's
  middle-depth output (0 of 96 kept), and smarter lookup rules (0.43 kept a
  token at best against 0.39 for the latest match). The ring caveat a family
  must check before setting the hook is written beside the overlap's code.
- **A decode step is one command batch on every machine count.** V4.1's
  one-row step batched its layers only in a two-rank tensor world; a
  pipeline stage and one machine committed and waited after every layer,
  and its Studio stage was 0.87 ms a layer against the MacBook Pro's 1.02,
  where the Ultra's bandwidth says half. One batch, drained only where the
  step needs it (before the Engram rows are overwritten, and at the end),
  took the pair from 34.4 to 28.2 ms a token, the same bits (2026-10-19).
  Muse Spark's first single runs had the same fault (3.0 t/s against 21). A family's
  step is read for its `end_commands` calls by machine count before its
  pipeline is measured; one that drains a layer at a time on any path is
  the first thing to fix.
- **A row's reduction on one threadgroup is latency, not bandwidth.** Muse
  Spark's expert combine and norm-preserving residual each ran a decode
  row on a single 256-thread threadgroup, 80 and 28 us a call on the
  Studio for a few tens of kilobytes; each became a threadgroup a slot or
  row for the reduction (the same thread map, simd_sum and in-order sum of
  the simdgroups' parts, so the same bits) and a thread an element for the
  rest, +9% and +2.7% on the pair (2026-10-19). Where float output follows, the second
  pass's arithmetic must group as the old kernel's compiled code did: the
  residual matched only as fma(beta, (branch * inv) * scale, alpha *
  stream), found by the kernel test's bit comparison, which stays to catch
  a compiler that groups it differently. Folding the combine's two passes back
  into one 1,024-thread threadgroup a row, its slots spread over four groups of
  256 (the same bits), was slower on both chips: 21.6 -> 33.95 us on the M5
  Ultra and 15.05 -> 23.5 on the M5 Max (`make test-muse-kernels`, 2026-11-01),
  so the combine keeps its two passes. The residual's sum fused with the norm
  after it held up: 1.34-1.40x on the Ultra, 1.19-2.98x on the Max.
- **A keep-alive belongs on the engine's own queue, and only while the stage
  waits.** A keep-alive on a second command queue made the M5 Max start the
  stage's own batches about a second late (2026-10-19), more often the more kernels it
  sent; the engine's long-wait line (`waited ... GPU +1023 ms from the
  wait's start`) named it, and a run with the keep-alive off separated it
  from everything else in one launch. A family that adds a GPU helper of its
  own on another queue measures it the same way before it ships.
- **A streaming family's buffers are declared to the GPU, not only wired on
  the CPU.** Muse Spark's streaming decode (2026-10-19) ran at 0.46-0.65 t/s
  on the first launch after a resident process exited and at 9-15 t/s on
  the next, the engine's counters identical; the cache was not the cause,
  and neither were the kernels (a timeline put them at 60 ms of a 110 ms
  token). A sample of the engine in the slow state (`sample <pid>`) named
  it: the eval thread waiting for the GPU at each layer's batch end, the
  SSD readers idle. The slabs had `mlock` and no residency set
  (SSD_STREAMING.md "The cache and the GPU's residency"). Two lessons: a
  speed that differs between launches of the same build and prompt is
  measured by what differs between the launches (what ran before), and a
  slow GPU wait with the engine's own counters clean is sampled, not
  theorised -- three cache theories were written before the sample.
- **A new family's kernels go into the core first, not beside its glue.**
  Muse Spark's first draft (2026-10-18) wrote its attention dispatcher, K/V
  store, window mask, norm-preserving residual, gated row norm, router and
  expert combine in `models/muse/`, family-named, because the four families
  before it kept files of that shape and the graph did call the core's
  matmuls, norms and experts. Every one of those is an operation another
  architecture runs, so the rule put them in `ds4/core/` under core names
  (`kernel_core_*`, `ds4_gpu_core_*`), and only the head's softcap stayed
  (SHARED_GPU_LAYER.md, "Added for Muse Spark"). A review caught it before
  the commit; the guard does not, since the names were the new family's
  own. Before a kernel is written, its operation is looked up in
  the shared layer's list, and a missing one is added there.
- **A family is one folder, and a move proves it changed nothing.** Each
  family's code, GPU wrappers and own kernels live in `ds4/models/<family>/`
  (2026-10-17), its prefill projections on the shared layer in `ds4/core/`
  (2026-10-17). A move of code is proved two ways: main's objects against the
  move's, function by function in the symbolic disassembly with addresses
  stripped, and the golden set with its per-layer hashes
  run again after it (2026-10-17: texts, per-token scores and every hash line
  the same in all 28 files). A change of linkage has no disassembly to
  compare, so it carries the rates beside the golden set.
- **A draft's file set the process's family.** The speculative prefill
  validates its Qwen3.5 draft's configuration while the target runs, and once
  the tables existed that validation also set `g_ds4_family` -- to V4's
  table, which Qwen3.5's files take. A GLM-5.3 prompt of 12.5k tokens, cut by
  the draft to 2,942, then prefilled through V4's entries: HTTP 500, "metal
  prefill failed" from `v4_family_prefill`, alone and on the pair. The golden
  runs' prompts were too short to wake the draft. Fixed by `load.draft_only`
  (2026-10-14). Caught by the long-path gate's launch with the speculative
  prefill on.
- **An entry borrowed from another family.** Qwen3.8's table pointed its
  pipeline stages' layer save and load at DeepSeek V4's functions, which
  write V4's graph; the coordinator refused every store, and every
  conversation on a Qwen3.8 pipeline re-read its whole history (2026-10-18). An
  entry a family has not written is NULL or refuses in the family's own
  sentence, never another family's arm.
- **A check written for one graph refused another.** From a change of
  2026-10-12 every prompt on the full GLM-5.3 and on GLM-5.2 (`glm-dsa`, no
  hyper-connections) failed its first prefill pass: the layer loop asked for
  GLM-5.3 Flash's hyper-connection split views, which a `glm-dsa` graph never
  allocates. It stood for six days because the golden set held no `glm-dsa`
  file; a pipeline run found it, and a named refusal put it in layer 0
  (2026-10-18). The golden set holds a file of every architecture a family's
  code serves, not only the one being worked on.

- **A layer tensor of the family's own that the span lists do not name.** A
  stage maps the file by spans, and a span list in `ds4.c`
  (`model_map_span_vec_include_layer`, and `_decode_static` for the tensor
  shards) names every field of `ds4_layer_weights` it maps; a field a family
  adds for its own tensors is not on it until somebody puts it there. Muse
  Spark's ten (the attention gate, the residual scales, the latent
  projections, its norms) were not, so alone the whole file was mapped and
  everything ran, and the first pipeline run failed layer 0's gate
  projection on its first chunk: "Metal model range 118.83..118.90 GiB is
  not covered by mapped model views". A new family's fields go into both
  lists with its bind, and its first run is a pipeline stage, not the whole
  model.
- **A pipeline stage's admission and checkpoint count the stage, not the
  file.** Muse Spark's first pipeline run (2026-10-19) found two faults beside
  the span lists. A stage's admission counted the whole file: it asked 214
  GiB of a 120 GiB MacBook Pro whose stage had mapped 71.7. The family's
  admission (`muse_memory_admit`) now counts the stage's own bytes
  (`g_tp_shard_model_bytes`) when it has a slice. And the distributed layer
  had no branch to build a checkpoint from the family's stage shards, so
  every save failed with "distributed KV shard range mismatch"; it has one now
  (`dist_muse_save_parts`). A new family's admission takes the shard's bytes,
  and its stage payloads get a save branch in `ds4_distributed.c`, before its
  first pipeline launch.
- **A weight format is admitted in three places, not one.** When dense Q5_K
  and Q6_K got Metal kernels (2026-10-15), Qwen3.8's first requantized file
  was still refused twice: by its own loader, whose dense type list named
  Q4_K and stopped there, and then at session setup by the Metal graph's own
  list (`qwen4_graph_dense_ok`). A family that takes a new format checks the
  core's kernels, its loader's type list and its graph's list together.
- **What the converter folded into the file is not applied again.** A
  runtime reference that reads the original checkpoint applies factors a
  GGUF already holds. mlx-lm applies Muse Spark's `router_multiplier` at run
  time, where llama.cpp's converter folded it into `ffn_gate_inp`; the
  converter also added the +1 to the stored norm deltas, resolved the
  residual gate into `attn_resid_alpha/beta` and `ffn_resid_alpha/beta`,
  permuted Q and K to adjacent-pair RoPE order, and put `qk_scale_factor`
  (5.473) into `attn_q_norm`. Any of them applied a second time changes the
  routing everywhere, or every norm: scores move a little and texts a lot. So
  a family's graph follows the reference that reads the same file
  (llama.cpp), its rounding included: Muse Spark's post-norm input scaling is
  done in f32 as llama.cpp does it, not rounded to bf16 as mlx does, because
  the anchor is llama.cpp on that file.
- **A split GGUF is joined into one file, not mapped as several.** The engine
  maps one file, and every kernel address is the map plus a tensor's
  `abs_offset` (1,172 such sites, counted 2026-10-18); teaching the engine a
  second map would touch all of them, and joining the shards touches none.
  `gguf_join_split.py` writes one header with every tensor, streams each
  shard's data block to the next aligned offset with its offsets rebased, and
  deletes each shard once its block is copied, so the peak disk is the largest
  shard plus 1 GiB; it refuses a missing or out-of-order shard before it writes
  anything. A shard handed to the engine parses as a model with no tensors,
  so `muse_spark_validate_gguf.py` refuses it in words before a registry
  entry is made. A recipe that only reads a split (a requantizer) reads it in
  place by a name-to-(shard, offset) map instead, because a join would copy
  hundreds of GiB that nothing else needs.

### Chat and tokens

- **Only the model's own chat markers become special tokens.** The rendered
  chat's tokenizer mapped both families' markers onto this vocabulary's
  token for the same role, so DeepSeek's `<｜User｜>` quoted in a GLM-5.3
  message became GLM's `<|user|>` role token -- a turn boundary the client
  never sent. It showed through the prompt cache, which keys a checkpoint by
  its tokens' text: the follow-up of a conversation stored at 11,512 tokens
  missed its own checkpoint and prefilled 3,336 tokens again from the 8,192
  cold one, alone and on the pair. A marker now maps to a token
  only where it is that token's own spelling in this vocabulary (2026-10-18).
  Caught by the long-path gate's follow-up; every fixture quotes `<｜User｜>`.
- **A generation stop that is not `eos_token`.** GLM-5.3 ends its replies on
  `<|user|>`, a stop only the server's check knows. The speculative cycles
  kept any drafted row the target agreed with, the stop and the rows after
  it included; the server found the stop inside the block and rewound past
  it, and GLM-5.3's recurrent state cannot step back outside its MTP window,
  so the rewind rebuilt the whole context: 38 tokens in 8.3 s as each reply
  ended, a follow-up's 32-36 tokens in 8.2-8.5 s. Replies cut by
  `max_tokens` never stalled, which is why no speed number showed it. A
  drafted row that is a generation stop is not kept, in every family's
  drafter and verify judge (2026-10-18). Caught by the long-path gate's
  follow-up, which reads its decode from the engine's own lines and fails
  under 15 t/s.
- **A rewind that rebuilds, inside a tool call.** Exact sampling (on for
  every drafting launch from 2026-10-27) brought the same fault back by two
  doors. The server takes a tool call's syntax greedily and its string
  arguments at the request's temperature, and discards a block's tokens past
  the token where the two change places; and a residual's token drawn at the
  first draft not kept can be a stop, which no judge checked. Each discard is
  a rewind, and DeepSeek V4 and V4.1 cannot rewind in place (their
  compressors), nor can any pipeline (a stage does not follow its leader), so
  each rebuilt the whole prefix from position 0 with nothing printed: V4.1's
  pipeline decoded its tool calls at 0.2-0.8 t/s against 25-56 for the
  thinking around them, three 32K re-prefills for one `read` call with one
  argument (2026-10-28). Now the server hands the step a block rule where a
  rewind would rebuild (`ds4_session_set_block_limit`), and every drafting
  cycle asks it before its verify (`ds4_spec_block_rows`) and before running
  a residual's token (`ds4_spec_block_takes`). A new family's drafting cycle
  makes those two calls; if it cannot rewind in place, nothing else will
  save it. Tell by the server's line `rewinding a speculative block ...
  rebuilds`, and a pipeline coordinator's `prefilling N tokens from position
  0` inside a decode. Caught by a ~36K-token agent request with tools: no gate had sent
  tools or a long agent context, and the V4.1 pipeline tests went no larger
  than 12,535 tokens. GLM-5.3 did not ask either (found 2026-10-30): its MTP
  chain (the default on one machine, the only form on a tensor world) and its
  DFlash cycle are loops of its own, and its only in-place rewind is the
  one-draft cycle's rollback, so GLM-5.3 Flash alone and its pair rebuilt
  their 34K prefix at each discarded row (decode chunks of 1.15 to 4.64 t/s in
  the tool-call gate). Asking was not enough: the server hands the rule only to
  a session that says it cannot rewind in place, and GLM said it could (its
  `rewind_state` hook), so the chain's call returned its block whole until GLM
  answered per session (`session.drafts_rewind_in_place`). A tensor leader
  asks before it tells its workers the cap or sends its block, because workers
  have no rule and every rank must verify the same rows. Every drafting loop a
  family has takes the rule and is covered by that answer, not only the one
  written last; run the tool-call gate on each mode alone, not just the split.
- **Caller text cannot be structure, and the tokenizer keeps every case
  class.** Muse Spark's template rewrites `<|` in caller text as `< |`, and
  the bare media placeholders the same way, and the engine's renderer does
  the same (`ds4_muse.c`'s replacement table): without it a user who types
  `<|eot|>` ends the model's turn. Control tokens are split out only where the
  renderer put them. The o200k (`gpt-4o`) pre-tokenizer also separates
  upper-case runs from lower-case ones, and a unicode table without the
  `Lu`/`Ll` classes merges them, so the tokens differ on words like
  `HTTPServer`; the category tables (`gen_muse_unicode.py`) carry every class
  the regex names. The tokens are compared with a tokenizers-library BPE built from the file's own vocabulary and the regex, on a corpus that holds such words, numbers, contractions, CJK and emoji, before any graph exists (`tests/test_muse_chat.py`).
- **No infinity under `-ffast-math`.** A scored token outside the vocabulary
  took `-INFINITY` in a file built with `-ffast-math`, where an infinity is
  undefined behaviour; it is `-1.0e30` now (2026-10-13). The build's
  `-Wnan-infinity-disabled` warning said so on every build.

### Prefill

- **A host-side gate wait serializes the host's encode with the GPU.** The
  prefill gate's exchange was waited for on the encode thread, after the
  buffer holding the gate had been committed, so the host encoded nothing
  while the peer's release came and the GPU idled for the exchange, the
  host's wake, the next segment's encode and its commit at every gate. GLM
  5.3's halves encode half B before waiting on half A's gate, so they hid it;
  V4.1's heads form and Qwen3.8's rows paid it (Qwen3.8's pair ran 8K at
  4,515-4,566 t/s on 2026-11-04 and 2,589-2,990 on a 12.5K prompt on
  2026-11-07, ~0.6x one machine). The gate now commits the work up to the
  kick and returns; the host blocks on the release only before it commits a
  buffer holding work encoded after the gate, and before any GPU wait or CPU
  read, so a segment of encoding overlaps the exchange. A family that reads a
  received buffer on the CPU reads it after `ds4_gpu_end_commands` or
  `ds4_gpu_tensor_read`, which take that block.

- **A sort made for determinism that is quadratic in a list.** The routed
  experts' lists (each expert's token-slot pairs) were put in pair order by
  a squash of 2026-10-19 so that the same routing takes the same tiles in a run
  and on a rank, with an insertion sort one thread an expert in device
  memory. At Qwen3.8's 8,192-row prefill chunks a hot expert's list is
  thousands long: 2.5 ms a call (240 a 32K prompt) against ~53 us for the
  appends, the whole of a 4-5.5% prefill loss that a bisect pinned on the
  squash and a by-kernel timing of the two builds named in one run. What
  paid: the same lists by a stable counting sort across the GPU (each block
  counts its experts, one thread an expert sums the offsets, each block
  ranks and places its pairs), 72-131 us a call. A family tells by timing
  its prefill kernel by kernel against the build before the change
  (DS4_METAL_ENCODER_TIMELINE, each kernel against itself, the timeline
  inflating small dispatches alike in both), not by bisecting a large
  squash further.
- **The prefill projections are the shared layer's.** A family does not
  write its own many-row matmul or its own conversion to half: it calls
  `ds4_core_mm_encode` (2026-10-17; [SHARED_GPU_LAYER.md](SHARED_GPU_LAYER.md)).
  Projections that read the same rows share one half copy inside a
  `ds4_gpu_core_mm_same_input` bracket (2026-10-17): before it Qwen3.8
  converted 4.75 times a layer where two inputs are distinct, 64 ms of
  conversions at 8K. A norm or mix that produces those rows writes the half
  copy itself (2026-10-17, for Qwen3.8 8K prefill -2.1% and 32K -2.0%;
  2026-10-18 for GLM-5.3). A conversion outside a bracket overwrites the copy
  without saying so, so a bracket is closed when anything writes its rows.
  Caught by `make test-core-mm` and `make test-norm-half` (bit for bit, with
  poisoned buffers), then the long-fixture score.
- **A short turn's projections paid for the long prompt's tiling.** A coding
  agent's turn prefills tens to hundreds of new rows, and the shared matmul
  was tuned at 2,048-8,192: its tile took only whole 64-row groups, a count
  off a 32-row group ran its groups and then a padded tail (two passes over
  each matrix from 192 rows), and under 192 rows everything went to the
  simdgroup kernel. What paid (2026-10-31): the staged tile in the shared
  layer, the same tile and products (the same bits) with the next K step's
  weights and activations read ahead under the current step's products and
  stores bounded by the token count, so one dispatch takes any count --
  Qwen3.8's 322-row prompt 231 -> 157 ms, GLM-5.3 Flash's 310-row 422 ->
  330, DeepSeek V4's 321-row 435 -> 362, 8K 1.02-1.18x across the four
  ([SHARED_GPU_LAYER.md](SHARED_GPU_LAYER.md)). What did not: the staged
  tile at 1,024 rows and more on the M5 Max (0.83-1.03x), which keeps the
  old kernels there. A family tells by timing its prefill at the sizes its
  users send (the app's TTFT line on 40-600-token prompts, not only 8K and
  32K) and by reading which kernel each projection's row count reaches
  (`ds4_core_mm_encode_rows`: 17-191 rows off a 32-row group take the staged
  tile, and `DS4_CORE_MM_STAGED_SMALL=0` gives them to the simdgroup kernel).
- **A family's prefill experts on the expert-grouped tiles.** DeepSeek V4
  prefilled its routed experts on the expert matrix kernels
  (`kernel_mul_mm_id_*`, one dispatch a projection over every row's experts)
  while GLM-5.3 and Qwen3.8 prefilled theirs on the expert-grouped tiles
  (`ds4_gpu_core_moe_mm_tensor`: the chunk's rows sorted into a list per
  expert, each expert's weights read once for a tile of its rows, gate/up with
  the SwiGLU and down as tensor-op tiles, then a reduce with the routing
  weights). On the tiles V4 Flash prefilled 8K at 1,448-1,452 t/s against
  1,257-1,267 (2026-10-18, its text the same), and GLM-5.3's prefill on the
  matrix kernels ran 27-31% slower than on its tiles. A new family with routed
  experts prefills on the tiles where they take its format (Q4_K, Q2_K,
  IQ2_XXS, MXFP4 down) and keeps the matrix kernels only where they decline;
  `DS4_METAL_TILE_EXPERTS` reads the two apart through the app.
- **A disk table read past the page cache on every pass.** V4.1's two Engram
  tables (188.8 GiB), Qwen3.8's n-grams (95.4 GiB), and HY4-Flash's Engram
  table (59.0 GiB) share `ds4_disk_table_mode_for()`. When the rank or stage's
  mapped weights plus the table stay within 70% of physical RAM, the table
  warms into the page cache in the background (`DS4_DISK_TABLE_WARMED`). Over
  70%, it stays cached without a background warm (`DS4_DISK_TABLE_TOUCHED`)
  only while the rank's admitted `planned_total` (`ds4_disk_table_note_planned`)
  stays within 80% of physical RAM and leaves at least 16 GiB of headroom; when
  memory is tighter than that (e.g. a 240+ GiB rank on 256 GiB or a 110+ GiB
  rank on 128 GiB), random 16 KiB UBC page faults across 16 parallel readers
  would thrash swap and starve macOS's free-page pool, so the engine opens the
  table with `F_NOCACHE` (`DS4_DISK_TABLE_UNCACHED`). Qwen3.8 and HY4-Flash
  defer `ds4_disk_table_mode_for()` and `F_NOCACHE`/`m->ngram_map` setup until
  `ds4_engine_memory_admit()` has sized the rank's actual spans and sessions.
  `DS4_DISK_TABLE_CACHE=0` forces uncached, `1` forces the warm, and `touched`
  forces the page cache without the warm (which the app passes for a model's
  `N-grams` set to SSD). On the Studio alone (2026-10-31, V4.1 Q2 at 59% of
  RAM, three passes each) prefill went 976 / 1,244 / 1,450 -> 1,085 / 1,402 /
  1,654 t/s at 2K / 4K / 8K, texts and every layer hash equal; Qwen3.8 on the
  MacBook Pro moved inside its noise, its n-gram reads running behind layer 0.
  An uncached read still takes a page already cached, so a run measured after a
  cached one reads fast: a family tells whether it has this cost from a
  prompt's passes with the table cached against uncached, the uncached arm
  measured first.
- **A table read that waits for its pass to start.** V4.1 reads table 0 for a
  pass at the pass's start and table 1 from layer 2, both behind the GPU, so
  inside one pass the reads overlap; between passes (prompts longer than the
  carry, 32,768 rows) the next pass's table-0 read started only with it. Since
  2026-10-31 the reader starts the next pass's table-0 read once table 1 is
  joined at layer 14, into the same buffer; the next pass takes it over only
  when its position, count and every id match, else cancels it and reads
  again (`DS4_METAL_DISABLE_V41_ENGRAM_CARRY`; off with SSD streaming, where
  its reads would meet the experts', and with images). The same reader packs
  each chunk's identical 24-id tuples into one row and writes the index
  `engram_inv`; the projection runs on the unique rows through
  `ds4_gpu_matmul_f16_tensor_class` (the chunk's row count picks the kernels,
  SHARED_GPU_LAYER.md) and the gate reads its row through the index
  (`DS4_METAL_DISABLE_V41_ENGRAM_DEDUP`; never at eight rows or fewer, with the
  opt-in Q8 projection, off the batched hyper-connection path, or while the
  shared matmul's K split or small staged rows are on, as they are by default:
  their row's bits depend on the chunk's count, so the class does not hold).
  `test_deepseek41_graph --engram-carry`, `--engram-dedup` and `--engram-ready`.
  Both together barely moved a prefill that fits one pass: V4.1 Q2 alone on
  the Studio prefilled 1,646 against 1,643 t/s at 8K (+0.2%, A B B A,
  2026-11-01), every text, per-token score and layer-hash digest equal to 64K
  tokens. The dedup saves the projection's rows only where a chunk repeats
  its tuples, and the carry only between passes, so a family with a
  hashed-tuple table counts a chunk's unique tuples and times a prompt past
  one pass before it expects either to show.
- **Work the host does before the first layer.** Qwen3.8 built its
  four-stream residual on the host (323 MB for 7,894 rows) and read every
  row's n-gram rows before layer 0, so the GPU was busy 1,883 ms of a
  2,118 ms 8K prefill (2026-10-18; the n-gram reads 7.4 ms a 256-row
  block). The embedding rows are gathered on the GPU now, the n-gram rows
  are read behind layer 0 and copied from a mapping when the table is in the
  page cache. Two faults came with it: a change of 2026-10-17 spread the reads over 32
  readers whose error slots were an `int[16]`, and the pair's worker read a
  garbage error and failed (2026-10-17); and gathering a 3-row verify's rows on
  the GPU moved Qwen3.8's MTP draft at 32K although no race was found, so the
  GPU gathers only batches of 32 rows or more (2026-10-18; no cause was
  found). Caught by the gate profile's per-read figure and the per-layer
  golden hashes.
  A tensor pair adds no host work of its own before the first layer: V4.1's
  heads form joined each Engram table's read before the layer that starts it
  (2026-11-06), because a rank still faulting pages held the peer in the gate
  header past the then 8 s socket grace, and the pair idled the GPU for both
  reads (~28 us a row a table, ~0.46 s at 8K on 2026-11-03). The socket waits
  are 60 s now and the gate no longer holds the encode thread, so each table is
  waited at the layer that reads it (layer 1 reads table 0, layer 14 table 1)
  and the read runs under the GPU's work as on one machine. A join does not
  shorten the peer's wait: the same delay lands at the next gate.
- **A long command buffer, and an idle GPU.** xctrace's Metal System Trace of
  one Qwen3.8 8K prefill (2026-10-18) showed layers 0-1 run, the GPU idle
  111 ms, then layers 2-47 as one 1,750 ms buffer. A chunk committed every
  four layers instead, bit for bit the same, was no faster (1.915 / 1.883 s
  against 1.925 / 1.885), so the idle was not the host encoding. The flush
  stayed (it cost nothing); what held the GPU was not found. The encoder timeline cannot show such an idle: only a trace
  of the command buffers can.
- **Buffers sized by whoever used them last.** The first GLM-5.3 chunk by
  rows failed on the worker at token 0 with no word of why: the row views
  were cut from bounce buffers a verify had left at its own few rows
  (2026-10-13). A path sizes every buffer it reads before its first layer, and
  a step that fails names itself (`DS4_GLM_ROWS_STEP`). Caught by kernel
  tests at every row count with scratch and output poisoned first (the root
  `CONTRIBUTING.md`, "Test a feature when it is done").
- **The prompt cache's cold checkpoint off the chunk grid.** A fresh prompt's
  checkpoint at its chat anchor cut an 8K GLM-5.3 prompt into 2,500 + 4,096 +
  901 rows: 5.20 s against 4.89 without it (-6.0%). The checkpoint's length
  is now taken down to a whole number of the session's prefill chunks, read
  from each family's `ds4_session_prefill_chunk` (2026-10-17), which a new
  family must answer.

- **The routed experts: run the reference kernel whole before grafting its
  ideas.** Our routed GEMM ran 1.45x slower than oMLX 0.7.1.dev2's at the
  same work. Grafting dev2's ideas onto our kernel one at a time moved it
  within +-5% each: its 16 x 32 x 16 tensor op, register-loaded operands,
  stores from registers, double buffering, less threadgroup memory, fewer
  idle tiles, 128-row tiles. Run alone verbatim, dev2's kernel was 1.45x
  faster. With only its weight loader swapped for one that reads our Q4_K
  rows it was just as fast (20.56 against 20.95 ms at 8K), so the format
  cost nothing and the gap was the kernel as a whole. Its structure: a
  pre-pass cuts each expert's rows into an exact tile list; single-expert
  tiles of 64 or 128 rows by 64 columns run on two column simdgroups; the
  weight tile is dequantized once a K step into threadgroup memory and
  shared by every row simdgroup; 128-deep steps run from 96 rows an expert.
  Ported with the Q4_K loader and the engine's own SwiGLU epilogue (the
  same bits) in core/core_moe_routed.metal: the down, then the gate/up, then
  Qwen3.8's MXFP4 down rows with dev2's MXFP4 loader (MxQ), 2026-10-18. The routed block against the engine's own tiles
  at 2K / 4K / 8K tokens (median of eight passes a side, ABBA, an A/A
  within 0.3%): on the M5 Max the down -6%, -15%, -16% and the gate/up
  -8%, -23%, -24% at GLM-5.3 Flash's shape, the gate/up -11%, -15%, -16%
  and the MXFP4 down -4.4%, -10.1%, -12.5% at Qwen3.8's; on the M5 Ultra
  the 128-row tiles (from 96 rows an expert) -3.2..-3.8% for GLM's down,
  -8.8..-11.1% for its gate/up, -9.4% for Qwen3.8's gate/up at 8K. The
  Ultra's 64-row tiles split by the expert's width: at Qwen3.8's 640 they
  win at every size (gate/up -4.1% / -3.3% at 40 / 80 rows, MXFP4 down
  -2.6..-7.5% at 20-160 rows), at GLM-5.3's 2,048 they lose below ~85 rows
  (down +5.7% / +2.6%, gate/up +11.5% / +6.5% at 28 / 57 rows), so there
  the engine's tiles keep that range. The app's TTFT moved 2-3% with the
  first two (GLM-5.3 Flash 4.16 -> 4.06 s at 8K, 18.07 -> 17.51 s at 32K;
  Qwen3.8 1.93 -> 1.90 s and 8.05 -> 7.85 s): the experts are about a third
  of a prefill. A new family with routed experts gets them by giving
  core/core_moe_routed.metal a tile loader for its quantization and its activation
  in the epilogue on the float accumulators, then measures the 64-row tiles
  at its own expert width on an Ultra. Caught by the routed kernel test
  (every combination at 1-8,193 rows, outputs poisoned) and the golden
  set.
- **The hyper-connection stream in bfloat pays its share, no more.** Those
  kernels move bytes: the expand ran at ~553 GB/s in float and in bfloat
  alike, so halving the bytes halved its time (1.09 -> 0.61 ms at 4,096
  rows, 2026-10-18). A family gains what the stream kernels are of its prefill: Qwen3.8
  ~7% of kernel time, -2.1% / -2.3% at 8K / 32K; GLM-5.3 Flash ~6%,
  -0.9% / -0.7%; DeepSeek V4 ~1%, nothing (its switch came out again).
  Read the stream class's share in the family's prefill timeline
  before doing the work. Rewriting a float kernel as a template can move its
  float bits under fast math: a rewrite's `R = R + (g + s)` for the old
  `R += g + s` moved 30% of Qwen3.8's residual at the PLE layer (2026-10-18,
  fixed the same day). Keep the float expression verbatim, and check float runs
  against the last golden set.
- **On a tensor world the bfloat stream measured no gain.** Holding the
  stream as bfloat on a tensor pair (GLM-5.3 Flash and Qwen3.8, 2026-11-04)
  left Qwen3.8 1-3% slower (8K 4,396 / 4,443 against 4,491 / 4,644 t/s) and
  GLM-5.3 Flash inside its spread (pinned 8K 2,362 / 2,365 against 2,372),
  the official sets unmoved. The cause was not measured, and GLM-5.3 Flash's
  log never said the stream engaged on the pair: read the stream class's
  share in a rank's own timeline, and its line on both ranks, before trying
  it again.
- **Double-buffered weight tiles, where dev2's tiles do not run.** The
  engine's own tiles fetch the next K step's packed words before this
  step's tensor ops and store them with 16-byte writes after, one barrier a
  step (2026-10-18). They run on an M5 Ultra below 96 rows an expert for
  experts 1,024 wide and more (GLM-5.3's): the routed block -2.7..-3.3%
  against the single-buffered tiles at 28-85 rows. Qwen3.8's MXFP4 rows
  took them on the first bench's figures, and dev2's tiles replaced them
  there.
- **Gate and up paired in one block.** The engine's own paired gate/up tiles
  (2026-10-18) put 16-row blocks of gate and up rows of the same outputs side by
  side in one weight tile. Each lane then holds a gate and its up, so the
  SwiGLU runs in registers with one accumulator a simdgroup instead of two:
  -3.5..-4.3% on the M5 Ultra at GLM-5.3 Flash's shape, 28-85 rows an
  expert. dev2's tiles (2026-10-18) use the same pairing and replace them
  everywhere but there.
- **The dense projections are not the gap.** Our Q8_0 tensor-op matmul ran
  as fast as MLX's own 8-bit kernel at the same shape (50.7 against 48.3
  TFLOPS at 4096 x 8192 x 8192, 2026-10-18), so a new family's dense work needs only the
  shared layer.
- **An A/A before an A/B, then both machines, cool and interleaved.** The
  first routed-block bench read its outputs back (400 MB, then a compare of
  100 M values) between timed passes, so the pass after each read started
  on an idle GPU: two identical arms read -10.8% on the M5 Ultra at 4K
  tokens, twice. Its figures had the Max and the Ultra disagreeing on the
  paired gate/up tiles and on register operands, and set the Ultra's
  "engine tiles below 96 rows" rule for every expert width; re-measured
  with the read-back after the timed passes, ABBA order and medians (an
  A/A within 0.3%), the routed tiles gain on both machines and the rule
  holds only for wide experts (above). Time two identical arms first; a
  bench whose A/A is not flat measures itself. Heat skews a sequence too:
  a pair arm run right after the MacBook Pro's own long arm read DeepSeek
  V4's 8K pair prefill at 7.59 s, and 5.2-5.4 s cool (2026-10-18).
- **What did not pay, so it is not tried again.** The merged elementwise
  chains: their share was ~1-2%, and they were not done. Relaxed precision
  on the tensor op: no change, since the specification relaxes float inputs
  only. 128-token tiles on eight simdgroups in our own kernel: +11..+20%.
  Committing the prefill every four layers: the same speed (2026-10-18).

- **The engine's own buffers sit in a residency set (2026-10-19).** A buffer an
  encoder binds is made resident after its command buffer is committed, which
  delays the GPU's start; after an idle spell that is the first request's
  prefill. With the sessions' caches and the graphs' scratch in a residency set
  on the queue the first request after 90 s idle prefilled in 0.371 s against
  0.424 (Qwen3.8 alone, A B B A). It is the runtime's, so every family has it.
- **Staggered prompt segments did not pay for Qwen3.8 (2026-10-19).** Two
  segments on two queues prefilled 3.8% slower at 8K and at 16K chunks, the
  first prompt of a launch slower still while the second segment's scratch
  (7.7-15.4 GiB) is first touched; the +9% another engine reports at 8K rows a
  segment did not reproduce. A family's chunk would have to be well past 16K
  rows before it is worth measuring again.
- **A prompt's attention over 64-wide heads runs on the tensor units
  (2026-10-20).** Muse Spark's prompt attention ran on the simdgroup kernel;
  `kernel_core_attn_prefill_nax_d64` puts a group's heads, 16/group tokens
  each, in one 16-row fragment on the tensor units. Alone on the Studio, the
  11,638-token long-path prompt went 17.59 s to 16.10 s (8.5%, A B B A, the
  timeline counting 434 of its dispatches in the B arm), and the long-path
  score held (1.24651, anchor 1.25320). It is in the shared
  `ds4_gpu_core_attention_tensor`, which only Muse Spark calls today; a family
  whose prompt attention moves onto it gets it for 64-wide heads with a group
  dividing 16. `DS4_CORE_ATTN_NAX=0` keeps the simdgroup kernel. The same check confirmed
  the float projections' tiled matmul default: 17.58 s against 19.02 s for the
  matvec.
- **A pair's prefill A/B measured the MacBook Pro's heat (2026-10-20).** A
  day of Muse Spark pipeline A/Bs moved 35-200 s on the same build: the
  MacBook Pro's stage reached thermal pressure 2 within one 12K prompt and 4
  (the highest) back to back, its GPU busy at 1-4 W, its layers 55 to 286 ms a
  token while the Studio's held 20. `pmset -g therm` does not show it; the
  level is `notifyutil -g com.apple.system.thermalpressurelevel`. A kernel
  A/B runs on the Studio alone, each arm started at level 0 with the levels
  it saw printed beside its time; a pipeline A/B on the pair is believed only
  with the MacBook Pro's level beside each arm.
- **The speculative prefill's draft has a cost ceiling.** The draft scored
  415,756 tokens in 532 s (before the engine's import, 2026-10-01), 93.5% of it its own quadratic
  attention, while the target prefill it removes is linear; the two crossed
  near 600k draft tokens, about 2.3 MB of eligible text at the 3.8 bytes a
  token the live server saw.
  Past the ceiling (`max_bytes`, 2,400,000; 0 disables it) the request is
  faster with the draft skipped, and the target prompt is only uncompressed,
  never changed. The skip is logged as the ceiling's, because the front ends
  report a skip as source bytes against the minimum, which would read as an
  ordinary small-prompt skip.
- **A stage's stream at alone's width.** A pipeline stage kept its
  hyper-connection stream in float while one machine kept it in bfloat, and
  the stage's prompt parted from alone's at layer 0's FFN norm by that alone
  (2026-10-28). A stage hands a bfloat stream on through
  `ds4_gpu_tensor_read_stream_f32` / `_write_stream_f32`, which widen it
  exactly and narrow it back bit for bit (`test_stream_bf16`).
- **A chunk cut into row ranges addresses each range's tensors as views of
  the chunk's.** A tensor that one range's phase writes and the other range's
  phase later reads is addressed per range, as row views of the chunk's
  buffers, never as scratch filled from row 0, and every prefill path a
  served prompt can take carries the cut (halves, row splits). Every fault
  the halves had (2026-10-12, found by per-layer dumps of one chunk whole
  against halves) broke this: V4's second half embedded token 0 on every row (its token-id buffer, `metal_graph_upload_prompt_tokens`, was never written; under "DeepSeek V4", "Prefill in halves on a pair"); GLM's hyper-connection split weights (`batch_hc_split`) were
  written in phase 1 and read in phase 2, so the second half's phase 1
  overwrote the first half's; and the FFN split the deferred finish read a
  layer later was overwritten by that layer's phase 1. Both scored wrong at
  length while the texts read equal (under "Decode and verify", "An identity
  gate that reads only `content`"). The drafter's target-row capture took a
  half for the whole chunk and refused the second half's note, so it captures
  by range. And the halves first never ran at all: they sat on the plain
  prefill path, a served prompt takes the path that ends a command batch at
  every layer (the progress display), and the refusal was silent; it now
  says which condition held (`not in halves: ...`).
- **Qwen3.8 takes no prefill expert table.** The family refuses one ("its
  experts keep decode's split"), because moving the experts did not move its
  rows split's prefill: on the pair (2026-10-14, the rows cut even, 4,096 and
  4,096 of an 8,192-row chunk) decode's split at 511,1 prefilled 2,057 /
  2,060 t/s, 444,68 2,015 / 2,030, 380,132 2,044 / 2,114 and 340,172 2,071 /
  2,103. Its prefill gap is the rows split's own: the delta net's state is
  handed down rank to rank, and the mixed rows go to every rank.
- **A short prompt ran every row through layers whose rows nothing reads.**
  From layer 20 on, a V4.1 layer's rows matter only as far as the prompt's
  last row depends on them, `1 + (39 - il) x 127` rows (2,541 at layer 20 with its replay),
  but the decoder suffix was pruned only for sweeps of 8,192 rows or more,
  and a prompt under 8,192 took two sweeps (whole 2,048-row tiles, then the
  tail through all 40 layers again, every layer's weights read twice). On the
  Studio alone (2026-10-25) that read ~645 t/s at 1K and 896 at 7,806 tokens
  against 1,568 at 16K: a gap at the lengths most chats are. Prompts of
  512-8,191 rows now prune inside the plain schedule's chunks (`suffix_all`:
  one machine, not streaming, no images; `DS4_METAL_DISABLE_V41_SUFFIX_ALL`
  turns it off, `DS4_METAL_DISABLE_V41_DECODER_SUFFIX` a long sweep's pruning (a short prompt's needs `DS4_METAL_DISABLE_V41_SUFFIX_ALL` or `DS4_METAL_DISABLE_V41_SHORT_SWEEP` as well)) and the short sweep keeps its partial tile. Its limits are
  arithmetic ones: the fork that pruned first found fresh prompts of 384-511
  rows changed the output, so pruning starts at 512; a pruned chunk starts on
  a 128-row boundary of the sequence (the compressor's blocks) and keeps 256
  rows or more, because below that the router and expert kernels change; and
  the F32 router chooses its kernel by the whole chunk's row count
  (`ds4_gpu_matmul_f32_plan_tensor`), so every row's arithmetic is the plain
  schedule's. It is V4.1's own: the suffix comes from layer 20's candidate
  blocks and the window of 128. An SSD-streamed prompt or append of 2,049-3,071
  rows still takes two sweeps (the short sweep starts at 3,072), and so does a
  warm one of 3,072-8,191 whose partial tile is under the expert cache's 1,024
  rows. antirez/ds4 5382eac sweeps a fresh 2,304-3,071-row prompt, or such a
  warm append, once (one machine, a tile of 256 rows or more, its 2,048-row
  tiles kept). It was tried as a switch and not carried: on the M5 Ultra
  streaming V4.1 Q2 (2026-11-02) a ~2,650-row prompt's text parted from the
  two sweeps' (likely the F32 router's kernel, chosen by a chunk's rows; not
  traced), and what it
  would save, a second read of every layer's experts from SSD, is a machine
  with less memory than the file, which neither Mac here was with that file.
  Fresh prompts of 3,072 rows or more already sweep once, so a check of it
  needs prompts in that band.
- **V4.1's encoder chunk under 8,192 rows was 2,048, and nothing had measured
  it.** `ds41_encoder_chunk_cap` took 2,048 rows below 8,192 and 4,096 below
  16,384 whatever the prefill buffers held, so a 7,788-row prompt read every
  expert's weights four times a layer where Local Code runs one chunk. Measured
  on 2026-11-01 (V4.1 Q2 alone on the M5 Ultra, arms 2,048 / 4,096 / 4,096 /
  2,048), 4,096-row chunks prefilled 1,730 against 1,655 t/s at 8K (+4.7%),
  1,438 against 1,401 at 4K and the same at 2K, and scored the 24-case 2K-8K
  fixture 1.17169 against 1.17006 nats a token (+0.14%, paired standard error
  0.18%), inside the quality budget, so the chunk below 16,384 rows is 4,096.
  The prefill cap's 8,192 was not kept (2026-11-04, the same machine): a
  6,144-row sweep in one chunk, the 8K prompt synced at its store point,
  prefilled 2,465 against 2,401 t/s warm (+2.7%), but the speed gate's
  12,329-row prompt syncs an 8,192-row sweep first, and in one chunk that
  sweep ran 1,640 t/s against the two chunks' ~2,290, so the gate's prefill
  read 1,747 against its history's 2,286.
  `DS4_METAL_V41_ENCODER_CHUNK=2048|4096|8192` sets it (never past the graph's
  prefill cap), and every chunked sweep says which it ran
  (`V4.1 prefill sweep of N rows at position P runs C-row encoder chunks`);
  the decoder layers from 20 keep 2,048 in a wide sweep.
- **Timing each prefill stage alone against another engine found the gap was
  not in attention.** GLM-5.3 Flash's prefill trailed oMLX's. A bench that
  times each stage alone at
  4,096 rows, both engines on random inputs at GLM-5.3 Flash's shapes
  (`tests/bench_glm53_prefill_parts.c`, `make bench-glm53-prefill-parts`),
  read the opposite on the M5 Ultra (2026-11-01): our indexed attention ran
  23.67 / 33.95 / 39.46 ms at positions 0 / 8,192 / 28,672 against oMLX's
  43.25 / 79.94 / 84.64, and one hyper-connection site 1.51 against 3.64 ms.
  A family whose prefill trails another engine's times its stages alone the
  same way before it rewrites the one it suspects; the bench stays as the
  harness.
- **A prefill computed what no row read and converted inputs twice.** What
  the bench left was work no output needed, and GLM-5.3 Flash dropped five
  pieces of it (2026-11-01). The indexer scored the key tiles past every
  row's visible keys (`kernel_core_indexer_scores_nax_skip` writes -inf
  there without scoring; `DS4_METAL_DISABLE_INDEXER_SCORES_SKIP=1`). The rows
  below position 2,051 attend causally, yet the batch path still ran the
  indexer's scores, top-k and expansion for them
  (`DS4_GLM53_DISABLE_INDEXER_DENSE_ROWS_SKIP=1`). And three projections each
  converted their input rows to half again: the DSA projections the
  attention norm's 4,096 rows, the attention output the value projection's
  rows, the KDA projection the KDA output's
  (`DS4_GLM53_DISABLE_DSA_NORM_HALF`, `_HEADS_HALF`, `_KDA_OUT_HALF`). The
  producers now write the half rows the next matmul reads, through the core's
  held-half bracket. All five are exact: texts at 300, 8K and 64K tokens,
  1,009 per-token scores and the layer-hash digests equal with all five off,
  and the core tile skip left Qwen3.8's and V4's layer hashes alone. Together
  they were worth 0.7% on the Studio alone (1,965 against 1,952 t/s at 8K,
  1,920 against 1,906 at 32K, A B B A). A family finds the same costs by
  reading its prefill timeline for scores over tiles no row can see, causal
  rows that run the sparse selection, and a convert-to-half dispatch before
  a matmul whose producer could have written half.
- **A prefill embedded its prompt a row at a time.** V4.1's sweep took a
  token's row and expanded it into the four streams in two dispatches a row
  at layer 0: 15,626 dispatches and ~148 ms of GPU time (four command
  batches of nothing else) on the Studio's 7,813-row prefill timeline
  (2026-10-31), ~3% of the prefill. The one-gather form was written for the
  CUDA build and left out of Metal. It now gathers a chunk's rows and
  expands them in one dispatch each (`ds4_gpu_embed_tokens_hc_rows_tensor`),
  with the chunk's `x` rows as the gather's scratch, so no buffer is added;
  the kernels are the row-at-a-time ones over more rows, a conversion from
  half and copies, so the bits are the same
  (`test_deepseek41_metal --embedding-rows`). An image prompt keeps the row
  loop (its rows come from the vision encoder);
  `DS4_METAL_DISABLE_V41_BATCH_EMBED=1` keeps it for every prompt.
- **A row's top-k sorted in a dispatch of its own.** Below 1,024 visible
  compressed rows a V4.1 index layer's prefill rows took their top-k a row at a
  time (`ds41_attention_pick`, one `kernel_argsort_f32_i32_desc` each): 6,324
  dispatches on the 7,813-row timeline (2026-10-31), ~85 ms of GPU time, the
  same at any prompt longer than ~2K rows. A 32-row index batch now sorts in
  one dispatch (`ds4_gpu_indexer_topk_rows_tensor`,
  `kernel_argsort_f32_i32_desc_causal_rows`), a threadgroup a row. The order of
  tied and NaN scores is the sorting network's, so each row keeps the network
  its own dispatch had: the smallest power of two over its visible rows, the
  threadgroup's other lanes idle through the same barriers. A batch whose
  widest row needs more than one threadgroup is refused and sorts a row at a
  time (`test_deepseek41_metal --topk-rows`);
  `DS4_METAL_DISABLE_V41_ROWS_TOPK=1` sorts every batch a row at a time.
- **A decoder layer's warm rows went into the window a copy each.** Before a
  pruned decoder layer's chunk, V4.1's prefill computes its 127-128 warm rows'
  KV and copied each row into the layer's 128-row window ring with a blit of
  its own: ~2,540 of the 3,603 blits on the 7,813-row timeline (2026-10-31).
  `ds41_window_store` now writes the last 128 rows of a run in at most two
  copies (the ring's wrap), the same store the attention batch ends with; a
  later row's slot is the one a row at a time left last
  (`test_deepseek41_graph --window-rows`). `DS4_METAL_DISABLE_V41_WINDOW_ROWS=1`
  copies a row at a time.
- **A carry moved a whole context's block mask for a prompt's rows.** The
  wide sweep keeps each chunk's rows in the carry between layers and copies
  them in and out at every layer chunk. The block mask is a row of
  (ctx + 7) / 8 blocks (16,384 at 128K), but no row of a prompt reads past
  the blocks its positions reach: its readers in the sweep, the candidate
  filter and (with the batch index off) the one-row masked indexer score,
  read block i / 8 only for i under the row's visible compressed rows, at
  most its position + 1, and layer 20 writes no block past that
  either. Those copies were ~55 ms of the 7,813-row prefill's GPU time
  (2026-10-31, 128K context). The carry now moves the first
  ceil(ceil((start + rows) / 8) / 32) x 32 blocks of each row (992 for that
  prompt); the blocks past them stay as they were on both sides, unread
  (`test_deepseek41_metal --carry-mask-bound`: the carried blocks exact, the
  rest untouched, and both filter forms giving the same bits with the mask
  past the bound poisoned). `DS4_METAL_DISABLE_V41_CARRY_MASK_BOUND=1` moves
  the whole row.
- **A matmul converted to half what its producer had just stored.** The core
  matmul reads half activations, so before each many-row matmul it ran
  `kernel_core_f32_to_f16` over its input (710 dispatches, ~70 ms of the
  7,813-row prefill's GPU time on 2026-10-31), q_a and kv each over the same
  attention norm. V4.1's attention norm and q_a norm now store, beside the
  BF16-rounded float, its half (`kernel_rms_norm_mul_f32_4_rbf16_h`) into the
  chunk's `heads` rows, which nothing reads until the attention core writes
  them, and declare it with `ds4_gpu_core_mm_rows_have_half` for q_a, kv and
  q_b. The half is the conversion's own (nearest even, of the rounded float),
  so the matmul reads the same halves; it is declared only when the norm took
  the store bracket, since without it the float is rounded by a pass after
  the half was stored (`test_deepseek41_metal --norm-half`).
  `DS4_METAL_DISABLE_V41_NORM_HALF=1` converts in the matmuls.
- **The same half-copy for Qwen3.8's gated norm, and the float rows the
  matmul never reads.** Qwen3.8's prefill stored the gated norm's output
  (6,144 wide, 36 delta-net layers) as float and converted it to half in a pass
  of its own before ssm_out, the largest conversion left after the HC norm and
  mix wrote their halves. The norm now stores the half beside the float, and on
  one machine's prefill past 32 rows with a Q8_0 ssm_out keeps the float only
  for the rows the core matmul reads as float (the tail off its 32-row grid,
  `ds4_gpu_matmul_half_rows`): the conversion pass and the other rows' float
  store both go. The Studio alone, two rounds of A B B A, read prefill +0.9% at
  8K and +0.8% at 32K, each past twice the standard error of the difference
  (2026-11-02), the bits the conversion's (`DS4_QWEN4_OUT_HALF=0` converts as
  before). A family tells by its timeline: a `kernel_core_f32_to_f16` before a
  many-row matmul whose input a norm or a mix of its own just wrote.

- **Int8 activations in the routed prefill tiles did not pay (2026-10-31).**
  The routed gate/up and down tiles were given int8 activations (a quantize
  pass, one scale a row or a 256-value block, int8 x int8 on the tensor units,
  every IQ2_XXS, Q2_K, Q4_K and MXFP4 expert format) behind a switch. Raced
  against the tile each format ships with (ABC CBA, median of 8), it lost on
  every family and format on both chips. The M5 Ultra at 8,192 rows, gate/up
  plus down: V4.1 Q2 0.76x (row scales) / 0.71x (256-value blocks), V4 Q2
  0.74x / 0.69x, GLM-5.3 Flash Q2 0.74x / 0.69x, GLM-5.3 Q2_K 0.77x / 0.74x,
  Qwen3.8 Q2 0.70x / 0.67x, Muse Spark IQ2_XXS 0.73x / 0.67x, GLM-5.3 Flash
  Q4_K 0.43x / 0.39x; the M5 Max read 0.42x-0.82x. The first version, with
  16x32 simdgroup tiles and byte-wise weight loads, read 0.35x-0.92x; 32x32
  double-buffered tiles and vector weight loads did not close it. Its outputs
  also sat 5% (row scales) and 2.2% (blocks) relative L2 from the half tiles
  a GEMM. What it costs, read from the kernels: every format but Q2_K needs
  its block scales folded back every 32 of K (sixteen extra multiply-adds a
  thread), the activations take a quantize pass and a gather the half tiles
  do not, and the Q4_K and MXFP4 baselines are the dev2 and double-buffered
  tiles, 2-3x faster than the shape the int8 tile was built from. Apple
  publishes no int8 rate against half for the M5's tensor units; an earlier
  probe on the M5 Ultra measured int8 at 1.34-1.56x half on a plain GEMM and
  1.20-1.26x with a per-32 rescale, so a family's expert formats bound what
  int8 can take before any pass is paid. The code was removed.

### Decode and verify

- **A buffer kept for speed beside a machine's limit -- and the copy that
  made it big.** V4's DSpark verify rows were 2 GiB a row at ctx 262144 and
  outside the engine's plan; given back before every prefill, each request's
  first verify paid to take them again (its first 50 tokens 0.90-1.21 s
  against 0.55 kept), and kept, six of them took the Studio's allocation to
  126.14 GiB, past the MacBook Pro's 120 GiB working set. The prefill's pools,
  measured (the device's currentAllocatedSize before and after each prefill),
  grow until they have run a chunk of the size asked and then stay: +0.79 GiB,
  +0.77, then 0.00-0.02 a chunk, at every context. The 2 GiB was the copy, not
  the need: each row copied every decode scratch tensor whole, and two of them
  (the indexer's scores, the compressed-row mask) are the prompt's, comp_cap
  floats for each of prefill_cap rows, of which a one-token verify row reads
  one row (2026-10-30: a few MiB a row since, metal_graph_vrow_bytes). V4
  alone with DSpark, 8K, main against the change: the first request 79.9 ->
  93.4 t/s, the second 89.1 -> 96.2; the pinned pair 163,93 67.2/75.3 ->
  85.8/85.3 (2026-10-30). The rows are kept across prefills by default and given
  back only when a prefill would not have room beside them
  (`DS4_DSPARK_VROWS_KEEP=0` gives them back every time). A family with per-row copies of scratch tells by
  summing what each copy reads at one row against what it allocates; one
  whose rows are given back before every prefill tells by a request's first
  decode chunk running slower than its later ones at the same context, a cost
  of allocation and first touch that no kernel timeline shows.
- **A rank's own reading deciding a world's path.** The verify rows were
  declined on a rank's memory reading, and on a three-rank V4 world the
  MacBook Pro's two ranks declined six rows while the Studio took them and
  armed its verify window: the barrier timed out ("the 0xb5 byte did not
  cross in 28000 ms"), the world failed, and the supervisor reloaded the
  model alone, so a check read five of six "drafted" texts from one machine.
  Every choice that picks which gates a block fires is taken from what every
  rank sees alike, or by the leader and announced; on a tensor world the rows
  are no longer declined on a rank's reading.
- **A verify row's reduction sized by another row.** Qwen3.8's drafted texts
  parted from drafting off run to run, alone too (2026-10-30): the core GQA decode split
  a call's keys by its last row's count, so a 2-row verify's first row summed
  its softmax in other split widths than the one-row step at its position
  (84 keys: 28 a split alone, 29 in the verify). Found by hashing the session's
  state before each forward (equal after a rejected draft's restore) and row
  0's residual after each layer (first apart at the first attention layer). A
  several-row kernel that any row's arithmetic depends on the other rows of
  is not a verify kernel; test-qwen4-kernels now holds every row of a 2-4 row
  call against the one-row call at its position.
- **Shared transients staged under another session's work.** Qwen3.8's
  resident sessions share one set of transients, and a step stages its rows
  into them from the host. A request's first step, encoded while another
  session's prompt (its last chunk and MTP prime, left open) had not run,
  read that prompt's residual as its embedding: a garbage second token
  ("Wepaucity") in the batch check now and then. A host write into a buffer
  another session's queued work uses waits for that work first.
- **A layer of small dispatches where the family before had fused ones.**
  DeepSeek V4.1 decoded a standard layer in about 67 dispatches, most of
  them latency-bound: the HC seam as five, the router over 384 experts as
  nine, the shared expert as five, the ropes and the KV row's FP8 store as
  four, a `pre` copy with its blit and encoder switch. DeepSeek V4 already
  ran the same operations as fused kernels, which were moved into
  `ds4/core/` first; then V4.1 was put on them at its own rounding points
  (about 17 a layer): V4.1 Q2 alone 40.0 -> 49.1 t/s at 1K, 38.2 -> 46.4 at
  32K, the same bits (2026-10-24). A family tells whether it has the cost from its timeline's
  dispatches a layer against a family already on the core's fused kernels;
  where it has more, the core's kernels at its shapes and rounding points are
  the first thing to try. What did not hold: the fused expand after the shared
  down (below), so that sum runs as its own dispatch.
- **A fused kernel exact in ten cases and not in ten million.** V4.1's fused
  decode (2026-10-24) passed every kernel test bit for bit and its first
  golden run moved every V4.1 score (alone 0.90916 against 0.90986). Two
  fusions rounded one value in a million or more to the BF16 beside the
  separate kernels': a rope written with a constant `-sin` where the separate
  kernel selects the sign at run time (the compiler contracted the product
  otherwise; one rotated value in ~26 million), and an HC expand whose same
  source text the compiler summed otherwise inside a fused kernel on the M5
  Ultra and not on the M5 Max (one stream value in ~a million). A test of a
  few random cases cannot see a parting that rare, and a fast-math compile
  may order or contract the same expression differently in another kernel or
  on another chip. So a fusion that claims a separate kernel's bits is
  stressed at millions of values (fresh inputs each round, signed, the
  family's rounding points), run on every chip the app runs on, and found in
  a real run with a check that runs the fusion beside its separate kernels on
  live inputs (`DS4_METAL_V41_FUSE_CHECK`, `DS4_METAL_V41_TRACE`); one
  fusion on at a time against the long fixture token by token is what names
  it. A sum the compiler might reorder is left to its own dispatch rather
  than copied into a fused kernel, or written once as a `noinline` helper
  that the separate kernel and the fused one both call, so the two share
  their codegen (DeepSeek V4's reduce with the rope, V4.1's heads' back in
  the attention's reduce). V4.1's one-dispatch expand + seam (2026-10-25)
  tried three forms of the five-term expand sum at 4,096,000 stream values a
  chip: inlined, 20 parted on the Ultra and 0 on the Max; a `noinline`
  function with the standalone's source, and an fma chain after a rounded
  multiply, 0 on both; contraction off, 111 on both, because the standalone's
  own sum is contracted. Turning contraction off is not a way to match: the
  separate kernel is the reference, and it contracts.
- **A dispatch saved is not time saved.** That one-dispatch expand + seam,
  exact on both chips, then ran through the app at no gain on one machine
  (53.43 / 53.24 t/s at 8K against 53.56 / 53.33 without, 32K the same) and
  slower on the pinned pair (52.61 / 53.56 against 53.71 / 53.73 at 8K,
  49.31 / 50.39 against 50.97 / 51.06 at 32K; 2026-10-25), so it stays asked
  for (`DS4_METAL_V41_XSEAM=1`). A fusion is timed through the app on one
  machine and on the pair, new against old in alternation, before its
  default flips; a kernel test's microseconds say only that it is exact.
- **A rounding pass a producer could have stored.** DeepSeek V4.1's
  checkpoint rounds 19 activations a layer to BF16, and each was a dispatch
  of its own after the kernel that produced it (`ds41_bf16`): about 760 a
  token, 71 us of a standard layer on the MacBook Pro's encoder timeline,
  for no arithmetic beyond a store. Since 2026-10-24 the producer stores the
  rounded value: the core's matvec, norm, SwiGLU, add and HC kernels carry a
  template flag with an `_rbf16` instantiation, which V4.1 asks for inside a
  store bracket (`DS41_ROUNDED`, `ds4_gpu_core_store_bf16_begin`/`_end`); a
  producer without one falls back to the pass, and the bracket refuses a
  producer that dispatched again after taking it, which would have rounded the
  wrong store. The bits are the pass's (kernel tests, the golden set
  byte-equal); V4.1 Q2 on the Studio alone decoded 39.93 t/s with the stores
  against 38.08 with the passes (1K, 256 tokens, A B B A, the same text), and
  the 32K golden prompt 35.84 -> 38.41 t/s with the Engram rows' second
  buffer and the head joining the layers' batch beside it. A family tells
  whether it has the cost from its timeline: a one-dispatch kernel after a
  producer that only converts the producer's output. A function constant for
  the flag did not work: a pipeline made by name cannot carry a function that
  reads one (`newFunctionWithName:` refuses it, mtl-make-function-constants),
  so the flag is a template parameter.
- **Weights the file widened, read at the file's width.** A GGUF keeps a
  tensor at a width its checkpoint did not have: a router trained in BF16 is
  stored F32, an FP8 (E4M3) projection with 32 x 32 block scales is stored
  F16. Decode reads every byte of them every token: V4.1's router 315 MB a
  token and its Engram projections 2 x 315 MB. Since 2026-10-25 the shared
  layer holds a narrow copy of each such weight where the pack finds it exact
  (`ds4_gpu_narrow_build` in `core/ds4_core_matvec.m`, keyed by the model's
  map and the weight's offset): an F32 weight whose every low half is zero in
  its 16 bits, read by the F32 kernel instantiated at a 16-bit type whose
  conversion puts the bits back in the upper half (so its arithmetic is the
  F32 kernel's); an F16 weight as E4M3 codes and power-of-two block scales,
  read by the F16 kernel's walk (a power of two commutes with rounding, so
  each product is the F16 kernel's). The bits are the file's kernels', and
  the admission counts the copies beside the weights. The kernel tests
  (2026-10-25), M5 Ultra / M5 Max: V4.1's Engram projection 273 -> 143 / 535 -> 280 us, V4's
  indexer q_b (1024 x 8192) 21.9 -> 18.0 / 35.1 -> 26.8 us, the routers
  (Qwen3.8 2560 x 512, GLM-5.3 Flash 4096 x 288, V4.1 5120 x 384, the full
  GLM-5.3 6144 x 256, Muse Spark 8192 x 256) 1-2.5 us a layer each. A family
  tells whether it has the cost from its file's header: every 2-D F32, F16
  or BF16 tensor a decode token reads, against the checkpoint's own dtype
  (`gguf_wide`-style, from a header copy, never the file); its narrow_each
  hook (`ds4_family_ops.load`) lists them, and the load prints how many the
  pack took. GLM-5.3 Flash needs no second copy: its prefill already holds a
  BF16 slot of each router, which decode reads when the slot was exact. What
  did not pay: V4's compressor projections run inside the multi-projection
  dispatch beside q_a and kv, and a separate E4M3 matvec for them gained at
  most 1.2 us, unevenly by shape; Qwen3.8's F16 hyper-connection down
  projection (10240 x 320), the one its decode runs as a plain matvec, was
  level as E4M3 (12.4 against 12.7 us on the Max), and its up runs inside the
  fused mix kernel.
- **A long context's indexer, scoring and ranking every row.** V4.1 at 128K
  decoded 41.2 t/s against 48.6 at 32K (the Studio alone, 2026-10-25): the indexer scored all 128K rows a
  threadgroup a row, and ordered its top 512 by ranking every score. Decode
  now scores four rows a simdgroup (each head's queries read once for four
  rows) and selects the top 512 in one threadgroup a row: a floor under the
  512th value read from the sorted runs, the ~1,000 scores at or above it
  sorted in threadgroup memory by the rank kernel's own order, so the
  indices are the rank kernel's. The Studio alone at 128K 41.2 -> 47.8 t/s
  (+16%), within 2% of 32K's, the same text and every layer's hash. Below a
  few thousand rows the four-row scorer's 128 serial simd_sums cost more than
  the direct kernel, so it runs from ~6K rows on the M5 Ultra and ~2K on the
  M5 Max (`DS4_METAL_INDEXER_ROWS_MIN`). A family tells whether it has the
  cost from decode's rate against context: a fall past 32K that the KV reads
  alone do not explain. What did not pay: a floored rank kernel (the same
  floor, then the rank kernel's searches) cut the threads but not the chain
  of dependent searches, and eight rows a simdgroup scored no faster than
  four; and keys of half the bytes (the F16 cache, as a BF16 copy of V4.1's
  f32 keys would be) scored no faster either (98.8 against 99.0 us at 32,769
  rows on the M5 Max): the four-row scorer moved ~165 GB/s, so its time was
  the heads' serial sums, not the key bytes.
  The selection had its own crossover, found a day later on another family:
  it was timed only at 64K and 128K entries and ran at every width it could
  take, and GLM-5.3 Flash's pooled decode scores (rows / 4, 1,875 wide at 8K)
  are far below where it pays. Its 8K decode lost 2.1% (62.1 against 63.4
  t/s). Top 512 of 1,875 took 69.4 us against the rank kernel's 30.9 on the
  M5 Max (97.9 against 38.1 on the Ultra); the two meet at ~16K entries on
  both chips, so the selection runs from 16,384 (`DS4_METAL_TOPK_SELECT_MIN`).
  A kernel that wins at one family's shape is timed at every family's shape
  before it becomes the core's default.
- **A short context's top-k, ranked by a chain of dependent loads.** Below
  the selection's 16,384 entries the indexer's top-k sorts runs of 1,024 and
  ranks their survivors: each survivor binary-searches every other run, and
  each step of a search read the run's index and then that index's score,
  two dependent loads from device memory. GLM-5.3 Flash's 32K decode (8,192
  pooled scores, eight runs) spent 23.4 us a call ranking against 6.2 at 8K
  (two runs), eleven calls a token (the Studio alone, drafting off, encoder
  timeline, 2026-10-28), while the sort stayed at ~23 us at both lengths. Up
  to sixteen rows, the runs are now sorted by the shuffle instance of the
  same network, which writes each survivor's score beside its index, and each
  run is ranked by one threadgroup that holds the row's survivors' scores in
  threadgroup memory (`kernel_argsort_rank_shared_f32_i32_desc`): the same
  comparisons on the same floats, so the same indices in the same places, ties
  included. `test-core-indexer-topk` compares the two at GLM-5.3 Flash's
  pooled widths and times them; `DS4_METAL_DISABLE_TOPK_RANK_SHARED=1` brings
  the rank kernel back. The radix top-k Qwen3.8 runs is not a stand-in:
  it writes its picks in index order and clamps negative scores to zero,
  and GLM-5.3's attention runs its online softmax in the selection's order,
  over weighted scores that go negative. A family tells whether it has the cost
  from the rank kernel's time growing with the runs (width / 1,024) while
  the sort's stays flat.
- **A whole timeline read as decode.** A profile of 2026-10-28 gave GLM-5.3
  Flash's 32K decode a float-to-half conversion the 8K run never made
  (`core_f32_to_f16`, 1,265 calls), a top-k sort growing from 47.6 to 187.0
  ms and the rank from 9.8 to 56.1. All of it was the warm-up request's
  prefill: an encoder timeline (`DS4_METAL_ENCODER_TIMELINE`) holds every
  dispatch since the launch, the request that filled the prefix cache among
  them, and only the lines the measured request added are its profile. In
  those there was no conversion at either length, the sort held at ~23 us a
  call and only the rank grew. A per-kernel figure is read from the measured
  request's lines, the grids naming the rows (the sort's `8x1x1` is one row
  of eight runs; `8192x1x1` is a prefill chunk's 1,024 rows).
- **A reduction on one simdgroup.** V4.1's Engram gate reduced each of
  its four streams (5120 wide) on one simdgroup: 128 threads in all, each
  walking 160 elements behind its own loads, 100-105 us a call on the M5
  Ultra and ~50 on the M5 Max, twice a token. Since 2026-10-25 a stream runs
  on eight simdgroups (`kernel_dsv41_engram_add_spread`): every lane's three
  sums still run over its elements in the old order, each simdgroup taking a
  segment of the chain and handing the sums to the next through threadgroup
  memory, so the bits are the old kernel's (30.7M outputs compared on each
  chip); what spreads is the loads, issued for all eight segments at once.
  104.4 -> 15.0 us on the Ultra, 47.6 -> 10.1 on the Max. A family tells
  whether it has the cost from a kernel whose grid is a few threadgroups of
  one simdgroup over a wide row: time it alone at its shape against its bytes
  (here 0.4 MB in 100 us). The fork that found it (kernelpool) did the
  same; its spread HC collapse is not ours to take, since our seam fuses the
  collapse.
- **A verify row is one-row decode's bits.** GLM-5.3 Flash's verify rows
  projected their router logits with the batched projection, 154 of 288
  logits an ulp from decode's (2026-10-15); its indexer scored blocks of fewer
  than eight rows in a scalar kernel whose sums were not decode's, and which
  was 2.8 of the 3.2 ms a three-row verify cycle grew from 8K to 32K
  (2026-10-17). Each parted a greedy near-tie from one
  token a step's text. `DS4_METAL_GRAPH_FORCE_PREFIX` and
  `DS4_METAL_GRAPH_FORCE_NAMES` (2026-10-15) feed a drafted run decode's values
  at chosen stages, so a dump shows the first inexact block alone. Caught by
  the identity runs (DFlash, MTP or DSpark against one token a step) and the
  kernel tests that compare a rows kernel with the one-row kernel.
- **More verify-row kernels that were not decode's bits.** Two more were
  found on GLM-5.3 Flash (2026-10-15), one by a kernel bench and one with forced inputs. A bench with random
  Q8_0 weights at 2 to 8 rows on the M5 Ultra found every Q8_0 matvec a
  verify row takes gave the one-row kernel's bits, except the dense FFN's and
  shared expert's fused gate/up/SwiGLU rows kernel, which differed in every
  row by 3-5e-6; its multi-token sibling matched, so two to eight rows take
  the sibling. And a DSA layer's compact cache row, normed and stored by a
  verify row with separate kernels, differed in one value of 512 from
  decode's fused norm-and-store, so verify rows take the fused kernel.
- **A verify block of separate dispatches where decode runs fused ones.**
  GLM-5.3 Flash's verify block (an MTP chain's two to four rows, DFlash's
  block) ran KDA's q, k and v as three rows matvecs and DSA's q_a and kv_a as
  two, normed the query q_b reads with the plain rows norm while decode's q_b
  reads the fused norm-and-store kernel's, and ran each hyper-connection seam
  as an expand then a pre; decode runs one dispatch for each. Now a verify
  block of 2 to 8 rows (`glm53_graph_verify_fused`) takes the forms the
  session batch takes: one Q8_0 rows dispatch for KDA's q/k/v and one for
  DSA's q_a/kv_a (`kernel_mul_mv_q8_0_f32_multi3_rows`), the fused
  norm-and-store before q_b, the router, its selection and the shared mid in
  one dispatch (`kernel_core_router_bf16w_shared_mid_sigmoid_select_rows`),
  and the core's seam kernel with the rows at both seams, the FFN's seam
  making the next layer's attention pre. Each runs the one-row kernel's code
  per row, so a verify row stays decode's bits by construction;
  it is opt-in (`DS4_METAL_GLM_VERIFY_FUSED=1`): the Studio alone, GLM-5.3 Flash
  drafting as shipped at 8K, decoded 69.69 against 70.50 t/s with it on against
  off, -1.2% against a standard error of the difference of 1.8% (2026-11-02,
  two rounds of A B B A), not measured faster. KDA's
  five 16-bit small projections still run as rows matmuls of their own, for
  the reason the session batch's do.
- **Fused Q4_K shared gate/up SwiGLU on M5 Ultra (2026-11-28, rejected).**
  `kernel_core_shared_gate_up_swiglu_q4_K_tok1..3_f32` (sequential `core_q4_k_subchunk_accum<T>`
  for gate then up inside one threadgroup, writing `gate`, `up`, and `mid`)
  measured 1.20-1.37x faster than separate `tok1..3` + `swiglu` on the 40-core
  M5 Max cold-DRAM rotating-buffer microbenchmark (`4096->2048` r2..6 and
  `8192->4096` r1). Through the app on the 80-core M5 Ultra (`glm53-dfly2-b1-arms`,
  GLM-5.3-Flash-DFly2-Q4_K, 1K/8K x2), it regressed draft time from `3.92 ms`
  to `4.05 ms` (`+0.13 ms/cycle`) and pulled the combined `all` arm from `tok`'s
  `3.79 ms` back up to `3.88 ms`: halving threadgroups from `2 x 512` to `512`
  under-occupied 80 GPU cores and replaced `acorr`'s `ds4_gpu_matmul_q4_K_pair_decode_tensor`.
  The fused Q4_K SwiGLU kernel was removed; `blk.{0..2}` shared experts use
  `kernel_mul_mv_q4_K_dense_tok1..3_f32` + `ds4_gpu_swiglu_tensor` and `acorr`
  keeps `ds4_gpu_matmul_q4_K_pair_decode_tensor`.
- **An identity gate that reads only `content`.** A thinking model's content
  is empty for its first tokens, so a gate that compared only content
  compared `''` with `''`; on its word the pair's prefill halves became V4's
  default while computing wrong rows. Scored, V4's halves read 1.075 nats a
  token against 0.586 whole and GLM-5.3's 2.079 against 0.826, and both went
  back to whole chunks (2026-10-12).
  A gate reads `reasoning_content` too and fails on empty, and the score
  gates every path that produces numbers.

- **One format's expert kernels, chosen at that format and those rows.**
  GLM-5.3's Q2_K experts ran its own pair/down kernels, which were built for
  its Q4_K file and whose Q2_K rows ran at half the core's expert matvecs'
  speed in the verify rows (4 and 16 rows: 0.53x and 0.51x on the M5 Ultra,
  2026-10-18) and 0.92x at one token; the full GLM-5.3 decoded at 19.5-19.7
  t/s on them and at 24.9-25.0 on the matvecs (DFlash and MTP off). At Q4_K
  it was the other way: the pair/down kernels led (GLM-5.3 Flash 73.5 against
  67.4 t/s), and they led for V4.1's and V4's Q4_K layers too (1.05-1.08x a
  token). The dev2 matvecs Qwen3.8 brought ran at 0.57-0.83x of the matvecs
  everywhere but Qwen3.8's own shape (640 wide, an MXFP4 down), which only
  they take. So the routed-expert step is one operation in `ds4/core/` with
  three kernel families, and which one a layer runs is set by its format and
  its rows, measured, not by the family that first wrote one. A new family
  times the three at its shape (each step alone on random weights, the arms
  alternated, medians), then through the app with the switches
  (`DS4_METAL_PAIR_EXPERTS` in the core's entries,
  `DS4_METAL_GLM_SHARED_EXPERTS` in GLM-5.3's), and takes the faster as its
  default in a landing that carries its score.
- **A forward pass that never opens the command batch.** Every `ds4_gpu_*`
  entry encodes into the open batch when there is one and otherwise makes a
  command buffer of its own, commits it and waits. Muse Spark's first driver
  called the entries and nothing else, so each of its twenty operations a
  layer was its own commit and wait, over twelve hundred a token: the first
  run on the Studio decoded at 3.0 t/s (2026-10-18), and the encoder timeline
  (`DS4_METAL_ENCODER_TIMELINE`) came back with its header and no records,
  because the timeline attaches to batch command buffers only. Both were the
  same fault. A family's forward opens the batch once
  (`ds4_gpu_begin_commands`), encodes the embedding, every layer and the head
  into it, ends it (`ds4_gpu_end_commands`) and only then reads; its host
  writes come before the batch opens, and a failure mid-batch calls
  `ds4_gpu_synchronize` before returning. Its kernel test runs the layer the
  same way, and prints each chunk's time with and without the batch
  (`MUSE_TEST_NO_BATCH=1`): at the model's widths with sixteen experts on the
  M5 Max, a one-token layer took 4.3 ms batched against 9.8 ms as single
  command buffers, a 20-token chunk 20.1 against 25.9. A new family's first
  measurement after its first run is the timeline; a timeline with no
  records says the batch was never opened.

- **A drafter reads a fraction of the head (2026-10-19).** A draft step is a
  matvec of the output head for one argmax, and on Qwen3.8 that head is 675 MB
  in Q8_0, read once for every draft. Every drafter on the core's draft head
  now scores the ids below 65,536 and the named special tokens, requantized to
  Q4_0 (`ds4_draft_head_subset`; 26% of Qwen3.8's rows, 90 MiB), its argmax
  mapped back to the token on the GPU. The verify reads the whole head, so the
  text cannot change. Measured: Qwen3.8's MTP 112.1 -> 114.8 t/s, GLM-5.3
  Flash's MTP chain 69.2 -> 70.6, the same text. A new family's drafter has the
  same cost when its head's bytes are a large share of a draft step; one that
  scores a block of positions in one matmul (DSpark) shares the head's read
  across the block and gains less.
- **The verify window and GPU-side rounds did not pay on these prompts
  (2026-10-19).** The core's window (`DS4_SPEC_WINDOW`) verified Qwen3.8's and
  GLM-5.3's drafts at 102.7 and 61.3 t/s against 111.8 and 69.1 on their own
  cycles: their drafts were kept 0.27 and 0.69 of the time, the depth stayed at
  three, and the window's row-exact geometry cost more than each family's tuned
  verify. A Metal System Trace of a 512-token decode found the GPU busy 92-94%
  of the time on every family's own cycle, so two rounds in flight could take
  back 6-8% at most. Before a family's drafting is moved to deeper windows or
  GPU-side rounds, its drafts' kept rate and its decode's GPU busy share say
  whether there is anything to take.
- **A window's step-alone probes on a fixed or doubling schedule did not pay
  (2026-11-15, `tests/test_spec_window_depth.c`, fake family at the Muse
  pipeline's measured prices and Muse alone at an unmeasured 38 + 18 ms a row).** A forced draft every ninth
  plain step with a 0.15 moving keep rate cost 6% where no depth paid (0.938 of
  plain stepping at the pipeline, keep 0.45). Doubling the gap to 64 behind
  counts that faded only on verified cycles (memory about 50 forced drafts)
  took about 970 plain steps to draft again after the keep rate rose to 0.85
  and up to 37 verified cycles to stop after it fell. The 0.15 moving rate with
  a gap doubling to 64 still took up to 971 plain steps to resume (414 when a
  forced draft that kept every draft restarted the gap at eight, 604 with the
  gap paced by the expected loss): one forced draft every 64 plain steps
  cannot move a moving rate that needs ten samples. What the window keeps is
  counts that fade with every token, plain steps included, and forced drafts
  paced by the loss they are expected to cost.

- **An exact verify whose host time hid where the encoder timeline looked
  (2026-10-25).** V4.1's DSpark verifier runs a token and its
  drafts as one session's rows on the one-row step's kernels, so each row is
  its step's bits and the drafted text is plain decode's. Its first build was
  slower than plain (44.4 against 54.5 t/s on code). The encoder timeline
  blamed the GPU waiting on the host's encode; the verify's own host times
  (`DS4_SPEC_WINDOW_TRACE`, `DS4_METAL_CB_TIMES`) put the step's encode at
  0.6 ms of 17 and found the real cost before any layer: each row's 48 Engram
  rows read one random read after another from the uncached table (3.7 ms a
  row), where the one-row step reads through the concurrent batch reader. The
  rows read through it now (setup 7.4 -> 0.9 ms at two rows); with the rows
  forms of the seams, router, norms and expand in the shared layer, a commit
  every four layers (the plain step too: 54.5 -> 56.0 t/s, same text) and the
  drafter's own five rows on rows forms (draft 6.2 -> 4.6 ms), the Studio's Q2
  alone went to 70.5 / 58.8 / 61.8 / 78.7 / 62.8 t/s on the gate's prompts
  against plain's 55.2 / 55.5 / 55.5 / 55.5 / 54.4, every text plain's. A
  family tells whether it has the cost from its verify's setup time against
  its layers' encode and GPU wait (the trace prints all three); anything the
  one-row step reads from disk or the host a row at a time is the first
  suspect. What measured neutral: the attention over every row at once (a
  row's attention is bandwidth work, not latency), the rows' matvecs rounding
  at their stores, the router read once for the rows, the indexer projected
  once. Each extra row still cost ~5.5 ms of GPU on the 17 ms step, most of it
  the routed experts, which an exact verify runs a row at a time by
  construction.
- **A stage that steps one row another way than its verify rows.** A verify
  is exact only against the one-row step it replaces, and on a pipeline that
  step is the stage's, not one machine's. GLM-5.3 Flash's stages took the
  multi-row prefill pass for a single row while their verify rows ran
  decode's own arithmetic, so drafting off and drafted were two paths and the
  drafted texts parted in 5 of 6 prompts (2026-10-27) though one machine's
  were exact; with the stage on decode's own step the pipeline's verify rows
  hashed equal at every layer of 128 positions, and drafting there went from
  39.72 to 45.80 t/s a request. A family tells by hashing a pipeline's
  one-row step against its verify's first row at every layer
  (DS4_METAL_GRAPH_HASH, glm_ffn_next against glm_ffn_next_row), not one
  machine's.
- **A kernel test whose inputs keep every sum exact.** test_metal_moe_prefill
  fed its routed checks inputs on a 1/256 grid with one scale in every block,
  so every product and partial sum was exact in float32 and no order of
  adding could part two paths: it passed while the full GLM-5.3's batched
  verify rows left decode's by a rounding at the first expert layer, and
  four "matches alone" readings pointed away from the kernels for a day. With
  full-mantissa inputs and each block's own scales the expert matvecs' batched
  form parted from their one-row step at every row count, and the pair/down
  kernels' did not. A bit-for-bit check draws its inputs as a
  norm's output is, with a full mantissa. What did not pay: the full GLM-5.3's
  Q2_K layers on the pair/down kernels made its pipeline's batched verify
  exact (six drafted greedy texts drafting off's), but plain decode went
  21.44 -> 20.83 t/s a request (2026-10-27) and drafting stayed even (20.68), each cycle
  keeping 1.50 tokens and costing 2.26-2.88 plain steps; the per-row FFN keeps
  it exact at no plain cost, and its pipeline drafter stays off.
- **Drafting on a pipeline needs three things from the stages that one host
  never does** (Qwen3.8, 2026-10-10). The head stage binds and maps the
  predictor block behind its slice (`weights_bind`,
  `weights_model_map_spans`): the first draft read a layer the Metal map did
  not cover. A slice without the head allocates its verify snapshots without
  the predictor (`qwen4_graph_alloc`'s `verify_snaps`). And a stage past
  layer 0 records the snapshots' positions and rope deltas itself
  (`qwen4_graph_stage_inputs`): on the first stage the PLE gather records
  them, and without that step a later stage's restore set its position to 0.
  A family bringing its drafter to a pipeline checks each of these for its
  own state.
- **A persistent region was measured, not built.** A layer-wise megakernel
  held together by in-kernel global barriers is the wrong unit on Apple
  GPUs: lithos-metal's published probes price such a barrier at 2.0-2.5 us
  against 1.4 us for a dispatch boundary on a 20-core M5 Pro, and 54-90 us
  against 3.2-3.5 on a 60-core M3 Ultra. So V4.1's fused decode is
  hand-written fused regions in the core (discrete dispatches that reuse the
  core's device functions, bit-exact where the order is kept), not a
  task-graph runtime. The one persistent form left to decide (the MoE region
  as one dispatch, the shared expert's and router's weights loaded while the
  seam computes) was timed as a kernel bench first (`--formp-bench`,
  2026-10-25, M5 Ultra and M5 Max): a dispatch that had already read the
  shared weights would save at most 15.0-18.8 us a layer on the Ultra and
  26.8-27.7 on the Max, but the only time to hide those reads is the seam
  before the router, 19.2-21.2 us on the Ultra, which streams about half of
  the 25.1 MB. Half the reads and the region's three boundaries came to ~3-4%
  of a token on the Ultra and less on the Max, against a persistent kernel
  qualified on every chip (a grid capped at the measured resident count,
  bounded spins, a failure that fails the step). Not adopted; the bench is
  run again if the seam or the router's reads change.
- **The routed step's leftovers, measured and dropped.** After the routed
  kernels were split into loads and arithmetic (`--routed-bw`), two more
  questions were answered by measurement (2026-10-25). The MXFP4 file's
  experts were not arithmetic-bound: six fresh a call ran at 935 GB/s of
  weights on the M5 Ultra against a fresh Q8_0 matvec's 990, and 518 against
  546 on the M5 Max, 94-95% of the floor. And V4.1's Q2_K down rows are nine
  blocks, so one of a simdgroup's four 8-lane groups walks three while the
  others walk two; at V4's balanced eight blocks the down read 12% more a
  microsecond on the Max and 2% on the Ultra, but that was ~0.9% of the
  Max's token and ~0.2% of the Ultra's, and a rebalance moves the lanes'
  partial sums, spending quality budget for under 1% on one chip: dropped. On
  a tensor world the shared down in the routed pair's dispatch is run by the
  rank whose turn the shared expert is (`il % world`), the slot sum adding it
  to the owned experts' partial and leaving that partial unrounded for the
  gate (`kernel_mul_mv_id_q2_K_slot_sum_f32_rbf16`; every rank of worlds two
  and three bit for bit on both chips); `DS4_METAL_V41_FUSE_OFF=spair` keeps
  the separate fused shared down.
- **A quantized copy where an exact narrow one exists.** V4.1's two Engram
  projections (F16 in the file, ~6% of a token's bytes) were first tried as
  Q8_0 copies made at first use (`DS4_METAL_V41_ENGRAM_Q8=1`): on the Studio
  alone (2026-10-24) they scored 0.91105 against the anchor 0.90986 nats a
  token for +1.2% decode (A B B A), a measured loss for a small gain, so they
  stayed opt-in. The narrow copy above (`ds4_gpu_narrow_build`) reads half
  the F16 bytes with the F16 kernel's bits and took the quantized copy's
  place. A family looks for the exact narrow form before scoring a
  quantization of the same weight. V4.1's compressor projections were left
  out of the multi-projection dispatch: the F16 pair runs only at layers 2, 8
  and 14 (about three dispatches a token), and the indexer's two projections
  read different rows.
- **Score only the rows a mask can pass, and stop at the measured share.**
  V4.1's layers 24-36 scored every key and then set the rows of blocks layer
  20 had not chosen to -inf (`kernel_dsv41_candidate_filter`); scoring with
  layer 20's block mask instead, the unchosen rows -inf unscored, gives the
  same top 512 and cut those layers' indexer work up to 16x at 256K, exact
  (2026-10-25). Cross-layer top-k reuse (a later index layer taking an
  earlier one's 512 rows) was then not run: on the Studio alone (V4.1 Q2,
  2026-10-26) all the work that grows with context, the indexer with it,
  cost at most 5.6% of a token at 32K and 6.9% at 128K after the four-row
  scorer and the one-threadgroup top-k, and the reuse would change output. A
  change that alters output waits until the share it attacks is large at the
  contexts people run.
- **What another engine's commits are worth here is timed first.** Of the
  kernelpool fork's V4.1 decode commits, two were not written after ours
  were timed at V4.1's shapes (2026-10-25). Compiling the shapes into the
  one-token Q8_0 matvecs: `--decode-matvecs` on the M5 Max put the long ones
  at the rate the bandwidth allows (q_b 645 GB/s, output b 838, the head 596)
  and the short ones at the dispatch's floor (kv 8.9 us, 313 GB/s), neither
  set by index arithmetic. A RoPE table a token: our ropes already run inside
  the q, KV and heads' back kernels, each angle made where it is used, so a
  table would save its sin and cos, not a dispatch. And the seam's mix cannot
  simply run beside the next projection in a concurrent encoder: the whole
  fused seam beside a 10.5 MB matvec took longer than the matvec it joined,
  and the concurrent encoder's barrier before each dispatch cost 0.5-1 us a
  dispatch against the serial encoder, 0.3-0.6 ms over a token's ~640
  dispatches on the M5 Ultra. Work meant to hide under a long dispatch goes
  inside it as extra threadgroups, in the serial encoder.
- **A seam's mix folded into the dispatch after it.** V4.1's attention seam's
  mix and Sinkhorn run inside q_b's dispatch and the FFN seam's inside the
  router and shared mid's (where the rank runs the shared expert), on that
  dispatch's own simdgroups, in the one-row step only (`ds41_seam_folds`;
  `DS4_METAL_V41_FUSE_OFF=seamfold` keeps them apart): +0.5-0.8% on the
  Studio alone (2026-10-26), the golden set equal fold on and off. What did
  not pay first (`--seam`, 2026-10-25): spreading the collapse over eight
  threadgroups with the last to arrive summing the partials was exact and no
  faster on the M5 Max (half the seam is latency, two dependent passes, and
  the hand-off costs what it saves); and the whole seam inside the q_a/kv
  dispatch would make each of its ~640 threadgroups read the four 80 KB
  streams, several times the weights and input each reads now. The fold's Sinkhorn behind a call boundary parted from the separate kernel's inline one in the app at layer 6 (index 8, 1.87429748e-06 against 1.87429782e-06 on the M5 Ultra, 2026-10-26), which three fixed test rounds had not seen; written inline, as the separate kernel and main's seam write it, and checked over 600 rounds drawn wide on both chips, it held.
- **A wait line set above the stall it has to catch.** On V4.1's MXFP4
  pipeline a 32K prompt's first 50 tokens took 1.7-2.6 s instead of ~1.04 in
  about one run in three (2026-10-25); the MacBook Pro's first decode step was
  one batch of 235-439 ms where others took ~11, and the long-wait line was
  set at one second, above most of the 0.2-1.5 s stalls. The line is on at
  150 ms by default (`DS4_METAL_WAIT_LOG_MS`), and it names every command
  buffer this process ran on the GPU between the wait's start and the
  buffer's start, by where it came from, or "nothing", which means another
  process held the GPU. Ruled out by reading before that: the overlap's
  guesses, the narrow copies, page-ins, free memory, the compressor and the
  Engram read.
- **A fusion gated on one machine's brand left the other M5s out.** Qwen3.8's
  one-token decode fusions, the T=1 Q8 qkv and gate pair and the
  hyper-connection combine-norm mixer, ran only on the M3 Ultra and the M5
  Ultra, so an M5 Max ran the qkv and gate gemvs apart on each of the 36 GDN
  layers. Both fusions are bit-exact, so the brand test was only a speed
  choice nobody had measured on the Max. On every M5 since 2026-10-31 (the
  shape and type checks in `qwen4_decode_trunk`;
  `DS4_METAL_DISABLE_QWEN4_M5_DECODE_FUSIONS=1` keeps the old choice), the
  MacBook Pro's Qwen3.8 alone prefilled 1,991 against 1,815 t/s (+9.7%) and
  decoded 47.91 against 44.06 (+8.7%) at 8K (A B B A), texts, 1,048 per-token
  scores and every layer hash equal. A family reads its own chip tests: a
  choice that changes no bits but was measured on one machine is measured on
  the others before it stays gated.
- **A kernel picked by the GPU's name.** The shared matmul gave an Ultra the
  staged tile at every row count and every other GPU the tile from 1,024 rows,
  a rule taken from one family's whole-model shapes on the two M5s. A tensor
  rank runs narrower shapes than the whole model, and the M5 Max's own timings
  at load put the staged tile first on all 43 shapes in its record (q8_0
  5120x1280: 658 against 762 us for the tile at 512 rows, 626 against 667 at
  2,048; 2026-11-09). The kernel is measured on each machine since
  (`ds4/core/ds4_core_tune.m`); a family reads the `ds4: kernel tune:` lines of
  every machine in its cluster, not a chip test.

- **A held round taken every cycle is not yet a measured gain, and one A B B A
  cannot say.** The core's held round (`ds4_spec_held_*`) commits the drafter
  without waiting and encodes the next verify while it runs, so the host's
  encode leaves the GPU's critical path. Qwen3.8's cycle took it nearly every
  time ("Qwen3.8 held rounds: 279 taken, 0 refused, dropped 5"), and all three
  families' rounds stayed exact (texts, per-token scores and logits digests),
  but none measured faster on the Studio alone, held on against off, A B B A
  (2026-11-01): Qwen3.8 101.72 against 104.57 t/s at 32K and 99.86 against
  102.19 at 8K, GLM-5.3 73.46 against 73.20 at 8K, V4.1 69.62 against 70.03.
  The same script with both arms identical read +3.6% at 8K and -2.4% at 32K,
  its two identical 8K arms 5% apart: the first arm runs cold and a 256-token
  decode moves a few percent from launch to launch. So all three are opt-in
  (`DS4_QWEN4_HELD_ROUND=1`, `DS4_GLM_HELD_ROUND=1`, `DS4_V41_HELD_ROUND=1`). A
  family that plugs into the held round, or any decode change worth less than
  ~5%, needs more than one A B B A (an A/A beside it, more arms or a longer
  decode) before it becomes the default, and a high take count is not that
  measurement.
- **Two kernel-test or timeline savings that did not add up end to end.** V4.1's wide router select in registers
  (the fused router dispatch 35.0 against 31.6 us a call on the M5 Ultra, the select alone 20.3 against 13.8) and
  its drafter projecting through the head only the rows it drafts from (0.34 ms a token on the 2026-10-31
  timeline) were exact, but V4.1 Q2 alone on the Studio with both on against both off, drafter on, decoded 73.15
  against 75.48 t/s at 8K greedy (-3.1%, standard error of the difference 1.5%) and 62.23 against 63.38 sampled
  (-1.8%, 2.1%), two rounds of A B B A with 512-token decodes (2026-11-01). Both are opt-in
  (`DS4_METAL_ROUTER_SORT_REGS=1`, `DS4_V41_DRAFT_HEAD_ROWS=1`); which of the two costs, or whether one gains, is
  not measured apart yet. A saving a kernel test or a timeline names is measured end to end, each switch on its
  own, before it becomes the default.
- **A sampled cycle that stepped its replacement (2026-10-31).** Exact
  sampling replaces the first draft not kept with a draw from the residual,
  and every family's sampled cycle then ran that token's own target step (a
  pipeline: through every stage) so the caller could sample after it, and
  chained the next drafts from the step. GLM-5.3 Flash's judged chain on the
  planner's pair, built that way, read +3.7% over the drafter off (53.92
  against 52.02 t/s): most cycles rejected a draft and paid a full step for
  it, and drafts chained from the bonus row's argmax were thrown away when the
  sampled bonus differed (21 plain steps in a request's 110). The replacement
  is now held for the caller's next draw and drafted from like a greedy
  cycle's argmax, and on one machine a missed bonus redrafts from the same row
  (2.3 ms, the trace's median) instead of a plain step: the pair, redrafting
  too, decoded sampled prose at 58.48 t/s against 45.68 with the drafter off,
  1-2 plain steps a request. A tensor world must not redraft: the server's
  block rule cuts a cycle's rows on the leader alone, the cap crosses to the
  workers before the cycle, and a cut over drafts made inside the cycle left
  the leader verifying fewer rows than its worker near a stop token; the
  world ended at a verify gate (2026-10-31). Whatever decides a cycle's rows
  is decided before the cycle crosses to the workers. A new family tells
  whether it pays the replacement's cost from its sampled trace: a cycle that
  ends with a target step after its verify is stepping its replacement.
- **A verify's rows cut in two for a kernel choice, not for their bits (2026-11-09).** Qwen3.8's three- and
  four-row verify ran its attention as sub-blocks of two (`qwen4_graph_attention_tail`), five dispatches a
  sub-block on selected rows. Nothing in the kernels needed the cut: each takes its row from the grid. The cut
  was there because three entries chose by row count: the block scores went to the matrix form above two rows
  (`ds4_gpu_core_indexer_block_scores_tensor`), the top-k dropped its tile prefilter above two
  (`ds4_gpu_core_indexer_topk_radix_tensor`), and the graph passed the decode's partials only to two rows, so
  three rows summed their softmax in one split. Under the verify's row cap the first two now keep the few-row
  kernels and the graph passes the partials for four rows, so three and four rows are one block; with partials
  for a window chunk's eight rows (2026-11-15) a window's five to eight rows are one block too, where the four-row
  buffer had kept them in pairs. A family that finds its verify split reads what chooses the kernel before it
  reads the kernel.
- **What Qwen3.8's verify and drafter kept apart, and why (2026-11-09).** The hyper-connection mix at three and
  four rows without the rows kernel (`qwen4_graph_hc_mix`, an `up` that is not F16, a GPU that is not an M5, or
  `DS4_QWEN4_HC_QUAD=0`) stays two dispatches of the pair kernel: the one exact one-dispatch form there is the
  one-row kernel over a grid of rows (`ds4_gpu_qwen4_hc_gate_mix_tensor` without `pair`), which reads the 10,240 x
  320 `up` once a row where the pair kernel holds a block for two rows, and the F16 rows kernels that would be
  one dispatch are the M5's default already; an M5 with an F16 `up` never takes the sub-loop, so nothing was measured and
  nothing changed. q does not join the k, v and indexer rows as a fifth output of `kernel_qwen4_multi_gemv`, nor
  through the linear layers' Q8_0 pair: the two walk a Q8_0 row in different lane maps, so either would move q's
  or k's bits; it joins as its own kernel's threadgroups in the same dispatch. The verify head's rows did not go
  to `ds4_gpu_rows_argmax_tensor`: its floor and its NaN handling are not the one-row argmax's
  ([SHARED_GPU_LAYER.md](SHARED_GPU_LAYER.md)). The one-row decode fusions stay off on a tensor rank
  (`qwen4_graph_decode_fusions`, and the mixer's and the folded out projection's own `tp_world < 2` tests in
  `qwen4_graph_forward_tokens_select`): with the attention and delta splits off no gate sits between the
  dispatches any of the three joins, so the code shows no reason of exactness, but the fusions were measured on
  one machine only, they are off wherever the MTP head is loaded unless `DS4_QWEN4_Q8_PAIR_MTP=1`, which is how a
  drafting rank runs, and with a split on the exchange sits between the out projection and the combine the folded
  projection would join. A rank's one-row fusions are a measurement on the pair first, not a flag flipped beside
  another change.
- **One threadgroup a row is a fixed cost a few rows do not repay (2026-11-09).** The core argmax over rows
  (`ds4_gpu_core_argmax_rows_tensor`: one dispatch, a threadgroup of 1,024 threads a row) was written to take
  Qwen3.8's verify head, two to four rows of 248,320 logits, off its loop of two dispatches a row. It was exact
  (no index differing at one to eight rows) and slower: in the kernel test on the M5 Max it took 38.6 / 38.0 /
  38.0 / 38.0 us a call at one to four rows against the loop's 14.7 / 19.9 / 25.1 / 29.9, and was ahead only at
  eight (39.3 against 52.6). A row's 1,024 threads each walk 243 logits behind their own loads, about 38 us
  whatever the rows beside it, where the one-row form spreads a row over 61 threadgroups and costs 14.7 us and
  about 5 a further row; the two cross near six rows. Qwen3.8's head keeps the loop, and the call and its switch
  were taken out; the kernel stays in the core for a head of more rows (GLM-5.3's takes it at four rows and
  more). A dispatch saved is priced against what the fused form's grid costs at the caller's own row counts
  before the loop goes.

### Tensor splits

- **A table read from disk a token at a time is a worker's disk.** V4.1's
  Engram (2 x 101.4 GB of its 366 GB file) and Qwen3.8's n-grams are rows of
  a table read by id a token at a time, and a tensor worker held its own copy:
  a worker's share did not fit the MacBook Pro's disk (2026-10-17). The rows
  cannot ride in a frame, because a worker chooses from its own prefix cache
  which tokens it prefills; with DS4_TP_TABLES_FROM_LEADER=1 the leader serves
  them by id on a side channel of the transport, through the core's one row
  reader (core/ds4_core_disk_rows.c, a family's hook `tp.disk_tables` naming
  its tables). It is a disk, not a speed: measured before the code, the
  pair's prefill waited no longer on its reads than the Studio alone did on
  its own (1.87 / 2.98 s against 3.08). A family with such a table tells by
  the table's size against its workers' disks, and plugs in its table, row
  width and decode; two families' readers of the same kind were one
  operation in two folders until they were moved into the core.
- **Every thread of a threadgroup reaches its barriers.** V4's indexed
  attention gave each simdgroup a head and returned early past the rank's
  last head, then called `threadgroup_barrier`: harmless while a rank held
  whole groups of eight heads, undefined once the dense table cut groups
  (2026-10-14). The cut had become the default on a speed A/B alone (51.30
  against 47.28 t/s); the long fixture then scored 0.34542 on the pair
  against the Studio alone's 0.32777, and a row dump put the fault at the
  first compressed-attention layer, the residual 15% off where the layers
  before agreed to 2e-4 (2026-10-13). Caught by the score, not the speed.
- **A masked slot's rows were never written.** With experts split by slot,
  a GLM-5.3 batch of 32 rows or more took the tiled expert-list path, whose
  lists hold no masked slot, so those rows kept whatever the buffer held: on
  a fresh launch zeros, after a long request that request's activations
  (2026-10-14). Its decode also had to mask the ids before its concurrent FFN
  encoder opened (2026-10-14). Caught only by running the prompts after a long
  request, not on a fresh launch.
- **A send's buffer belongs to the NIC until its completion.** On the mesh
  rank 0 added the partials in place into the buffer its RDMA sends were
  still reading; three GLM-5.3 ranks parted from each other at a different
  token each run (2026-10-14). A pair never adds on the host, so it never saw
  it: every change runs at three ranks as well. Caught by `--debug-hash`
  with `DS4_TP_HASH_TRACE`.
- **A worker's deferred logits.** Under the reduced vocabulary merge a
  worker's slice stayed marked deferred after a plain eval, and the next
  sync's read refused it: the worker loop ended on the second request
  without a word and the leader read "bad logits frame (type 0 bytes 0)"
  (2026-10-13). Caught by more than one request a launch, with the drafter off.
- **A worker maps what it never runs.** Two V4 ranks on the MacBook Pro each
  mapped the 5.6 GiB DSpark drafter only the leader runs, and decoded 0.93
  t/s; left off, 25.8 (2026-10-14).

- **A gate the GPU waits out is a gate the driver can kill.** The driver
  kills a command buffer whose GPU makes no progress for five seconds, so a
  tensor rank that parks its command buffer on a peer's release turns that
  peer's slowness into a dead run: at 394k tokens of context one did, with
  "waited 5221.7 ms on 'unlabelled' (command batch): GPU +3.4 .. +225.5 ms
  from the wait's start", then `kIOGPUCommandBufferCallbackErrorTimeout`,
  and the tensor world gone. V4.1's prefill chunk gate is the one gate whose
  peer work is seconds long, and it now commits its batch up to the kick and
  defers the block: the host waits on the release before the next commit of a
  buffer holding work encoded after the gate, not on the encode thread at the
  gate itself, so one segment of encoding overlaps the exchange. A per-layer
  gate keeps its in-buffer wait, where a peer's step is milliseconds. A spin
  on the GPU, the way decode's gates wait, was tried first and broke the
  tensor world instead:
  `TP gate exchange failed (layer 0 gate 1 seq 49)`, the world failed and
  the app failed over to one machine, on a run whose prefill encoded a
  chunk's gates ahead of the GPU. A family that adds a gate between passes
  waits on the CPU, not inside the command buffer.

- **A tensor gate after a projection that stages in half precision.** Muse
  Spark's first FFN gate sat after `ffn_latent_up`, at `n_embd` width as
  the plan drew it. The kernel test that runs a layer's FFN whole and as
  each rank of two and of three (`test_tp_ffn_partials`) agreed to 1e-7 on
  one row and disagreed by 3e-4 on a chunk's rows: on rows the dense
  projection stages its activations in half precision, and the sum of two
  ranks' products is not the product of the sum at that precision, so the
  pair's prefill could not be the single machine's bits. The gate moved
  before the projection, into the latent space (4,096 wide, half the
  bytes), and every rank then runs the same projection on the same input.
  The combine itself sums its terms as 64-bit integers at 2^-40 (the
  shared layer's exact combine, `kernel_core_moe_reduce_norm`): a sum of
  integers is the same in any order, so a rank's partial over its slots
  added to the other ranks' is the single machine's sum bit for bit, at
  any world, and the gates carry integer rows the transport adds as
  integers (`ds4_tp_set_payload_i64`). Float partials added up to 1e-7 of
  the whole and no closer, and that was enough to part a 32K prompt's
  text from the single machine's after 70 tokens. A family places its gate
  where the parts add exactly, and the test that says so compares bits,
  on tiles as well as rows (`test_tp_ffn_partials`).
- **A kernel choice keyed on the world size.** The shared Q8_0 one-row
  matvec walked a row's K with four simdgroups on one machine and at three
  ranks, and with two on a world of two (`ds4_gpu_make_q8_0_mv_dispatch`,
  from the first tensor build, never measured). The simdgroups split the
  walk, so their count is part of the arithmetic: Muse Spark's pair, exact
  in its combine, parted from the Studio alone by a few ulp from the first
  decoded token, and a dump of the attention's inputs put it at the k, v
  and gate projections (Q8_0) while the Q6_K q projection and the norm
  agreed (2026-10-19). The Qwen3.8 E2E had been running its single-host
  baseline at two to hide the same thing. The count is four at every
  world size now; a dispatch chooses by the model and the shape, never by
  how many machines run it. Caught by a per-operation dump of one row, not
  by the hash, which named the layer and nothing in it.
- **A gate's slot holds `n_embd` floats, and which gates carry integers
  is per gate.** Muse Spark's FFN gate carries the combine's `n_latent`
  int64 partials, which fit the slot exactly; its attention cut's ATTN gate
  carries the output projection's `n_embd` float partial, which an int64
  row would not. So the transport takes a mask of the one-row gates whose
  payload is integers (`ds4_tp_set_payload_i64`, bit per gate) and a
  chunk's big gate says so itself (`DS4_TP_BIG_SHAPE_I64` on its shape),
  rather than one flag for the world. A pair adds the ATTN partials on the
  GPU (`a + b` is `b + a`, so both ranks hold the same bits) and the mesh in
  rank order; a sum of two K-slices' float products is not the whole
  projection's bits (the kernel test puts it at 2e-5 relative on the wide
  shape), so the cut shipped opt-in and flipped on its score (2026-11-04),
  and `DS4_MUSE_TP_ATTN_SPLIT=0` keeps the single machine's bits.
- **A dense table whose only reader is an opt-in cut splits nothing.** The
  planner priced Muse Spark's two ranks and sent the MacBook Pro 37, 27 of
  the dense table's 64 rows (`ds4: dense shares: 37,27`), and the engine
  printed it; but the family's only reader of that table is the attention
  cut, which was off, so the dense work ran whole on every rank and the
  table moved nothing (2026-11-04). The balance lines said so: the MacBook
  Pro computed 31.87 us a row a layer against the Studio's 24.01 while
  holding 5 of 256 experts, and its decode token took 51.6 ms against the
  Studio's 36.4, longer than the Studio alone's whole token (38.5), because
  a token reads 16.1 GiB of dense tensors on every rank and the attention is
  11.5 of it. How a family tells: its per-row or per-token cost does not
  follow the table it was sent -- two runs at different tables whose
  `balance:` figures do not move. Fixed, the table cuts the attention's KV
  heads, and the MacBook Pro's repeated per-token work falls by the
  attention's share of the dense bytes.
- **A split's switch that set the family's flag and not the engine's.** Muse
  Spark's `DS4_MUSE_TP_VOCAB_SPLIT=1` set `g_muse_tp_vocab_split`, added
  "vocabulary by rows" to the splits line and printed each rank's rows of the
  head, and every rank went on computing the whole head: the engine slices a
  head only when `tp.vocab_reduced` is set (`ds4_session_tp_vocab_split_now`),
  which GLM-5.3, Qwen3.8 and V4 set in their bind and Muse Spark's did not,
  so the switch had never run (read 2026-11-09, no launch). Its bind sets it
  now, still only under the switch. Two more things stood behind the missing
  line. The family is the only one with both `tp.vocab_split` (V4's whole
  merge) and `tp.vocab_split_now` (GLM's and Qwen's slice), so a plain eval
  would have exchanged its tops twice, once for each; the engine exchanges
  once when the family's slice already has. And an eval that is not plain
  tells the workers to send whole slices while the leader's slice would have
  waited for tops, so the family slices on plain evals only, as its line had
  always said. A switch's log line is printed where the switch takes effect,
  not where it is parsed. What the default does was read with it and left
  alone: every rank computes all 202,048 rows of the head, a worker sends its
  share (`ds4_send_vocab_slice`) and rank 0 writes the workers' shares over
  its own (`ds4_tp_leader_recv_logits_ranges`), so a worker's rows outside
  its share and rank 0's rows inside the workers' shares are computed and
  never read. A rank's rows are the whole head's bits on that GPU, the same
  one-row kernel from a row offset (`make test-muse-kernels`, "head rows by
  rank"); the default changes after a measured run, not before.
- **A table the graph never read.** The planner sent V4.1's pair a dense
  table and the engine printed it (`ds4: dense shares: 35,29`), but V4.1's
  graph cut its heads as `DS4_N_HEAD / tp_world` at every site, so the table
  moved nothing and the MacBook Pro's attention side stayed the slow half:
  the gate profile showed the Studio waiting ~80 us a layer at the attention
  gate and the MacBook Pro 0.3 (2026-10-24). How a family tells: two runs at
  different tables whose `balance:` attention figures do not move, or one
  rank's wait at a gate near zero while the other's is tens of microseconds.
  Every dense split takes its range from `ds4_tp_dense_split` (or
  `ds4_tp_dense_split_every_rank` for a dimension every rank must hold a
  part of), at every site that reads it -- decode, the prefill batch, the
  multi-session views -- and a family whose cut is coarser than the table
  says its cut in the table's `attention_cut`, or the planner fits a
  fraction the engine never ran and its block choice is a guess. Fixed, the
  pair decoded +3.1%.
- **The family table's coherent gates left off.** V4.1 was the one family
  whose `ds4_family_ops` did not set `.tp.coherent_gates`, so its pair waited
  at every gate on a flag the CPU sees only when the buffer that wrote it has
  completed. The gate profile gives it away: both ranks waiting about the same
  at one gate (40-52 us at V4.1's FFN gate) means they wait for the exchange,
  not for each other. On: 36.47 -> 39.37 t/s on the pair (+8.0%), the texts
  the same (2026-10-24). A new family sets it, and `DS4_TP_COHERENT_GATES=0/1`
  is the A/B on an installed build.
- **A fused dispatch's kernel test checks the dispatch, not the buffers around it.** GLM-5.3 Flash's router, select
  and shared mid in one dispatch (2026-10-26) were exact against the three dispatches in their kernel test (48 calls,
  every output bit for bit), and wrong in the app: the fused dispatch wrote the shared mid into ffn_mid ahead of the
  routed step, which takes ffn_mid as its experts' scratch, so the shared down read the experts' mids (the per-layer
  hashes parted at layer 3's first decode row, the long fixture 2.80204 against 0.65561). A fusion that moves a
  value earlier must give it a buffer nothing between writes; the opt-in's first app run compares the per-layer
  hashes against the switch off before any timing is read.
- **A copy is an encoder switch; tally them before changing them.** Each ds4_gpu_tensor_copy closes the compute
  encoder, opens a blit encoder for one copy, and the next dispatch opens a compute encoder again. GLM-5.3 Flash's
  verify cycle made ~546 (3.0% of its GPU time in the encoder timeline, which counts only the copies);
  DS4_METAL_COPY_STATS=1 tallies them by size every 8,192, and the sizes name the code (98,304 bytes: the DFlash
  stash's q, k, v and gates at three rows, 4,537 of every 8,192; 4 MiB and 288 KiB: the speculative state's KDA
  layers). The core's ds4_gpu_tensor_copy4 makes four regions one compute dispatch in the open encoder (V4's prefix
  states, GLM-5.3's under DS4_METAL_GLM_STATE_COPY4). With the stash's and the state's copies grouped, a launch's
  blit copies went (DS4_METAL_COPY_STATS, as shipped, one 8K request of 256 tokens) from more than 40,960 (its fifth
  tally line; of the last 8,192, 4,517 the DFlash stash's 98,304-byte rows and 910 each of the 4 MiB and 288 KiB
  state copies) to fewer than 8,192 (no tally line), and GLM-5.3 Flash decoded 71.5 -> 72.7 t/s at 8K as shipped
  with the verify rows' 16-bit router beside it (2026-10-26).
- **A rows kernel has a register budget.** The core's Q8_0 rows matvec held every row's input slice beside every
  row's sums, and at seven and eight rows (56 and 64 floats a lane of inputs) the 4096 -> 8192 call took 107 and
  123 us on the M5 Max against 78 at six (2026-10-26); the shared gate/up pair, two sums a row, fell off from five rows (89, 107,
  140, 175 us at five to eight). Taking the rows in groups against each loaded block (the later groups read the
  weights again from cache) brought them to 89 and 102, and 83, 87, 98 and 116 -- about 13 us more a row, the
  increment the rows already cost at four to six (read as the arithmetic, not timed against a kernel known to be
  bound by it). Timed on both chips: the M5 Ultra
  gains at eight Q8_0 rows (-12%) and at five to eight of gate/up (-11 to -17%), nothing at seven. A family whose
  verify or session batch reaches five rows times its rows kernels at every row count on both chips: the cliff is
  where the inputs stop fitting, not a row count.
- **A kernel-test win is not a shipped path until a shipped call has its shape.** The Q8_0 rows kernel's table
  (`ds4_gpu_q8_rows_wins`) takes it only where the kernel test timed it 10% ahead: on the M5 Ultra, eight-row calls
  alone. GLM-5.3 Flash's drafting as shipped on the Studio never made one (its DFlash block is wider, its MTP
  chain shorter): a round's check on it found no "rows kernel" line in the engine at all (2026-11-01), and the
  check runs at `DS4_DFLASH_BLOCK=8`, where the drafter's fc runs eight rows. The MacBook Pro reached it in
  a tensor pair's eight-row attention output (16384 -> 4096). So a kernel chosen by shape is landed with the shapes
  the shipped paths actually make listed beside its table, and its app check runs a path that makes one; a family
  whose verify or batch never reaches the table gets the old kernel's bits by construction.
- **Under fast math, exact means the kernel test says so.** A regrouped Q6_K rows walk computed every (token, row)
  sum from the same expression in the same block order and still parted ~71% of its values from the one-row
  kernel (2026-10-26), at every row count and with one token a group: the compiler schedules an expression differently in
  another loop. The same regrouping of the Q8_0 walk came out exact. Neither was known before its test ran
  (--q8-tok-rows, --shared-q8-tok-rows, --q6-tok-rows, on both chips, each instance a compile of its own).
- **A verify row routes on decode's logits, or the verify is not decode-exact.** Qwen3.8's one-row decode read its
  router (BF16 values the file keeps as F32) from a 16-bit copy, the F32 matvec's bits; its 2-4 verify rows read the
  F32 table through the F32 matvec's ext kernel, whose sums parted from one row's in 80% of the logits (--qwen-
  router-rows, 2026-10-26), so the shipped MTP routed on logits plain decode never makes. A new family checks each projection of
  its verify rows against one row at a time, the router first: the rows' kernel is chosen by row count, and a
  matvec's ext form is not its one-row form.
- **Expert lists in the atomics' arrival order.** The shared list builder
  appended each expert's (token, slot) pairs with atomics, and the same
  routing gave a whole run one order and a rank's run of the same experts
  another; the tiles give a token its tile and column by its place in the
  list. The builder sorts each expert's list, so a token's place follows
  the routing alone and two runs of the same routing take the same tiles.

- **A gate stall looks idle to the GPU's power manager.** The per-layer gate
  stalls make tensor decode look idle to the power manager, which lowers the clocks. The keep-alive
  (`kernel_core_tp_keepalive`, a few threadgroups of FMAs on a side queue)
  holds them up. Where it costs:
  beside coherent gates, which already spin a kernel through every wait, the
  side queue takes part of a core from the work, and a kernel ends with its
  last threadgroup: the pair's leader at full share ran Qwen3.8's routed mid
  45.3 us and gdn_front 25.6 against the Studio alone's 36.3 and 16.0, and
  GLM-5.3's routed gate/up 76.8 against 66.6; with it off 36.4, 16.2 and 66.2,
  and the pair decoded GLM-5.3 3%, Qwen3.8 1 to 5% and V4 about 1.5% faster
  (2026-10-13). So with coherent gates it is off unless
  `DS4_TP_KEEPALIVE=1`. A rank sharing its GPU with another rank of its world
  runs none either: each side queue holds the GPU the other rank needs to
  reach the gate both wait at (two ranks on one machine, 32 tokens, texts
  equal: V4 DSpark with the Studio's two 23.64 t/s with it and 81.30 without;
  GLM-5.3 DFlash 13.64 and 40.36, with the MacBook Pro's two 8.96 and 19.78;
  Qwen3.8 MTP 16.52 and 56.08, and 12.40 and 44.23; 2026-10-14). It pauses
  while a verify block runs, where it was a pure parasite (~2.3 ms a 5-row
  block against the single-machine verify). Poll gates, not measured without
  it, keep it unless `DS4_TP_NO_KEEPALIVE=1`.
- **A worker's GPU kept up between commands, not inside them.** Under
  coherent gates a worker sat idle through each of the leader's proposes:
  DeepSeek V4's MacBook Pro worker 3.3 ms a verify block, after which the
  Studio waited 359-373 us at the block's first gate. The side-queue
  keep-alive cut that wait to 25-60 us but ran inside every block too, and the
  pair decoded 83.5 and 84.5 t/s against 92.1 and 90.5 (2026-10-14). The
  idle keep-alive runs only while the worker waits for a command and polls a
  system-coherent stop word every 256 iterations; the default since
  2026-10-14 (`DS4_TP_KEEPALIVE_IDLE=0` leaves it out): V4 DSpark 91.4 and 91.7 t/s
  without it against 93.2 and 93.2, the Studio's wait at a block's first gate
  460-471 us against 12-17; GLM-5.3 DFlash 80.5 and 80.7 against 81.6 and
  81.8, that wait 424 us against 2; Qwen3.8 MTP 102.6 and 102.7 against 103.5
  and 103.4; GLM-5.3 at three ranks 54.4 against 54.5; every text equal. It
  spins through the first five seconds of a wait only (`DS4_TP_KEEPALIVE_IDLE_MS`):
  unbounded it ran between requests too, and a loaded idle pair's worker drew
  30.0-32.8 W against 9.0-11.3 W without it (the MacBook Pro, 2026-11-09).
- **A pipeline stage needs a keep-alive too, sized by its submissions.**
  DeepSeek V4.1's pipeline on macOS 27 (2026-10-16) showed decode batches
  starting 450-760 ms late with the GPU idle before them
  (`DS4_METAL_CB_TIMES`), which the main queue's 1 KB tick did not cover and a
  spinning kernel on a queue of its own did: decode 8.6-11 t/s against 3-6.4.
  At 60k iterations the kernel was fast (0.8-3.9 ms) but the thread left
  663-675 ms gaps between submissions, the clock collapsed and decode fell to
  3-6.4 t/s; at 1.2M, the tensor worker's value, the submissions are back to
  back (gap 0.1 ms). With the keep-alive off, the second-long waits of 2026-10-19 ("A keep-alive belongs on the engine's own queue" above) went, but the steady rate fell from 31.8 to 18.0
  t/s; so it runs only while the process waits on the other stage, polling a
  system-coherent stop word (`DS4_PIPELINE_KEEPALIVE_IDLE=0` keeps the old
  cadence, `DS4_PIPELINE_KEEPALIVE=0` keeps it off). The same five-second bound
  ends it in a wait between requests.
- **Each gate mechanism, measured against the one before.** A gate's arrival
  reaches the CPU as a flag a GPU kernel writes into the slab
  (`kernel_core_tp_flag_set`, ordered against the partials by the buffer
  hazard on the shared slab), detected in ~1-3 us where polling the shared
  event's signaled value cost 10-20: +2.3 t/s on the pair (A/B 2026-07-06,
  byte-identical; `DS4_TP_EVENT_GATES` falls back). The poll gate on that flag
  is byte-identical to the event wait and ~20 us cheaper a gate on the M5 Max
  pair (2026-09-01: 46.6-47.2 against 43.6 t/s; `DS4_TP_DISABLE_POLL_GATES`
  restores the event wait). A poll gate's flag still reaches the CPU only once
  its command buffer completes, and the GPU sat in the poll kernel 42-45 us a
  gate (median, one M5 Max, a ~300 us memory-bound layer). Coherent gates
  (MLX's fast synch: the partial, its checksum and the flag written through
  system-coherent pointers behind a system-scope fence, the next buffer
  spinning on one system-coherent release word) took the same wait to
  12.5 us, and a Qwen3.8 pair over RDMA to 50.0 t/s against 47.2 (18 prompts
  each way). Their library is compiled apart, so one that does not compile
  leaves the poll gates in place. Each family opts in by measurement
  (`ds4_gpu_tp_prefer_coherent_gates`): Qwen3.8 50.0 against 47.2, 55.6
  against 51.6 interleaved (2026-10-10), 60.3 against 57.2 and MTP 92.9
  against 87.1 with the Studio leading (2026-10-11); GLM-5.3 with the KDA
  split one row 48.2 and 47.5 against 46.0 and 44.9, MTP 45.9 and 40.8
  against 43.3 and 40.6, DFlash 48.6 and 48.7 against 46.8 and 47.1, the text
  identical; DeepSeek V4 at the planner's 162,94 with DSpark, poll 50.31 and
  50.48 against coherent 52.82 and 52.61 (2026-10-12; a rerun 48.59 / 48.68
  against 46.30 / 46.40). That last A/B was one change: the coherent branch of
  `ds4_gpu_tp_gate_encode` then ignored V4's pre-published flag
  (`ds4_gpu_add_tensor_tp_flag`, the fold behind
  `ds4_gpu_tp_flag_fold_request`) and skipped its gate-time prefetch
  (`ds4_gpu_tp_encode_gate_prefetch`), so both arms ran with
  `DS4_TP_DISABLE_FLAG_FOLD=1 DS4_TP_DISABLE_GATE_PREFETCH=1` rather than
  change three things at once. The reason it paid: a poll release wrote 8192
  lines, 38-45 us a gate in the profile, and a coherent release writes one
  word. GLM-5.2 stays on poll gates until it is measured on them.
  `DS4_TP_DISABLE_POLL_GATES=1` turns the flag's arrival off with the poll
  path (both are read together where the gates are set up in
  `ds4/core/ds4_core_tp.m`): it once left the flag's arrival on without the
  poll path's payload checksum, the CPU read a partial before all of it was
  visible, and two ranks on one machine diverged within a token (the M5 Max,
  2026-10-07). A switch that restores an older gate restores every part of
  it.
- **What a coherent gate no longer needs.** Its command buffer need not end
  at every gate: ending at every fourth ran GLM-5.3 55.94 and 55.95 t/s
  against 55.39 and 55.20, Qwen3.8 93.68 and 93.90 against 92.00 and 93.47,
  DeepSeek V4 the same (54.45, 54.27 against 54.03, 54.56), A B B A, both arms
  warm, 2026-10-12 (`DS4_TP_COHERENT_FLUSH_EVERY=N`; every host read still
  commits first). Its publish in parts, one per 1,024 words of rows and
  sixteen at most, the default since 2026-10-14 (texts equal; DSpark 83.5 -> 88.3 t/s, GLM's DFlash
  77.5 -> 81.3, Qwen3.8's MTP 100.3 -> 101.9; `DS4_TP_PUBLISH_PARTS=0`). The
  next phase's weights prefetched ahead of the wait, as poll gates do, for a
  family that sets plans (V4: 53.08 and 53.34 t/s without, 54.49 and 54.61
  with, 2026-10-12; `DS4_TP_COHERENT_PREFETCH=0`). A rank's GPU has nothing
  to run between its publish and the peer's partial, so the gate spends that
  time touching what the rank reads next; the touch is sized to the gate
  kind's measured exchange and cut in plan order, so a plan lists its ranges
  in the order they are read. The verify-rows (batch) gate encodes the same
  prefetch on its combined entry points
  (`ds4_gpu_tp_batch_gate_encode_rows`, `ds4_gpu_tp_batch_gate_encode_role`
  with both roles): its exchange is longer than a one-row gate's and the rows
  read the same weights, and before 2026-11-09 it spun through it for every
  family. Its publish-now-wait-later entry points do not prefetch: work is
  already encoded between their two halves. Plans are registered by DeepSeek
  V4 (one-row, a world of two), and since 2026-11-09 by V4.1, GLM-5.3 Flash
  and Qwen3.8 on their one-row and verify-rows gates and by Muse Spark on its
  one-row gates (its rows take big gates, which carry no plan), on any world
  above one rank. The rules a plan follows: only gate kinds attention and
  FFN; only a gate that fires on that layer and path (a plan nobody consumes
  would be touched at a later gate of its kind); only ranges read straight
  from the model map, this rank's rows of a split weight and not the whole
  tensor; nothing the engine reads from a copy built at load (a router's
  16-bit or prepared copy, a narrow copy, V4.1's Engram projection), nothing
  of the routed experts (unknown before the router), no column slice (a
  rank's share of an output projection is not one range), and none when the
  weights stream from disk. A family builds its plan with
  `ds4_gate_prefetch_tensor` / `ds4_gate_prefetch_rows` and registers it with
  `ds4_gate_prefetch_set` (`core/ds4_core_rows.c`), at most eight ranges a
  gate; the first registration of a path prints one line
  (`DS4_TP_DISABLE_GATE_PREFETCH=1` turns every plan off).
- **Ranks sharing one GPU wait on events.** The flag, poll and coherent gates
  spin a kernel until the gate thread releases it, and a spinning kernel holds
  the GPU the other rank needs to reach the gate: three ranks on two Macs
  decoded V4 at 2.23 t/s on them (2026-10-13). An event wait pauses only the
  rest of its own buffer, and Apple says nothing of another process's buffers
  meanwhile (mtl-wait-event-between-passes); measured, two V4 ranks on the
  MacBook Pro's GPU stalled 0.6-7 s a token's buffer at these waits, 86 of
  them inside one buffer, where two on the Studio's waited 16 ms (2026-10-14).
  V4.1's launches at three ranks that decoded at 1 t/s with two of the ranks
  on the Studio (2026-11-09: each buffer of the second rank starting
  0.33-0.50 s after it was committed, three of five launches at 35 t/s on the
  same launch line) had the signature of something else: ranks whose
  residency sets are on their queues (DISTRIBUTED.md, two ranks on one Mac).
  `DS4_TP_EVENT_GATE_FLUSH=1` ends the buffer at the signal and opens the
  next at the wait.
- **A few rows cross at the flag gate, not the big gate.** The big gate hands
  a partial to the CPU through a shared event, which prefill chunks amortise
  and a two-row MTP verify does not: on a MacBook Pro worker the GPU reached
  each gate in about a millisecond and the swap went through 2-38 ms later, so
  a GLM-5.3 pair that decoded at 33 t/s fell to 1-2 t/s with MTP (2026-10-09). Up to
  `DS4_TP_BATCH_MAX_ROWS` rows ride the verify-block slots in the RDMA slab,
  decided from the row count alone so both ranks agree
  (`ds4_tp_rows_take_flag_gate`; Qwen3.8 the same rule;
  `DS4_TP_BIG_GATE_ROWS=1` sends every batch through the big gate). Batch
  gates are numbered apart from one-row gates, and each gate is read against
  its own kind's sequence: against the one-row counter a drafted run's lead
  read 0 whatever was encoded.
- **Balance each half of the layer, not the pass.** The attention and the FFN
  gates part every layer and each half costs its slower rank, so a split
  balanced on the pass's total can leave each half lopsided the opposite way:
  GLM-5.3 on the pair at 287,1, the MacBook Pro 117 us slower in attention and
  the Studio 266 us slower in FFN, the same 1,080 us a layer each
  (2026-10-11). The planner
  balances the halves from the time by gate kind. It prices a machine's
  experts with `ds4_gpu_measure_read_gbps` (0 when it cannot be measured).
- **A dense cut at the table's nearest block.** Each cut is taken at the
  block nearest the table's, from running sums every rank adds alike. It had
  been the block below: a table of 47,17 of 64 cut 64 heads in blocks of eight
  at 40 and 24, as 40,24 did, and GLM-5.3's pair prefilled at ~900 t/s on the
  47,17 side against ~1,140 on the 48,16 side (2026-10-14).
- **A cut head where the sampler reads every logit.** The reduced
  vocabulary merge serves greedy and a top-k within the candidates every rank
  sends. When the last sampler read every logit (top_k 0, logprobs), a cut
  head only made the leader wait for the tops and then fetch every slice
  anyway, 3 to 5% slower on the pair than not cutting (2026-10-11); the leader notes the
  sampler at each sample and sends `tp_vocab_whole` with the eval.
- **The control channel goes wherever the dial lands.** The gates pick their
  own link, but every decode token's eval frame rides the control channel. A
  leader given as one Wi-Fi address put a 6 ms round trip (p90 12 ms) before
  every token: a Qwen3.8 pair decoded 37.9 t/s, and 50 with only the address
  changed to the Thunderbolt bridge's (307 us, 2026-10-08). A host name alone resolves in
  the resolver's order, which is luck; the supervisor names the fastest cable
  first and the name last. The list is tried in order, a later address only
  when every earlier one is out of reach: a refusal means the leader is not
  listening yet, and trying the rest in the same pass made the moment it began
  listening a coin toss -- in about half the launches the name won, over the
  MacBook Pro's Wi-Fi, and the same DeepSeek V4 pair ran 52.7 t/s in one
  launch and 32.4 in the next, each steady through all its prompts
  (2026-10-12).
- **The bytes leave on the destination's cable, whatever the bind.** With
  several interfaces on a Thunderbolt address's network, the kernel resolves a
  link-local address by asking on every interface and keeps the host route
  where the owner answered; every packet leaves there (measured with the
  interfaces' byte counters: 3 MB bound to one port left on another). A socket
  held to another interface still connects but takes that interface's address
  as its own (2026-10-13: 15,466 bytes out of the cable's port and 738 out of
  the bound one), so a worker's link agreed a cable no cable joins and RDMA
  warm-up failed in every attempt. The route's answer (RTM_GET) names the port
  to dial from. Only a resolved entry names one: an entry still resolving
  carries the same host flags with a gateway link address of length 0
  (2026-10-13, an "(incomplete)" entry read length 0 where a resolved one read
  6, and one sat incomplete for a second between launches on the cable it is
  not on). An unresolved address is sent a datagram first and looked up again
  for up to 300 ms.
- **A machine that is gone sends nothing.** A machine that loses power,
  panics, sleeps or loses its cable sends no FIN and no RST, and a socket
  waiting on it waits on the kernel's own keepalive, two hours of quiet: a
  pipeline coordinator or a tensor worker sat that long. Every socket joining
  two machines of a run (`ds4_peer_socket.h`) probes after 5 s of quiet, every
  2 s, and drops after 3 unanswered (11 s), and a send nobody acknowledges is
  dropped after 10 s of retransmitting. The far kernel answers the probes, not
  its process, so a stage busy in a long prefill is never taken for dead.
- **What the transport measured before it was written.** A worker's side
  channel to the leader (rows of a disk-only table) is its own TCP socket, so
  nothing on it sits between a command and its ack. Its listener binds port 0;
  inet(4) and bind(2) are silent on that, so it was measured (2026-10-26): an
  ephemeral port on loopback and on the Thunderbolt bridge, and a connect from
  the other Mac returned in 0.93 ms before the listener called accept, its
  100,000 bytes read whole after (accept-pending-queue,
  listen-pending-queue), so a worker may dial before the leader serves. The
  prefill bulk rides 16 KiB messages (measured 2026-07-06); TN3205 allows up
  to the queue depth times 4 KiB and needs both ends posting the same frame
  count, so both take the smaller. Larger messages were measured again on the
  pair (2026-10-13, 8,192 rows): 256 KiB to 4 MiB moved 6-8% more than 16 KiB,
  on one cable and on two; the default stayed at 16 KiB until 2026-11-04
  (the next entry), and the size is the hello's switch (`DS4_TP_RDMA_BULK_MSG`). A window of larger messages is
  capped by the queue's 4 KiB frames: 40 messages of 256 KiB, 2,560 frames,
  were refused by `post_recv` with EAGAIN against the 1,024 frames granted.
  Registering the engine's own Metal buffers, so a big gate sends and receives
  with no staging copy, was written and dropped the same day: a probe
  registered up to 1 GiB in one call with nothing else registered, but with
  the link test's 28 MiB slab and 128 MiB of buffers already registered the
  provider refused its 160 MiB buffers ("Cannot allocate memory") on both
  Macs, and a real chunk's payload is that size (`test_tp_mtl_reg`). With the
  test's own payload work out of the timing the staging copies cost 8-10% of
  a transfer, so the slab's staged path is the one path;
  `DS4_TP_BIG_GATE_NO_COPY=1` prices the link alone, its bytes garbage. A
  link test counts only the exchange: filling, clearing and checking 160 MiB a
  round was 40% of the measured time and had been read as the transport's
  (2026-10-13).
- **A window's cost was the receives it posted, not its copies.** GLM-5.3
  Flash's pair moved its 57 MB reduce gates at 4.8-6.0 GB/s a direction on
  two cables, and at 32K the Studio's gate thread spent 6.4 s transferring.
  Timing each window's phases (`DS4_TP_BIG_GATE_DEBUG=2`, 2026-11-04) put the
  wire at 2.97 s (14.8 GiB/s a direction) and 2.35 s in the copy-in phase,
  which held both the staging memcpy (1.1 s) and posting the window's 16 KiB
  receives, 256 a cable in calls of 64 (1.37 s). In 256 KiB messages the
  posting took 0.14 s and the transfer 5.3 s; on queues of 4,095 frames
  (TN3205's most; they had been 1,024) a window fills its staging, 5.75 MiB a
  cable for GLM-5.3 Flash, so its 32K prefill took 4,230 windows instead of
  5,760. Through the app (pinned pairs, alternated, the first arm after a
  model change set aside): Qwen3.8 8K 4,566 / 4,544 against 4,443 / 4,452
  t/s and 32K 4,493 / 4,479 against 4,368 / 4,356; GLM-5.3 Flash and V4.1
  inside the spread, their transfers already under the other half's or the
  peer's compute. The mesh hello now carries the message size too, each link
  taking the smaller of its two ranks'; mesh links had used 16 KiB. What did
  not pay: copying a window's staging on every core (libdispatch's
  `dispatch_apply_f` in 1 MiB parts) shortened the copies a little and slowed
  every family's prefill, GLM-5.3 Flash 32K 2,046 / 1,980 against 2,102 /
  2,082 t/s, V4.1 8K 2,176 / 2,600 against 2,647 / 2,658 and Qwen3.8 8K 3,716
  against 4,465: copies on more cores share the GPU's memory bandwidth. A
  family whose gates are large reads its own window phases before it takes
  any transfer change.
- **A gate's partial is one message a direction.** A one-row gate's
  20,480-byte partial (V4.1's 5,120 floats) rode as two messages, 16,384 and
  4,096 bytes, and a verify gate's rows as two messages a row, every one a
  signaled work request with its own completion. On the pair (DeepSeek V4.1
  Q2, 2026-11-09 14:24-14:25) the verify-rows gates read `ds4: TP batch
  gates: 11200, arrival wait 281.5 us, exchange 49.2 us` on the leader and
  `exchange 36.7 us` on the worker, with `ds4-tp: tcp profile: block gate
  post recv: avg 4.7 us`, `post send: avg 4.0 us` and `peer wait: avg 40.3
  us` on the leader (2.2, 1.9 and 32.5 on the worker): 80 such gates a pass,
  3.1-4.0 ms of a 31.6 ms drafted step, the GPU idle in its wait kernel. The
  one-row gates of the same launch read `ds4: TP gates 2034: avg gpu-wait
  207.2 us, exchange 25.6 us` (24.0 on the worker). Both ranks waited 32-40
  us after posting though neither was late on average, and the wait grew
  with the row count: it was the messages. TN3205 sizes a queue in 4 KiB
  frames and lets a depth of up to 4,095 be asked for, and the prefill bulk has ridden
  256 KiB messages since 2026-11-04 (the entry above). So each link agrees a
  gate message size in the hello as it agrees the bulk's
  (`DS4_TP_RDMA_GATE_MSG`, 256 KiB, the smaller of the link's two ranks';
  16,384 for a rank that names none; protocol 60, each mesh link its own), a
  one-row partial that fits is one message, and a verify window whose gates
  each carry a slot's whole rows sends the slot as one. The rule that keeps
  it exact: both ends cut a gate from values they hold alike before either
  sends -- the agreed size, the vector's bytes, the window's rows, and the
  form its caller states where the block begins (`ds4_tp_batch_block_begin`:
  `DS4_TP_BLOCK_WHOLE_ROWS` or `DS4_TP_BLOCK_ROW_RANGES`), never a guess at
  the first gate -- the window's barrier compares the messages a gate rides
  in, and a rank posts the receive for slot k+1 before it sends slot k,
  because an unreliable-connection queue pair drops a message that finds no
  receive and says nothing. A window whose gates come in row ranges
  (DeepSeek V4's halves) keeps a message a row chunk, and a range gate in a
  window armed for whole rows is refused. A message takes ceil(bytes / 4096)
  of the queue's frames, which the window's depth checks count; 256 KiB is
  the 64 frames of the smallest queue the engine asks for. A family that
  arms a verify window states its gates' form there.
  `DS4_TP_RDMA_GATE_MSG=16384` restores the chunks. The bytes that cross are
  the same bytes in the same slab positions.
- **A sum over W partials is tested where a rank's own partial is neither
  first nor second.** Qwen3.8's rows split summed a rank's partials into its
  own from the second partial on (`qwen4_graph_rows_sum_own`), so a rank with
  two ranks below it added theirs on top of its own and then the result to
  itself: rank 2 kept 2(p0 + p1) and lost its own. On a pair the own partial
  is always first or second, so the pair never showed it. Through the app at
  three ranks on two Macs (2026-10-13) the Qwen long fixture's cases of more
  than one chunk scored 0.163-0.271 nats a token against the pair's
  0.136-0.188, while its one-chunk cases (which take the whole path) matched.
  With the sum kept in the first rank's receive region until the own
  partial's turn, the three ranks scored 0.12487 against the pair's 0.12532
  and the Studio alone's 0.12533. This is the fault the N = 3 rule is for.
- **Above a world of two a gate's sum reaches the stream through a compute
  dispatch, never a blit.** Above world 2 a rank takes a gate's reduced
  vector by copying it out of its slot (`ds4_tp_slot_copy`), and nothing
  orders a blit after a flag gate's wait kernel. The first tensor world
  across three machines (2026-10-11: GLM-5.3 Flash Q2 on the Studio, the
  MacBook Pro and the Mac mini over TCP) parted at the first decoded token in
  every run, the leader's hash the same each time and rank 1's different each
  time; layer dumps put the fault at layer 3's attention output, the first
  gate a decoded token crosses, where rank 1 had taken all zeros for the sum.
  Every world of three on one machine had passed, because ranks that share a
  GPU get event gates, which order the whole command buffer, and the pair
  never copied at all (it adds its two slots in a compute kernel). So every
  gate-slot copy in every family is a compute dispatch in the open batch, and
  a family whose gate sums take a copy above two ranks checks that the copy
  is ordered after the wait.
- **An offset already shifted to its peer's region, shifted again.**
  `tp_slab_layout` shifts a link container's `batch_in_off` to its peer's
  region, as it shifts `in_off`, and `ds4_tp_slab_batch_in_offset` then added
  the peer's region a second time, so a container posted its verify-block
  receives one region past its own: past the slab, for the leader's second
  link. The pair's one link has region 0, and the decode path addresses
  `in_off` directly, so neither showed it. The first three-rank transport run
  (2026-10-13: rank 0 on the Studio, ranks 1 and 2 on the MacBook Pro) passed
  all 160 decode gates and failed at the first verify-block gate: the leader's
  sum lacked rank 2's rows, and with the per-link wait instrumented the
  leader died by SIGSEGV reading rank 2's region. Only a world of three or
  more reaches it, which is why every gate kind runs at N = 3.
- **No kernel spins on a grid-wide barrier.** On 2026-10-11 DeepSeek V4's two
  ranks on the pair (the M5 Max and the M5 Ultra) parted at seq 20 with
  `--debug-hash 1`, with the same hashes on a throttled Studio and on a
  healthy one. A graph dump at position 36, which synchronises the GPU there,
  made the ranks agree through all 32 tokens, and a dump at position 19 moved
  the parting to 37: when making the GPUs wait decides whether ranks part, it
  is a race, not arithmetic. The bisect turned off one gate feature at a time
  (`DS4_TP_DISABLE_FLAG_FOLD=1`, `DS4_TP_DISABLE_GATE_PREFETCH=1`, coherent
  gates, the keep-alive, `DS4_TP_EVENT_GATES=1`, TCP, the HC-expand producer
  fusion), each parting carrying the same two hash values in every run that
  parted there, and only the fusion off removed it without changing what
  shares the GPU. That fusion,
  `kernel_core_hc_expand4_rms_norm_mix_f16_cluster2_pre_norm`, was on only at
  world 2: its six threadgroups met at a grid-wide spin barrier after each
  wrote part of the expanded residual and before all of them read it, and
  nothing in Metal makes six threadgroups resident at once. The expand runs
  in its own dispatch now, as on one machine; it cost 0.6% on the pair (fused
  52.15 / 52.11 t/s, fixed 51.93 / 51.75, A B B A), and the faster figure
  came from ranks that disagreed. `DS4_METAL_HC_EXPAND_PRODUCER_FUSE=1`
  brings the fused kernel back for measuring only. A fix for a race passes
  three clean runs on the pair, not one, because a fix that only moves the
  race passes three and parts on the fourth; and a feature switched off is
  not the fix.
- **A family that maps only its own expert share binds only that share.**
  The model is one mmap of the whole file, so a kernel that binds every
  expert still runs when it reads one this rank does not own: the expert's
  pages fault in from the SSD and nothing reports an error, while the
  worker's memory climbs past its share, decode stalls on the disk and a
  smaller machine comes under memory pressure. The expert kernels bind the
  window `[expert_first, expert_first + count)` and subtract `expert_first`
  from each expert id (`tp.own_shard`). The shard is the family's own
  resident span set minus the other ranks' experts, not another family's
  span set (`weights_model_map_sharded_spans`): for Qwen3.8 the disk-only
  n-gram table stays out, so admission does not refuse every machine, and
  the predictor layer's experts are sharded like the trunk's, so a draft step
  does not fault them in later. A deferred worker warms its shard only after
  the hello has told it its rank; warmed first, it warms rank 0's experts and
  then faults in its own. Mapped by its share, each of two Qwen3.8 ranks on the M5 Max held `mapping 148
  spans, 38.03 GiB of 69.73 GiB` (2026-10-07), so two ranks fit on one 128 GB machine.
- **Every rank is given the expert share table up front.** A worker maps its
  experts when it opens, before any hello exists, so the table
  (`DS4_TP_EXPERT_SHARES`) cannot come from the hello; the first design had
  the leader assign the ranges there, and it was corrected on 2026-10-08.
  Each rank checks the table at open (one count per rank, none zero, summing
  to the expert count), and the hello refuses a pair whose tables differ and
  names both (`expert shares differ (this side 171,341, peer 256,256)`). The
  residual hash cannot catch a mismatch: both ranks add the same wrong
  partials and carry the same wrong residual. For the same reason a rank
  refuses to bind its graph when the share it mapped belongs to another rank
  or world than the hello assigned (`Qwen3.8 mapped the experts of rank %u of
  %u but was assigned rank %u of %u`, `qwen4_graph_tp_bind`). Uneven counts
  are tested with odd shares (171 / 341), because a count that is not
  experts / world has to reach every MoE wrapper, the mapping, the owner mask
  and the bind through one range function (`qwen4_tp_expert_range`).
- **A rank that holds almost no experts should not be sent every row.** Qwen3.8's prompt
  rows ran their experts by decode's table, where the planner leaves the MacBook Pro 11 of
  512, and every layer still sent it all 5,120 of the Studio's rows (52 MB) and brought 52 MB
  of partials back, most of them zero at top-10 of 512; the Studio waited 8.3 ms a layer in
  the partial gate's handshake for them (2026-11-03, the gates 38% of an 8K prompt warm). The
  pair's gates-released timeline had said the opposite (the Studio the late rank), because a
  released gate leaves out what the transfer costs; moving rows to the MacBook Pro on its word
  was 4.5-9.6% slower. With the prefill experts all on the Studio (`512,0`) the pair prefilled
  16-19% faster at decode tables of 2%, 13% and 25% for the MacBook Pro, the long fixture
  the same. A family whose rows cross to every expert-holding rank reads each gate's bytes
  and handshake wait (`DS4_TP_BIG_GATE_DEBUG`) against the experts the receiving rank holds
  before it trusts a released timeline about who is late.
- **A rank's host work between layers idles its GPU when every layer ends in a wait.**
  V4.1's rows form commits each layer and waits for it, and it read layer 1's and layer 14's
  Engram rows on the host between layers: 139 and 137 ms for the Studio's 4,929 rows of a
  6,633-token prompt, 276 of the 290 ms its GPU sat idle between layers
  (`DS4_METAL_CB_TIMES=1`: a buffer's commit-to-done against the gap to the next, 2026-11-03).
  The same thread one machine's sweep reads them on, started at the prefill's start (layer 14's
  table from layer 2), took the gap to 17 ms and the prefill from 3.315 to 3.028 s, the
  per-layer hashes unchanged. A family whose tensor prefill ends layers in waits reads that gap
  first. Running V4.1's router and routed experts per rank's rows, so a peer's partials leave
  while the rank's own rows still run, took the same prompt to 2.72 s; its first runs changed
  the first layer's bits because of a race, not the order (next lesson), and with the race
  gone it is exact and V4.1's default.
- **A chunk's first table read still ran alone.** With layer 14's table read under layers 2-13,
  V4.1's rows form still started layer 1's table-0 read just before layer 0, so both GPUs idled
  while it ran: a Metal System Trace of the Q2 pair (2026-11-08) gave the Studio 656 ms from
  layer 0's last gate to layer 1's first at 8K and 493-581 ms at each chunk of a 32K prompt, the
  MacBook Pro ~212 ms (it reads fewer rows). One machine's sweep never paid it: it reads the next
  chunk's rows during the current one. The rows form now starts the next chunk's table-0 read at
  layer 15, before a chunk that stops at layer 20 ends, and the next chunk takes its rank's rows
  from it (`DS4_METAL_DISABLE_V41_ENGRAM_CARRY=1` reads them in the chunk again). The engine's
  line `table 0's N Engram rows carried from the chunk before, X ms waited at layer 1` gave the
  Studio 255-356 ms where the same chunks waited 471-499 ms reading in the chunk, and the pair's
  32K prefill went from 2,302 / 2,361 to 2,478 / 2,638 t/s (prose / code, the table uncached,
  the same texts; 2026-11-09). A family with a disk table reads that line at each chunk's start.
- **What a peer sends while the GPU still works lands in memory no stage aliases.** V4.1's
  rows form received a peer's partials into a view of `batch.q`, and the routed experts'
  scratch is an alias of `batch.q` at offset 0. One pass sent the partials only after every
  expert had run, so nothing collided; routing each peer's rows as they arrive sent them while
  the rank's own rows' experts still wrote the scratch, and two requests of one prompt on one
  launch gave different layer-0 outputs on both ranks (per-layer hashes, 2026-11-03). Given a
  buffer of their own, as Qwen3.8's `bounce_in` already was, the partials gave the same bits
  as one pass at every layer (2026-11-04). A family that overlaps an exchange with compute
  runs the same prompt twice on one launch and compares every layer's hash before it reads
  a changed bit as a changed order.
- **A tensor prefill that splits per-row work must also reach long prompts, and the decoder
  suffix runs once.** V4.1's rows form ran only on a prompt of one chunk; a 32K prompt went as one
  wide pass and ran by heads, where every rank computed about one machine's whole prefill (the
  Studio 11.76 s, the MacBook Pro 12.64, the Studio alone 11.68 for all of it) and then 3.46 s of
  transfers (DS4_TP_BIG_GATE_DEBUG=2, 2026-11-03): 0.67x of one machine. Cut into passes of one
  chunk, each pass still ran its decoder suffix (layers 20-39 over the rows the later layers
  read), 2.84 of the Studio's 12.55 s over five passes; stopping each pass but the last after
  layer 20's publish, as one machine's encoder-only pass does, took 32K from 15.4 to 12.5-13.8 s
  with the same text. A family reads each rank's compute, waits and transfers per gate on a long
  prompt before it trusts an 8K figure; the rows form's +25% at 8K was +4% at 32K until the suffix
  ran once. And a family's prefill must switch the GPU layer to the prefill expert table
  (`ds4_gpu_tp_set_expert_phase`) wherever its exchange is told a rank's prefill share: V4.1's never
  did, so at `384,0` the MacBook Pro ran no experts while the Studio owned only decode's 0-272, and a
  third of every token's routed experts counted nowhere, looking fast on the Benchmark.
- **A cap that sizes one form's chunks is not another form's reach.** V4.1's
  by-rank prefill decided whether a pass ran by rank against the agreed encoder
  chunk, 4,096 rows below 16,384, a cap the heads form's chunks and gates need.
  On the pinned pair at the 40,24 prefill dense table a 4,096-row pass leaves
  the tail rank 2,560 rows, under the 3,438 it must hold for the decoder suffix
  and 1,024 rows, so no pass qualified and every prompt ran by heads: the
  pair's V4.1 prefill read about 0.5x of one machine at 8K and 32K (2026-11-06
  to 11-08). Decided by a cap of its own, the graph's prefill cap (8,192 rows at
  a long context, `DS41_PREFILL_CAP`) agreed across the ranks as the chunk is,
  the same passes ran by rank and read 2,301 / 2,336 t/s at 8K and 2,128 / 2,319
  at 32K against the heads form's 1,318 / 1,393 and 1,253 / 1,381 (1.75x /
  1.68x and 1.70x / 1.68x, the arms alternating with the default in a matched
  machine state, 2026-11-08). The restore arm set the encoder chunk to 8,192 on
  both ranks; 8,192-row chunks were measured slower on one machine and rejected,
  so the decision moved to the cap of its own and the heads form's chunk stayed
  as it was. A family's form that computes per row decides against the rows its
  own buffers and arithmetic hold, agreed across the ranks; a cap another
  form's chunks need says nothing about it.
- **A kernel that takes only whole tiles drops the tail rank to the slow path.** A
  family's prefill that splits rows by rank gives one rank the remainder of the prompt,
  and a tensor-unit kernel that runs only a multiple of its tile sends that rank's whole
  call to the SIMD fallback. V4.1's attention output ran its low projection on the
  tensor units for a multiple of 64 rows alone: the Studio's 4,929 rows of a 6,593-token
  prompt took kernel_mul_mm_id_q8_0_f32 on every layer, 11.96 ms (2.43 us a row), where
  one machine's 4,096-row chunk took the tensor kernel in 2.94 ms (0.72 us a row), and
  the MacBook Pro's 1,664 rows (26 x 64) took it too (encoder timelines, pinned pair,
  2026-11-03). Padding the call to the tile when its buffers hold the padded count, as
  the Q4_K path already did, took the pair's 8K prefill from 2,290 to 2,459 t/s. A
  family whose rows split leaves a remainder reads each kernel's grid on the tail rank
  in the encoder timeline against one machine's for the same op.
- **A continuation one machine generated favours that machine.** The long fixtures cut
  from the repository's documents first carried the Studio alone's greedy 128 tokens,
  and on them the pair read 2.8% worse than one machine and a neutral kernel change on
  one machine read 2.4% worse (8.7 standard errors) while the same change on the pair
  read -0.09%: any numerics but the generator's lower its own argmax tokens. On the
  documents' own next text after the same prompts (78 cases, 12,342 tokens) the pair
  read +0.05% against one machine and the change -0.07% alone and -0.14% on the pair,
  each inside two standard errors (2026-11-04). A comparison that includes the machine
  that generated the continuation scores text no arm generated.
- **A rows-form exchange's largest transfer is the partials, and they cross as bf16.** With both
  ranks' compute balanced, about a third of each rank's V4.1 prefill on the pinned pair was the
  expert exchange's waits and transfers, and the MacBook Pro's f32 partials for the Studio's rows
  were 3.29 of the 5.55 GB an 8K prompt moved (gate traces, 2026-11-04). Rounded to bf16 and sent
  as their high halves, widened before the sum the layer rounds to bf16 anyway, the transfer took a
  third less (516 to 344 ms at 8K, 1,888 to 1,297 at 32K), prefill rose 2-3.6% (three alternated
  runs a length), and the documents' own text scored +0.03% (paired SE 0.09%). What did not pay:
  a second cable made a transfer 1.45x faster, not 2x; the staging copies were a fifth of a
  transfer (`DS4_TP_BIG_GATE_NO_COPY=1`); releasing a gather's GPU as soon as the peer's rows had landed,
  while the rank's own rows still went out (exact, the same hashes on both ranks), moved 8K +1.9% and 32K
  -0.7% over four alternated runs a length, inside the spread: the Studio's inbound ended before its
  exchange by 87 ms summed over an 8K prefill, and released early it only waits longer at the partials
  for the MacBook Pro's experts over its rows (2026-11-04); running a layer's attention kernel and exchange in two
  halves took the Studio's wait away and cost it 18-21% more compute; giving the MacBook Pro fewer
  or more prefill experts and rows moved nothing outside the noise; and running every expert on
  each rank's own rows, which would need no exchange, does not fit V4.1 Q2 on a 128 GB Mac (164 GiB
  against a 120 GiB budget). A family reads its own gate trace (compute, wait and transfer per gate
  on each rank) before it moves a share.
- **The routed experts are a small part of a layer every rank otherwise runs
  whole.** On the M5 Max + M5 Ultra pair over RDMA (Qwen3.8 Q4, 2026-10-08),
  moving the expert shares from 256 / 256 to 172 / 340 raised decode only from
  49.2 to 51.3 t/s: taking a third of the M5 Max's routed experts saved 17-20
  us of its ~330 us layer, since at top-10 of 512 a rank computes about five
  experts a token at even shares. The rest (attention, the delta net, the
  shared expert, the router) ran whole on every rank. Profiled again on the
  pair (2026-10-14, one token a step): the planner's 500,12 ran 67.2 t/s, the
  attention split (`DS4_QWEN4_TP_ATTN_SPLIT`, 60 gates) 65.0 and the delta
  split (`DS4_QWEN4_TP_DELTA_SPLIT`, 84 gates) 62.2, each split's gates
  costing more than its bytes saved; and with MTP, moving the experts toward
  the MacBook Pro only made the verify-block waits cross over (486,26: the
  MacBook Pro waited 14.8 us a gate and the Studio 7.2; 426,86: the Studio
  23.2 and the MacBook Pro 5.8) while the speed stayed at 105-107 t/s. At
  511,1 the leader was the Studio alone plus the tensor work (owner masks,
  publishes, adds and copies, the HC combines twice: 2,538 calls against
  1,318). A family whose pair is unbalanced reads how much of its layer the
  routed experts are before tuning the table (`DS4_TP_EXPERT_SHARES`,
  `DS4_TP_DENSE_SHARES`).
- **A verify block's batch gates cost in the gate, not the model.** They were
  what had kept drafting off under tensor runs. Each batch gate opened with a
  TCP header round trip before its RDMA bulk, about 100 us on the pair, 48
  times a verify; the verify now arms an RDMA verify window first
  (`ds4_tp_batch_block_begin(tp, rows, slots, n_slots, rows_form)` over the gate slots `ds4_tp_window_slots(first, n, ...)` names, one gate a layer in layer order), and the exchange fell to 11.5 us (`DS4_TP_DISABLE_VERIFY_WINDOW` goes back to a header per gate). The slots name the block's layers, so a family whose verify begins after leading dense layers arms it too (GLM's `glm_tp_verify_window_begin`). And the batch gate had released
  the GPU through a shared event while the decode gates used the coherent
  release; it now publishes the rows, their checksum and the flag through
  system-coherent pointers and releases on a word of its own
  (`DS4_TP_COHERENT_BATCH_WORD`). Batch gates count on their own sequence and
  the wait kernel releases on word >= value, so batch and decode gates cannot
  share a word. On the M5 Max + M5 Ultra pair over RDMA (2026-10-10) Qwen3.8
  MTP went from 77.2 and 80.0 t/s to 96.6 and 99.0, and GLM-5.3 Flash Q2
  DFlash from 28.7 to 31.2 (medians); 7 of Qwen3.8's 8 replies were byte-identical to one machine's, the eighth parting at the split's sum order.
- **The FFN gates' two-sided wait is the routing, and a static expert table
  cannot remove it.** Each token routes a few experts (V4 6 of 256, GLM-5.3
  8), and how many a rank owns changes token by token and layer by layer, so
  a different rank is late at each FFN gate and both wait on average whatever
  the split: about 1.1-1.3 ms a V4 DSpark block (the Studio 25.3 us a gate,
  the MacBook Pro 35.3) and about 1.4 ms a GLM-5.3 DFlash block (the pair,
  2026-10-14). Pinning V4's experts at 255,1 only made the wait one-sided (the
  MacBook Pro 191 us a gate), and both FFN gates carry n_embd floats a row,
  so it is not their bytes. Where every machine can hold every expert, a
  row's experts can be split by slot instead (`DS4_TP_EXPERT_SLOTS`): each
  rank takes a fixed count of each row's slots, so every FFN gate carries the
  same work every row and a row's sum is grouped the same in a block as in its
  one-token decode; DSpark's texts by slot equalled one token a step's, on
  the pair and at three ranks. V4 at 4,2 decoded 94.6 / 94.7 t/s against 92.8
  / 93.1 by id, its FFN waits 4.7 and 17.9 us against 25.7 and 34.8; GLM-5.3
  at 5,3 gained nothing, since slots move in eighths and 5,3 handed the
  MacBook Pro 37.5% of each row's experts against 34.7% by id, turning the
  waits one-sided the other way; and at three ranks with two sharing the
  Studio's GPU an even slot table cost (V4 59.5 t/s by id against 54.3 by
  slot 2,2,2; GLM-5.3 55.4 against 50.5). The slot counts must come from each
  rank's measured speed, as the expert shares do, so the switch stays opt-in.
- **A gate between a matvec and its epilogue costs the epilogue's fusion.**
  One machine folds an epilogue into the matvec that feeds it: V4's q8_0
  matvec with the HC expand and the next RMS norm in one kernel
  (`kernel_core_q8_hc_expand4_...`), the compressor store in its matvec, the
  shared expert inside the routed experts' kernel. On a tensor rank the gate
  that sums the partials sits between the matvec and that epilogue, so the
  rank runs them apart: under the encoder timeline (2026-10-14, 64 tokens
  with DSpark) the pair's leader ran 809 ms of kernel work, waits left out,
  against the Studio alone's 702 while holding 64% of the experts and heads,
  its q8_0 matvecs 140.5 ms in 5,237 calls against 69.1 in 2,461. Qwen3.8
  loses the same way: one machine folds its output projection into the
  residual's combine (`kernel_qwen4_mv_q8_0_hc_combine`), where a rank takes
  the partials across the gate first and then runs `kernel_qwen4_hc_combine`.
  When a new family's pair trails one machine with its compute balanced, the
  one-machine fusions its gates break are the first place to look.
- **A recurrence cut by rows runs rank after rank.** A linear-attention
  layer's state runs along the rows, so in a prompt cut by rows each rank
  after the first waits for the state the rank before ends on, and a step of
  the recurrence is latency-bound, so the faster GPU does not shorten the
  chain. GLM-5.3's rows form prefilled 8K at 2,101 / 2,113 t/s against its
  halves' 2,385 / 2,333 (2026-11-09, the pair at 47,17): the Metal System
  Trace showed the MacBook Pro idle 30-40 ms before every KDA layer's
  recurrence while the Studio ran its 5,888 rows' projections, convolution and
  recurrence and then its output projection before it sent the state.
  Sending the state right after the recurrence (`ds4_rows_chain_send`, the
  output projection reads neither state) gave 2,231 / 2,207 with the same
  text, still 5-7% behind the halves, since the chain itself stays: a cut by
  heads runs every head's chain at once. Both ranks also waited about 9 ms a
  layer at the mix gate, which carries each rank's rows to the other's
  experts. Qwen3.8's delta net has the same
  shape and its early send moved nothing past run-to-run spread (4,699 /
  4,447 against 4,685 / 4,412). Qwen3.8 keeps its rows form all the same: its
  rows prefilled 4,532-4,694 t/s against its halves' 1,951-2,786 at 8K and 32K
  (2026-11-09, the pair pinned 476,36 / 46,18 / 512,0), its per-row work
  outweighing the chain. A family with a
  recurrent layer measures both forms before it picks one; the rows line's
  hand-off waits say how long the chain held each rank.
- **A prompt cut by rows wants each rank's rows to stay on it, and that
  rank then maps every expert.** With every prefill expert on the leader a
  worker's rows cross to it for the experts, the leader does nine tenths of
  the prompt and the worker's GPU idles: Qwen3.8's pair prefilled at
  0.67-0.97x of the Studio alone (2026-11-10, 8K to 128K). A share of the
  experts on the worker was slower still, since every row then crosses both
  ways a layer (2026-11-04: 384,128 prefilled 8K at 3,487 / 3,568 t/s against
  512,0's 3,715 / 4,468). With a rank running every stage of a layer for its
  own rows (`DS4_TP_PREFILL_ROWS_HOME`), the rows cut by each rank's measured
  cost a row, the pair read 1.18-1.30x at 8K, 32K and 128K against two
  machines whose rates sum to 1.34-1.45x (2026-11-10, context 139,264, the
  rows 46,18). The price is memory, and it is the worker's: the MacBook Pro
  planned 89.99 GiB at context 262,144, ran with 0.6-1.8 GB free, and about
  half of that afternoon's launches prefilled at a tenth to a fifth of the
  Studio alone, the worker's Metal command queue sitting in
  `IOGPUCommandQueueSubmitCommandBuffers` in 713 of 733 stack samples (7-10
  of about 1,000 in a clean run) with the thermal level nominal. At context
  139,264 (84.21 GiB planned, 5.6-6.1 GB free) four launches ran clean, which
  is too few to call it cured. A rank is given its own rows only where it
  keeps real headroom with every expert mapped; a machine that is also
  someone's desk does not.
- **One machine's forms hold on a rank that runs its own rows.** A rank in
  the home form runs whole layers for its rows, so the BF16 residual stream
  and the half-row forms of the residual mix and the output projection apply
  to it as they do to one machine: Qwen3.8's pair gained 3-6% in eleven of
  twelve readings with them (2026-11-10), the long fixture's score inside its
  standard error of the anchor.
- **Decode in step with a slower machine cannot beat the faster one alone.**
  Every rank runs a layer's whole chain of small kernels whatever share of
  the experts and heads it holds: with 12 of 512 experts, 4 of 64 dense slots
  and every mixer split on, the MacBook Pro's rank still computed 14.0 ms a
  pass and the leader 15.9 ms, where the Studio alone stepped in 16.5-18.4 ms
  (2026-11-10, Qwen3.8). The delta-net, attention-head and shared-expert
  splits, alone and together, left the step at 19.2-21.8 ms against no
  split's 19.9-20.1. Decode on the leader alone (`DS4_TP_DECODE_LEADER`)
  stepped as the Studio alone does; the worker's state follows by one copy
  before the next prefill by rank. A family measures its worker's floor (a
  launch with next to no share) before it spends anything on a decode split.
- **A worker that asks the leader for its table rows asks once a pass at
  decode.** `DS4_TP_TABLES_FROM_LEADER` took the worker's n-gram reads off its
  own disk for a prompt's prefill; in a lockstep decode it is a request to the
  leader a pass. It belongs with decode on the leader alone.
- **A prefill rate read through the chat API includes the prompt cache's
  snapshots.** A request that does not say `prompt_cache: false` stores the
  session at chunk boundaries on a machine whose `kv_mem_cache` is set, each
  store growing with the context: the Studio alone read 4,157-4,447 t/s at
  128K that way against the Benchmark's 4,665 (2026-11-10), and a 2,048-row
  chunk has four times the boundaries of an 8,192-row one. Two arms are
  compared only with the cache off on both, or through the Benchmark, which
  sends the field.

### Checkpoints

- **A cache held in f32 that is the quantizer's codes.** V4.1's KV window,
  compressed latent and index keys are written by `kernel_core_quantize`,
  which stores code x scale rounded to BF16 in f32, and a session record
  copied them as f32: 6.4 KB a token of context, 58.99 MiB for 7,934 tokens.
  Since 2026-10-25 the record packs them at their formats
  (`core/ds4_core_kvpack.c`): the scale is not stored, but a block's largest
  value pins it to a few candidates, and the pack keeps the first under which
  every value decodes to its stored bits, refusing a block none fits (the
  save fails loudly; it never stores something else). 0.9 KB a token, ~7x,
  lossless, packed across the cores at 1.6-2.8 G values/s, faster than the
  f32 copy it replaces. A family tells whether it has the cost from its
  caches' writers: a cache every writer quantizes holds only codes and
  scales, whatever type it is allocated as; its format goes in the packer
  if it is not one of the three there.
- **A resident cache held in f32 that is the quantizer's codes.** The record
  packed, but the session still held V4.1's compressed latent and index keys
  as f32 rows: 1.56 GiB of caches at 256K for values that need 0.22. Since
  2026-10-26 they are held packed (288 and 68 bytes a row) and every reader
  reads them so. What cost: a reader decoding a packed row where it is read,
  a table lookup and an f32 multiply a value in every threadgroup of the
  prefill's indexed attention: 2.3-2.5% of the prefill, +11% a chunk of that
  kernel on the M5 Ultra. What paid: the value made from its bits in half
  (`as_type`; a code of two significant bits times a scale of four is exact
  in half), which brought that kernel to +4.0%; and a layer with at most 16,384 compressed rows unpacked
  once a chunk to F16 rows (55 us per 2,048 rows), under the f32 read and bit
  for bit with it. In the app the prefill and the decode came within 0.5% of
  f32 from 8K to 128K. What did not pay: the codes laid out before the
  scales (15,718 against 15,707 us). The cap of 16,384 rows on the unpack did
  not hold: "the unpack past 16,384 rows costs more than it saves" was true
  only of a chunk of few rows. It was set as a row count, but the two costs
  scale with different rows: the unpack with the cache's, the saving with the
  chunk's. The kernel test on an M5 Max (2026-11-09, `test_deepseek41_metal
  --index-pack`, 64 heads, 512 rows selected, outputs bit for bit with the
  packed rows' and the f32 rows' at every size) read, for a 2,048-row chunk:
  over 16,385 cache rows, packed 17,585.5 us, the unpack 101.5 us (6.2 ns a
  cache row) and the attention over F16 14,846.5 us in all, 1,387.0 ns a
  chunk row under the packed read with the unpack apart; over 32,768,
  17,694.5, 130.5 (4.0 ns) and 15,567.0 (1,102.5 ns); over 65,537, 17,765.0,
  216.0 (3.3 ns) and 16,069.5 (933.3 ns). For a 64-row chunk: over 16,385,
  packed 760.0, the unpack 104.5 (6.4 ns a cache row), F16 682.5 in all
  (2,843.7 ns a chunk row); over 32,768, 767.5, 130.5 and 743.5 (2,414.1);
  over 65,537, 756.5, 220.5 and 826.0 (2,359.4), where the unpack loses. The
  same run's 2,048-row cache unpacked in 49.0 us, the attention over F16
  13,320.5 us in all. So the saving a chunk row falls as the cache grows and
  the unpack costs 3.3-6.4 ns a cache row, and the rule takes the worst of
  each: past 16,384 rows the unpack runs when
  chunk rows x heads / 64 x `DS41_COMP_F16_SAVED_NS_A_CHUNK_ROW` (900, under
  the full chunk's smallest saving, 933.3) exceeds
  cache rows x `DS41_COMP_F16_UNPACK_NS_A_CACHE_ROW` (7, over the largest
  unpack, 6.4): a cache of up to 128 rows a chunk row at 64 heads
  (`ds41_comp_f16_pays`, `ds4_dsv41.c`; the constants in `ds4_internal.h`).
  A 2,048-row chunk unpacks at every size measured and up to 263,314 cache
  rows; a 64-row chunk, whose bound is 8,228, keeps the packed read at all
  three, which gives up the 77.5 us and 24.0 us it would have won at 16,385
  and 32,768 and spares the 69.5 us it would have lost at 65,537: the
  decoder suffix's few rows over a large cache stay packed. At or under
  16,384 rows it unpacks as before. The F16 rows
  are sized from the context, the largest compressed capacity among the
  caches the slice holds (ctx + 1 rows of 1,024 bytes for a whole model:
  128 MiB at 131,072 where the fixed 16,384 rows were 16 MiB), inside the
  plan line's buffers and `supervisor/planner.c`'s port of them.
  `DS4_METAL_V41_COMP_F16_ROWS=16384` puts the cap back (and the buffer at
  the cap), `DS4_METAL_V41_FUSE_OFF=compf16` reads packed rows everywhere,
  and the engine says once `ds4: V4.1 prefill unpacks its packed compressed
  rows to F16 past 16384 rows` with the cache's and the chunk's rows. The
  one-row decode and the verify rows gather the selected
  packed rows and never unpack the cache. A family tells whether it has the
  cost by timing each reader at a chunk's shape, packed against f32, before
  the default flips; a cache every token reads whole (V4.1's window, 10.5 MB
  at any context) is not worth packing.
- **The checkpoint is one machine's, whatever the world.** On the pair a
  conversation that did not continue the live session re-read its whole
  history in every family: a tensor world rebuilt both ranks from the token
  history, and GLM-5.3, whose ranks each hold their own KDA heads, stored
  nothing (2026-10-18: first token 5.18 s against 0.24 alone for GLM-5.3, 3.51
  against 0.39 for Qwen3.8, 6.65 against 0.31 for V4). A family whose state
  is split across ranks answers `session.tp_local_state`, writes the whole
  tensors from every rank's part and reads its own slice back (GLM-5.3's KDA
  heads, Qwen3.8's delta-net heads, Muse Spark's KV heads), and stores the
  continued checkpoints inside a long prefill as one machine does (2026-10-18).
  Muse Spark's attention cut gave each rank its own KV heads and answered no
  hook, so a restore sent the leader's heads to every worker: a worker with
  a different count refused the record and rebuilt, and at an even split a
  worker loaded the leader's heads in place of its own. A split that leaves a
  rank state no other holds answers `tp_local_state` in the same change.
  A pipeline stage writes its layers in the single machine's layout: a
  recurrent layer is the size of its state, whatever the attention's row
  counts say (2026-10-18: every GLM-5.3 pipeline store had failed "tensor size
  overflow" at the first KDA layer), and a family's stages have a save of
  their own (2026-10-18). No check had ever sent a second turn, which is how
  the pair re-read every history for days. Caught by the long-path gate's
  follow-up on the pair: a conversation, another, then the first one's
  follow-up, which must prefill only its new turn with the engine saying
  `tensor checkpoint restored`.
- **A pipeline's checkpoint inside a prefill must not wait for its stages.**
  The continued checkpoint asked each later stage for its shard, and a stage
  answered only once its timeline reached the frontier, so the first stage
  sent nothing while the last finished its chunk: 3.3-3.7 s at each of
  40,960, 81,920 and 122,880 (V4.1's MXFP4 pipeline, 2026-10-25). Now the span
  that ends at a frontier asks each stage to keep its shard as it passes it
  on, and the record is written once the prefill's report (every stage has
  passed it) reaches the frontier: the 128K prompt's prefill 113.2 / 112.2 s
  with the records against 112.5 / 112.5 without. It is the
  shared distributed code's, so every family's pipeline has it; a family
  whose record cannot be made from the stages' parts (`ds4_dist_save_parts`)
  still pays the wait. Watch the record at the prompt's own end: written at
  the last report it is written inside the sync, before the logits, and the
  same prompt asked again is refused it.
- **A prefill that marks its checkpoint only at the end keeps no record of a
  long prompt.** The continued record is made at a prefill report on the
  interval's grid, with the checkpoint marked. DeepSeek V4.1 alone runs a long
  prompt in passes of up to 32,768 rows, reports only their ends and marks
  its checkpoint after the last, where it runs the output head; Muse Spark
  marks it only after its last chunk. No record of a 37K prompt was
  made, and a coding agent's next turn after a side request prefilled its
  37,368 tokens again in 21 s (V4.1 Q2 alone, 2026-10-31); a store asked at
  the first report past a step was refused "session has no valid checkpoint
  to save". Such a family answers `session.prefill_frontier` from the same
  pass schedule its prefill runs (V4.1's `ds41_prefill_pass_at`), and the
  server stops the sync there, stores and goes on, as at a cold checkpoint:
  the same passes plus one head. A family that marks its checkpoint at every
  chunk it reports (V4, GLM-5.3, Qwen3.8) leaves it NULL.
- **A cold store point rounded to one form's chunk left the remainder too
  short for the other form.** The server stored a cold prompt's prefix at a
  multiple of the prefill chunk, which is a pass end for a family that sweeps
  in chunks but not for one that chooses a form per pass: V4.1's 12,305-token
  chat prompt was cut at 8,192 rows, and the 4,113 left were under the 5.3K
  its by-rank form needs on the pair, so the remainder ran by heads and then
  in 17 one-row steps (6.46 s against the Studio alone's 5.35 s, 2026-11-08).
  Such a family answers `session.cold_store_len` with a length its own pass
  schedule ends at. V4.1's answers only on a tensor world with its by-rank
  form on, and requires every pass on each side of the cut to run by rank;
  6,144 leaves a 6,144-row prefix and a 6,161-row remainder, both by rank. A
  family that keeps its checkpoint at every chunk it reports, or one alone on
  its machine, leaves the store point rounded down to the prefill chunk.
- **A record that cannot fit is refused before it crosses the network.** A
  save given a limit refuses as soon as the payload is proven longer: the
  coordinator's own shard is measured first and each remote stage announces
  its shard's size before sending it, so a far stage's shard never crosses
  for a record that cannot be kept, and a session on one machine knows its
  exact size without serializing anything. What is proven counts the token
  ids, the logits, the two per-layer row counts and each measured shard whole,
  and leaves the session header out, so it never overstates the payload.
- **Each family's record packed at its own format (2026-10-25).** A family
  that declares `session.packed_records` writes packed records under the
  payload versions V4.1's use (3 for a session, 2 for a layer), which the
  generic load and the distributed parser take; `DS4_V41_PAYLOAD_F32=1`
  (V4.1) and `DS4_PAYLOAD_F32=1` (the others) write f32 records, and old f32
  records still load. A record a new build cannot read is a cache miss that
  recomputes (the store's "kv cache load failed", the session invalidated),
  not an error. The formats, read from each family's writers: DeepSeek V4's
  window and compressed rows are E4M3 times a power-of-two scale over blocks
  of 64 stored through F16 (`DS4_KVPACK_E4M3_64_F16`, a 512-value row 583
  bytes against 2,048), its indexer keys V4.1's FP4 form (68 bytes against
  512); GLM-5.3's full KV, compact rows and indexer keys are F16 and the
  packed record keeps the F16 bytes, its KDA states and pooled tail f32;
  Qwen3.8's KV and block keys are two bytes already and its indexer keys are
  the projection's raw f32 with no quantizer, so nothing packs; Muse Spark's
  K and V are two bytes already. Recurrent states stay f32.
- **Delta records over a base were not adopted (2026-10-26).** Read from the
  packed records' sizes: V4.1 writes a session's record once, at its
  eviction, so a delta has no base; V4's 4,096-token checkpoint (28.93 MiB)
  was 70% of its eviction record (41.51), so a delta would save ~30 MiB and
  ~40 ms an eviction against prefills of seconds; and a growing
  conversation's continued store already lowers the older one's eviction
  score (`kv_cache_incoming_supersedes_continued`). With the caches packed a
  128K V4.1 record was ~117 MB rather than ~840, which is what deltas were
  meant to fix.

### Batched sessions

- **The server's quantum can hide the family's own prefill.** With
  `--batched-session` the server fed a prompt in quanta: the mixed quantum
  while another session generated, else 2,048 tokens or the engine's own
  chunk. V4.1 was held at 2,048 when the other families got their chunk
  (2026-10-12), so its prefill never saw more than 2,048 rows: no wide sweep,
  no pruned decoder suffix. A 32K prompt ran sixteen quanta at ~1,100 t/s
  against 1,755 t/s syncing whole on the same build (2026-10-25). An idle
  V4.1 request then synced whole, and the batched arm found the same in two
  more families: GLM-5.3 Flash 1,490 / 1,805 t/s at 8K / 32K in its 4,096
  quanta against 1,840 / 2,060 alone, Qwen3.8 2,368 / 3,719 in 8,192 against
  3,631 / 4,160; V4 lost nothing, its own chunk being the quantum. Every
  family's lone prompt now syncs whole (`prefill_quantum=whole` in the
  start-up line). A new family's batched arm reads its 8K and 32K prompts
  alone beside its one-request rate.
- **A native batch has to beat taking turns.** V4.1's session batch ran
  every step natively (the batch log: `rows=2 native_ds41=1`), and still two
  rows cost 45.7 ms a step against 18.9 for one: the one-row decode carried
  every one-row fusion and the batch path none, so two requests together
  decoded 38.5 t/s in all against 44.9 taking turns (four 38.7 against 41.0,
  eight 38.2 against 39.2; 2026-10-25). One machine took turns then, until
  the batch ran on the one-row step's kernels. A family's batch is
  timed against turns at two, four and eight requests, through the app with
  `DS4_METAL_SESSION_BATCH_LOG=1` saying which path ran, and the fused
  one-row work it lacks is the work to give it.
- **A crossover is measured again after the work it waited on.** V4.1's
  rows lost to turns at two requests on 2026-10-25 (44.75 against 45.39 t/s
  in all) while each row's routed experts, seams and router ran a row at a
  time, so two sessions were sent to turns. The routed experts and the router
  took every row that same night and nobody timed two again: the
  rule held two requests at 45.6 t/s for five days, when the rows decoded
  59.5 (2026-10-30, A B B A). A rule that keeps a path off at some count
  names the work it waits on, and that work's landing times it again.
- **A dispatch saved is not a step saved.** V4.1's session batch ran four
  stages over each session's own state -- the embedding, the front (rope and
  the window's FP8 store), the heads and the compressor's publish -- as one
  dispatch for every row through the row address table, where the tapes had
  replayed one dispatch a row. On the Studio alone (2026-11-13, three rounds
  of eight requests, 1,314-token prompts, 512 out) the step's median by round
  was 52.96-54.99 ms with them and 52.52-53.69 without, and at four requests
  29.3-30.55 against 29.52-30.82: the GPU
  work in those stages set their time, not the dispatches. They stay in the
  code, exact and tested, off unless `DS4_METAL_V41_ROWS_<STEP>=1`. A stage
  that turns a row's dispatches into one is timed against the tapes before it
  is the default.
- **Eight independent sessions pay the routed experts eight times.** The
  routed stage of a batched step, timed in each family's kernel test on the
  M5 Ultra (2026-11-13, us a layer, one row / eight rows on the same experts
  / eight on disjoint ones): V4.1 113.8 / 521.7 / 541.4, GLM-5.3 Flash
  128.7-130.0 / 504.7-505.0 / 806.6-808.9, Qwen3.8 63.1 / 274.9 / 294.9.
  GLM-5.3's disjoint rows read 906 MB in 808 us, 1.12 TB/s, about the best
  rate recorded on this chip: it is bound by distinct bytes, and rows share
  only the experts they share. V4.1's and Qwen3.8's cost nearly as much on
  the same experts as on none shared: their bound is the kernel's work per
  (row, expert), the dequantization and dot each row repeats. A family's
  batch speed-up at eight is read against this stage first: no change around
  it beats the share of the step it takes.
- **What did not shorten Qwen3.8's routed stage at eight rows.** A gate/up
  body with vector loads and the MXFP4 table in threadgroup memory measured
  3% shorter on disjoint experts, no shorter on random ones and 6% longer on
  the same experts (M5 Ultra, 2026-11-13), and was exact only by test where
  the kept placement is exact by construction: not kept. A shared expert of
  two to eight rows run as its own two dispatches that load each weight block
  once for every row, each row in slot 11's order, was exact and 16-26%
  longer than slot 11 (eight rows: 363.9 against 296.8 us disjoint, 340.5
  against 283.1 random): slot 11 already read the shared weights once a call
  (`DS4_QWEN4_MOE_SHARED_ROWS`), and two more dispatches cost more than the
  per-row dequantization they saved. Not kept. The gate/up dequantized once
  for every row that picked an expert (`kernel_core_moe_mv_mid_q4k_direct`
  taken to eight pairs in passes of four, the lowest pair's threadgroup
  doing the expert's rows) was exact and shorter only when every row picked
  the same experts (149.6 against 176.2 us at eight rows); on random experts
  it took 227.2 against 175.7 and on disjoint ones 283.2 against 181.9: one
  threadgroup an expert serializes its rows, and the rows-fastest placement
  already shares an expert's weights through the cache. Not kept.
- **A loaded drafter cost every request the batch.** The app launches
  GLM-5.3 Flash with its DFlash 2 drafter, and the shared batch check refused
  any batch while a support model was loaded (`support_kind`), GLM's own on
  its MTP head: five sessions on the Studio alone decoded 49.6-50.4 t/s in
  all at one to eight requests, though the sampled ones never draft. The
  batch had only to leave each session's drafter state as a plain one-row
  step leaves it -- the DFlash target layers captured into the session's own
  feature rows where the one-row path captures them, after each layer's mHC
  expand; the MTP draft and its rollback let go at the commit -- and the
  family says it keeps a support model with `batch.support_ok`. Beside the
  drafter it then decoded 50.4, 55.0, 66.5 and 64.8 t/s in all at one, two,
  four and eight requests, the rate with the drafter out (50.5, 55.2, 66.4,
  65.0), the seeded sampled texts equal to their alone's (2026-10-27). A
  family tells by its batch log with the drafter loaded as shipped: no
  `native_<family>=1` line is the same cost. An arm meant to run without the
  drafter clears the entry's `mtpModel`: the registry turns a drafter's
  switches back on while it names a file, and the first such arms measured
  the drafter after all.
- **A lone request's drafter in batched mode, one session at a time, paid
  only once a step that masks its stop could draft (2026-10-27).** The decode worker's speculative group runs each
  session's greedy cycle (`ds4_session_eval_speculative_argmax`) for a family
  with no batch hook, at most `DS4_BATCH_SPEC_MAX_TOKENS` (4) tokens a step.
  Sending every family's greedy request there kept the texts and not the
  speed: GLM-5.3 Flash's pinned pair drafted on two of the gate's five
  prompts (202 accepted over 243 steps and 217 over 161, against 262 over 250
  and 312 over 200 one request at a time; the other three left no draft
  line) and decoded 56.75, 57.23, 55.58, 40.78 and 53.25
  t/s against plain's 57.31, 57.03, 56.00, 57.03 and 52.90; DeepSeek V4's and
  V4.1's drafters left no `drafts steps=` line in that path at all
  (batchedSession 5, the Studio alone for V4 and V4.1). A family's batched
  drafting is believed from the engine's per-request `drafts steps=...
  accepted=...` line before any rate is read. The cause was the stop: the
  server sent that cycle only steps that mask no stop token, and a request
  inside its thinking block masks it until the block closes -- GLM-5.3
  Flash's three prompts that never drafted answered in reasoning alone, and
  V4's and V4.1's requests all think. The fix takes a masked step through the
  cycle that masks it, one-request mode's own
  (`ds4_session_eval_speculative_argmax_ignoring_eos`), and raises the cap to
  its 17 tokens: every request drafted and the texts held, GLM-5.3 Flash's
  pinned pair +8% to +24%, V4 alone +18% to +45%, V4.1 alone +4% to +25%
  (2026-10-27). A family's batched drafter is checked on thinking
  prompts.
- **Every further session costs its own cache and buffers.** Batched sessions
  each make a full-context session at start, and the admission had counted
  one. Five sessions against one on the Studio alone (2026-10-27): a further
  session took 8.44 GiB of GLM-5.3 Flash's process (its plan: KV 2.92 +
  buffers 5.93), 7.76 of V4.1's (0.12 + 8.18) and 6.43 of V4's (2.36 + 2.00,
  its prefill workspace shared). Where the estimate falls short, as for V4,
  each further session is admitted at the first one's measured size against
  what is in use and the limit (`ds4_session_room`, MTLDevice
  currentAllocatedSize, metal-current-allocated-size); a refusal is a
  sentence, never memory past the limit.
- **Four sessions decoding no more than two was the server's quantum, not
  the rows.** With V4.1's session rows taking the routed experts and the
  router over every row, four requests decoded no more in all than two on the
  Studio alone (58.6 against 59.5 t/s, 2026-10-30), because the later
  requests' prompts went in 128-row mixed quanta between the decode steps:
  the four-request timeline held 1,000 prefill command buffers against 80 at
  two. A batched arm that flattens past two reads its prefill command buffers
  before blaming the batch kernels. The same quanta were the first 21 of an
  eight-request round's 48 seconds (2026-11-13): six prompts in eleven slices
  each at about 0.27 s a slice, where the whole 1,314-row prompt took 0.97 s
  (V4.1, the Studio alone).
  Such a prompt now syncs whole, the sync it makes alone
  (`--mixed-prefill-quantum` slices it; `docs/SERVER.md`). The work over each
  session's own state in V4.1's
  session batch (`ds41_session_rows_layer`) -- its front (rope and the KV
  window's FP8 store), the compressor's pool and publish, the indexer's scores
  and top-k, the heads -- is recorded a row at a time and replayed side by
  side (below); output a and b run a row at a time past eight rows.
- **A tensor world's sessions took turns because the batch never joined it.**
  Qwen3.8's native session batch ran on a shared workspace no tensor bind
  reached, so a tensor world refused it ("qwen3.8: a tensor-parallel world:
  the native batch exchanges no tensor gates") and its sessions decoded one
  at a time. Binding the workspace to the world at creation, summing the
  routed experts at the FFN gate inside the batch loop, and letting a worker's
  sessions share the workspace as the leader's do let the batch run there:
  four sampled requests of 256 tokens on the pinned pair, one request's own
  decode line each, went from avg 42.74 t/s taking turns to 48.73 on the
  native batch (2026-11-01). A family's tensor world is checked with the
  session-batch log on: a "takes turns" line naming the tensor world is the
  same cost, and the batch's own exchanges (each gate the one-row step
  makes) are the work.
- **A batch's attention read the absorbed weights a row at a time, and on
  other kernels than the one-row step's.** GLM-5.3 Flash's session batch
  (`glm53_graph_encode_dsa_session_batch`) made each session's query
  low-rank product (`attn_k_b`, 8.9 MB in Q8_0) and its value projection
  inside the attention (`attn_v_b`, 8.9 MB) one row after another, 196 MB a
  step for every further row over its 11 DSA layers. And it always ran the
  unsplit attention kernel, while the one-row step splits it by blocks from
  513 visible rows (`glm_graph_indexed_decode_split_group8_available`), so a
  batched row at 513-2,050 rows summed its softmax in another order than its
  one-row step. Now the query
  product runs over every row in one dispatch of the one-row kernel's code
  (`kernel_core_head_rowdot_rows`, the row the grid's fastest axis), each
  row's attention core takes the one-row step's kernel for its own count over
  its own session's caches and stops at the latent sum
  (`kernel_glm_attention_indexed_decode_lora`, the split's
  `_reduce_lora`), and one dispatch projects every row's latent sum through
  `attn_v_b` with the projection the row's kernel would have run
  (`kernel_glm_attention_value_rows`). A latent sum crosses device memory as
  the float the kernel held, and the projection is the same call on it, so
  each row is its one-row bits. The batch reaches the query rows kernel
  through its own entry (`ds4_gpu_glm_qk_lowrank_session_rows_typed_tensor`):
  a verify block's call (`ds4_gpu_glm_qk_lowrank_rows_typed_tensor`) still
  refuses GLM-5.3 Flash's 256-wide query and takes it a row at a time below
  2,051 positions, since no A/B there measured the rows kernel for a verify.
  `DS4_METAL_DISABLE_GLM_BATCH_ROWS=1`, read once by the graph, sends the
  batch back to a row at a time. A family tells by listing which of
  its batch's weights are read inside a per-session loop and which kernel
  each row runs beside the one-row step's, at every count the one-row step
  switches on.
- **A batch that stops where the one-row step changes mode sends long
  conversations back to taking turns.** GLM-5.3 Flash's native batch ran only
  while every session was below 2,051 positions
  (`glm53_graph_native_session_batch_supported`): there the one-row step
  attends every row, past it each DSA layer scores the session's pooled
  indexer keys and attends the 2,051 rows its top-k picks, and the batch had
  only the first mode. So one session past a few thousand tokens, which an
  agent's conversation reaches early, made every session take turns. Now each
  batched row picks its rows the way its one-row step does, through the same
  function (`glm_graph_indexer_select_one`, which decode calls too): its own
  pooled keys, its own fill below 2,051 positions or its own scores and top-k
  past them, and its attention core chosen by its own selected count; the
  query product, the value projection and the projections around them stay
  shared over the rows. A session takes the batch at any position its cache
  holds; `DS4_METAL_DISABLE_GLM_BATCH_INDEXED=1` restores the 2,051-position
  limit, and the indexed rows need the rows path, so
  `DS4_METAL_DISABLE_GLM_BATCH_ROWS=1` restores it too.
- **A batch's router, projections and seams ran other kernels than the
  one-row step's.** GLM-5.3 Flash's session batch (`glm_graph_encode_ffn_batch`)
  projected its router with the prefill's tensor matmul
  (`ds4_gpu_glm53_router_matmul_bf16_prepared`), which sums each logit in
  another order than decode's fused router
  (`kernel_core_router_bf16w_shared_mid_sigmoid_select`), so a session in a
  batch could route to other experts than it would alone. And it ran apart
  what decode fuses: the hyper-connection expand and the next pre at both
  seams, KDA's q, k and v, DSA's q_a and kv_a, and DSA's norms with the cache
  store. Now each runs the one-row kernel's code over every row in one
  dispatch: the router, its selection and the shared expert's mid
  (`kernel_core_router_bf16w_shared_mid_sigmoid_select_rows`, a completion
  counter per row), the Q8_0 projections (`kernel_mul_mv_q8_0_f32_multi3_rows`)
  and the seams (`glm53_graph_hc_expand_pre_rows`, the core's seam kernel with
  the rows); the norms and store, which write each session's own cache, take
  the one-row kernel per row (`glm53_dsa_norm_store_rows`).
  `DS4_METAL_DISABLE_GLM_BATCH_ROWS=1` turns all of it back.
- **A batch fused what its one-row step does not fuse.** That held only for
  the Q4_K experts' files. On the file the app runs by default
  (`GLM-5.3-Flash-Q2.gguf`, IQ2_XXS gate and up, Q2_K down) decode takes no
  fused router: it projects the router with the 16-bit one-row matvec
  (`ds4_gpu_glm53_router_matvec_bf16_prepared`, `kernel_mul_mv_bf16w_f32_4`)
  and runs the shared expert's gate, up and SwiGLU beside the routed experts
  (`ds4_gpu_parallel_ffn_start`, `kernel_core_shared_gate_up_swiglu_q8_0`).
  At 2 to 8 rows the batch already projected the router on that matvec's rows
  form (`ds4_gpu_glm53_router_matvec_bf16_rows_prepared`,
  `kernel_mul_mv_bf16w_f32_4_rows`), but past eight rows it took the prefill's
  tensor matmul, and it ran the shared expert's gate, up and SwiGLU on the
  batch's own rows calls (`ds4_gpu_shared_gate_up_swiglu_q8_0_rows_scalar_tensor`
  to eight rows, the prefill's `ds4_gpu_shared_gate_up_swiglu_q8_0_rows_tensor`
  past them). Now a batched row there runs the rows form of the call its
  one-row step makes: the 16-bit matvec's own code with the row from the grid
  (`kernel_mul_mv_bf16w_f32_4_rows`, `glm53_router_logits_session_rows`, at
  every count) and, where decode's concurrent FFN runs, its gate, up and
  SwiGLU kernel's rows form at the same simdgroup count
  (`kernel_core_shared_gate_up_swiglu_q8_0_rows`,
  `glm53_shared_mid_session_rows`); where it does not, the one-row shared
  expert call on each row, as decode makes it. The selection is the one-row
  selection kernel over the rows in both. `test-glm-batch-ffn` holds both
  files' experts to each row alone, the Q2 file's at 1 to 16 rows.
- **"Equal at the counts a test ran" is not "the one-row kernel's code".**
  GLM-5.3 Flash's batch then still made its Q8_0 and BF16 projections on the
  per-count multi-token kernels (`_tok<n>`, `_splitk_t<n>`, `_wide_t<n>`), the
  tensor-unit matmul past eight rows, and its Q4_K experts on the pair kernel
  at four output rows a simdgroup where decode runs one; each could equal the
  one-row step at the counts a test tried and part at another, and in a greedy
  round on the M5 Max (2026-11-02) two requests batched together parted from
  the same request alone at token 41.
  Now every projection a batched row makes is the rows form of the call its
  one-row step makes, chosen by the one-row step's own conditions: the one-row body moved
  into a function its kernel calls unchanged and a rows kernel calls with the
  row from the grid (the core's Q8_0 grid rows, the BF16 `_splitk_rows`,
  `_wide_rows`, `_row_rows`, `_splitk_multi3_rows`, `_wide_multi3_rows` and
  `_qkv_rows`), or the one-row kernel itself where it already reads its row
  from the grid (the Q4_K pair's `_swiglu2` and its down; the generic routed
  experts' `ds4_gpu_routed_moe_rows_tensor`). GLM-5.3's BF16 multi-matvec
  moved to the core first, unchanged, since it is the core's BF16 matvec over
  several matrices.
- **What a batched GLM-5.3 row still runs that is not its one-row kernel's
  code.** By type and count, at this tip:
  - Q8_0 projections at 2 to 8 rows (the core's exact rows entry) take the
    read-once kernel `ds4_gpu_q8_exact_rows_picks` names for that GPU, shape
    and row count: the multi-token kernel (`kernel_mul_mv_q8_0_f32_tok<n>`,
    two output rows a simdgroup, at the one-row call's simdgroup count) or
    the register rows kernel (`kernel_mul_mv_q8_0_f32_rows`, four), where
    `test-core-q8-rows` timed it at least 10% ahead of the earlier choice in
    every run on that GPU (the M5 Ultra once, the M5 Max twice, 2026-11-15):
    the multi-token kernel at two and three rows of every shape a GLM-5.3
    Flash batch passes the entry that the test timed; the rows kernel from
    four to six rows on, by GPU, at the attention output, the dense down and
    the head, at seven rows of the KDA output on the M5 Max and eight on the
    M5 Ultra, and at eight rows of KDA's q, k and v on the M5 Max; a row
    count where neither cleared the bar (on the M5 Max, eight rows of the
    KDA output) keeps
    the earlier choice. Both equal the one-row
    kernel by test, not by construction. A shape the table does not name
    (f_a, f_b, g_a, g_b, beta, the indexer's k) keeps the earlier choice: the
    rows kernel where `ds4_gpu_q8_rows_wins` picks it, the grid rows form
    (the one-row body) elsewhere; past 8 rows Q8_0 takes the grid rows form.
  - KDA's Q8_0 q, k and v and DSA's Q8_0 q_a and kv_a at 2 to 8 rows take the
    plain rows matvecs (`glm53_graph_matmul_rows`, the per-count `_tok<n>`
    kernels: one threadgroup reads an output pair's weights once and keeps a
    sum per row), where the one-row step runs the fused multi-matvec. Each
    row's sum is the one-row body's expression in the same order; they equal
    it by test (`test-glm-batch-rows` against
    `ds4_gpu_matmul_q8_0_multi_decode_tensor`, failing on a word), not by
    construction. The one rows dispatch (`kernel_mul_mv_q8_0_f32_multi3_rows`)
    reads the weights again for every row: KDA's three took 646.7 us a layer
    at 8 rows against 284.9 us on the plain rows matvecs (M5 Max,
    2026-11-13, `test-glm-batch-rows`). Past 8 rows, where the plain matvec
    changes kernel and sum, they stay on the one rows dispatch;
    `DS4_METAL_DISABLE_GLM_BATCH_QKV_ONCE=1` takes every count back to it.
    On the single-device Flash compact-cache session graph,
    `DS4_METAL_GLM_KDA_QKV_SPLIT=1` instead runs the Q8_0 KDA 4096→8192
    projections at 9–16 rows in two ranges, eight and the exact remainder.
    The existing token kernels take both ranges without copying rows; a
    one-row remainder takes the one-row decode kernel. The projection oracle
    in `test-glm-batch-rows` compares every split width with the one-row
    result using offset views and canaries before and after the outputs;
    it also times the split against the fused dispatch on the same inputs.
    This opt-in does not change tensor worlds, DSA, prefill, or drafted verification.
  - Dense weights neither Q8_0 nor BF16, the head included (a DenseQ4K
    file's Q4_K KDA q and k, which decode runs as
    `ds4_gpu_matmul_q4_K_pair_decode_tensor`, or any other type), take the
    prefill's matmuls (`glm53_graph_matmul_rows`).
  - Past 16 rows the seams stop fusing: the expand
    (`ds4_gpu_hc_expand_split_tensor`) then the pre's own kernels, where the
    one-row step runs the seam kernel.
  - Past 64 rows the fused router of a Q4_K experts' file stops: the logits
    come from the 16-bit matvec's rows form and the shared expert runs a row
    at a time on the unfused call, where the one-row step runs the fused
    router and shared mid.
  - Routed experts no rows form takes (the generic rows form refusing quality
    mode, `DS4_METAL_DISABLE_ROUTED_PAIR_SWIGLU_FUSION`,
    `DS4_METAL_Q2_SLOT_SUM=0`, a tensor world with `DS4_METAL_TP_ROUTED_ROWS=0`;
    the pair kernels' Q2_K gates, whose rows form runs the down with 256
    threads where the one-row call runs 64)
    run a row at a time on the one-row call
    (`glm53_routed_moe_session_row_at_a_time`, logged once): each row's own
    kernels, the weights read once a row. They never fall to the multi-token
    batch kernels, which a pair-taken generic layer
    (`DS4_METAL_GLM_SHARED_EXPERTS=Q4_K`) and those switches used to reach.
    Under quality mode and `DS4_METAL_DISABLE_ROUTED_PAIR_SWIGLU_FUSION` that
    one-row call is the unfused routed path, and one-request decode runs the
    shared expert serially beside it: the concurrent FFN starts only where the
    routed call can take a fused route (`glm53_concurrent_ffn_takes`, asking
    the core's own route check, `ds4_gpu_parallel_ffn_routed_takes`). Before,
    decode started the concurrent FFN anyway, the routed call refused it, and
    the step failed at the first sparse layer. The batch's shared expert
    follows the same predicate, a row at a time on decode's serial call.
  The rest, the router, selection, shared and routed experts, the BF16 and
  Q8_0 grid projections, the attention and the seams to 16 rows, is the
  one-row kernel's code with the row from the grid; what writes a session's
  own state runs its own one-row dispatches, side by side from tapes to 8
  rows and a row at a time past them.
- **What writes a session's own state can still run side by side.** The KDA
  recurrence, DSA's norms and store, the pooled-key update and the indexer
  selection, and the attention core read and write each session's own caches,
  so they cannot share a dispatch; the batch records each row's dispatches of
  each stage on a tape and replays the rows side by side (`ds4_rows_taped`, as
  V4's session rows and V4.1's batch do), the same dispatches in the same
  order within a row. `DS4_METAL_DISABLE_GLM_BATCH_TAPES=1` runs them a row at
  a time; a stage whose recording fails runs a row at a time by itself.
- **What reads the same weights for every row leaves the tape.** A session
  past 2,051 positions made its DSA indexer's query (1536 to 4096) and weight
  (4096 to 32) projections inside its selection tape, about 13 MB of BF16
  weights read once a row a layer. They now run before the tape as one rows
  dispatch each over every row (`glm53_indexer_q_session_rows`, the core's
  BF16 decode-rows form of the one-row call), and each row's tape scores, picks
  and expands from its own row of them
  (`glm_graph_indexer_select_scored`, the rest of the one-row selection moved
  into a function decode calls too). Other weight types stay on the tape. It
  runs so only under `DS4_METAL_GLM_ROWS_INDEXER_Q=1`: eight sessions at
  about 8,200 positions decoded 121.3 and 119.8 t/s in all with it, 121.5 and
  119.6 without, 121.9 and 120.2 with none of the five stages (the Studio
  alone, 2026-11-13, the sum of each request's median 50-token chunk rate
  while all eight decoded, one prose and one code round each): about 1 GB of
  weight reads saved a step was not a step's time.
- **A session's own state reached through the row address table.** The KDA
  recurrence made one dispatch a row a layer from its tape, 34 x 8 = 272 a
  step at eight rows, because each session's conv and recurrent state is its
  own buffer. The one-row kernel's body is now a function
  (`glm53_kda_decode_head`) that `kernel_glm53_kda_decode` calls with its
  bound state and `kernel_glm53_kda_decode_sessions` calls with each row's
  state from the core's row address table (`ds4_core_bind_rows`,
  `core_row_floats`), so a step makes 34. A tensor world (whose ranks hold
  slices of the state), a KDA head split and more than 16 rows keep the tape;
  it runs as rows only under `DS4_METAL_GLM_ROWS_KDA=1` (below).
- **A row's position passed apart from its input row.** The DSA q/kv norms and
  compact cache store (`kernel_glm_qkv_norm_store_compact_kv`) took a row's
  cache position as the call's first position plus its token index, so each
  session, at its own position, was its own dispatch: 11 x 8 = 88 a step at
  eight rows. The body is now a function
  (`glm_qkv_norm_store_compact_kv_token`) given the input row and the cache
  position apart; `kernel_glm_qkv_norm_store_compact_kv_sessions` calls it
  with row r's input, row r's own argument block (its position and cache
  capacity) and its caches from the row address table, so a step makes 11.
  The rope cache is one byte while `n_rot` is 0 (the batch takes no other),
  and its table entry is bound at zero bytes. A tensor world and more than 16
  rows keep the tape; it runs as rows only under `DS4_METAL_GLM_ROWS_STORE=1`
  (below).
- **One dispatch for both of a branch's sides when a decode row takes
  either.** The pooled-key update splits its call where the first position is
  not a multiple of the pool size (4): a chunk up to the next boundary, then
  whole pools. A decode row is one token, so it takes one side or the other,
  and both sides make the same dispatch (one threadgroup, the row's position,
  one token); the rows form needs no grouping by residue.
  `kernel_glm53_indexer_pool_update_sessions` runs the one-row body
  (`glm53_indexer_pool_update_group`) once a row with the row's own argument
  block and its pool cache and tails from the row address table, and
  `kernel_glm_fill_selected_range_sessions` writes each row below 2,051
  positions its own selected list (`glm_fill_selected_range_at`). The rows
  past 2,051 positions stay on the selection tape for their scored top-k and
  read the pooled keys the rows dispatch wrote; the tape carries only them. At
  eight rows a step makes 11 + 11 instead of 8 x 11 x 2. A tensor world and
  more than 16 rows keep the tape; both run as rows only under
  `DS4_METAL_GLM_ROWS_POOL=1` (below).
- **One dispatch a kernel variant, not one a row.** The attention core picks
  its kernels from a row's own selected count: unsplit at 512 or fewer, and at
  any count when `DS4_GLM53_SPLIT_DECODE=0` closes the split's gate (its block
  count, 2,051 rows in blocks of 32, passes 64), else split into blocks of 32
  rows (up to 1,024) or 128, as many blocks as the count needs; the split's
  partial kernel by whether the selection is taken
  valid (`valid_fullheads`), its reduce the sixteen-block one at exactly 2,048
  rows and 16 blocks of 128, the generic one otherwise. The batch made one or
  two dispatches a row a layer from its tape. Now each kernel the rows take is
  one dispatch over the rows that take it
  (`ds4_gpu_glm_attention_indexed_decode_lora_sessions`), each row its own
  argument block (count, blocks, block size) and its cache, selection and
  partial sums from the row address table, the one-row bodies moved
  unchanged into noinline functions both forms call
  (`glm_attention_indexed_decode_body`,
  `glm_attention_indexed_decode_split_group8_partial_body`,
  `kernel_glm_attention_indexed_decode_split_group8_reduce_impl`). The split
  partial's grid is as tall as the row with the most blocks; a row's own
  block count ends its column early (the body's own `block >= n_blocks`
  return), as the one-row grid has no such threadgroup. The unsplit kernel's
  threadgroup memory is sized for the longest row. Grouping rows of different
  variants into one kernel that branches per row was not done: two bodies in
  one pipeline change its occupancy for nothing. A tensor world and more than
  16 rows keep the tape; it runs as rows only under `DS4_METAL_GLM_ROWS_CORE=1`.
- **The four own-state stages saved dispatches and no time.** On the Studio
  alone (2026-11-13, three rounds of eight requests, 1,314-token prompts, 512
  out, drafter off) GLM-5.3 Flash's step median by round was 60.52-62.60 ms
  with the KDA, norm-store, pool and core stages as rows and 60.90-62.62 with
  all four on their tapes; at four requests 36.29-36.94 against 36.67-37.22.
  Like V4.1's (above), they stay in the code, exact and tested, off unless
  named.
- **A batch step encoded whole before the GPU starts.** GLM-5.3 Flash's
  session batch committed its command buffer once, after every layer of the
  step was encoded, so the GPU waited for the CPU to encode about 1,190-1,800
  dispatches at eight rows, counted from the code (the taped ones encoded
  twice). With its rows on, the step now commits without waiting after every
  four layers (`ds4_gpu_commit_point`, as V4.1's `DS4_METAL_V41_ROWS_FLUSH`), so
  the GPU runs the first layers while the CPU encodes the rest; the step still
  waits once, at its end, before the logits are read.
  `DS4_METAL_GLM_ROWS_FLUSH=N` sets the interval and 0 keeps the one commit,
  which is also what the batch with its rows switched off keeps. The
  host writes nothing the GPU reads between the step's first layer
  and its last commit: the token ids go up before the first layer, argument
  bytes are copied at encode, and the completion counters are zeroed only when
  a new buffer is made. A tensor world commits once, since its layers
  exchange rows between ranks inside the step. Every four layers against one
  commit, the Studio alone (2026-11-13, three rounds a count, per-round medians
  apart at each count): the step 3.6%, 2.9% and 2.4% shorter at two, four and
  eight sessions.
- **A batch's rows are other sessions, not a verify's next positions.**
  V4.1's rows forms beside the attention were written for the DSpark verify,
  whose rows are one session's consecutive positions, so the indexer's query
  took its rope at `pos0 + i` and `ds41_attention_rows` refused a batch whose
  rows sit at unrelated positions: each session ran the indexer's query and
  weights (8 layers) and the compressor's kv and score projections (4 layers)
  a row at a time, each row reading those weights on its own. The rows now
  take those projections over every row at once (`ds41_select_rows`), the
  rope at each row's own position (`ds4_gpu_dsv41_rope_rows_at`), and each
  row's publish and selection skip their own projection; what reads a
  session's own caches stays a row at a time. The Engram layers' rows form
  (`ds41_engram_rows`) asked that every row hold the same norm tensor, which
  only one session's verify rows do (each session's graph loads its own copy
  of the norms), so a batch of sessions read the 6144 x 25600 projection,
  157 MB in E4M3, once a row; it now reads the first row's copy, the same
  bytes. The selection's projections over the rows are a batch of sessions'
  only (`ds41_rows_own_state`: every row its own window): one session's
  DSpark verify rows, on the layers its rows attention refuses, project a row
  at a time as before, and `DS4_METAL_V41_FUSE_OFF=rowsloops` sends the batch's
  back too. `DS4_METAL_DISABLE_V41_BATCH_ROWS=1` sends a batch of sessions'
  Engram rows and projections back to a row at a time and leaves one
  session's verify rows as they were; `test-deepseek41-batch-rows` holds 2 to
  8 sessions batched to each alone, bit for bit. A family tells whether its
  batch has the cost by asking, for each per-row call its batch makes, whether
  it reads weights: only work over a session's own caches has to stay a row
  at a time.
- **Work over each session's own caches runs side by side from tapes.** A
  session batch's front, pool, publish, scores, top-k and heads read and
  write the session's own window, caches and pool state, so they had run as
  each row's one-row dispatches, one after another: small dispatches in
  series, a few a layer for each further row. Each row's attention is now
  recorded into a tape of its own (`ds4_gpu_tape_begin_row`: each dispatch's
  pipeline, argument bytes and buffer offsets, and for every row past the
  first its own copy of the kernels' scratch) and the rows' tapes replay
  together, every row's step k between one buffer barrier and the next
  (`ds4_gpu_tapes_replay`, as V4's verify rows run), so each row is its
  one-row dispatches' bits by construction. A blit cannot be recorded and
  would run ahead of the tape, so the ratio-1 latent copy runs over the rows
  before recording (`ds41_select_rows`) and the pool keeps its last even row
  with a compute copy (`kernel_copy4_f4`, in `ds4_gpu_dsv41_pool2`). Rows of
  one session (a verify) stay a row at a time: they share a window and a pool
  state. A row that cannot be recorded sends the layer's rows back to a row at
  a time; `DS4_METAL_DISABLE_V41_BATCH_TAPES=1` does it for every layer. A
  family tells whether its batch has the cost by counting the dispatches its
  batch makes a row at a time over sessions' own state: those want tapes, not
  a rows kernel.
- **A rows kernel with its own sum is exact only at the counts it was tried
  at.** The router's BF16 rows (`kernel_mul_mv_bf16w_f32_4_tokN`, every
  token's sum in one threadgroup, each count compiled apart from the one-row
  kernel) were the same kind of per-count kernel as the E4M3 tok form that
  parted at 8 rows of the Engram projection (one BF16 ulp in the residual,
  the M5 Max, 2026-10-31), and unverified at 8. They now run the one-row
  kernel's own code over a grid whose fastest axis is the row
  (`kernel_mul_mv_bf16w_f32_4_rows`), so the threadgroups that read one
  weight block for every row run side by side and each row is the one-row
  kernel's bits by construction, at every count by one kernel. It reaches
  every family whose router rows take a BF16 copy: by default V4.1's session
  batch and verify, GLM-5.3 Flash's verify window and session batch and
  Qwen3.8's 2-8-row router passes, and Muse Spark's opt-in rows step
  (`test-core-bf16w-rows`, `test-muse-batch-rows`). A rows form is checked at
  every count its batch can send, 8 included.

### What the app passes

- **`off` arrives as `0`.** The Models screen's switches reach the engine as
  environment variables, `on` as 1 and `off` as 0, so a switch that tests
  only whether its variable is set turns on when the operator turns it off
  (2026-10-14: Qwen3.8's attention split, twelve gates a token). A switch reads
  its value.
- **The app's default can override the family's.** The MTP chain became
  GLM-5.3 Flash's drafter on one machine (2026-10-15), but the supervisor
  offers the DFlash file to every GLM-5.3 Flash entry, and loading it cleared
  the engine's MTP flag ("DFlash replaces the built-in MTP for this run")
  before any session could choose the chain, so no launch through the app
  ran it. On the Studio (2026-10-17, A B A B) DFlash decoded 54.3 / 52.3 t/s
  at 8K / 32K and the chain 67.7 / 61.4, with the same texts. The engine now
  declines the drafter at load wherever the chain drafts and says "DFlash:
  not used" (`DS4_GLM_MTP_DEPTH`). A default is believed only once the
  engine's own line, in a launch through the app, says that path ran.
- **The planner must see the new model.** A full balance table dropped every
  run of a model added after it filled (2026-10-17), a speculative run's ~110
  passes never reached the 256-pass cadence of its balance line (2026-10-17),
  and a 516-byte record read as absent through a 512-byte buffer (2026-10-14).
  Each showed as the same line, "no measured run of <model> yet", and an
  even split forever. After a new family's first launches on the pair, the
  planner's log names a measured run.

### Kernels in the shared layer

The measured choices of the core's kernels, which every family that reaches
them inherits.

- **A projection of another format joins a dispatch by its own function,
  not by a slot of the other's kernel.** Muse Spark's k, v and gate
  projections were one dispatch (`ds4_gpu_matmul_q8_0_multi_decode_tensor`,
  `kernel_mul_mv_q8_0_f32_multi3`) and its q projection, which reads the same
  row, a second one, because the published file stores q as Q6_K and that
  kernel walks Q8_0 blocks: a fourth slot in it would have joined q on no
  file the release runs, and would have changed the kernel GLM-5.3 runs its
  KDA and low-rank projections on (`ds4_glm53.c`, three callers). The join
  that does it (`ds4_gpu_matmul_join_decode_tensor`, 2026-11-09) is a kernel
  of its own whose threadgroups call each format's one-row function. What
  made it possible is where each format's simdgroups stand in the sum: a
  Q8_0 row's walk is split across the threadgroup's simdgroups, so their
  count is arithmetic and the join takes the Q8_0 dispatch's four; a Q6_K
  simdgroup sums its two rows alone and the count only says which rows it
  takes, so the Q6_K rows run at four where their own dispatch has two.
  That is a reading of the source, and under fast math a reading is not a
  proof: `make test-muse-kernels` holds it, and a GPU where its line fails
  runs `DS4_METAL_DISABLE_MUSE_QKVG_ONE_DISPATCH=1`. Not joined: a Q4_K or
  Q5_K q (the `DenseQ4K` recipe's file, whose gate is Q4_K too, so its k and
  v alone are Q8_0), whose one-row kernels have their own simdgroup counts
  and rows a threadgroup and no test here; the q norm, the k norm and the
  rotary step after them, which read the projections' outputs and so cannot
  be the same dispatch without a barrier across threadgroups; and a prompt's
  rows, which run on the tensor units.
- **Few-token BF16 matvecs read each weight once.** The decode BF16 kernel
  gave every token its own threadgroups, so a two-token call read the matrix
  twice, and on an M5 Ultra the second read came from memory again: an MTP
  verify paid its BF16 projections twice. The wide kernel
  (`kernel_core_mul_mv_bf16_f32_wide_t`, up to eight tokens) has one
  simdgroup own its rows for every token: on an M5 Ultra (by 2026-10-09), on
  matrices too large for the cache, one token ran at the old kernel's
  bandwidth and a second cost nothing where it had cost 1.4x to 2x. One row a simdgroup and
  eight simdgroups a threadgroup measured fastest there, against two and four
  rows a simdgroup and four and sixteen simdgroups. Its sums agree with the
  one-token kernel to rounding, not bit for bit.
- **BF16 rows on the tensor units, by width.** The vision encoders' BF16 rows
  (32 and more) run on the direct-RHS TensorOps GEMM: in the app a 1,792 x
  1,792 image encoded in 1.55 s against 1.89 on GLM-5.3 and 0.29 against 0.32
  on V4, the vision fixtures 6/6 either way (2026-10-17). Timed alone on the M5
  Max at GLM-5.3 Flash's shapes: 128 -> 8192 and 1536 -> 4096 2-3x faster at
  every row count; 4096 -> 128 and 4096 -> 64 24-53% faster at 32-row tiles,
  but 128-row tiles leave 4096 -> 64 sixteen threadgroups and 30% slower, so
  outputs of 128 rows or fewer take 32-row tiles. Rows past the last group of
  32 take the simdgroup kernel, a second pass over the weights, which pays for
  wide matrices (50-63% faster with a 16-row tail) and not narrow ones (23-95%
  slower), which then run whole on the simdgroup kernel. A text prefill first
  kept the simdgroup kernel: the float-RHS form moved no time (8K 5.19 s
  either way) and the long fixture 0.66336 -> 0.66853. On the
  core's tile kernel with half activations it paid (2026-10-17): the
  Q4_K-AttnQ8 file 8K 4.378 -> 4.32 s, 32K 19.35 -> 19.15, the long fixture
  0.66916 -> 0.66492 (Q2 0.82198 -> 0.81564); `DS4_GLM53_BF16_CORE=0` keeps
  the simdgroup kernel for text. A verify's few rows keep their matvec.
- **The dense matmul reads half activations, on the kernel each shape
  prefers.** The tensor kernels once read float activations for no accuracy
  anyone measured; a half RHS was 7-19% faster on the same tiles (M5 Max,
  GLM's dense shapes, 2026-10-17), and it is what MLX feeds its own NAX kernels. The tile
  kernel and the direct-RHS kernel compute the same values; timed alone at
  GLM-5.3's dense shapes, 2048-8192 rows, weights streamed from memory
  (2026-10-17), the tile kernel was faster at every shape on the M5 Ultra
  (12-37% under the float kernel it replaced) and on the M5 Max where K is at
  most the output width, up to 11% slower where K is two to four times it
  (16384 -> 4096). `DS4_CORE_MM_KERNEL=rhs|tile` forces one. The direct-RHS
  kernel keeps 128-token tiles: a 64-token retest was neutral or slower.
  TensorOps needs whole 64-row tiles: a substantial final chunk computes
  harmless extra rows where the caller's workspace covers them, and a small
  tail stays on the legacy kernel, where padding costs more than the faster
  arithmetic saves.
- **Row tilings that are free of the arithmetic are measured, not reasoned.**
  A Q4_K decode row's lanes walk the same blocks in the same order whatever
  its neighbours, so simdgroups a threadgroup and rows a simdgroup
  (`DS4_METAL_Q4_MV_NSG`, `DS4_METAL_Q4_MV_NR0`, the original 2 x 2 by
  default) and the Q2_K down's simdgroups (`DS4_METAL_Q2_DOWN_NSG`) are speed
  choices only. A count that splits a row's K walk is not (the Q8_0 matvec,
  under "Tensor splits"). Eight output rows a threadgroup for the verify rows'
  Q8 matvecs (`DS4_VERIFY_ROWS_R8=1`) was slower on the M5 Ultra (50.8 against
  40.6 ms for a 6-row verify, 2026-10-10): fewer threadgroups set the pace, not the
  re-read inputs; and slower there even for the 129,280-wide head
  (`DS4_VERIFY_ROWS_R8_MIN_OUT`). That run sized its threadgroup memory for one
  row while the kernel writes a row's worth per row; sized right and timed alone
  (`make test-core-q8-rows`, 2026-10-31) it was still slower from three rows at
  every shape on the M5 Ultra and at all but DFlash's fc (20480 -> 4096, 1.20x
  at four rows) on the M5 Max, and 0.71-1.16x at two. Kept for other GPUs.
- **Five to eight Q6_K rows stay a grid row each.** Two to four rows read each
  block once (`kernel_mul_mv_q6_K_dense_tok<T>_f32`, every row the one-row
  kernel's value). At five and six rows, every row's slice held, the 4096 ->
  8192 call went on the M5 Max from the grid's 158 and 186 us to 140 and 181,
  and on the M5 Ultra from 98 and 112 to 101 and 123 (A B B A, 2026-10-26); at
  seven and eight it was slower on the Max too (251 and 349 against 215 and
  244).
- **Two to four Q4_K rows stay on the grid.** A read-once kernel for two to
  four rows of Q4_K gave the one-row kernel's values bit for bit and was
  slower: 309 against 386 GB/s on the M5 Max (2026-10-15). The rows' inputs
  cost registers, and the grid's second read of a block comes from cache. So
  Q4_K keeps the grid (`DS4_METAL_Q4_MV_NR0`), where Q6_K takes its read-once
  kernel (`kernel_mul_mv_q6_K_dense_tok`).
- **The routed tiles' widths and scopes, by machine.** The whole-threadgroup
  gate/up tiles reached 58 TFLOPS at 8,192 rows on the M5 Ultra (2026-10-15) where MLX's
  gather_qmm, built at simdgroup scope, reached 88-95; at simdgroup scope
  (the default; `DS4_QWEN4_MOE_MID_NAXSG=0` keeps the others) a threadgroup
  takes 32 rows rather than 64 over four simdgroups: the same bits, twice the
  threadgroups at half the threadgroup memory, the routed block 0.9-1.7%
  faster on the M5 Ultra at 2,048-8,192 rows of both families' shapes and flat
  on the M5 Max. A Q4_K step staged with each nibble byte and super-block
  header read once and half4 stores: the same bits, the routed block 11%
  faster at GLM-5.3 Flash's shape on the M5 Ultra and 7.5% at Qwen3.8's
  (`DS4_QWEN4_MOE_Q4K_VEC=0`). On the M5 Ultra the 32-token gate/up tile beats
  the 64-token one at every Q4_K shape measured (GLM-5.3 Flash's routed block
  16.1 ms for 2,048 rows against 19.3, the same bits: half the accumulators,
  and the narrower tile drops the tail dispatch for Qwen3.8's experts, most of
  which get fewer than 64 rows); on the M5 Max the 64-token tile stays (the
  32 was 5% slower; `DS4_QWEN4_MOE_MID_NAX_WIDTH=64`). On M5, 64-token gate/up
  and down tiles for the Q4_K / MXFP4 pack at chunk-sized batches, measured on
  the M5 Max. Large routed batches spread over more independent tiles on the
  M3 Ultra (gate/up and down) and on M5 (gate/up; the down tiles measured
  flat). One row a SIMD group improves single-token decode and the two-row MTP
  verify on the M3 Ultra without changing the dot-product order; M5 measured
  four groups a threadgroup for both.
- **Grid order can bring rows that share an expert together; it did not need
  to bring their bytes.** Rows of a verify pick the same expert about a quarter
  of the time; with the row group fastest in the grid, the threadgroups reading
  the same expert rows were a whole sweep apart, so the pair kernel takes the
  (token, slot) pair as the fastest index
  (`kernel_core_moe_q4_K_pair_swiglu4_pairmajor_f32`, bit for bit the same).
  Reading each shared expert once inside one threadgroup gained nothing more:
  on the M5 Ultra these kernels are bound by their arithmetic, not their
  bytes.
- **Grouping a verify block's rows by expert, each distinct expert read
  once, did not pay on the M5 Ultra.** Timed alone on the Studio
  (2026-11-15), every form bit for bit today's: GLM-5.3 Flash's today's
  one-pair-a-threadgroup kernels already got cheaper as picks repeated (8
  rows: gate/up 561.4 -> 347.1 us a layer, down 299.4 -> 205.5, from none to
  three quarters repeating), and the grouped gate/up was faster only at 2 rows
  with half the picks repeating (148.7 -> 129.4) and slower everywhere else,
  2.7x at 8 rows (561.4 against 1510.9); its first two-phase down parted from
  today's by one ulp. DeepSeek V4.1's grouped forms were slower at every row
  count and overlap (8 rows, 48 of 48 distinct: 539.1 today against 710.2
  with gate/up shared and 1356.0 with both), and today's time barely moved
  with overlap (539.1 -> 528.6 us at 8 rows), so those kernels are bound by
  their arithmetic. Neither form is in the tree (the branches were not
  landed). A further attempt is worth timing only once a family's expert
  kernels are bound by their bytes at rows, which its today's time falling
  with overlap shows, and only with a grouping that keeps one pair a
  threadgroup's grid width and the one-row sum order.
- **What lost and stays opt-in.** The grouped Q4 expert path keeps the
  selected ids on the GPU but walks every expert window in the layer, far
  slower on the PRO Q4 file than the active selected-slot path. The
  full-tensor Q4 id path, the closest analogue to IQ2's, binds multi-GiB
  routed tensors, and even with per-layer command boundaries was much slower
  than binding only the six active experts on the M3 Ultra.
- **Attention widths measured where a guess would have gone the other way.**
  The vision encoders' bidirectional attention gives a simdgroup NB blocks of
  8 query rows; two blocks spilled registers and ran 7x slower on the M5 Max
  (2026-10-17).
  The
  flash attention keeps 32 groups: 8 groups at 128 keys saved 1 us in the
  attention and made the concurrent FFN block after it ~50 us slower
  (unexplained, measured; `DS4_METAL_FLASH_NWG` for experiments). One token of
  the 24-head, 2-kv-head shape takes a kv head's q heads in groups of four,
  each group its threadgroup, every head's keys in the same order into the
  same partial layout, so the arithmetic is the ungrouped kernel's; measured
  on the M5 Ultra, other devices keep twelve (`DS4_QWEN4_ATTN_QUERY_GROUP=12`
  is the rollback; not a tensor world's kv window). The split chain's merge
  with one thread a dimension (`DS4_QWEN4_ATTN_MERGE_WIDE`) and the indexer's
  staged queries with vector key loads (`DS4_QWEN4_IDX_SCORE_VEC`) were
  measured on M5; other devices keep the simdgroup merge and the scalar
  scorer.
- **The stable sigmoid only where it was measured.** `1/(1+exp(-z))`
  overflows for large negative z, so the standalone HC split and Sinkhorn
  path, and V4.1's fused seam split (the PREV path of `ds4_hc_rms_norm_mix_cluster2_pre_norm_body` and `ds4_hc_prev_mix_split_folded`), take the `0.5*tanh(z/2)+0.5` form by default; `DS4_METAL_HC_STABLE=0` keeps the exp form. The other fused HC decode kernels keep the inline exp form: routed through the tanh form they produced non-finite logits on the M5 Max.
- **A last-group reduction publishes through atomics.** GLM-5.3's
  one-dispatch hyper-connection hand-off has every threadgroup publish its
  partial dots and sum of squares and the last to count in add them. Plain
  stores published behind a seq_cst fence and a relaxed count were measured
  stale in the last group (the norm read a sum of squares short by a group);
  device atomics stored and loaded relaxed were not (MSL 6.16.1.3, 6.16.3).
  It scales each row's dot by the norm once, where the two-launch chain
  scales each element, so its mixes agree with the chain to rounding, not bit
  for bit.
- **On the M5 Ultra a device fence does not carry plain stores between the
  two dies.** The router's logits were written with plain stores behind a
  device fence and read by threadgroups on the other die, and the M5 Ultra
  gave a different greedy text on every run (2026-10-10). The logits now
  cross as device atomics stored and loaded relaxed (`atomic_store_explicit`
  / `atomic_load_explicit` with `memory_order_relaxed` on `logit_bits` in
  `core_moe.metal` and `core_moe_vec.metal`), and the M5 Ultra then gave one
  text in 6 of 6 runs. Any kernel whose threadgroups hand values to one
  another through device memory needs the same: a text that differs from run
  to run on the Ultra but not on the Max is this fault.
- **A bfloat stream rounds to nearest even on the M5.** MSL 8.2 allows a
  bfloat store to round to nearest even or toward zero; the M5 measured
  nearest even (2026-10-18), and `test_stream_bf16` holds the stream kernels
  to it.
- **The engine's queue goes cold after about 3 s idle.** Measured on the M5
  Max (macOS 26): the next command buffer on a queue idle ~3 s starts 600-800
  ms late (the driver drops and rebuilds the process's GPU mappings, 76-145 GB
  of no-copy model views), and work on other queues does not prevent it. One
  1 KB kernel every 200 ms on the engine's queue keeps the mappings at no
  measurable cost: once a second left the M5 Ultra (macOS 27) a buffer
  starting 0.9-20 s late in 3 of 20 new prompts (GLM-5.3 Flash Q4's 177 GB,
  Qwen3.8's 71 GB), 200 and 100 ms none in 40, the prefill the same
  (2026-10-17); with none, every GLM-5.3 prompt lost 1.45 s
  (`DS4_METAL_QUEUE_KEEPALIVE_MS`, `DS4_METAL_DISABLE_QUEUE_KEEPALIVE=1`). A
  command buffer's start delay is timed from before its commit, so a commit
  blocked at the queue's in-flight limit reads as a late start; the commit's
  own duration and the pending count tell the two apart.
- **The streaming cache's two choices.** A split routed pass pays an extra
  command stage and a second expert bind, worth it when several experts miss
  and their SSD reads hide behind resident work; from three misses it splits,
  and with one or two a single pass is faster. One global victim scan per
  selected miss is measurable for GLM Q2-size slots, but batching larger
  Q4-size slots regressed short decode on M5, so slots over 16 MiB keep the
  single-victim path.
- **A bench measures itself first.** The first session that reaches a
  context length pays first-use costs on its buffers for every chunk after
  the first (-25% on an M5 Max), so a prefill bench walks the whole prefix
  untimed once. Two processes are not an A/B: each pays a different price to
  make 70 GiB of weights resident against what the last run left cached, and
  the GPU's heat drifts over a long sweep; alternating the arms in ABBA blocks
  on the same prefilled sessions inside one engine cancels both.
- **The IQ2_XXS pair is held by its grid-table gathers.** On the M5 Ultra
  (2026-10-15) the routed IQ2_XXS gate/up spent about 12 of its 50 us a call
  on gathers from the grid table (`kernel_mul_mv_iq2_xxs_pair_f32_impl`). A
  sign-mask decode, constant-memory tables and a smaller sign table were each
  slower, and reading the grid through a texture gave the same products and
  was 11-13% slower on the M5 Max than threadgroup memory. A new family with
  IQ2_XXS experts does not retry these without a new reason.
- **Muse Spark's IQ2_XXS experts at rows are held by the format's walk, not
  by repeated experts.** On the Studio (2026-11-15) the kernels' own walk
  over the IQ2_XXS bytes with nothing computed took 91.7 + 52.2 us a layer
  where Q8_0 matvecs of the same bytes took 69.8 + 41.1, so the read pattern
  holds the pair to about 144 us a layer against 170.6 shipped; only the down
  with its tables read in place was shorter (5.9 us a layer, the same bits).
  On the MacBook Pro (an M5 Max, the same day) four rows cost 4.4 to 4.6
  times one row whether each row picked its own eight experts or every row
  the same eight (gate/up 868.5 / 875.2 against 189.3 / 188.3 us), so
  sharing experts across rows has nothing to save on that chip.
- **Few-row matrix kernels on 8x8 simdgroup matrices matter only past four
  rows.** llama.cpp's `mul_mv_mma`, ported and timed alone on the Studio
  (2026-11-15, not landed), took the same time at every row count: slower
  than the tok forms at 2 to 4 rows (Qwen3.8 qkv 38.7 against 34.1 us at 2),
  faster from 5 to 7 rows and 1.2x to 1.9x at 8 (qkv 36.7 against 47.9; GLM-5.3
  Flash attention output 84.2 against 149.8); its generic Q6_K path was slower
  at every row count (Muse Spark 8192x8192 344.8 against 74.8 at 2 rows). Its
  largest difference from the one-row result was 1.8e-7 to 2.9e-7 of a row's
  largest output. So they are worth taking only for a verify window that runs
  past four rows, and taking them changes the reduction order: the quality
  budget's case, not the exact one.
- **A down that sums its slots in each thread runs at half the per-slot
  rate.** DeepSeek V4's routed down-and-sum walked its six slots inside each
  thread and moved about 560 GB/s, against about 1,160 for the per-slot down
  on the M5 Ultra (2026-10-15). A down that sums its slots in its own
  dispatch, at the per-slot down's parallelism (`kernel_core_moe_sum6_f32`),
  took V4's call from 71.67 to 60.70 us and gave GLM's the same bits. A
  family tells whether it has the cost by timing its down-and-sum alone
  against its bytes, beside the per-slot down.
- **V4.1's routed Q2_K down a simdgroup a slot did not keep the in-thread
  sum's bits** (2026-11-01, 2026-11-07). V4.1's one-row decode moved its Q2_K
  down at about 570 GB/s against about 880 for the gate/up pair (the Studio's
  2026-10-31 timeline, about 0.2 ms a token), the cost the entry above names
  for V4. Giving each slot its own simdgroup, storing each lane's per-block
  terms in threadgroup memory and adding them in the old kernel's order (slot,
  block, row) parted from the in-thread kernel: 2,848 of 5,120 words at one
  row, up to 2,304 units in the last place, and from two rows on up to 196,608
  to 589,824 units, on both chips. Six forms of the adding phase compiled with
  contraction off and safe math (every product and add apart, each one fused
  alone, both fused) parted the same way on the M5 Max (2026-11-07). It was
  not adopted. A per-slot down that sums in a dispatch of its own changes the
  order of adding, so it is scored as an output change, as V4's was.
- **Double-buffering the expert tiles' stage beside the matmul gained
  nothing** (2026-10-15).
- **Decoding the IQ2_XXS and Q2_K expert tiles in registers did not pay**
  (2026-10-31, 2026-11-07). The routed prefill tiles stage each weight through
  threadgroup memory: decoded to float, stored as half, two barriers every 64
  values of K. Decoding a thread's share of a step in registers into a
  double-buffered copy of the staged tile, then running the staged tile's own
  tensor-op calls, gave the same bits at every family's expert shape from 33
  to 8,192 rows. For the gate/up it lost on every shape: on the M5 Ultra V4.1
  Q2's IQ2_XXS gate/up went from 10.49 to 17.51 ms at 2,048 rows and from
  29.11 to 45.41 at 8,192 (the double buffer took the tile's threadgroup
  memory from 8 to 16 KiB over 64 threads, read from the code, not measured).
  For the down it did not hold across chips: on the M5 Ultra V4.1 Q2's Q2_K
  down went from 14.62 to 13.94 ms at 8,192 rows (2026-10-31), on the M5 Max
  from 43.31 to 45.47, while GLM-5.3's Q2_K down went from 70.11 to 65.37
  (2026-11-07, medians of eight ABBA passes each). The down is about a third
  of the routed tiles' time, and those tiles were 38.6% of V4.1's 8K prefill
  on the Studio, so the best reading is about half a percent of a prefill. A
  first version that filled the tensor op's operands by hand parted from the
  staged tiles by an ulp: a tile that must give another's bits makes that
  tile's own tensor-op calls.
- **Bounding the radix top-k's slot loads did not pay** (2026-10-31).
  `kernel_core_indexer_topk_radix` loads sixteen slots a thread a pass. A
  build that loaded min(16, ceil(n/threads)) instead, its loops kept at
  sixteen and breaking at the bound so the slots stayed in registers, gave
  byte-equal selections over NaN-poisoned outputs, but DeepSeek V4 alone on
  the M5 Ultra decoded 86.81 against 89.66 t/s at 8K with it (A B B A), and a
  landing's speed gate read V4's decode 3.1% under its anchor with it in. It
  was taken out.
- **DeepSeek V4.1's indexer scores on the core's tensor-unit kernel did not
  pay** (2026-10-31). V4.1's prefill indexer moved onto the shared NAX score
  kernel GLM-5.3's indexer runs, 32 tokens a tile. Every text, per-token score
  and layer hash stayed equal to 64K tokens, but V4.1 Q2 alone on the M5 Ultra
  prefilled 1,619 against 1,643 t/s and decoded 66.07 against 67.66 at 8K with
  it (A B B A), so it was not landed. GLM's gain on that kernel says nothing
  about another family's indexer: a family times its own indexer's share of a
  prefill timeline with and without it.
- **V4.1's verify rows scoring the index over all their rows at once was not
  finished** (2026-11-01). The verify rows scored each row's index and sorted
  its top-k in dispatches of their own, about 0.85 ms a verify (0.26 ms a
  token) on the Studio's 2026-10-31 timeline. One score dispatch over every
  row with one-row decode's four-row kernel, then one-row decode's top-k plan
  for each row, failed its kernel test on both chips at one score: -0 where
  one-row decode wrote 0 (two keys, position 509, five rows). It was not
  fixed. Past 1,024 rows one-row decode's rank kernel is not equal to itself
  on NaN scores, whose binary searches NaN breaks, so a rows path can be held
  to it bit for bit only under 1,024 rows.
- **V4.1's verify-row indexer chain grew with the context on a few rows**
  (2026-11-07). A DSpark verify step runs 2-8 rows of one session, and at each
  of the 8 index layers the indexer ran once per row, one after another: the
  index-q projection, the score over the compressed cache, layer 20's block
  candidates and the top-512. On the Studio alone (V4.1 Q2, drafted, 2.4-3 rows
  a step) it was nearly all of a step's growth with context: 33.8 ms a step at
  8.8K and 40.2 at 112K, of which `argsort_select` 0 -> 2.2 ms (24.4 calls),
  `indexer_score_one_rows4` 0 -> 1.3 ms (12.2 calls) plus its masked form 0.5,
  the top-k shuffle 0.6 and the per-row e4m3b index-q projection 1.7. Now one
  pass a layer takes all the rows: `ds41_attention_rows` projects every row's
  index query in one call, and `ds41_index_select_rows` scores the rows through
  one shared scorer (`ds4_gpu_core_indexer_score_rows_q_tensor`: rows4's grid,
  each simdgroup's keys loaded once, an outer loop over the query rows whose
  body is rows4's, -inf past each row's visible count), then takes layer 20's
  blocks, the mask and the 512-pick for all rows; a refusal at any step falls
  back to the per-row select. That is the attempt above, finished with a scorer
  of its own: each row's scores and picks are the one-row chain's bits
  (`test_deepseek41_metal --index-verify-rows`). It is the default;
  `DS4_V41_VERIFY_INDEX_ROWS=0` restores the per-row chain. Measured
  2026-11-08 on the V4.1 MXFP4 pair (Mac Studio M5 Ultra and MacBook Pro M5
  Max), Benchmark, temperature 0, four arms off/on/off/on: decode gained 9.7%
  at 32K code, 8.2% at 128K code, 4.6% at 32K prose and 3.0% at 8K code (gains
  of the means; 8K and 128K prose inside the 8% run-to-run spread), every text
  and draft count equal; code prompts keep about 2.8 drafts a step against
  prose's 0.7, so they verify more rows. A family tells it has the cost from a
  verify step whose time grows with context while its rows are few, and from
  the per-row calls in its timeline: a score, an argsort and a top-k named once
  a row where its neighbour names one call. What cost two weeks: the rows
  projection refused unless `indexer_proj` was Q8_0, a guard so the rows matvec
  never took a form the one-row call does not, and every V4.1 file's
  `indexer_proj` is F16 (the loader requires it), so the rows projection never
  ran on any V4.1 file from 2026-10-25, when it was written, to 2026-11-08, and
  the one-pass select written on it on 2026-11-07 was never reached until the
  fix, while the kernel test (which calls the GPU functions directly) and the
  long-path gate both passed. Only the engine's own once-a-process line
  showed it: "verify rows attend in one rows attention a layer" printed on
  every launch, "verify rows pick their compressed rows in one indexer pass a
  layer" never. A path that announces itself is checked by its line on a real
  launch before it is measured or landed.
- **The DeepSeek families' prefill indexed attention paid on the tensor units**
  (2026-11-01). The window plus 512 selected rows at head dim 512 went from the
  heads16 dual kernel (heads8's bits) to `kernel_core_indexed_mixed_attention_nax`,
  a new reduction order scored under the quality budget: V4.1 Q2 alone on the
  M5 Ultra read 0.44334 against 0.44482 nats a token on its six official sets
  (0.33% better, paired standard error 0.14%), and prefilled 1,211 / 1,884 /
  2,483 t/s against 1,084 / 1,656 / 2,142 at 2K / 8K / 32K; V4 alone on the
  M5 Max scored its official set the same to five places. Where the attention
  is the large share of a long prefill, a family times its own split of it on
  the tensor units before keeping the exact kernel.
- **A grid of one-row matvecs reads the weight once per row.** V4.1's
  compressor and indexer projections keep one-row decode's bits in prefill by
  running the one-row F16 matvec once per row as a grid, so a 1,032-row chunk
  walked the whole 5,120-wide weight 1,032 times: on the Studio's 8K prefill
  (2026-10-31, encoder timeline) `kernel_mul_mv_f16_f32_4` took 11.6% of the
  prefill in 105 calls of 5-6 ms. The rows form
  (`kernel_mul_mv_f16_f32_4_rows<R>`) holds a weight block in registers for
  eight rows and gives each row the one-row kernel's walk and reduction. At
  2,048 rows on the M5 Ultra (2026-10-31, the kernel test) it ran 1.83x the
  grid at 5120 -> 512 (the M5 Max 1.86x), 1.98x at 4096 -> 1024, 2.21x at
  1280 -> 4096, 1.58x at 20480 -> 24 and 1.37x at 5120 -> 32, every float
  the one-row call's. The outputs a threadgroup owns set the gain as much as
  the rows do, since every threadgroup reads its rows' activations whole: one
  output a threadgroup gained 1.08x (the M5 Max). Four gained 2.68x at
  5120 -> 512 but parted from the one-row bits wherever the width was 5,120
  or more (264 of 1,024 floats at two rows, the first five ulps apart; at
  4,096 and below it matched), on
  both chips, from the same per-row expression as two: under fast math only
  the kernel test says which grouping is exact. What did not pay: running the
  one-row kernel's own body once per row, weights re-read from cache, was
  exact at every grouping and no faster than two outputs in registers
  (1.73x at 5120 -> 512). A family tells
  whether it has the cost by looking for a matvec whose grid's second
  dimension is the row count: each threadgroup there reads a whole weight
  row for one activation row.
- **A verify-row kernel is chosen from its own time at the callers' shapes,
  rows and GPUs, not from a timeline.** An encoder timeline of GLM-5.3 Flash's
  32K decode on the M5 Ultra (2026-10-31) gave a layer's three 3-row kda
  projections (4096 -> 8192) 228 us against one-row decode's fused 100.3, so a
  Q8_0 rows kernel was written that holds each weight block in registers for
  every row. Timed alone (`make test-core-q8-rows`, the same day), the
  multi-token kernel it was to replace ran those 3 rows in 35.5 us against
  one row's 26.6, and beat every tiling of the new kernel at two to four rows
  in all but six of the 117 shape and row counts a GPU ran (five on the Max,
  one on the Ultra); the timeline's span was not the kernel's time. The new
  kernel won where K is long or the output is a head, at eight rows on both
  and at four on the Max, where the multi-token kernel's time grows with the
  rows faster than the new kernel's (eight rows of GLM-5.3 Flash's head: the
  Max 4.16 -> 2.51 ms, the Ultra 1.44 ->
  1.01), and the Ultra's winning set is narrower than the Max's (8192 -> 4096
  at eight rows: 0.95x against 1.38x). So a family's verify-row kernel is timed
  alone at each shape and row count its callers run, on each GPU, before a
  dispatch is chosen, and the choice is a table of those times
  (SHARED_GPU_LAYER.md, the verify window).

### DeepSeek V4

- **Decode selects from the same point prefill does.** V4's decode attended every compressed row up to
  1,024 (`metal_graph_decode_indexer_sparse_threshold`), because scanning them was faster than scoring and
  sorting around a 2K frontier; prefill selects the model's top 512 from 513 rows on. Between the two a
  decode step attended up to twice the rows the model chooses, so a prompt of ~2K-4K tokens decoded
  differently from how it scored (antirez/ds4 43a91aa). The threshold now defaults to the model's top-k;
  `DS4_METAL_DECODE_INDEXER_SPARSE_THRESHOLD=1024` brings the old path back for A/B. A speed threshold
  that changes which rows attention reads is a model change, not a kernel choice: a family checks that its
  decode, prefill and verify select at the same row counts.
- **A fusion's simdgroup count is part of its arithmetic.** A one-token step
  fuses a compressed layer's q_a/kv pair with its compressor projections
  (`kernel_core_qkv_pair_quad_compressor_store_q8_0`), which walks q_a/kv with
  four simdgroups, while the plain Q8_0 kernels took two on a world of two:
  the pair's step and a verify row parted by an ulp (q_lora and KVraw max
  |d| 2.98e-08, the layer's input equal), and every verifier parted from
  plain decoding where a near tie fell; with the fusion off everywhere they
  agreed (2026-10-13). A verify row of a fused layer forces
  the fused kernel's count (`DS4_V4_FUSED_QKV_NSG`). A tensor world fuses too
  (`DS4_V4_TP_FUSED_QKV=0` keeps it unfused): the pair ran one token a step at
  65.3 t/s against 63.4-63.9 unfused, one text, and scored v4-long8 0.32597
  (the Studio alone 0.32777; 2026-10-14).
- **The exact verifier on a tensor world.** The choices that hold only with an
  exact verifier (the seed in the block, no short-draft fallback, no proposal
  scheduler, the drafter's verified ring at a cycle with no verify, the
  sampled seed through the opportunistic path) had followed "one machine", so
  a DSpark cycle on the pair decoded its seed alone, a whole decode pass and
  its gates, before the block, and the scheduler and the ring's gaps left 179
  of 339 cycles with no draft (avg_accept 0.457 against the Studio alone's
  1.820, 2026-10-13). They follow the verifier now
  (`ds4_session_dspark_exact_verifier`; the leader decides), on by default
  since the tensor step stopped fusing its q_a/kv: the pair's plain decoding,
  this verifier and the one-token checks wrote one text, and this
  verifier was the faster (59.9 / 71.7 / 83.4 t/s against 52.7 / 58.1 / 64.6;
  `DS4_DSPARK_TP_EXACT=0`).
- **DSpark's knobs on Metal's exact verifier.** Its rows cost about a quarter
  of a decode, and a 0.8 confidence threshold measured best (M5 Ultra,
  2026-10-10: 98.5 t/s; 0.6 82.4, 0.9 79.6, plain decode 67.1, the same text). A greedy
  request does not draft again after the seed's decode (103.5 against 105.0
  t/s); a sampled one does (98.3 against 92.2, six seeds at temperature 1;
  `DS4_DSPARK_REPROPOSE`). A short block is cheaper than decoding its seed
  alone (98.6 against 83.7 with the fallback), and a skipped proposal costs
  more than it saves (95.4 against 98.5). A sampled request keeps drafts only
  while they are the target's greedy tokens, so they stop sooner, and 0.7
  measured best there (four seeds, 102.0 t/s against 96.6 at 0.8, 64.4
  without DSpark). Greedy drafts stop by a cumulative rule: each position is
  kept with probability sigmoid(-1.4249 + 1.2012 x the confidence logit),
  fitted to the exact verifier's verdicts on 7K tokens of C source and 8K of
  Italian prose (the confidence head alone is overconfident: its 0.8-0.9 band
  was kept 59 to 68% of the time), and the draft goes on while the chance
  that every position so far is kept stays at 0.3 or more, about a verify
  row's cost over a kept token's saving; sampled requests measured faster at
  the 0.7 threshold (107.0 against 103.8 t/s, six seeds). A threshold given
  with `--dspark-confidence` holds for both and keeps the per-position rule
  (`DS4_DSPARK_STOP=threshold`, `DS4_DSPARK_CUM_TAU`).
- **A tensor DSpark block, step by step.** Each measured through the app on
  the pair, A B B A, the texts equal:
  - The worker's rollback snapshot is left out on the rows path, whose commit
    never reads it: the leader's barrier fell from 1.21-1.27 ms a block to
    0.21-0.22 and V4 decoded 92.2 t/s against 90.2 (+2.2%, 12 of 12 texts);
    at three ranks the barrier fell from 0.68-0.72 ms to 0.11-0.14 and V4
    decoded 48.3 against 45.8 (+5.5%, 9 of 9; 2026-10-14)
    (`DS4_DSPARK_TP_WORKER_SNAPSHOT=1` takes it).
  - The rollback frontiers are copied only where the next row emits, four
    copies a dispatch; the full capture made 12,580 blits for 64 tokens on the
    leader. Default since 2026-10-13: 81.1 -> 82.1 t/s, the score equal
    (`DS4_DSPARK_TP_LAZY_PREFIX=0`).
  - The rows' phases replayed side by side in a concurrent encoder, as the
    one-machine verifier runs them, every dispatch the serial encoding's: at
    the planner's 181,75 and 43,21 (2026-10-12), serial 64.82 and 64.77 t/s, side by side
    71.69 and 71.97 (+10.9%), 6 of 6 texts (`DS4_DSPARK_TP_TAPES=0`).
  - The rows' attention side by side with their indexers deferred: 74.81 and
    74.51 t/s against 72.28 and 71.72 (+3.7%), the worker's compute a token
    17.2 -> 16.6 ms (2026-10-12; `DS4_DSPARK_TP_SPLIT_ATTN=0`).
  - The shared-expert slice beside the routed experts, as one machine runs
    its FFN: the Studio alone with its verifier's slice serial
    (`DS4_VERIFY_ROWS_SERIAL_SHARED=1`) decoded 96.7 / 96.8 t/s against
    100.5, its decode serial 62.9 against 64.2; the pair at 163,93 / 47,17
    one token a step 66.5 / 66.8 against 65.1-65.3, with DSpark 94.4 / 98.9 /
    93.7 against 92.8 / 96.2 / 92.0, every text the serial path's, v4-long8
    0.32515 (2026-10-14; `DS4_V4_TP_PARALLEL_FFN=0`).
  - The rows' shared-expert slice and their attention projections batched
    over the block (`metal_graph_verify_rows_tp`): every row runs to its
    router, the block computes all rows' gate/up and down K-slice with the
    multi-token kernels, and each row's routed sum folds its own, about 1.9 GB less read for a four-row block
    on the Studio. On the pair (2026-10-12, warm) 61.54 / 62.64 t/s per row
    against 64.56 / 64.86 batched (+4.2%), texts equal 6 of 6
    (`DS4_DSPARK_TP_SHARED_ROWS=0` runs it per row); q_b and the attention
    output batched over the rows 64.94 / 64.70 against 61.02 / 60.99 (+6.3%),
    the Studio's compute a block 20.6 -> 18.9 ms (`DS4_DSPARK_TP_ATTN_ROWS=0`).
    The batch applies only where decode's shared slice is static, which is
    every expert file but MXFP4: there decode splits the shared expert per row
    by a rule the GPU decides from that row's routing
    (`ds4_gpu_parallel_ffn_start_split`), so a batched shared expert would not
    give decode's bits, and lanes chosen per block would group a row's sum
    differently from its one-token decode (2026-10-14). A per-token shared
    split cannot also balance a verify block exactly: the block reads the
    shared weights once for all its rows, so per-row lanes balance a row's
    arithmetic but not the block's bytes.
  - Measured and not adopted. The step checks (`DS4_DSPARK_TP_STEPS=1`,
    2026-10-12) encode a block's rows back to back as decode steps on every
    rank, each with decode's own token encode and its gates in decode's
    order, and their text equalled the one-token checks 6 of 6; but each
    drafted row still cost a whole decode pass and its 86 gates (39.4 t/s, below one row on the pair), so only a verify that batches the rows through
    each layer's weight reads gets a drafter's gain on a tensor world; the
    switch stays for the batched verify's correctness runs. The block in two
    halves, each gate's wait behind the other half's work
    (`DS4_DSPARK_TP_HALVES=1`; `=2` keeps every wait after its publish): on
    the pair at 181,75 / 43,21 (2026-10-12) the whole block decoded 70.58 t/s
    and the halves 48.07 and 52.44, texts equal. The halves hid the ~2 ms of
    exchange they were meant to hide (41.4 against 43.5 ms a block with every
    wait at once), but the kernels that read a layer's dense weights once for
    the block read them once per range (the shared slice, q_b, the compressor
    projections and the attention output): about 7 ms of GPU and 10 ms more
    host encode a block, while the whole block's exchange waits were 2 ms on
    the Studio and 4 on the MacBook Pro; a 5-row block took 46.6 ms in halves
    against 44.7 whole. Pinned at 163,93 / 45,19 (2026-10-14, 3 x 128 tokens,
    every text equal) the halves ran 73.1 / 77.7 / 82.6 t/s against the
    default's 76.6-78.0 / 90.1-90.8 / 97.0-97.6 (-12%), a range's combines in
    one dispatch (`DS4_DSPARK_TP_ROWS_COMBINE=1`) gained 0.1%, and both
    together were the same: the per-row combines the timeline had charged were
    not what a block costs, since the rows' combines were already taped side
    by side. Hiding a gate by halving the block loses while the exchange is a
    small part of the block (here a twentieth); a prefill chunk differs,
    because its kernels read each weight once per phase whatever the row
    range. The halves also found a race: both ranges of a slot wrote the
    slot's one flag word and one checksum word, and when the peer was late the
    second range's publish overwrote the first before the service thread read
    it, which then waited forever (the leader timed out with 385 of 388 rows
    in). Each range of a slot needs its own flag and its own check words.
- **Prefill in halves on a pair.** A chunk in two halves, each layer's gate of one half crossing while the other computes (its fault is under "A chunk cut into row ranges addresses each range's tensors as views of the chunk's"). Scored on a long ledger prompt with the fix: alone 0.581, the pair
  whole 0.586, in halves 0.576, the layer dumps the whole run's from layer 0;
  4.3k tokens 1,147 t/s in halves against 947 whole, 9k 1,214 against 1,056.
  On an eight-case long fixture the Studio alone scores 0.20302 twice, the pair
  whole 0.20301 at 181,75 and in halves 0.20766, which took the default off
  for a while (2026-10-13); the dumps put the first difference at layer 1, 4e-4
  at most, and the pair's own placement spread explains it (whole at 182,74
  0.21010, at 183,73 0.20632, halves at 182,74 0.20149: one expert moved
  between an M5 Max and an M5 Ultra moves the score by 0.007). On by default
  again (`DS4_TP_PREFILL_HALVES=0`). A half pays only when it is large
  enough that its kernels keep their per-row cost: in the first run where the
  halves really ran (2026-10-12) the gate waits were gone from the Studio's
  stages and the rate did not move (828 t/s against 821 whole), every kernel
  costing 20-40% more a row on 1,024 rows than on 2,048 (attention 26 -> 32
  ms, the output projection 19 -> 24, the MacBook Pro's routed experts 32 ->
  45), so a chunk splits only where each half keeps the floor's rows
  (`DS4_TP_PREFILL_HALF_MIN`). The floor is 1,024 rows a half, as
  GLM-5.3's and Qwen3.8's: at 1,536 a long prompt's last chunks never split,
  since the server syncs a 12.3k prompt to its cache's store point (10,240) and
  then the rest, so [8192, 10240) and [10240, 12288) are 2,048 rows ("not in
  halves" on both ranks). At 1,024, one pinned split, D F F D:
  1,072 t/s at 1,536 and 1,085 at 1,024, the Studio alone 1,248; at the
  planner's split 1,223 / 1,182 against 1,281 / 1,297; v4-long8 0.32004 and
  0.31895, the Studio alone 0.32777 (2026-10-14).
- **A prefill chunk's rows by work and rate.** A row's attention costs with
  its position under the causal mask and its projections do not, and the
  ranks' rates differ as their expert shares do. Halves, the faster rank on
  the lower half, left the worker three quarters of the attention work. The
  rank with the larger share takes the upper rows [k, n) and the other [0, k),
  k where the two finish together: A(1 - k^2) + D(1 - k) = r(A k^2 + D k),
  with r the share ratio and A/D the attention's weight against the per-row
  work, which grows with the chunk (about 1 at 1,040 rows)
  (`DS4_TP_PREFILL_ROWS_BALANCED=0` splits in halves). Only an uncompressed
  layer keeps the causal weight: on a compressed layer each query attends to
  its top-k of the compressed keys, so a row costs the same wherever it sits
  (on the pair, 2026-10-12, with the Studio on the upper 54% of a 2,048-row
  chunk its attention ran 23.9 ms against 23.6 on the lower half), and the
  weight is zero where the layer's compression ratio is non-zero
  (`ds4_layer_compress_ratio`): the larger share takes r times the rows
  (71/29 on that pair). Over the three steps (every chunk split, rows by
  work, then rows by rate) the pair's prefill went from 72% to 81% of the
  Studio alone, each step with texts equal. A chunk with a prefix
  (a prompt's second chunk, every chunk of a continued conversation) had run
  its attention whole on both ranks; split the same way, the pair's text the
  one machine's (2 of 2, three runs) and 741 -> 774 t/s (2026-10-12)
  (`DS4_TP_PREFILL_SPLIT_PREFIXED=0`).
- **A chunk that is not a multiple of the ratio.** A chunk ran batched only
  when it was a multiple of the compression ratio, and a prompt's last chunk
  seldom is: 925 rows ran 925 compressor updates a layer and prefilled at 586
  t/s where 928 rows ran at 838 on the same machine (2026-10-12). And the
  compressor's per-token update and its batched update round differently, a
  few FP8 decisions apart, so one machine's answer depended on the prompt's
  length modulo four: on the Studio alone (2026-10-12), every row one at a
  time against batched on one build, 2 of 8 texts were equal. A chunk now
  runs its whole groups batched from the first group boundary at or after its
  start. Ratio-4 layers batch only whole groups (the replay kernel needs
  them) and then refresh the state from the last four rows; the other ratios
  batch every row, their batch kernel writing the partial last group into
  the state itself. The rows before the boundary and after the last whole
  group run one at a time, as decode does, and the per-token store writes the
  same projected row at the same state row the batch leaves behind, so the
  state a chunk hands on does not depend on where the chunk was cut. The cuts
  are real on most prompts: the server syncs to the cache's store point
  (`kv_cache_store_len`, 2,048-aligned), a follow-up turn starts where the
  last one ended, and the engine's 4,096-row cap leaves a remainder.
  `DS4_CUDA_NO_COMPRESSOR_PREFILL_BATCH=1` runs every row one at a time (the
  A arm), and a verify that captures prefixes (`spec_capture_prefixes`) takes
  the per-row path too.
- **The dense table's cut on whole output groups.** The cut on four-head
  blocks became the default on speed alone and computed a wrong attention
  output where it cut an output group between ranks (above, "Every thread of
  a threadgroup reaches its barriers"). By halves the pair scored v4-long8
  0.32412 (2026-10-13) and by the table on whole groups (heads 0..39) 0.32530,
  both inside the Studio alone's own spread (0.32601 to 0.32777 between its
  2,048- and 4,096-row chunks), and the table's cut decoded 70.6 / 82.7 / 88.0
  t/s with DSpark against the halves' 69.1 / 78.9 / 84.2. With the
  barrier fixed, the pair at 44 heads scored 0.32712 (2026-10-14)
  (`DS4_V4_TP_TABLE_HEADS=0` cuts by halves, `DS4_V4_TP_HEAD_BLOCK` on blocks).
  The planner's attention fit reads the heads as cut (`attention_cut`): a
  table of 44 of 64 ran the Studio at 40 heads and 46 at 48, so the table's own
  fraction put two runs eight heads apart at 2/64 apart, the fit took a slope
  four times too steep and a negative fixed part, and the proportional rule
  that replaced it never reached 48 (2026-10-14: 95.2 t/s at 44,20 against
  97.1 at 46,18).
- **The shared split counted as halves.** The shared split balanced a row's
  experts as if each rank owned half of them, whatever the share table gave:
  on the pair at 171,85 the Studio's experts 128..170 counted as the MacBook
  Pro's. `DS4_TP_SHARED_SPLIT_TABLE=1` counts them by the table (the hello
  compares it), opt-in until an A/B says it pays.
- **Where decode commits its first buffers.** The decode graph's prefix
  starts on the GPU while the host encodes the rest: four layers is the
  measured point where the prefix hides useful work without starving the
  second buffer. Once the raw window is full (positions 128 to 2,048) a second
  flush after layer 12 starts the middle work soon enough to cover the early
  decode bubble, 12 measured better than 8, 16 and 20; below 128 the single
  tail is slightly faster.
- **One machine's sessions take the session rows.** V4's first native batch
  (its shared and qkv paths read once, the rest a row at a time) gave each
  text its alone's and lost to one session at a time at every count: two
  requests 52.30 / 52.45 t/s in all against 57.47 / 57.56, four 47.95 / 47.21
  against 57.50 / 57.53, eight 47.94 / 46.91 against 57.53 / 57.58 (the
  Studio, ctx 262144, five sessions, 512 sampled tokens each, A B B A,
  2026-10-30), so one machine took turns. With `DS4_METAL_V4_BATCH_ROWS=1`
  its batch runs the session rows
  (2026-10-31, `SHARED_GPU_LAYER.md`, "The session batch"): the verify rows'
  phases on each session's own graph, and q_a and kv, q_b, the attention
  output, the shared expert and the head over every row at once on the
  one-row kernels' own code; the old batch and its `DS4_METAL_V4_SESSION_BATCH`,
  `DS4_METAL_SESSION_BATCH_SHARED` and `DS4_METAL_SESSION_BATCH_QKV` are gone.
  The rows were opt-in until an arm measured them against turns on the Studio
  (2026-11-13, eight sessions, ctx 32,768): the step 21.64-21.70 ms at two
  against 29.41-29.50, 34.81-34.91 at four against 58.90-59.22, 59.71-60.03 at
  eight against 118.36-118.50; they run by default since, and
  `DS4_METAL_V4_BATCH_ROWS=0` takes turns. A tensor world keeps its rule, also
  when its leader decodes alone.
- **Smaller measured choices.** The compressed attention's 16-token x 32-row
  tile won the local sweeps; a 64-row tile raised setup and cache pressure and
  was slower despite more work a dispatch. A request sharing a large prefix
  with the live checkpoint extends the cache by batched prefill from a 4-token
  suffix (on an M3 Max prefill was faster from 2 tokens; 4 is the conservative
  crossover).
- **Batched attention's compressed-key mask keeps causality.** With fewer
  than top_k causal compressed rows (the first top_k x ratio positions, 2,048
  at V4's 512 and 4), the indexer's top-k returns -inf-scored future rows and
  the top-k mask enabled them (antirez/ds4 PR 1135;
  `kernel_core_causal_comp_mask`). `test_core_causal_comp_mask` measures that
  the hazard is real in these kernels and fails if the count is zero, so the
  checks after it test something.
- **A split prefill selects only the rows it attends.** V4's tensor prefill
  cut its attention by rows, the MacBook Pro attending 256-288 of each 2,048,
  while every rank scored every row of the chunk against every compressed row
  and kept the top 512 for each: work that grows with the context, paid in
  full by the rank that used an eighth of it. At 34,626 tokens it was 4.4 s of
  scores and 1.5 s of top-k on the MacBook Pro rank and 1.7 s and 0.6 s on
  the Studio's (encoder timeline, gates released, 2026-11-03). Each rank now scores and picks its own rows, widened
  to the scores kernel's 16-row tile so each tile is the whole chunk's and the
  bits are the same; pinned at 229,27 the pair's prefill went from 1,398 to
  1,739 t/s at 34,626 tokens and from 1,587 to 1,691 at 8,805 (B A A B).
  What did not pay on top of it: moving rows and experts to the MacBook Pro
  (prefill 205,51 ran 1,603 and 1,510), because its every-row work (the
  low-rank projections, the compressor, the hyper-connections) stays whole on
  both ranks. A family has the same cost when its prefill prints a row cut of
  the attention (`attention rows A..B`) while its selection step's grid is the
  chunk's full row count on every rank; a family whose split runs whole
  layers on a rank's rows (GLM-5.3's and Qwen3.8's rows, V4.1's rows form), or
  whose heads split needs every row's selection on every rank (V4.1's heads,
  GLM-5.3's head split), has nothing to cut there.

### DeepSeek V4.1

- **A tensor rank's verify rows through the fused pair.** A rank's verify ran
  its rows' experts one row at a time (V4.1's pinned pair: 6,619 pair
  dispatches over 128 drafted tokens). With the rows taking the fused pair and direct sum as one machine's do, each slot's ownership its own, and the rows' attention over the rank's own heads beside them (`DS4_METAL_TP_ATTN_ROWS`), the pinned pair's DSpark verify went 89.8 -> 54.9 ms a cycle and drafting 17.7-25.1 -> 33.8-45.1 t/s with both against neither, every text and the three ranks' hashes equal (2026-10-26; `DS4_METAL_TP_ROUTED_ROWS=0` and `DS4_METAL_TP_ATTN_ROWS=0` turn each off).
- **The expert-grouped tiles on a pipeline.** V4.1's pipeline prefilled 8K at
  554-565 t/s on the tiles against 404-406 on the matrix kernels (2026-10-18,
  A B B A; `DS4_METAL_TILE_EXPERTS=0`).
- **Prefill's heads by its own table.** Attention heads carry nothing from one
  token to the next (every rank keeps the whole KV and every head's weights),
  so a prompt's prefill on a tensor rank cuts the query heads by prefill's
  table (`--tp-prefill-dense-shares`) and decode keeps its own: the pair
  measured prefill best at heads 48,16 and decode at 40,24 (2026-10-25:
  683 / 1,270 against 592 / 1,155 t/s at 8K / 32K). The attention gate sums
  the cut's partials, so a new cut changes the reduction order and is scored.
- **A tensor verify's few rows through the batched gate.** V4.1's verify
  summed each layer's few-row partials through the big gate, the host-side
  exchange a prompt's chunks use, milliseconds a gate over the block's 80
  gates: the pair's 6-row verify waited 62.45 ms on them and drafted decode
  read 41.38 t/s against 54.45 plain (the Studio and the MacBook Pro, experts
  274,110, dense 40,24, 2026-11-02), and V4.1's tensor runs had been given no
  DSpark since 2026-10-26. V4, GLM-5.3 and Qwen3.8 sum a verify's rows through
  the batched gate inside one verify window, the GPU signalling each gate and
  the link carrying its rows as they come; V4.1 had never bound the batched
  gate's views. Bound, the 6-row verify took 43 ms and drafted decode read
  67.84 t/s, the text plain's. The window must close after the host has ended
  its commands: closed before the last layers' buffer was committed, it waited
  on rows no GPU had sent (316 of 320) and the world failed. A family tells it
  pays the same cost from its verify's host line (`DS4_SPEC_WINDOW_TRACE`): a
  wait after the encode several one-row steps long, and no `few-row partials
  through the batched gate` line. What did not pay first: the routed experts'
  and the attention's rows forms on a rank (`DS4_METAL_TP_ATTN_ROWS`) left the
  verify of ~3 rows at 54.9 ms against ~18.5 ms a one-row step (2026-10-26):
  the compute was not the cost. At three ranks on two Macs the check's
  `DS4_METAL_V41_FUSE_OFF=front` also turns off the verify's rows attention, so
  each row attends on its own: drafted decode read 0.83-5.13 t/s against 22.77
  plain there, the text plain's, while V4, which has no such switch, drafted
  51.85 against 21.36 on the same rig (2026-11-02). A three-rank drafted rate
  with front fusion off is no measure of the drafter.
- **A tensor world's prefill experts on the core's tiles.** V4.1 and V4 took
  the core's expert-grouped tiles (`ds4_gpu_core_moe_mm_tensor`) only on one
  machine and fell back to the older indexed matmul on the pair, though the
  core function masks a rank's experts by the same expert window and owned
  range the indexed path uses. Over an 8,805-token prompt the Studio, holding
  about two-thirds of the experts, spent 1,263.5 ms in them against 1,641.4
  for every expert alone, and the MacBook Pro's third 1,278.0 (encoder
  timeline, 2026-11-03). On the core's tiles the pair's prefill read 1,379.9
  / 1,626.5 / 1,731.2 t/s at 8K / 16K / 32K against 1,264.2 / 1,507.2 /
  1,577.6 (planner split, Benchmark), the official sets paired +0.29% (V4.1)
  and +0.48% (V4), inside noise. A family tells it pays the same cost from
  the encoder timeline: the pair names `kernel_mul_mm_id_*` kernels where
  one machine names `kernel_core_moe_*` tiles, and a rank's experts do not
  shrink with its share.
- **A tensor prompt by rank, not by heads.** V4.1's tensor prefill cut every
  layer by heads and experts, so each layer ended in a big gate carrying every
  row: the pair's 8K prefill read 1,490 t/s against 2,315 on the Studio alone
  (experts 309,75, prefill heads 48,16, 2026-11-02), 344 big gates of 46.1 MB.
  By rank, each rank runs its own rows' per-row stages and the gates carry the
  experts' rows: 258 gates of 26.7 MB, and 2,029 t/s at the dense table's
  75:25 rows, 2,094 at 70:30, 2,160 at 65:35 with prefill experts 240,144
  (2026-11-02); landed opt-in at 1,995.03 +- 41.09 against 1,598.26 +- 12.69
  heads (+24.8%, 65:35, A B B A, 2026-11-03), the decode unchanged. It reached
  a prompt of one prefill chunk at the landing (about 5.3K-8.2K tokens at
  65:35), and on the four long official cases it reached it moved further from
  the Studio alone than heads did (2026-11-03, DISTRIBUTED.md); decided against
  a cap of its own, it takes every pass up to the prefill cap (above). Gathering
  the experts' input rows as bf16 high halves is exact (the rows are
  bf16-rounded) and read 2,191 against 2,150 as f32 (2026-11-02): the waits a
  hand-off, not its bytes, are the cost. A family tells it pays the same cost
  from its gate profile: a big gate a layer whose bytes are every row's, and a
  pair prefill below one machine alone. What did not pay: running a rank's own
  rows' experts while the others' rows arrive, the others' in halves, read
  1,369.49 against 1,804.12 (-24.1%, 2026-11-03) with the texts equal: the
  halves added gates, and two runnable command buffers were measured not to
  run beside each other on these GPUs.
- **A tensor world takes turns.** Its batch runs the batch kernels, whose rows
  part from a turn's (four prompts batched on the pair differed from the same
  prompts alone at characters 28, 212, 130 and 886), and lost to turns: four
  requests 12.4 t/s in all against 31.5, eight 16.61 against 31.03, two 31.9
  against 36.52 (the Studio and the MacBook Pro, experts 249,135, dense 40,24,
  ctx 131072, five sessions, 512 tokens each, 2026-10-25;
  `DS4_METAL_V41_SESSION_BATCH=1` asks for it).
- **Rank 0 alone selecting for every rank did not pay.** Every rank runs V4.1's
  indexer chain whole on its 8 index layers, work that grows with the context.
  Letting rank 0 run it and send its 512 picks through the select gate
  (`DS4_TP_GATE_SELECT`, one gate before each index layer; measured opt-in on
  2026-11-08) took 4.9 ms a token off the MacBook Pro's work
  between gates on the MXFP4 pair (22.3 to 17.4 ms at the run's end, its
  attention 11.0 to 6.5 and flat with context) and nothing off the Studio's
  (26.0 ms either way), so the decode did not move: the Studio was the slower
  rank. With the kept balance settled over three launches each way (the planner
  gave the MacBook Pro more experts), the Q2 pair lost 2-12% a step (8K / 32K /
  128K ms a step 32.83 / 32.05 / 35.47 prose and 41.28 / 44.97 / 51.22 code
  against 31.11 / 31.31 / 33.27 and 40.36 / 41.63 / 45.64), because a rank now
  waits for rank 0's picks in the middle of each index layer; the MXFP4 pair,
  whose MacBook Pro cannot take more experts, gained 1-5% a step. The ranks'
  own picks also differed from rank 0's: the same rows in another order at most
  index layers and, at a verify row, one row of 512, because the two machines'
  indexer arithmetic is not bit for bit the same, so the change altered output.
  At three ranks every row of the first verify block's picks differed. Not
  taken. A family tells whether it has the cost from the balance lines: the
  repeated work must sit on the rank that sets the pace, and taking it off must
  not put a wait inside the layer.
- **A follow-up turn by rank, the suffix across the ranks.** The rows form ran
  only when the tail rank's share held the decoder suffix plus 1,024 rows
  (about 5.3K new tokens on the pair), so every follow-up turn and tool result
  of a coding agent prefilled by heads. The suffix pyramid reads only its own
  residual rows, the keys of the 127 rows before them and layer 20's published
  caches, so each rank can run the suffix rows it holds, rebuild the 127 keys
  it holds and take the rest from its left neighbour over the same raw hand-off
  layers 0-19 use: 2 KB a row, never a residual row. Appends of 1,923 and 3,522
  rows then prefilled 22-51% faster than by heads at 32K and 128K (Q2 on the
  pair, 2026-11-08: 1,287 / 1,732 against 1,054 / 1,203 t/s at 32K, 1,118 /
  1,534 against 781 / 1,013 at 128K), level with the Studio alone (1,391 /
  1,733 and 1,173 / 1,513), and 914 rows were level with heads. The cut still
  gives the MacBook Pro the prefill table's share (12.5% of the rows here), so
  under 1,024 rows a rank holds under 128 and the turn runs by heads. A family
  tells it has the cost from the refusal line (`not by rank: the tail rank's
  rows do not hold the decoder suffix`) on its follow-up turns.
- **What did not pay: the shared expert on one rank.** On a tensor world the shared
  expert runs whole on rank `il % world`, so each FFN gate waits for that layer's
  owner (the engine's `block gate waits by slot` lines: the MacBook Pro 110-150 us
  a block at the even layers' FFN gates, the Studio 90-115 us at the odd ones,
  against 25-30 us elsewhere). Keeping it on one rank every layer, at the same
  pinned split, did not decode faster: Q2 8K prose 29.01 against 28.83 ms a step,
  MXFP4 64K prose 32.77 (on the Studio) and 32.92 (on the MacBook Pro) against
  32.20; running it whole on both ranks after the gate
  (`DS4_METAL_DISABLE_V41_TP_SHARED_OWNER=1`) read 30.66 (2026-11-09). The
  alternation's waits are smaller than what the owner adds when it is the same
  rank every layer.
- **What did not pay: the shared expert sliced across the ranks.** Each rank
  took rows of the shared gate and up by the expert table (32-row Q8_0 blocks)
  and the matching K-slice of the down, added unrounded into its FFN partial, as
  V4's and GLM-5.3's slices do; one-row decode, verify rows and the batch all
  followed it, and a kernel test held the routed pair's sliced tail bit for bit
  against the unfused slice and the rows form. At the same pinned split it did
  not decode faster (2026-11-09): Q2 verify at 2 to 6 rows 23.58, 28.54, 32.45,
  37.67, 42.71 ms against the owner rule's 23.37, 28.06, 32.24, 37.14, 42.58 at
  8K, and 24.03 to 44.78 against 24.80 to 47.15 at 32K, where the owner arm ran
  after it on a warmer MacBook Pro; MXFP4 64K code, one text, 46.41 against 44.76
  ms a step. The arms' own spread is 1 to 2 ms. The sum order moves (an altering
  change), so it would have needed a score to ship, and it did not earn one.
- **One command buffer a token did not pay for V4.1's plain step.** On the
  Studio alone (2026-11-15, ds41f-q2, drafter off, 8K) one commit a token
  (`DS4_METAL_V41_STEP_FLUSH=0`) decoded 56.0 t/s on prose and code against
  56.7-57.6 and 57.0-57.2 committing every fourth layer, 1.9% slower, the
  texts equal: the commits are not what holds the step, and the default stays
  every fourth layer.

### GLM-5.3

- **The decode split gated on the blocks a dispatch uses.** The split's gate
  counted the whole selection limit at 32 rows a block, which sizes the
  partial buffers: GLM-5.3's 2,048 selected plus the pooling's 3 made 65
  blocks, past the reduce's 64, so every token took the unsplit kernel, 64
  threadgroups over 2,051 rows, 479 us a layer at 8K on the M5 Ultra, 22% of a
  token. Gated on the blocks a dispatch uses (32 rows a block to 1,024
  selected, 128 past them), by default since 2026-10-15: one token a step 44.9
  -> 55.7 t/s at 8K, 44.0 -> 54.4 at 32K, the same texts, the long score
  0.82632 against 0.82624 (`DS4_GLM53_SPLIT_DECODE=0`). A verify block's sparse
  rows take the same split, every row the one-row split's value, where the
  prefill-shaped batch kernel gave a four-row verify 16 threadgroups: DFlash
  63.9 / 64.0 -> 67.0 / 67.0 t/s at 8K, every text one token a step's
  (`DS4_GLM53_SPLIT_VERIFY=0`).
- **The MTP chain's depth and what it reads.** Through the app, the prompt
  primed, 256 tokens, the Studio alone (the Q4_K-AttnQ8 file) decoded 71.1
  t/s at 8K and 58.9 at 32K at depth 2, 67.4 and 58.5 at depth 1, DFlash 58.3
  and 49.9, one token a step 51.9 and 50.9, every text the same (2026-10-15); a
  tensor world at 8K on a pinned split 68.8 at depth 2 on two ranks against
  DFlash's 61.5 and one token's 61.6, and 49.6 on three against 41.9 and 26.3;
  the pair unpinned 66.2 and 66.1 against DFlash's 56.2 and 57.3. So the depth is 2 (`DS4_GLM_MTP_DEPTH`), and a pipeline stage and a streamed model keep DFlash (the chain's place beside the app's DFlash file is under "What the app passes"); `DS4_GLM_MTP_DEPTH=0` is the fused one-draft cycle. The MTP
  block reads the trunk's hidden after the output norm, the row the target's
  head reads and oMLX's choice: on the Studio alone at 8K the one-draft cycle
  kept 71.7% of its drafts against 60.0% and decoded 56.3 t/s against 52.9,
  the chain at depth 3 kept 58% of its first drafts against 44%, every text
  the same (`DS4_GLM_MTP_POSTNORM=0`). A chunk's forward primes the MTP
  block's cache slots only when the chain drafts: the fused one-draft cycle
  primed decoded 55.0 t/s against 56.4 unprimed.
  On the Studio alone (2026-11-15, 8K, three trials, every text depth 2's)
  two drafts was again the fastest of 1 to 4 on prose and code (means 65.4,
  70.0, 65.7, 60.4 / 69.3, 76.2, 73.7, 67.3 t/s), and each further draft, its
  row and its chain step, cost 5.0-5.3 ms a cycle (26.6, 31.6, 36.9, 42.1 ms).
- **The MTP block's window had to see the prompt.** The block's attention
  window started at the first generated token, so its drafts never saw the
  prompt. Priming (`DS4_GLM_MTP_PRIME`) has each prefill chunk's end write
  the block's cache slot from the target's row, for every row whose next
  token is in the prompt; the prompt's last row waits for the first decode
  step. Primed, a draft attended over the whole prompt in the single-pass
  kernel, and the depth-2 chain's drafts took 5.63 ms a cycle against 3.85
  unprimed (the Studio, 8K, 2026-10-15). A window past 512 slots goes through
  decode's split kernel (`DS4_GLM_MTP_SPLIT_ATTN`), which took them from 5.64
  to 3.61 ms. A prompt the server syncs in two parts (the cold checkpoint)
  restarted the window past the first part's last row, which was still
  waiting for its next token, so that row's slot is written with the next
  chunk's first token.
  Each draft step writes its window's slot list on the GPU, in the command
  stream that reads it, where the host had filled and copied one int a slot
  every step.
- **The MTP block's attention is the indexer's, in the checkpoint.** GLM-5.3's
  nextn layer ships q_a, q_b, kv_a, kv_b and its own indexer (attn_q_b,
  attn_k, k_norm, proj, pool_gate, pool_ape), and oMLX runs it as the
  sparse-attention layer with its own pooled key cache. The engine's draft
  attended every slot of its window. With `DS4_GLM_MTP_DRAFT_TOPK=1` (opt-in)
  the block keeps its own pooled indexer keys beside its latent cache -- every
  slot it writes, primed or drafted, writes its key, and the one-draft cycle's
  slot save and restore carry the key's tail slot and pooled row -- and past
  GLM-5.3's dense limit (2,051 slots) a draft attends the indexer's top 2,048
  plus the pool's tail, as a target layer does. Only a window from position 0
  on one GPU tier takes it. The drafts' bits change and the target's output
  does not: greedy keeps a draft only when it is the target's argmax, and a
  sampled request judges it by speculative sampling's rule.
- **When MTP stays off.** The scheduler keeps decode on the one-row path from
  position 32,768: it was 2,048 when a rejected draft replayed a whole step
  and the two-row verify read every dense weight twice; with the row-0
  snapshot rollback and weights read once a verify, the Q4 file with Q8_0
  attention on an M5 Ultra, greedy, MTP against one row (by 2026-10-09): 40.7
  vs 39.1 t/s at
  4k, 40.0 vs 37.7 at 16k, 40.7 vs 38.5 at 29k, 36.4 vs 37.0 at 57k
  (`DS4_GLM_MTP_LONG_CONTEXT_MIN`). The measured verifier needs roughly 75%
  acceptance to beat serial decode, so two consecutive misses cool it for
  eight tokens, and the full window catches a scattered low-yield region with
  no long streak.
- **DFlash's block and its stop.** The drafter's own block is eight; four rows
  is where the tokens kept a cycle pay for their verify best on both machines
  measured (2026-10-09: M5 Ultra block 4 68-72 t/s, block 8 52; M5 Max 46
  and 25; `DS4_DFLASH_BLOCK`). A verified row cost the full GLM-5.3 about 15
  ms (its one-row step 36) against 4.4 ms on Flash, so the full model stops a block
  where the running product of the selector's confidences falls below 0.5:
  on the Studio a raw continuation 35.9 -> 37.7 t/s and a chat answer with
  thinking 26.9 -> 31.0 (one row 27.5), the same texts; Flash verifies the
  whole block, where a cutoff moved it about 1% (`DS4_DFLASH_CONF`). A DFlash
  verify of a few rows on the full GLM-5.3 computes its attention row by row
  with decode's own selection and kernel: the batched q.K and attention
  kernels round differently (at layer 0, 4e-7 and 2e-7 relative), enough to
  flip a greedy near-tie; Flash's batched path already rounds like its decode.
  The query low-rank product's batched kernel differs from the one-row call at
  every row count (2026-10-27), so a verify's rows take the simdgroup kernel a
  row on the grid's z, held bit for bit at 1-8 rows (`test_glm_qk_lowrank_nax`).
- **On a tensor world the leader drafts.** Every rank had run the drafter and
  the verify's first gate waited for the slowest (the MacBook Pro drafted in
  4.7 ms a cycle against the Studio's 3.1). The leader drafts and sends the
  block, the workers taking its row count so every rank takes the same branch:
  every rank drafting 54.75 and 54.65 t/s, the leader 57.98 and 57.39, the
  text the same (2026-10-12) (`DS4_GLM_TP_LEADER_DRAFTS=0`; the hello compares it).
- **The KDA attention split by head, by transport and by world.** On the pair
  over RDMA it measured 12.6% faster one row, 16% with MTP and 14% with DFlash
  (2026-10-11),
  the drafted texts the one-row text, and it was never measured over TCP, so
  the default is decided after the hello chooses the transport
  (`DS4_GLM_TP_KDA_SPLIT=0` keeps attention whole, `=1` asks for it on any
  transport). Above two ranks the default keeps attention whole by
  measurement: three ranks on two Macs, the split decoded 8 to 20% and
  prefilled 39% faster with the MacBook Pro seating two of them, and decoded 7
  to 18% and prefilled 2% slower with the Studio seating two, the long score
  within its spread either way (2026-10-14).
- **The dense FFN layers by rows, the shared expert beside the routed.** The
  leading dense FFN layers split by rows (ffn_gate and ffn_up rows, the
  K-slice of ffn_down, cut by the dense table on Q8_0 blocks), on by default
  where the file allows it (Q8_0, resident): through the app on the pair,
  DFlash, both arms warm, 57.62 and 57.62 t/s against 55.23 and 55.33
  (`DS4_GLM_TP_DENSE_SPLIT=0`). Each rank ran its routed share and then its
  shared-expert slice one after the other where one machine overlaps the two:
  the pair's leader, holding two thirds of the routed experts, spent as long on
  experts and DSA as the Studio alone (7.7 ms a token against 7.5), and with
  every gate skipped saved 1.3 ms of 17.1 though its KDA heads alone saved 2.4
  (2026-10-13). In one concurrent encoder, where the shared expert rides
  the gate, the default: the pair at 193,95 / 45,19 one token a step 54.5 /
  54.4 / 54.6 t/s against 52.5 / 52.8 / 51.9 serial, with DFlash 54.0 / 79.6 /
  86.7 against 53.9 / 79.3 / 82.4, one text in all four arms, the long fixture
  0.82105 (the serial pair's 0.82135, the Studio alone's 0.82624; 2026-10-13).
  Three ranks, whose whole shared expert sums in another order (other
  texts), take it only with `DS4_GLM_TP_PARALLEL_FFN=1` until they have
  their own score.
- **Prefill halves pay where V4's floor would not.** Its chunks were 2,048
  rows when the floor was measured, so V4's 1,536-row floor never let one
  split, and its gates are heavier (a 29 MB reduce gate, ~17 ms on the early
  rank): 1,024-row halves at 9k on the pair 984 and 969 t/s against 852 whole,
  the long fixture the whole path's 0.82692 (2026-10-12;
  `DS4_TP_PREFILL_HALF_MIN` sets both families' floors).
- **Q2_K experts on a tensor world.** One machine decoded the Q2_K layers on
  the core's matvecs, 27% faster there (2026-10-18). Under a tensor world the expert
  ownership split lives only in the core's fused pair+sum kernels, so a Q2_K
  layer takes the fused route like Q4_K (its pair the core's
  `kernel_mul_mv_id_q2_K_pair_swiglu_f32`), scored on the pair 2026-10-22 at
  0.37059 against the pipeline's 0.36955 (four first lines; budget 0.03); a
  run that turns the matvecs off for Q2_K (`DS4_METAL_GLM_SHARED_EXPERTS=Q4_K`)
  is refused, because that route was not the one scored. Its verify rows take
  the pair/down kernels too, whose batch is their one-row step's bits: one row
  at a time lost the tensor world's gate exchange (2026-10-28,
  `DS4_GLM_EXACT_ROWS_ROW_MOE=1` on the full GLM-5.3's pair).
- **Smaller measured choices.** A prefix shared with the live checkpoint
  extends by batched prefill from two tokens: on the M5 Max one token is
  marginally faster through decode, two or more amortize the batch's setup.
  GLM-5.2's k_b products run a coalesced simdgroup kernel (lanes split the
  192-dot so weight reads coalesce, 2,048 threadgroups for 64): the
  thread-a-row kernels measured ~7.5x off the weight-bandwidth floor (by 2026-07-18), 7.2 ms
  of a decode token by skip-ablation, and the Q8 fast path never engaged on
  the DenseQ4 file's Q4_0 k_b.
- **A verify row on a tensor rank cuts and sums as decode does.** Three and
  four GLM-5.3 Flash ranks on the Studio (2026-10-11) gave MTP and DFlash text
  that parted from one-row text at the same character, while `--debug-hash`
  agreed on every token. The cause was the target's verify rows, not a
  drafter: decode cuts a DSA layer's output projection by heads and sums the
  slices at the ATTN gate, but a verify row projected it whole; and at worlds
  2, 4 and 8 decode puts each rank's shared-expert slice into its partial
  before the FFN gate, but a verify row added the whole shared expert after
  that gate. Verify-sized rows now take decode's cut and add order, one
  predicate serving both paths (`glm_tp_shared_in_gate`, and
  `glm_tp_attn_out_heads` for the heads). The three-rank MTP runs then went to
  4 of 4, and case 0's second turn on the pair, which had parted at char 112
  since before the split work, stopped parting too. The hash shows that the
  ranks agree, not that the verify path matches decode.
- **A rows kernel follows the one-row kernel operation for operation.** With
  that fixed, a three-rank DFlash run on the Studio (2026-10-11) still parted
  from one-row text. Layer dumps against its one-row run put the first
  difference in layer 0's KDA core, its inputs equal and its output a last
  bit off (2.8e-9) at the first verified row: the rows kernels scaled q as (q
  x rsqrt) x C where decode's kernel (`kernel_glm53_kda_decode`) scales by
  rsqrt x C, and divided by 1 + e^-gate where decode multiplies by the
  reciprocal. With the rows on decode's order (`kernel_glm53_kda_prefill_prepare`)
  layer 0's KDA and attention outputs were bit-identical and the text equal.
  These kernels serve every rows path, one machine's included. A greedy
  near-tie turns a last-bit difference into different text, so a rows or
  prefill kernel copies the one-row kernel's order of operations, not just
  its formula.
- **Exactness by running the one-row calls row by row was tried and
  reverted.** Verify-sized rows sent through decode's own dense, routed and
  shared calls one row at a time made the leading dense layers bit-identical
  in the dumps and moved the first difference to layer 3's DSA attention, but
  DFlash on the Studio alone fell from 64.31 to 56.3 t/s (A B B A,
  2026-10-11), from hundreds of small dispatches a verify; after the revert
  the Studio read 64.30, 64.22, 64.15 and 64.29. Decoding the shared expert
  once per picking row was slower too (verify 91 ms against 77) and changed
  the text: the IQ2_XXS experts are bound by arithmetic, not weight reads.
  Bit equality between a verify row and decode comes from batched kernels
  that compute each row the way the one-row kernel does, only for the
  operations that round differently row by row.
- **A verify block's slices read once a block, not once a row.** On the pair
  each machine held about 70% of the split work and still took 37.6-38.7 ms
  to verify a DFlash block of four, against 30.5 ms on the Studio alone. The
  stage profile could not name the cause, because at four rows the sync after
  each stage is most of what it times; the pass budget named it. The block's
  attention-output K-slice (the KDA projection on 35 layers, the DSA one on
  11) and its shared-expert slice (gate/up, down and the add on 43 layers) ran
  the one-row kernels once per row to keep decode's bits, so every block read
  those slices four times in about 650 small dispatches. Two to eight rows
  now go through the multi-token kernels the MTP verify uses, each row bit
  for bit the one-row call's (`make test-q8-0-mv-tok`,
  `ds4_gpu_kslice_tok_enabled`). Through the app on the pair, the Studio
  leading, DFlash, 6 prompts x 384 tokens, A B B A (2026-10-12): 54.85 and
  55.33 t/s against 50.19 and 50.17 with `DS4_METAL_DISABLE_KSLICE_TOK=1`,
  text equal 6 of 6. A verify block's DSA layers also compute only the heads
  this rank's K-slice reads (`DS4_GLM_TP_ROWS_HEADS=0` computes them all):
  1.3-1.4% faster the same day, 2.3% with both arms warm, text equal.
- **The verify's split attention lost that head cut.** The split that
  verify blocks took from 2026-10-15 (`DS4_GLM53_SPLIT_VERIFY`, this
  section's first lesson) came after the cut above and never read the rank's head range,
  so every rank ran its partial and reduce over all 64 heads while the
  query's low-rank product and the output's K slice around it ran the rank's
  share. It showed as a segment that did not move with the split: on the
  pair at 34K (2026-11-03, MTP chain, 3-row verifies) the segment ending at
  the attention gate held 11.4-11.7 ms on the Studio and 12.9-13.7 on the
  MacBook Pro across dense tables of 47, 48 and 49 of 64 heads, the MacBook
  Pro late at every attention gate. Leaving the attention out
  (`DS4_GLM_DECODE_ABLATE=attn_core`, which reaches a verify's rows) took
  2.1 and 3.65 ms off the two segments against 1.7 ms for all 64 heads on
  the Studio alone, and left them equal (9.40 and 9.44). With the head base
  in the split's arguments and the rank's head groups dispatched
  (`make test-glm-attention`: each rank's heads the whole call's bits, no
  other head written), the same pinned split and texts bit for bit read the
  MacBook Pro's segment 10.6-10.9 ms, the trace's 3-row verify 28.8 / 29.5
  ms at 34K against 30.9 / 31.5 and 26.6 at 8K against 30.0, and the
  Benchmark's drafted step 34.3 against 36.5 ms at 32K and 30.6-31.3
  against 32.7-33.9 at 8K, the score's every token unchanged. A family
  whose attention kernels take a head range has the same fault when one
  kernel on the path ignores it; the sign is a rank's segment before the
  attention gate that stays put when the dense table moves (the `balance:`
  lines), and ablating the stage on both ranks and on one machine names
  the kernel.
- **Why a chunk split by rows is no faster than by heads.** GLM-5.3's rows
  split (`DS4_GLM_TP_ROW_SPLIT=1`) ran correctly on the pair (2026-10-13): the
  long fixture scored 0.82388 against the Studio alone's 0.82624, and the
  decode after it wrote the head split's texts. It was no faster on the
  12.5k-token prompt: 14.2 / 14.7 and 12.1 / 12.9 s by rows against 13.3 /
  12.7 and 12.2 / 12.1 by heads. The two ranks' attention sides take turns:
  rank 1's KDA scan of a layer waits for the state rank 0 hands down
  (`rows_kda_full`), and rank 0's next layer waits for rank 1's experts over
  rank 0's rows, which rank 1's in-order GPU reaches only after its own
  attention. Qwen3.8's rows split showed the same chain in the gate profile
  the same day: both ranks waited (the Studio computed 9.5 ms and waited 5.7 a
  gate, the MacBook Pro computed 7.6 and waited 11.4), and the chunk's time
  was close to the sum of the two ranks' per-layer work, not their maximum.
  Overlapping them needs a link's gates to complete out of the order they
  were published, and the transport pairs a link's gates in order and checks
  their headers.
- **A pair's halves run at half the chunk's rows.** GLM-5.3's pair cut each
  4,096-row chunk into halves of 2,048, so its kernels paid a 2,048-row call's
  cost a row, and the Studio rank, its GPU busy 96.9% of an 8K prefill
  (Metal System Trace, 2026-11-04), did about 92% of its alone work at 78% of
  the experts and heads. Chunks of 8,192 rows give halves of 4,096: pinned
  192,96 / 50,14, prefill 226,62 / 50,14, two alternated launches of two
  requests a length, the pair prefilled 8K 2,242 against 2,062 t/s and 32K
  2,149 against 1,981, the Studio alone 2,027 against 1,945 and 2,020 against
  1,934, so the pair went from 1.06x / 1.02x of one machine to 1.15x / 1.11x
  of the alone at 4,096. Each rank's buffers grow from 6.05 to 11.70 GiB. It
  is not exact: the 78-case real-text fixture (5,883-7,222-token prompts)
  scored 2.29948 against 2.29666 nats a token on the Studio alone (+0.12%,
  paired standard error 0.095%). The chunk never runs past the work cap
  (`DS4_GLM53_WORK_CAP`), which follows the chunk on a resident file; a chunk
  set past the cap had been refused at its first pass ("refused: uploading
  the tokens"). A family with halves tells it has this cost by running its
  pair at its chunk and at twice it. What did not pay: halves without their
  overlap (`DS4_GLM_TP_PREFILL_HALVES=2`) prefilled 32K at 1,336 / 1,213 and
  whole chunks at 1,532 / 1,529, against the overlapped halves' 1,975 /
  1,945; and the planner's split, re-derived each launch from the run before,
  moved 226,62 to 217,71 after runs in other forms and cost the same form 20%
  at 32K. The larger buffers need the room: two ranks seated on one 128 GB
  MacBook Pro (the three-rank check, pinned 192,48,48 / 32,16,16) held 18 GB
  of footprint each beside their 37 GiB model shares, within 1-3 GB of what
  each planned, and with the laptop's own ~20 GB the Mac fell to 0.4 GiB free
  and decoded 0.07 t/s against 11.8 at 4,096; that check runs at 4,096.
- **The KDA prefill recurrence was bound by cache traffic.** Stubbing its
  three kernels in turn (the M5 Max, 64 heads, 2,048 rows, 10.7 ms in all;
  2026-10-15) put 8.5 ms in the recurrence
  (`kernel_glm53_kda_prefill_recurrence`), 1.8 in the preparation and 0.3 in
  the output. Each of a head's 128 value rows read the head's q, k and decay
  every token, about 26 GB of cache traffic a chunk, and the preparation
  walked the tokens in 64 threadgroups. The fast path prepares every (token,
  head) at once into scratch, then stages 8 tokens of a head's operands in
  threadgroup memory for 16 rows at a time, each row's update the walk's. It
  gave the same bits at 1 to 9, 901 and 2,048 rows and 32 and 64 heads, and
  took 2,048 rows from 8.07 to 3.20 ms on the M5 Ultra. It is the default
  past 8 rows (`DS4_GLM53_KDA_PREFILL_FAST=0` keeps the walk). Loading the
  next token's operands ahead of the state update was tried and was slower.
- **A seam split in two was exact and not wired.** GLM-5.3 Flash's seam split
  into its pre rows and then the rest of the mix (so the mix could fold into
  the dispatch after it, as V4.1's does) was exact but left ~2 us a seam on
  the M5 Max (14.3 against 12.3 us, 2026-10-26); the seam's two kernels moved
  into the core unchanged (`kernel_core_hc_norm_mix_bf16`,
  `kernel_core_hc_expand_pre_bf16`).
- **What GLM-5.3 Flash's verify rows kept apart, and why (2026-11-09).** The
  shared expert's down did not go into the routed dispatch as V4.1's does
  (`spair`). V4.1 hosts it in the rows form of its one-row pair kernel
  (`kernel_mul_mv_id_iq2_xxs_pair_swiglu_pack2_hgrid_shared_q8_0_tok<R>_f32`,
  behind `ds4_gpu_routed_moe_rows_tensor`), whose threadgroup is the Q8_0
  matvec's own, four simdgroups; `ds4_gpu_routed_moe_shared_down_q8_0_rows_next`
  refuses any other. GLM's verify rows run no such dispatch. The Q4_K file
  runs the pair/down kernels at 64 threads a threadgroup
  (`ds4_gpu_core_moe_pair_batch_tensor`). The Q2 file has V4.1's formats
  (IQ2_XXS gate and up, Q2_K down) but runs the batch entry
  (`ds4_gpu_routed_moe_batch_tensor`): two simdgroups a threadgroup, the pair
  with its SwiGLU up to five rows (six on an M5), gate and up apart above, and
  `kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32` fills its grid and sign tables
  from exactly 64 threads. The Q8_0 down's lanes stride a row's blocks by its
  simdgroup count, so in a two-simdgroup threadgroup it is another order of
  sums, and a dispatch has one threadgroup size. Three things stand between
  the Q2 file and V4.1's form, none written: the verify rows' routed step
  would move to the rows form (the hgrid pair and the Q2_K slot sum, an M5
  only: five to seven dispatches a layer with the shared down and its add
  becoming two), which changes the kernels that make the routed sum; V4.1's
  shared slices round their store to BF16 and GLM's shared down is not
  rounded, so the slices need an unrounded instantiation; and a rank's shared
  down is a K-slice (`glm_tp_shared_slice_rows`), whose row stride and start
  the pending down does not carry. `tests/test_glm_ffn_rows
  --routed-rows-form` measures the first at Flash's shape (4096 -> 2048 ->
  4096, 288 experts, 8 a row), one machine and both ranks of a pair, rows 1-8,
  the rows form against the batch form bit for bit. It is a measurement, not
  a path: nothing in GLM calls the rows form, and zero parted on each chip is
  what the move needs before any of it is written. The four projections of a
  full-attention layer's norm are two dispatches and not one, and the verify
  head did not go to `ds4_gpu_rows_argmax_tensor`; both reasons are in
  [SHARED_GPU_LAYER.md](SHARED_GPU_LAYER.md).

### Qwen3.8

- **The M5 Ultra's choices, on together.** The norm reuse and blocked
  convolution from 128 rows, the query-grouped decode attention and the
  32-wide routed gate/up tile took the Studio alone's prefill from 2,384 to
  3,024 t/s at 32K and 2,305 to 3,036 at 128K, one text and one score
  (2026-10-14; `DS4_QWEN4_M5_ULTRA_TUNING=0` keeps the old choices). The same machine
  with the Q4 trunk (Q4_K gate/up, MXFP4 down, BF16 n-gram table) reads a
  prompt's n-gram rows ahead of the GPU (`DS4_QWEN4_NGRAM_PREFETCH`) and runs
  a one-machine one-token step's q/kv pair and fused mixer by default
  (`DS4_QWEN4_DECODE_FUSIONS`); the fusions never run on a tensor world, whose
  ranks must run each other's kernels. With the MTP head loaded a one-token
  step (a sampled step whose draft was made for another token, about four
  cycles in ten on the MacBook Pro's 2026-10-31 timeline) can run the pair
  and not the mixer, opt-in (`DS4_QWEN4_Q8_PAIR_MTP=1`): the timeline's 2,133
  us saved a one-row step did not show end to end. The Studio alone, drafter
  on, pair on against off (2026-11-01, A B B A): decode 98.91 against 96.84 t/s
  at 8K, 101.55 against 104.59 at 32K, 87.21 against 86.57 sampled at 8K, each
  inside what the same script reads with both arms identical. The M3 Ultra prefers eight simdgroups
  of value rows for a verify and four at the large-prefill shape (the
  grouping does not touch the recurrent arithmetic); the gated delta front
  measured 1,024 threads on M5.
- **A Q8_0 file's rows on the one-row kernel.** A Q8_0 file's HC up
  projection took the one-row mix kernel row by row in prefill: a 32K prefill
  at 1,003 t/s against the F16 file's 3,017 (2026-10-14). It is a GEMM over the
  activated low-rank rows for both.
- **The tiled expert GEMM needs full tiles.** A prefill chunk of 8,192 rows
  gives each of the 512 experts about 160 tokens; a decode batch of sixteen
  rows, ten choices each, gives an expert a third of a token on average and
  the tiles run nearly empty. From 64 rows the GEMM wins; below it the
  per-token path does, by 4% at sixteen rows (by 2026-09-15).
- **A rank's extra dispatches cost nothing to fold.** A tensor rank runs the
  MoE sum's add and combine apart, beside the owner mask and an unfused output
  projection, dispatches one machine does not run. Folding them away measured
  nothing on the pair: the add into the combine, then that with the mask in
  the router's top-k and the combine in the projection (2026-10-14: one
  token a step 65.9 / 66.3 / 65.0 t/s without, 65.4 / 64.7 / 65.5 with,
  MTP +0.3%, texts and score equal). The convolution and delta-net scan
  rows overlapped through a concurrent encoder changed nothing either: the cost
  is the per-dispatch floor, not a barrier between them.
- **A prompt's split on a pair: halves, then rows, then own rows first.** On
  the Qwen long fixture (12 cases, 766 tokens) the Studio alone scores 0.12533
  to the same bits every run. A chunk of twice the floor or more in halves,
  each half's FFN gate behind the other's work: 0.12432 at the planner's
  373,139 (8 cases better, 4 worse, max |0.005|), the whole path 0.12575; 9k
  prompts 1,624 / 1,605 and 1,630 / 1,608 t/s against 1,546 / 1,549 and 1,547
  / 1,544 whole (2026-10-13; `DS4_QWEN4_TP_PREFILL_HALVES=0`). The
  rows split, the default over the halves: 0.12581 at rank 0's 0.6 of the
  rows, 1,869 / 1,891 t/s on 12.5k-token prompts against the halves' 1,671 /
  1,701, the share swept 0.6-0.7 within 2% and even 4% below (2026-10-13;
  `DS4_QWEN4_TP_ROW_SPLIT=0`). A rank takes its experts over the ranks below
  it, then its own rows, then the ranks above: the share pinned at 0.62, A B B
  A, 1,887 / 1,839 and 1,668 / 1,822 t/s against the old order's 1,672 / 1,724
  and 1,757 / 1,811, scored 0.12568; at three ranks 1,078 / 1,127 against 987
  / 986, scored 0.12507, where rank 0 had waited for two peers' rows before
  its own (`DS4_QWEN4_TP_ROWS_OWN_FIRST=0`).
- **Why a prompt's per-row work is split by rows rather than by experts.** On
  the Studio alone a Qwen3.8 chunk of 8,192 rows spent 1,045 ms in the experts
  and 1,773 ms in everything else (2026-10-13): the delta net 755 (36 layers),
  attention 623 (12 layers), the FFN-side hyper-connection mix 197, the
  attention-side mix 175 and the PLE 23. A pair that splits only the experts
  runs the other 63% whole on both ranks at the MacBook Pro's rate, so the
  pair's 1,550 t/s was 59% of the Studio alone and no expert share could get
  it past one machine; hence the rows split (`DS4_QWEN4_TP_ROW_SPLIT`,
  `qwen4_graph_layer_rows`). It also does not lean on the expert split as the
  halves do (`DS4_QWEN4_TP_PREFILL_HALVES`): at decode's 511,1 split
  (2026-10-13) the halves ran 1,170 / 1,282 t/s against 1,639-1,701 at
  410,102, while the rows split at 511,1 ran within 1% of its 410,102 figure.
  Decode's balance gives the MacBook Pro the fewest experts because
  Qwen3.8's decode there is mostly the replicated work.
- **The layer-skewed rows split did not pay.** In the skew
  (`DS4_QWEN4_TP_ROWS_SKEW=1`), rank 1 runs its experts over rank 0's rows
  before its own attention and rank 0 runs its experts over rank 1's rows a
  layer late, the proposed cure for the rows split's two ranks taking turns.
  On the pair with the 12.5k-token prompt (2026-10-13) the skew ran 1,724 /
  1,744 and 1,744 / 1,813 t/s at rank 0's 0.62 of the rows against the plain
  split's 1,906 / 1,925 and 2,030 / 2,063; at 0.55 the skew ran 1,753 / 1,817
  and at 0.50 1,721 / 1,742, about 10% slower at every share, the long
  fixture 0.12603 (inside the spread). It stays opt-in and was not carried to
  GLM-5.3.
- **The splits of the replicated work stay opt-in.** Each one lost on the
  pair. At short prompts the attention split's 12 extra gates a token cost
  more than the halved attention reads saved (48.7 against 51.4 t/s,
  2026-10-08; `DS4_QWEN4_TP_ATTN_SPLIT`). Through the app, the Studio
  leading, MTP, 6 prompts x 384 tokens, both arms warm, A B B A (2026-10-12):
  the delta net by v head (`DS4_QWEN4_TP_DELTA_SPLIT=1`) ran 87.56 and 87.16
  t/s against 100.22 and 99.70 at experts 511,1 (12.6% slower) and 88.09 and
  88.23 against 92.43 and 92.93 at 373,139 (4.9% slower), its ATTN gate on
  each of the 36 delta-net layers costing more than the heads it saves; the
  shared expert by slice (`DS4_QWEN4_TP_SHARED_SPLIT=1`) 90.20 and 90.34
  against 93.21 and 93.08 (3.1% slower), text equal only 4 of 6 because the
  sums change order; the attention split at 373,139 71.43 and 71.39 against
  92.99 and 81.08 whole. Prefill at 9k on the pair, 440,72, the same day: the
  three together ran 1,455 and 1,538 t/s, the delta net's alone 1,446 and
  1,460, the default (experts only) 1,496 and 1,523; decode with all three ran
  67.7 t/s against 92 with none (the Studio alone 117). At one row the gate a
  split adds costs more than the bytes it saves; the replicated work is
  reached by splitting by rows instead. `DS4_QWEN4_TP_FULL_MAP=1` on both
  ranks lost the world at the first prompt ("big gate header exchange failed
  or peer closed (layer 6 seq 7)"), while on the leader alone it ran
  (2026-10-13).
- **The n-gram reads behind the layers.** A chunk of at most 256 rows reads
  its n-gram rows once the layers before the PLE layer are submitted, the same
  rows read later: the default since 2026-10-14 (texts equal alone and on the
  pair, one token a step and with MTP; the pair with MTP 98.5 -> 100.5 t/s;
  `DS4_QWEN4_NGRAM_OVERLAP=0`).
- **An opt-in refused in silence measures the default.** Two A/Bs of
  2026-10-18 measured the bfloat stream's opt-in on Qwen3.8, and the engine
  never printed its line, so their numbers were float's; a third's reason
  was the dump flag the session sets on every prompt prefill. A refused
  opt-in now says why, once, and the dumps read a bfloat stream widened.
- **A pipeline's head stage drafts at once.** A verify row costs each stage
  little next to the forward it rides in, and a kept draft is a whole cycle
  saved, so the head stage always chains two more drafts and the verify takes
  four rows: the single host's depth policy, which waits eight cycles before
  drafting a second token, held every reply's first fifty tokens to 62 t/s
  against 83-98 once engaged (2026-10-10).
- **Qwen3.5's fused attention (the speculative prefill's draft).** On by
  default since the split-sentinel fix: byte-identical to the classic split-K
  path at every request of the 31k fixture (span fingerprints) and ~5-8%
  faster prefill at matched clock (before the engine's import, through 2026-10-01; `DS4_QWEN35_ATTN_FUSED=0`).
- **Fewer dense bytes did not buy decode where the kernel or the score
  lost.** On the Studio alone, through the app (2026-10-14), a probe file with
  the dense projections in Q4_0 (1.34 GB a token less) decoded slower: 68.8 /
  69.3 against 72.4 / 71.7 t/s one token a step, and 83.8 against 94.1 with
  MTP, because the one-row Q4_0 path (`kernel_mul_mv_ext_q4_f32_impl`)
  reached 340-430 GB/s on the M5 Ultra where Q8_0 reached 900-1,030 and Q4_K
  730-950. With every dense projection in Q4_K (requantized from the official
  file's Q8_0 values, `gguf_requant.py`) the file decoded about 10% faster but
  scored 0.30555 against 0.29060 on `qwen38-flash-alibaba-100` and 0.13251
  against 0.12533 on the long fixture, nearly all of it from the delta net's
  gate and out and the attention output. The delta net's qkv and the
  attention q alone in Q4_K cost +0.4% on the scores for +2.3% of decode,
  half what the kernel bench predicted, because the qkv and gate matvecs
  share the bandwidth.
- **The predictor's window read the prompt unwritten.** Qwen3.8's MTP layer
  attends from position 0, but the session wrote that layer's cache only
  from the first generated token on, so its drafts read the prompt's
  positions unwritten. Priming (`DS4_QWEN4_MTP_PRIME`, the default; `=0`
  turns it off) runs each prefill chunk's rows through the nextn layer's
  stage: on the Studio at 8K (2026-10-15) it took the first drafts kept from
  63.7% to 72.3%, every text one token a step's. Its first version looked the
  embeddings up on the CPU, which left the GPU idle 0.25 s on an 8K prefill,
  so the embeddings are gathered on the GPU and only the predictor's cache is
  written, 1,024 rows a pass.
- **A verify's rows fused where the epilogue does not lengthen the
  matvec.** qkv and the gate of a verify's rows in one dispatch, the core's
  Q8_0 pair over rows (`kernel_core_q8_concat_tokN`,
  `DS4_QWEN4_Q8_PAIR_ROWS`), was exact on both chips and faster (the M5 Ultra
  47.7-49.8 against 52.1-54.5 us a call, 2026-10-26), and through the app
  exact (texts, every layer's hash, the long fixture and the large set with a
  paired shift of +0.00000) at +2% decode with the router's 16-bit rows
  (`DS4_QWEN4_ROUTER_ROWS16`), so both are defaults. The output projection
  carrying the combine over the rows was exact and slower on both chips (the
  M5 Max 40.1 / 43.1 / 47.2 against 41.6 / 42.2 / 43.5 us at two to four
  rows; the M5 Ultra 41.4-61.1 against 28.5-31.5): the epilogue lengthens
  every threadgroup of the matvec, so it was not taken. Teacher-forced
  scoring runs prefill chunks, not a verify's rows, so the large set cannot
  see a verify-only change; the drafted texts against plain decode are what
  judge it.
- **Copy drafts with the window did not pay on Qwen3.8.** On the Studio
  alone (2026-11-15, 8K, three trials) `DS4_SPEC_WINDOW=16
  DS4_SPEC_WINDOW_COPY=1` decoded 89.7 t/s on the Benchmark's prose against
  100.4 shipped and 107.1 on its code against 126.6; 80 of 1,225 copied
  drafts landed (6.5%). Copy drafts stay opt-in, for text that repeats itself.
- **Verify attention does not wait on its loads, and a block's rows share no
  walk of the context.** Loading keys ahead and taking a block's rows in one
  threadgroup, timed alone on the Studio (2026-11-15), gave every word of the
  per-row kernel at 2 to 8 rows and was slower at every row count and context
  (8K selected, us a layer, per-row / 4 keys ahead / 4 keys with a row a
  threadgroup: 1 row 51.9 / 64.5 / 64.4; 2 rows 69.5 / 72.2 / 72.0; 8 rows
  150.9 / 170.2 / 156.6). The per-row kernel cost 52 us a layer at one row and
  13-17 us for each further row, 0.16-0.2 ms a row over the 12 attention
  layers. Each row selects its own blocks of the context, so the rows of a
  verify have no one walk to share. Not taken.
- **The delta net in one dispatch and the output projection with its add pay
  only at one row.** Timed alone on the Studio (2026-11-15), every word equal:
  the one-dispatch delta net against today's three dispatches 26.8 against
  26.5 us a layer at 2 rows and 50.9 against 37.3 at 8; the hyper-connections
  with the add in the projection 106.7 against 96.2 at 2 rows and 192.2
  against 130.6 at 8 (at one row the merged forms won, 34.3 -> 23.7 us). The
  router's weight read once for the rows saved 1.0-3.6 us a layer (0.05-0.18
  ms a verify), under 1% of a cycle. None was taken.
- **A routed expert kernel is timed against a walk that only reads its bytes
  before it is rewritten.** On the Studio (2026-11-15) the shipped gate/up
  sat 10-17% over its bytes-only walk (66.0 against 55.0 us a layer at 2 rows,
  174.3 against 155.7 at 8): read-bound, with nothing exact left in it but
  fewer bytes. One walk an expert won at 2 and 3 rows (4.0 and 10.2 us a
  layer) and lost from 4 (106.2 against 93.9); the down with its reduce in one
  dispatch won at every row count (4.3 / 5.3 / 7.3 / 12.6 / 18.6 us a layer at
  2 / 3 / 4 / 6 / 8 rows). Through the app the same day, the two together
  (one walk only at 2-3 rows) moved the drafted means from 100.2 / 126.5 to
  102.2 / 129.1 t/s (+2.0%), texts equal, every trial up.
- **A drafted cycle is shader time; waits and command buffers are worth
  about 2%.** On the Studio alone (2026-11-15) the engine's own lines put
  the GPU busy 96-98% of a drafted cycle (prose `151 cycles, a cycle 16.505
  ms: GPU busy 15.832 ms, GPU idle 0.681 ms`; code 18.538 ms, busy 17.740),
  so waits and command buffers were worth 0.3-0.4 ms. The one-wait cycle
  (`DS4_QWEN4_ROUND=1` then, the default now) measured +1.9% / +2.3% on prose
  and code, every trial up, and later +4.1% / +4.6% together with the expert
  changes above against neither. Accepting drafts on the GPU and keeping two
  rounds in flight were not built: their ceiling is that idle.

### HY4-Flash

- **The key-pool top-k is a radix select in one threadgroup, with the pool
  expand folded in (2026-11-22).** The M5 Max 48K decode timeline
  (measure18) spent, a sparse layer (12 a token), ~44 us in the core
  indexer top-k choosing 511 of 12,288 pool scores
  (`kernel_argsort_f32_i32_desc_shuffle_values` 13 threadgroups 18.6 us,
  `kernel_argsort_rank_shared_f32_i32_desc` 12.9,
  `kernel_argsort_f32_i32_desc_shuffle` one threadgroup 12.5) and ~3 us in
  `kernel_hy4_pool_expand`, growing with the context (a pool a four
  tokens); the core's selection form (`DS4_METAL_TOPK_SELECT_MIN`) ran 83 us
  a layer at 48K. `kernel_hy4_topk_expand` (`ds4_gpu_hy4_topk_expand_tensor`)
  runs one 512-thread threadgroup a row. Each score becomes an
  order-preserving key (the sign-flipped bits, -0 taken as +0 so the two
  zeros tie as the float compare does; -inf ranks below every finite score
  and above NaN, which takes key 0 and ranks last, ties by pool index).
  Four 8-bit passes, each a 256-bin histogram in threadgroup memory (each
  thread counts runs of equal digits before one atomic add, so the
  clustered top byte does not serialise on one bin) and a suffix sum,
  narrow the 511th key. The survivors (keys above it, then the ties at it
  by lowest pool index) are gathered in index order by simdgroup prefix
  sums, padded to 512, and sorted by score then pool index with the bitonic
  network the router uses (exchanges under 32 apart in registers). Each
  thread then writes its pool's members exactly as `kernel_hy4_pool_expand`
  does, plus the current group; `idx_picked` is no longer written on this
  path (only the expand read it). The order is a strict total order, so the
  selection is deterministic; it is the core path's output wherever no two
  chosen scores are equal, and differs only in place among exact ties
  (which pool of a tie at the cut is taken, and the order of tied pools),
  so the attention's bits move only then. It takes up to 512 pools of up
  to 65,536 (262,144 tokens at a pool a four); past either, or on a device
  whose pipeline does not run 512 threads, the core top-k and the expand
  run as before. Decode, verify blocks, session batches and prefill chunks
  all take it, one threadgroup a row. `make test-hy4-kernels`
  (`test_topk_radix`) runs 511 of 511, 600, 2,048, 12,288 and 65,536 pools
  at 1, 4 and 97 rows and 512 of 2,048 at 4, with quantized rows full of ties,
  planted repeats, -0 and +0, and -inf or -FLT_MAX causal tails (some
  rows with fewer live pools than picked): the output, poisoned first, is
  `kernel_hy4_pool_expand` of the CPU's score-then-index order bit for bit,
  every pool above the cut score is in the core top-k's set and the two
  pick the same scores. `DS4_HY4_TOPK_RADIX=0` keeps the core top-k and the
  expand; it is a TP split switch, since ranks must agree on the order.

- **The attention gate rides in the v_b row dot (2026-11-22).** The M5 Max
  8K decode timeline (measure18) ran `kernel_hy4_gate_mul` 42 times a token
  at ~3.6 us, right after the v_b row dot wrote `heads`: a dispatch at its
  floor, so by the rule above it goes into the dispatch beside it. The row
  dot's writer (`core_head_rowdot_sg_q8_0_at`, given a gate pointer, which
  the core kernels and k_b do not pass) multiplies its sum by the gate with
  gate_mul's statement (`h *= 1.0f / (1.0f + exp(-g))`), indexed like
  `heads`; `kernel_hy4_rowdot_gate` and
  `ds4_gpu_hy4_rowdot_gate_tensor` run it. Decode, verify blocks, session
  batches and the DFly2 drafter take it wherever v_b is Q8_0 on the row-dot
  path; prefill chunks on the row-dot matmul and head-cut tensor ranks
  (whose gate_mul also covered the heads they do not own) keep gate_mul.
  The gated outputs are the row dot and gate_mul's bits (`test_rowdot_gate`,
  64 and 32 heads, 1 and 4 rows).
  `DS4_HY4_GATE_RIDE=0` keeps gate_mul; it is a TP split switch.

- **The KV fold and q's rope ride inside the dispatches beside them
  (2026-11-22).** The M5 Max 8K decode timeline (measure17) ran, a token,
  `kernel_hy4_kv_fold_h` (one threadgroup, 42 x 5.9 us) and the core rope on
  q (42 x ~4 us) as dispatches of their own, each at the dispatch floor.
  Following the rule above (work meant to hide under a long dispatch goes
  inside it as extra threadgroups, in the serial encoder), a decode row's
  q_b matvec (window layers, `kernel_hy4_qb_kv_fold_r2[_h]`) or q_b and
  indexer q_b join (sparse layers, `kernel_hy4_qb_join_kv_fold_r2[_h]`)
  runs the core's two-output `kernel_mul_mv_q8_0_f32_impl` in its first
  threadgroups and the KV fold (`hy4_kv_fold_row`, the one body
  `kernel_hy4_kv_fold` runs too) in one more; the fold reads only `kv`, which the first join
  wrote. That threadgroup's 128 threads (32 x the matvec's four
  simdgroups) are the fold's own `ds4_gpu_rms_norm_threads(512)`, so its
  reduction is the fold's; where they differ (`DS4_METAL_Q8_MV_NSG`) or a
  rounding bracket is open, the dispatches stay separate. The k_b row dot
  (`kernel_hy4_rowdot_q_rope`, the core's `core_head_rowdot_sg_q8_0_at`)
  gets one more row of threadgroups, one a head, that rope q's last 64
  values of the head with the core's `ds4_rope_tail_pair_affine_row`; the
  dot reads only the first 192, and attention reads the roped tails after
  the dispatch. The rope rides only where the rank holds every head (a
  head-cut tensor rank keeps its own rope dispatch) and q's rope moves from
  the KV step to the row dot. One decode row only: prefill, verify blocks,
  batched sessions and image chunks keep the separate dispatches. 84
  dispatches fewer a token; q, the indexer q, `kv_lat`, `kv_rot`, both rings
  and the row dot are the separate dispatches' bits (`test_hy4_kernels`,
  window and sparse, f32 and half rings, positions 0, 519, 520 and 1,301 in
  a 520-row ring). `DS4_HY4_RIDE=0` keeps them apart; it is a TP split switch.
- **The MoE tail rides in the MoE kernels (2026-11-22).** The M5 Max 8K
  decode timeline (measure18) had `kernel_core_moe_exact_to_f32` (41 x 3.3 us)
  and the shared expert's `kernel_swiglu_flat_f32` (41 x 3.4 us) a token as
  dispatches of their own, at the floor. On the one-row join path of one
  machine `hy4_experts` calls `ds4_gpu_core_moe_pair_batch_tail_tensor`: the
  integer down also writes `g->moe` as the convert kernel would, and the pair
  dispatch's extra threadgroups write `shared_mid` with the flat SwiGLU's
  function (rule above: hidden work goes in as more threadgroups). Both are
  the separate dispatches' bits (`test_pair_tail`, see SHARED_GPU_LAYER's
  exact combine); tensor ranks, expert servers, several rows and per-row
  experts keep the dispatches. `DS4_HY4_MOE_TAIL=0` keeps them everywhere;
  it is a TP split switch.

- **Two decode folds, each the separate kernels' bits.** A layer's KV row
  ran `kernel_hy4_kv_norm` (~3.7 us), the core rope tail on its one 64-wide
  rotary head (~3.6 us) and `kernel_hy4_kv_store_h` (~2.8-3.3 us) back to
  back; `ds4_gpu_hy4_kv_fold_tensor` (`kernel_hy4_kv_fold`/`_h`) does all
  three in one threadgroup a row. The norm is `kv_norm`'s arithmetic, the
  rope calls the core's own `ds4_rope_tail_pair_affine_row` (the M3/M5
  one-row kernel's body; the batch kernel runs the same expressions), and the
  ring takes the same `KT(value)` conversion, so `kv_lat`, `kv_rot` and both
  rings are bit for bit the chain's (`test_hy4_kernels`, 1, 4, 64, 97 and
  1,024 rows into a wrapping ring, f32 and half). The attention input stops
  norming the KV row and the attention's own step folds it from the raw `kv`
  row view (`hy4_rows` carries it); an image chunk's M-RoPE keeps the norm,
  rope and store as three dispatches. DFly2's KV pass folds the same way. The
  feed-forward's shared expert add goes too: `kernel_hy4_norm_hc_post_add`
  reads the routed output and the shared expert and adds them as the add
  kernel does before the norm and the stream post, so the sum's bits are the
  same and one dispatch a layer goes; steering keeps the add, norm and post
  apart. `DS4_HY4_DECODE_FOLD=0` keeps the separate dispatches. It is not a
  TP split switch: the folds are exact, so ranks with it on and off hold the
  same bits.

- **The prefill cap follows the engine's prefill chunk.** `hy4_family_check`
  takes `e->prefill_chunk` (`--prefill-chunk`, the model setting
  `prefillChunk`, which the supervisor passes to every rank) clamped to
  128..4,096 (`HY4_ROWS_MAX`); unset, the cap is 2,048 (`HY4_ROWS_DEFAULT`,
  and the planner's unset default): on the M5 Max at 8K prompts a 1,024-row
  chunk prefilled 660-695 t/s, 2,048 735-770 and 4,096 722-728. The cap halves
  while it exceeds the context, as before. That one value sizes the graph's
  scratch, the expert tiles, the TP buffers of the leader and the expert
  workers, the window rings (512 + cap rows), the lockstep row floor and the
  graph. `graph_context` and `layer_kv_bytes` compute from the chunk they
  are given (`hy4_prefill_cap_for`) and leave the family's value alone.
  Before, the cap was fixed at 1,024 and a 2,048- or 4,096-row chunk setting
  ran 1,024-row chunks. The Engram staging holds 4,096 rows, the most a chunk
  now takes; a session batch stays at most 1,024 rows (`HY4_BATCH_MAX`). The
  planner reads `prefillChunk` from the model row (and the stage-bytes
  request) and prices the same cap with the same clamp and halving: at 256K
  a 4,096-row chunk prices a two-machine tensor leader at 11,131,871,232
  bytes (7,597,985,792 at the 2,048 default, 5,922,398,208 at the old 1,024)
  and an expert worker at 1,812,987,904 (914,231,296; 556,208,128), the
  worker equal to what `tests/test_hy4_tp_schedule`
  allocates and the leader's graph, 10,929,496,064 bytes, equal to what
  `tests/hy4_graph_bytes HEADER BYTES --prefill-chunk 4096` allocates at the
  real shapes (`tests/supervisor_c_test.sh` holds both). The sizing
  functions take the cap as an argument: a graph passes `g->cap`, the
  estimate hooks `hy4_prefill_cap_for(chunk, ctx)`, and only
  `hy4_prefill_cap` reads the family's value.
  Growing a call's chunks from 256 rows (256, 768, then the cap) so each
  chunk's Engram rows were read behind the chunk before was tried and not
  kept: it removed the first chunk's GPU idle, but on the M5 Max (measure21,
  2026-11-22, with a step's Engram reads already started before its first
  layer) the 8K prompts prefilled in 11.90 and 11.71 s against 11.74 and
  11.51 s with cap-sized chunks, and 1K prompts at 648 and 475 t/s against
  738 and 730 cap-sized the round before (measure20), since a 256-row chunk
  still streams nearly every expert's weights.

- **The four-stream read is two dispatches, not four.** On the M5 Max at 8K
  each of a token's 84 reads ran `kernel_rms_norm_f32_4` over the 12,288
  stream values (~4.3 us), the F32 hc fn mat-vec 12,288 -> 8 on 8
  threadgroups (~6.1 us), `kernel_hy4_hc_pre` (~3.1 us) and
  `kernel_hy4_hc_read_norm` (~5.6 us), all latency-bound: ~19 us x 84, about
  1.6 ms a token. `ds4_gpu_hy4_hc_pre_read_tensor` runs
  `kernel_hy4_hc_mix_part` (48 slices of 256 values a row, each writing its
  eight fn dots and its sum of squares, reduced in a fixed order) and
  `kernel_hy4_hc_pre_read` (one threadgroup a row sums the slices in order,
  factors the plain norm out of the dot, `mix = raw / sqrt(ss / 12,288 + eps)`,
  writes both gates to `split` as `kernel_hy4_hc_pre` does, then reads the
  streams into `pre` and `normed` as `kernel_hy4_hc_read_norm` does). Same
  math, new bits, at every row count together, so decode, verify, batched
  rows and prefill agree with each other; a row alone is a 97-row batch's
  bits (`test_hy4_kernels`). The partials, rows x 48 x 9 floats, live in
  `flat`, the plain norm's output, which the fused read no longer writes and
  which nothing else reads between the reads (the head's own hc, with its
  four-output fn, still uses it). `DS4_HY4_HC_FUSED=0` keeps the four
  dispatches; it is a TP split switch so every rank agrees on it.

- **The post sums the next block's stream mix (2026-11-22).** The M5 Max 8K
  decode timeline had, a token, `kernel_hy4_norm_hc_post` (one threadgroup,
  43 x 7.7 us), `kernel_hy4_norm_hc_post_add` (one threadgroup, 41 x 7.8 us)
  and `kernel_hy4_hc_mix_part` (48 threadgroups, 84 x 4.7 us) back to back,
  then `kernel_hy4_hc_pre_read` (84 x 7.4 us). The post writes the four
  streams and the mix is the next thing that reads them, so
  `ds4_gpu_hy4_norm_hc_post_mix_tensor` (`kernel_hy4_norm_hc_post_mix` and
  `_add_mix`) runs the post on the mix's grid: every threadgroup redoes the
  value's rms scale with the post's own thread count, stride and
  `hy4_rms_scale`, writes its 256 stream values (and `normed` from the first
  stream's slices) with the post's expressions, and sums its slice's nine
  partials with the mix's thread-per-value layout, `simd_sum` and in-order
  group sum into `flat`. `ds4_gpu_hy4_hc_read_mixed_tensor` then runs only
  `kernel_hy4_hc_pre_read`. That is 84 dispatches fewer a token and the post
  spread over 48 threadgroups. The graph folds an attention post into its
  layer's feed-forward read and a feed-forward post into the next layer's
  attention read when that layer is in the slice and has no Engram table
  (the Engram writes the streams in between); the last layer's post (the
  head mixes through `output_hc_fn`), steering, the fused read off and every
  other writer of the streams take the separate dispatches: the graph keeps
  the fn the partials were summed for and a read uses them only for that fn,
  and an eval, a session batch and an Engram table clear it. The streams,
  `normed`, the partials and the read after them are the separate post and
  mix's bits (`test_hy4_kernels`, post and post with the shared expert add,
  1, 4, 64 and 1,024 rows). `DS4_HY4_SEAM_FOLD=0` keeps the separate
  dispatches; it is a TP split switch. The read that follows rides in the
  post too: measure18 still had `kernel_hy4_hc_pre_read` (one threadgroup of
  768) 84 times a token, 7.5 us at 8K and 8.1 at 48K, right after the post's
  48 threadgroups of the same 768. `kernel_hy4_norm_hc_post_mix_read` and
  `_add_mix_read` run the post's slice (`hy4_post_mix_slice`, the one body
  of both post kernels), then count the slice in on a row counter as the
  split attention merges its blocks: a device-and-threadgroup barrier, the
  first thread's `atomic_fetch_add_explicit` (relaxed) between two seq_cst
  device fences, the last arrival storing 0 back. The row's last threadgroup
  runs `hy4_hc_pre_read_row`, the one body `kernel_hy4_hc_pre_read` runs,
  with its 768 threads and reductions, reading the other slices' streams
  and partials through `coherent(device)` pointers (`normed` too, which it
  overwrites after the post's first-stream slices wrote it). Sources:
  msl-coherent-device-qualifier, msl-device-threadgroup-coherence,
  msl-fence-seq-cst-device, msl-atomic-relaxed-atomicity,
  msl-fence-seq-cst-visible. The counters are one uint a row for up to
  4,096 rows (the prefill cap's ceiling), zeroed once and reset with the
  attention's at each step; more rows, a concurrent encoder or a missing
  pipeline post with the plain fold and keep the read. The graph marks the
  fn the read rode for and the next read of that fn is skipped; decode,
  verify blocks, session batches and prefill chunks under 96 rows take it.
  A step of 96 rows or more outside exact-rows mode (the prefill matrix
  path's threshold) takes neither fold: the 48K prefill timelines on the M5
  Max (2026-11-22) spent 366 ms (fold, measure18) and 439 ms (fold and read,
  measure19) of a 2,048-row chunk in the post kernels, against 149 ms for
  the separate post, mix and read (measure17). The
  streams, partials, gates, streams sum and norm are the separate post and
  read's bits at 1, 4, 64 and 1,024 rows, post and post with the add, run
  twice in a row so the counters are shown back at zero (`test_seam_fold`).
  `DS4_HY4_SEAM_READ=0` keeps the read's dispatch; it is a TP split switch.

- **Routed experts are summed as integers, so a split equals one machine.**
  `DS4_GPU_MOE_SUM_COMPACT` keeps all 40 fractional bits at the existing
  ±2^22 term clamp for the sixteen routed slots. A rank runs only the
  experts it owns (`tp_expert_base`); the pair adds the partials on the GPU
  and larger worlds add them in the transport before
  `ds4_gpu_core_moe_exact_to_f32_compact_tensor` converts to the latent.
  The FFN payload is one 13,824-byte row per token, the 1,536 uint64 low
  words followed by their signed carry bytes. The one-row, batched and
  large FFN gates carry that layout; the ATTN and SELECT payloads keep
  their old geometry. Large FFN gates name it with
  `DS4_TP_BIG_SHAPE_HY4_EXACT`. TP peers require the same protocol version.
  Down may be Q4_K, Q6_K or Q8_0. The resident and streamed pair forms use
  the same term and carry; pair-major dispatch remains float-only.
- **A prefill chunk's experts run on the grouped tiles, still summed as
  integers.** `ds4_gpu_core_moe_pair_batch_tiles_tensor` uses the same
  compact sum in `pair_batch`'s grouped pass: from 96 rows the core's `mul_mm_id` tiles
  (map `kernel_mul_mm_id_map0_ne20_16`, Q4_K or Q8_0 gate and up, then the
  f16-input Q4_K, Q6_K or Q8_0 down) write each (row, slot) down row, and
  `kernel_core_moe_exact_slot_sum` adds a row's sixteen slots as
  `rint(term * 2^40)` in the pair kernels' format, skipping by id a slot
  whose expert the rank does not own. A tile computes each element from its
  own row's K walk, so a row's partial is the same bits whatever rows
  share its chunk and wherever it sits, and a rank lists exactly one
  machine's tokens for each expert it owns: the ranks' sum is one machine's
  bit for bit, and a pipeline stage's rows are one machine's for the same
  chunking. `hy4_experts` takes it for a session's own prefill chunk
  (`!rows_exact`) with `DS4_HY4_MOE_TILES` on (the default; the ranks agree
  on it through the split switches); one row, a batched decode step and
  chunks under 96 rows keep the pair kernels. The tiles stage the latent and
  the gate/up product in half, so a prefilled row is not bit for bit its
  decode (as on GLM-5.3, Qwen3.8 and Muse), and a session prefilled in other
  chunk sizes (a restore past a different boundary) may differ in its last
  bits; `DS4_HY4_MOE_TILES=0` keeps the pair kernels everywhere.
  `tests/test_hy4_kernels` (`test_moe_tiles`) holds the three layouts at 96,
  1,024 and 4,096 rows: within 2e-3 of a double reference (a dropped router
  weight exceeds it), each row's partial the same bits at every row count and
  under a permutation of the chunk, 2 and 3 ranks' partials summing to one
  machine's bit for bit, outputs poisoned first.
- **On the tensor units, a prefill chunk's experts take the core's NAX tiles,
  still summed as integers (`DS4_HY4_MOE_NAX`, on by default; the ranks agree
  through the split switches).** From 96 rows with the tiles' rule,
  `hy4_expert_pairs` calls `ds4_gpu_core_moe_mm_exact_tensor` when
  `ds4_gpu_core_moe_mm_exact_available` says the device has the tensor units
  and the formats load there, and the graph's gate, up, and down expert
  ranges are already registered. Sparse SSD registration takes the streamed
  pairs instead, even at 96 rows. This is decided before encoding. The
  NAX path builds each expert's list of (row, slot) pairs
  from the selection (owner-masked on a rank, under the rank's expert
  window), gathers the half input rows sorted by expert, runs the gate/up
  SwiGLU and the down product on `kernel_core_moe_mm_mid_naxsg` and
  `kernel_core_moe_mm_down_naxsg` only (pinned: the routed, pair and
  double-buffered variants the core picks by device are never taken, so a
  MacBook rank and a Studio rank run the same kernels), and adds each row's
  sixteen unweighted down rows in `kernel_core_moe_exact_slot_sum`'s weights
  mode, `rint(w * row * 2^40)` with the same compact sum and owned-expert skip, so
  the ranks' sum is one machine's bit for bit. Each output is its own pair's
  K walk from 0 in fixed steps on the tensor units, whatever rows share its
  64-row tile; each step is a `matmul2d` multiply-accumulate whose partial-sum
  order the MSL specification leaves undefined, so that an element's value
  does not depend on its place in the tile is measured, not specified, by the
  row-count and permutation checks below (as for the tiles and the head
  matmul). The core's NAX loader gained Q6_K and Q8_0 (one 16-value
  slice of a super-block or block, dequantized as `dequantize_q6_K` and
  `dequantize_q8_0` do it, checked against them bit for bit); only this entry
  takes them, so GLM-5.3, DeepSeek V4 and Qwen3.8 dispatch exactly as before
  (a GLM-5.3 or V4 Q4_K_M file's Q6_K expert downs could take the NAX path
  through it later). A Q4_K gate, up or down takes the `_q4kv` instances of
  the same kernels, which stage a Q4_K weight with one header load per four
  K steps and 16-byte quant loads; their halves are the loader's expression
  `(half)(d * scale * q - dmin * min)` on the same operands, and
  `kernel_core_moe_raw16_check` holds both against `dequantize_q4_K` bit for
  bit. The scratch (mid and partial rows, sorted half rows
  padded to 64 a used expert, at most rows x 16 + 63 x min(512, rows x 16),
  the half input and the lists) is priced as the larger of it and the tiles'.
  `tests/test_hy4_kernels` (`test_moe_nax`) holds the three layouts within
  2e-3 of a double reference at 97 rows, each row the same bits at 96, 97,
  1,000 and 1,024 rows and permuted, 2 and 3 ranks summing to one machine's
  bit for bit and the chunk differing from the tiles', outputs poisoned.
  One threadgroup a (row block, expert) walking all the expert's tokens
  (weights staged once per 128-token pass, no empty launches; the same bits)
  was tried and not kept: on the M5 Max's measure21 8K timelines
  (2026-11-22) the mid and downs took 4,207 ms over four 2,048-row chunks
  against 3,547 ms on the per-tile grid, a heavy expert's tokens running one
  pass after another in one threadgroup.
- **Two builds, by tensor role.** HY4 loads the Q4_K_M build and a Q8_0 build
  and nothing else (`hy4_expect_expert_types`): gate and up are Q4_K with a
  Q4_K or Q6_K down (the shipped `Hy4-flash-Q4_K_M.gguf` has 22 trunk layers
  Q4/Q4/Q4 and 19 Q4/Q4/Q6, and no Q5_K), or gate, up and down are
  all Q8_0. Any other mix stops at load naming the three tensors. Each of the
  three layouts runs on one machine and on a tensor world of 2 or 3, in the
  int64 exact mode and the float mode. One row and batches under 96 rows take
  the pair/down kernels below; from 96 rows a prefill chunk takes the grouped
  `mul_mm_id` tiles above in either mode, which zero the rows of an expert the
  rank does not own:

  | gate = up | down | pair kernel | down kernels (float / int64) |
  |---|---|---|---|
  | Q4_K | Q4_K, Q6_K | `q4_K_pair_swiglu2` (one row), `pair4` (batch) | `q4_K_down_simd`, `q6_K_down` / `_i64` |
  | Q8_0 | Q8_0 | `q8_0_pair_swiglu` | `q8_0_down_f32` / `q8_0_down_i64` |

  The Q8_0 kernels read the prelude's `block_q8_0` (a half scale and 32 int8
  values) and take each block's dot from `core_q8_0_block_dot`
  (`core/core_matvec.metal`): four lanes to a block, eight values a lane,
  `sumq += qs[i] * y[i]` then `sumq * d`, the helper
  `kernel_mul_mv_q8_0_f32_impl` and the shared gate/up also call. A
  simdgroup walks every block of its own rows and reduces with one
  `simd_sum`, so a row is not bit for bit the core matvec's, which splits the
  blocks across simdgroups. The load check asks
  `ds4_gpu_core_moe_pair_runs_types` and narrows it to the two builds. Every gate
  kernel in the table returns at once for a valid expert another rank owns,
  so that slot's mid keeps whatever was there (the down kernels skip the slot
  before reading it). `tests/test_hy4_kernels` checks the three layouts at
  512 experts, top 16 and the 1536 latent: the ranks' exact partials sum to
  one machine's bit for bit, each rank's float partial equals one machine's
  with the other ranks' weights at zero, owned mid rows equal one machine's,
  and foreign mid rows keep their poison (are zero on the grouped tiles).
- **Every routed expert type runs under a split.** The Q5_K gate/up kernel
  and the float Q5_K/Q6_K down kernels test ownership and index by
  `expert - tp_expert_base` like the Q4_K ones, so a file quantized as
  Q4_K_M with Q5_K or Q6_K experts opens under `tp.open`; GLM no longer
  checks expert types at `tp.open` or per layer. The opt-in Q4_K decode
  variants (grouped, group6/8/24, expert table, address table, gather and
  selected slots, batch expert table) build per-expert views from global ids
  without an ownership test, so a split takes the ownership-aware
  `mul_mv_id` pair and sum6 kernels in their place.
- **Workers are expert servers, and rank 0 is one machine.** Dense matmul
  from 17 rows (9 for K-quants), rope at two rows and more, and fast-math
  transcendentals take different kernels on the M5 and the M3 Ultra, so a
  rank's own latent and router selection could differ from rank 0's, and an
  exact sum would then join partials from different selections. The rule:
  anything computed redundantly comes from rank 0; anything split runs
  device-independent kernels and an exact sum. Rank 0 runs the whole graph
  exactly as its single machine does. Layer il's expert inputs ride the
  SELECT gate at (il-1, SELECT), the slot that comes after layer il-1's
  gates and before layer il's FFN sum: rank 0's `latent_down` and router
  write straight into the slot and it encodes the send role, so its GPU
  never waits; every worker encodes the receive role
  (`ds4_gpu_tp_gate_encode_role`, `ds4_gpu_tp_batch_gate_encode_role`; a
  prefill chunk past eight rows goes through `ds4_tp_big_gate_select`, shape
  kind `DS4_TP_BIG_SHAPE_SELECT`, from `tp_xin_out`/`tp_xin_in`, since the
  expert pairs write the FFN bounce buffer). The ids sit at 0 and the
  weights at the next 256-byte bound; the latent follows them in a one-row
  slot (6,656 B of 12,288) and starts at the second row of a batch slot, so
  the select footer (`DS4_TP_SELECT_FOOTER_BYTES` at the end of row 0) never
  lands on them. Each rank runs its experts in compact fixed point on those
  inputs and the FFN gate sums them. A worker (`tp_experts_only`) allocates
  only `moe_mid`, the bounce buffers, `tp_sum` and the select buffers, holds
  no KV, and skips embed, Engram, positions, attention and the head
  (`hy4_forward_experts`); its admission figure is that allocation
  (`hy4_worker_context`, from the same `hy4_tp_sizes_of`). A checkpoint
  pushed to it keeps the tokens and the position and reads past the rows.
  The residual hash is the last layer's selected ids, weights and latent and
  its compact sum, which every rank holds. A session made after the world is
  lost binds no world (`tp.active`).
- **Two arms, one setting.** Experts on the workers is the default. The model
  setting `tp_attn_split` (console "Attention split", `tpAttnSplit`) is the
  only switch: the supervisor always passes `DS4_HY4_TP_ATTN_SPLIT` from it
  (`0` when the setting is off or unset) and drops that name from the model's
  `extra_env`, so the planner, which reads the setting, and the engine agree on
  whether a worker holds its experts or the whole graph. On, it is the speed
  arm: every rank runs the whole graph with heads by rank, the attention
  output projected through each rank's columns
  (`ds4_gpu_hy4_attn_out_kslice_tensor`, one row or up to eight strided rows a
  call) and an ATTN gate with a float sum, Muse's convention; it is not
  bit-equal to one machine, and `tp.open` refuses it for a file whose attention
  output is not Q8_0. The ranks agree on it (split switches). The old
  `DS4_HY4_TP_WHOLE` arm, which no setting reached, is gone.
- **The Engram gate and the key-pool score spread their loads.** Both were
  one thread per output walking a wide row behind its own loads: the gate one
  thread per (row, stream) over 3,072 floats three times (~310 us a call, four
  a decode step on the M5 Max), the pool score one thread per (row, pool) over
  sixteen 128-wide heads (~115 us a call, twelve a step, the same at 1K and 8K
  context, so latency and not bytes). `kernel_hy4_engram_gate` now runs a
  threadgroup of 256 per (row, stream), its sums strided over the threads and
  reduced by `simd_sum` and the simdgroups in order, which changes their order
  and so the gate's last bits; `kernel_hy4_select_score` runs a simdgroup per
  (row, pool) with one lane per head, each head's dot still serial over its
  128 dimensions, and lane 0 adding the heads in head order.
  `kernel_hy4_engram_delta` had every one of a row's 3,072 threads repeat the
  row's serial 3,072-wide sum of squares (12 ms a call in a 1,024-row prefill
  chunk, 48 ms a chunk); it now runs a threadgroup of 256 per row that sums
  once (strided, `simd_sum`, the simdgroups in order) and then writes the
  row's four streams, which changes the sum's order and so the last bits.
  Each row's result depends only on its own inputs, so a row is the same bits
  alone and in a batch (`test_engram_gate`, `test_engram_delta`; the indexer
  test holds the score to its double reference and its top pick). A rank
  count in place of the core router select's bitonic network (each thread
  counting the experts better than its own, two barriers instead of 46) was
  slower on the M5 Max, ~40 against ~27 us a call at 512 experts (512 reads
  a thread), and went back; `test_router_select` stayed, holding the network
  to a reference sort with tied leaders. The network itself now exchanges
  in registers below 32 apart (`kernel_core_router_sigmoid_select_shuffle`,
  `DS4_METAL_ROUTER_SELECT_SHUFFLE`, on by default): each thread carries its
  (score, index) pair, partners below 32 apart trade through
  `simd_shuffle_xor` and the rest through two alternating threadgroup
  buffers, ten barriers at 512 experts instead of 45, and both threads of a
  pair decide the swap from the same two values with the network's own
  comparison, so the picks, their order, the probabilities and the weights
  are the network's bits (`test_router_select` memcmps the two). The 8K
  decode timeline on the M5 Max (measure18, 2026-11-22) had the network at
  41 x 11.9 us a token.
- **The key-pool score runs on the tensor units (`DS4_HY4_SELECT_NAX`, on by
  default).** The simdgroup-per-pool kernel ran each head's 128-wide dot
  serially in one lane: on the M5 Max's 8K encoder timeline it took 19.5 ms
  a sparse layer for a 1,024-row chunk at 7-8K (~0.44 TFLOPS), growing with
  the pool, and ~17 us a decode step at 8K. `kernel_hy4_select_score_nax`
  runs one row and 128 pools a threadgroup, each simdgroup 32 pools, the
  sixteen heads as the 16 rows of `ds4_core_frag_mma_t`'s 16x32x16 half
  products into float. The query and the pool stay f32 on the device and
  each is split into a half and the half of its remainder; three products
  (high by high, high by low, low by high) keep a dot to about 22 bits,
  because HY4 pools its keys in fp32 for the same reason upstream gives
  (a bf16 interior flips which groups a query recalls). That is why it does
  not take the core's `kernel_core_indexer_scores_nax`, which rounds the
  query and keys to half. The weighted relu is summed over the heads by
  shuffles, a new order, so every row count (decode, verify, batched rows,
  prefill) takes it and a row is the same bits alone and in a batch; the
  scalar kernel's bits are gone where the device has the tensor API. Ranks
  agree through the split switches (`DS4_HY4_SELECT_NAX=0`); a machine
  without the tensor API keeps the scalar kernel, so ranks on chips with and
  without it can pick different pools at a near-tie. `test_select_nax` (37 and
  300 pools, 97 rows, masked tails, a partial last tile) holds every live
  score within 1e-5 of the double reference and rows 0, 1, 48 and 96 alone
  to the batch's bits.
- **Decode runs on the leader alone (`DS4_TP_DECODE_LEADER`).** In every arm
  the leader holds the whole session, so the family has `tp.leader_alone`,
  `tp.leader_alone_refused` and `tp.lockstep_min_rows` (two prefill chunks:
  4,096 at the default 2,048-row cap) and no `session.tp_local_state` or `tp.rank_slice`: no rank holds
  state of its own. Alone, the graph parks its world and head cut and runs
  the one-machine path; the refusals are a world of one and a leader whose
  expert window is not `0+N` (`ds4_tp_leader_expert_window_refused`, shared
  with every family that decodes on the leader), and the driver says the
  refusal once (`ds4_session_tp_alone_allowed`).
- **`DS4_HY4_MOE_PER_ROW=1` is one machine's compare arm.** It runs one
  `pair_one` per row instead of the compact exact batch; `tp.open` refuses
  it in a world. A sparse SSD stage packs each row's selected experts into
  one reusable buffer in slot order and runs the same FP32 kernels. This
  opt-in reserve is distinct from the normal exact SSD path.
- **Attention is one parallel kernel, and a row's bits do not depend on
  the batch.** `kernel_hy4_attention` runs a threadgroup of 256 per row and
  group of eight heads (the serial one-thread-per-head kernel before it took
  98% of a ~1K decode step on the M5 Max, 1.65 s of 1.69 s, and the
  one-threadgroup-per-head kernel after it read every key once per head:
  HY4 is MQA, one 576-float key row a token shared by all heads). The key
  list is cut into 64-key blocks counted from the list's start. The eight
  queries (each head's 512 absorbed floats from `q_abs` and its 64 rotary
  floats read in place from `q`, the last 64 of the head's 256; the copy
  that gathered them took 42 x 6.1 us of a decode step and 16 MiB of priced
  scratch at 1,024 rows) sit in threadgroup memory (8 x 576 floats); for a block, simdgroup
  g scores keys 8g to 8g+7 against all eight heads as one 8x8
  `simdgroup_float8x8` tile, staging its own eight keys 32 floats at a time
  in a private 1 KB and taking 72 `simdgroup_multiply_accumulate` steps in
  dimension order (the keys loaded transposed). Simdgroup h then takes head
  h's block max (`simd_max`) and its exp sum (two `simd_sum`s added in key
  order) from the 8 x 64 score tile, and simdgroup g multiplies the eight
  heads' weights by its own 64 of the 512 value dimensions, staged 8 keys by
  32 floats, key tile after key tile. The block's values go through its
  staging back to scalar lanes, because the language leaves which thread
  holds which matrix element unspecified, and meet the running sums in one
  merge (`hy4_attn_mix_of`, `hy4_attn_mixed`: `precise::exp` and explicit
  `fma`), with the denominator-only sink applied last (`hy4_attn_close`).
  Threadgroup memory is 28.9 KB (queries 18,432 B, staging 8,192, scores
  2,048, slots 256, merge factors 64), and a block takes four threadgroup
  barriers where the scalar kernel took 32. Dead and future keys are zero
  rows with a zero weight, so they add an exact zero. The language calls the
  order of a matrix product's partial sums undefined, so a row's bits rest
  on a measured property the MoE tiles and the head matmul rest on too: a
  hardware product gives an element the same value whatever fragment row or
  column it sits in. A head sits in row (h - head0) mod 8,
  so a rank's head run moves it, and `test_attention`'s runs of 0+21 and
  21+22 of 64 heads and 0+10 and 10+12 of 32 check that property with every
  row count, split and unsplit. The KV ring is half precision by default,
  the reference engines' choice: `kernel_hy4_kv_store_h` writes each latent
  (after its norm) and rotary value (after its rope) rounded to nearest even
  (source: msl-float-to-half-rte), the ring takes half the memory (at 256K
  the twelve sparse layers' rings and the window rings are 3,676,962,816 B
  instead of 7,353,925,632), and the attention widens each staged key and
  value to float on load (half to float is exact, source:
  msl-half-to-float-lossless) and runs the same float products,
  accumulators and merge. Half products are not an option: a simdgroup
  product takes all four operands in one element type (source:
  msl-simdgroup-multiply-accumulate, msl-simdgroup-mma-one-type), so half inputs would accumulate in
  half, about 2^-11 an add over 576-wide dots. The model setting
  `hy4KvF32` (registry `hy4_kv_f32`, passed to every rank as
  `DS4_HY4_KV_F32`) keeps the ring in floats and is priced that way. Every
  path reads the same ring, so the bits above stay independent of the
  batch, head run, split and group width. `tests/test_hy4_kernels` holds
  the half ring's output to a double reference on the rounded keys and
  values within 1e-5 and to one on the unrounded keys and values within
  the rounding bound: each stored value moves by at most u = 2^-11 of
  itself, a score by u·A_j (A_j the scaled sum of |q_i k_ij|), the softmax
  weights by 2u·p_j·max A, so an output by u(1 + 2·max A)·max |v|, plus the
  float path's 1e-5 and a tenth for second order. It also holds the half
  store to the host's round-to-nearest-even bit for bit and keeps the f32
  path's tests. Floats in the products throughout: half queries
  would round each value at about 2^-11, far outside the 1e-5 bound over
  576-wide dots and 2,052 keys. When rows times head groups is
  under 128 and the partials fit in 32 MiB, each block gets its own
  threadgroup and writes its partial, and the last of a (row, head group)'s
  threadgroups to finish merges blocks 0 to n-1 with the same functions in
  the same order the separate combine kernel did, one simdgroup a head;
  otherwise one threadgroup merges them in turn. The partials go through
  `coherent(device)` pointers (device memory is threadgroup-coherent by
  default, source: msl-device-threadgroup-coherence,
  msl-coherent-device-qualifier); each threadgroup's thread 0 fences
  (`atomic_thread_fence`, `memory_order_seq_cst`, device scope, source:
  msl-fence-seq-cst-device), adds one to the group's counter with a relaxed
  atomic (one adder sees the last count, source:
  msl-atomic-relaxed-atomicity) and fences again before the merge reads the
  others' partials (source: msl-fence-seq-cst-visible); the last threadgroup
  sets the counter back to zero, and `ds4_gpu_hy4_attention_counters_reset`
  zeroes all of them on the host before each HY4 batch that can split
  (`hy4_forward`, `hy4_rows_step`, the DFly2 draft), when nothing is in
  flight: each of those batches ends in a waiting `ds4_gpu_end_commands`
  that also waits the layer flush's commits, and the session batch starts
  after `ds4_gpu_wait_committed`, so a batch cut off mid-dispatch cannot
  leave a count that merges a later split early or never. The 128 counters are a process-wide scratch
  beside the partials, and like the partials (at most 32 MiB) they are not
  in the graph's priced bytes. Consecutive attention dispatches reuse them
  only because the batch encoder is serial, a dispatch starting after the
  one before it finishes (source: mtl-dispatch-serial); HY4 never turns on
  the concurrent encoders (`ds4_gpu_set_verify_concurrent`, the parallel
  feed-forward), and the host refuses a split attention in one rather than
  merge through counters a concurrent dispatch could share. Before, the
  separate `kernel_hy4_attention_combine` took 42 x 11.2 us of a 30.9 ms
  decode step on the M5 Max. The blocks were 256 keys first: a decode step then had
  16 threadgroups on a window layer and 36 on a sparse one, each head's
  simdgroup walking 256 keys twice, and attention took 28.3 of a 56 ms step
  on the M5 Max (10.2 with one threadgroup per head); 64-key blocks give 64
  and 132. Every kernel in the attention path opens with
  `#pragma clang fp reassociate(off) contract(off)`: under the library's
  fast math a split row came out an ulp from the unsplit one (the same
  source on both paths), and with reassociation and contraction off every
  path does the written operations in the written order.
  Merging a partial into the empty state returns it bit for bit, so both
  paths do the same arithmetic in the same order: a row's output from this
  kernel is the same bits whatever the batch, prefill chunk, a rank's head
  count, or decode against prefill, which batched sessions, a KV restore
  against a fresh prefill and TP ranks against one machine rely on.
  A prefill of 32 rows or more over a head run that is a multiple of 16
  takes `kernel_hy4_attention16`, the same template with sixteen heads a
  threadgroup: each staged key tile feeds two score products (heads 0-7 and
  8-15) and each staged value tile two weight tiles, so the staged bytes per
  head halve. Its queries (16 x 576 floats would not fit beside the staging)
  are `simdgroup_load`ed from device memory, and it stages keys 64 floats at
  a time (20.9 KB of threadgroup memory). Head h still sits in row h mod 8 of
  its own 8x8 operand, so every product takes the same operands in the same
  order as in a group of eight. Both widths stage with float4 loads and load
  a simdgroup's next key or value tile into registers before the current
  tile's products. A 64-key block whose slots are all dead (a window row
  before position 511, a selected list's pools past the tail, both a suffix)
  is not staged or multiplied: it applies the merge the read block would
  have applied, `hy4_attn_mix_of(m, -FLT_MAX)` with a zero sum and zero
  values. Every path (decode, prefill, split or not, eight or sixteen heads,
  a rank's head run) takes the same skip, so a row's bits still do not
  depend on which path ran it. The f32 ring, the DFly2 drafter, a machine
  without the tensor API and `DS4_HY4_ATTN_NAX_ROWS=0` call it; every row
  count on the half ring takes the tensor units (below). No
  core kernel computes it: the core's indexed and flash attention read half
  keys equal to their 512-wide values, and GLM's indexed decode ropes keys
  and projects values inside the kernel. `tests/test_hy4_kernels` holds it
  to a double-precision reference within 1e-5 of each head's largest output
  (32 and 64 heads, window 512, 2,052 selected, the production width that
  ends in a short 33rd block, with dead and future entries,
  positions 1 to 4,000), requires each row's heads to be the same bits at
  rows 1, 4, 64, 97 and 1,024 and in a rank's half or third of the heads
  (split and unsplit, groups of eight against sixteen), and, on dead-key
  suffixes (window rows before 511, selected pools past the tail, positions
  0, 100 and 300), every head of rows 0, 96 and 1,023 against the reference
  and rows 1 and 97 in the whole and a third of the heads against the
  1,024-row run's bits, a split one-row run repeated three times the same
  bits each time (its counters back at zero), with outputs poisoned first and heads outside the run still
  poisoned, and checks that a dropped sink exceeds the bound.
- **Rejected: single-row Q8_0 projections for short prefill.** At 95 tokens,
  the installed default gave 173.7 / 177.3 prefill tok/s (prose / code);
  the single-row arithmetic gave 68.9 / 67.6. Output hashes differed on
  four of eight prompts, including a 2,112-token prompt with a 64-row tail
  (benchmarks `20261123-023322-20e3` and `20261123-023359-84f6`).
- **A prefill chunk's per-head products are one matrix product
  (`DS4_HY4_ROWDOT_MM`, on by default).** `k_b` (192 to 512 a head, read at
  stride 256 from `q`) and `v_b` (512 to 256 a head) took 20-24% of a
  1,024-row chunk on the M5 Max as `kernel_core_head_rowdot_rows`, one
  threadgroup a (row, head) reading that head's whole weight again. A
  session's own chunk of 96 rows or more (`!rows_exact`, the MoE tiles'
  rule) now calls `ds4_gpu_core_head_mm_rows_tensor`: one dispatch of the
  core's staged Q8_0 tile kernel with the heads of the run as its batch
  (weights a head apart by `nb02`, inputs by `nb12`, outputs by `dst_nb2`),
  pinned to the staged kernel with no K split so the kernel never changes
  with the row count. A row's output is its own row's K walk: 64 at a time
  from 0 in one order, each from that row's half activations and the
  head's weights. Each 16-wide step is a hardware matrix multiply-accumulate,
  whose partial-sum order the MSL specification leaves undefined, so that an
  element's value does not depend on its place in the fragment is measured,
  not specified: the test's 96-, 97-, 1,024-row, permuted and head-run bit
  checks hold it on each chip the kernel tests run on (the MoE tiles rest on
  the same measurement). One
  row, verify and the batched decode keep the row dot; the activations are
  half, so a prefill row is not a decode row's bits, as with the MoE tiles.
  Ranks agree through the split switches (`DS4_HY4_ROWDOT_MM=0`). The core
  stages ordinary and per-head products in one half buffer. An ordinary
  compatible matmul can require heads x 256 (or the leading dense
  layer's 13,824) even below 96 rows. From 96 rows the V product can
  grow the same buffer to heads x 512: 64 MiB at the 2,048-row default
  cap with a window layer, 32 MiB with only sparse layers. The graph-byte
  fixture and planner price the larger span, not the sum. GLM-5.3's
  session-rows prefill calls the same row dot (`ds4_metal_glm53.m`) and
  could take the entry; it is not wired here. `tests/test_hy4_kernels`
  holds both shapes to a double reference within 3e-3 at 64 heads, and
  requires each row's heads to be the same bits at 96, 97 and 1,024 rows
  and permuted, heads 0+21, 21+22 and 43+21 to be the whole run's with the
  rest still poisoned, and the chunk to differ from the row dot's.
- **Attention runs on the tensor units (`DS4_HY4_ATTN_NAX` for a session's
  own chunk of 96 rows or more, `DS4_HY4_ATTN_NAX_ROWS` for every other row
  count, both on by default).** The 8K encoder timeline on the M5 Max put
  `kernel_hy4_attention16` at 39% of prefill (a window layer ~15 ms and a
  sparse layer ~30 ms a 1,024-row chunk at long positions, ~5 TFLOPS of
  `simdgroup_float8x8` products), and a decode step's attention at 53 us a
  window layer and 81 us a sparse one at 8K. On the half ring both now call
  `ds4_gpu_hy4_attention_nax_tensor`, the core V4 tensor-unit attention's
  structure on HY4's keys: one row and sixteen heads a threadgroup, 128-key
  tiles, each simdgroup 32 keys, 16x32x16 half products into float through
  `ds4_core_frag_mma_t`. The 576-wide keys are the half ring's 512 latent and
  64 rotary values as stored; the query is read in float, scaled by 1/16 (a
  power of two, exact), and split into a half and the half of its
  remainder, two products, so a score keeps about 22 bits of the f32 query
  against the half key; P is split the same way before its product with the
  half values. Each tile is reduced on its own (its own max, its P, its sum
  and its P V from zero) and then folded into the row's state in tile order
  with the exact kernel's merge (`hy4_attn_mix_of`, `hy4_attn_mixed`,
  `hy4_attn_close`, reassociation and contraction off). A whole row in one
  threadgroup (`kernel_hy4_attention_nax`) folds as it goes. Up to eight
  rows (`DS4_HY4_ATTN_NAX_FEW_ROWS`: a decode step, a verify block of up to
  `DS4_SPEC_WINDOW_CHUNK` rows, each batched row's own call, a prompt's last
  rows) take `kernel_hy4_attention_nax_dec` instead, and refuse a concurrent
  encoder (its partials are one buffer; HY4 never opens one) rather than
  take the whole-row kernel's other bits: the
  8K timeline on the M5 Max (2026-11-22) put a decode step's whole-row tile
  threadgroups at ~43 us with sixteen of them in flight a window layer, and
  giving each 128-key tile its own threadgroup with the same per-tile work
  (`DS4_HY4_ATTN_NAX_ROWS` split kernel, then prefetching the next keys,
  then independent product chains) left it ~2.2 ms a token, bound by each
  threadgroup's chain of products. The few-row kernel gives each 32-key tile
  a threadgroup whose four simdgroups split the 576 key dimensions (144
  each, nine products), sums their scores in order ((0+1)+(2+3)), takes the
  tile's max and sum with eight threads a head, and has each simdgroup take
  128 value dimensions in two products; it writes the tile's max, sum and
  P V (at most 8 rows x 32 heads x 64 tiles x 516 floats, 33.8 MB, a sparse
  layer's, each tile 16-byte aligned). `kernel_hy4_attention_nax_merge`
  gives each head 512/128 simdgroups of 128 value dims: it takes the tiles'
  largest max M, weighs every tile by `exp(t - M)`, sums the weighted tile
  sums by lane and `simd_sum` and the P V in tile order with `fma`, and closes the row with the sink
  (`hy4_attn_close`); at most 128 tiles (4,096 keys) are weighed, and more
  are refused. Folding the tiles one after another through `hy4_attn_mix_of`
  took 20.3 us a sparse layer (32 threadgroups, a chain of 65 exps) and 7.4
  a window layer in the 8K decode timeline on the M5 Max (2026-11-22). The
  same timeline (measure17) had the few-row tile at 19.3 us a window layer
  and 23.4 a sparse one: 64 and 128 threadgroups whose time did not follow
  their count, each simdgroup's nine key steps and eight value steps a
  chain of loads. `kernel_hy4_attention_nax_dec_wide` (`DS4_HY4_ATTN_DEC_WIDE`,
  on by default; the four-simdgroup kernel when it is `0` or the pipeline
  takes fewer than 384 threads) runs a tile on twelve simdgroups of 48 key
  dims, three steps each, sums their scores in a fixed tree, and gives the
  value product to eight simdgroups of 64 dims; each simdgroup loads all its
  keys or values before its products. The two kernels are not each other's
  bits; one switch picks one for decode, verify and batched rows alike.
  Decode, verify and batched rows share the few-row
  kernel's bits and a prefill chunk of nine rows or more the whole-row
  kernel's, whatever the row count; the two shapes are not each other's
  bits. Neither is the exact kernel's; KV rings are stored by
  `kv_store` either way. That an element does not depend on its place in
  the fragment (which head shares the threadgroup) is measured, not
  specified: the test's row-count and head-run bit checks hold it on each
  chip the kernel tests run on. Ranks agree through the split switches
  (`DS4_HY4_ATTN_NAX=0`, `DS4_HY4_ATTN_NAX_ROWS=0`); a machine without the
  tensor API keeps the exact kernel, as it keeps the row dot and the plain
  MoE tiles. `tests/test_hy4_kernels` holds both to the double reference on
  the rounded ring within 1e-5 and to the unrounded one within the half
  ring's derived bound (32 and 64 heads, window and 2,052 selected,
  positions 0 to 4,000), requires rows 1, 4 and 7 to be the eight-row run's
  bits and rows 9, 15, 96 and 97 the 1,024-row run's, and three head runs at
  4 and 97 rows likewise with the rest still poisoned, and catches a
  dropped sink in both; `test_hy4_batch` holds a session decoded alone to
  the same session in a batch of up to 129 (each row a call, so both take
  the few-row kernel).
- **On one machine the batch is committed every four layers
  (`DS4_HY4_LAYER_FLUSH`, on by default).** A step encoded all 42 layers
  (~1,500 dispatches) into one command buffer and committed it at the end,
  so the GPU sat idle while the host encoded: Benchmark decoded at ~31.5 ms
  a token where the encoder timeline's GPU span was ~28.5 ms on the M5 Max.
  `hy4_forward` now calls `ds4_gpu_flush_commands` after every fourth layer
  (`ds4_core_commit_after`, as GLM-5.3's decode does), so the GPU runs the
  first layers while the host encodes the rest. The commits only split a
  serial stream, so the bits are unchanged. A tensor world keeps one batch:
  its gates time the commits.
- **A step's start overlaps its first layer (`DS4_HY4_STEP_OVERLAP`, on by
  default).** On the 8K decode timeline the GPU sat idle a median 2.15 ms
  between one token's head and the next token's first kernel (p90 5.9 ms),
  about 7% of a token: the host read the step's Engram rows (64 rows from
  the 59 GiB table) and encoded four layers before the first commit. On one
  machine `hy4_forward` now also commits right after its first layer, and
  reads the Engram rows just before the first Engram layer (layer 1 of the
  trunk) instead of before the batch opens, so the rows are read while the
  GPU runs layer 0 and the GPU starts as soon as one layer is encoded. The
  row ids are still built (and the tail kept) before the batch opens; the
  writes go to the Engram buffers, which no layer before an Engram layer
  reads, and the bits are unchanged. A stage whose first layer is an Engram
  layer reads them before that layer as before.
- **A step's Engram rows are read from its start, a table per reader
  (`DS4_HY4_ENGRAM_EARLY`, on by default, 2026-11-22).** A Metal System Trace
  on the M5 Max (measure20 profile: a 4K prompt and 32 decode tokens, normal
  mode, no timeline) still had the GPU idle ~2.2 ms of a 27.1 ms token. The
  gaps were ~0.7-1.3 ms between the last command buffer and the first (the
  embedding and layer 0, 23 commands, ~0.17 ms of encode), then 0.4-1.0 ms
  between the first and the second (layers 1-3, 62 commands), with 1.7, 2.7,
  4.8 and 5.4 ms outliers in 31 tokens. The CPU began encoding the second
  ~0.75 ms after it finished the first and took ~0.5 ms over it, while the
  first ran 0.58 ms on the GPU. Between them `hy4_engram_stage` read all four
  tables' 64 rows from the SSD, although layer 1 needs only its own table's
  16. Later command buffers were encoded far ahead (the twelfth ~18 ms).
  With the step overlap on, `hy4_forward` now starts one background reader per
  owned table before the batch opens, in `hy4_engram_early_start`. Each reader
  is a `ds4_rows_ahead` running `hy4_engram_ahead_read` over that table's ids.
  Before an Engram layer's encode, `hy4_engram_early_take` joins only that
  layer's reader and writes that table's ids, valid, any and rows buffers,
  which no earlier layer reads. The batch is also committed right after the
  range's first Engram layer, as well as after its first layer, so the GPU
  starts layer 1 before layers 2-3 are encoded.
  The ids, rows and buffer contents are the staging's: the same ids from the
  same `ds4_disk_rows_read`, split by table, so the bits are unchanged and
  it is not a TP split switch. Where the step overlap does not run (a tensor
  world, `DS4_HY4_STEP_OVERLAP=0`), the rows are staged before the batch as
  before. A prefill chunk whose rows the prefill read-ahead already armed takes
  them through `hy4_engram_stage` as before; the first chunk and verify blocks
  read early. Expert servers read no Engram rows. A pipeline stage reads only
  the tables of its own layers, a stage without one reads none, and a stage
  that fetches rows from the leader (`ds4_disk_rows_leader`) shares its
  locked client between the readers. Session batches stage through their own
  path, unchanged. `test_hy4_batch` runs a one-row decode step and a three-row
  step with the switch at 0 and at 1 on twin graphs, and requires the logits,
  the Engram history and every layer's caches bit for bit.
- **Rejected decode experiments (2026-11-23).** The installed MacBook
  comparisons (`hy4-d7aee17-installed-speed` and
  `hy4-d7aee17-installed-batch-speed`) matched output hashes
  but showed no repeatable gain for sliced pool top-k, the two-output F32
  router, wide Q4 expert down loads, next-token command buffer preparation
  or direct batch-head logits. Keep the ordinary radix and sort paths,
  four-output wide F32 grouping, narrow Q4 loads, early Engram reads and
  first-layer commit, and staged native-batch logits.
- **One-row decode reads a shared input once.** With one row,
  `hy4_attn_in` runs `q_a`, `kv_a`, the attention gate and, on a sparse
  layer, the indexer key as one `ds4_gpu_matmul_join_decode_tensor`, then
  `q_b` with the indexer query and the compressor value with its gate as two
  more; on an expert layer without expert servers the latent down and the
  shared expert's gate and up (3072 to 1536 each) are a fourth, followed by
  one `ds4_gpu_swiglu_tensor`: the same two dispatches as the latent down
  and the fused shared expert before it, but the join kernel reads the
  attention's 58 MB at ~563 GB/s where those two read their 5 and 10 MB at
  ~265-275 GB/s (M5 Max decode timeline). With expert
  servers the leader keeps the separate latent down (sent before its own
  shared work) and the fused shared expert. Layer 0's dense gate, up and
  SwiGLU, the leader's shared expert when there are expert servers, and DFly2's hidden correction
  are one `ds4_gpu_shared_mid_swiglu_q8_0_tensor`. That is 204 fewer
  dispatches a token. The joined kernel calls the one-row kernel's own
  `kernel_mul_mv_q8_0_f32_impl` with the same group, simdgroups and
  reduction, and the fused one sums gate and up the same way and applies the
  same unclamped SiLU product, so the bits are the separate calls' by
  construction; `tests/test_hy4_kernels` compares each shape by `memcmp`
  with outputs poisoned, and `tests/test_hy4_tp_schedule` checks that one
  row takes the joined and fused entries (the expert-layer join only without
  expert servers) and two rows do not.
- **A layer's norms ride on the kernels beside them.** `kernel_hy4_kv_norm`
  splits the KV row and norms its latent in one dispatch, the four streams
  are read through the pre gates straight into the attention or
  feed-forward norm (`kernel_hy4_hc_read_norm`, which still writes the
  summed row), and the post norm writes the streams through the post gates
  (`kernel_hy4_norm_hc_post`; with directional steering on for that block
  the norm, the steering and `kernel_hy4_hc_post` stay three dispatches).
  That is 5 fewer dispatches a layer, 210 a token, at any row count. Each
  kernel runs the core `kernel_rms_norm_mul_f32_4`'s reduction: one
  threadgroup a row at `ds4_gpu_rms_norm_threads`, the same float4 loop,
  `simd_sum`, threadgroup sum and `1/sqrt`, and the stream sum and gate
  products are the core weighted sum's and `kernel_hy4_hc_post`'s
  expressions, so the bits are the separate kernels'; `tests/test_hy4_kernels`
  compares all three by `memcmp` at 1, 4, 64 and 1,024 rows with outputs
  poisoned. The ropes stay core calls, whose variant follows the device and
  row count, and the Engram delta keeps each thread's serial value sum,
  since a threadgroup sum would change its bits.
- **A session has a snapshot, and a pipeline's snapshot is one machine's.**
  `session.payload_bytes`, `save_payload` and `load_payload` write the 13-word
  header, the tokens, the logits (all `-FLT_MAX` while they are behind; a
  pipeline save taken mid-prefill writes quiet NaNs instead, which the KV
  store refuses for a prompt ending there), seven state words (the Engram
  tail, `pos_delta`, `open_pos3`, the M-RoPE flag) and then each layer: a
  window layer's last 512 rows in position order, a sparse layer's every row
  with its finished pools and the 4 KiB pool carry. Ring rows are written in
  the ring's element type, and the header's family tag says which
  (`0x48593412` half, `0x48593402` f32), so the RAM and disk KV caches
  refuse a record saved under the other setting (`tests/test_hy4_tp_schedule`
  checks the header). The size follows the rows
  only, so a snapshot loads into any context that holds them. A pipeline
  stage's slice carries the same seven words before its layers;
  `stage.payload_shape` names them in `state_bytes`, so the coordinator
  writes them once, from the first stage, and gives every stage a copy on
  load. A pipeline snapshot is therefore byte for byte one machine's at any
  split, and an entry saved before a re-planned split still loads.
  `test-hy4-chat` sizes its text prompt from the allocated window ring so the
  last 512 rows straddle the second wrap at the snapshot and through all
  eight decode steps. It also saves and loads a prompt carrying a synthetic
  20-row image span (no vision model) whose length leaves a pool open, so
  `pos_delta`, `open_pos3` and the M-RoPE flag decide its decode. The loaded
  session must give the unbroken session's logits bit for bit, after the
  load and after each of eight decode steps, since
  both run the same kernels.
- **Sessions batch one row each; every row is the session alone, bit for
  bit.** `hy4_family_batch_encode` runs up to the owner's rows a step (more as
  steps with a commit between), `no_mixed_prefill` set so the driver prefills
  first; `.batch.session_ok` takes only a whole-trunk graph at its checkpoint.
  `hy4_rows_inputs` builds each session's Engram ids at its own row and shares
  `hy4_forward`'s embedding and stream spread; every dense projection runs over
  all rows on the core's `ds4_gpu_matmul_rows_exact_tensor` (one row is the
  one-row call, a weight it does not admit runs a row at a time), the router
  on the batch select; each session's rope, caches, indexer and attention run
  on its own row's views; `hy4_rows_head` projects eight rows a call and copies
  each to its session's logits. The workspace is the engine's
  (`ds4_engine_session_workspace_*`, kept until the engine closes, as Muse's).
  `make test-hy4-batch` holds it.
- **Verify-path kernel trials that did not pay (2026-11-25, M5 Max cold DRAM).**
  Grouping Q4_K expert `pair` (`gate`+`up`) or `down` across 2..5 verify rows
  lost to the ungrouped kernels (`0.58x-0.86x` for pair, `0.86x-0.99x` for down
  at 24..40/80 unique experts): the ungrouped Q4_K kernels already amortize
  activation loads across 4 output rows and hit the 48 MiB SLC on repeated
  Q4_K experts, whereas Q6_K down (1.46x wider weights) won `1.03x-1.12x` at
  3..5 rows (`0.97x-0.99x` at 2 rows, so `DS4_CORE_MOE_Q6_DOWN_GROUPED` starts
  at `n_tokens >= 3`). Sharing the stream-mix matrix `fn` across 2..8 verify
  rows in one 48-threadgroup `kernel_hy4_norm_hc_post_mix_read` dispatch also
  lost (`95.6 -> 174.7 us`, `0.55x` at `T=5`) because the per-row 240-TG grid
  already saturates all cores and caches `fn` in L2 while keeping the last-slice
  reads parallel.
- **Shared `ds4/core/` experiments that did not pay (2026-11-25/26, M5 Max + M5 Ultra Studio).**
  Four `ds4/core/` Metal kernel candidates were measured behind switches and
  dropped before landing:
  - Row-interleaved Q8_0 multi-token matvec loads (`core_matvec.metal`): flat
    `0.972x–1.019x` across Qwen3.8/V4.1/GLM-5.3 shapes at full M5 Max clocks.
  - Routed Q4_K / MXFP4 MoE prefill (`core_moe_routed.metal` `routed_mid_q4k_64*`
    and `routed_down_mx_64` with double-buffered `Ws` and vectorized MXFP4
    loads): flat/noisy `0.982x–1.062x` on M5 Max both double-buffered and
    single-buffered.
  - IQ2_XXS MoE decode (`core_moe_vec.metal` `ds4_iq2_pair_swiglu_pack2_hgrid_body`
    and `core_moe_mv.metal` `core_iq2xxs_block_dot_opt` using `uint4` TG grid
    loads, `float4` activation preloads, and fp32 sign-bit XOR): won `+46%–86%`
    on M5 Max synthetic benchmarks, but regressed `-5.5%` to `-8.3%` on V4.1
    decode and `-6%` to `-15%` on Muse Spark decode on M5 Ultra Studio due to
    added integer ALU/register pressure.
  - Q4_K MoE decode (`core_moe_pair.metal` `core_moe_q4_K_block_dot_opt` using
    `uint2`/`half2`/`float4` loads and explicit `fma`): won `+19%–51%` at `T=1`
    synthetically on M5 Max, but measured completely flat (`90.5 -> 90.5` prose,
    `78.8 -> 78.9` code on GLM-5.3; `61.5/61.8` on HY4) on M5 Ultra Studio
    where decode is already DRAM-bandwidth bound.
