# Engine features

What the engine does, one entry a feature: what it is for, how it is turned on,
and the document that owns its rules. "Default" means a launch gets it without
asking; "opt-in" means a setting or a flag turns it on; "the planner" means the
supervisor turns it on where it measured faster or where the machines' room
allows (`supervisor/README.md`).

The release families: DeepSeek V4.1 Flash, GLM-5.3 Flash, Qwen3.8 Flash Next,
Muse Spark Open and HY4-Flash (`MODELS.md`). DeepSeek V4 Flash, full GLM-5.3,
GLM-5.2 and DeepSeek V4 PRO keep their code but are not offered.

## One machine

**Shared GPU layer.** Every family runs its common operations (matrix products,
routed experts, attention pieces, norms, the session batch) through one set of
kernels in `ds4/core/`, so a fix or a speed-up reaches every family that runs
the operation. A family's folder keeps only its own math. `SHARED_GPU_LAYER.md`.

**Neural Accelerator prefill.** On M5 GPUs the compute-bound prefill matrix
products run on the tensor units (`_nax` kernels); decode stays on matrix-vector
kernels. Default where the GPU has them. `METAL.md`, `PERFORMANCE.md`.

**Chunked prefill.** A prompt is evaluated in chunks of a family-sized cap
(8,192 rows for most), each chunk running every layer before the next starts, so
memory stays bounded at any context. Default.

**Disk tables read behind the layers.** V4.1's and HY4-Flash's Engram tables
and Qwen3.8's n-gram (per-layer embedding) table live on disk. A chunk's rows
are read on a thread while the layers before the table's layer encode. The next
chunk's rows are read while the current chunk runs on V4.1, and on Qwen3.8 on an
M5 Ultra, under own rows home and on a Co-Prefill helper
(`DS4_QWEN4_NGRAM_PREFETCH=1` asks for it elsewhere). Default. `MODELS.md`.

**SSD streaming.** A model larger than memory runs with its routed experts read
from the SSD into a wired expert cache sized automatically or by hand
(`--ssd-streaming`, `--ssd-streaming-cache-experts`). Opt-in. `SSD_STREAMING.md`.

**Several sessions.** One engine serves more than one conversation at once: each
session keeps its own KV state, and a request that finds every session busy is
told it is waiting. A launch runs two sessions unless the machine names another
count. `--batched-session N` runs the sessions' decode steps as one batch where
the family has a native batch, and in turns where it does not. `SERVER.md`.

**KV cache across turns.** A live session keeps its conversation's KV state, so
a follow-up that extends the earlier prompt resumes from it instead of
prefilling it again. With a cache folder set (`--kv-disk-dir`, the console's
**Cache folder**), states are also stored on disk keyed by their tokens, so a
follow-up resumes from the longest stored prefix across session reuse and
restarts; a conversation with images is stored with its images' identities and
resumes the same way. Neither the disk store nor the in-memory store across
sessions (`--kv-mem-cache`) is on by default. `SERVER.md` (Disk KV cache,
Keeping the next turn warm).

**Images.** A model with a vision encoder reads PNG/JPEG images from OpenAI,
Responses and Anthropic requests (`--vision FILE`); an image's embedding is
cached by its content, so a repeated image is not encoded again. `MODELS.md`
(Vision), `SERVER.md` (Images).

**Speculative decoding.** A drafter proposes several tokens and the model checks
them in one pass, keeping the ones it would have written:

- DFly2 for DeepSeek V4.1 Flash, GLM-5.3 Flash and HY4-Flash (a separate support GGUF loaded with `--dflash --mtp-model`);
- the built-in MTP head for Qwen3.8 Flash Next and GLM-5.3 Flash (`--mtp`);
- DFlash 2 for Muse Spark Open and full GLM-5.3 (a small drafter that reads the target's hidden rows);
- DSpark for parked DeepSeek V4 Flash checkpoints (a separate support GGUF).

Greedy output is the same text as one-token decode. Sampled output is exact when
exact sampling is on, which the app sets. `SPECULATIVE_DECODING.md`.

**Speculative prefill.** A small draft model scores a long prompt's chunks and
the main model prefills only the highest-scoring share. It changes what the
model reads, so it is opt-in (`--spec-prefill`). `SPECULATIVE_PREFILL.md`.

**Chat protocol guards.** Tool blocks are kept and replayed with their own IDs;
a block quoted in Markdown is never taken for a tool call; a reasoning or tool
block that is open holds stop tokens back until it closes; a generation that
repeats itself is stopped; Muse Spark's Harmony channels are read by their own
syntax. Default. `SERVER.md`.

## Several machines

The supervisor chooses among Single, Tensor, Pipeline and Co-Prefill for the
selected model and machines (`DISTRIBUTED.md`, "Single, pipeline or tensor",
and the console's picking rules in `docs/CONSOLE.md`). Every distributed path
runs from two machines up to the most the engine supports.

### Tensor parallelism

**Asymmetric tensor and expert parallelism (memory-capped and speed-balanced).**
Every machine runs every layer on its share of the routed experts and of the
dense work (attention heads, shared expert, output vocabulary, KDA heads), and
the machines add their partial results at each gate. Unlike equal 50/50 splits
that OOM smaller Macs in a mixed cluster, the planner caps each Mac's share to
what its RAM holds and balances work from each machine's measured speed. Default
for Tensor. `DISTRIBUTED.md`, "Tensor parallelism between Macs".

**The RDMA mesh.** Every pair of machines links over RDMA on every Thunderbolt
cable between them; a transfer of 40 KiB or more is striped across the cables,
and decode gates and verify blocks stay on one. TCP only where no RDMA path
exists, and the log says so. Default. `DISTRIBUTED.md`, "The mesh and its
cables".

**Prompt rows by rank.** A long prompt chunk's per-row work (the mixes,
attention or delta net, the projections) runs on each rank's own rows, with the
experts over every row, instead of every rank running every row. Default for
Qwen3.8 and V4.1 (`qwen4_graph_layer_rows`, `ds41_graph_prefill_sweep_rows_io`).

**Own rows home.** A Qwen3.8 rank can run the experts of its own prompt rows
itself, so no rows cross the link for the experts, at the cost of every rank
mapping every expert. The planner turns it on where every machine keeps 16 GiB of
its room free with every expert mapped. `DS4_TP_PREFILL_ROWS_HOME`.

**Decode on the leader.** The leader decodes alone with every expert mapped
while the prefill still splits by rank, so a decode step crosses no link. The
planner turns it on unless a by-rank decode measured faster. `DS4_TP_DECODE_LEADER`.

**Splits that follow the machines.** A machine's speed changes during a run
(heat, other work). With these on, the prefill split moves chunk by chunk and the
decode split moves between passes, from what each rank measured on the last
ones. Opt-in (`DS4_TP_PREFILL_FOLLOW`, `DS4_TP_DECODE_FOLLOW`).

**Drop a slow rank.** The leader times its own prefill once and compares each
chunk run by rank with it; a chunk at or over the line hands the rest of the
prompt to the leader alone, and the pair is tried again after ten minutes. Every
family that decodes on the leader alone. Opt-in (`DS4_TP_PREFILL_DROP`).
`DISTRIBUTED.md`, "The leader finishes a prompt alone".

**Carry on after a machine or cable fails.** When one of several Thunderbolt
cables disconnects mid-run, the engine retires the dead cable and re-stripes
across the surviving cables (or falls back in place to TCP) without reloading
weights. When a worker stops answering inside a chunk, a leader that can run
alone leaves the world for good, keeps every session (copying a worker's slice
of state back first), and finishes the request in flight by itself, with no
reload; across multi-Mac clusters, the supervisor cascades failover onto the
surviving topology automatically. Every family; the supervisor keeps the run.
`docs/NODE_LOSS.md`. A worker can be made to stall on demand for proving it
(`DS4_TP_TEST_STALL`), never in a product launch.

**Speculative decoding on a tensor world.** DFly2, DFlash 2, MTP and DSpark run
on every rank in step with the leader; a sampled request's drafts are judged by
the leader. `DISTRIBUTED.md`, "Speculative decoding on a tensor world".

### Pipeline parallelism

**Stages.** Each machine holds a range of layers; a prompt's chunks move through
the stages so that several machines work on different chunks at once, and a
token's decode passes through them in turn. Pipeline holds models and contexts
that tensor cannot, and runs between machines without Thunderbolt. Any number of
stages, more than one on a Mac. `DISTRIBUTED.md`, "Pipeline parallelism".

**Prompt chunks over RDMA.** A stage hands its rows to the next over RDMA where
the two machines share a cable, over TCP where they do not (two stages on one
Mac). Default.

**Split by measured time.** The planner places the layer boundary from each
stage's measured time a layer, not an even share of memory. Default where the
stage rates are measured.

**Decode overlap.** While a token's row is on the wire, the first stage starts
the next position on a guessed token (the token that followed the longest recent
repeated n-gram); a right guess saves the first stage's time, a wrong one is
recomputed, and the output is the same bits either way. Default where the family
supports it.

**GPU keep-alive.** A stage keeps its GPU's clocks up while the other stage
works, so its next batch does not start a second late. Default.

**Images on a pipeline.** The stage from layer 0 embeds the images; later stages
never load the encoder. Every family with a vision encoder.

### Co-Prefill

**Co-Prefill.** One machine runs the model and writes every answer; a second
machine, the helper, maps only the first K layers and runs them on every prompt
chunk, and the main machine runs the other layers from the helper's rows. The
helper needs memory for K layers only, so a machine too small for a tensor rank
or for the whole model still speeds up long prompts. Each chunk's lower-layer
state is handed back, so the main machine's session is whole after every chunk;
the chunk grid is the main machine's own, so a helped prompt computes the same
bits as the main machine alone. The helper reads its next chunk's disk-table rows
ahead, rows cross as bfloat where the family's stream is bfloat, the prompt's
last chunk is helped too, and a helper that fails drops without stopping the
request. Qwen3.8, GLM-5.3 Flash, Muse Spark, DeepSeek V4.1 Flash and HY4-Flash; V4.1 runs the main's own prefill pass in
8,192-row pieces so the helper's lower layers overlap the main's upper layers. It runs only on the two machines
the user selects. The planner sizes K so that both machines take as long on a
chunk (from the last Co-Prefill benchmark's per-side times, else each machine's
single rate, else half the layers within the helper's room), and preselects Co-Prefill
where a Co-Prefill benchmark measured faster than one machine. `DISTRIBUTED.md`,
"Co-Prefill".
