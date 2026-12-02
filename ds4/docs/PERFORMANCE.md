# Performance and Benchmarking

[README](../README.md)

Compare the same checkpoint, quantization, context, and sampling settings.
Record the commit and whether weights were resident, streamed, or distributed.
Keep other GPU workloads idle and repeat in alternating order: one favorable
run is not a speed result.

In the Jucee repository a speed result comes from a launch through the
installed app -- its Benchmark screen, or requests through its API read by the
engine's own decode and prefill lines -- with every pair result beside each
machine alone under the same conditions (the root `CONTRIBUTING.md`, "A pair's speed is read beside each machine alone"). `ds4-bench`
below is the engine's own tool and stays documented for what it measures.

## Context sweeps

`ds4-bench` measures prefill and generation at successive context frontiers:

```sh
./ds4-bench -m ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 --ctx-max 65536 --step-incr 2048 --gen-tokens 128
```

Each prefill number measures the newly added interval. Generation uses a fixed
greedy, non-EOS probe. The benchmark normally restores a memory snapshot after
each probe; network TP/pipeline runs and snapshots beyond its memory limit use
prefix replay instead. Do not interpret replay time as continued-prefill speed.

Use `--step-mul F` for exponential context spacing. Output is CSV, including
prefill throughput, generation throughput, and snapshot size when available.
The prompt is the cleaned public-domain *I Promessi Sposi* text in
[speed-bench](../speed-bench/README.md).

Prefill defaults are configuration-specific: ordinary DeepSeek uses 4096-token
chunks, and long PRO prompts may use 8192. GLM chooses its
own chunks and rejects `--prefill-chunk`. The strict DeepSeek API-vector test
pins 2048; do not generalize that setting to every benchmark.

## Recorded Flash Q2 sweep

A sweep recorded on the M5 Max 128 GB (2026-08-05), 2048-token intervals and
128 generation tokens per frontier, kept as data and not as a measurement of
any later commit: [M5 Max](../speed-bench/m5_max.csv).

![M5 Max Flash Q2 throughput](../speed-bench/m5_max_ts.svg)

Historical PRO Q2 measurements on the M3 Ultra are retained in this chart:

![PRO Q2 on M3 Ultra](../speed-bench/pro_model_m3_ultra_ts.svg)

## What to compare next

- For SSD streaming, record the effective cache and distinguish cold startup
  from a warm cache.
- For multiple sessions, report both individual latency and aggregate
  throughput. Ordered fallback is not native batching.
- For DSpark/MTP, compare plain decode too. A faster drafter path can still be
  slower than ordinary decoding on an unpredictable prompt.
- For TP, keep quantization and prompt equal; comparing resident Q4 on two
  machines with streamed Q4 on one measures capacity benefits as well as parallelism.

Recent focused TP and DSpark comparisons, including their limitations, live in
[QA_BEFORE_RELEASES.md](../QA_BEFORE_RELEASES.md). Use its speed-regression
procedure rather than accumulating one-off timings in the main README.

## Decode and prefill techniques to take on (2026-10-18)

A Zig engine with its own Metal kernels was reported on an M5 Ultra 80-core, 256 GB, serving Qwen3.8 Flash Next at
6 bits with MTP, at 4,790 tok/s prefill at 2K, 4,838 at 8K, 4,630 at 32K, 4,018 at 128K and 3,962 at 205K, and
170-209 tok/s decode (a user's published run, not measured here). Ours, measured on the Studio alone the same day, Q4:
about 4,100-4,200 tok/s prefill on the long-path gate's ~12K prompt and 110-111 tok/s MTP decode on the speed gate's
three prompts; that engine's weights were heavier, and it was still faster. What that engine does, read from its source, in the order it would
pay here. Each is a runtime in `ds4/core/` every family plugs into (CONTRIBUTING.md, "A shared operation lives in the shared
GPU layer"), never one family's code:

1. **Decode runs as GPU-side rounds, two in flight, with no host round trip between them.** One command buffer holds
   a whole round: the kept recurrent rows copied into the states, the draft head's chained drafts, a copy-draft
   lookup kernel over the token history, the verify window's forward, sampling, and an accept kernel that writes the
   verdict -- tokens kept, the next round's positions and row counts -- into a GPU arena. The next round's command
   buffer reads that arena and waits on the previous one through a shared event, so the host encodes round n+1 while
   round n runs and only waits for round n-1; accepted tokens are read from a ring buffer after the fact. Ours: every
   MTP, DSpark or DFlash verify cycle encodes, commits, waits, reads the accepted count on the host and only then
   encodes the next, so the GPU idles for a host turn every step. The largest decode gap, and every family's
   (Qwen3.8's MTP, GLM-5.3's DFlash and MTP chain, V4's and V4.1's DSpark).

   In two stages, both the core's. **Stage A, written (opt-in with the window):** fewer host turns a cycle with
   nothing moved to the GPU's positions. Qwen3.8's window had about twelve -- the state save, the trunk rows'
   copy, the replay and each chained draft's read-back -- and now has two at eight rows (the verify's argmax and
   one read of every draft): the drafts chain on the GPU as GLM-5.3's always did (each step's token is the step
   before's argmax, gathered into its embedding on the GPU, `DS4_QWEN4_MTP_GPU_CHAIN=0` to read each back), and
   the save, the copy and the replay stay in the open batch. GLM-5.3 and V4/V4.1 already took about three.
   **Stage B, designed:** two rounds in flight. Its premise, as the reference engine has it: a round's width is
   set when the host encodes it, so no grid changes; only the position (and what is chosen from it) moves to the
   GPU, in a round arena the accept kernel writes -- this round's first position, the rows it kept, the target's
   token after them, the drafter's input row, a ring of the tokens kept -- and the next round's kernels read. The
   work, as the core's change plus each family's own:

   | Operation | The core's change, once | Moves into the core first (bit for bit), then the same change | The family's own |
   |---|---|---|---|
   | attention and the KV store | `ds4_gpu_attention_*` (decode, mixed, indexed, raw, visual, prefill ranges), `ds4_gpu_core_attention_tensor`, `ds4_gpu_core_kv_store_tensor`, `ds4_gpu_store_raw_kv_batch_tensor`, `ds4_gpu_dflash_store_kv_tensor`, `ds4_gpu_core_window_mask_tensor`, `ds4_gpu_core_gqa_attn_tensor` (Qwen3.8's decode attention, moved), `ds4_gpu_core_attention_full_tensor` (GLM's, moved) | -- | GLM-5.3's compact (latent) cache and its LoRA attention, V4's FP8 cache store: each a family's cache format; GLM's flash staging, whose position goes to the core's flash kernel |
   | rope and the head norms | `ds4_gpu_rope_tail_tensor`, `ds4_gpu_core_rope_span_tensor` (GLM's two ropes, renamed), `head_rms_norm_rope_tail`, `attn_q_b_f16_head_rms_rope_tail`, `dflash_head_norm_rope`, `ds4_gpu_core_qkv_rms_norm_kv_rope_fp8_store_tensor` (V4's, renamed), `ds4_gpu_core_attn_prep_tensor` (Qwen3.8's norm, rope and store, moved) | -- | Qwen3.8's rotary table (its YaRN recipe) |
   | the sparse attention's indexer | `ds4_gpu_indexer_scores_decode_batch_tensor`, `ds4_gpu_core_indexer_scores_batch_tensor` (GLM's two, renamed), `ds4_gpu_core_indexer_block_scores_tensor` (Qwen3.8's, moved), `kernel_core_expand_block_selection` (GLM-5.3's and Qwen3.8's expansions, moved and made one; GLM's range fill had no caller and went), `ds4_gpu_core_indexer_key_store_tensor` (GLM's, moved) | -- | GLM-5.3's pool update, where its compressor is its own |
   | compression, recurrence | -- | -- | V4's compressor (`ds4_gpu_compressor_*`, `comp_row_finalize`: V4's math under generic names); Qwen3.8's delta net; GLM-5.3's KDA |
   | choices made from a position | -- | -- | Qwen3.8's pooled blocks and its dense/sparse split, GLM-5.3's compact window, V4's compressed-block boundaries: into the kernels, or made one way for every row count a window can have |

   Stage B's first phase is written: the round arena and its accept kernel (`core/core_round.metal`,
   `ds4_gpu_core_round_accept_tensor`), and the pattern every position-taking kernel follows, on the core's KV store
   (`ds4_gpu_core_kv_store_at_tensor`: a row's position is the arena's first position plus the host's offset, and a
   row past the cache's end is dropped on the GPU, where the host can no longer check it). Of the 24 family-named
   entry points, nine are renames, eight move into the core first and seven are a family's own
   (docs/SHARED_GPU_LAYER.md, "The position-taking kernels still in family folders").

   The moves are done: all eight are the core's, and the seven a family keeps are tagged `layer: own:` where they
   are. What a family's verify forward still takes from the host decides how far its rounds can run ahead, read from
   each window's forward (2026-10-19):
   - **Qwen3.8 and V4.1 read a table on disk per token.** Qwen3.8's per-layer embeddings take n-gram rows from a
     hashed table the host reads from disk (`qwen4_ngram_read`, ids from the previous tokens); V4.1's Engram
     (layers 1 and 14) prefetches its rows from disk by hashes of the last four tokens. A round's rows are the
     target's next token and the drafts, both made on the GPU, so the host has to read them before it can fetch the
     next round's rows: these two families' rounds cannot run fully ahead. What they can take is the overlap their
     own code already uses for prefill (encode the layers before the table's layer, then wait).
   - **GLM-5.3 and V4 Flash have no such table**, but pick their forward from the position on the host: GLM-5.3's
     verify takes the full or the indexed path by whether the span fits full attention (7,680 cache rows), and V4's
     compressor emits a compressed row every few positions; each becomes a choice made in the kernel, or the forward
     is encoded for the widest case and clipped there.
   - **The keep step is each family's**: Qwen3.8 swaps its delta net's state back and scans the kept rows again
     (`qwen4_graph_win_keep_rows`), GLM-5.3 rolls its KDA back, V4 commits its compressor's prefix; each would take
     the kept count from the arena.

   Measured before any forward is rewritten for it (2026-10-19): a Metal System Trace attached to the app's engine on
   the Studio while a ~1K-token prompt decodes 512 tokens, the GPU's busy time inside the request -- Qwen3.8's MTP
   92.6%, GLM-5.3 Flash's DFlash 92.9% and MTP chain 92.6%, V4 Flash's DSpark 93.8%; on the window Qwen3.8 89.2% and
   GLM-5.3 92.0%. The host's turns leave the GPU idle 6-8% of a decode, which is the most two rounds in flight could
   take back; the decode gap to the reference engine (110 against 170-209 t/s on Qwen3.8) was not there, so Stage B's
   forward rewrites wait behind the levers that gap is in. Stage A's GPU-chained drafts measured +1.7% on Qwen3.8's
   window (102.7 against 101.0 t/s with `DS4_QWEN4_MTP_GPU_CHAIN=0`, the same drafts and text).

   For V4.1's one-row decode the rounds were not adopted, on a measurement (2026-10-26, `DS4_METAL_CB_TIMES` on the
   Studio alone, a 1K prompt, 256 tokens): the host encoded a batch in 0.80 ms (quartiles 0.7-0.8) while the GPU ran
   the one before it (commit to done 16.20 ms), so the host was off the critical path except for the Engram read a
   token, which a round on the GPU cannot make.

   Held rounds (2026-11-01, docs/SHARED_GPU_LAYER.md, "Held rounds"): Qwen3.8's own cycle, on one machine and
   greedy, encodes the next verify while the drafter's command buffer runs, so the ~800 dispatches' encode leaves the
   host turn and only the drafts' read, the inputs' staging and the n-gram rows' read stay in it; the commands, their
   order and every input are the serial cycle's. The drafter's chained draft is still read before it is encoded, so
   a depth-3 cycle holds its round behind the chained step alone. It was not measured faster on the Studio alone
   (2026-11-01, drafter on, held on against off, A B B A: decode 101.72 against 104.57 t/s at 32K and 99.86 against
   102.19 at 8K, inside what the same A/B read with both arms identical (+3.6% at 8K, -2.4% at 32K, the two identical arms 5% apart at 8K)) while taking nearly every round (279 taken, 5 dropped), so it is opt-in:
   `DS4_QWEN4_HELD_ROUND=1` turns it on, and the engine says "Qwen3.8 encodes the next verify while the drafter runs" the first time a held round
   is committed.
   GLM-5.3's MTP chain holds its round the same way ("GLM-5.3 encodes the next verify while the MTP chain drafts"),
   its stage the token upload alone, and so does V4.1's DSpark window ("V4.1 encodes the next verify while DSpark
   drafts"), its stage the Engram rows and the token buffer. Neither was measured faster: at 8K, held on against off
   (the Studio alone, A B B A, 2026-11-01), GLM-5.3 decoded 73.46 against 73.20 t/s and V4.1 69.62 against 70.03,
   the arms overlapping, so both are opt-in (`DS4_GLM_HELD_ROUND=1`, `DS4_V41_HELD_ROUND=1`). The Studio's GPU idle during decode (ioreg utilization over 256 tokens, 2026-11-01): GLM-5.3 Flash
   7.3%, V4.1 Q2 9.1%, Muse Spark 4.5%.
   GPU rounds, stage one (2026-11-15, docs/SHARED_GPU_LAYER.md, "Qwen3.8's GPU round"): what the held round left in
   the host's turn is what Qwen3.8's round takes out. The drafter's ids stay on the GPU and the next verify gathers
   its rows' embeddings and n-gram rows from them there, so a cycle waits once, where the cycle without it waits
   after the draft step, after the chained step and after the verify, and reads its embedding and n-gram rows and
   uploads them between. Accept and rollback stay on the host, so the drafter is committed after the host's accept
   and the verify after the host's next call, one round in flight. It measured faster with the texts equal and is
   the default (`DS4_QWEN4_ROUND=0` turns it off), its table priced in the memory guard and the plan. `--mtp-timing`
   prints the wall time, GPU busy time, GPU idle between command buffers,
   blocking host waits and commits a cycle, for the rounds and for the cycles without them, so an arm shows where its
   time went. Its n-gram lookup reads the n-gram table through a GPU view of the table's own mapping, which only a
   machine whose page cache holds the table has; what Metal makes resident when a command buffer binds that view is
   the first thing the arm's split and the first round's mapping line show. The second stage, the accept on the GPU and
   two rounds in flight, needs the rows' states recorded per row in the verify and the kept row copied into the live
   state (TensorFold's `fz_copy_kept`), the keep count and positions read from a GPU arena by the drafter and the next
   verify, and the depth decided before the host has read the picks.
2. **Draft depth follows acceptance, and repeated text drafts itself.** The head drafts 3 a round for prose, 6 once
   its drafts keep landing (a moving landing rate above 0.8), 8 above 0.74 at 6, back down below 0.62 and 0.65; on a
   pair 3 or 7 (even windows: an odd window's last row costs a machine a whole expert row). Copy drafts continue the
   longest repeated suffix (2-8 tokens) of the token history, found on the GPU, up to 15 a round, so windows reach 16
   rows when code repeats itself. Without tensor units a cost rule picks the depth with the most expected tokens a
   millisecond from measured round times. Ours: a fixed depth, Qwen3.8 at most three drafts. The verify window in
   `ds4/core/ds4_core_spec.c` (`DS4_SPEC_WINDOW`, up to 16 rows in forwards of eight on the row-exact path) carries
   the depth rule, the cost rule and copy drafts, with Qwen3.8's MTP and GLM-5.3's MTP chain plugged in on one
   machine. Measured on the Studio alone (2026-10-19, the speed gate's prompts, the same text in every arm): Qwen3.8
   111.8 t/s on its own cycle against 102.7 on the window, GLM-5.3 Flash 69.1 against 61.3; the drafts kept 0.27
   and 0.69 of the time, so the depth stayed at three and the window's deeper rows never came into play. It stays
   opt-in (docs/SHARED_GPU_LAYER.md, "The verify window").
3. **The draft head runs on a reduced vocabulary at 4 bits:** about 80K token ids (every id below 65,536, the added
   tokens, then a public corpus's by frequency) with the head's rows for them requantized to 4-bit groups of 32.
   Verification reads the full head, so only which drafts are proposed changes, never the output; each draft step's
   head is about half as wide. Ours, by default since 2026-10-19: `ds4_draft_head_subset` in the core (`base`: every
   id below 65,536 and the named special tokens, in Q4_0 -- Qwen3.8 keeps 65,545 of 248,320 rows, GLM-5.3 65,553 of
   154,880), read by Qwen3.8's first and chained drafts and GLM-5.3's MTP chain, on the
   GPU's chain too (the row mapped back to its token there). Measured on the Studio alone (2026-10-19), the speed
   gate's prompts, A B B A, the same text: Qwen3.8's MTP 112.1 -> 114.8 t/s, GLM-5.3 Flash's MTP chain 69.2 -> 70.6.
   `DS4_DRAFT_VOCAB=0` keeps the whole head; a corpus's frequent ids come as a file (`DS4_DRAFT_VOCAB=<file>`). V4's and V4.1's DSpark do not yet: they
   score a block of positions over the whole head in one matmul and take each position's Markov argmax over the
   whole vocabulary on the GPU; their draft time a cycle, measured first, says whether a subset pays there.
4. **Prompt chunks run as two staggered segments on two queues:** a chunk's rows split in two, each segment on its own
   command queue, segment k+1's layer i waiting on segment k's post-mixer signal, so two layers' streams overlap on the
   GPU. Measured on the M5 Ultra against one chunk: -7% at 2K rows a segment, level at 3K, +1.6% at 4K, +9% at 8K;
   used from 4,096 rows a segment. Buffers are untracked and ordered by fences. Ours: one chunk at a time on one queue.
   Written and measured, opt-in: the segments in `ds4/core/ds4_core_segments.c` over the runtime's queues
   and events (`DS4_PREFILL_SEGMENTS=2`, from `DS4_PREFILL_SEGMENT_MIN_ROWS`, 4,096, a segment), with Qwen3.8's hooks
   (its chunk's row buffers as views, a second scratch for the other segment). By the numbers above it pays only
   past 4K rows a segment, and our chunks are Qwen3.8 8,192 (two segments of 4,096: +1.6% there), GLM-5.3 4,096 and
   V4/V4.1 Flash 4,096 above a 4K prompt (two of 2,048: -7%), so GLM's and V4's hooks wait for a chunk size that
   reaches it; the chunk is the lever, and it costs memory. The measurement: Qwen3.8's prefill on the Studio alone,
   an 8K chunk and a 16K chunk (`DS4_QWEN4_PREFILL_CHUNK=16384`), one segment against two, from the engine's own
   prefill lines, A B C D D C B A (2026-10-19, the ~12K long-path prompt, the engine's "in two staggered segments"
   line on every two-segment arm): two segments 4,011 against 4,170 t/s with 8K chunks and 3,897 against 4,051 with
   16K, 3.8% slower at both, the first prompt of each two-segment launch slowest (2,920-3,444, the second scratch of
   7.7-15.4 GiB first touched). The reference's +9% did not reproduce for Qwen3.8; the segments stay opt-in.
5. **6-bit expert and dense tiles on the tensor units:** affine 6-bit, group 32, dequantized a thread a step into
   bf16 threadgroup tiles, 16x32 tensor-op MMAs with fp32 sums, dense and sorted-expert gather -- the shape of our
   Q4_K tiles; a heavier format running faster says the tile and the gather are worth timing against it.
6. **The keep-alive touches the engine's residency sets:** a tiny command buffer on the engine's own queue every 400 ms
   while idle, for a keep-warm window (900 s by default), because macOS unwires an idle model after 1-2 s; the
   engine's buffers, session caches and later prompt snapshots sit in an `MTLResidencySet` sized inside the load limit
   with a 2 GiB margin. Ours ticks every 200 ms (measured on the M5 Max under macOS 26: after about 3 s idle the queue's next batch started 600-800 ms late; on the M5 Ultra once a second still left 3 of 20 prompts 0.9-20 s late, 200 ms none, 2026-10-17) and
   holds the model's views in a residency set, and by default since 2026-10-19 the engine's own buffers in a second
   set on the queue (inside the working set less the views and 2 GiB; `DS4_METAL_SESSION_RESIDENCY=0` leaves them to
   the encoders; a rank that shares its GPU with another keeps its sets off the queue and the tick requests them again, DISTRIBUTED.md):
   the first request after 90 s idle prefilled in 0.371 s against 0.424 (TTFT, Qwen3.8 on the Studio
   alone, A B B A, 2026-10-19), its buffers already resident when the batch was committed. A keep-warm window after which the
   ticks stop (`DS4_METAL_KEEP_WARM_S`) lets an idle machine go, opt-in.
7. **A pair splits a prompt chunk across the machines from 256 rows each,** every cable carrying its part.

Each item is implemented the way this document says work is: kernel against kernel first, then the app, every
family, the score with it. Items 1 and 2 aim at the decode gap; 4 and 5 at the prefill gap.

## Where and how to profile

Every speed figure below was read from the installed app's engine, launched
through its supervisor; the kernel benches start no model, and nothing here
starts an engine by hand. The engine's own lines
are the measurement (`decoding chunk ... avg=`, `TTFT(...) target prefill=S
... evaluated=N`, `prompt raw=N evaluated=N`) and a path counts as run only
when its own line says so, on every rank. Each tool below answers one
question, and each has a way of answering it wrongly.

- **The encoder timeline** (`DS4_METAL_ENCODER_TIMELINE=<file>`; `%p` in the
  path becomes the process id, so two ranks on one Mac keep a file each,
  the 2026-10-14 change): the GPU's start and end stamps of every dispatch, for which
  kernels a step spends its time in. Read shares and compare kernel by
  kernel and grid by grid at equal work -- a tensor rank at the full share
  (`287,1` for GLM-5.3, `511,1` for Qwen3.8) against one machine alone is how
  the keep-alive's cost was found (2026-10-13). What it gets wrong:
  - It inflates small dispatches: its counters make a small dispatch dearer.
    The core tail (2026-10-17) gained a fifth of what the timeline predicted,
    and the 8K kernel sum of GLM-5.3 Flash (5.27 s, recorded 2026-10-18) ran
    past the 4.16 s the GPU was busy in a trace of the same prompt
    ([SHARED_GPU_LAYER.md](SHARED_GPU_LAYER.md), operation 2). On 2026-10-14
    it charged GLM-5.3's Q4_K shared down on the verify rows 88 us a call,
    1,836 calls on the pair's leader; taking those rows in one dispatch
    (`DS4_GLM_TP_SHARED_ROWS_Q4K=1`, each row bit for bit the one-row call's)
    then measured no gain through the app (77.2 t/s off against 76.3 on,
    A B B A, DFlash), so most of the 88 us had been the timeline's own, and
    the switch stays opt-in.
  - It misattributes time between overlapping encoders at a few rows (the
    four-row Q8_0 matvec, below).
  - It overstates independent dispatches: every dispatch gets an encoder of
    its own, so two that share no written buffer overlap and each reads
    several times its time. Qwen3.8's delta-net qkv and gate at 7 rows read
    about 250 us each under it where the pair took 67.9 us in a normal run
    (the Studio, 2026-11-15). Read it for buffer spans and dependent
    dispatches; take a split by kernel from the shader profiler (`jw.py
    profile`).
  - It slows DeepSeek V4's packed expert kernel about three times, so V4's
    shares are not read from it.
  - A side queue never appears in it: the keep-alive's FMA threadgroup took
    15-60% from the leader's compute-bound kernels and was visible only as
    those kernels running slow (2026-10-13).
  - It shows no idle between command buffers, and the idle it does show can
    be its own: it times every dispatch in an encoder of its own, which idles
    the GPU where an uninstrumented run does not. On 2026-10-14 it showed the
    Studio alone's GPU idle 2.6-3.2 ms before each Qwen3.8 step's trunk;
    moving the trunk's one early submission (`DS4_QWEN4_FLUSH_LAYER`) priced
    that idle without it, on the Studio alone 76.0 t/s at layer 2 (the
    default), 76.4 at 12, 75.3 at 24 and 74.8 at 36. The idle was the
    timeline's, which is also why an instrumented pair once ran ahead of the
    instrumented Studio alone.
  - On a tensor world it stalls speculation: set on both ranks of the pair,
    V4's DSpark decoded 17 tokens at 0.45 t/s and Qwen3.8's MTP one token,
    the leader sitting in its gate waits, while one token a step was
    unaffected (2026-10-13). A speculative run's timeline is taken on the
    leader alone.
  - On a large tensor run its sample buffers ran out and the world failed.

  Its per-kernel shares point at where to look; its totals and its idle gaps
  are believed only after an uninstrumented A/B.
- **xctrace's Metal System Trace**, attached to the serving process: `xcrun
  xctrace record --template 'Metal System Trace' --attach <pid> --time-limit
  25s --output <file>.trace` (with `DEVELOPER_DIR` set to Xcode's), then
  `xcrun xctrace export` of the `metal-gpu-intervals` table. It gives the GPU
  time of every command buffer: how busy the GPU really was and where it sat
  idle, ours and oMLX's alike. It found the 1.30x (GLM-5.3 Flash) and 1.29x
  (Qwen3.8) GPU work against oMLX and Qwen3.8's 111 ms idle inside its
  prefill (2026-10-18). Its command line offers no shader timeline,
  so per-kernel time still comes from the encoder timeline.
- **Xcode's Metal GPU capture**: one step's every command buffer, encoder and
  dispatch with its GPU time, the contents of the buffers each one read and
  wrote, and the order they ran in. It answers what the encoder timeline cannot:
  what a kernel actually did and why it took what it took, without the
  timeline's own cost on small dispatches. Opened in Xcode.
- **The capture's shader cost graph and performance heat map** (M3 and later):
  a kernel's time by source line and by limiter (memory, arithmetic,
  occupancy). It is what a kernel is tuned against: before a kernel changes,
  its heat map says which lines and which limiter hold it.
- **The gate profile** (`DS4_TP_GATE_PROFILE=1`, every rank of a tensor
  world): each gate kind's time to the gate and its exchange, the
  verify-block slots a rank waits at with its stalls counted apart (the 2026-10-14 change), the leader's and worker's send and read times, and Qwen3.8's
  n-gram read (2026-10-13), each figure printed every 64 notes. Its decode line
  averages one-row gates only since the 2026-10-14 change: before, a prompt's big prefill
  gates were averaged in and a MacBook Pro decode gate read 85.7 us of
  exchange where its RDMA post, wait and re-post took 3 -- a lead one
  change of 2026-10-14 chased and another removed. The world's first-gate
  wait is where a late rank shows: GLM-5.3's 579 us became 60 once the
  worker stopped computing the whole output head (2026-10-14).
- **The big gate trace** (`DS4_TP_BIG_GATE_DEBUG=2`, every rank): one line a
  prefill gate, its bytes, the time since the previous gate's release (the
  rank's own work between gates), the handshake (its wait for the peer) and
  the transfer, the transfer split into its windows' copy in (the staging
  memcpy and posting the receives, each named), barrier, wire and copy out.
  Summed over a prompt it says whether a rank computes, waits or transfers,
  and which part of a transfer to work on; GLM-5.3 Flash's said posting the
  receives (2026-11-04). Its lines are printed per gate: read sums, not one
  gate, and set it on both arms of a comparison.
- **Taking a pair's token apart.** Three timing-only switches separate a
  tensor rank's token into its own work, the gates' stops and the exchange:
  `DS4_TP_GATE_SKIP=1` skips every one-row gate (no publish, no wait, no
  command-buffer boundary, the sums stale), which leaves the rank's own
  work; `DS4_TP_GATE_NOOP=1` releases every gate without exchanging, which
  adds the stops; live adds the exchange. `DS4_GLM_DECODE_ABLATE` leaves a
  stage's dispatches out and keeps every gate, which gives that stage's
  cost. The text they produce is wrong, and each says so on its first line.
  Each figure is a whole-token rate, because the stage profiler's splits
  inflate small stages. With GLM-5.3 at 193,95 / 45,19, one token a step
  (2026-10-13): the Studio alone 17.1 ms a token, the leader with gates
  skipped 15.8, released 16.7, live 18.6, and the work every rank repeats
  (KDA, experts and DSA left out) 4.71 ms against the Studio alone's 4.62.
  The leader's share saved only 1.3 ms, the stops cost 0.9 and the exchange
  1.9: the split work was not shrinking as its share said. The same method
  showed Qwen3.8's split saving its leader nothing (skipped 13.39 ms against
  the Studio alone's 13.30), so every gate was pure cost until its
  replicated work was split. Two of the switches do not measure what they
  say on every path. Where the command buffer ends only at a gate (the
  coherent gates end it every fourth), skipping the gates leaves the whole
  token's encode ahead of its one commit, so the GPU waits on the host: GLM-5.3
  Flash's pair at 34K, one token a step (2026-11-03), read 20.0 ms a token
  skipped, 17.2 released and 18.5 live, so there only the release prices the
  stops and the exchange, and the gate profile's per-rank compute prices the
  rank. And released gates leave the ranks' states apart, so a drafted
  cycle's verify window cannot arm (`the 0xb5 byte did not cross`) and the
  world fails; release gates on one token a step. `DS4_GLM_DECODE_ABLATE`
  reaches one-row decode; in a verify block's rows only `attn_core` (the
  attention and its query's low-rank product) and `routed` are left out, so
  a stage that does not move a drafted verify was not reached, not free. With V4 at the planner's split (2026-10-14):
  63.9 t/s as it ran, 69.3 with no exchange, 71.7 with the one-row gates
  skipped, the Studio alone about 65; the wire was about 8% of a token
  (about 1.2 ms over 86 gates, some 14 us a gate) and the stops 3.5%.
- **The verify rows bench** (`DS4_VERIFY_ROWS_BENCH=1`, one machine) reruns
  one real DSpark verify block at each row count and prints its time, which
  prices the verifier per row without a model run per count. On the Studio
  alone (2026-10-14) a block took 15.91 ms at one row and 17.50 / 20.55 /
  23.73 / 27.09 / 30.72 at two to six, about 3.3 ms a row past the second,
  the FFN 1.6-2.0 ms of each. Beside the pair's block lines from the gate
  profile it showed the same marginal cost a row and about 3 ms more a block
  at every count: the gap was a fixed cost a block (the verify window's
  barrier, `tp_rdma_window_barrier`, and the exchange's floor), not a
  per-row deficit.
- **The decode stage profile** (`DS4_METAL_DECODE_STAGE_PROFILE`)
  synchronises after every decode stage, so its total measures the syncs,
  not the token: with V4 (2026-10-14) it ran 12 t/s, and the MacBook Pro alone came out ahead of the Studio alone under it. Read its stages'
  shares, never its speed.
- **Qwen3.8's stage timing** (`DS4_QWEN4_TIMING=1`: each call's host times
  by row count; `=2` on a prefill batch: GPU ms per stage group -- staging,
  PLE, the hyper-connections, the delta net, attention, the experts). The
  second synchronises after each group and turns the early flush off, so it
  times a different schedule: read its shares, never its total.
  `DS4_METAL_LAYER_STAGE_PROFILE` does the same for one layer of GLM (below).
  The diagnostics that end and reopen command buffers inside the forward
  pass (`DS4_QWEN4_TIMING=2`, `DS4_QWEN4_MOE_PROFILE`,
  `DS4_QWEN4_ROUTE_PROFILE`) are refused under tensor parallelism (`Qwen3.8
  profiling that splits the command stream does not run under tensor
  parallelism`): the gate service expects an open batch at every gate, and
  they cut the stream between gates. A tensor run is profiled with the gate
  profile and the encoder timeline.
- **The golden set with per-layer hashes.** `DS4_METAL_GRAPH_HASH=1` with
  `DS4_METAL_GRAPH_DUMP_PREFIX` writes each selected layer output's hash at
  every prefill chunk and decode step (2026-10-17), so a text that parts names
  the layer that parted first. The engine also logs a running digest of every
  hash it writes (`graph hash digest after N lines X`, every 256), so a run
  reached only through the app's API compares its bits from the log. The set is every family's 8K
  and 32K prompts, alone and on the pair, texts with their reasoning,
  per-token scores and hash lines. `--debug-hash` is a different check: a
  tensor world's lockstep comparison of the final residual between ranks,
  with `DS4_TP_HASH_TRACE` to name the token (2026-10-14).
- **The long-path gate** (`scripts/long-path-gate.py check`, `refs`): one
  ~12k-token prompt per family on the pair, the speculative prefill off and
  then on; its score against the one machine's previous score and its
  anchor, and the follow-up after another conversation (restored
  checkpoint, 15 t/s decode or more). Every landing passes it before
  anything else runs on its build.
- **The speed gate** (`scripts/speed-gate.py check`, `record`): the leading
  machine alone, the app's defaults with the speculative prefill off, a warm
  request first, then the mean decode of 48 fixed texts of about 1K tokens,
  judged from its second reading, the
  median prefill of the long gate's prompt, and on a prompt of about 116K
  tokens, for an entry that holds 131,072 tokens of context, its prefill and
  the mean decode of three questions asked of it, judged from their third
  earlier reading, each against the model's
  best level, the highest mean of five readings in a row among those that
  passed since its last `record`, so a slow slide cannot drag the bar down
  with it. A figure fails only when it is under that level by more than two
  standard errors of the difference: the readings' noise from one to the
  next (at least 1.5% of the mean) times sqrt(1 + 1/n), n the five readings
  or the baseline if shorter. A model
  with no reading is recorded and the line says so. A passing landing's
  figures join the baseline.
  The previous landing's figures and the anchor are kept and printed beside
  each reading, for the record. A fixed 3% under either was the verdict
  until 2026-11-02, and noise failed it: Qwen3.8's readings on the Studio
  from 2026-10-31 to 11-02 spread 110.0-114.3 t/s against an anchor of
  115.2, and a round that changed nothing Qwen3.8 runs failed at 111.4. It
  waits for the machine to have been quiet (`--settle`, 120 s). A figure
  under its line fails the landing, whoever caused it, and nothing an agent
  types passes it: it is fixed first, or a person at a terminal records the
  new level.
  A decode under its line because fewer drafts were kept is a loss like any
  other: the line gives the mean target step and each prompt's drafts kept
  to say where to look, not whether it counts.
- **Kernel benches against MLX.** A kernel is timed alone before it goes
  near the app: on random weights at the family's real shapes, starting no
  model, the switch toggled each round after a warm-up, medians of each side
  and the outputs compared bit for bit or against fp64; MLX's own kernels are
  timed the same way in oMLX's Python on the same machine (the 2026-10-15 change, the 2026-10-17 change).
  A bench gain counts once the app
  measures it: the 2026-10-15 change's tile took the routed block from 19.3 to 16.1 ms at
  2,048 rows and the app's 8K prefill moved inside its spread (32K -5%).
- **oMLX on the same machine.** One model process at a time: our engine
  stopped, then oMLX's model loaded. Warm it with a 1K and an 8K request
  first: its first long request after a load carries its NAX prefill setup,
  which is what made 2,730 t/s on Qwen3.8 at 32K read cold on 2026-10-14
  (5.2K warm the next day). Compare like quantizations (our Q4_K-AttnQ8
  GLM-5.3 Flash against its oQ4e, never the Q2 file), its version named, our
  speculative prefill off.
  Its configuration is never written: it is backed up and compared byte for
  byte after, and its model is freed with its own unload request
  (`POST /v1/models/{id}/unload`) as soon as the run ends.

### Measurements that misled

- **One prompt's decode.** A speculative decode's rate is how many drafts
  the text keeps: GLM-5.3 Flash's 71.1 t/s (the 2026-10-15 change) was one prompt
  keeping 73.8%, and five prompts the same day spread 67.3-70.9, so a later
  build read as a regression it was not. The speed gate takes 48 texts.
- **A cold oMLX** (above): its first long request is its setup.
- **A stale comparison.** A bench of 2026-10-15 put our routed gate/up at
  14.6 ms against MLX's 9.6 for 2,048 rows on the 64-row tile; after the
  32-row tile and the simdgroup-scope tiles, a later run (2026-10-17) measured our routed experts at ~93 TF against MLX's 88-95 on the same Studio. A kernel figure
  is re-measured before it argues for work.
- **The timeline's prediction** of a small-dispatch change (a fifth, above).
- **An arm that was not what its label said.** Two queues' one-token arms (2026-10-15) ran with `dspark=false` and still drafted; against an arm
  that really decoded one token a step, DSpark on the pair was 74.3 against
  55.3 t/s, not 1%. The engine's line names the path; the queue's label does
  not.
- **A buffer bound by every command buffer and left out of a residency set.**
  Qwen3.8's one-wait cycle mapped a 95.4 GiB n-gram table for the GPU after
  the weights' set was built and bound it in every command buffer; through
  the app on the Studio alone (2026-11-15) it decoded 37.0, 80.8, 18.4 / 94.3,
  78.6, 93.0 t/s against 103.1, 103.4, 95.2 / 126.7, 129.3, 124.5 off, 21.1-84.3
  ms a step against 16.3-18.9, with 5,070 page-ins over the arm. Added to a
  residency set and requested once, the same cycle read 104.7, 105.2, 96.9 /
  129.4, 132.2, 126.7 against 102.7, 103.3, 95.1 / 126.6, 129.1, 123.9, every
  trial up. Metal makes an encoder's resources resident after the commit
  (mtl-residency-encoder-delay) and keeps a set's resident until they are
  removed (mtl-residency-keep-resident), so a buffer bound every command
  buffer joins a residency set.
- **A one-row gain called a drafter-on gain.** Qwen3.8's one-row fusions
  shortened the plain step 3.2% (13.44 -> 13.02 ms, the Studio alone,
  2026-11-15) and left the drafted rate where it was (99.6 / 125.8 against
  100.4 / 126.6; later the same day 102.4, 102.8, 94.7 / 126.0, 128.7, 123.4
  without them against 102.4, 102.8, 94.8 / 126.2, 128.4, 123.5 with them):
  a drafted cycle is a verify of two or more rows, which never runs the
  one-row path. A change is timed at the row counts the drafted cycle runs
  before it is called a drafter-on gain.
- **The planner's own split.** Launch to launch (2026-10-17) it moved GLM-5.3's experts
  over 189-216 of 288 and the dense table with them, about 15% in prefill,
  and two launches of one build wrote different texts. Text A/Bs and speed
  A/Bs pin the split.
- **A machine that is busy, or just was.** The first GLM-5.3 pair run
  through the app measured 47.8 t/s while the supervisor suite ran on the
  worker (2026-10-11); repeated on quiet machines it measured 56.1, 56.2 and
  53.6, every prompt 13-18% faster and the same text. The gate service
  thread shares the CPU, so the worker's CPU has to be quiet as well as its
  GPU: Qwen3.8 on the pair ran 41.0 / 55.8 / 44.4 t/s one token a step
  beside a CPU-heavy script on the MacBook Pro, against about 63 in a clean
  run (2026-10-13). On 2026-10-14 Photos' media analysis took a MacBook Pro core twice during queues: once for 173 CPU-minutes through Qwen3.8's one-token arms, which were run again, and once while a V4 one-token arm that had run 61.3 t/s ran 25.7; a one-token pair run that reads low is checked for a system daemon on a core (Photos' library and media analysis, Spotlight, Time Machine above 20% of a core) before it is believed. After sustained load a machine reads slow at thermal level 0: after a thirteen-minute supervisor suite the MacBook Pro's `balance:` lines showed it 15% slower in both halves of every layer for twenty minutes, and one launch two minutes after the suite ran 27.6 t/s against 54 with the same compute, all of the difference in gate waits (2026-10-12); one MacBook Pro run decoded 20.9 t/s with every chunk 1.9x slow and did not recur rested (2026-10-15). So a run measured soon after sustained load waits for the machine to have been quiet (the speed gate's `--settle`, 120 s), and the tensor A/Bs of 2026-10-12 waited for three readings twenty seconds apart with both machines' GPU under 5% and load under 2, each summary carrying the worker's compute a token beside its rate.
- **A cold share.** The MacBook Pro has 128 GiB of memory, against model
  files of 90, 91 and 165 GiB. A launch made after another model had run
  faulted its share in from the SSD while it decoded (2026-10-12): 51.9 ms a
  pass between gates against 26.7 warm, and the same arm read 36.3 and 54.9
  t/s. So both arms of a tensor A/B are copies of the base entry with every
  setting it has plus `warmWeights` (each rank touches its share at load),
  and an arm whose own two runs differ by more than 5% is reported as
  measuring nothing.
- **One launch, one sitting.** Quiet launches of one setup spread about 5%
  (2026-10-11), so a smaller difference needs more than one run on each
  side. Launch to launch at the same shares and build, the pair's V4 9k
  prefill ranged from 737 to 1,085 t/s (2026-10-12); GLM-5.3's 8K prefill on
  the Studio swung between about 7.0 and 8.7 s while decode held steady,
  every run having stored the same cold checkpoint, so the swing was the
  GPU's clocks, not the path (2026-10-15); single MTP runs of one Qwen3.8
  file spanned 85.7-100.1 t/s across sittings (2026-10-14). Prefill A/Bs and
  MTP comparisons alternate their arms and repeat them; one run of each arm
  decides nothing.
- **The speed A/B.** Two rounds of A B B A of 512-token decodes, after a launch
  that is thrown away; per prompt each arm's mean and standard error, and B
  against A: "faster" or "slower" only past two standard errors of the
  difference, else "not measured". The runner's `ab`
  check runs it. The A/A that set it (2026-11-01, Qwen3.8 alone on the Studio,
  one A B B A of 256-token decodes, both arms the same engine) read +3.6% at 8K
  and -2.4% at 32K, two identical arms 4.8% apart, the first arm cold. A switch
  not measured faster stays opt-in until a measurement past two standard errors
  flips it.
- **A build compared with a number.** "Faster than before" means the
  earlier build and the new one run alternately in the same sitting
  (A B B A), never today's run against a figure from a commit message or an
  earlier day: GLM-5.3's 38.5 t/s pair figure (2026-10-09) had been taken by
  hand with an unrecorded prompt and could not serve as a baseline. A pair's
  figure against the Studio alone likewise has the Studio alone on the same
  build in the same sitting; a GLM column of 2026-10-12 had the pair and the
  Studio on different builds and was measured again.
- **A profile in a compared run.** The gate profile timestamps every gate it
  reports on, and its counters run in the gate service thread, on the
  critical path, so a run whose speed is compared carries no profile: gate
  profiles, `balance:` lines and the encoder timeline are taken in runs of
  their own (2026-10-11).
- **A saving on the rank that is not late.** Shaving the leader's kernels
  does not shorten a gate the worker reaches last: a one-dispatch Qwen3.8
  FFN-gate combine measured 63.01 t/s off and 62.99 on in a clean A B B A,
  because the MacBook Pro reached each gate about 22 us after the leader
  (the gate profile, 2026-10-13). The gate profile says which rank is late
  before a leader-side saving is built.
- **Speed without a score.** V4's four-head cut became the default on 51.30
  against 47.28 t/s and computed a wrong attention output (2026-10-13); the
  halves became a default on an identity gate that read only empty content
  (2026-10-12). A speed figure is written beside its score or not at all.

## What paid and what did not (2026-10-13 to 10-24)

Each figure is the commit's own, or that of the document that recorded it
([SHARED_GPU_LAYER.md](SHARED_GPU_LAYER.md)), through the app, warm, the speculative
prefill off, the Studio (M5 Ultra) alone unless the row says otherwise.
Prefill figures are seconds for the prompt; decode is tokens a second.

**Prefill**

| Change | Family | Measured | Commit |
| --- | --- | --- | --- |
| Many-row matmul on the shared layer, activations in half | every | GLM-5.3 Flash 8K 6.08 -> 5.80, 32K 25.66 -> 24.16; Qwen3.8 8K 3.23 -> 3.13; V4 8K 6.42 -> 6.28 | the 2026-10-17 change |
| Ragged prefix on the shared matmul | every | GLM-5.3 Flash 8K 5.80 -> 5.40; Qwen3.8 8K 3.13 -> 2.97 | the 2026-10-17 change |
| One half copy for projections of the same rows | every | Qwen3.8 8K 2.29 -> 2.22, 32K 9.10 -> 8.89; V4 32K 26.76 -> 26.39; bit for bit | the 2026-10-17 change |
| 4,096-row prefill chunk | GLM-5.3 | 8K 5.942 / 5.948 -> 5.431 / 5.429, 32K 24.335 / 24.378 -> 22.098 / 22.176; the pair 8K -10.1% | the 2026-10-15 change |
| 8,192-row prefill chunk, the work cap following it | GLM-5.3 | 8K 3.85 -> 3.70 s, 32K 16.53 -> 15.83 s; the pair 8K -8.0%, 32K -7.8% | the 2026-11-04 change |
| KDA prefill fast path | GLM-5.3 | 8K 6.886 -> 6.291 (-8.6%), same bits | the 2026-10-15 change |
| Routed expert tiles at simdgroup scope | GLM-5.3, Qwen3.8 | 8K -5.2% (GLM), -3.5% (Qwen) | the 2026-10-15 change |
| 32-row routed gate/up tile on the M5 Ultra | Q4_K experts | 32K 31.07 / 30.70 -> 29.28 / 29.30 (-5%); the M5 Max keeps 64 (5% slower there) | the 2026-10-15 change |
| Cold checkpoint on the chunk grid | every | GLM-5.3 8K 5.20 -> 4.89 (-6.0%) | the 2026-10-17 change |
| Dense prefix on the tensor units' causal kernel | GLM-5.3 | 8K 4.510 -> 4.391, 32K 19.504 -> 19.388 | the 2026-10-17 change |
| Router on the core's F32 tiles | Qwen3.8 | 8K 2.316 / 2.214 -> 2.171 / 2.170, 32K 8.77 / 8.72 -> 8.56 / 8.52 | the 2026-10-17 change |
| BF16 text projections on the core's tiles | GLM-5.3 | 8K 4.376 / 4.380 -> 4.331 / 4.316, 32K 19.35 / 19.36 -> 19.21 / 19.10 | the 2026-10-17 change |
| HC norm writes only its half copy | Qwen3.8 | 8K -2.1%, 32K -2.0% | the 2026-10-17 change |
| HC pre's projection with the norm folded in | GLM-5.3, V4 | GLM 8K 4.335 -> 4.217 (-2.9%), 32K -2.7%; V4 8K 6.284 -> 6.143 (-2.2%), 32K -2.1% | the 2026-10-18 change, the 2026-10-18 change |
| Tail rows on the tensor units | every | -0.2% to -0.5% | the 2026-10-17 change |
| Narrow BF16 rows on the core | GLM-5.3 | 8K level, 32K -0.3% | the 2026-10-18 change, the 2026-10-18 change |
| M5 Ultra kernel choices and n-grams read ahead | Qwen3.8 | 2,384 -> 3,024 t/s at 32K, 2,305 -> 3,036 at 128K | the 2026-10-14 change |
| Q8_0 hyper-connection weights on the F16 path's kernels | Qwen3.8 HCQ8 file | a 32K prefill had run at 1,003 t/s against the F16 file's 3,017; the F16 path's kernels after it | the 2026-10-14 change |
| N-gram table through the page cache | Qwen3.8 | three 8K prompts 3.17 / 3.06 / 2.26 -> 2.92 / 2.81 / 2.09 | the 2026-10-17 change |
| Routed prefill on the tensor units on a tensor world | GLM-5.3 | the pair, Q4: 8K 10.70 / 9.56 -> 7.42 / 7.40, 32K 55.2 / 45.0 -> 34.6 / 34.2 | the 2026-10-17 change |
| Chunk in halves | Qwen3.8 | the pair at 9k: 1,546 -> 1,624 t/s | the 2026-10-13 change |
| Chunk by rows | Qwen3.8 | the pair at 12.5k: 1,671 / 1,701 -> 1,869 / 1,891 t/s, 71% -> 80% of the Studio alone | the 2026-10-13 change |
| A rank's own experts first in the rows split | Qwen3.8 | the pair ~3%; three ranks 987 -> 1,078 / 1,127 t/s | the 2026-10-13 change |
| Dense cut at the nearest block | every table split | GLM-5.3 pair ~900 -> ~1,140 t/s | the 2026-10-14 change |
| Prefill feed from the GPU's gate arrivals | every | GLM-5.3's prefill table settles in two launches at 108-110% of the Studio alone | the 2026-10-14 change |

**Decode**

| Change | Family | Measured | Commit |
| --- | --- | --- | --- |
| One-token attention split | GLM-5.3 | Q2: 44.93 -> 55.75 at 8K, 43.97 -> 54.39 at 32K | the 2026-10-15 change |
| Verify rows on the split attention | GLM-5.3 | DFlash 63.87 / 64.03 -> 67.01 / 66.96 | the 2026-10-15 change |
| Routed slot sum, IQ2 pair, one-dispatch hand-off | GLM-5.3, V4 | GLM Q2 55.2 -> 59.65 (+8.0%), Q4 +5.0%; V4 58.3 -> 59.55 | the 2026-10-15 change |
| The MTP chain, depth 2, primed | GLM-5.3 Flash | Q4 8K 58.3 (DFlash) -> 71.1; the MacBook Pro 32.0 -> 37.2 | the 2026-10-15 change |
| ... actually running in the app | GLM-5.3 Flash | 54.29 -> 67.69 at 8K, 52.28 -> 61.40 at 32K | the 2026-10-17 change |
| ... on a tensor world | GLM-5.3 Flash | the pair 61.5 -> 68.8; three ranks 41.9 -> 49.6 | the 2026-10-15 change |
| The MTP window primed by the prefill | Qwen3.8 | 93.10 -> 97.31 (+4.7%) | the 2026-10-15 change |
| No keep-alive beside coherent gates | every, the pair | GLM-5.3 DFlash 55.5 / 81.1 / 88.5 -> 57.5 / 83.8 / 92.0 | the 2026-10-13 change |
| No keep-alive where two ranks share a GPU | every, three ranks | two on the Studio: V4 23.64 -> 81.30, GLM-5.3 13.64 -> 40.36, Qwen3.8 16.52 -> 56.08 | the 2026-10-14 change |
| A worker leaves the drafter unmapped | V4 | two ranks on the MacBook Pro 0.93 -> 25.8 | the 2026-10-14 change |
| A worker's keep-alive while it waits | every, the pair | V4 +1.8%, GLM-5.3 +1.3%, Qwen3.8 +0.8% | the 2026-10-14 change |
| Coherent gates publish in parts | every, the pair | V4 DSpark +5.7%, GLM-5.3 DFlash +4.9%, Qwen3.8 MTP +1.7% | the 2026-10-14 change |
| Output head's vocabulary split | GLM-5.3, Qwen3.8 | the pair +2.5% (GLM), +0.6% (Qwen) | the 2026-10-14 change |
| N-gram rows read behind the first layers | Qwen3.8 | alone +0.8%, the pair with MTP +2.1% | the 2026-10-14 change |
| Routed share and shared slice in one encoder | GLM-5.3, the pair | one token a step 52.5 / 52.8 / 51.9 -> 54.5 / 54.4 / 54.6 | the 2026-10-13 change |
| Shared slice beside the routed experts | V4, the pair | one token a step 65.1-65.3 -> 66.5 / 66.8 | the 2026-10-14 change |
| Fused q_a/kv step | V4, the pair | 63.4-63.9 -> 65.1-65.3 | the 2026-10-14 change |
| Query heads by the dense table on whole groups | V4, the pair | DSpark 69.1 / 78.9 / 84.2 -> 70.6 / 82.7 / 88.0 | the 2026-10-13 change |
| No rollback snapshot on a worker | V4 | the pair +2.2%, three ranks +5.5% | the 2026-10-14 change |
| Lazy rollback frontiers, rows stored side by side | V4, the pair | prompts 1 and 2 +1.5-2% | the 2026-10-13 change |
| Queue keep-alive every 200 ms, not 1 s | every | a 20.04 s first-token stall gone, the prefill the same | the 2026-10-17 change |

**What did not pay**

| Tried | Family | Measured | Why it went |
| --- | --- | --- | --- |
| KDA prefill as a chunked (WY) scan, fp32 simdgroup tiles | GLM-5.3 | 19.6 ms against the walk's 10.9 at 4,096 rows, 156.7 against 84.5 at 32K (0.55x), the M5 Max, kernel tests only | The chunk's preparation alone (10 ms) costs more than the walk's whole recurrence (6.9); free matmuls could not save it. Never landed |
| Gated delta-net as a chunked scan | Qwen3.8 | 47 ms, then 19 at its best (16 simdgroups), against today's scan's 10 at 8K, the M5 Max, indicative | fp32 chunking loses here as KDA's did; stopped unfinished. Fast math had reassociated its gate arithmetic (`#pragma clang fp reassociate(off)`) |
| A staged gated-delta scan | Qwen3.8 | 8.5-13% off that kernel, about 1% of a prefill | Not pursued (2026-10-15) |
| Q8_0 tail rows on the multi-token matvec | every | inside the runs' spread | Removed (2026-10-17) |
| One-row post-gate fusions on tensor ranks | Qwen3.8 | inside the noise | Removed (2026-10-14) |
| First layer of a verify submitted alone | V4 | the wait moved to later gates | Removed (2026-10-14) |
| Window receive re-posted before the wait | every | 0.3-0.6 us a gate | Removed (2026-10-14) |
| Ending the command buffer at each event-gate arrival | three ranks | nothing on top of no keep-alive | Opt-in (2026-10-14) |
| Prefill committed every four layers | Qwen3.8 | 1.915 / 1.883 s against 1.925 / 1.885 | Kept, bit for bit and free; the idle it aimed at is not encode time (the 2026-10-18 change) |
| Prefill heads in sixteens; the dense table in sixteens for decode | GLM-5.3, the pair | prefill level; decode 10-20% slower | Not kept ([SHARED_GPU_LAYER.md](SHARED_GPU_LAYER.md)) |
| Chunk by rows | GLM-5.3, the pair | 8K 7.97 against 6.09 by heads, the long fixture 0.66900 against 0.66000 | Opt-in (2026-10-13) |
| BF16 matmuls on the tensor units for text | GLM-5.3 | 8K 5.19 s either way, the long fixture 0.66336 -> 0.66853 | Kept for the vision encoders only (2026-10-17); the 2026-10-17 change's core tiles later paid |
| The fused one-draft cycle, primed | GLM-5.3 Flash | 55.0 against 56.4 | Not primed (2026-10-15) |
| Four-head cut of V4's query groups | V4, the pair | 51.30 against 47.28 t/s | A wrong attention output (the 2026-10-13 change, the 2026-10-14 change) |
| Prefill in halves (2026-10-12) | V4, GLM-5.3 | V4 1,060 against 974 t/s | Wrong rows: scored 1.075 against 0.586 (2026-10-12) |
| Greedy argmax on the GPU | V4.1, the M5 Max | the host copy of 129,280 logits and `argmax_f32_unrolled8_range` cost 26 us a token (7.5 + 18.8), 0.1% of a 27 ms token | Not built (2026-10-24): less than an argmax dispatch of its own would save, and it would make Qwen3.8's deferred device logits (`qwen4_device_logits_*` in `ds4.c`) the session's shared path, which reaches every family's sampling |

## Where a GLM-5.3 Flash decode step goes (one M5 Max)

Measured 2026-10-09 on an M5 Max 128 GB, GLM-5.3-Flash-Q2, 8192 context,
greedy, from the Metal encoder timeline (`DS4_METAL_ENCODER_TIMELINE=file`
writes GPU start and end stamps per dispatch; its `E` lines carry kernel,
grid and duration). A token reads 9.6 GiB of weights and about 0.3 GiB of
KDA state and cache; a 4 GiB streaming read on this GPU ran at 580 GB/s,
so the floor was about 18 ms. The step was 25 ms, 39-40 t/s, after the
2026-10-09 kernel work (27.7 ms, 36.2 t/s before it):

| Part | ms per token | Bytes | What sets the time |
| --- | ---: | ---: | --- |
| Dense Q8_0 and Q4_K matvecs | 13.7 | 7.4 GiB | bandwidth, 540 GB/s |
| Routed experts, IQ2_XXS gate/up | 4.2 | 1.4 GiB | arithmetic: 101 us a layer, 346 GB/s |
| Routed experts, Q2_K down | 2.1 | 0.9 GiB | arithmetic and bandwidth, 436 GB/s |
| About 750 small launches | 5 | | the GPU's launch floor, 3-9 us each |

The routed kernels were compute-bound: two, four and eight rows per
simdgroup, two or four simdgroups, a float codebook table and a float sign
table all left the IQ2 kernel at 94-112 us. At five scalar operations per
weight the 5.6 G weights a token read in the routed experts came to the 4 ms
measured, and Q2_K's dot was no cheaper there (the Q2_K down ran at the same
436 GB/s-equivalent). The rest was dense bytes: kda_v, kda_output and the
shared expert were Q8_0, 3.4 GiB of the token's 9.6. `tests/glm_decode_identity_bench.sh` is the gate for
any kernel change: identical greedy text, or it is not a speed-up.

## DFly2 and historical DFlash 2 drafting on GLM-5.3 Flash (M5 Ultra and M5 Max)

GLM-5.3 Flash now ships with **DFly2** (`GLM-5.3-Flash-DFly2-Q4_K.gguf`,
5.47 GiB, three MoE layers sharing target DSA layers 35, 39 and 43 KV and
top-2048 indices, zero drafter KV cache, zero drafter prefill; measured
2026-11-27 across 4K/8K/48K/110K prose + code at 82.9 t/s solo mean vs 75.4 MTP
and 73.4 DFlash 2, 72.9 t/s solo 110K speed-gate `decodeLong` vs 61.1 MTP (+19.3%),
67.8 t/s tensor pair mean vs 60.0 MTP, and 63.1 t/s pipeline mean vs 57.8 MTP
and 56.2 DFlash 2, with 110K pipeline prefill at 2,074 vs 1,320 t/s for DFlash 2).

Historical DFlash 2 baseline (superseded): measured 2026-10-09, greedy, 256
tokens of the C queue prompt, 8192 context (the same at 262144), output hash
identical to one-row decode in every run. `--dflash --mtp-model
GLM-5.3-Flash-DFlash2-Q8_0.gguf` (1.2 GiB, five layers); `DS4_DFLASH_BLOCK`
sets the rows a cycle verifies, the default is four, `DS4_DFLASH_STATS=1`
prints the cycle accounting.

| Machine, file | one row | MTP | block 3 | block 4 | block 5 | block 6 | block 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M5 Ultra 256 GB, Q4_K-AttnQ8 (173 GiB) | 52.2 | 59.6 | 68.5 | 72.3-72.8 | 71.0 | 72.6 (conf 0.45) | 71.5 (conf 0.45) |
| M5 Max 128 GB, Q2 (90 GiB) | 41.5 | | 39.1 | 46.0 | | | 25.1 |

On the Ultra a verify of T rows cost about 20.5 + 4.4 (T - 1) ms, the
draft 3.4 ms and the finish 1.6; at block 4 a cycle kept 2.8 tokens (60%
of drafted rows accepted) in 38.6 ms. The 4.4 ms a row was the routed
experts: each row brings its own eight experts a layer, 4.5 GiB of Q4_K
across the 43 MoE layers, and the Q4_K pair kernel already ran them at
1.1 TB/s and about 70% of the ALUs at once. Two things were measured and
are worth not measuring again:

- The dense Q8_0 multi-token matvec is not the cost. The encoder timeline
  charged it 162 us for a 34 MiB projection at four rows against 33 us at
  one; a standalone benchmark of the same kernel on the same shape
  (scratch `tokbench.m`) ran it in 35.7 us at four rows and 33.6 at one,
  1.0 TB/s on the Ultra and 560 GB/s on the Max. At four rows the timeline
  misattributes time between overlapping encoders. Eight rows per
  threadgroup, vector loads and an input staged through threadgroup memory
  were all slower or equal.
- Reading each expert once when several rows pick it (a quarter of a
  verify's expert slots at block 4, a third at block 8, counted from the
  router's selections) gained 0.25 ms: the kernels are bound by their
  arithmetic, not their bytes. The (token, slot) pair as the fastest grid
  index is kept (0.5 ms, bit-identical); the grouped kernel is not.

What did pay: committing the verify every four layers as decode does
(the GPU no longer waits for the CPU to encode 1500 encoders: Max 37.9 ->
46.0 t/s, Ultra 69.4 -> 71.9), and reducing every token of the multi-token
matvec in one pass (3T-1 barriers to 2). The one-row step was then the
Ultra's floor for a cycle, and what was left was the drafter's acceptance.

## DFlash 2 drafting on the full GLM-5.3 (M5 Ultra)

Measured 2026-10-09 on the Studio, the 197 GiB
`GLM-5.3-UD-IQ2_XXS_RoutedIQ2XXS_blk78Q2K` file, greedy, 256 tokens of a raw
continuation prompt (`--raw`), 8192 context, `--dflash --mtp-model
GLM-5.3-DFlash2-Q8_0.gguf` (2.5 GiB, six layers). Every run, keep-one
(`DS4_DFLASH_FORCE_KEEP=1`) included, gives one-row decode's text.

| one row | block 3 | block 4 | block 5 | block 6 |
| ---: | ---: | ---: | ---: | ---: |
| 27.7 | 33.5 | 35.9 | 29.9 | 26.0 |

Those are whole blocks. A verified row cost this model about 15 ms against
36 for its one-row step (Flash: 4.4 against 20.5), so the full model's block
stops where the running product of the drafter's confidences falls below
0.5 (`DS4_DFLASH_CONF`, 0 for the whole block): the raw continuation 35.9 ->
37.7 t/s, and a chat answer with thinking, where the drafter keeps less
(2.27 tokens a cycle at block 4 against 2.98), 26.9 -> 30.9 against 27.3 for
one row. Both texts unchanged. The cycles that keep no drafted token are
confident misses: the first drafted row's confidence never fell below 0.5,
so stepping one row instead of verifying when it is low gained nothing.

Where a verified row's cost goes (Studio, 2026-10-09). The whole verify is
linear in its rows: 47.8, 60.0 and 73.2 ms at two, three and four rows, so
12.7 ms a row on top of a one-row step's 35. Stage-synced at layer 10
(`DS4_METAL_LAYER_STAGE_PROFILE`, the sync cost is the same at any row
count, so the difference between two and four rows is the row's own), a row
adds 0.088 ms of routed experts and 0.048 ms of attention a layer, and
nothing measurable in the dense projections, router, shared expert or
norms: about 6.9 and 3.7 ms over the 78 layers. The encoder timeline's
24 ms a cycle for the four-row Q8_0 matvec is its misattribution again.

The experts are bound by the IQ2_XXS decode (a grid lookup, a sign test and
a select a weight), not by their bytes. At block 4 a verify's rows repeat an
expert in 27% of its slots (of 34,546 experts a layer-call, 5,856 picked by
two rows, 1,930 by three, 1,054 by four). A pair-SwiGLU kernel in which the
first row to pick an expert computes it for every later row, the decode
shared, was slower (verify 91 ms against 77) and rounded differently (the
text moved): registers for every member row's sums and the uneven work per
threadgroup cost more than the shared lookups saved. Not kept.

On two machines (2026-10-10, through the app, the 253 GiB Q2K-Q4K file:
Studio layers 0:61, MacBook Pro 62:output over Thunderbolt, 256 greedy
tokens, warm), one row and DFlash give the same text:

| Chat answer | one row | DFlash |
| --- | ---: | ---: |
| thinking on | 20.8 | 19.8 |
| thinking off | 21.1 | 22.2 |

On the pair DFlash did not pay (2026-10-10). Both stages verified every row
in turn, the M5 Max's stage held the six Q4_K expert layers (72-77), and a
row cost each machine its own experts, so a cycle of four rows cost far more
than on the Studio alone, where the same model gained 27.6 -> 37.7. A stage must start
on a layer that chooses its own attention index (1, 2 and every fourth from
6), and a stage's one-row step is decode's own: before that, the split at 60
failed its first prompt and the plain run drifted from one machine's text.

The shared expert's multi-row gate/up also serves DeepSeek V4's native
multi-session batch: `tests/test_metal_session_batch` on the V4 Flash
IQ2_XXS file passes at 2, 4 and 8 sessions with logits bit-identical to the
serial run (tolerance 0, `tok4` and `tok8` dispatched), at the old kernel's
speed (4 sessions: 42.2 rows/s against 42.0, recorded 2026-10-10).

The full model's verify rows are bit-identical to decode: every layer's
hidden row of every generated position (`DS4_GLM_HIDDEN_DUMP_LAYER=all`).
Its batched path rounded differently in three places, each an ulp that a
greedy near-tie turned into another text by token 39:

- The DSA attention (q.K, the selection and the attention kernel), which a
  verify row now runs as decode does, one row at a time.
- The router projection: the multi-row F32 matvec is another kernel, and
  its logits differed by an ulp at every MoE layer. A verify row now takes
  decode's walk, through a multi-row kernel that reads the matrix once
  (`kernel_mul_mv_f32_f32_4_tok*`). With the router exact, the batched
  IQ2_XXS experts were already decode's bits; they were not the cause.
- Nothing else: the shared expert, the experts' mid and down rows and the
  residual matched once the logits did.

A verify cycle at block 4 was about 75 ms against 36 for a one-row step,
2.98 tokens a cycle (the Studio, 2026-10-09). Per cycle on the encoder timeline: the routed experts
29 ms (a row's own eight experts a layer, compute-bound as on Flash), the
per-row attention 11 ms, the dense projections as before. The shared
expert's gate and up now read their weights once for all rows
(`kernel_core_shared_gate_up_swiglu_q8_0_tok*`, the row kernel's walk and
reduction, its bits), 8.7 -> 3.2 ms a cycle; Flash takes the same kernel
(Q4_K-AttnQ8 on the Ultra: 73.2 t/s, the one-row text, recorded 2026-10-10).
